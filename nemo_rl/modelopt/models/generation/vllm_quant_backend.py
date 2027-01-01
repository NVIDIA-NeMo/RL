# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import types
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager
from typing import Any, Optional

import torch
import vllm  # noqa: F401
import zmq
from modelopt.torch.quantization.nn.modules.tensor_quantizer import TensorQuantizer

from nemo_rl.modelopt.models.generation.vllm_quant_moe_amax import (
    route_moe_input_quantizer_amax,
)
from nemo_rl.modelopt.utils import (
    MODELOPT_REAL_QUANT_REFIT_TIMEOUT_MS,
    modelopt_kv_cache_format,
)
from nemo_rl.models.generation.vllm.checkpoint_engine import VllmCheckpointEngineMixin
from nemo_rl.models.generation.vllm.patches import modelopt_moe_amax_aliases
from nemo_rl.models.generation.vllm.speculator_runtime import ModelUpdateCoverage
from nemo_rl.models.generation.vllm.vllm_backend import (
    VllmInternalWorkerExtension,
    WeightUpdateTransport,
)


class VllmQuantInternalWorkerExtension(VllmInternalWorkerExtension):
    _QUANT_AMAX_SUFFIXES = (
        "input_quantizer._amax",
        "k_bmm_quantizer._amax",
        "v_bmm_quantizer._amax",
    )

    def _modelopt_kv_cache_format(self) -> str | None:
        if not self._is_real_quant_model():
            return None
        hf_config = getattr(self.model_config, "hf_config", None)
        config = getattr(hf_config, "quantization_config", None)
        return modelopt_kv_cache_format(config) if config else None

    def _refits_kv_scales_natively(self, transport: WeightUpdateTransport) -> bool:
        return (
            transport in ("ipc", "collective")
            and self._modelopt_kv_cache_format() is not None
        )

    @contextmanager
    def _kv_scale_refit(self) -> Iterator[None]:
        kv_format = self._modelopt_kv_cache_format()
        if kv_format is None:
            yield
            return
        # Fake-quant refits do not need the native KV loader.
        from nemo_rl.modelopt.models.generation.vllm_quant_kv import refit_kv_scales

        try:
            with refit_kv_scales(
                self.model_runner, on_scales_changed=self._on_kv_scales_changed
            ):
                yield
        except Exception as error:
            # Never serve after a partly refitted cache/graph lifecycle.
            self._nrl_layerwise_reload_failure = error
            raise

    def update_weights_via_ipc_zmq(self) -> bool:
        with self._kv_scale_refit():
            return super().update_weights_via_ipc_zmq()

    def _update_weights_from_collective(self, refit_with_reload_api: bool) -> bool:
        with self._kv_scale_refit():
            return super()._update_weights_from_collective(refit_with_reload_api)

    def _supports_unquantized_flashinfer_trtllm_refit(self) -> bool:
        return False

    def maybe_init_zmq(self) -> None:
        """Use a longer timeout only for ModelOpt real-quant refits."""
        super().maybe_init_zmq()
        if self._is_real_quant_model():
            self.zmq_socket.setsockopt(
                zmq.SNDTIMEO, MODELOPT_REAL_QUANT_REFIT_TIMEOUT_MS
            )
            self.zmq_socket.setsockopt(
                zmq.RCVTIMEO, MODELOPT_REAL_QUANT_REFIT_TIMEOUT_MS
            )

    def _is_real_quant_model(self) -> bool:
        # vLLM appends this extension to the selected worker class, which is
        # RealQuantWorker exactly when real-quant rollout is configured.
        from nemo_rl.modelopt.models.generation.vllm_quant_patch import (
            RealQuantWorker,
        )

        return isinstance(self, RealQuantWorker)

    def _uses_native_layerwise_refit(self, transport: WeightUpdateTransport) -> bool:
        if self._is_real_quant_model():
            return transport in ("ipc", "collective")
        return super()._uses_native_layerwise_refit(transport)

    def _get_native_layerwise_reload_targets(self) -> list[torch.nn.Module]:
        if self._is_real_quant_model():
            return [self.model_runner.model]
        return super()._get_native_layerwise_reload_targets()

    def _weight_update_errors_are_fatal(self) -> bool:
        return self._is_real_quant_model()

    def _synchronize_before_ipc_data_ack(self) -> None:
        """Fence all accelerator streams used by ModelOpt post-load methods."""
        if self._is_real_quant_model():
            torch.accelerator.synchronize()
            return
        super()._synchronize_before_ipc_data_ack()

    def prepare_refit_info(
        self,
        state_dict_info: dict[str, Any],
        serialized_fp8_config: Optional[dict[str, Any]] = None,
    ) -> Optional[list[str]]:
        if self._is_real_quant_model() and any(
            name.startswith("draft.") for name in state_dict_info
        ):
            raise RuntimeError(
                "ModelOpt real-quant refit does not support draft finalization"
            )
        if (kv_format := self._modelopt_kv_cache_format()) is not None:
            # A plan error raised during a refit would leave the trainer
            # waiting on a transfer the rollout never joins.
            from nemo_rl.modelopt.models.generation.vllm_quant_kv import (
                validate_kv_refit_plan,
            )

            validate_kv_refit_plan(self.model_runner, state_dict_info, kv_format)
        # Real ModelOpt refits must not enter legacy FP8 prequantization.
        return super().prepare_refit_info(
            state_dict_info,
            None if self._is_real_quant_model() else serialized_fp8_config,
        )

    def _prepare_ipc_weight_buffer(
        self,
        buffer: torch.Tensor,
        used_bytes: int,
        *,
        coverage: ModelUpdateCoverage | None = None,
    ) -> tuple[torch.Tensor, Callable[[Iterable[tuple[str, torch.Tensor]]], Any]]:
        if self._is_real_quant_model():
            # Own only the used bytes once: native reload can retain views until
            # later packets complete a layer. Never reuse this owned storage.
            def load_weights(weights: Iterable[tuple[str, torch.Tensor]]) -> Any:
                if not isinstance(weights, list):
                    weights = list(weights)
                input_names = tuple(name for name, _ in weights)
                result = self.model_runner.model.load_weights(weights)
                if coverage is not None:
                    coverage.record_loaded(input_names)
                return result

            return buffer[:used_bytes].clone(), load_weights
        return super()._prepare_ipc_weight_buffer(buffer, used_bytes, coverage=coverage)

    def _can_load_ipc_weights_after_ack(self) -> bool:
        if not self._is_real_quant_model():
            return False
        parallel_config = self.model_runner.vllm_config.parallel_config
        return (
            parallel_config.world_size_across_dp == 1
            and not parallel_config.enable_eplb
        )

    @contextmanager
    def _patch_named_parameters_to_include_buffers(self, model):
        """Temporarily expose fake-quant activation amax buffers to loaders."""
        original_named_parameters = model.named_parameters
        patched_quantizer_buffers = []

        def amax_loader(param, loaded_weight, *args, **kwargs):
            param.copy_(torch.max(param, loaded_weight))

        def new_named_parameters(self, *args, **kwargs):
            yield from original_named_parameters(*args, **kwargs)
            for name, buf in self.named_buffers(*args, **kwargs):
                if not name.endswith(
                    VllmQuantInternalWorkerExtension._QUANT_AMAX_SUFFIXES
                ):
                    continue
                if not hasattr(buf, "weight_loader"):
                    buf.weight_loader = amax_loader
                    patched_quantizer_buffers.append(buf)
                yield name, buf

        model.named_parameters = types.MethodType(new_named_parameters, model)
        try:
            yield
        finally:
            model.named_parameters = original_named_parameters
            for buf in patched_quantizer_buffers:
                del buf.weight_loader

    @contextmanager
    def _attach_input_quantizer_amax_loaders(self, model):
        """Attach loaders used by vLLM's module-local fake-quant refit path."""

        def input_amax_loader(param, loaded_weight, *args, **kwargs):
            param.copy_(torch.max(param, loaded_weight))

        attached = []
        for name, buf in model.named_buffers():
            if "input_quantizer" not in name:
                continue
            if not hasattr(buf, "weight_loader"):
                buf.weight_loader = input_amax_loader
                attached.append(buf)
        try:
            with modelopt_moe_amax_aliases(model):
                yield
        finally:
            for buf in attached:
                del buf.weight_loader

    def _prepare_reload_weight_iterator(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        *,
        skip_fp8_conversion: bool = False,
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Keep canonical real-quant tensors out of legacy FP8 conversion."""
        return super()._prepare_reload_weight_iterator(
            weights,
            skip_fp8_conversion=skip_fp8_conversion or self._is_real_quant_model(),
        )

    def _load_weights(self, weights, *, coverage: ModelUpdateCoverage | None = None):
        weights = list(weights)
        input_names = tuple(name for name, _ in weights)
        if self._is_real_quant_model():
            # Native reload owns placement. A default-device mode here also
            # dispatches every metadata operation through Python.
            self._load_full_hf_weights(weights)
            if coverage is not None:
                coverage.record_loaded(input_names)
            return

        weights = route_moe_input_quantizer_amax(
            self.model_runner.model,
            weights,
            mapper=getattr(self.model_runner.model, "hf_to_vllm_mapper", None),
        )

        remapped_weights = []
        for name, weight in weights:
            for suffix in self._QUANT_AMAX_SUFFIXES:
                if (
                    "_bmm_quantizer" in suffix
                    and name.endswith(suffix)
                    and not name.endswith(f".attn.{suffix}")
                ):
                    name = f"{name[: -len(suffix)]}attn.{suffix}"
                    break
            remapped_weights.append((name, weight))

        with ExitStack() as contexts:
            for _, child in self.model_runner.model.named_children():
                contexts.enter_context(
                    self._patch_named_parameters_to_include_buffers(child)
                )
            contexts.enter_context(
                self._attach_input_quantizer_amax_loaders(self.model_runner.model)
            )
            result = super()._load_weights(remapped_weights)
        if coverage is not None:
            coverage.record_loaded(input_names)
        return result

    def get_weight_snapshot(self, name: str) -> torch.Tensor:
        """Return a Ray-serializable CPU copy for before/after comparison."""
        model = self.model_runner.model
        for parameter_name, parameter in model.named_parameters():
            if parameter_name == name:
                return parameter.detach().to(device="cpu", dtype=torch.float32).clone()
        raise KeyError(f"Parameter '{name}' not found in model")

    def get_quantizer_stats(self) -> dict:
        """Return summary statistics for fake-quant TensorQuantizer modules."""
        total = 0
        enabled = 0
        with_amax = 0
        positive_amax = 0
        kv_amax = {}
        for name, module in self.model_runner.model.named_modules():
            if not isinstance(module, TensorQuantizer):
                continue
            total += 1
            if module.is_enabled:
                enabled += 1
                if hasattr(module, "amax") and module.amax is not None:
                    with_amax += 1
                    if (module.amax > 0).all():
                        positive_amax += 1
                    if name.endswith(("k_bmm_quantizer", "v_bmm_quantizer")):
                        kv_amax[name] = module.amax.detach().cpu().clone()
        return {
            "total": total,
            "enabled": enabled,
            "with_amax": with_amax,
            "positive_amax": positive_amax,
            "kv_amax": kv_amax,
        }


class VllmQuantInternalWorkerExtensionWithCheckpointEngine(
    VllmCheckpointEngineMixin, VllmQuantInternalWorkerExtension
):
    """ModelOpt worker extension with checkpoint-engine refit support."""
