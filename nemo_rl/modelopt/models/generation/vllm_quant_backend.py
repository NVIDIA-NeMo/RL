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

from nemo_rl.modelopt.utils import MODELOPT_REAL_QUANT_REFIT_TIMEOUT_MS
from nemo_rl.models.generation.vllm.checkpoint_engine import VllmCheckpointEngineMixin
from nemo_rl.models.generation.vllm.speculator_runtime import ModelUpdateCoverage
from nemo_rl.models.generation.vllm.vllm_backend import (
    VllmInternalWorkerExtension,
    WeightUpdateFinalizer,
    WeightUpdateTransport,
)


class VllmQuantInternalWorkerExtension(VllmInternalWorkerExtension):
    _QUANT_AMAX_SUFFIXES = (
        "input_quantizer._amax",
        "k_bmm_quantizer._amax",
        "v_bmm_quantizer._amax",
    )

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

    @contextmanager
    def _weight_update_lifecycle(
        self, transport: WeightUpdateTransport
    ) -> Iterator[WeightUpdateFinalizer]:
        """Scope fake-quant amax loading to one refit across all packets."""
        if self._is_real_quant_model():
            with super()._weight_update_lifecycle(transport) as finalize:
                yield finalize
            return
        with self._patch_named_parameters_to_include_buffers(self.model_runner.model):
            with super()._weight_update_lifecycle(transport) as finalize:
                yield finalize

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
    def _patch_named_parameters_to_include_buffers(
        self, model: torch.nn.Module
    ) -> Iterator[None]:
        """Expose scalar activation amax buffers to native loaders for one refit.

        Weights arrive pre-folded, so weight-quantizer buffers are skipped.
        The first load replaces the previous range; later contributions to a
        fused quantizer take the maximum across packets.
        """
        seen: set[int] = set()
        event: torch.cuda.Event | None = None
        missing = object()

        @torch.no_grad()
        def amax_loader(
            param: torch.Tensor, loaded_weight: torch.Tensor, *args: Any, **kwargs: Any
        ) -> bool | None:
            nonlocal event
            if loaded_weight.numel() != 1:
                raise ValueError("Fake-quant refit requires scalar activation amax")
            # Collective packets can load on alternating CUDA streams.
            stream = torch.cuda.current_stream(param.device) if param.is_cuda else None
            if stream is not None:
                if event is None:
                    event = torch.cuda.Event()
                else:
                    stream.wait_event(event)
            incoming = loaded_weight.to(
                device=param.device, dtype=param.dtype
            ).reshape_as(param)
            if id(param) in seen:
                param.copy_(torch.maximum(param, incoming))
            else:
                param.copy_(incoming)
                seen.add(id(param))
            if stream is not None:
                event.record(stream)
            return True if kwargs.get("return_success", False) else None

        with ExitStack() as cleanup:

            def patch_attribute(obj: Any, name: str, value: Any) -> None:
                original = vars(obj).get(name, missing)
                setattr(obj, name, value)
                if original is missing:
                    cleanup.callback(delattr, obj, name)
                else:
                    cleanup.callback(setattr, obj, name, original)

            def patch_named_parameters(module: torch.nn.Module) -> None:
                original_named_parameters = module.named_parameters

                def named_parameters(
                    owner: torch.nn.Module,
                    prefix: str = "",
                    recurse: bool = True,
                    remove_duplicate: bool = True,
                ) -> Iterator[tuple[str, torch.Tensor]]:
                    yielded: set[int] = set()
                    for name, param in original_named_parameters(
                        prefix=prefix,
                        recurse=recurse,
                        remove_duplicate=remove_duplicate,
                    ):
                        yielded.add(id(param))
                        yield name, param
                    for name, buf in owner.named_buffers(
                        prefix=prefix,
                        recurse=recurse,
                        remove_duplicate=remove_duplicate,
                    ):
                        if name.endswith(self._QUANT_AMAX_SUFFIXES) and (
                            not remove_duplicate or id(buf) not in yielded
                        ):
                            yielded.add(id(buf))
                            yield name, buf

                patch_attribute(
                    module,
                    "named_parameters",
                    types.MethodType(named_parameters, module),
                )

            attached: set[int] = set()
            for module in model.modules():
                for name, quantizer in module.named_children():
                    if not f"{name}._amax".endswith(self._QUANT_AMAX_SUFFIXES):
                        continue
                    buf = quantizer._buffers.get("_amax")
                    if buf is None:
                        continue
                    if buf.numel() != 1:
                        raise ValueError(
                            "Fake-quant refit requires scalar activation amax"
                        )
                    if id(buf) not in attached:
                        patch_attribute(buf, "weight_loader", amax_loader)
                        attached.add(id(buf))
                    aliases = [f"{name}._amax"]
                    if name.endswith("input_quantizer"):
                        weight_name = f"{name.removesuffix('input_quantizer')}weight"
                        if isinstance(getattr(module, weight_name, None), torch.Tensor):
                            # Packed expert mapping includes the weight's full name.
                            aliases.append(f"{weight_name}_input_quantizer._amax")
                    for alias in aliases:
                        existing = getattr(module, alias, missing)
                        if existing is not missing and existing is not buf:
                            raise ValueError(
                                f"Conflicting quantizer buffer alias: {alias}"
                            )
                        if existing is missing:
                            patch_attribute(module, alias, buf)
            for module in (model, *model.children()):
                patch_named_parameters(module)
            yield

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

        remapped_weights = []
        for name, weight in weights:
            if name.endswith(self._QUANT_AMAX_SUFFIXES):
                if weight.numel() != 1:
                    raise ValueError("Fake-quant refit requires scalar activation amax")
                # Expert loaders classify 3-D tensors as packed weights.
                weight = weight.reshape(())
            for suffix in self._QUANT_AMAX_SUFFIXES:
                if (
                    "_bmm_quantizer" in suffix
                    and name.endswith(suffix)
                    and not name.endswith(f".attn.{suffix}")
                ):
                    name = f"{name[: -len(suffix)]}attn.{suffix}"
                    break
            remapped_weights.append((name, weight))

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
