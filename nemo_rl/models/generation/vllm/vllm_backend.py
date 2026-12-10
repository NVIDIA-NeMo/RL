# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import gc
import logging
import os
import re
import socket
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import Any, Literal, Optional, Protocol

import torch
import zmq
from torch.distributed._tensor import Shard

from nemo_rl.models.generation.vllm.checkpoint_engine import (
    VllmCheckpointEngineMixin,
    preinit_nixl_from_vllm_config,
    resolve_rollout_rank,
)
from nemo_rl.models.generation.vllm.config import REFITTABLE_FP8_KV_CACHE_DTYPES
from nemo_rl.models.generation.vllm.draft_utils import (
    DRAFT_DISABLE_MODULE_SHARING_ENV,
    _assert_drafter_owns_modules,
    _draft_owns_speculator,
    _is_full_draft_stream,
    _validate_draft_refit_info,
    disable_draft_module_sharing,
)
from nemo_rl.models.generation.vllm.lora_utils import (
    NATIVE_LORA_ADAPTER_ID,
    NativeLoraRefitSettings,
    collect_native_lora,
    native_lora_refit_settings,
)
from nemo_rl.models.generation.vllm.patches import (
    finalize_radio_layerscale_loading,
    prefetch_radio_checkpoint_index,
    radio_layerscale_full_reload,
    uses_identity_radio,
)
from nemo_rl.models.generation.vllm.speculator_runtime import (
    DRAFTER_OWNER_ATTRS,
    DraftRuntimeAdapter,
    ModelUpdateCoverage,
    ModelUpdateManifest,
    SpeculatorRuntimeError,
    find_draft_model,
    is_speculator_type,
)
from nemo_rl.models.generation.vllm.utils import _format_refit_key_error
from nemo_rl.models.policy.utils import (
    IPCProtocol,
    calculate_aligned_size,
    rebuild_cuda_tensor_from_ipc,
)
from nemo_rl.utils.nsys import wrap_with_nvtx_name
from nemo_rl.utils.packed_tensor import packed_broadcast_consumer
from nemo_rl.weight_sync.nccl_reshard_utils import (
    _STR_TO_DTYPE,
    HFToLocalParamMap,
    LocalParamSpec,
    RefitBuilderInterface,
    RefitCtx,
    _extract_layer_prefix,
)

logger = logging.getLogger(__name__)

try:
    import vllm  # noqa: F401
    from vllm.distributed.parallel_state import get_pp_group
    from vllm.v1.worker.gpu_worker import Worker as VllmWorker
except ImportError:
    raise ImportError(
        "vLLM is not installed. Please check that the py_executable in the runtime_env of VllmGenerationWorker "
        "covers the vllm dependency. You may have to update nemo_rl/distributed/ray_actor_environment_registry.py. "
        "This error can also happen if the venv creation was aborted or errored out in the middle. In that case, "
        "please run at least once with the environment variable NRL_FORCE_REBUILD_VENVS=true set to force the rebuild of the environment."
    )


WeightUpdateTransport = Literal["ipc", "collective", "nccl_reshard"]
UnsupportedNativeRefitTransport = Literal["checkpoint_engine", "sparse_delta"]
WeightUpdateFinalizer = Callable[[], None]


if os.environ.get(DRAFT_DISABLE_MODULE_SHARING_ENV) == "1":
    disable_draft_module_sharing()


class IPCWeightManifestError(RuntimeError):
    """An IPC transfer did not match the prepared state-dict manifest."""


def _detach_pending_layerwise_weights(
    model: torch.nn.Module, source_storage_ptrs: set[int]
) -> None:
    """Clone deferred reload weights that still alias a transport buffer.

    vLLM 0.25.1 replays deferred weight-loader arguments during layerwise
    finalization, after NeMo-RL may have reused the source transport buffer.
    """
    if not source_storage_ptrs:
        return

    # Keep reload internals off the normal non-layerwise weight-loading path.
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

    for module in model.modules():
        info = get_layerwise_info(module)
        for _, arguments in info.loaded_weights:
            loaded_weight = arguments.arguments.get("loaded_weight")
            if not isinstance(loaded_weight, torch.Tensor):
                continue
            if loaded_weight.untyped_storage().data_ptr() in source_storage_ptrs:
                arguments.arguments["loaded_weight"] = loaded_weight.clone()


def _abort_layerwise_reload(root: torch.nn.Module) -> None:
    """Restore runtime parameters after an incomplete layerwise reload."""
    from vllm.model_executor.model_loader.reload.layerwise import (
        LOADING_LAYERS,
        _place_kernel_tensors,
        get_layerwise_info,
    )

    if hasattr(root, "_original_do_torchao_reload"):
        root._do_torchao_reload = root._original_do_torchao_reload
    for layer in root.modules():
        info = get_layerwise_info(layer)
        if info.kernel_tensors is not None:
            _place_kernel_tensors(layer, info)
        info.reset()
        LOADING_LAYERS.discard(layer)


def _refresh_hpc_modules_after_layerwise_reload(model: torch.nn.Module) -> None:
    """Rebuild kernel-specific state omitted by vLLM's layerwise finalizer.

    ``HpcModule`` implementations derive runtime state from loaded weights via
    ``process_weights_after_loading``. vLLM 0.25.1 runs that model-wide pass on
    normal loads, but not after a layerwise reload.
    """
    from vllm.model_executor.layers.hpc import HpcModule

    for module in model.modules():
        if isinstance(module, HpcModule):
            module.process_weights_after_loading(model)


def _unquantized_flashinfer_trtllm_modules(
    model: torch.nn.Module,
) -> list[torch.nn.Module]:
    """Return modules that realized the unquantized TRTLLM MoE backend."""
    # Import backend types only when inspecting a constructed vLLM model. The
    # module layout is version-sensitive; on vLLM builds without the oracle
    # package the TRTLLM backend cannot be realized, so absence means no
    # matches rather than an ImportError on every unquantized-model refit.
    try:
        from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
            UnquantizedMoeBackend,
        )
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )
    except ImportError:
        return []

    return [
        module
        for module in model.modules()
        if isinstance(
            quant_method := getattr(module, "quant_method", None),
            UnquantizedFusedMoEMethod,
        )
        and quant_method.unquantized_backend is UnquantizedMoeBackend.FLASHINFER_TRTLLM
    ]


def _reload_target_module_ids(
    reload_targets: Sequence[torch.nn.Module],
) -> set[int]:
    """Return every module covered by the native reload targets."""
    return {id(module) for target in reload_targets for module in target.modules()}


def _process_mxfp8_modules_after_native_reload(
    model: torch.nn.Module, reloaded_module_ids: set[int]
) -> None:
    """Rebuild MXFP8 layouts outside the partial native reload."""
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
        ModelOptMxFp8FusedMoE,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Static,
    )

    for module in model.modules():
        if id(module) in reloaded_module_ids:
            continue
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, ModelOptMxFp8FusedMoE) or (
            isinstance(quant_method, ModelOptLinearMethod)
            and quant_method.spec.weight == kMxfp8Static
        ):
            quant_method.process_weights_after_loading(module)


def _model_uses_unquantized_flashinfer_trtllm(model: torch.nn.Module) -> bool:
    """Return whether a model realized the unquantized TRTLLM MoE backend."""
    return bool(_unquantized_flashinfer_trtllm_modules(model))


class _IPCWeightManifest:
    """Validate an IPC stream against its prepared state-dict manifest."""

    def __init__(self, expected_keys: Iterable[str]) -> None:
        self.expected_keys = set(expected_keys)
        self.loaded_keys: set[str] = set()
        self.errors: list[str] = []

    def validate_batch(self, keys: Sequence[str]) -> set[str] | None:
        batch_keys: set[str] = set()
        duplicate_keys: set[str] = set()
        for key in keys:
            if key in batch_keys:
                duplicate_keys.add(key)
            batch_keys.add(key)
        duplicate_keys.update(self.loaded_keys & batch_keys)
        unexpected_keys = batch_keys - self.expected_keys
        if duplicate_keys:
            self.errors.append(
                _format_refit_key_error("duplicate keys", duplicate_keys)
            )
        if unexpected_keys:
            self.errors.append(
                _format_refit_key_error("unexpected keys", unexpected_keys)
            )
        return None if self.errors else batch_keys

    def record_loaded(self, keys: set[str]) -> None:
        self.loaded_keys.update(keys)

    def record_load_failure(self, error: Exception) -> None:
        message = f"{type(error).__name__}: {error}"
        if len(message) > 512:
            message = message[:512] + " ..."
        self.errors.append(f"weight load failed: {message}")

    def require_complete(self) -> None:
        details = list(self.errors)
        missing_keys = self.expected_keys - self.loaded_keys
        if missing_keys:
            details.append(_format_refit_key_error("missing keys", missing_keys))
        if details:
            raise IPCWeightManifestError("; ".join(details))


class _ReloadWeightPreparer(Protocol):
    """Turn transport batches into reload-safe checkpoint tensors.

    Tensors returned by ``process`` must not reference the transport's receive
    buffer (IPC allocation or collective receive buffer), because it is reused
    for the next batch.
    """

    def reset(self) -> None: ...

    def process(
        self, weights: list[tuple[str, torch.Tensor]]
    ) -> list[tuple[str, torch.Tensor]]: ...

    def finish(self) -> None: ...


class NixlVllmWorker(VllmWorker):
    """vLLM worker that establishes NIXL/UCX before vLLM initialization."""

    def __new__(cls, vllm_config: Any, *args: Any, **kwargs: Any) -> "NixlVllmWorker":
        worker = super().__new__(cls)
        worker._nrl_nixl_preinit_agent = preinit_nixl_from_vllm_config(vllm_config)
        return worker


def fix_gemma3_vision_weight_name(key: str) -> str:
    """Re-insert the `vision_model` segment into Gemma3 vision-tower weights.

    When performing refit, the vision-tower weight paths are flattened. This unflattens them.
    """
    return re.sub(
        r"vision_tower\.(?!vision_model\.)", "vision_tower.vision_model.", key
    )


_GEMMA4_UNIFIED_MULTIMODAL_WEIGHT_MARKERS = (
    "model.embed_vision.",
    "model.embed_audio.",
)


def _is_gemma4_unified_text_only(model_config: Any) -> bool:
    """Return whether a vLLM model is a text-only Gemma 4 Unified model."""
    multimodal_config = getattr(model_config, "multimodal_config", None)
    return (
        "Gemma4UnifiedForConditionalGeneration" in model_config.architectures
        and multimodal_config is not None
        and multimodal_config.language_model_only
    )


def _filter_gemma4_unified_multimodal_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Drop frozen Gemma 4 Unified vision and audio embedder weights."""
    return (
        (key, weight)
        for key, weight in weights
        if not key.startswith(_GEMMA4_UNIFIED_MULTIMODAL_WEIGHT_MARKERS)
    )


def _tied_embedding_aliases(model: torch.nn.Module | None) -> dict[str, str]:
    """Return vLLM's ``{alias qualname: canonical qualname}`` for tied embeddings.

    Uses vLLM's own detector so this set is exactly what ``AutoWeightsLoader``
    skips. Empty on a vLLM without the helper, which also has no alias check,
    so the filter below becomes a no-op there. Also empty for a stand-in that
    is not a module tree (a bare ``load_weights`` callable), which has no tied
    embeddings for the detector to walk.
    """
    if model is None or not hasattr(model, "named_modules"):
        return {}
    try:
        from vllm.model_executor.models.utils import _get_tied_embedding_params
    except ImportError:
        return {}
    return _get_tied_embedding_params(model)


def _drop_tied_embedding_aliases(
    weights: Iterable[tuple[str, torch.Tensor]],
    aliases: Mapping[str, str],
    mapper: Any | None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Drop checkpoint weights that vLLM would skip as tied-embedding aliases.

    vLLM 0.29's ``AutoWeightsLoader`` skips e.g. ``lm_head.weight`` when it is
    tied to the input embedding and then asserts that the canonical embedding
    weight was loaded in the *same* ``load_weights`` call
    (vllm-project/vllm#51665). Refit streams weights in transport-sized
    batches, so the two routinely arrive in different calls and every refit of
    a tied-embedding model died with ``'lm_head.weight' was skipped because it
    is tied to 'model.embed_tokens.weight' ... was not found in the
    checkpoint``. The alias never loads anything, so dropping it up front is
    lossless. ``mapper`` is the model's ``hf_to_vllm_mapper`` (if any): the
    alias set is keyed by vLLM parameter names while refit sends checkpoint
    names, and the loader applies the same mapper before its check.
    """
    if not aliases:
        yield from weights
        return
    for name, weight in weights:
        mapped = mapper._map_name(name) if mapper is not None else name
        if mapped is not None and mapped in aliases:
            continue
        yield name, weight


def _read_mtp_layer_weights_from_checkpoint(
    model_path: str, mtp_layer_indices: set[int]
) -> list[tuple[str, torch.Tensor]]:
    """Read only the MTP draft layer weights from a sharded HF safetensors checkpoint.

    Uses the checkpoint's ``model.safetensors.index.json`` to open only the
    shards that contain the requested transformer layer indices, so the
    multi-terabyte base-model weights are never read from disk.

    Args:
        model_path: Path to the HF checkpoint directory.
        mtp_layer_indices: Transformer layer indices belonging to the MTP module(s).

    Returns:
        A list of ``(weight_name, tensor)`` pairs for the requested layers, with
        tensors on CPU.
    """
    import json

    from safetensors import safe_open

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    with open(index_path) as f:
        weight_map = json.load(f)["weight_map"]

    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    shard_to_names: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        match = layer_re.search(name)
        is_mtp_namespace = "mtp" in name.split(".")
        is_trailing_mtp_layer = (
            match is not None and int(match.group(1)) in mtp_layer_indices
        )
        if is_mtp_namespace or is_trailing_mtp_layer:
            shard_to_names.setdefault(shard, []).append(name)

    weights: list[tuple[str, torch.Tensor]] = []
    for shard, names in shard_to_names.items():
        with safe_open(
            os.path.join(model_path, shard), framework="pt", device="cpu"
        ) as reader:
            for name in names:
                weights.append((name, reader.get_tensor(name)))
    return weights


class VllmReshardParamSpecCollection:
    """Stateless factories for vLLM's nccl_reshard receive hooks."""

    @staticmethod
    def _direct_param_spec(
        vllm_param: torch.Tensor,
        wire_dtype: torch.dtype,
    ) -> LocalParamSpec:
        """Receive into the destination storage captured when the map is built."""
        return LocalParamSpec(base=vllm_param.data, wire_dtype=wire_dtype)

    @staticmethod
    def _default_staged_param_spec(
        vllm_param: torch.Tensor,
        merged_slice: tuple[slice, ...] | None,
        wire_dtype: torch.dtype,
    ) -> LocalParamSpec:
        """Stage a canonical weight and copy it into the current destination storage."""

        def pre(_base: torch.Tensor) -> RefitCtx:
            region = (
                vllm_param.data
                if merged_slice is None
                else vllm_param.data[merged_slice]
            )
            return RefitCtx(
                buf=torch.empty_like(region, dtype=wire_dtype),
                extra={"region": region},
            )

        def post(ctx: RefitCtx) -> None:
            ctx.extra["region"].copy_(ctx.buf)

        return LocalParamSpec(
            base=vllm_param, pre=pre, post=post, wire_dtype=wire_dtype
        )

    @staticmethod
    def _trtllm_grouped_expert_spec(
        param_info: dict[str, Any],
        wire_dtype: torch.dtype,
        *,
        refit_comm_groups: dict[int, Any] | None,
        device: torch.device,
        registered_vllm_name: str | None,
        load_weights: Callable[[Iterable[tuple[str, torch.Tensor]]], set[str] | None],
    ) -> LocalParamSpec:
        """Stage EP-local expert weights for the native vLLM weight loader."""
        unsupported_shards = [
            placement.dim
            for placement in param_info["dst_placements"]
            if isinstance(placement, Shard) and placement.dim != 0
        ]
        if unsupported_shards:
            raise ValueError(
                "BF16 FlashInfer TRTLLM nccl_reshard refit requires "
                "expert-parallel destination shards; unsupported tensor shard "
                f"dimensions {unsupported_shards} for {param_info['name']!r}"
            )

        dst_mesh = param_info["dst_mesh_info"]
        mesh_tensor = getattr(dst_mesh, "mesh", None)
        if mesh_tensor is None:
            mesh_tensor = getattr(dst_mesh, "_mesh", None)
        if mesh_tensor is None:
            raise ValueError(
                "Destination DeviceMesh does not expose mesh ranks for "
                f"{param_info['name']!r}"
            )
        ep_size = 1
        for mesh_dim, placement in enumerate(param_info["dst_placements"]):
            if isinstance(placement, Shard) and placement.dim == 0:
                ep_size *= int(mesh_tensor.shape[mesh_dim])
        num_global_experts = int(param_info["global_shape"][0])
        # The staged expert range uses torch.chunk semantics while vLLM
        # places experts with a balanced split; the two agree only when
        # the expert count divides evenly, so reject the uneven case
        # instead of silently loading experts onto the wrong ranks.
        if ep_size > 0 and num_global_experts % ep_size != 0:
            raise ValueError(
                "BF16 FlashInfer TRTLLM nccl_reshard refit requires "
                "the global expert count to divide evenly across EP ranks; "
                f"got {num_global_experts} experts over {ep_size} ranks for "
                f"{param_info['name']!r}"
            )

        # prepare defers this factory until refit communicators are initialized.
        assert refit_comm_groups is not None
        rank = refit_comm_groups[param_info.get("pp_stage", 0)].rank
        if registered_vllm_name is None:
            raise ValueError(
                "BF16 FlashInfer TRTLLM nccl_reshard refit resolved an "
                f"unregistered vLLM parameter for {param_info['name']!r}"
            )
        from nemo_rl.weight_sync.xferdtensor_python import local_shard_slices

        local_slices = local_shard_slices(param_info, rank)
        local_shape = tuple(
            global_size
            if shard_slice.start is None
            else shard_slice.stop - shard_slice.start
            for global_size, shard_slice in zip(
                param_info["global_shape"], local_slices, strict=True
            )
        )
        expert_start = 0 if local_slices[0].start is None else local_slices[0].start
        grouped_proj = param_info["grouped_expert_proj"]
        expert_prefix = param_info["name"].rsplit(f".{grouped_proj}.weight", 1)[0]
        expected_loaded_names = {
            registered_vllm_name,
            registered_vllm_name.replace(".routed_experts.", "."),
        }

        def pre(_base: None) -> RefitCtx:
            return RefitCtx(
                buf=torch.empty(local_shape, dtype=wire_dtype, device=device)
            )

        def post(ctx: RefitCtx) -> None:
            weights = [
                (
                    f"{expert_prefix}.{expert_start + local_idx}.{grouped_proj}.weight",
                    expert_weight,
                )
                for local_idx, expert_weight in enumerate(ctx.buf.unbind(0))
            ]
            loaded_names = load_weights(weights)
            # AutoWeightsLoader reports the fused destination parameter,
            # not each per-expert HF source name.
            if loaded_names is not None and expected_loaded_names.isdisjoint(
                loaded_names
            ):
                raise RuntimeError(
                    "BF16 FlashInfer TRTLLM nccl_reshard refit failed to "
                    "load fused expert destination; expected one of "
                    f"{sorted(expected_loaded_names)!r}, "
                    f"vLLM reported {sorted(loaded_names)!r}"
                )

        return LocalParamSpec(base=None, pre=pre, post=post, wire_dtype=wire_dtype)

    @staticmethod
    def _mxfp8_receiver_quant_spec(
        value_param: torch.Tensor,
        scale_param: torch.Tensor,
        merged_slice: tuple[slice, ...] | None,
        wire_dtype: torch.dtype,
    ) -> LocalParamSpec:
        """Quantize a received weight and commit its MXFP8 values and scales."""

        def pre(_base: torch.Tensor) -> RefitCtx:
            value_region = (
                value_param.data
                if merged_slice is None
                else value_param.data[merged_slice]
            )
            scale_region = (
                scale_param.data
                if merged_slice is None
                else scale_param.data[merged_slice]
            )
            return RefitCtx(
                buf=torch.empty_like(value_region, dtype=wire_dtype),
                extra={"value_region": value_region, "scale_region": scale_region},
            )

        def post(ctx: RefitCtx) -> None:
            # Load the optional vLLM quantizer only for MXFP8 storage.
            from nemo_rl.models.generation.vllm.quantization.fp8 import (
                quantize_mxfp8_weight,
            )

            value, scale = quantize_mxfp8_weight(ctx.buf)
            ctx.extra["value_region"].copy_(value)
            ctx.extra["scale_region"].copy_(scale)

        return LocalParamSpec(
            base=value_param.data, pre=pre, post=post, wire_dtype=wire_dtype
        )

    @staticmethod
    def _blockwise_fp8_receiver_quant_spec(
        value_param: torch.Tensor,
        scale_param: torch.Tensor,
        merged_slice: tuple[slice, ...] | None,
        block_size: tuple[int, int],
        wire_dtype: torch.dtype,
    ) -> LocalParamSpec:
        """Quantize a received weight and commit its blockwise FP8 values and scales."""
        scale_slice = None
        if merged_slice is not None:
            # Example: w13_weight [E=8, 2048, 4096], blocks [128, 128],
            # and gate slice [:, 0:1024, :] into scales [8, 16, 32].
            axis = value_param.ndim - 2  # 3 - 2 = 1: intermediate dimension.
            rows = merged_slice[axis]  # Weight rows 0:1024.
            scale_slices = list(merged_slice)  # [:, 0:1024, :].
            scale_slices[axis] = slice(
                rows.start // block_size[0], rows.stop // block_size[0]
            )  # Scale rows 0:8 (up uses 8:16).
            scale_slice = tuple(scale_slices)  # [:, 0:8, :], shape [8, 8, 32].

        def pre(_base: torch.Tensor) -> RefitCtx:
            value_region = (
                value_param.data
                if merged_slice is None
                else value_param.data[merged_slice]
            )
            scale_region = (
                scale_param.data
                if scale_slice is None
                else scale_param.data[scale_slice]
            )
            return RefitCtx(
                buf=torch.empty_like(value_region, dtype=wire_dtype),
                extra={"value_region": value_region, "scale_region": scale_region},
            )

        def post(ctx: RefitCtx) -> None:
            # Load the optional vLLM quantizer only for blockwise FP8 storage.
            from nemo_rl.models.generation.vllm.quantization.fp8 import (
                cast_tensor_to_fp8_blockwise,
            )

            if ctx.buf.ndim == 2:
                value, scale = cast_tensor_to_fp8_blockwise(ctx.buf, block_size)
                scale = scale.squeeze(-1)
            else:  # ndim == 3: grouped experts.
                # Blocks never straddle experts, so one cast covers the group.
                num_experts, rows, cols = ctx.buf.shape
                value, scale = cast_tensor_to_fp8_blockwise(
                    ctx.buf.reshape(num_experts * rows, cols), block_size
                )
                value = value.reshape(num_experts, rows, cols)
                scale = scale.reshape(
                    num_experts, rows // block_size[0], cols // block_size[1]
                )
            ctx.extra["value_region"].copy_(value)
            ctx.extra["scale_region"].copy_(scale)

        return LocalParamSpec(
            base=value_param.data, pre=pre, post=post, wire_dtype=wire_dtype
        )


class VllmInternalWorkerExtension(RefitBuilderInterface):
    # Per-PP-stage refit groups, None until init_nccl_reshard_comm_group builds them.
    # Declared rather than sprung into existence so a rebuild can release the previous
    # ones without probing, matching AbstractPolicyWorker.model_update_group. None and
    # not {} because a mutable class-level default is shared by every instance.
    pp_comm_groups: Optional[dict[int, Any]] = None
    # False for a checkpoint-loaded static MTP drafter; True only when the
    # trainer exports MTP weights in every policy refit stream.
    _mtp_drafter_weights_from_refit: bool = True
    # Each worker reports a missing drafter for a co-trained MTP head at most once.
    _warned_missing_mtp_drafter: bool = False
    # Each worker logs the Gemma 4 Unified multimodal filtering at most once.
    _logged_gemma4_unified_drop: bool = False
    _sparse_delta_applier: Any = None
    _draft_runtime_adapter: DraftRuntimeAdapter | None = None
    _model_update_manifest: ModelUpdateManifest | None = None
    _refit_unusable_reason: str | None = None
    _nrl_named_parameters: dict[str, torch.nn.Parameter]
    _nrl_mxfp8_linear_reload_roots: tuple[torch.nn.Module, ...] | None = None
    hf_to_local_param_map: HFToLocalParamMap
    _nrl_layerwise_reload_active: bool = False
    # Initialization detaches parameters, so any later failure leaves this
    # worker unsafe to reuse. Keep the original failure for the worker lifetime.
    _nrl_layerwise_reload_failure: BaseException | None = None
    # None until init_collective builds it. Declared so a rebuild can release the
    # previous group without probing for the attribute's existence.
    model_update_group: Any = None

    def _native_lora_refit_settings(self) -> NativeLoraRefitSettings | None:
        """Return adapter settings when this worker is configured for native refit."""
        model_runner = getattr(self, "model_runner", None)
        if model_runner is None:
            return None
        return native_lora_refit_settings(model_runner.vllm_config)

    def install_ple_ngram_context_fix(self) -> str:
        """Keep PLE n-gram context in sync with GPU-side decode tokens.

        The vLLM async scheduler can expose ``-1`` output placeholders through
        ``RequestState.all_token_ids`` even though ``input_batch.input_ids``
        already contains the sampled token being decoded. a PLE-based model's n-gram embedding
        must therefore roll its short token history from the actual model
        inputs instead of rereading those placeholder slots.
        """
        import types

        model_runner = self.model_runner
        if getattr(model_runner, "uses_ngram_embedding", False) and hasattr(
            model_runner, "_prepare_ngram_context"
        ):
            original_prepare = model_runner._prepare_ngram_context

            def _prepare_v1_ngram_context(model_runner, num_reqs, num_reqs_padded):
                # Preserve the official CPU path as the fallback for prefill,
                # prefix-cache hits, and discontinuous request positions.
                context = original_prepare(num_reqs, num_reqs_padded)
                if num_reqs == 0:
                    return context

                history = getattr(model_runner, "_nrl_ngram_history", None)
                if history is None:
                    history = torch.full(
                        (model_runner.max_num_reqs, model_runner.ngram_context_len),
                        model_runner.ngram_eos_token_id,
                        dtype=torch.int32,
                        device=model_runner.device,
                    )
                    history_end = torch.full(
                        (model_runner.max_num_reqs,),
                        -1,
                        dtype=torch.int64,
                        device=model_runner.device,
                    )
                    model_runner._nrl_ngram_history = history
                    model_runner._nrl_ngram_history_end = history_end
                    model_runner._nrl_ngram_history_slots = {}
                else:
                    history_end = model_runner._nrl_ngram_history_end

                slots = model_runner._nrl_ngram_history_slots
                live_req_ids = set(model_runner.input_batch.req_id_to_index)
                for stale_req_id in set(slots).difference(live_req_ids):
                    del slots[stale_req_id]
                used_slots = set(slots.values())
                free_slots = iter(
                    slot
                    for slot in range(model_runner.max_num_reqs)
                    if slot not in used_slots
                )
                req_ids = model_runner.input_batch.req_ids[:num_reqs]
                for req_id in req_ids:
                    if req_id not in slots:
                        slot = next(free_slots)
                        slots[req_id] = slot
                        history_end[slot] = -1

                slot_indices = torch.tensor(
                    [slots[req_id] for req_id in req_ids],
                    dtype=torch.int64,
                    device=model_runner.device,
                )
                context_end = torch.as_tensor(
                    model_runner.input_batch.num_computed_tokens_cpu[:num_reqs],
                    dtype=torch.int64,
                    device=model_runner.device,
                )
                cached = history.index_select(0, slot_indices)
                sequential = history_end.index_select(0, slot_indices) == context_end
                base_history = torch.where(
                    sequential.unsqueeze(1), cached, context[:num_reqs]
                )
                context[:num_reqs].copy_(base_history)

                query_starts = model_runner.query_start_loc.gpu[:num_reqs].long()
                query_ends = model_runner.query_start_loc.gpu[1 : num_reqs + 1].long()
                query_lengths = query_ends - query_starts
                offsets = torch.arange(
                    -model_runner.ngram_context_len,
                    0,
                    dtype=torch.int64,
                    device=model_runner.device,
                )
                relative = query_lengths.unsqueeze(1) + offsets
                query_indices = query_starts.unsqueeze(1) + relative.clamp_min(0)
                query_indices.clamp_max_(model_runner.input_ids.gpu.numel() - 1)
                query_tokens = model_runner.input_ids.gpu[query_indices]
                history_indices = (model_runner.ngram_context_len + relative).clamp(
                    0, model_runner.ngram_context_len - 1
                )
                history_tokens = base_history.gather(1, history_indices)
                next_history = torch.where(
                    relative >= 0, query_tokens, history_tokens
                ).to(history.dtype)
                history.index_copy_(0, slot_indices, next_history)
                history_end.index_copy_(0, slot_indices, context_end + query_lengths)
                return context

            model_runner._prepare_ngram_context = types.MethodType(
                _prepare_v1_ngram_context, model_runner
            )
            return f"v1:{type(model_runner).__module__}.{type(model_runner).__name__}"

        model_state = getattr(model_runner, "model_state", None)
        if model_state is None or not getattr(
            model_state, "uses_ngram_embedding", False
        ):
            return (
                "not-installed:"
                f"runner={type(model_runner).__module__}.{type(model_runner).__name__},"
                f"state={type(model_state).__module__}.{type(model_state).__name__}"
            )

        def _prepare_ngram_context(model_state, input_batch, req_states):
            num_reqs = input_batch.num_reqs
            num_reqs_padded = input_batch.num_reqs_after_padding
            context = model_state.ngram_context[:num_reqs_padded]
            context.fill_(model_state.ngram_eos_token_id)
            if num_reqs == 0:
                return context

            request_indices = input_batch.idx_mapping[:num_reqs].long()
            context_end = req_states.num_computed_tokens.gpu[request_indices].long()

            history = getattr(model_state, "_nrl_ngram_history", None)
            if history is None:
                history = torch.full_like(
                    model_state.ngram_context, model_state.ngram_eos_token_id
                )
                history_end = torch.full(
                    (model_state.max_num_reqs,),
                    -1,
                    dtype=torch.int64,
                    device=model_state.device,
                )
                model_state._nrl_ngram_history = history
                model_state._nrl_ngram_history_end = history_end
                model_state._nrl_ngram_history_req_ids = {}
            else:
                history_end = model_state._nrl_ngram_history_end

            history_req_ids = model_state._nrl_ngram_history_req_ids
            for req_id, request_index in zip(
                input_batch.req_ids[:num_reqs],
                input_batch.idx_mapping_np[:num_reqs],
                strict=True,
            ):
                request_index = int(request_index)
                if history_req_ids.get(request_index) != req_id:
                    history_end[request_index] = -1
                    history_req_ids[request_index] = req_id

            token_indices = context_end.unsqueeze(1) + model_state.ngram_context_offsets
            valid_tokens = token_indices >= 0
            token_indices.clamp_min_(0)
            fallback = req_states.all_token_ids.gpu[
                request_indices.unsqueeze(1), token_indices
            ]
            fallback = torch.where(
                valid_tokens,
                fallback,
                fallback.new_full((), model_state.ngram_eos_token_id),
            )

            cached = history.index_select(0, request_indices)
            sequential = history_end.index_select(0, request_indices) == context_end
            base_history = torch.where(sequential.unsqueeze(1), cached, fallback)
            context[:num_reqs].copy_(base_history)

            query_starts = input_batch.query_start_loc[:num_reqs].long()
            query_ends = input_batch.query_start_loc[1 : num_reqs + 1].long()
            query_lengths = query_ends - query_starts
            relative = query_lengths.unsqueeze(1) + model_state.ngram_context_offsets
            query_indices = query_starts.unsqueeze(1) + relative.clamp_min(0)
            query_indices.clamp_max_(input_batch.input_ids.numel() - 1)
            query_tokens = input_batch.input_ids[query_indices]
            history_indices = (model_state.ngram_context_len + relative).clamp(
                0, model_state.ngram_context_len - 1
            )
            history_tokens = base_history.gather(1, history_indices)
            next_history = torch.where(relative >= 0, query_tokens, history_tokens).to(
                history.dtype
            )
            history.index_copy_(0, request_indices, next_history)
            history_end.index_copy_(0, request_indices, context_end + query_lengths)
            return context

        model_state._prepare_ngram_context = types.MethodType(
            _prepare_ngram_context, model_state
        )
        return f"v2:{type(model_state).__module__}.{type(model_state).__name__}"

    def _get_named_parameters(self) -> dict[str, torch.nn.Parameter]:
        params = getattr(self, "_nrl_named_parameters", None)
        if params is None:
            params = dict(self.model_runner.model.named_parameters())
            self._nrl_named_parameters = params
        return params

    def _get_mxfp8_linear_reload_roots(self) -> tuple[torch.nn.Module, ...]:
        roots = self._nrl_mxfp8_linear_reload_roots
        if roots is None:
            # Test doubles may omit model_runner or its model. Skip the cache
            # until a real model exists so a later scan still finds its roots.
            model = getattr(getattr(self, "model_runner", None), "model", None)
            modules = getattr(model, "modules", None)
            if modules is None:
                return ()
            # Only modules with a linear kernel can be native MXFP8. Filter first
            # so models without one never import the vLLM-heavy fp8 module.
            candidates = [
                module
                for module in modules()
                if getattr(getattr(module, "quant_method", None), "kernel", None)
                is not None
            ]
            roots = ()
            if candidates:
                from nemo_rl.models.generation.vllm.quantization.fp8 import (
                    uses_native_mxfp8_linear_refit,
                )

                roots = tuple(
                    module
                    for module in candidates
                    if uses_native_mxfp8_linear_refit(module)
                )
            if roots:
                # The GB200 MXFP8 functional test greps this line.
                kernels = sorted(
                    {type(root.quant_method.kernel).__name__ for root in roots}
                )
                print(
                    f"NRL_MXFP8_NATIVE_LINEAR_REFIT kernels={','.join(kernels)} "
                    f"modules={len(roots)}"
                )
            self._nrl_mxfp8_linear_reload_roots = roots
        return roots

    def _load_full_hf_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str] | None:
        """Load HF weights and detach any deferred reload tensors from transport storage.

        Returns the set of weight names vLLM reported as loaded, or ``None``
        when the model's ``load_weights`` does not report one.
        """
        if not getattr(self, "_nrl_layerwise_reload_active", False):
            return self.model_runner.model.load_weights(weights=weights)

        source_storage_ptrs: set[int] = set()

        def track_source_storage() -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                source_storage_ptrs.add(tensor.untyped_storage().data_ptr())
                yield name, tensor

        load_error: Exception | None = None
        try:
            return self.model_runner.model.load_weights(weights=track_source_storage())
        except Exception as error:
            load_error = error
            raise
        finally:
            try:
                # Native layerwise reload may defer weight_loader calls until all
                # shards for a layer have arrived. NCCL/IPC weights are views into
                # reusable receive buffers that subsequent transfers may overwrite,
                # so clone any pending tensors that alias the current buffer and
                # preserve them until deferred replay consumes them.
                _detach_pending_layerwise_weights(
                    self.model_runner.model, source_storage_ptrs
                )
            except Exception:
                if load_error is None:
                    raise
                logger.exception(
                    "Failed to detach deferred weights after a weight load failure"
                )

    def _load_hf_weights(self, policy_weights: list[tuple[str, torch.Tensor]]) -> None:
        # Unquantized refit does not need the optional FP8 backend imports.
        if getattr(self.model_runner.vllm_config, "quant_config", None) is None:
            self._load_full_hf_weights(policy_weights)
            return

        from nemo_rl.models.generation.vllm.quantization import fp8

        if fp8.is_fp8_model(self.model_runner.vllm_config):
            fp8.load_weights(
                policy_weights,
                self.model_runner,
                model_load_weights=self._load_full_hf_weights,
            )
            return
        self._load_full_hf_weights(policy_weights)

    def _without_tied_embedding_aliases(
        self, policy_weights: list[tuple[str, torch.Tensor]]
    ) -> list[tuple[str, torch.Tensor]]:
        """Drop the tied-embedding aliases vLLM would skip (see module helper)."""
        model = getattr(self.model_runner, "model", None)
        aliases = _tied_embedding_aliases(model)
        if not aliases:
            return policy_weights
        kept = list(
            _drop_tied_embedding_aliases(
                policy_weights, aliases, getattr(model, "hf_to_vllm_mapper", None)
            )
        )
        dropped = len(policy_weights) - len(kept)
        if dropped and not getattr(self, "_logged_tied_alias_drop", False):
            self._logged_tied_alias_drop = True  # pyrefly: ignore[implicitly-defined-attribute]  This class does not define __init__ so assignments like this should be ignored
            logger.info(
                "Refit dropped %d tied-embedding alias weight(s); vLLM ties %s",
                dropped,
                ", ".join(f"{a} -> {c}" for a, c in sorted(aliases.items())),
            )
        return kept

    def _prepare_reload_weight_iterator(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        *,
        skip_fp8_conversion: bool = False,
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Prepare checkpoint-format weights for vLLM's native reload API.

        ``skip_fp8_conversion`` is for real-quant refit, whose weights are already
        in deployment format.
        """
        model_config = self.model_runner.vllm_config.model_config
        if "Gemma3ForConditionalGeneration" in model_config.architectures:
            weights = (
                (fix_gemma3_vision_weight_name(name), weight)
                for name, weight in weights
            )
        if _is_gemma4_unified_text_only(model_config):
            weights = _filter_gemma4_unified_multimodal_weights(weights)
        model = getattr(self.model_runner, "model", None)
        aliases = _tied_embedding_aliases(model)
        if aliases:
            weights = _drop_tied_embedding_aliases(
                weights, aliases, getattr(model, "hf_to_vllm_mapper", None)
            )

        if (
            skip_fp8_conversion
            or getattr(self.model_runner.vllm_config, "quant_config", None) is None
        ):
            return weights

        from nemo_rl.models.generation.vllm.quantization import fp8

        if fp8.is_fp8_model(self.model_runner.vllm_config):
            return fp8.get_quantized_weight_iterator(
                weights,
                self.model_runner,
                refit_with_reload_api=True,
            )
        return weights

    def bind_numa(self) -> bool:
        """Pin this TP worker to its GPU's NUMA-local CPUs/memory.

        Invoked via ``collective_rpc`` on each vLLM TP worker once the engine
        (and CUDA) is up, so the worker's physical GPU id is resolved from its
        local device index (see ``resolve_visible_gpu_id``).
        """
        import torch

        from nemo_rl.distributed.numa_utils import (
            bind_to_gpu_numa,
            resolve_visible_gpu_id,
        )

        gpu_id = resolve_visible_gpu_id(torch.cuda.current_device())
        if gpu_id is None:
            return False
        return bind_to_gpu_numa(gpu_id)

    def init_collective(
        self,
        rank_prefix: int,
        ip: str,
        port: int,
        world_size: int,
        train_world_size: int,
    ) -> None:
        """Initialize the collective communication."""
        from nemo_rl.distributed.refit_watchdog import RELEASE_GRACE_S, release_within
        from nemo_rl.distributed.stateless_process_group import StatelessProcessGroup

        # Place vLLM ranks after all training ranks so all training workers can join
        rank = train_world_size + resolve_rollout_rank(
            rank_prefix, world_size - train_world_size
        )

        # The other half of the pair printed on the train side.
        print(
            f"  refit: collective rendezvous [gen] addr={ip}:{port} "
            f"rank={rank} world_size={world_size} "
            f"train_world_size={train_world_size} prefix={rank_prefix}",
            flush=True,
        )

        # Connect before releasing, for the reason the train side binds before releasing:
        # the rendezvous has a 300s budget and the release may never return at all.
        old_group, self.model_update_group = (
            self.model_update_group,
            StatelessProcessGroup(
                master_address=ip, port=port, rank=rank, world_size=world_size
            ),
        )
        # Rebuilding is the recovery path for a dead generation rank, so this runs more
        # than once per job. Without the release, each rebuild would strand the previous
        # NCCL communicator and its TCPStore for the life of the worker. Bounded, because
        # the peer this is releasing may be frozen rather than dead.
        if old_group is not None:
            release_within(
                old_group.abort,
                RELEASE_GRACE_S,
                "the previous refit communicator",
            )
        # Free cached torch-allocator blocks so NCCL's P2P transport buffers
        # (raw cudaMalloc at comm init) have headroom; otherwise comm_init OOMs
        # on memory-tight shapes (mirror the train side).
        torch.cuda.empty_cache()
        self.model_update_group.init_nccl_communicator(device=self.device)

    def init_nccl_reshard_comm_group(
        self,
        rank_prefix: int,
        pp_ips: list[str],
        pp_ports: list[int],
        pp_size: int,
        train_ranks_per_stage: int,
        sub_world_size: int,
    ) -> None:
        """Bootstrap this gen worker's nccl_reshard bulk-path comm group(s).

        One comm group per PP stage; gen workers join ALL ``pp_size`` groups
        (they need every stage's layers), created in stage order so the train
        ranks (each in only their own stage) unblock deterministically.
        Non-PP is simply ``pp_size == 1`` that contains all the gen ranks.
        """
        from nemo_rl.distributed.refit_watchdog import RELEASE_GRACE_S, release_within
        from nemo_rl.distributed.stateless_process_group import StatelessProcessGroup

        # Through the same helper init_collective uses, and for the same reason: under
        # vLLM's external data parallelism each engine's torch world spans the whole
        # rollout, so get_rank() is ALREADY global and adding rank_prefix on top counts
        # the shard offset twice. The higher shards then get NCCL ranks past the end of
        # the group. Without external DP the two forms agree, which is why this survived:
        # each engine's world is tp x pp, get_rank() indexes within the shard, and the
        # prefix is exactly what is missing.
        #
        # The group is one PP stage: train_ranks_per_stage trainers followed by every gen
        # rank, so the rollout span is sub_world_size - train_ranks_per_stage.
        gen_rank_in_group = train_ranks_per_stage + resolve_rollout_rank(
            rank_prefix, sub_world_size - train_ranks_per_stage
        )

        # Free cached blocks so NCCL P2P buffers have headroom (see init_collective).
        torch.cuda.empty_cache()
        # Aborted before the dict is dropped, not just dereferenced: garbage collecting
        # the handle does not release the NCCL communicator or unbind the TCPStore, so
        # a reshard run would strand one of each per PP stage per recovery. Deferred past
        # the rendezvous below and bounded, for the reason init_collective binds before it
        # releases: these are the split children's parents, and on a frozen peer their
        # abort is the call that never returns.
        stale_groups = list((self.pp_comm_groups or {}).values())
        self.pp_comm_groups = {}
        for stage in range(pp_size):
            # The other half of the pair printed on the train side. A rendezvous that never
            # comes up shows only a 300s connect timeout naming the address, which does not
            # say whether the master never bound it or the two sides disagreed about
            # world_size or rank. These two lines answer that directly.
            print(
                f"  refit: reshard rendezvous [gen] stage={stage} "
                f"addr={pp_ips[stage]}:{pp_ports[stage]} "
                f"rank={gen_rank_in_group} world_size={sub_world_size}",
                flush=True,
            )
            group = StatelessProcessGroup(
                master_address=pp_ips[stage],
                port=pp_ports[stage],
                rank=gen_rank_in_group,
                world_size=sub_world_size,
            )
            group.init_nccl_communicator(device=self.device)
            self.pp_comm_groups[stage] = group

        for previous in stale_groups:
            release_within(
                previous.abort, RELEASE_GRACE_S, "a previous reshard bulk communicator"
            )

        refit_info = getattr(self, "nccl_reshard_refit_info", None)
        if refit_info is not None and self._uses_unquantized_flashinfer_trtllm():
            # TRTLLM expert destinations depend on this worker's rank in each
            # per-PP-stage group, so they cannot be mapped during prepare.
            self.hf_to_local_param_map = self.build_hf_to_local_param_map(refit_info)

    def report_device_id(self) -> str:
        """Retrieve the UUID of the current CUDA device."""
        from nemo_rl.utils.nvml import get_device_uuid

        return get_device_uuid(self.device.index)

    def report_node_hostname(self) -> str:
        """Return the host shared by worker processes on this node."""
        return socket.gethostname()

    def get_zmq_address(self):
        """Get the ZMQ address for the current device."""
        return f"ipc:///tmp/{self.report_device_id()}.sock"

    def maybe_init_zmq(self):
        """Initialize the ZMQ socket if it doesn't exist."""
        if not hasattr(self, "zmq_socket"):
            self.zmq_context = zmq.Context()  # pyrefly: ignore[implicitly-defined-attribute]  This class does not define __init__ so assignments like this should be ignored
            self.zmq_socket = self.zmq_context.socket(  # pyrefly: ignore[implicitly-defined-attribute]  This class does not define __init__ so assignments like this should be ignored
                zmq.REP
            )
            self.zmq_socket.setsockopt(
                zmq.SNDTIMEO, 120000
            )  # set timeout to 120 seconds
            self.zmq_socket.setsockopt(
                zmq.RCVTIMEO, 120000
            )  # set timeout to 120 seconds
            self.zmq_socket.setsockopt(zmq.LINGER, 0)
            self.zmq_socket.connect(self.get_zmq_address())

    def prepare_refit_info(
        self,
        state_dict_info: dict[str, Any],
        serialized_fp8_config: Optional[dict[str, Any]] = None,
    ) -> Optional[list[str]]:
        """Prepare state dict metadata for weight refitting and IPC streaming.

        For co-trained speculative decoding (dspark/dflash/eagle3), the
        trainer-provided ``draft.*`` keys are validated here against the
        drafter's own loadable layout. Combined
        with the per-refit manifests (the IPC path enforces every
        ``state_dict_info`` key exactly once, and the collective path iterates
        ``state_dict_info`` by construction), this proves on every transport
        that the full expected draft key set is delivered.

        Args:
            state_dict_info (dict): A dictionary containing the info for refit.
                e.g. {tensor_name: (shape, dtype)}

        Returns:
            When MXFP8 trainer-side pre-quantization is enabled
            (vllm_cfg.refit_prequantize), the list of parameter names this
            worker will quantize at load time; the trainer quantizes exactly
            these and streams E4M3 data plus *_scale_from_checkpoint scales.
            None otherwise.

        Raises:
            RuntimeError: If the model realizes the unquantized FlashInfer TRTLLM
                MoE backend or a native MXFP8 linear kernel while a co-trained
                MTP drafter is enabled (unsupported by the native layerwise
                refit lifecycle).
        """
        # Reject before storing any refit state. The draft check needs this
        # refit's manifest, so it runs again once the manifest exists.
        self._validate_native_layerwise_refit()
        pp_group = get_pp_group()
        pp_rank = int(getattr(pp_group, "rank_in_group", 0))
        pp_size = int(getattr(pp_group, "world_size", 1))
        spec_config = getattr(self.model_runner.vllm_config, "speculative_config", None)
        speculator_type = getattr(spec_config, "method", None)
        self._draft_runtime_adapter = None
        if is_speculator_type(speculator_type):
            self._draft_runtime_adapter = DraftRuntimeAdapter.resolve(
                self.model_runner,
                speculator_type=speculator_type,
                vllm_version=vllm.__version__,
                pp_rank=pp_rank,
                pp_size=pp_size,
            )
        elif any(name.startswith("draft.") for name in state_dict_info):
            raise SpeculatorRuntimeError(
                f"draft weights require a supported speculator_type, got "
                f"{speculator_type!r} with vLLM={vllm.__version__}"
            )

        draft_owner_ranks = (
            self._draft_runtime_adapter.owner_ranks
            if self._draft_runtime_adapter is not None
            else ()
        )
        self._model_update_manifest = ModelUpdateManifest.from_state_dict_info(
            state_dict_info,
            target_owner_ranks=tuple(range(pp_size)),
            draft_owner_ranks=draft_owner_ranks,
        )
        self._reject_native_refit_of_trtllm_moe_draft()
        if uses_identity_radio(self.model_runner.model):
            prefetch_radio_checkpoint_index(self.model_config)
        self.state_dict_info = state_dict_info  # pyrefly: ignore[implicitly-defined-attribute]  This class does not define __init__ so assignments like this should be ignored
        _validate_draft_refit_info(
            self.model_runner,
            self._get_drafter_model(),
            self._speculative_method(),
            state_dict_info,
        )

        # Non-FP8 runs serialize no FP8 config; skip the fp8 module (and its
        # heavyweight vLLM imports) entirely so quant backends stubbed without
        # the full vLLM surface can still prepare refit info.
        if serialized_fp8_config is None:
            return None

        from nemo_rl.models.generation.vllm.quantization import fp8

        fp8.install_fp8_config(serialized_fp8_config)
        fp8.set_refit_manifest_names(set(state_dict_info))
        if not (
            fp8.global_fp8_config is not None
            and fp8.global_fp8_config.is_mx
            and fp8.global_fp8_config.refit_prequantize
            and fp8.is_fp8_model(self.model_runner.vllm_config)
        ):
            return None
        return [
            name
            for name in state_dict_info
            if fp8._is_fp8_weight(name, self.model_runner.model)
        ]

    def prepare_sparse_delta_refit_info(
        self, state_dict_info: dict[str, tuple[tuple[int, ...], torch.dtype]]
    ) -> list[str]:
        """Reserve scratch space and report weights that require overwrite."""
        self._reject_unsupported_native_refit("sparse_delta")
        applier = self._get_sparse_delta_applier()
        return sorted(applier.discover_native_skips(state_dict_info))

    def _uses_fp8_kv_cache(self) -> bool:
        """Return whether this worker owns separately refittable FP8 KV scales."""
        vllm_config = getattr(self.model_runner, "vllm_config", None)
        cache_config = getattr(vllm_config, "cache_config", None)
        kv_cache_dtype = getattr(cache_config, "cache_dtype", None)
        if kv_cache_dtype is None:
            return False
        kv_cache_dtype = str(kv_cache_dtype).lower()
        return kv_cache_dtype in REFITTABLE_FP8_KV_CACHE_DTYPES

    @staticmethod
    def _split_policy_and_draft_weights(
        weights: list[tuple[str, torch.Tensor]],
    ) -> tuple[list[tuple[str, torch.Tensor]], list[tuple[str, torch.Tensor]]]:
        """Split trainer-owned draft weights from policy weights.

        This path is only used for the Eagle3 online-training flow, where the
        trainer exports draft parameters under a `draft.` prefix before sending
        them to vLLM. MTP parameters do not use the `draft.` prefix; they remain
        in the policy stream and are forwarded separately by
        ``_maybe_refit_mtp_drafter``.
        The "draft." prefix is added here https://github.com/isomap/RL/blob/d3a5e1396d00f82fb888d9ec6800687a23bb4017/nemo_rl/models/policy/workers/megatron_policy_worker.py#L967-L997
        """
        policy_weights = []
        draft_weights = []
        for key, tensor in weights:
            if key.startswith("draft."):
                draft_weights.append((key.removeprefix("draft."), tensor))
            else:
                policy_weights.append((key, tensor))
        return policy_weights, draft_weights

    @staticmethod
    def _trim_vocab_padding(
        draft_model: torch.nn.Module,
        draft_weights: list[tuple[str, torch.Tensor]],
    ) -> list[tuple[str, torch.Tensor]]:
        """Trim padded vocab dimensions from draft weights.

        Megatron pads vocab to a multiple, but vLLM's autoloader
        strictly asserts loaded_weight.shape[0] == org_vocab_size on
        VocabParallelEmbedding layers. Each such layer may have a
        different org_vocab_size (e.g. embed_tokens uses vocab_size
        while lm_head uses draft_vocab_size), so we match each weight
        to its target module by name.
        """
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            VocabParallelEmbedding,
        )

        vocab_sizes: dict[str, int] = {}
        for name, module in draft_model.named_modules():
            if isinstance(module, VocabParallelEmbedding):
                vocab_sizes[name] = module.org_vocab_size

        if not vocab_sizes:
            return draft_weights

        trimmed = []
        for key, tensor in draft_weights:
            for mod_name, org_vocab_size in vocab_sizes.items():
                leaf = mod_name.rsplit(".", 1)[-1]
                if leaf in key and tensor.shape[0] > org_vocab_size:
                    tensor = tensor[:org_vocab_size]
                    break
            trimmed.append((key, tensor))
        return trimmed

    def _speculative_method(self) -> Optional[str]:
        spec_config = getattr(self.model_runner.vllm_config, "speculative_config", None)
        return getattr(spec_config, "method", None) if spec_config else None

    def _get_drafter_model(self) -> Any:
        """Return the vLLM drafter's underlying model, or None if absent.

        The drafter holds the speculative-decoding draft model (Eagle3, MTP, or
        DSpark), which vLLM keeps as a module separate from the main model,
        under ``model_runner.drafter`` (legacy runner) or
        ``model_runner.speculator`` (v2 runner, used by DSpark); see
        ``find_draft_model``. Typed ``Any`` because these are dynamic vLLM
        model classes whose ``load_weights`` / ``mtp_start_layer_idx`` members
        are not visible through ``nn.Module``.
        """
        found = find_draft_model(self.model_runner)
        return None if found is None else found[1]

    def configure_mtp_drafter_weight_source(self, weights_from_refit: bool) -> None:
        """Record whether the trainer owns and refreshes the MTP weights."""
        self._mtp_drafter_weights_from_refit = weights_from_refit

    def _load_draft_weights(
        self,
        draft_weights: list[tuple[str, torch.Tensor]],
        *,
        runtime_adapter: DraftRuntimeAdapter | None = None,
    ) -> bool:
        if not draft_weights:
            return False

        # A megatron partial stream (no embed_tokens) skips the alias guard.
        strict_cotraining = _is_full_draft_stream([name for name, _ in draft_weights])
        if runtime_adapter is not None:
            if not runtime_adapter.is_owner:
                return False
            draft_model = runtime_adapter.model
            if draft_model is None:
                raise SpeculatorRuntimeError(
                    "received draft weights but the owning vLLM speculative model "
                    "is unavailable"
                )
        else:
            method = self._speculative_method()
            # Without an adapter (MTP disk load, direct calls), the warn-and-skip
            # branch below guards non-cotrained methods and a drafter that
            # disappears between prepare and load.
            draft_model = self._get_drafter_model()
            if draft_model is None:
                if strict_cotraining:
                    if _draft_owns_speculator(self.model_runner, method):
                        # Draft co-training streams every draft weight on each
                        # refit; an owning rank without a speculator would
                        # silently generate with stale draft weights.
                        raise RuntimeError(
                            f"[draft] Received {method} draft weights but no "
                            "drafter model was found at model_runner.drafter.model "
                            "or model_runner.speculator.model. The pinned vLLM's "
                            f"{method} speculator layout may have changed."
                        )
                    # Non-owning pipeline stages legitimately have no
                    # speculator; draft payloads are not theirs to load.
                    return False
                logger.warning(
                    "[draft] Received draft weights but vLLM drafter is unavailable; skipping draft update."
                )
                return False
        if strict_cotraining:
            _assert_drafter_owns_modules(self.model_runner, draft_model, draft_weights)
        draft_weights = self._trim_vocab_padding(draft_model, draft_weights)
        draft_model.load_weights(weights=draft_weights)
        return True

    def _mtp_drafter_refit_enabled(self) -> bool:
        """Whether MTP drafter weights should be refreshed from the refit stream.

        For MTP speculative decoding where the trainer co-trains the MTP layer
        (``mtp_num_layers > 0``), the MTP weights are exported as part of the
        policy weight stream during refit (without the ``draft.`` prefix used by
        Eagle3), so the drafter must be fed those weights on every refit.

        Returns False when the MTP weights were instead loaded once from disk
        (see ``load_mtp_weights_from_disk``) — the path used when the trainer
        does not co-train the MTP layer — to avoid clobbering and re-processing
        those static weights.
        """
        if not self._mtp_drafter_weights_from_refit:
            return False
        if self._speculative_method() not in ("deepseek_mtp", "mtp"):
            return False
        if self._get_drafter_model() is None:
            # Silently skipping here is how vLLM 0.29's runner rename went
            # unnoticed: the drafter kept its dummy load-time weights and MTP
            # acceptance sat at 0% while every golden still passed.
            if not self._warned_missing_mtp_drafter:
                self._warned_missing_mtp_drafter = True
                logger.warning(
                    "[mtp] The policy refit carries co-trained MTP drafter weights "
                    "but vLLM exposes no drafter model (looked for model_runner.%s); "
                    "the drafter keeps its load-time weights, so speculative "
                    "acceptance will collapse.",
                    " / model_runner.".join(attr for attr, _ in DRAFTER_OWNER_ATTRS),
                )
            return False
        return True

    def _maybe_refit_mtp_drafter(self, weights: list[tuple[str, torch.Tensor]]) -> None:
        """Load refit weights into an MTP drafter co-trained with the policy.

        The drafter's ``load_weights`` selects the MTP-specific parameters (and
        shared embed_tokens / lm_head) it needs from the full policy weight
        stream. Megatron pads the vocab dimension, so weights are trimmed to the
        drafter's expected vocab size first, matching ``_load_draft_weights``.
        """
        if not self._mtp_drafter_refit_enabled():
            return
        draft_model = self._get_drafter_model()
        if draft_model is None:
            return
        weights = self._trim_vocab_padding(draft_model, weights)
        draft_model.load_weights(weights=weights)

    def _maybe_process_mtp_drafter_after_loading(self) -> None:
        """Finalize MTP drafter weights after a refit (e.g. MoE grouped-GEMM layout).

        Mirrors the main-model post-processing so the freshly refit MTP layers
        are converted to their runtime layout. Skipped for the disk-load path,
        which already processes its weights once at startup.
        """
        if not self._mtp_drafter_refit_enabled():
            return
        draft_model = self._get_drafter_model()
        if draft_model is None:
            return

        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader.utils import (
            process_weights_after_loading,
        )

        draft_model_config = (
            self.model_runner.vllm_config.speculative_config.draft_model_config
        )
        with set_current_vllm_config(self.model_runner.vllm_config):
            process_weights_after_loading(draft_model, draft_model_config, self.device)

    def load_mtp_weights_from_disk(self, model_path: str) -> bool:
        """Load only the MTP (multi-token-prediction) draft weights from disk.

        Used when an MTP speculative-decoding policy runs with
        ``load_format="dummy"``: the main model receives real weights via refit,
        but the MTP draft layer is not covered by refit (the trainer runs with
        ``mtp_num_layers=0``), so its weights must come from the checkpoint. Only
        the MTP layer(s) are read, avoiding a full base-model load (~1.3 TB for
        DeepSeek-V3) on every inference replica.

        Args:
            model_path: Path to the HF checkpoint directory.

        Returns:
            bool: True if MTP weights were loaded.
        """
        draft_model = self._get_drafter_model()
        if draft_model is None:
            # vLLM places the speculative drafter only on the last pipeline
            # stage. Its absence is expected on every earlier stage, but means
            # the engine cannot serve speculative decoding on the owning stage.
            if get_pp_group().is_last_rank:
                raise RuntimeError(
                    "[mtp] vLLM speculative_config is set for MTP but the drafter "
                    "model is unavailable; cannot load MTP weights from disk."
                )
            return False

        predictor = draft_model.model
        mtp_layer_indices = set(
            range(
                predictor.mtp_start_layer_idx,
                predictor.mtp_start_layer_idx + predictor.num_mtp_layers,
            )
        )
        weights = _read_mtp_layer_weights_from_checkpoint(model_path, mtp_layer_indices)
        if not weights:
            raise ValueError(
                f"No MTP layer weights for layers {sorted(mtp_layer_indices)} "
                f"found in checkpoint at {model_path}. The checkpoint must "
                f"include MTP layer weights to run deepseek_mtp speculative decoding."
            )

        draft_model_config = (
            self.model_runner.vllm_config.speculative_config.draft_model_config
        )

        # The MTP block contains MoE experts whose weights need post-load
        # processing (e.g. grouped-GEMM layout), matching the main-model path.
        # Keep vLLM reload internals off the normal draft-loading path.
        from vllm.config import set_current_vllm_config

        if self._supports_unquantized_flashinfer_trtllm_refit() and (
            _model_uses_unquantized_flashinfer_trtllm(draft_model)
        ):
            from vllm.model_executor.model_loader.reload import (
                finalize_layerwise_reload,
                initialize_layerwise_reload,
            )

            with set_current_vllm_config(self.model_runner.vllm_config):
                with torch.device(self.device):
                    initialize_layerwise_reload(draft_model)
                    self._load_draft_weights(weights)
                    finalize_layerwise_reload(draft_model, draft_model_config)
                    _refresh_hpc_modules_after_layerwise_reload(draft_model)
        else:
            from vllm.model_executor.model_loader.utils import (
                process_weights_after_loading,
            )

            self._load_draft_weights(weights)
            with set_current_vllm_config(self.model_runner.vllm_config):
                process_weights_after_loading(
                    draft_model, draft_model_config, self.device
                )
        # This drafter is served by the checkpoint rather than the refit stream.
        self._mtp_drafter_weights_from_refit = False
        logger.info(
            "[mtp] Loaded MTP draft weights for layers %s from %s",
            sorted(mtp_layer_indices),
            model_path,
        )
        return True

    def _load_weights(
        self,
        weights: list[tuple[str, torch.Tensor]],
        *,
        coverage: ModelUpdateCoverage | None = None,
    ) -> None:
        """Apply model-specific transforms and load policy and draft weights.

        Checkpoint-format weights are normalized for the target vLLM model, then
        routed to the policy model and any supported speculative drafter.
        """
        policy_input_names = tuple(
            name for name, _ in weights if not name.startswith("draft.")
        )
        draft_input_names = tuple(
            name for name, _ in weights if name.startswith("draft.")
        )
        model_config = self.model_runner.vllm_config.model_config
        if "Gemma3ForConditionalGeneration" in model_config.architectures:
            for idx, (key, weight) in enumerate(weights):
                weights[idx] = (fix_gemma3_vision_weight_name(key), weight)

        if _is_gemma4_unified_text_only(model_config):
            # HF loads the full unified checkpoint, while text-only vLLM uses
            # encoder-free multimodal stubs with a different parameter layout.
            # The recipe freezes these towers and never invokes them, so only
            # refit the language path and leave the unused vLLM stubs untouched.
            num_weights = len(weights)
            weights = list(_filter_gemma4_unified_multimodal_weights(weights))
            num_dropped = num_weights - len(weights)
            if num_dropped and not getattr(self, "_logged_gemma4_unified_drop", False):
                self._logged_gemma4_unified_drop = True
                logger.info(
                    "Gemma4 Unified text-only refit dropped %d frozen "
                    "vision/audio weights",
                    num_dropped,
                )

        policy_weights, draft_weights = self._split_policy_and_draft_weights(weights)
        self._load_hf_weights(self._without_tied_embedding_aliases(policy_weights))
        if coverage is not None:
            coverage.record_loaded(policy_input_names)
        # Eagle3 draft weights are exported with the `draft.` prefix.
        if self._draft_runtime_adapter is None:
            draft_loaded = self._load_draft_weights(draft_weights)
        else:
            draft_loaded = self._load_draft_weights(
                draft_weights, runtime_adapter=self._draft_runtime_adapter
            )
        if coverage is not None and draft_input_names:
            if draft_loaded:
                coverage.record_loaded(draft_input_names)
            else:
                coverage.record_owner_skip(draft_input_names, component="draft")
        # MTP drafters co-trained with the policy receive their weights from the
        # policy stream (no `draft.` prefix), so feed it the policy weights too.
        self._maybe_refit_mtp_drafter(policy_weights)

    @torch.no_grad()
    def _install_native_lora(self, lora_tensors: dict[str, torch.Tensor]) -> None:
        """Replace the active in-memory vLLM adapter from factorized tensors."""
        from vllm.lora.lora_model import LoRAModel
        from vllm.lora.peft_helper import PEFTHelper

        settings = self._native_lora_refit_settings()
        if settings is None:
            raise RuntimeError("Native LoRA settings are missing from vLLM config.")
        if not lora_tensors:
            raise RuntimeError("Native LoRA refit received no factor tensors.")

        lora_a_modules = {
            name.removesuffix(".lora_A.weight")
            for name in lora_tensors
            if name.endswith(".lora_A.weight")
        }
        lora_b_modules = {
            name.removesuffix(".lora_B.weight")
            for name in lora_tensors
            if name.endswith(".lora_B.weight")
        }
        incomplete_source_modules = lora_a_modules ^ lora_b_modules
        if incomplete_source_modules:
            raise RuntimeError(
                "Native LoRA refit received incomplete source A/B pairs: "
                f"{sorted(incomplete_source_modules)[:8]}"
            )

        model_runner = self.model_runner
        lora_manager = model_runner.lora_manager
        adapter_manager = lora_manager._adapter_manager
        # Use the model owned by vLLM's adapter manager. This mirrors vLLM's
        # LoRA loader and avoids assuming that every model runner exposes the
        # same public ``model`` attribute.
        model = adapter_manager.model
        weights_mapper = getattr(model, "hf_to_vllm_mapper", None)
        if weights_mapper is not None:
            weights_mapper = weights_mapper.get_rename_mapper()
        skip_prefixes = getattr(model, "lora_skip_prefixes", None)
        skipped_source_tensors = sorted(
            name
            for name in lora_tensors
            if skip_prefixes
            and any(
                f".{prefix}" in name or name.startswith(prefix)
                for prefix in skip_prefixes
            )
        )
        if skipped_source_tensors:
            raise RuntimeError(
                "Native LoRA refit received trainable factors for modules that "
                "vLLM is configured to skip: "
                f"{skipped_source_tensors[:8]}"
            )
        peft_helper = PEFTHelper.from_dict(
            {
                "r": settings.rank,
                "lora_alpha": settings.alpha,
                "target_modules": [],
            }
        )
        peft_helper.validate_legal(lora_manager.lora_config)
        lora = LoRAModel.from_lora_tensors(
            lora_model_id=NATIVE_LORA_ADAPTER_ID,
            tensors=lora_tensors,
            peft_helper=peft_helper,
            # Mirror vLLM's standard loader: the registered adapter is the CPU
            # cache, while activation copies it into the preallocated GPU slot.
            device="cpu",
            dtype=lora_manager.lora_config.lora_dtype,
            model_vocab_size=lora_manager.vocab_size,
            weights_mapper=weights_mapper,
            skip_prefixes=skip_prefixes,
        )
        if not lora.loras:
            raise RuntimeError(
                "Native LoRA refit did not map any source tensors to vLLM modules."
            )

        runtime_input_modules = set(adapter_manager.modules)
        for packed_inputs in adapter_manager.packed_modules.values():
            runtime_input_modules.update(packed_inputs)
        if adapter_manager.is_pooling_model:
            runtime_input_modules.update(
                [name.removeprefix("model.") for name in runtime_input_modules]
            )
        unexpected_runtime_modules = sorted(
            name
            for name in lora.loras
            if name not in runtime_input_modules
            and not (
                name.endswith(".base_layer")
                and name.removesuffix(".base_layer") in runtime_input_modules
            )
        )
        if unexpected_runtime_modules:
            raise RuntimeError(
                "Native LoRA refit received modules that vLLM cannot apply: "
                f"{unexpected_runtime_modules[:8]}. For a model whose vLLM "
                "implementation does not support lm_head LoRA, configure "
                "Automodel LoRA with match_all_linear: false and "
                'exclude_modules: ["*lm_head*"], or set '
                "policy.generation.lora_refit_mode: merged."
            )

        incomplete_runtime_modules = sorted(
            name
            for name, weights in lora.loras.items()
            if weights.lora_a is None or weights.lora_b is None
        )
        if incomplete_runtime_modules:
            raise RuntimeError(
                "Native LoRA refit produced incomplete vLLM A/B pairs: "
                f"{incomplete_runtime_modules[:8]}"
            )

        adapter_manager.remove_adapter(NATIVE_LORA_ADAPTER_ID)
        if not adapter_manager.add_adapter(lora):
            raise RuntimeError("vLLM rejected the native LoRA adapter update.")
        adapter_manager.activate_adapter(NATIVE_LORA_ADAPTER_ID)
        torch.cuda.synchronize(self.device)
        logger.info(
            "Installed native LoRA adapter %d: %d source tensors -> %d runtime modules",
            NATIVE_LORA_ADAPTER_ID,
            len(lora_tensors),
            len(lora.loras),
        )

    def _get_sparse_delta_applier(self) -> Any:
        if self._sparse_delta_applier is None:
            # Avoid importing sparse-refit code for existing refit transports.
            from nemo_rl.models.generation.vllm.vllm_sparse_delta import (
                VllmSparseDeltaApplier,
            )

            self._sparse_delta_applier = VllmSparseDeltaApplier(
                self.model_runner,
                self.device,
            )
        return self._sparse_delta_applier

    def _supports_unquantized_flashinfer_trtllm_refit(self) -> bool:
        """Whether this worker supports native unquantized TRTLLM refits."""
        return True

    def _uses_unquantized_flashinfer_trtllm(self) -> bool:
        """Detect a realized unquantized FlashInfer TRTLLM MoE backend."""
        if not self._supports_unquantized_flashinfer_trtllm_refit():
            return False
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None)
        if model is None:
            return False

        return _model_uses_unquantized_flashinfer_trtllm(model)

    def _unquantized_flashinfer_trtllm_param_ids(self) -> set[int]:
        """Return parameters owned by realized unquantized TRTLLM MoE modules."""
        if not self._supports_unquantized_flashinfer_trtllm_refit():
            return set()
        model_runner = getattr(self, "model_runner", None)
        model = getattr(model_runner, "model", None)
        if model is None:
            return set()

        return {
            id(param)
            for module in _unquantized_flashinfer_trtllm_modules(model)
            for param in module.parameters(recurse=False)
        }

    def _uses_native_layerwise_refit(self, transport: WeightUpdateTransport) -> bool:
        """Return whether this transport needs vLLM's layerwise lifecycle."""
        if transport not in ("ipc", "collective", "nccl_reshard"):
            return False
        # DSV4 FP8 stays limited to IPC and collective: NCCL reshard writes
        # through prepare-time parameter specs that a full-model reload replaces.
        return (
            self._uses_unquantized_flashinfer_trtllm()
            or (transport != "nccl_reshard" and self._uses_deepseek_v4_fp8_refit())
            or bool(self._get_mxfp8_linear_reload_roots())
        )

    def _uses_deepseek_v4_fp8_refit(self) -> bool:
        """Return whether the realized rollout model needs DSV4 FP8 reload hooks."""
        model = self.model_runner.model
        config = getattr(model, "config", None)
        if getattr(config, "model_type", None) != "deepseek_v4":
            return False

        from nemo_rl.models.generation.vllm.quantization import fp8

        return fp8.is_fp8_model(self.model_runner.vllm_config)

    def _validate_native_layerwise_refit(
        self, transport: WeightUpdateTransport | None = None
    ) -> None:
        """Reject unsupported features on the native layerwise reload path."""
        if transport == "nccl_reshard" and self._uses_deepseek_v4_fp8_refit():
            raise RuntimeError(
                "nccl-reshard refit does not support DeepSeek V4 FP8 because it "
                "bypasses the model's prepare/finalize refit hooks. Use IPC or "
                "collective refit."
            )
        uses_unquantized_trtllm = self._uses_unquantized_flashinfer_trtllm()
        uses_native_mxfp8_linear = bool(self._get_mxfp8_linear_reload_roots())
        if not (uses_unquantized_trtllm or uses_native_mxfp8_linear):
            return

        if transport in ("ipc", "collective", "nccl_reshard") and (
            self._uses_fp8_kv_cache()
        ):
            raise RuntimeError(
                "Native layerwise refit does not support an FP8 KV cache "
                "because its static scales are outside the targeted reload "
                "lifecycle"
            )

        if transport == "nccl_reshard" and uses_native_mxfp8_linear:
            raise RuntimeError(
                "Native MXFP8 linear kernels require the component-aware "
                "NCCL Reshard refit adapter; use IPC or collective refit until "
                "that adapter is available"
            )

        if transport == "nccl_reshard" and uses_unquantized_trtllm:
            realized_placements = set()
            for module in _unquantized_flashinfer_trtllm_modules(
                self.model_runner.model
            ):
                strategy = getattr(
                    getattr(module, "expert_map_manager", None),
                    "placement_strategy",
                    getattr(module, "expert_placement_strategy", None),
                )
                if strategy is None:
                    raise RuntimeError(
                        "BF16 FlashInfer TRTLLM nccl_reshard refit could "
                        "not determine the expert placement strategy of "
                        f"{type(module).__name__}; refusing to assume linear "
                        "placement"
                    )
                realized_placements.add(strategy)
            unsupported_placements = sorted(realized_placements - {"linear"})
            if unsupported_placements:
                raise RuntimeError(
                    "BF16 FlashInfer TRTLLM nccl_reshard refit requires "
                    "linear expert placement; realized "
                    f"{unsupported_placements!r}"
                )

        if self._mtp_drafter_refit_enabled():
            raise RuntimeError(
                "Native layerwise refit does not yet support a co-trained MTP drafter"
            )

        self._reject_native_refit_of_trtllm_moe_draft()

    def _reject_native_refit_of_trtllm_moe_draft(self) -> None:
        # Dense drafters sit outside the layerwise reload targets and take the
        # regular post-load pass in finalize. A TRTLLM MoE drafter would need
        # its own layerwise reload.
        manifest = self._model_update_manifest
        adapter = self._draft_runtime_adapter
        if (
            self._uses_unquantized_flashinfer_trtllm()
            and manifest is not None
            and manifest.draft is not None
            and adapter is not None
            and adapter.model is not None
            and _model_uses_unquantized_flashinfer_trtllm(adapter.model)
        ):
            raise RuntimeError(
                "Unquantized FlashInfer TRTLLM refit does not yet support "
                "a co-trained draft model with TRTLLM MoE layers"
            )

    def _reject_unsupported_native_refit(
        self, transport: UnsupportedNativeRefitTransport
    ) -> None:
        """Reject transports that cannot run the native layerwise lifecycle."""
        label = transport.replace("_", "-")
        if self._uses_unquantized_flashinfer_trtllm():
            raise RuntimeError(
                f"{label} refit does not support the unquantized FlashInfer "
                "TRTLLM MoE backend yet because it bypasses vLLM's native "
                "layerwise reload lifecycle"
            )
        if self._uses_deepseek_v4_fp8_refit():
            raise RuntimeError(
                f"{label} refit does not support DeepSeek V4 FP8 because it "
                "bypasses the model's prepare/finalize refit hooks. Use IPC "
                "or collective refit with refit_with_reload_api=False."
            )
        manifest = self._model_update_manifest
        if manifest is not None and manifest.draft is not None:
            raise RuntimeError(
                f"{label} refit does not support co-trained draft weights: the "
                "drafter would skip process_weights_after_loading and the "
                "refit completeness check. Use IPC or collective refit."
            )
        self._reject_native_mxfp8_linear_refit(label)

    def _reject_native_mxfp8_linear_refit(self, label: str) -> None:
        if self._get_mxfp8_linear_reload_roots():
            raise RuntimeError(
                f"{label} refit does not support native MXFP8 linear kernels "
                "because it bypasses vLLM's native layerwise reload lifecycle"
            )

    def _reload_model_runner_weights(self, **kwargs: Any) -> None:
        """Call the runner reload under the vLLM config it was built with."""
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(self.model_runner.vllm_config):
            self.model_runner.reload_weights(**kwargs)

    def _get_native_layerwise_reload_targets(self) -> list[torch.nn.Module]:
        """Select modules whose runtime layout must be restored before loading.

        Real-quant workers override this to reload the whole model.
        """
        model = self.model_runner.model
        # DSV4 needs a full-model reload. Other mixed models reload the union of
        # realized BF16 TRTLLM experts and native MXFP8 linears, so one lifecycle
        # cannot restore checkpoint storage after the other installs runtime layout.
        if self._uses_deepseek_v4_fp8_refit():
            return [model]
        reload_targets: list[torch.nn.Module] = []
        seen_target_ids: set[int] = set()
        for target in (
            *_unquantized_flashinfer_trtllm_modules(model),
            *self._get_mxfp8_linear_reload_roots(),
        ):
            if id(target) not in seen_target_ids:
                seen_target_ids.add(id(target))
                reload_targets.append(target)
        return reload_targets

    @contextmanager
    def _weight_update_lifecycle(
        self, transport: WeightUpdateTransport
    ) -> Iterator[WeightUpdateFinalizer]:
        """Provide setup/finalization around a transport-owned weight update.

        Native reload initialization invalidates the old runtime layout. Any
        subsequent exception therefore marks this worker permanently unusable.
        """
        if self._uses_native_layerwise_refit(transport):
            self._validate_native_layerwise_refit(transport)
            use_deepseek_v4_fp8 = self._uses_deepseek_v4_fp8_refit()
            previous_failure = self._nrl_layerwise_reload_failure
            if previous_failure is not None:
                raise RuntimeError(
                    "The vLLM worker is unusable after a failed native layerwise refit"
                ) from previous_failure
            # Load vLLM reload internals only for the native layerwise path.
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.model_loader.reload import (
                finalize_layerwise_reload,
                initialize_layerwise_reload,
            )
            from vllm.model_executor.model_loader.utils import (
                process_weights_after_loading,
            )

            model = self.model_runner.model
            reload_targets = self._get_native_layerwise_reload_targets()
            reloaded_module_ids = _reload_target_module_ids(reload_targets)
            initialized_targets: list[torch.nn.Module] = []
            added_skip_tensors: Any = None
            if use_deepseek_v4_fp8:
                from nemo_rl.models.generation.vllm.quantization import deepseek_v4_fp8

                added_skip_tensors = deepseek_v4_fp8.SkipNames()

            def finalize() -> None:
                with torch.device(self.device):
                    finalize_radio_layerscale_loading(model, self.model_config)
                    finalize_layerwise_reload(model, self.model_config)
                    if use_deepseek_v4_fp8:
                        deepseek_v4_fp8.finalize_refit(model)
                    else:
                        _process_mxfp8_modules_after_native_reload(
                            model, reloaded_module_ids
                        )
                    _refresh_hpc_modules_after_layerwise_reload(model)
                    self._maybe_process_draft_after_loading(
                        process_weights_after_loading
                    )
                    self._maybe_process_mtp_drafter_after_loading()
                    if getattr(model, "vision_model", None) is not None:
                        self.model_runner.reset_encoder_cache()
                        self.model_runner.reset_mm_cache()
                torch.cuda.synchronize()

            try:
                with set_current_vllm_config(self.model_runner.vllm_config):
                    with torch.device(self.device):
                        if use_deepseek_v4_fp8:
                            added_skip_tensors = deepseek_v4_fp8.prepare_refit(model)
                        for reload_target in reload_targets:
                            initialized_targets.append(reload_target)
                            initialize_layerwise_reload(reload_target)
                    self._nrl_layerwise_reload_active = True
                    yield finalize
            except BaseException as error:
                for reload_target in reversed(initialized_targets):
                    try:
                        _abort_layerwise_reload(reload_target)
                    except Exception:
                        logger.exception(
                            "Failed to restore native layerwise reload target %s",
                            type(reload_target).__name__,
                        )
                self._nrl_layerwise_reload_failure = error
                raise
            finally:
                self._nrl_layerwise_reload_active = False
                if use_deepseek_v4_fp8:
                    deepseek_v4_fp8.restore_refit(added_skip_tensors, model)

            return

        # Subclasses can override the transport-specific reject (for example
        # the quantized checkpoint-engine worker), so re-check here.
        self._reject_native_mxfp8_linear_refit(transport.replace("_", "-"))

        from vllm.config import set_current_vllm_config
        from vllm.model_executor.model_loader.utils import (
            process_weights_after_loading,
        )

        if self._refit_unusable_reason is not None:
            # A full refit replaces every weight, so retry instead of failing:
            # the refit recovery path reuses these actors after an abort.
            logger.warning(
                "Retrying refit on a worker that holds partial weights: %s",
                self._refit_unusable_reason,
            )

        def finalize() -> None:
            with set_current_vllm_config(self.model_runner.vllm_config):
                process_weights_after_loading(
                    self.model_runner.model, self.model_config, self.device
                )
                self._maybe_process_draft_after_loading(process_weights_after_loading)
            self._maybe_process_mtp_drafter_after_loading()

        try:
            if getattr(self.model_runner.vllm_config, "quant_config", None) is not None:
                from nemo_rl.models.generation.vllm.quantization import fp8

                if fp8.is_fp8_model(self.model_runner.vllm_config):
                    fp8.prepare_fp8_linear_refit(self.model_runner.model)
            yield finalize
            # KV-cache scales are covered by the full process_weights_after_loading
            # pass in finalize(); no second pass is needed.
        except BaseException as error:
            self._mark_refit_unusable(error)
            raise
        self._refit_unusable_reason = None

    def _new_model_update_coverage(self) -> ModelUpdateCoverage | None:
        manifest = self._model_update_manifest
        if manifest is None:
            return None
        pp_rank = int(getattr(get_pp_group(), "rank_in_group", 0))
        return ModelUpdateCoverage(manifest, rank=pp_rank)

    def _maybe_process_draft_after_loading(
        self, process_weights_after_loading: Callable[[Any, Any, Any], None]
    ) -> None:
        manifest = self._model_update_manifest
        adapter = self._draft_runtime_adapter
        if manifest is None or manifest.draft is None or adapter is None:
            return
        if not adapter.is_owner:
            return
        draft_model_config = (
            self.model_runner.vllm_config.speculative_config.draft_model_config
        )
        process_weights_after_loading(adapter.model, draft_model_config, self.device)

    def _mark_refit_unusable(self, error: BaseException) -> None:
        reason = f"{type(error).__name__}: {error}"
        self._refit_unusable_reason = reason

    def _weight_update_errors_are_fatal(self) -> bool:
        """Whether transport errors should propagate instead of returning False."""
        return (
            self._uses_unquantized_flashinfer_trtllm()
            or bool(self._get_mxfp8_linear_reload_roots())
            or self._nrl_layerwise_reload_failure is not None
        )

    def _weight_update_error_must_raise(self, error: BaseException) -> bool:
        """Whether a transport error must propagate instead of returning False.

        ``SpeculatorRuntimeError`` carries the speculator type, vLLM version,
        and missing keys; a bare ``False`` would hide that from the driver.
        """
        return (
            isinstance(error, SpeculatorRuntimeError)
            or self._weight_update_errors_are_fatal()
        )

    def _synchronize_before_ipc_data_ack(self) -> None:
        """Fence work consuming one IPC data batch before its acknowledgment."""
        torch.cuda.current_stream().synchronize()

    def _prepare_ipc_weight_buffer(
        self,
        buffer: torch.Tensor,
        used_bytes: int,
        *,
        coverage: ModelUpdateCoverage | None = None,
    ) -> tuple[torch.Tensor, Callable[[Iterable[tuple[str, torch.Tensor]]], Any]]:
        """Select the storage and loader for one received IPC packet.

        Real-quant workers override this to load from an owned packet copy.
        """
        return buffer, partial(self._load_weights, coverage=coverage)

    def _can_load_ipc_weights_after_ack(self) -> bool:
        """Opt in only for independently owned storage and peer-free loading.

        The prepared buffer must not alias IPC storage, and native loading must
        not issue collectives with peers still exporting or acknowledging data.
        Only real-quant workers opt in.
        """
        return False

    def _get_reload_weight_preparer(self) -> _ReloadWeightPreparer | None:
        """Return this worker's transport-neutral checkpoint preparer."""
        return None

    def _drain_ipc_reload_sender(self) -> None:
        """Release a REQ sender after a native reload has failed."""
        while True:
            payload = self.zmq_socket.recv_pyobj()
            self.zmq_socket.send(IPCProtocol.ACK.value.encode())
            if payload == IPCProtocol.COMPLETE:
                return

    def _update_weights_via_ipc_zmq_with_reload(
        self, preparer: _ReloadWeightPreparer
    ) -> bool:
        """Receive IPC batches through vLLM's native layerwise reload API."""
        try:
            self.maybe_init_zmq()
            manifest = _IPCWeightManifest(self.state_dict_info)
            complete_received = False

            def iter_prepared_weights() -> Iterator[tuple[str, torch.Tensor]]:
                nonlocal complete_received
                while True:
                    payload = self.zmq_socket.recv_pyobj()

                    if payload == IPCProtocol.COMPLETE:
                        complete_received = True
                        manifest.require_complete()
                        preparer.finish()
                        return

                    buffer = None
                    weight = None
                    weights = None
                    prepared_weights = None
                    batch_keys = None
                    batch_error = None
                    try:
                        ipc_handle, list_keys, used_bytes = payload
                        batch_keys = manifest.validate_batch(list_keys)
                        if batch_keys is None:
                            continue

                        buffer = rebuild_cuda_tensor_from_ipc(
                            ipc_handle, self.device.index
                        )
                        weights = []
                        offset = 0
                        for key in list_keys:
                            shape, dtype = self.state_dict_info[key]  # pyrefly
                            if isinstance(shape, list):
                                shape = torch.Size(shape)

                            size_in_bytes = dtype.itemsize * shape.numel()
                            weight = (
                                buffer[offset : offset + size_in_bytes]
                                .view(dtype=dtype)
                                .view(shape)
                            )
                            weights.append((key, weight))
                            offset += calculate_aligned_size(size_in_bytes)

                        assert offset == used_bytes, (
                            "Offset is not equal to used bytes, usually indicate "
                            "inaccurate info like keys or cached dtype in "
                            "state_dict_info"
                        )
                        prepared_weights = preparer.process(weights)
                    except Exception as error:
                        batch_error = error
                        batch_desc = ", ".join(
                            f"{k}: {tuple(w.shape)} {w.dtype}"
                            for k, w in (weights or [])[:40]
                        )
                        logger.exception(
                            "IPC reload batch preparation failed (batch: %s)",
                            batch_desc,
                        )
                    finally:
                        if buffer is not None:
                            try:
                                self._synchronize_before_ipc_data_ack()
                            except Exception as error:
                                if batch_error is None:
                                    batch_error = error
                                logger.exception(
                                    "IPC reload batch synchronization failed"
                                )

                        if batch_error is not None:
                            manifest.record_load_failure(batch_error)
                        elif batch_keys is not None:
                            manifest.record_loaded(batch_keys)

                        # Prepared weights must own their storage. Drop every raw
                        # IPC view before ACK permits sender-side buffer reuse.
                        del weight, weights, buffer
                        weight = None
                        weights = None
                        buffer = None
                        try:
                            self.zmq_socket.send(IPCProtocol.ACK.value.encode())
                        except Exception:
                            if batch_error is None:
                                raise
                            logger.exception(
                                "Failed to ACK an IPC batch after preparation failed"
                            )

                    if batch_error is not None:
                        raise batch_error
                    if prepared_weights is not None:
                        yield from prepared_weights

            prepared_iterator: Iterator[tuple[str, torch.Tensor]] | None = None
            try:
                preparer.reset()
                prepared_iterator = iter_prepared_weights()
                self._reload_model_runner_weights(
                    weights_iterator=prepared_iterator,
                    is_checkpoint_format=True,
                )

                if not complete_received:
                    raise RuntimeError(
                        "vLLM reload_weights returned before exhausting the IPC "
                        "weight iterator"
                    )

                torch.accelerator.synchronize()
            except Exception:
                if prepared_iterator is not None:
                    try:
                        prepared_iterator.close()
                    except Exception:
                        logger.exception(
                            "Failed to close the IPC reload weight iterator"
                        )
                try:
                    if complete_received:
                        self.zmq_socket.send(IPCProtocol.ACK.value.encode())
                    else:
                        self._drain_ipc_reload_sender()
                except Exception:
                    logger.exception(
                        "Failed to release the IPC sender after reload failure"
                    )
                raise

            # COMPLETE is deliberately acknowledged only after reload finalization
            # and the final device fence have both succeeded.
            self.zmq_socket.send(IPCProtocol.ACK.value.encode())

            gc.collect()
            torch.cuda.empty_cache()
            return True
        except Exception as e:
            if self._weight_update_error_must_raise(e):
                raise
            logger.exception(
                "Error in native IPC reload for VllmInternalWorkerExtension: %s",
                e,
            )
            return False

    @wrap_with_nvtx_name("vllm_internal_worker_extension/update_weights_via_ipc_zmq")
    def update_weights_via_ipc_zmq(self) -> bool:
        """Receive and update model weights via ZMQ IPC socket.

        Returns:
            bool: True if weights were successfully updated.
        """
        preparer = self._get_reload_weight_preparer()
        if preparer is not None:
            return self._update_weights_via_ipc_zmq_with_reload(preparer)

        ipc_buffer = None
        buffer = None
        weight = None
        weights = None
        deferred_weights = None
        deferred_load = None
        native_lora_tensors: dict[str, torch.Tensor] = {}
        native_lora_refit = self._native_lora_refit_settings() is not None

        try:
            load_after_ack = self._can_load_ipc_weights_after_ack()
            self.maybe_init_zmq()
            manifest = _IPCWeightManifest(self.state_dict_info)
            # Native LoRA refit ships adapter tensors only, so full-model
            # coverage does not apply.
            coverage = None if native_lora_refit else self._new_model_update_coverage()
            noop_finalize: WeightUpdateFinalizer = lambda: None
            lifecycle = (
                nullcontext[WeightUpdateFinalizer](noop_finalize)
                if native_lora_refit
                else self._weight_update_lifecycle("ipc")
            )
            with lifecycle as finalize:
                while True:
                    # Blocking receive with timeout (this is the main operation)
                    payload = self.zmq_socket.recv_pyobj()

                    if payload == IPCProtocol.COMPLETE:
                        # A REP socket must reply even when validation or finalization
                        # fails, otherwise the sender remains blocked until timeout.
                        try:
                            manifest.require_complete()
                            if coverage is not None:
                                coverage.require_complete()
                            if native_lora_refit:
                                self._install_native_lora(native_lora_tensors)
                            else:
                                finalize()
                        finally:
                            self.zmq_socket.send(IPCProtocol.ACK.value.encode())
                        break

                    deferred_weights = None
                    deferred_load = None
                    batch_keys = None
                    batch_error = None
                    try:
                        ipc_handle, list_keys, used_bytes = payload
                        batch_keys = manifest.validate_batch(list_keys)
                        if batch_keys is None:
                            continue

                        ipc_buffer = rebuild_cuda_tensor_from_ipc(
                            ipc_handle, self.device.index
                        )
                        buffer, load_weights = self._prepare_ipc_weight_buffer(
                            ipc_buffer, used_bytes, coverage=coverage
                        )
                        weights = []
                        offset = 0
                        for key in list_keys:
                            shape, dtype = self.state_dict_info[key]  # pyrefly
                            if isinstance(shape, list):
                                shape = torch.Size(shape)

                            size_in_bytes = dtype.itemsize * shape.numel()
                            weight = (
                                buffer[offset : offset + size_in_bytes]
                                .view(dtype=dtype)
                                .view(shape)
                            )
                            weights.append((key, weight))
                            offset += calculate_aligned_size(size_in_bytes)

                        assert offset == used_bytes, (
                            "Offset is not equal to used bytes, usually indicate "
                            "inaccurate info like keys or cached dtype in "
                            "state_dict_info"
                        )
                        if native_lora_refit:
                            collect_native_lora(native_lora_tensors, weights)
                        elif load_after_ack:
                            deferred_weights, weights = weights, None
                            deferred_load = load_weights
                        else:
                            load_weights(weights)
                    except Exception as error:
                        batch_error = error
                        # The manifest only keeps the exception message; log
                        # the full traceback and the batch contents so loader
                        # failures stay diagnosable from worker logs.
                        batch_desc = ", ".join(
                            f"{k}: {tuple(w.shape)} {w.dtype}"
                            for k, w in (weights or [])[:40]
                        )
                        logger.exception(
                            "IPC weight batch load failed (batch: %s)", batch_desc
                        )
                    finally:
                        # Synchronize before releasing or ACKing an IPC allocation,
                        # including when a loader failed after scheduling CUDA work.
                        if ipc_buffer is not None:
                            try:
                                self._synchronize_before_ipc_data_ack()
                            except Exception as error:
                                if batch_error is None:
                                    batch_error = error

                        if batch_error is not None:
                            manifest.record_load_failure(batch_error)
                            if deferred_weights is not None:
                                deferred_weights.clear()
                                deferred_weights = None
                        elif batch_keys is not None:
                            manifest.record_loaded(batch_keys)

                        # Drop transport views before sender-side reuse. An
                        # opted-in loader retains only independently owned data.
                        del weight, weights, buffer, ipc_buffer
                        weight = None
                        weights = None
                        buffer = None
                        ipc_buffer = None
                        self.zmq_socket.send(IPCProtocol.ACK.value.encode())

                    if deferred_weights is not None:
                        assert deferred_load is not None
                        try:
                            deferred_load(deferred_weights)
                        except Exception as error:
                            batch_error = error
                            logger.exception(
                                "Owned IPC weight batch load failed (batch: %s)",
                                [
                                    (name, tuple(tensor.shape))
                                    for name, tensor in deferred_weights[:40]
                                ],
                            )
                        finally:
                            # ACK released only the transport allocation. Keep
                            # owned inputs alive until native CUDA work finishes.
                            try:
                                self._synchronize_before_ipc_data_ack()
                            except Exception as error:
                                logger.exception("Failed to fence owned IPC weights")
                                if batch_error is None:
                                    batch_error = error
                            if batch_error is not None:
                                manifest.record_load_failure(batch_error)
                                deferred_weights.clear()
                            # Successful loaders may retain the list itself.
                            deferred_weights = None

            gc.collect()
            torch.cuda.empty_cache()
            return True
        except Exception as e:
            if native_lora_refit or self._weight_update_error_must_raise(e):
                raise
            logger.exception(
                "Error in VllmInternalWorkerExtension.update_weights_via_ipc_zmq: %s",
                e,
            )
        finally:
            # The poisoned worker keeps the raised error, whose traceback holds
            # this frame; drop the owned packet so its GPU memory is released.
            deferred_weights = None
        return False

    @wrap_with_nvtx_name(
        "vllm_internal_worker_extension/update_weights_from_collective"
    )
    def update_weights_from_collective(
        self,
        refit_timeout_s: float | None = None,
        refit_with_reload_api: bool = False,
    ) -> bool:
        """Update the model weights from collective communication.

        Guarded for the same reason as the producer side: if a peer rank dies mid-refit
        this blocks in NCCL forever. Note the buffers hold PARTIAL weights once aborted,
        so the caller must not serve from this engine until a later refit completes.

        Args:
            refit_timeout_s: Refit watchdog timeout in seconds.
            refit_with_reload_api: Whether to use vLLM's native reload API.
        """
        from nemo_rl.distributed.refit_watchdog import (
            RefitAborted,
            RefitAbortWatchdog,
            hold_refit_for_fault_injection,
        )

        aborted = (
            f"refit receive exceeded {refit_timeout_s}s and was aborted; "
            "this engine now holds partial weights and must not serve until refit"
        )
        with RefitAbortWatchdog(self.model_update_group, refit_timeout_s) as guard:
            hold_refit_for_fault_injection()
            try:
                result = self._update_weights_from_collective(refit_with_reload_api)
            except SpeculatorRuntimeError as error:
                # An aborted broadcast leaves survivors with missing keys; the
                # abort, not the coverage gap, is the recoverable root cause.
                if guard.fired:
                    raise RefitAborted(aborted) from error
                raise
        if guard.fired:
            raise RefitAborted(aborted)
        return result

    def _update_weights_from_collective_with_reload(
        self, preparer: _ReloadWeightPreparer
    ) -> None:
        """Receive collective weights through vLLM's native layerwise reload API.

        The collective counterpart of ``_update_weights_via_ipc_zmq_with_reload``.
        """
        assert self.state_dict_info is not None
        # One buffer, as for native layerwise refit below: the preparer's copies
        # must finish before the next broadcast refills the receive buffer.
        received = packed_broadcast_consumer(
            iterator=iter(self.state_dict_info.items()),
            group=self.model_update_group,
            src=0,
            post_unpack_func=None,
            return_iterator=True,
            num_buffers=1,
        )
        assert received is not None
        weight_iterator: Iterator[tuple[str, torch.Tensor]] = received
        exhausted = False

        def iter_prepared_weights() -> Iterator[tuple[str, torch.Tensor]]:
            nonlocal exhausted
            for weight in weight_iterator:
                yield from preparer.process([weight])
            exhausted = True
            preparer.finish()

        prepared_iterator = iter_prepared_weights()
        try:
            preparer.reset()
            self._reload_model_runner_weights(
                weights_iterator=prepared_iterator,
                is_checkpoint_format=True,
            )
            if not exhausted:
                raise RuntimeError(
                    "vLLM reload_weights returned before exhausting the "
                    "collective weight iterator"
                )
            torch.accelerator.synchronize()
        except Exception:
            try:
                prepared_iterator.close()
            except Exception:
                logger.exception("Failed to close the collective reload iterator")
            if not exhausted:
                # Receive the remaining broadcasts so the sender is not left
                # blocked in NCCL by a receiver that stopped participating.
                try:
                    for _ in weight_iterator:
                        pass
                except Exception:
                    logger.exception(
                        "Failed to drain the collective sender after reload failure"
                    )
            # A failed reload skips vLLM's finalize. Reset its per-layer state so
            # a retry on this worker does not reuse the half-loaded layers.
            try:
                _abort_layerwise_reload(self.model_runner.model)
            except Exception:
                logger.exception("Failed to reset the layerwise reload state")
            raise
        finally:
            close_weight_iterator = getattr(weight_iterator, "close", None)
            if close_weight_iterator is not None:
                close_weight_iterator()

    def _update_weights_from_collective(self, refit_with_reload_api: bool) -> bool:
        assert self.state_dict_info is not None, (
            "state_dict_info is not prepared. "
            "Please call prepare_refit_info when initializing the worker."
        )

        if refit_with_reload_api and self._uses_deepseek_v4_fp8_refit():
            raise RuntimeError(
                "DeepSeek V4 FP8 does not support refit_with_reload_api=True "
                "because it bypasses the model's prepare/finalize refit hooks. "
                "Set refit_with_reload_api=False to use the supported "
                "collective refit lifecycle."
            )

        native_lora_refit = self._native_lora_refit_settings() is not None
        native_lora_tensors: dict[str, torch.Tensor] = {}

        try:
            if native_lora_refit:
                packed_broadcast_consumer(
                    iterator=iter(self.state_dict_info.items()),
                    group=self.model_update_group,
                    src=0,
                    post_unpack_func=partial(collect_native_lora, native_lora_tensors),
                )
                self._install_native_lora(native_lora_tensors)
                gc.collect()
                torch.cuda.empty_cache()
                return True

            preparer = self._get_reload_weight_preparer()
            if preparer is not None:
                self._update_weights_from_collective_with_reload(preparer)
            elif refit_with_reload_api:
                weight_iterator = packed_broadcast_consumer(
                    iterator=iter(self.state_dict_info.items()),
                    group=self.model_update_group,
                    src=0,
                    post_unpack_func=None,
                    return_iterator=True,
                    # Native loaders can retain earlier tensors until a later
                    # batch completes the layer; keep their stream ordered.
                    num_buffers=1
                    if self._uses_native_layerwise_refit("collective")
                    else None,
                )
                assert weight_iterator is not None
                reload_weight_iterator = self._prepare_reload_weight_iterator(
                    weight_iterator
                )
                try:
                    with radio_layerscale_full_reload(
                        self.model_runner.get_model(), self.model_config
                    ):
                        self._reload_model_runner_weights(
                            weights_iterator=reload_weight_iterator
                        )
                finally:
                    iterators_to_close = [reload_weight_iterator]
                    if reload_weight_iterator is not weight_iterator:
                        iterators_to_close.append(weight_iterator)

                    for iterator_to_close in iterators_to_close:
                        close_weight_iterator = getattr(
                            iterator_to_close, "close", None
                        )
                        if close_weight_iterator is not None:
                            close_weight_iterator()
            else:
                coverage = self._new_model_update_coverage()
                native_layerwise_refit = self._uses_native_layerwise_refit("collective")
                with self._weight_update_lifecycle("collective") as finalize:
                    load_weights = self._load_weights
                    if coverage is not None:
                        load_weights = lambda weights: self._load_weights(
                            weights, coverage=coverage
                        )
                    packed_broadcast_consumer(
                        iterator=iter(self.state_dict_info.items()),
                        group=self.model_update_group,
                        src=0,
                        post_unpack_func=load_weights,
                        # Double buffering (num_buffers > 1) causes a race condition
                        # when using native_layerwise_refit: deferred weight_loader
                        # replays may read a buffer while the other stream refills it.
                        num_buffers=1 if native_layerwise_refit else None,
                    )
                    if coverage is not None:
                        coverage.require_complete()
                    finalize()

        except Exception as e:
            if native_lora_refit or self._weight_update_error_must_raise(e):
                raise
            logger.exception(
                "Error in VllmInternalWorkerExtension.update_weights_from_collective: %s",
                e,
            )
            return False

        gc.collect()
        torch.cuda.empty_cache()
        return True

    def update_weights_from_decoded_sparse_payload(
        self, *payloads: bytes | str
    ) -> dict[str, Any]:
        self._reject_unsupported_native_refit("sparse_delta")
        applier = self._get_sparse_delta_applier()
        return applier.update_weights_from_decoded_sparse_payload(*payloads)

    def synchronize_sparse_refit_device(self) -> None:
        # Not named ``synchronize_device``: vLLM 0.29 added that method to
        # ``WorkerBase`` (vllm-project/vllm#52914) and asserts at init that a
        # worker extension never shadows a ``Worker`` attribute.
        self._get_sparse_delta_applier().synchronize_device()

    def finish_sparse_delta_refit(self) -> dict[str, Any]:
        return self._get_sparse_delta_applier().finish_sparse_delta_refit()

    def prepare_nccl_reshard_refit_info(self, refit_info: dict) -> None:
        """Restore per-layer param metadata and build the HF→vLLM mapping.

        Done once ahead of refit; the cached mapping is reused by every
        ``nccl_reshard_refit`` call.
        """
        self._validate_native_layerwise_refit("nccl_reshard")

        from nemo_rl.weight_sync.nccl_reshard_utils import (
            restore_refit_info_placements,
        )
        from nemo_rl.weight_sync.xferdtensor import follow_source_reshard_path

        follow_source_reshard_path(refit_info["source_uses_real_reshard_op"])
        self.nccl_reshard_refit_info = (  # pyrefly: ignore[implicitly-defined-attribute]
            restore_refit_info_placements(refit_info)
        )
        if self._uses_unquantized_flashinfer_trtllm() and not self.pp_comm_groups:
            # The TRTLLM expert map needs the per-PP-stage communicator ranks,
            # which init_nccl_reshard_comm_group establishes after prepare.
            self.hf_to_local_param_map = HFToLocalParamMap()
        else:
            self.hf_to_local_param_map = self.build_hf_to_local_param_map(
                self.nccl_reshard_refit_info
            )

    def build_hf_to_local_param_map(self, refit_info: dict) -> HFToLocalParamMap:
        """Build the vLLM-backend ``hf_to_local_param_map`` (HFToLocalParamMap).

        Wraps the ``(vllm_param, merged_slice)`` resolution from
        ``_build_hf_to_gen_backend_mapping`` into ``LocalParamSpec``s:
        - ordinary storage: unmerged params matching the wire dtype receive in
          place; otherwise ``pre`` stages a buffer and ``post`` copies it back.
        - FP8 storage: ``post`` quantizes the received component and commits its value
          and scale together before the backend's final layout conversion.
        - TRTLLM grouped experts: ``pre`` allocates canonical EP-local wire storage,
          and ``post`` sends each expert through vLLM's native weight loader.
        """
        # Get dict of vllm_param and merged_slice for each hf_name
        vllm_param_map_and_slices = self._build_hf_to_gen_backend_mapping(refit_info)
        param_info_by_name = {
            param_info["name"]: param_info
            for layer_name in refit_info["layer_names"]
            for param_info in refit_info["per_layer_params"][layer_name]
        }
        vllm_params = dict(self.model_runner.model.named_parameters())
        vllm_names_by_id = {id(param): name for name, param in vllm_params.items()}
        vllm_modules = dict(self.model_runner.model.named_modules())
        unquantized_trtllm_param_ids = self._unquantized_flashinfer_trtllm_param_ids()
        specs = {}
        for hf_name, (vllm_param, merged_slice) in vllm_param_map_and_slices.items():
            param_info = param_info_by_name[hf_name]
            wire_dtype_value = param_info.get("dtype")
            wire_dtype = _STR_TO_DTYPE.get(str(wire_dtype_value))
            if wire_dtype is None or wire_dtype not in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                raise ValueError(
                    f"build_hf_to_local_param_map: unsupported wire dtype "
                    f"{wire_dtype_value!r} for {hf_name!r}"
                )
            if id(vllm_param) in unquantized_trtllm_param_ids and param_info.get(
                "grouped_expert_proj"
            ):
                specs[hf_name] = (
                    VllmReshardParamSpecCollection._trtllm_grouped_expert_spec(
                        param_info,
                        wire_dtype,
                        refit_comm_groups=self.pp_comm_groups,
                        device=self.device,
                        registered_vllm_name=vllm_names_by_id.get(id(vllm_param)),
                        load_weights=self._load_full_hf_weights,
                    )
                )
                continue
            if vllm_param.dtype == torch.float8_e4m3fn:
                vllm_name = vllm_names_by_id.get(id(vllm_param))
                if vllm_name is None:
                    raise ValueError(
                        f"build_hf_to_local_param_map: resolved vLLM target for "
                        f"{hf_name!r} is not a registered model parameter"
                    )
                scale_names = (
                    vllm_name + "_scale_from_checkpoint",
                    vllm_name + "_scale",
                    vllm_name + "_scale_inv",
                )
                scale_name = next(
                    (name for name in scale_names if name in vllm_params), None
                )
                scale_param = (
                    vllm_params.get(scale_name) if scale_name is not None else None
                )
                if scale_param is None:
                    raise ValueError(
                        f"build_hf_to_local_param_map: FP8 target {vllm_name!r} "
                        f"for {hf_name!r} has no scale parameter among "
                        f"{scale_names!r}"
                    )
                block_size = None
                if scale_name.endswith("_scale_inv"):  # Blockwise FP8.
                    module_name = vllm_name.rsplit(".", 1)[0]
                    module = vllm_modules.get(module_name)
                    if module is None:
                        raise ValueError(
                            f"Blockwise FP8 target {vllm_name!r} has no owning module"
                        )
                    # vLLM MoE layers may refine the scale grid when the per-rank
                    # intermediate size is not a multiple of weight_block_size.
                    block_size = getattr(module.quant_method, "moe_block_shape", None)
                    if block_size is None:
                        block_size = getattr(module, "weight_block_size", None)
                    if block_size is None:
                        block_size = module.quant_method.quant_config.weight_block_size
                    block_size = tuple(block_size)
                    if len(block_size) != 2 or any(size <= 0 for size in block_size):
                        raise ValueError(
                            f"Unsupported FP8 weight block size {block_size}"
                        )
                    scale_region = scale_param
                    # Blockwise FP8 has one scale per 2D weight block.
                    expected_scale_shape = (
                        *vllm_param.shape[:-2],
                        (vllm_param.shape[-2] + block_size[0] - 1) // block_size[0],
                        (vllm_param.shape[-1] + block_size[1] - 1) // block_size[1],
                    )
                    expected_scale_dtype = torch.float32
                else:  # MXFP8.
                    value_region = (
                        vllm_param if merged_slice is None else vllm_param[merged_slice]
                    )
                    scale_region = (
                        scale_param
                        if merged_slice is None
                        else scale_param[merged_slice]
                    )
                    if value_region.shape[-1] % 32 != 0:
                        raise ValueError(
                            f"build_hf_to_local_param_map: MXFP8 target for {hf_name!r} "
                            f"must have K divisible by 32, got {tuple(value_region.shape)}"
                        )
                    expected_scale_shape = (
                        *value_region.shape[:-1],
                        value_region.shape[-1] // 32,
                    )
                    expected_scale_dtype = torch.uint8
                if tuple(scale_region.shape) != expected_scale_shape:
                    raise ValueError(
                        f"build_hf_to_local_param_map: FP8 scale target "
                        f"{scale_name!r} for {hf_name!r} has shape "
                        f"{tuple(scale_region.shape)}, expected {expected_scale_shape}"
                    )
                if scale_param.dtype != expected_scale_dtype:
                    raise ValueError(
                        f"build_hf_to_local_param_map: FP8 scale target "
                        f"{scale_name!r} has dtype {scale_param.dtype}, expected {expected_scale_dtype}"
                    )
                if block_size is None:
                    specs[hf_name] = (
                        VllmReshardParamSpecCollection._mxfp8_receiver_quant_spec(
                            vllm_param, scale_param, merged_slice, wire_dtype
                        )
                    )
                else:
                    specs[hf_name] = (
                        VllmReshardParamSpecCollection._blockwise_fp8_receiver_quant_spec(
                            vllm_param,
                            scale_param,
                            merged_slice,
                            block_size,
                            wire_dtype,
                        )
                    )
            else:
                if vllm_param.dtype not in (
                    torch.bfloat16,
                    torch.float16,
                    torch.float32,
                ):
                    raise ValueError(
                        f"Unsupported refit destination dtype {vllm_param.dtype} "
                        f"for {hf_name!r}"
                    )
                if merged_slice is None and vllm_param.dtype == wire_dtype:
                    # Canonical storage in the wire dtype receives in place.
                    specs[hf_name] = VllmReshardParamSpecCollection._direct_param_spec(
                        vllm_param, wire_dtype
                    )
                else:
                    specs[hf_name] = (
                        VllmReshardParamSpecCollection._default_staged_param_spec(
                            vllm_param, merged_slice, wire_dtype
                        )
                    )
        return HFToLocalParamMap(specs=specs)

    def _build_hf_to_gen_backend_mapping(self, refit_info):
        """Map each FFN HF param name to its gen-backend param and slice.

        Only ``gate_proj`` / ``up_proj`` / ``down_proj`` ``.weight``
        (dense MLP and MoE experts) reach here.
        Returns ``hf_name -> (vllm_param, merged_param_slice or None)``; the
        slice (``None`` for a 1:1 direct map) is the local region of a fused
        vLLM param this HF piece occupies, applied by the LocalParamSpec
        pre/post hooks.  The three shapes:

          - grouped MoE experts: gate/up -> ``w13_weight`` halves (dim 1),
            down -> ``w2_weight`` (direct).
          - dense MLP gate/up    -> ``gate_up_proj`` halves (dim 0).
          - dense MLP down       -> ``down_proj`` (direct 1:1).
        """
        vllm_params = dict(self.model_runner.model.named_parameters())
        mapping: dict[str, tuple[torch.nn.Parameter, tuple[slice, ...] | None]] = {}

        # Collect FFN param names + global shapes from refit_info, plus the
        # grouped-expert tag (gate_proj/up_proj/down_proj) for MoE params.
        hf_shapes = {}  # hf_name -> global_shape
        hf_grouped = {}  # hf_name -> "gate_proj"|"up_proj"|"down_proj" (MoE only)
        for layer_name in refit_info["layer_names"]:
            # p is a dict of param info
            for p in refit_info["per_layer_params"][layer_name]:
                hf_shapes[p["name"]] = tuple(p["global_shape"])
                if p.get("grouped_expert_proj"):
                    hf_grouped[p["name"]] = p["grouped_expert_proj"]

        # Check if this model uses gated MLP layer (e.g., SwiGLU, Gated ReLU^2)
        has_gate = {
            name.rsplit(".gate_proj.weight", 1)[0]
            for name, proj in hf_grouped.items()
            if proj == "gate_proj"
        }

        # Resolve an HF FFN name to its vLLM param name.  The two differ only in
        # the module prefix before ``layers.N`` (e.g. NemotronH's HF ``backbone.``
        # vs vLLM ``model.``); the layer-relative suffix is identical.  Index the
        # real vLLM names by that suffix so any prefix rename resolves generically
        # instead of hardcoding per-model swaps.  Matching-prefix models (most)
        # hit the exact-name fast path and never touch the index.
        def _layer_relative(name: str) -> str:
            prefix = _extract_layer_prefix(name)
            return name[len(prefix) + 1 :] if prefix else name

        vllm_by_relative = {_layer_relative(n): n for n in vllm_params}

        # vLLM 0.25 moved the fused-MoE expert weights onto a nested
        # ``routed_experts`` submodule, so real names carry a
        # ``.routed_experts.`` segment that the name built from the HF side
        # below does not (``...mlp.experts.w13_weight`` vs
        # ``...mlp.experts.routed_experts.w13_weight``).  Index the real names
        # with that segment dropped so either layout resolves; on a 0.20-style
        # model this index is identical to ``vllm_by_relative``.
        vllm_by_relative_flat = {
            _layer_relative(n).replace(".routed_experts.", "."): n for n in vllm_params
        }

        def _to_vllm_name(n: str) -> str:
            if n in vllm_params:
                return n
            relative = _layer_relative(n)
            if relative in vllm_by_relative:
                return vllm_by_relative[relative]
            return vllm_by_relative_flat.get(relative, n)

        for hf_name in hf_shapes:
            # 1) Grouped MoE expert params (gate_proj/up_proj/down_proj, each
            #    [E, ...]). vLLM fuses them as w13_weight (gate||up on the
            #    intermediate axis) and w2_weight (down). The received
            #    Shard(1)/Shard(2) shard is placed into the right w13/w2 region by
            #    the LocalParamSpec pre/post hooks (for the gated w13 halves).
            # Caveat: Dispatch on the grouped_expert_proj TAG, NOT the suffix,
            #   so dense gate_proj/up_proj (-> gate_up_proj, rule below) don't collide.
            grouped_proj = hf_grouped.get(hf_name)
            if grouped_proj is not None:
                # e.g.) expert_prefix = model.layers.3.mlp.experts
                expert_prefix = hf_name.rsplit(f".{grouped_proj}.weight", 1)[0]
                vllm_suffix = (
                    "w2_weight" if grouped_proj == "down_proj" else "w13_weight"
                )
                # e.g.) vllm_name = model.layers.3.mlp.experts.w13_weight
                vllm_name = _to_vllm_name(f"{expert_prefix}.{vllm_suffix}")
                if vllm_name not in vllm_params:
                    raise ValueError(
                        f"_build_hf_to_gen_backend_mapping: grouped expert {hf_name!r} has "
                        f"no vLLM target {vllm_name!r}; refit would silently drop "
                        f"the expert weights."
                    )
                # vllm_param is a torch.Tensor corresponding to the vllm_name
                vllm_param = vllm_params[vllm_name]
                if grouped_proj == "down_proj" or expert_prefix not in has_gate:
                    # Case for non-gated MLP layer or down_proj (w2)
                    # Weights are not merged, so the mapping is 1:1
                    mapping[hf_name] = (vllm_param, None)
                else:
                    # Gated MLP: vLLM fuses gate (w1) + up (w3) into w13 along the
                    # intermediate axis (dim 1).  Standard layout is [gate; up]:
                    # gate -> [:, :P, :], up -> [:, P:2P, :].  The FlashInfer
                    # CUTLASS unquantized MoE backend instead stores w13 as
                    # [w3; w1] = [up; gate]
                    P = vllm_param.shape[1] // 2
                    # Write canonical [gate; up], following vLLM's load_weights
                    # behavior. Per-MoE-backend layout diversity is resolved later by
                    # process_weights_after_loading at the end of nccl_reshard_refit.
                    sl = slice(0, P) if grouped_proj == "gate_proj" else slice(P, 2 * P)
                    mapping[hf_name] = (vllm_param, (slice(None), sl, slice(None)))
                continue

            # 2) Direct 1:1 (dense down_proj; also non-gated dense up_proj, which
            #    vLLM keeps unmerged).
            vllm_direct = _to_vllm_name(hf_name)
            if vllm_direct in vllm_params:
                mapping[hf_name] = (vllm_params[vllm_direct], None)
                continue

            # 3) Gated dense MLP: gate/up fuse into gate_up_proj along dim 0,
            #    [gate; up] -> gate=[0:I_local], up=[I_local:2*I_local], where
            #    I_local = intermediate // gen TP (even split, gate==up size).
            if hf_name.endswith(("gate_proj.weight", "up_proj.weight")):
                is_gate = hf_name.endswith("gate_proj.weight")
                suffix = "gate_proj.weight" if is_gate else "up_proj.weight"
                prefix = hf_name[: -len(suffix)]
                vllm_name = _to_vllm_name(prefix + "gate_up_proj.weight")
                if vllm_name in vllm_params:
                    tp = refit_info.get("gen_tp_size", 1)
                    gate_local = hf_shapes[prefix + "gate_proj.weight"][0] // tp
                    up_local = hf_shapes[prefix + "up_proj.weight"][0] // tp
                    sl = (
                        slice(0, gate_local)
                        if is_gate
                        else slice(gate_local, gate_local + up_local)
                    )
                    mapping[hf_name] = (vllm_params[vllm_name], (sl,))
                    continue

            raise ValueError(
                f"_build_hf_to_gen_backend_mapping: no vLLM param for {hf_name!r} "
                f"(no grouped-expert / direct / gate_up-merge match). Only FFN "
                f"gate/up/down weights should reach the bulk path."
            )

        return mapping

    def nccl_reshard_refit(self, refit_timeout_s: float | None = None) -> bool:
        """Receive weights from training workers via xferdtensor, under a deadline.

        Guarded like the collective receive: a peer dying mid-refit blocks this in NCCL
        forever, and the buffers hold PARTIAL weights once aborted, so the caller must
        not serve from this engine until a later refit completes.

        Both communicator families are handed to the watchdog -- the per-PP-stage bulk
        groups and the shared model_update_group -- because the transfer uses them in
        sequence and a hang can be in either.
        Each HF param's ``LocalParamSpec`` (from ``hf_to_local_param_map``, built
        during prepare or after PP communicator setup for TRTLLM experts) provides
        a canonical receive buffer in the advertised wire dtype. When needed,
        its ``post`` hook casts or quantizes into the live destination.
        """
        from nemo_rl.distributed.refit_watchdog import (
            RefitAborted,
            RefitAbortWatchdog,
            hold_refit_for_fault_injection,
        )

        groups = [
            *(self.pp_comm_groups or {}).values(),
            self.model_update_group,
        ]
        aborted = (
            f"refit nccl_reshard receive exceeded {refit_timeout_s}s and was "
            "aborted; this engine now holds partial weights and must not serve "
            "until refit"
        )
        with RefitAbortWatchdog(groups, refit_timeout_s) as guard:
            hold_refit_for_fault_injection()
            try:
                with self._weight_update_lifecycle("nccl_reshard") as finalize:
                    result = self._nccl_reshard_refit_impl(finalize)
            except Exception as error:
                if guard.fired:
                    raise RefitAborted(aborted) from error
                if self._weight_update_error_must_raise(error):
                    raise
                logger.exception(
                    "Error in VllmInternalWorkerExtension.nccl_reshard_refit: %s",
                    error,
                )
                result = False
        # Checked after the guard exits, so an abort that lands while a nonfatal
        # error is logged still reports as RefitAborted.
        if guard.fired:
            raise RefitAborted(aborted)
        return result

    def _nccl_reshard_refit_impl(self, finalize: WeightUpdateFinalizer) -> bool:
        """Receive weights from training workers via xferdtensor.

        Each HF param's ``LocalParamSpec`` (from ``hf_to_local_param_map``,
        built once in ``prepare_nccl_reshard_refit_info``) receives the canonical
        shard in the advertised wire dtype, staging and committing in ``post``
        when needed. TRTLLM grouped experts use vLLM's native weight loader.
        """
        import os
        from collections import OrderedDict

        from nemo_rl.weight_sync.xferdtensor import DTensorRef, xferdtensor

        def _recv_one_param(param_info, group, stream):
            # Coverage guard: every bulk param must have a spec; a missing entry
            # would silently discard its weights.
            spec = self.hf_to_local_param_map.get(param_info["name"])
            assert spec is not None, (
                f"nccl_reshard_refit: {param_info['name']!r} has no spec in "
                "hf_to_local_param_map (would silently discard its weights)"
            )
            # spec.pre/post run on the caller's current stream (this stage's
            # stream); xferdtensor should use the same stream.
            ctx = spec.materialize()
            dst_tensor = DTensorRef(ctx.buf, param_info["global_shape"])
            xferdtensor(
                None,
                param_info["src_mesh_info"],
                param_info["src_placements"],
                dst_tensor,
                param_info["dst_mesh_info"],
                param_info["dst_placements"],
                group,
                stream,
            )
            if spec.post is not None:
                spec.post(ctx)

        # Group params by PP stage so different stages' bulk reshards run
        # concurrently on their own streams.  Non-PP = single stage 0 (params
        # carry no "pp_stage" key), so this collapses to one stage / one stream.
        stage_params = OrderedDict()
        for layer_name in self.nccl_reshard_refit_info["layer_names"]:
            for p in self.nccl_reshard_refit_info["per_layer_params"][layer_name]:
                stage_params.setdefault(p.get("pp_stage", 0), []).append(p)

        num_streams = max(
            1,
            min(int(os.environ.get("NRL_REFIT_NUM_STREAMS", "2")), len(stage_params)),
        )

        # Narrowed once here rather than at each use: reaching this without the groups
        # built is a wiring error, and a named failure beats a TypeError on a subscript.
        pp_comm_groups = self.pp_comm_groups
        if pp_comm_groups is None:
            raise RuntimeError(
                "nccl_reshard refit reached before init_nccl_reshard_comm_group built "
                "the per-PP-stage groups"
            )

        streams = [torch.cuda.Stream() for _ in range(num_streams)]
        events = {}
        for idx, (stage, params) in enumerate(stage_params.items()):
            # synchronize the last run in the same stream
            if (idx - num_streams) in events:
                events[idx - num_streams].synchronize()
            stage_stream = streams[idx % num_streams]
            with torch.cuda.stream(stage_stream):
                group = pp_comm_groups[stage]
                for p in params:
                    _recv_one_param(p, group, stage_stream)
                ev = torch.cuda.Event()
                ev.record()
                events[idx] = ev

        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        import time

        misc_t0 = time.perf_counter()
        self._receive_and_load_misc_params()
        torch.cuda.synchronize()
        if torch.distributed.get_rank() == 0:
            print(
                f"[nccl_reshard_refit] misc recv+load (gen side): "
                f"{time.perf_counter() - misc_t0:.2f}s",
                flush=True,
            )
        torch.cuda.empty_cache()

        # Finalize post-load weight processing: dense Linear + attention/MLA,
        # the per-MoE-backend w13 layout (FlashInfer CUTLASS/TRTLLM) that the
        # canonical [gate; up] bulk write above defers to here, and the MTP
        # drafter's mirror of the same. The BF16 TRTLLM nccl_reshard path
        # rejects FP8 KV cache above because its static scales are outside this
        # targeted MoE lifecycle.
        finalize()

        torch.cuda.empty_cache()
        return True

    def _receive_and_load_misc_params(self) -> None:
        """Receive misc params via packed_broadcast and load via vLLM."""
        misc_meta = self.nccl_reshard_refit_info.get("misc_meta", {})
        if not misc_meta:
            return

        misc_state_dict_info = {
            name: (tuple(meta["shape"]), _STR_TO_DTYPE[meta["dtype"]])
            for name, meta in misc_meta.items()
        }

        packed_broadcast_consumer(
            iterator=iter(misc_state_dict_info.items()),
            group=self.model_update_group,
            src=0,
            post_unpack_func=self._load_weights,
        )

    def cleanup(self) -> None:
        """Shutdown and cleanup resources."""
        # Close ZMQ socket and context if they exist
        if hasattr(self, "zmq_socket"):
            self.zmq_socket.close()
            self.zmq_context.term()

    def start_gpu_profiling(self) -> None:
        """Start GPU profiling."""
        torch.cuda.profiler.start()

    def stop_gpu_profiling(self) -> None:
        """Stop GPU profiling."""
        torch.cuda.profiler.stop()


class VllmInternalWorkerExtensionWithCheckpointEngine(
    VllmCheckpointEngineMixin, VllmInternalWorkerExtension
):
    """vLLM worker extension with checkpoint-engine refit support."""

    def _validate_checkpoint_engine_weight_update(self) -> None:
        self._reject_unsupported_native_refit("checkpoint_engine")
