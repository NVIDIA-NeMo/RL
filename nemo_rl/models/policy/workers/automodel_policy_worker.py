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
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Generator, Iterable, Optional, Tuple, cast

import ray
import torch
from nemo_automodel.components._peft.lora import LinearLoRA
from nemo_automodel.components.distributed.tensor_utils import (
    get_cpu_state_dict,
    to_local_if_dtensor,
)
from nemo_automodel.components.distributed.tp_replicas import (
    synchronize_tp_replica_gradients,
)
from nemo_automodel.components.moe.layers import Gate
from nemo_automodel.components.training.utils import scale_grads_and_clip_grad_norm
from nemo_automodel.shared.parameter_names import canonical_parameter_fqn
from nemo_automodel.shared.tied_weights import is_tied_word_embeddings
from torch import nn
from torch.distributed.tensor import DTensor, Shard

from nemo_rl.algorithms.logits_sampling_utils import (
    TrainingSamplingParams,
)
from nemo_rl.algorithms.loss import ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import (
    LossFunction,
    MetricNormalizer,
    get_objective_reduction,
)
from nemo_rl.algorithms.loss.utils import metric_normalizer_scales, pop_row_outputs
from nemo_rl.algorithms.metric_utils import LEARNING_RATE_KEY
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.checkpoint import (
    AutomodelCheckpointManager,
    build_checkpoint_config,
)
from nemo_rl.models.automodel.data import (
    ProcessedMicrobatch,
    check_sequence_dim,
    get_microbatch_iterator,
    process_global_batch,
)
from nemo_rl.models.automodel.packed_attention import configure_packed_attention
from nemo_rl.models.automodel.pipeline_parallel import (
    ExecutionBatch,
    PipelineWeightExporter,
    broadcast_object_from_last_stage,
    broadcast_tensor_from_last_stage,
    pipeline_forward_backward,
    pipeline_forward_logprobs,
    pipeline_optimizer_part_ids,
    plan_execution_batches,
    release_pipeline_runtime_state,
)
from nemo_rl.models.automodel.router_replay import (
    microbatch_replay_context,
    router_replay_gates,
)
from nemo_rl.models.automodel.setup import (
    setup_distributed,
    setup_model_and_optimizer,
    setup_reference_model_state,
    validate_and_prepare_config,
)
from nemo_rl.models.automodel.train import (
    FullLogitsPostProcessor,
    LogprobsPostProcessor,
    LossPostProcessor,
    ScorePostProcessor,
    TopkLogitsPostProcessor,
    aggregate_training_statistics,
    automodel_forward_backward,
    forward_with_post_processing_fn,
    prepare_model_forward,
)
from nemo_rl.models.automodel.utils import (
    reference_model_state_items,
    release_moe_dispatcher_state,
)
from nemo_rl.models.megatron.router_replay import router_replay_enabled
from nemo_rl.models.policy import AutomodelConfig, PolicyConfig
from nemo_rl.models.policy.interfaces import (
    ColocatablePolicyInterface,
    LogprobOutputSpec,
    ScoreOutputSpec,
)
from nemo_rl.models.policy.utils import (
    LoraRefitMode,
    broadcast_hf_buckets_via_distributed_impl,
    enable_deterministic_algorithms,
    ensure_teacher_ipc_buffer,
    get_runtime_env_for_policy_worker,
    iter_named_tensor_buckets,
    materialize_refit_tensor,
    send_hf_buckets_via_ipc_actor_impl,
)
from nemo_rl.models.policy.workers.base_policy_worker import AbstractPolicyWorker
from nemo_rl.models.policy.workers.checkpoint_engine import (
    AutomodelCheckpointEngineSendMixin,
    PolicyCheckpointEngineMixin,
    maybe_preinit_nixl_checkpoint_engine,
)
from nemo_rl.models.policy.workers.patches import (
    apply_transformer_engine_patch,
)
from nemo_rl.telemetry.setup import (
    init_telemetry_worker,
    traced_worker_init,
)
from nemo_rl.utils.grad_norm import warn_if_inf_grad_norm
from nemo_rl.utils.nsys import wrap_with_nvtx_name
from nemo_rl.utils.packed_tensor import packed_broadcast_producer
from nemo_rl.utils.tensor_ops import pad_and_concat
from nemo_rl.utils.timer import Timer

_MODEL_OWNED_GRAD_DIVISOR_ATTR = "_nemo_model_owned_grad_divisor"


@dataclass(frozen=True, kw_only=True)
class _ModelOwnedRefitSpec:
    """One HF view and its source rank within the owner group."""

    source_rank: int
    name: str
    shape: torch.Size
    dtype: torch.dtype


def _refit_state_items(
    state_dict: Mapping[str, torch.Tensor],
) -> Iterator[tuple[str, torch.Tensor, torch.distributed.ProcessGroup | None]]:
    """Read ownership before detaching entries from state_dict(keep_vars=True)."""
    for name, value in state_dict.items():
        # Module extra state (e.g. Transformer Engine metadata) is not an HF weight.
        if name.rpartition(".")[2] == "_extra_state" or _is_lora_adapter_tensor(name):
            continue
        # AutoModel exposes ownership only through this optional parameter marker.
        if getattr(value, _MODEL_OWNED_GRAD_DIVISOR_ATTR, None) is None:
            owner_group = None
        elif not isinstance(value, DTensor):
            raise TypeError(f"Model-owned parameter {name!r} must be a DTensor")
        elif value.device_mesh.ndim != 1:
            raise ValueError(
                f"Model-owned DTensor {name!r} requires a 1D owner mesh, "
                f"got ndim={value.device_mesh.ndim}"
            )
        else:
            owner_group = value.device_mesh.get_group()
        tensor = value.detach() if isinstance(value, torch.Tensor) else value
        yield name, tensor, owner_group


def _gather_model_owned_views(
    model: nn.Module,
    name: str,
    tensor: torch.Tensor,
    *,
    process_group: torch.distributed.ProcessGroup,
    target_dtype: torch.dtype,
) -> tuple[dict[str, torch.Tensor], list[_ModelOwnedRefitSpec]]:
    """Gather HF metadata in owner order while keeping the views rank-local."""
    adapted_views = _maybe_adapt_tensor_to_hf(model, name, tensor)
    if any(isinstance(view, DTensor) for _, view in adapted_views):
        raise TypeError(
            f"State-dict adapter must export model-owned parameter {name!r} as "
            "rank-local tensors"
        )

    source_rank = torch.distributed.get_rank(process_group)
    local_specs = [
        _ModelOwnedRefitSpec(
            source_rank=source_rank,
            name=fqn,
            shape=view.shape,
            dtype=_refit_tensor_dtype(fqn, view, target_dtype),
        )
        for fqn, view in adapted_views
    ]
    owner_world_size = torch.distributed.get_world_size(process_group)
    gathered: list[list[_ModelOwnedRefitSpec] | None] = [None] * owner_world_size
    torch.distributed.all_gather_object(gathered, local_specs, group=process_group)

    seen_names: set[str] = set()
    ordered_specs: list[_ModelOwnedRefitSpec] = []
    for source_specs in gathered:
        assert source_specs is not None
        for spec in source_specs:
            if spec.name in seen_names:
                raise ValueError(
                    f"Duplicate model-owned HF refit key {spec.name!r} across owner ranks"
                )
            seen_names.add(spec.name)
            ordered_specs.append(spec)
    return dict(adapted_views), ordered_specs


def _validate_sc_moe_gates(gates: Iterable[Gate], *, dynamic: bool) -> None:
    for gate in gates:
        if gate.aux_loss_coeff != 0:
            raise ValueError(
                "AutoModel streaming, DAPO or dynamic batching requires MoE auxiliary loss "
                f"coefficient=0, got gate.aux_loss_coeff={gate.aux_loss_coeff}. "
                "For Qwen3.5, set "
                "policy.hf_config_overrides.text_config.router_aux_loss_coef: 0.0."
            )
        if dynamic and gate.bias_update_factor > 0:
            raise ValueError(
                "AutoModel SC dynamic batching requires MoE gate bias_update_factor=0, "
                f"got gate.bias_update_factor={gate.bias_update_factor}. "
                "Padding tokens can affect expert loads with both fixed and dynamic "
                "batching. Use a model with router bias updates disabled."
            )


def _validate_packed_moe_gates(gates: Iterable[Gate]) -> None:
    for gate in gates:
        if gate.aux_loss_coeff != 0 or gate.bias_update_factor > 0:
            raise ValueError(
                "AutoModel SC sequence packing requires zero MoE router auxiliary "
                "loss and disabled expert bias updates. Packed and dummy "
                "microbatches can contribute to router statistics independently "
                "of the masked policy loss."
            )


@dataclass
class _TrainStepState:
    """State owned by one SC optimizer step, independently of synchronous train."""

    loss_fn: LossFunction
    gbs: int
    mbs: int
    gates: list[tuple[Gate, Optional[torch.Tensor]]]
    local_valid_seqs: torch.Tensor
    local_valid_toks: torch.Tensor
    metric_normalizations: dict[str, MetricNormalizer]
    dispatched: bool = False
    deferred_normalization: bool = False
    failed: bool = False
    global_rows: int = 0
    num_chunks: int = 0
    all_mb_metrics: list[dict[str, Any]] = field(default_factory=list)
    metrics: Optional[dict[str, Any]] = None


def _refit_tensor_dtype(
    fqn: str, tensor: torch.Tensor, default_dtype: torch.dtype
) -> torch.dtype:
    """Preserve non-floating buffers and inference-critical FP32 state.

    Integer/bool buffers (e.g. the reduced-vocab draft's d2t index map) must
    keep their dtype — token ids are not representable in bf16. FP32
    ``e_score_correction_bias`` tensors are inference-critical MoE router
    state and must also stay FP32. SSM ``A_log`` and mHC hyper-connection
    ``hc_{attn,ffn}_{base,scale}`` parameters also remain FP32 in the
    inference model; downcasting their refit payload loses precision before
    the inference loader copies them into FP32 storage.

    Without optimizer-owned FP32 master weights, Automodel loads the model
    in FP32. With optimizer-owned masters, it loads the model in the runtime
    dtype, while individual parameters such as ``dt_bias`` may still be FP32.
    In either case, the inference engine's storage dtype determines which
    source FP32 tensors need to retain their precision. Add a leaf to the
    allowlist only if the pinned inference engines store it in FP32 and
    Automodel exports it in FP32 for every architecture in scope.
    """
    if not tensor.is_floating_point():
        return tensor.dtype
    preserve_fp32 = fqn.rsplit(".", maxsplit=1)[-1] in {
        "e_score_correction_bias",
        "A_log",
        "hc_attn_base",
        "hc_attn_scale",
        "hc_ffn_base",
        "hc_ffn_scale",
    }
    if preserve_fp32 and tensor.dtype == torch.float32:
        return tensor.dtype
    return default_dtype


def _native_lora_trainable_names(
    model: nn.Module, state_dict: Mapping[str, torch.Tensor]
) -> frozenset[str]:
    """Validate and return source tensors for native LoRA refit."""
    dynamic_router_modules = sorted(
        name
        for name, module in model.named_modules()
        if float(getattr(module, "bias_update_factor", 0.0)) > 0
    )
    if dynamic_router_modules:
        raise RuntimeError(
            "Native LoRA refit cannot synchronize dynamically updated MoE router "
            "buffers; nonzero bias_update_factor found in modules: "
            f"{dynamic_router_modules[:8]}. Use merged refit for this policy."
        )

    trainable_names = frozenset(
        canonical_parameter_fqn(name)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    )
    if not trainable_names:
        raise RuntimeError("Native LoRA refit found no trainable LoRA tensors.")

    missing_state = sorted(trainable_names - set(state_dict))
    if missing_state:
        raise RuntimeError(
            "Native LoRA refit could not find trainable parameters in the model "
            f"state dict: {missing_state[:8]}."
        )
    return trainable_names


def automodel_lora_params_generator(
    model: nn.Module, target_dtype: torch.dtype
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Yield HF-adapted LoRA A/B tensors for vLLM's native adapter runtime."""
    state_dict = model.state_dict()
    trainable_names = _native_lora_trainable_names(model, state_dict)
    factor_kinds_by_module: dict[str, set[str]] = {}
    emitted_names: set[str] = set()

    for name, tensor in state_dict.items():
        if name not in trainable_names:
            continue
        full_tensor = tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
        # vLLM consumes conventional per-expert PEFT factors. Requesting the
        # adapter's v4-compatible export also normalizes grouped-MoE factor
        # orientation instead of emitting Transformers v5 ParamWrapper tensors
        # whose A/B layout follows the grouped parameter storage.
        adapted_fqn_tensors = _maybe_adapt_tensor_to_hf(
            model, name, full_tensor, v4_compatible=True
        )
        if not adapted_fqn_tensors:
            raise RuntimeError(
                "Native LoRA refit state-dict adapter dropped trainable tensor "
                f"{name!r}."
            )

        for adapted_fqn, adapted_tensor in adapted_fqn_tensors:
            if adapted_fqn.endswith(".lora_A.weight"):
                module_name = adapted_fqn.removesuffix(".lora_A.weight")
                factor_kind = "A"
            elif adapted_fqn.endswith(".lora_B.weight"):
                module_name = adapted_fqn.removesuffix(".lora_B.weight")
                factor_kind = "B"
            else:
                raise RuntimeError(
                    "Native LoRA refit synchronizes only LoRA A/B tensors, but "
                    f"trainable parameter {name!r} converted to {adapted_fqn!r}. "
                    "Use merged refit for this policy."
                )
            if adapted_fqn in emitted_names:
                raise RuntimeError(
                    "Native LoRA refit state-dict adapter emitted duplicate tensor "
                    f"name {adapted_fqn!r}."
                )
            emitted_names.add(adapted_fqn)
            factor_kinds_by_module.setdefault(module_name, set()).add(factor_kind)
            yield (
                adapted_fqn,
                adapted_tensor.to(target_dtype, non_blocking=True).contiguous(),
            )

    incomplete_modules = sorted(
        module_name
        for module_name, factor_kinds in factor_kinds_by_module.items()
        if factor_kinds != {"A", "B"}
    )
    if incomplete_modules:
        raise RuntimeError(
            "Native LoRA refit requires complete A/B pairs after HF state-dict "
            f"adaptation; incomplete modules: {incomplete_modules[:8]}"
        )


def _module_params_generator(
    model: nn.Module, target_dtype: torch.dtype
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Generator that yields (name, tensor) pairs, converting DTensors to local tensors and adapting to HF format.

    Args:
        model: The model whose parameters to generate.
        target_dtype: The default dtype for refit tensors. Source-FP32
            ``e_score_correction_bias``, ``A_log``, and
            ``hc_{attn,ffn}_{base,scale}`` tensors retain FP32.

    Yields:
        Tuples of (fully_qualified_name, tensor) where tensors are converted to
        the refit dtype and made contiguous.
    """
    # Key the module map by the names ``state_dict()`` uses. With activation
    # checkpointing Automodel wraps every decoder block in torch's
    # ``CheckpointWrapper``, whose ``_checkpoint_wrapped_module.`` component
    # ``state_dict()`` strips but ``named_modules()`` keeps; keyed by raw module
    # names the lookup below missed every ``LinearLoRA`` inside a block and the
    # refit silently streamed bare base weights (generation never saw the
    # trained adapters). ``canonical_parameter_fqn`` is Automodel's own
    # state-dict spelling, shared with its checkpoint and optimizer code.
    module_map = {
        canonical_parameter_fqn(name): module for name, module in model.named_modules()
    }
    state_dict = model.state_dict(keep_vars=True)
    _assert_lora_modules_reachable(module_map, state_dict)
    for name, tensor, owner_group in _refit_state_items(state_dict):
        if owner_group is not None:
            local_by_name, ordered_specs = _gather_model_owned_views(
                model,
                name,
                tensor,
                process_group=owner_group,
                target_dtype=target_dtype,
            )
            for spec in ordered_specs:
                if spec.name in local_by_name:
                    view = (
                        local_by_name[spec.name]
                        .to(spec.dtype, non_blocking=True)
                        .contiguous()
                    )
                else:
                    view = torch.empty(
                        spec.shape, dtype=spec.dtype, device=tensor.device
                    )
                torch.distributed.broadcast(
                    view, group=owner_group, group_src=spec.source_rank
                )
                yield spec.name, view
                del view
            del local_by_name
            continue

        merged_tensor = _maybe_merge_lora_weight(module_map, name, tensor)
        adapted_fqn_tensors = _maybe_adapt_tensor_to_hf(model, name, merged_tensor)
        for adapted_fqn, adapted_tensor in adapted_fqn_tensors:
            refit_dtype = _refit_tensor_dtype(adapted_fqn, adapted_tensor, target_dtype)
            yield (
                adapted_fqn,
                adapted_tensor.to(refit_dtype, non_blocking=True).contiguous(),
            )
            del adapted_tensor
        del adapted_fqn_tensors
        del merged_tensor


def automodel_params_generator(
    model: nn.Module,
    target_dtype: torch.dtype,
    draft_model: Optional[nn.Module] = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Policy weights, followed by ``draft.<name>`` weights when co-training.

    The draft is a plain HF module (no LoRA, no state-dict adapter), so
    ``_module_params_generator``'s merge/adapt steps are no-ops for it.
    """
    yield from _module_params_generator(model, target_dtype)
    if draft_model is not None:
        from nemo_rl.models.automodel.draft.runtime import draft_refit_export_name

        for name, tensor in _module_params_generator(draft_model, target_dtype):
            yield f"draft.{draft_refit_export_name(name)}", tensor


def _assert_lora_modules_reachable(
    module_map: dict[str, nn.Module], state_dict: dict[str, Any]
) -> None:
    """Fail loudly if a LoRA module has no matching ``state_dict`` base weight.

    A LoRA module the merge cannot find reaches the inference engine as its
    bare base weight; nothing else reports it, and the only symptom is a
    slowly growing train/generation logprob mismatch many steps later.
    """
    unreachable = []
    for name, module in module_map.items():
        if isinstance(module, LinearLoRA):
            base_names = (f"{name}.weight",)
        elif hasattr(module, "lora_gate_and_up_A"):
            base_names = tuple(
                f"{name}.{leaf}" if name else leaf
                for leaf in _GROUPED_EXPERT_BASE_WEIGHTS
            )
        else:
            continue
        unreachable.extend(fqn for fqn in base_names if fqn not in state_dict)
    unreachable.sort()
    if unreachable:
        raise RuntimeError(
            f"{len(unreachable)} LoRA base weight(s) have no matching state_dict "
            f"entry, so the refit would drop their LoRA update: {unreachable[:5]}. "
            "A module wrapper is rewriting parameter names in a way "
            "canonical_parameter_fqn does not undo."
        )


# Automodel's grouped-expert LoRA (GroupedExpertsLoRA / GroupedExpertsDeepEPLoRA) keeps its
# adapters as bare parameters on the expert module rather than as LinearLoRA submodules, so
# neither the skip filters nor the merge below recognise them without these helpers. Without
# them the adapters are streamed to the inference engine as unknown keys and the base expert
# weights are refit unmerged, i.e. generation silently uses an unadapted policy.
_GROUPED_EXPERT_LORA_ADAPTERS = (
    "lora_gate_and_up_A",
    "lora_gate_and_up_B",
    "lora_down_A",
    "lora_down_B",
)
_GROUPED_EXPERT_BASE_WEIGHTS = ("gate_and_up_projs", "down_projs")


def _is_lora_adapter_tensor(fqn: str) -> bool:
    """True for adapter tensors to exclude from merged-weight refitting."""
    if fqn.endswith(".lora_A.weight") or fqn.endswith(".lora_B.weight"):
        return True
    return fqn.rpartition(".")[2] in _GROUPED_EXPERT_LORA_ADAPTERS


def _grouped_expert_lora_adapters(
    module_map: dict[str, nn.Module], fqn: str
) -> tuple[Optional[nn.Module], Optional[tuple[torch.Tensor, torch.Tensor]]]:
    """Return (module, (A, B)) when `fqn` is a grouped-expert base weight carrying LoRA."""
    parent_name, _, leaf = fqn.rpartition(".")
    if leaf not in _GROUPED_EXPERT_BASE_WEIGHTS:
        return None, None
    module = module_map.get(parent_name)
    if module is None or not hasattr(module, "lora_gate_and_up_A"):
        return None, None
    if leaf == "gate_and_up_projs":
        return module, (module.lora_gate_and_up_A, module.lora_gate_and_up_B)
    return module, (module.lora_down_A, module.lora_down_B)


def _full_tensor_if_dtensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


@torch.no_grad()
def _maybe_merge_lora_weight(
    module_map: dict[str, nn.Module],
    fqn: str,
    tensor: torch.Tensor,
) -> torch.Tensor:
    """Return the full refit weight with any LoRA update merged in FP32."""
    expert_module, expert_adapters = _grouped_expert_lora_adapters(module_map, fqn)
    if expert_module is not None and expert_adapters is not None:
        # DTensor bmm preserves the expert batch shard. An additional FSDP
        # shard can split the contraction dimension, so gather those inputs first.
        can_merge_locally = (
            isinstance(tensor, DTensor)
            and tensor.placements == (Shard(0),)
            and all(
                isinstance(adapter, DTensor)
                and adapter.device_mesh == tensor.device_mesh
                and adapter.placements == tensor.placements
                for adapter in expert_adapters
            )
        )
        if can_merge_locally:
            lora_a, lora_b = expert_adapters
        else:
            tensor = _full_tensor_if_dtensor(tensor)
            lora_a, lora_b = map(_full_tensor_if_dtensor, expert_adapters)

        # Grouped experts use x @ W + (x @ A @ B) * scale, without a transpose.
        delta = torch.bmm(
            lora_a.to(device=tensor.device, dtype=torch.float32),
            lora_b.to(device=tensor.device, dtype=torch.float32),
        )
        # Match dense LoRA's single-rounded fp32 merge without mutating the base.
        merged = tensor.to(torch.float32) + delta * expert_module.scale
        del delta
        merged = merged.to(tensor.dtype)
        return _full_tensor_if_dtensor(merged)

    tensor = _full_tensor_if_dtensor(tensor)
    if not fqn.endswith(".weight"):
        return tensor
    module_name = fqn[: -len(".weight")]
    module = module_map.get(module_name)
    if not isinstance(module, LinearLoRA):
        return tensor
    if not (hasattr(module, "lora_A") and hasattr(module, "lora_B")):
        return tensor

    lora_a = (
        module.lora_A.weight.full_tensor()
        if isinstance(module.lora_A.weight, DTensor)
        else module.lora_A.weight
    )
    lora_b = (
        module.lora_B.weight.full_tensor()
        if isinstance(module.lora_B.weight, DTensor)
        else module.lora_B.weight
    )
    # LinearLoRA._init_adapter always sets ``scale = alpha / dim``.
    scale = getattr(module, "scale", 1.0)

    # Merge in fp32 and round once: computing ``B @ A`` and the sum in the base
    # dtype (bf16 in practice) rounds twice and can differ from an offline fp32
    # merge of the same adapter by one bf16 ulp per element.
    lora_a = lora_a.to(device=tensor.device, dtype=torch.float32)
    lora_b = lora_b.to(device=tensor.device, dtype=torch.float32)
    merged = tensor.to(torch.float32) + torch.matmul(lora_b, lora_a) * scale
    return merged.to(tensor.dtype)


def _maybe_adapt_tensor_to_hf(
    model_part: nn.Module,
    fqn: str,
    tensor: torch.Tensor,
    quantization: bool = False,
    v4_compatible: bool = False,
) -> list[tuple[str, torch.Tensor]]:
    adapter = getattr(model_part, "state_dict_adapter", None)
    if adapter:
        adapter_kwargs = {
            "exclude_key_regex": r".*_extra_state.*",
            "quantization": quantization,
        }
        if v4_compatible:
            adapter_kwargs["v4_compatible"] = True
        return adapter.convert_single_tensor_to_hf(fqn, tensor, **adapter_kwargs)
    return [(fqn, tensor)]


# Classes with @ray.remote can't be inherited from, so we split the implementation out.
# This is useful when using worker extension classes.
class AutomodelPolicyWorkerImpl(
    TQWorkerMixin,
    AutomodelCheckpointEngineSendMixin,
    PolicyCheckpointEngineMixin,
    AbstractPolicyWorker,
    ColocatablePolicyInterface,
):
    _sc_packing: bool = False

    def __repr__(self) -> str:
        """Customizes the actor's prefix in the Ray logs.

        This makes it easier to identify which worker is producing specific log messages.
        """
        if torch.distributed.is_initialized():
            return f"{self.__class__.__qualname__}[rank={torch.distributed.get_rank()}]"
        else:
            return f"{self.__class__.__qualname__}"

    def _get_replica_group(self) -> Optional[Any]:
        """Group sharing input data and one TQ write-back leader within a DP rank."""
        return self.device_mesh[("pp", "cp", "tp")]._flatten().get_group()

    def _local_coords(self) -> dict[str, int]:
        return {
            "tensor_parallel": self.device_mesh["tp"].get_local_rank(),
            "context_parallel": self.device_mesh["cp"].get_local_rank(),
            "pipeline_parallel": self.device_mesh["pp"].get_local_rank(),
        }

    @traced_worker_init("rl.policy.load_model", **{"rl.backend": "automodel"})
    def __init__(
        self,
        config: PolicyConfig,
        weights_path: Optional[str] = None,
        optimizer_path: Optional[str] = None,
        init_optimizer: bool = True,
        init_reference_model: bool = True,
        **kwargs: Any,
    ):
        """Initialize the AutomodelPolicyWorker."""
        if config["automodel_cfg"].get("deterministic"):
            enable_deterministic_algorithms()
        # Apply TE patch until TE is upgraded to 2.10.0
        apply_transformer_engine_patch()

        from nemo_rl.distributed.numa_utils import bind_to_gpu_numa

        # Pin to this worker's GPU-local CPUs/memory before model load; FSDP's
        # D2H paths (weight refit, optimizer/checkpoint offload) benefit.
        # ray.get_gpu_ids()[0] is the physical GPU index that keys the affinity
        # file, and reading it does not initialize CUDA.
        bind_to_gpu_numa(int(ray.get_gpu_ids()[0]))

        # OTel providers are process-global, so the driver's setup does not
        # reach this actor. No-op unless telemetry is enabled.
        init_telemetry_worker()

        # Store configuration
        self.cfg = config

        # Reconstruct tokenizer/processor locally to avoid pickling across
        # incompatible transformers versions (v4 head node → v5 worker).
        from nemo_rl.models.automodel.setup import get_tokenizer

        use_processor = config["tokenizer"].get("use_processor", False)
        result = get_tokenizer(config["tokenizer"], get_processor=use_processor)
        if use_processor:
            self.processor = result
            self.tokenizer = result.tokenizer
        else:
            self.tokenizer = result
            self.processor = None
        self.is_vlm = self.processor is not None
        self.lora_enabled = (
            config["automodel_cfg"].get("lora_cfg", {}).get("enabled", False)
        )
        generation_config = config.get("generation")
        if self.lora_enabled and generation_config is not None:
            generation_dict = cast(dict[str, Any], generation_config)
            self.lora_refit_mode: LoraRefitMode = generation_dict["lora_refit_mode"]

        print(f"Initializing AutomodelPolicyWorker with is_vlm={self.is_vlm}")

        # Initialize checkpoint manager
        self.checkpoint_manager: Optional[AutomodelCheckpointManager] = None

        # Persistent CUDA IPC buffer for cross-tokenizer teacher logits.
        # Allocated once on first ``get_full_logits_ipc`` call (or
        # reallocated if dims grow), with fresh logits ``.copy_()``-ed into
        # each microbatch slot per step and exposed via a stable IPC handle
        # captured at allocation. Persistent storage means the producer never
        # frees between steps, so the consumer can safely hold a view into the
        # IPC-imported storage without pinning an orphaned producer allocation.
        self._teacher_ipc_storage: Optional[torch.Tensor] = None
        self._teacher_ipc_handle: Optional[tuple[Any, ...]] = None

        # Validate configuration and prepare runtime settings
        runtime_config = validate_and_prepare_config(
            config=config,
            processor=self.processor,
            rank=0,  # Temporary, will be updated after distributed init
        )

        # Set up distributed environment (returns DistributedContext)
        distributed_context = setup_distributed(
            config=config,
            runtime_config=runtime_config,
        )
        # Set instance attributes from distributed context
        self.rank = torch.distributed.get_rank()
        self.timer = Timer(context={"worker": "automodel_policy", "rank": self.rank})
        self._train_step_state: Optional[_TrainStepState] = None
        self._train_step_commit_failed = False
        self.device_mesh = distributed_context.device_mesh
        self.dp_mesh = self.device_mesh["dp"]
        self.tp_mesh = self.device_mesh["tp"]
        self.cp_mesh = self.device_mesh["cp"]
        self.pp_mesh = self.device_mesh["pp"]
        self.moe_mesh = distributed_context.moe_mesh
        self.dp_size = distributed_context.dp_size
        self.tp_size = distributed_context.tp_size
        self.cp_size = distributed_context.cp_size
        self._nixl_preinit_agent = maybe_preinit_nixl_checkpoint_engine(config)

        # Initialize checkpoint manager now that distributed is set up
        requires_synchronous_checkpoint = (
            getattr(runtime_config.model_config, "model_type", None) == "deepseek_v4"
        )
        automodel_cfg = config["automodel_cfg"]
        checkpoint_config = build_checkpoint_config(
            automodel_cfg,
            model_repo_id=config["model_name"],
            dequantize_base_checkpoint=config.get("dequantize_base_checkpoint", False),
            is_peft=self.lora_enabled,
            # Automodel's process-based async DCP cannot serialize the
            # HF-adapted DeepSeek-V4 DTensor/view state. Other v2 models keep
            # the pre-existing async checkpoint path.
            is_async=not requires_synchronous_checkpoint,
        )
        self._init_checkpoint_manager(
            config_updates=checkpoint_config,
        )

        # Set up model and optimizer.
        # When a reference policy is needed on a resumed run, defer the NeMo RL
        # checkpoint load: setup_model_and_optimizer restores `weights_path`
        # internally, and capturing the reference from the restored model would
        # re-anchor the KL reference to the resumed step on every resume (a
        # rolling anchor), granting the policy a fresh drift budget per resume.
        # Instead, build the model from the pristine base weights, capture the
        # reference, then load the checkpoint below.
        defer_checkpoint_load = init_reference_model and bool(weights_path)
        if defer_checkpoint_load:
            print(
                "Deferring NeMo RL checkpoint load until after the KL reference "
                "is captured from base weights; the 'No weights path provided' "
                "message from setup_model_and_optimizer is expected on this path."
            )
        model_and_optimizer_state = setup_model_and_optimizer(
            config=config,
            tokenizer=self.tokenizer,
            runtime_config=runtime_config,
            distributed_context=distributed_context,
            checkpoint_manager=self.checkpoint_manager,
            is_vlm=self.is_vlm,
            init_optimizer=init_optimizer,
            weights_path=None if defer_checkpoint_load else weights_path,
            optimizer_path=None if defer_checkpoint_load else optimizer_path,
        )

        # Set instance attributes from model and optimizer state. Access by
        # field name (not positional unpacking) so optional fields appended to
        # ModelAndOptimizerState stay backward compatible across workers.
        self.pipeline = model_and_optimizer_state.pipeline
        self.model = model_and_optimizer_state.model
        self.optimizer = model_and_optimizer_state.optimizer
        self.scheduler = model_and_optimizer_state.scheduler
        self.is_hf_model = model_and_optimizer_state.is_hf_model
        self.is_moe_model = model_and_optimizer_state.is_moe_model

        self._is_reward_model = model_and_optimizer_state.is_reward_model
        self.model_class = model_and_optimizer_state.model_class
        self.model_config = model_and_optimizer_state.model_config
        self.peft_config = model_and_optimizer_state.peft_config
        self.autocast_enabled = model_and_optimizer_state.autocast_enabled
        self.draft_model = model_and_optimizer_state.draft_model
        self.composite_model = model_and_optimizer_state.composite_model

        # Draft co-training runtime (draft loss, hidden capture, grad-norm
        # reporting). Present when policy.draft is enabled on this backend:
        # dspark/dflash share DSparkRuntime (dflash is the markov-free,
        # confidence-free subset), eagle3 uses the TTT Eagle3Runtime. Built in
        # setup_model_and_optimizer (mirrors Megatron, which attaches the
        # draft during its own setup and has the worker only read it back).
        self.draft_runtime = model_and_optimizer_state.draft_runtime

        # R3: the policy's replayable MoE gates, fixed for the model's lifetime.
        self._router_replay_gates = (
            router_replay_gates(self.model) if router_replay_enabled(config) else None
        )
        if self._router_replay_gates == []:
            raise RuntimeError(
                "policy.router_replay.enabled but the model has no RouterReplay gates. R3 "
                "needs an MoE model whose Automodel class builds its gates from "
                "moe_overrides (enable_routing_replay), with "
                "automodel_kwargs.backend.fake_balanced_gate off."
            )

        # Initialize reference model if requested. With deferred loading the
        # model still holds the base (model_name) weights here, so the KL
        # reference stays anchored to the same policy across resumes.
        self.reference_model_state_dict = None
        if init_reference_model:
            self.reference_model_state_dict = setup_reference_model_state(
                self.model, lora_enabled=self.lora_enabled
            )

        self._weight_exporter = (
            PipelineWeightExporter(
                self.pipeline,
                local_params=lambda: _module_params_generator(self.model, self.dtype),
            )
            if self.pipeline is not None
            else None
        )

        if defer_checkpoint_load:
            self.load_checkpoint(weights_path, optimizer_path)

        # Set instance attributes from runtime config (tuple unpacking)
        (
            self.model_class,  # Already set above, but includes in tuple for completeness
            self.model_config,  # Already set above, but includes in tuple for completeness
            self.hf_config_overrides,
            self.allow_flash_attn_args,
            self.attn_impl,
            self.dtype,
            self.enable_seq_packing,
            self.max_grad_norm,
            self.cpu_offload,
            self.offload_optimizer_for_logprob,
            self.is_generation_colocated,
            self.sampling_params,
            _runtime_is_reward_model,  # Duplicate, already set as _is_reward_model
        ) = runtime_config

    def validate_sc_moe_gates(self) -> None:
        """Check loaded MoE gates for streaming, DAPO and dynamic batching."""
        _validate_sc_moe_gates(
            (module for module in self.model.modules() if isinstance(module, Gate)),
            dynamic=self.cfg["dynamic_batching"]["enabled"],
        )

    def configure_sequence_packing(self) -> None:
        """Check the loaded routers and configure model-specific packed attention."""
        _validate_packed_moe_gates(
            module for module in self.model.modules() if isinstance(module, Gate)
        )
        configure_packed_attention(self.model)
        self._sc_packing = True

    def validate_sc_lora(self) -> None:
        """Check the loaded modules after AutoModel has applied the LoRA targets."""
        tied_lm_head = is_tied_word_embeddings(self.model)
        for name, module in self.model.named_modules():
            # PEFT checkpoints save adapters only, not mutable router buffers.
            if isinstance(module, Gate) and module.bias_update_factor > 0:
                raise ValueError(
                    f"AutoModel SC LoRA requires gate_bias_update_factor=0 at {name}: "
                    "PEFT checkpoints cannot restore dynamic router bias."
                )
            if (
                tied_lm_head
                and isinstance(module, LinearLoRA)
                and canonical_parameter_fqn(name).rsplit(".", 1)[-1] == "lm_head"
            ):
                raise ValueError(
                    "AutoModel SC merged LoRA cannot refit a tied lm_head separately "
                    "from the input embeddings. Set match_all_linear=false and "
                    "exclude lm_head from the LoRA targets."
                )

    def _update_moe_gate_bias_if_supported(self) -> None:
        """Update the non-gradient MoE routing bias after the optimizer step."""
        update_moe_gate_bias = getattr(self.model, "update_moe_gate_bias", None)
        if update_moe_gate_bias is not None:
            update_moe_gate_bias()

    def _raise_if_pipeline_parallel(self, feature: str) -> None:
        """Reject a worker feature that has no pipeline-parallel implementation."""
        if self.pipeline is not None:
            raise NotImplementedError(
                f"{feature} is not supported with "
                "policy.automodel_cfg.pipeline_parallel_size > 1."
            )

    def _autocast_context(self) -> AbstractContextManager[Any]:
        """Return the worker-owned precision context for one microbatch."""
        if not self.autocast_enabled:
            return nullcontext()
        return torch.autocast(device_type="cuda", dtype=self.dtype)

    def set_rollout_num_gpus_per_engine(self, num_gpus_per_engine: int) -> None:
        """Record the rollout engine's TP size for later use by weight-streaming refit."""
        self._rollout_num_gpus_per_engine = num_gpus_per_engine

    def _make_loss_post_processor(
        self, loss_fn: LossFunction, *, draft_runtime: Optional[Any]
    ) -> LossPostProcessor:
        """Build the loss post-processor shared by ``train`` and the SC step."""
        return LossPostProcessor(
            loss_fn=loss_fn,
            cfg=self.cfg,
            cp_mesh=self.cp_mesh,
            cp_size=self.cp_size,
            dp_size=self.dp_size,
            enable_seq_packing=self.enable_seq_packing,
            sampling_params=self.sampling_params,
            draft_runtime=draft_runtime,
            tp_mesh=self.tp_mesh,
        )

    def _forward_backward(
        self,
        data_iterator: Iterator[ProcessedMicrobatch],
        loss_post_processor: LossPostProcessor,
        *,
        forward_only: bool,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
        sequence_dim: int,
        num_global_batches: int,
        num_valid_microbatches: int,
        on_microbatch_start: Callable[[int], None],
    ) -> list[Tuple[Any, dict[str, Any]]]:
        """Run one global batch's microbatches with this worker's model wiring."""
        return automodel_forward_backward(
            model=self.model,
            data_iterator=data_iterator,
            post_processing_fn=loss_post_processor,
            device_mesh=self.device_mesh,
            padding_token_id=self.tokenizer.pad_token_id or 0,
            autocast_context_factory=self._autocast_context,
            forward_only=forward_only,
            allow_flash_attn_args=self.allow_flash_attn_args,
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
            sampling_params=self.sampling_params,
            sequence_dim=sequence_dim,
            dp_size=self.dp_size,
            cp_size=self.cp_size,
            num_global_batches=num_global_batches,
            num_valid_microbatches=num_valid_microbatches,
            on_microbatch_start=on_microbatch_start,
            router_replay_gates=self._router_replay_gates,
        )

    def _clip_policy_grad_norm(self) -> torch.Tensor:
        """Sync TP-replicated gradients, clip, and return the pre-clip norm on CPU.

        Call once per optimizer update. num_label_tokens=None avoids rescaling
        gradients already normalized by the loss.
        """
        synchronize_tp_replica_gradients([self.model], self.device_mesh)
        grad_norm = scale_grads_and_clip_grad_norm(
            self.max_grad_norm,
            [self.model],
            norm_type=2.0,
            pp_enabled=self.pipeline is not None,
            device_mesh=self.device_mesh,
            moe_mesh=self.moe_mesh,
            ep_axis_name="ep"
            if self.moe_mesh is not None and "ep" in self.moe_mesh.mesh_dim_names
            else None,
            pp_axis_name="pp" if self.pipeline is not None else None,
            foreach=True,
            num_label_tokens=None,
            dp_group_size=self.dp_size * self.cp_size,
        )
        grad_norm = torch.tensor(grad_norm, device="cpu", dtype=torch.float32)
        warn_if_inf_grad_norm(grad_norm)
        return grad_norm

    @wrap_with_nvtx_name("automodel_policy_worker/train")
    def train(
        self,
        data: BatchedDataDict[Any],
        loss_fn: LossFunction,
        eval_mode: bool = False,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
        check_dim_skip_keys: Optional[Iterable[str]] = None,
    ) -> dict[str, Any]:
        """Train the policy on a batch of data with a given loss function."""
        self.timer.start("train")
        if gbs is None:
            gbs = self.cfg["train_global_batch_size"]
        if mbs is None:
            mbs = self.cfg["train_micro_batch_size"]
        local_gbs = gbs // self.dp_size
        total_dataset_size = torch.tensor(data.size, device="cuda")
        torch.distributed.all_reduce(
            total_dataset_size,
            op=torch.distributed.ReduceOp.SUM,
            group=self.dp_mesh.get_group(),
        )
        num_global_batches = int(total_dataset_size.item()) // gbs

        # Validate sequence dimension
        sequence_dim, _ = check_sequence_dim(data, skip_keys=check_dim_skip_keys)

        # Draft co-training is active only for real training steps; eval and
        # logprob forwards never run capture hooks or the draft loss.
        draft_runtime = self.draft_runtime if not eval_mode else None

        if eval_mode:
            ctx: AbstractContextManager[Any] = torch.no_grad()
            self.model.eval()
        else:
            ctx = nullcontext()
            # Ensure model is in training mode
            self.model.train()
            if draft_runtime is not None:
                self.draft_model.train()

        # Create loss post-processor
        loss_post_processor = self._make_loss_post_processor(
            loss_fn, draft_runtime=draft_runtime
        )

        # Setup cache clearing callback if configured
        empty_cache_steps = self.cfg.get("automodel_cfg", {}).get(
            "clear_cache_every_n_steps"
        )
        if empty_cache_steps:
            warnings.warn(
                f"Emptying cache every {empty_cache_steps} microbatches; doing so unnecessarily would incur a large performance overhead.",
            )

        def on_microbatch_start(mb_idx):
            if empty_cache_steps and mb_idx % empty_cache_steps == 0:
                torch.cuda.empty_cache()

        with ctx:
            # Get data from batch and move to device
            data = data.to("cuda")

            losses = []
            all_mb_metrics = []
            for gb_idx in range(num_global_batches):
                # Process global batch and compute normalization factors
                gb_result = process_global_batch(
                    data,
                    loss_fn,
                    self.dp_mesh.get_group(),
                    batch_idx=gb_idx,
                    batch_size=local_gbs,
                )
                batch = gb_result["batch"]
                global_valid_seqs = gb_result["global_valid_seqs"]
                global_valid_toks = gb_result["global_valid_toks"]

                self.optimizer.zero_grad()

                if self.pipeline is not None:
                    execution_batches = self._plan_execution_batches(batch, mbs)
                    mb_results = pipeline_forward_backward(
                        self.pipeline,
                        execution_batches,
                        loss_post_processor,
                        autocast_context_factory=self._autocast_context,
                        forward_only=eval_mode,
                        global_valid_seqs=global_valid_seqs,
                        global_valid_toks=global_valid_toks,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                        dp_size=self.dp_size,
                        cp_size=self.cp_size,
                        num_global_batches=num_global_batches,
                    )
                    iterator_len = sum(
                        execution_batch.num_real_microbatches
                        for execution_batch in execution_batches
                    )
                else:
                    processed_iterator, iterator_len = get_microbatch_iterator(
                        batch,
                        cast(dict[str, Any], self.cfg),
                        mbs,
                        self.dp_mesh,
                        tokenizer=self.tokenizer,
                    )

                    mb_results = self._forward_backward(
                        processed_iterator,
                        loss_post_processor,
                        forward_only=eval_mode,
                        global_valid_seqs=global_valid_seqs,
                        global_valid_toks=global_valid_toks,
                        sequence_dim=sequence_dim,
                        num_global_batches=num_global_batches,
                        num_valid_microbatches=iterator_len,
                        on_microbatch_start=on_microbatch_start,
                    )

                # Extract losses and metrics from results
                mb_losses = []
                for mb_idx, (loss, loss_metrics) in enumerate(mb_results):
                    # Only process valid (non-dummy) batches for metrics
                    if mb_idx < iterator_len:
                        num_valid_samples = loss_metrics["num_valid_samples"]
                        loss_metrics[LEARNING_RATE_KEY] = self.optimizer.param_groups[
                            0
                        ]["lr"]
                        if self.draft_model is not None:
                            # param_groups[0] is "policy" (see
                            # DSPARK_OPTIMIZER_GROUP_NAMES); the draft's own
                            # lr is otherwise never logged anywhere, so its
                            # schedule can't be verified from wandb/TB.
                            loss_metrics["draft_lr"] = self.optimizer.param_groups[1][
                                "lr"
                            ]
                        loss_metrics["global_valid_seqs"] = global_valid_seqs.item()
                        loss_metrics["global_valid_toks"] = global_valid_toks.item()

                        if num_valid_samples > 0:
                            # Metrics were materialized together by the loss;
                            # undo this worker's per-global-batch scaling without
                            # synchronizing the loss tensor again.
                            mb_losses.append(loss_metrics["loss"] * num_global_batches)
                            all_mb_metrics.append(loss_metrics)

                grad_norm: Optional[torch.Tensor] = None
                if not eval_mode:
                    # The policy is clipped on its own (Megatron-path parity):
                    # a shared global clip let the draft's larger gradients
                    # scale down the policy's updates on every step. The draft
                    # is clipped separately below.
                    grad_norm = self._clip_policy_grad_norm()

                    # Independent draft clip with the same max norm; the
                    # returned pre-clip norm doubles as the reported metric.
                    if draft_runtime is not None:
                        synchronize_tp_replica_gradients(
                            [self.draft_model], self.device_mesh
                        )
                        draft_grad_norm = float(
                            scale_grads_and_clip_grad_norm(
                                self.max_grad_norm,
                                [self.draft_model],
                                norm_type=2.0,
                                pp_enabled=False,
                                device_mesh=self.device_mesh,
                                moe_mesh=None,
                                ep_axis_name=None,
                                pp_axis_name=None,
                                foreach=True,
                                num_label_tokens=1,
                                dp_group_size=self.dp_size * self.cp_size,
                            )
                        )

                    # Update parameters and the non-gradient MoE routing bias.
                    self.optimizer.step()
                    self._update_moe_gate_bias_if_supported()

                losses.append(torch.tensor(mb_losses).sum().item())

            if self.pipeline is not None:
                losses, all_mb_metrics = broadcast_object_from_last_stage(
                    self.pipeline, (losses, all_mb_metrics)
                )

            # release gradient memory before rollouts
            self.optimizer.zero_grad()
            # increment scheduler after all batches in rollout are processed
            if not eval_mode:
                self.scheduler.step()
            # dynamic batch and sequence dims causes alot of fragmentation, so clear
            # the memory allocator before moving on
            torch.cuda.empty_cache()

            # Aggregate training statistics across microbatches and ranks
            metrics = aggregate_training_statistics(
                losses=losses,
                all_mb_metrics=all_mb_metrics,
                grad_norm=grad_norm,
                dp_group=self.dp_mesh.get_group(),
                dtype=self.dtype,
            )
            if draft_runtime is not None:
                # Like grad_norm, this reflects the last global batch. Returned
                # as a CPU tensor to match the Megatron worker's return type
                # (the trainer calls .numpy() on it).
                metrics["draft_grad_norm"] = torch.tensor(
                    draft_grad_norm, device="cpu", dtype=torch.float32
                )

            self.timer.stop("train")
            return metrics

    def begin_train_step(
        self,
        loss_fn: LossFunction,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
    ) -> None:
        """Open an SC step, retaining ownership until finish or abort."""
        if self._train_step_commit_failed:
            raise RuntimeError("SC commit failed; restart the run from a checkpoint")
        if self._train_step_state is not None:
            raise RuntimeError("a train step is already open; finish or abort it first")
        if self.optimizer is None or self.scheduler is None:
            raise RuntimeError("an SC step requires an optimizer and scheduler")
        batch_size = self.cfg["train_global_batch_size"] if gbs is None else gbs
        micro_batch_size = self.cfg["train_micro_batch_size"] if mbs is None else mbs
        dynamic = self.cfg["dynamic_batching"]["enabled"]
        variable = dynamic or self.enable_seq_packing
        alignment = self.dp_size if variable else self.dp_size * micro_batch_size
        if batch_size <= 0 or micro_batch_size <= 0 or batch_size % alignment != 0:
            divisor = (
                "DP size for dynamic batching or sequence packing"
                if variable
                else "DP size × MBS"
            )
            raise ValueError(
                f"GBS and MBS must be positive and GBS must be divisible by {divisor}, "
                f"got gbs={batch_size}, mbs={micro_batch_size}, dp_size={self.dp_size}"
            )
        if (
            self.pipeline is not None
            and micro_batch_size != self.pipeline.pp_microbatch_size
        ):
            raise ValueError(
                "Pipeline parallelism runs microbatches of "
                f"{self.pipeline.pp_microbatch_size} samples "
                "(policy.train_micro_batch_size), but this step requested "
                f"mbs={micro_batch_size}."
            )
        state = _TrainStepState(
            loss_fn=loss_fn,
            gbs=batch_size,
            mbs=micro_batch_size,
            # AutoModel Gate keeps this training accumulator outside state_dict.
            gates=[
                (
                    module,
                    module._cumulative_expert_load.detach().clone()
                    if module._cumulative_expert_load is not None
                    else None,
                )
                for module in self.model.modules()
                if isinstance(module, Gate)
            ],
            local_valid_seqs=torch.tensor(0.0, dtype=torch.float64, device="cuda"),
            local_valid_toks=torch.tensor(0.0, dtype=torch.float64, device="cuda"),
            metric_normalizations=loss_fn.metric_normalizations
            if isinstance(loss_fn, ClippedPGLossFn)
            else {},
        )
        if dynamic:
            _validate_sc_moe_gates((gate for gate, _ in state.gates), dynamic=True)
        self.optimizer.zero_grad()
        self.model.train()
        self._train_step_state = state

    def train_microbatch(self, data: BatchedDataDict[Any]) -> dict[str, Any]:
        """Accumulate one aligned dispatch without committing the optimizer.

        Returns the loss's per-row outputs in ``data`` row order, keyed by the
        names in its ``row_output_kinds`` and the in-loss keep mask, each present
        only when the loss returns it.
        """
        state = self._train_step_state
        if state is None:
            raise RuntimeError("begin_train_step must precede train_microbatch")
        if state.failed:
            raise RuntimeError(
                "train dispatch failed; abort this step before continuing"
            )
        if state.dispatched and not state.deferred_normalization:
            raise RuntimeError(
                "AutoModel SC accepts exactly one full-batch dispatch per step"
            )
        try:
            return self._train_microbatch_body(state, data)
        except Exception:
            state.failed = True
            raise

    def _train_dispatch_rows(self, state: _TrainStepState, local_rows: int) -> int:
        """Count rows in a dispatch and reject invalid rank participation."""
        dp_group = self.dp_mesh.get_group()
        if self.enable_seq_packing:
            sizes = torch.tensor([local_rows, int(local_rows == 0)], device="cuda")
            torch.distributed.all_reduce(sizes, group=dp_group)
            global_rows, empty_ranks = sizes.tolist()
            if empty_ranks or state.global_rows + global_rows > state.gbs:
                raise ValueError(
                    "AutoModel SC packing requires at least one sample on each rank "
                    f"and at most {state.gbs} samples per step; received "
                    f"{global_rows} samples across this dispatch with "
                    f"{empty_ranks} empty DP ranks. Abort this step."
                )
            return global_rows

        sizes = torch.tensor([local_rows, -local_rows], device="cuda")
        torch.distributed.all_reduce(
            sizes, op=torch.distributed.ReduceOp.MIN, group=dp_group
        )
        minimum, negative_maximum = sizes.tolist()
        global_rows = minimum * self.dp_size
        local_gbs = state.gbs // self.dp_size
        dynamic = self.cfg["dynamic_batching"]["enabled"]
        if (
            minimum != -negative_maximum
            or minimum <= 0
            or (not dynamic and minimum % state.mbs)
            or state.global_rows + global_rows > state.gbs
        ):
            raise ValueError(
                f"AutoModel SC requires equal positive rows on every DP rank "
                f"(MBS-aligned for static batching), "
                f"without exceeding {local_gbs} rows per step; "
                f"received between {minimum} and {-negative_maximum}. Abort this step."
            )
        return global_rows

    def _train_microbatch_body(
        self, state: _TrainStepState, data: BatchedDataDict[Any]
    ) -> dict[str, Any]:
        """Run a dispatch, retaining numerator gradients for partial batches."""
        global_rows = self._train_dispatch_rows(state, data.size)
        if not state.dispatched:
            state.deferred_normalization = global_rows < state.gbs
            if state.deferred_normalization:
                self._raise_if_pipeline_parallel("SingleController streaming training")
                if not self.cfg["dynamic_batching"]["enabled"]:
                    _validate_sc_moe_gates(
                        (gate for gate, _ in state.gates), dynamic=False
                    )
        state.dispatched = True
        with self.timer.time("train"):
            sequence_dim, _ = check_sequence_dim(data)
            self.model.train()
            loss_post_processor = self._make_loss_post_processor(
                state.loss_fn, draft_runtime=None
            )
            # The full-batch path runs only with AutoModel enabled, so the
            # disabled variant of the union cannot occur here.
            automodel_cfg = cast(AutomodelConfig, self.cfg["automodel_cfg"])
            empty_cache_steps = automodel_cfg.get("clear_cache_every_n_steps")

            def on_microbatch_start(mb_idx: int) -> None:
                if empty_cache_steps and mb_idx % empty_cache_steps == 0:
                    torch.cuda.empty_cache()

            if state.deferred_normalization:
                batch = data.to("cuda")
                local_seqs, local_toks, _ = get_objective_reduction(
                    state.loss_fn
                ).local_counts(batch)
                state.local_valid_seqs += local_seqs
                state.local_valid_toks += local_toks
                placeholder = torch.tensor(1.0, device="cuda")
                gb_result: dict[str, Any] = {
                    "batch": batch,
                    "global_valid_seqs": placeholder,
                    "global_valid_toks": placeholder,
                }
            else:
                gb_result = process_global_batch(
                    data.to("cuda"),
                    state.loss_fn,
                    self.dp_mesh.get_group(),
                    batch_idx=0,
                    batch_size=data.size,
                )
            global_valid_seqs = gb_result["global_valid_seqs"]
            global_valid_toks = gb_result["global_valid_toks"]
            if global_valid_seqs <= 0 or global_valid_toks <= 0:
                raise ValueError("AutoModel SC step has no valid response tokens")
            if self.pipeline is not None:
                execution_batches = self._plan_execution_batches(
                    gb_result["batch"], state.mbs
                )
                mb_results = pipeline_forward_backward(
                    self.pipeline,
                    execution_batches,
                    loss_post_processor,
                    autocast_context_factory=self._autocast_context,
                    forward_only=False,
                    global_valid_seqs=global_valid_seqs,
                    global_valid_toks=global_valid_toks,
                    sampling_params=self.sampling_params,
                    sequence_dim=sequence_dim,
                    dp_size=self.dp_size,
                    cp_size=self.cp_size,
                    num_global_batches=1,
                )
                iterator_len = sum(
                    execution_batch.num_real_microbatches
                    for execution_batch in execution_batches
                )
            else:
                processed_iterator, iterator_len = get_microbatch_iterator(
                    gb_result["batch"],
                    cast(dict[str, Any], self.cfg),
                    state.mbs,
                    self.dp_mesh,
                    tokenizer=self.tokenizer,
                    sc_packing=self._sc_packing,
                )
                mb_results = self._forward_backward(
                    processed_iterator,
                    loss_post_processor,
                    forward_only=False,
                    global_valid_seqs=global_valid_seqs,
                    global_valid_toks=global_valid_toks,
                    sequence_dim=sequence_dim,
                    num_global_batches=1,
                    num_valid_microbatches=iterator_len,
                    on_microbatch_start=on_microbatch_start,
                )
            mb_losses = []
            all_mb_metrics = []
            row_outputs: dict[str, list[Any]] = {}
            for mb_idx, (_, loss_metrics) in enumerate(mb_results):
                if mb_idx < iterator_len:
                    for key, rows in pop_row_outputs([loss_metrics]).items():
                        row_outputs.setdefault(key, []).extend(rows)
                    if not state.deferred_normalization:
                        loss_metrics[LEARNING_RATE_KEY] = self.optimizer.param_groups[
                            0
                        ]["lr"]
                        loss_metrics["global_valid_seqs"] = global_valid_seqs.item()
                        loss_metrics["global_valid_toks"] = global_valid_toks.item()
                    if loss_metrics["num_valid_samples"] > 0:
                        mb_losses.append(loss_metrics["loss"])
                        all_mb_metrics.append(loss_metrics)
            if state.deferred_normalization:
                state.all_mb_metrics.extend(all_mb_metrics)
                release_moe_dispatcher_state(self.model)
            else:
                step_losses = [torch.tensor(mb_losses).sum().item()]
                if self.pipeline is not None:
                    # Only the last stage computes row outputs, but PP rank 0 writes them to TQ.
                    step_losses, all_mb_metrics, row_outputs = (
                        broadcast_object_from_last_stage(
                            self.pipeline, (step_losses, all_mb_metrics, row_outputs)
                        )
                    )
                state.metrics = aggregate_training_statistics(
                    losses=step_losses,
                    all_mb_metrics=all_mb_metrics,
                    grad_norm=None,
                    dp_group=self.dp_mesh.get_group(),
                    dtype=self.dtype,
                )
            state.global_rows += global_rows
            state.num_chunks += 1
        return row_outputs

    def _finalize_streaming_metrics(self, state: _TrainStepState) -> None:
        """Normalize accumulated gradients and metrics once for the entire step."""
        counts = torch.stack((state.local_valid_seqs, state.local_valid_toks))
        torch.distributed.all_reduce(counts, group=self.dp_mesh.get_group())
        global_seqs, global_toks = counts.tolist()
        if global_seqs <= 0 or global_toks <= 0:
            raise ValueError("AutoModel streaming step has no valid response tokens")
        valid_seqs, valid_toks = counts.unbind()
        factors = metric_normalizer_scales(
            get_objective_reduction(state.loss_fn),
            global_valid_toks=valid_toks,
            global_valid_seqs=valid_seqs,
            global_objective_denominator=valid_toks,
        )
        loss_scale = factors[MetricNormalizer.LOSS_DIVISOR]
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(loss_scale)
        metrics = []
        for contribution in state.all_mb_metrics:
            normalized = {
                name: value
                * factors[
                    state.metric_normalizations.get(name, MetricNormalizer.LOSS_DIVISOR)
                ]
                for name, value in contribution.items()
            }
            normalized[LEARNING_RATE_KEY] = self.optimizer.param_groups[0]["lr"]
            normalized["global_valid_seqs"] = global_seqs
            normalized["global_valid_toks"] = global_toks
            metrics.append(normalized)
        state.metrics = aggregate_training_statistics(
            losses=[torch.tensor([metric["loss"] for metric in metrics]).sum().item()],
            all_mb_metrics=metrics,
            grad_norm=None,
            dp_group=self.dp_mesh.get_group(),
            dtype=self.dtype,
        )

    def finish_train_step(self, *, skipped_rows: int = 0) -> dict[str, Any]:
        """Commit one update; a failed commit requires checkpoint recovery."""
        state = self._train_step_state
        if state is None or state.failed or state.num_chunks == 0:
            raise RuntimeError(
                "finish requires a successfully completed dispatch and no failure"
            )
        if self.enable_seq_packing and (
            skipped_rows < 0 or state.global_rows + skipped_rows != state.gbs
        ):
            state.failed = True
            raise RuntimeError(
                "AutoModel SC packing requires a complete train batch before "
                f"the optimizer update; received {state.global_rows} and skipped {skipped_rows} of "
                f"{state.gbs} samples. Abort this step."
            )
        if state.deferred_normalization:
            try:
                self._finalize_streaming_metrics(state)
            except Exception:
                state.failed = True
                raise
        assert state.metrics is not None
        # Keep the fence raised until cleanup also succeeds: a failure after
        # optimizer.step still leaves the caller unsure whether it committed.
        self._train_step_commit_failed = True
        try:
            self.model.train()
            grad_norm = self._clip_policy_grad_norm()
            self.optimizer.step()
            self._update_moe_gate_bias_if_supported()
            self.scheduler.step()
            state.metrics["grad_norm"] = grad_norm
        finally:
            self._train_step_state = None
            self.optimizer.zero_grad()
            release_moe_dispatcher_state(self.model)
            torch.cuda.empty_cache()
        self._train_step_commit_failed = False
        return state.metrics

    def abort_train_step(self) -> None:
        """Discard gradients and restore router loads without committing an update."""
        state = self._train_step_state
        if state is None:
            return
        for gate, cumulative_load in state.gates:
            gate._cumulative_expert_load = cumulative_load
        self.optimizer.zero_grad()
        if self.pipeline is not None:
            release_pipeline_runtime_state(self.pipeline)
        release_moe_dispatcher_state(self.model)
        self._train_step_state = None

    @wrap_with_nvtx_name("automodel_policy_worker/get_logprobs")
    def get_logprobs(
        self,
        data: BatchedDataDict[Any],
        micro_batch_size: Optional[int] = None,
        require_router_replay: bool = True,
    ) -> BatchedDataDict[LogprobOutputSpec]:
        """Get the logprobs of the model for a batch of data.

        Uses the configured logprob_batch_size to do microbatching. With
        ``policy.router_replay.enabled``, the rollout ``routed_experts`` are replayed (R3)
        unless ``require_router_replay`` is False (e.g. for the reference model).

        Input data is assumed to be right-padded. The method internally converts to
        left-padded format for computation, and returns outputs in right-padded format.

        Returns:
          a BatchedDataDict with key "logprobs" and shape [batch_size, sequence_length].
          We use the convention that the logprob of the first token is 0 so that the sequence length is maintained.
          The logprob of input token i is specified at position i in the output logprobs tensor.
        """
        self.timer.start("get_logprobs")
        logprob_batch_size = (
            micro_batch_size
            if micro_batch_size is not None
            else self.cfg.get("logprob_batch_size", self.cfg["train_micro_batch_size"])
        )

        # Validate sequence dimension
        sequence_dim, seq_dim_size = check_sequence_dim(data)

        all_log_probs = []
        self.model.eval()

        # Create logprobs post-processor
        logprobs_post_processor = LogprobsPostProcessor(
            cfg=self.cfg,
            enable_seq_packing=self.enable_seq_packing,
            sampling_params=self.sampling_params,
        )

        if self.pipeline is not None:
            return_data = BatchedDataDict[LogprobOutputSpec]()
            return_data["logprobs"] = self._get_pipeline_logprobs(
                data,
                logprobs_post_processor,
                micro_batch_size=logprob_batch_size,
                sequence_dim=sequence_dim,
                seq_dim_size=seq_dim_size,
            ).cpu()
            self.timer.stop("get_logprobs")
            return return_data

        with torch.no_grad():
            data.to("cuda")
            # Get microbatch iterator based on batching strategy
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                logprob_batch_size,
                self.dp_mesh,
                tokenizer=self.tokenizer,
                sc_packing=self._sc_packing,
            )

            for batch_idx, processed_mb in enumerate(processed_iterator):
                processed_inputs = processed_mb.processed_inputs
                prepared = prepare_model_forward(
                    self.model,
                    processed_inputs,
                    device_mesh=self.device_mesh,
                    cp_size=self.cp_size,
                    padding_token_id=self.tokenizer.pad_token_id or 0,
                    allow_flash_attn_args=self.allow_flash_attn_args,
                )

                replay_context = microbatch_replay_context(
                    self._router_replay_gates if require_router_replay else None,
                    processed_mb,
                    cp_sharder=prepared.cp_sharder,
                )
                with (
                    replay_context,
                    prepared.model_context_factory(),
                    self._autocast_context(),
                ):
                    # Use forward_with_post_processing_fn for forward pass and post-processing
                    token_logprobs, _metrics, _ = forward_with_post_processing_fn(
                        model=self.model,
                        prepared=prepared,
                        post_processing_fn=logprobs_post_processor,
                        processed_mb=processed_mb,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                    )

                # skip keeping the logprobs for the dummy batches
                if batch_idx >= iterator_len:
                    continue

                all_log_probs.append(token_logprobs)

        # Concatenate all batches
        return_data = BatchedDataDict[LogprobOutputSpec]()

        return_data["logprobs"] = pad_and_concat(
            all_log_probs, target_len=seq_dim_size
        ).cpu()

        self.timer.stop("get_logprobs")
        return return_data

    def _plan_execution_batches(
        self, data: BatchedDataDict[Any], micro_batch_size: int
    ) -> list[ExecutionBatch]:
        """Split this rank's ``data`` into the pipeline's schedule calls."""
        pipeline = self.pipeline
        if micro_batch_size != pipeline.pp_microbatch_size:
            raise ValueError(
                "Pipeline parallelism runs microbatches of "
                f"{pipeline.pp_microbatch_size} samples "
                "(policy.train_micro_batch_size), but this call requested "
                f"micro_batch_size={micro_batch_size}."
            )
        return plan_execution_batches(
            data,
            model=self.model,
            micro_batch_size=micro_batch_size,
            microbatches_per_step=pipeline.pp_batch_size // pipeline.pp_microbatch_size,
            dp_group=self.dp_mesh.get_group(),
            tokenizer=self.tokenizer,
            cfg=cast(dict[str, Any], self.cfg),
            allow_flash_attn_args=self.allow_flash_attn_args,
            device_mesh=self.device_mesh,
            cp_size=self.cp_size,
            padding_token_id=self.tokenizer.pad_token_id or 0,
        )

    @torch.no_grad()
    def _get_pipeline_logprobs(
        self,
        data: BatchedDataDict[Any],
        post_processing_fn: LogprobsPostProcessor,
        *,
        micro_batch_size: int,
        sequence_dim: int,
        seq_dim_size: int,
    ) -> torch.Tensor:
        """Compute logprobs [data.size, seq_dim_size] and broadcast them to all PP ranks."""
        pipeline = self.pipeline
        data.to("cuda")
        execution_batches = self._plan_execution_batches(data, micro_batch_size)
        token_logprobs = pipeline_forward_logprobs(
            pipeline,
            execution_batches,
            post_processing_fn,
            autocast_context_factory=self._autocast_context,
            sampling_params=self.sampling_params,
            sequence_dim=sequence_dim,
        )
        local_logprobs = None
        if pipeline.info.has_last_stage:
            local_logprobs = pad_and_concat(token_logprobs, target_len=seq_dim_size)[
                : data.size
            ]
        return broadcast_tensor_from_last_stage(
            pipeline,
            local_logprobs,
            shape=(data.size, seq_dim_size),
            dtype=torch.float32,
        )

    @wrap_with_nvtx_name("automodel_policy_worker/score")
    def score(self, data: BatchedDataDict) -> BatchedDataDict[ScoreOutputSpec]:
        self._raise_if_pipeline_parallel("Reward model scoring")
        global_batch_size = min(self.cfg["batch_size"], data.size)

        # Validate sequence dimension
        sequence_dim, _ = check_sequence_dim(data)

        self.model.eval()
        print("Begin to batch datas")

        # Create score post-processor
        score_post_processor = ScorePostProcessor(cfg=self.cfg)

        with torch.no_grad():
            data.to("cuda")
            # Get microbatch iterator based on batching strategy
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                global_batch_size,
                self.dp_mesh,
                tokenizer=self.tokenizer,
            )

            all_rm_scores = []
            for batch_idx, processed_mb in enumerate(processed_iterator):
                processed_inputs = processed_mb.processed_inputs
                prepared = prepare_model_forward(
                    self.model,
                    processed_inputs,
                    device_mesh=self.device_mesh,
                    cp_size=self.cp_size,
                    padding_token_id=self.tokenizer.pad_token_id or 0,
                    allow_flash_attn_args=False,
                )

                with prepared.model_context_factory(), self._autocast_context():
                    # Use forward_with_post_processing_fn for forward pass and post-processing
                    rm_scores, _metrics, _ = forward_with_post_processing_fn(
                        model=self.model,
                        prepared=prepared,
                        post_processing_fn=score_post_processor,
                        processed_mb=processed_mb,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                    )

                # skip keeping the scores for the dummy batches
                if batch_idx >= iterator_len:
                    continue

                all_rm_scores.append(rm_scores)

        # ScorePostProcessor already dropped the head's size-1 dim, so this is
        # [batch]; squeezing again would make a one-row batch 0-d.
        all_rm_scores = torch.cat(all_rm_scores, dim=0).cpu()
        return_data = BatchedDataDict[ScoreOutputSpec](
            {
                "scores": all_rm_scores,
            }
        )
        return return_data

    @wrap_with_nvtx_name("automodel_policy_worker/get_topk_logits")
    def get_topk_logits(
        self,
        data: BatchedDataDict[Any],
        k: int,
        micro_batch_size: Optional[int] = None,
    ) -> BatchedDataDict[Any]:
        """Return per-position top-k logits and corresponding global indices.

        Notes:
        - Return shapes are [B, S, k].
        - Computes top-k over the full sequence (no trimming of the last position).
        - If alignment with next-token targets is required, the caller should handle it.
        - If logits are TP-sharded DTensor, performs distributed global top-k across TP.
        - Supports context parallelism with proper CP gather.
        - Otherwise, computes local top-k on full-vocab tensor.
        """
        self._raise_if_pipeline_parallel("get_topk_logits")
        topk_batch_size = (
            micro_batch_size
            if micro_batch_size is not None
            else self.cfg["logprob_batch_size"]
        )

        # Validate sequence dimension
        sequence_dim, seq_dim_size = check_sequence_dim(data)

        out_topk_vals = []
        out_topk_idx = []
        self.model.eval()

        # Create top-k post-processor
        topk_post_processor = TopkLogitsPostProcessor(
            cfg=self.cfg,
            tp_mesh=self.tp_mesh,
            k=k,
            enable_seq_packing=self.enable_seq_packing,
        )

        with torch.no_grad():
            data.to("cuda")
            # Get microbatch iterator based on batching strategy
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                topk_batch_size,
                self.dp_mesh,
                tokenizer=self.tokenizer,
            )

            for batch_idx, processed_mb in enumerate(processed_iterator):
                processed_inputs = processed_mb.processed_inputs
                prepared = prepare_model_forward(
                    self.model,
                    processed_inputs,
                    device_mesh=self.device_mesh,
                    cp_size=self.cp_size,
                    padding_token_id=self.tokenizer.pad_token_id or 0,
                    allow_flash_attn_args=self.allow_flash_attn_args,
                )

                with prepared.model_context_factory(), self._autocast_context():
                    # Use forward_with_post_processing_fn for forward pass and post-processing
                    (vals, idx), _metrics, _ = forward_with_post_processing_fn(
                        model=self.model,
                        prepared=prepared,
                        post_processing_fn=topk_post_processor,
                        processed_mb=processed_mb,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                    )

                # skip keeping the topk values for the dummy batches
                if batch_idx >= iterator_len:
                    continue

                # Keep only real sequence tokens (no trimming here; padded positions can be masked downstream)
                # Shapes remain [B, S, k].
                out_topk_vals.append(vals.cpu())
                out_topk_idx.append(idx.cpu())

        ret = BatchedDataDict[Any]()
        # Pad each micro-batch result on sequence dim to common length (S), similar to get_logprobs
        ret["topk_logits"] = pad_and_concat(
            out_topk_vals, target_len=seq_dim_size
        ).cpu()
        ret["topk_indices"] = pad_and_concat(
            out_topk_idx, target_len=seq_dim_size
        ).cpu()
        return ret

    def get_full_logits_ipc(
        self,
        data: BatchedDataDict[Any],
        micro_batch_size: Optional[int] = None,
    ) -> dict[str, Any]:
        """Teacher forward; full-vocab logits exposed via persistent CUDA IPC storage.

        Used by cross-tokenizer distillation; supports heterogeneous teacher
        TP/CP. Each microbatch writes into slot
        ``self._teacher_ipc_storage[buf_idx]`` and shares one cached IPC
        handle. Returns ``{"per_sample_handles": list, "dp_rank": int}`` where
        each handle carries ``buf_idx`` and ``sample_index_in_buf`` for the
        consumer to index the slot view, plus the TP/CP shard metadata
        (``vocab_start_index``, ``global_seq_start``, ...) the consumer uses to
        route shards across heterogeneous teacher/student TP/CP.
        """
        self._raise_if_pipeline_parallel("get_full_logits_ipc")
        forward_batch_size = (
            micro_batch_size
            if micro_batch_size is not None
            else self.cfg["logprob_batch_size"]
        )
        sequence_dim, seq_dim_size = check_sequence_dim(data)
        target_local_seq = (
            seq_dim_size // self.cp_size if self.cp_size > 1 else seq_dim_size
        )

        self.model.eval()

        post_processor = FullLogitsPostProcessor(
            cfg=self.cfg,
            cp_mesh=self.cp_mesh,
            cp_size=self.cp_size,
            enable_seq_packing=self.enable_seq_packing,
        )

        tp_rank = self.tp_mesh.get_local_rank() if self.tp_mesh is not None else 0
        cp_rank = self.cp_mesh.get_local_rank() if self.cp_mesh is not None else 0
        dp_rank = self.dp_mesh.get_local_rank() if self.dp_mesh is not None else 0
        world_rank = torch.distributed.get_rank()
        full_seq_len = target_local_seq * self.cp_size
        global_seq_start = cp_rank * full_seq_len // self.cp_size

        per_sample_handles: list[dict[str, Any]] = []
        storage: Optional[torch.Tensor] = None
        payload_ipc: Optional[tuple[Any, ...]] = None
        with torch.no_grad():
            data.to("cuda")
            processed_iterator, iterator_len = get_microbatch_iterator(
                data,
                self.cfg,
                forward_batch_size,
                self.dp_mesh,
                tokenizer=self.tokenizer,
            )
            for buf_idx, processed_mb in enumerate(processed_iterator):
                processed_inputs = processed_mb.processed_inputs
                prepared = prepare_model_forward(
                    self.model,
                    processed_inputs,
                    device_mesh=self.device_mesh,
                    cp_size=self.cp_size,
                    padding_token_id=self.tokenizer.pad_token_id or 0,
                    allow_flash_attn_args=self.allow_flash_attn_args,
                )
                with prepared.model_context_factory(), self._autocast_context():
                    vals, _metrics, _ = forward_with_post_processing_fn(
                        model=self.model,
                        prepared=prepared,
                        post_processing_fn=post_processor,
                        processed_mb=processed_mb,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                    )
                if buf_idx >= iterator_len:
                    continue
                # Pad to canonical seq so the cached IPC handle stays shape-stable.
                pad_needed = target_local_seq - vals.shape[1]
                if pad_needed > 0:
                    vals = torch.nn.functional.pad(
                        vals, (0, 0, 0, pad_needed, 0, 0), mode="constant", value=0.0
                    )
                batch_size_mb, seq_len_mb, local_vocab_size = vals.shape

                self._teacher_ipc_storage, self._teacher_ipc_handle = (
                    ensure_teacher_ipc_buffer(
                        self._teacher_ipc_storage,
                        self._teacher_ipc_handle,
                        iterator_len,
                        batch_size_mb,
                        target_local_seq,
                        local_vocab_size,
                        vals.dtype,
                        vals.device,
                    )
                )
                storage = self._teacher_ipc_storage
                payload_ipc = self._teacher_ipc_handle
                storage[buf_idx, :batch_size_mb, :seq_len_mb, :local_vocab_size].copy_(
                    vals
                )
                del vals
                full_vocab_size = local_vocab_size * self.tp_size
                vocab_start_index = tp_rank * local_vocab_size
                vocab_end_index = (tp_rank + 1) * local_vocab_size
                for sample_index_in_buf in range(batch_size_mb):
                    per_sample_handles.append(
                        {
                            "payload_ipc": payload_ipc,
                            "buf_idx": buf_idx,
                            "sample_index_in_buf": sample_index_in_buf,
                            "storage_shape": tuple(storage.shape),
                            "actual_shape": (target_local_seq, local_vocab_size),
                            "dtype": storage.dtype,
                            "tp_rank": tp_rank,
                            "cp_rank": cp_rank,
                            "tp_size": self.tp_size,
                            "cp_size": self.cp_size,
                            "world_rank": world_rank,
                            "vocab_start_index": vocab_start_index,
                            "vocab_end_index": vocab_end_index,
                            "global_seq_start": global_seq_start,
                            "full_vocab_size": full_vocab_size,
                            "full_seq_len": full_seq_len,
                            "vocab_sharded": self.tp_size > 1,
                            "sequence_sharded": self.cp_size > 1,
                        }
                    )
        # The storage copies above are async on the current stream; force them
        # to complete before the IPC handles are consumed by the student
        # process, so the consumer can't observe a partially written buffer
        # (ports the sync added upstream for the single-buffer export path).
        torch.cuda.synchronize()
        return {"per_sample_handles": per_sample_handles, "dp_rank": dp_rank}

    def release_ipc_buffer(self) -> None:
        """Free the persistent teacher-logit IPC storage. Called once at end of training/validation."""
        self._teacher_ipc_storage = None
        self._teacher_ipc_handle = None
        gc.collect()
        torch.cuda.empty_cache()

    @contextmanager
    def use_reference_model(self) -> Generator[None, None, None]:
        """Context manager that temporarily swaps the reference model and active model.

        On entry: Moves model to CPU, moves reference_model to CUDA. Swaps the references.
                  Also disables top-k/top-p filtering since the reference policy's distribution
                  is different from the current policy, making filtered logprobs incompatible.
        On exit: Restores original references and re-flips cuda/cpu, restores sampling_params.
        """
        with torch.no_grad():
            # Save train model state_dict
            curr_state_dict = get_cpu_state_dict(
                reference_model_state_items(self.model, lora_enabled=self.lora_enabled),
                pin_memory=True,
            )

            # Swap reference model state_dict to self.model
            for k, v in reference_model_state_items(
                self.model, lora_enabled=self.lora_enabled
            ):
                val = to_local_if_dtensor(v)
                val.copy_(self.reference_model_state_dict[k])

            # Temporarily disable top-k/top-p filtering for reference policy logprobs.
            # The reference policy has different weights, so its top-k/top-p set is
            # inherently different from the current policy. Using filtered logprobs
            # would cause -inf mismatches that cannot be resolved by masking.
            # Note: We keep temperature scaling since it was applied to prev_logprobs.
            saved_sampling_params = self.sampling_params
            if saved_sampling_params is not None:
                self.sampling_params = TrainingSamplingParams(
                    top_k=None,
                    top_p=1.0,
                    temperature=saved_sampling_params.temperature,
                )
            else:
                self.sampling_params = None

            # - self.model is the original reference_model, now on CUDA
            # - curr_state_dict is the train model, now on CPU
            yield

            # Restore sampling_params
            self.sampling_params = saved_sampling_params

            # Restore train model state_dict
            for k, v in reference_model_state_items(
                self.model, lora_enabled=self.lora_enabled
            ):
                val = to_local_if_dtensor(v)
                val.copy_(curr_state_dict[k])

    def _add_noise_to_weights(self) -> None:
        """Add small Gaussian noise to the weights of the model. Note that this is used for testing purposes only."""
        noise_std = 0.01  # Standard deviation for the noise
        for p in self.model.parameters():
            if p.requires_grad:
                noise = torch.randn_like(p.data) * noise_std
                p.data.add_(noise)  # Add noise in-place
        torch.cuda.synchronize()

    def return_state_dict(self):
        return self.model.state_dict()

    def return_model_config(self) -> dict[str, Any]:
        """Return the model configuration as a dictionary.

        Returns:
            dict: Model configuration dictionary
        """
        return self.model.config

    @torch.no_grad()
    def prepare_refit_info(self) -> Optional[dict[str, Any]]:
        """Prepare state dict metadata for weight refitting and IPC streaming."""
        if self._weight_exporter is not None:
            return self._weight_exporter.refit_info()
        if self.lora_enabled and self.lora_refit_mode == "native":
            return {
                name: (tensor.shape, tensor.dtype)
                for name, tensor in automodel_lora_params_generator(
                    self.model, self.dtype
                )
            }
        state_dict_info = {}
        state_dict = self.model.state_dict(keep_vars=True)
        for name, tensor, owner_group in _refit_state_items(state_dict):
            if owner_group is not None:
                _, ordered_specs = _gather_model_owned_views(
                    self.model,
                    name,
                    tensor,
                    process_group=owner_group,
                    target_dtype=self.dtype,
                )
                for spec in ordered_specs:
                    state_dict_info[spec.name] = (spec.shape, spec.dtype)
                continue

            full_tensor = (
                tensor.full_tensor() if isinstance(tensor, DTensor) else tensor
            )
            adapted_fqn_tensors = _maybe_adapt_tensor_to_hf(
                self.model, name, full_tensor
            )
            for adapted_fqn, adapted_tensor in adapted_fqn_tensors:
                refit_dtype = _refit_tensor_dtype(
                    adapted_fqn, adapted_tensor, self.dtype
                )
                state_dict_info[adapted_fqn] = (adapted_tensor.shape, refit_dtype)

        if self.draft_model is not None:
            from nemo_rl.models.automodel.draft.runtime import draft_refit_export_name

            # The draft is a native HF module: no adapter, no LoRA. DTensor
            # .shape is already the global shape, so no gather is needed here.
            for name, tensor in self.draft_model.state_dict().items():
                fqn = draft_refit_export_name(name)
                dtype = _refit_tensor_dtype(fqn, tensor, self.dtype)
                state_dict_info[f"draft.{fqn}"] = (tensor.shape, dtype)

        return state_dict_info

    def _iter_refit_params(
        self, *, include_draft: bool
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Yield full-model refit weights, with or without pipeline parallelism."""
        if self._weight_exporter is not None:
            assert self.draft_model is None
            yield from self._weight_exporter.iter_params()
            return
        yield from automodel_params_generator(
            self.model,
            self.dtype,
            draft_model=self.draft_model if include_draft else None,
        )

    def _refit_params_generator(
        self,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        """Yield native A/B tensors or the unchanged merged full state."""
        if self.lora_enabled and self.lora_refit_mode == "native":
            yield from automodel_lora_params_generator(self.model, self.dtype)
            return
        yield from self._iter_refit_params(include_draft=True)

    @torch.no_grad()
    def calibrate_qkv_fp8_scales(
        self,
        data: BatchedDataDict[Any],
        micro_batch_size: Optional[int] = None,
        percentile: float = 99.9,
        margin: float = 1.05,
        include_q: bool = False,
    ) -> dict[str, Any]:
        """Placeholder for FP8 Q/K/V scale calibration, not implemented for AutomodelPolicyWorker."""
        raise NotImplementedError(
            "calibrate_qkv_fp8_scales is not implemented for AutomodelPolicyWorker"
        )

    @torch.no_grad()
    @wrap_with_nvtx_name("automodel_policy_worker/stream_weights_via_ipc_zmq")
    def stream_weights_via_ipc_zmq(
        self,
        buffer_size_bytes: int = 0,
        kv_scales: Optional[dict[str, float]] = None,
    ) -> None:
        """Stream model weights to peer process via ZMQ IPC socket."""
        if kv_scales is not None:
            raise NotImplementedError(
                "FP8 kvcache is not currently supported for the Automodel path, we will support it in the future."
            )

        self.maybe_init_zmq()
        # Manually move model to cuda for cpu offload case
        if self.cpu_offload:
            self.model = self.move_to_cuda(self.model)

        from nemo_rl.models.policy.utils import stream_weights_via_ipc_zmq_impl

        # Use the shared implementation
        stream_weights_via_ipc_zmq_impl(
            params_generator=self._refit_params_generator(),
            buffer_size_bytes=buffer_size_bytes,
            zmq_socket=self.zmq_socket,
            rank=self.rank,
            worker_name=str(self),
        )

    @torch.no_grad()
    @wrap_with_nvtx_name("automodel_policy_worker/update_weights_to_sglang_colocated")
    def update_weights_to_sglang_colocated(
        self,
        *,
        rollout_engines: list,
        buffer_size_bytes: int,
        target_precision: str = "bf16",
        sglang_quantization_cfg: Optional[dict[str, Any]] = None,
    ) -> None:
        """Send Automodel weights to colocated SGLang engines via Ray CUDA IPC.

        Synchronous: each chunk is awaited via ``ray.get`` inside
        :func:`send_hf_buckets_via_ipc_actor_impl` before the next chunk is
        sent, so trainer-side IPC tensors stay alive until the engine has
        copied them and per-chunk engine failures surface immediately.
        """
        if target_precision != "bf16":
            raise NotImplementedError(
                "The Automodel policy only supports BF16 SGLang refits; "
                f"got target_precision={target_precision!r}."
            )
        del sglang_quantization_cfg  # accepted for dispatch parity, bf16-only

        # Manually move model to cuda for cpu offload case
        if self.cpu_offload:
            self.model = self.move_to_cuda(self.model)

        bucket_iter = iter_named_tensor_buckets(
            self._iter_refit_params(include_draft=False),
            buffer_size_bytes=buffer_size_bytes,
        )
        send_hf_buckets_via_ipc_actor_impl(
            bucket_iterator=bucket_iter,
            rollout_engines=list(rollout_engines),
            worker_state=self._refit_transport_state("sglang_ipc"),
        )

    @torch.no_grad()
    @wrap_with_nvtx_name("automodel_policy_worker/update_weights_to_sglang_distributed")
    def update_weights_to_sglang_distributed(
        self,
        *,
        rollout_engines: list[ray.actor.ActorHandle],
        rollout_engine_lock: ray.actor.ActorHandle,
        buffer_size_bytes: int,
        target_precision: str = "bf16",
        sglang_quantization_cfg: dict[str, Any] | None = None,
    ) -> None:
        """Broadcast HF tensor buckets to disaggregated SGLang engines from rank 0."""
        if sglang_quantization_cfg is not None:
            configured_precision = sglang_quantization_cfg["scheme"]
            if target_precision != configured_precision:
                raise ValueError(
                    "SGLang refit target precision does not match its quantization "
                    f"config: target={target_precision!r}, "
                    f"configured={configured_precision!r}."
                )
        if target_precision != "bf16":
            raise ValueError(
                "The Automodel policy only supports BF16 SGLang refits; "
                f"got target_precision={target_precision!r}."
            )

        state = self._refit_transport_state("sglang_dist")
        if self.rank == 0 and state.get("group") is None:
            raise RuntimeError(
                "connect_sglang_rollout_engines_distributed must be called "
                "before update_weights_to_sglang_distributed."
            )

        if self.cpu_offload:
            self.model = self.move_to_cuda(self.model)

        try:
            params = self._iter_refit_params(include_draft=False)
            if self.rank != 0:
                # All ranks participate in FSDP2/EP collectives, but only rank 0 sends weights.
                for _, tensor in params:
                    materialize_refit_tensor(tensor)
                    del tensor
                return

            state["weight_version"] = state.get("weight_version", 0) + 1
            broadcast_hf_buckets_via_distributed_impl(
                bucket_iterator=iter_named_tensor_buckets(
                    params, buffer_size_bytes=buffer_size_bytes
                ),
                rollout_engines=list(rollout_engines),
                rollout_engine_lock=rollout_engine_lock,
                group_name=state["group_name"],
                model_update_group=state["group"],
                weight_version=state["weight_version"],
            )
        finally:
            if self.cpu_offload:
                self.model = self.move_to_cpu(self.model)

    def _checkpoint_engine_params(
        self,
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        return self._iter_refit_params(include_draft=True)

    @torch.no_grad()
    def broadcast_weights_for_collective(
        self,
        kv_scales: Optional[dict[str, float]] = None,
        refit_timeout_s: Optional[float] = None,
        *,
        buffer_size_bytes: Optional[int] = None,
        num_buffers: Optional[int] = None,
        use_legacy_packing: bool = False,
    ) -> None:
        """Broadcast the weights for collective communication.

        Guarded exactly as the Megatron worker is, and for the same reason: a generation
        rank that dies mid-broadcast leaves this call blocked in NCCL with no timeout and
        no error. Disarmed unless refit_timeout_s is set, so the default path is
        unchanged.
        """
        from nemo_rl.distributed.refit_watchdog import (
            RefitAborted,
            RefitAbortWatchdog,
        )

        with RefitAbortWatchdog(self.model_update_group, refit_timeout_s) as guard:
            self._broadcast_weights_for_collective(
                kv_scales=kv_scales,
                buffer_size_bytes=buffer_size_bytes,
                num_buffers=num_buffers,
                use_legacy_packing=use_legacy_packing,
            )
        if guard.fired:
            # The aborted collective returned cleanly, so this is the only signal there is.
            raise RefitAborted(
                f"refit broadcast exceeded {refit_timeout_s}s and was aborted; "
                "a generation rank most likely stopped participating"
            )

    def _broadcast_weights_for_collective(
        self,
        kv_scales: Optional[dict[str, float]] = None,
        *,
        buffer_size_bytes: Optional[int] = None,
        num_buffers: Optional[int] = None,
        use_legacy_packing: bool = False,
    ) -> None:
        if kv_scales is not None:
            raise NotImplementedError(
                "FP8 kvcache is not currently supported for the Automodel path, we will support it in the future."
            )

        # Manually move model to cuda for cpu offload case
        if self.cpu_offload:
            print(
                "[WARNING]: Unless you are lacking of memory, it is not recommended to enable cpu_offload when "
                "using non-colocated generation since it will have an extra onload and offload at refit stage."
            )
            self.model = self.move_to_cuda(self.model)

        # param_iterator will return (name, tensor), we only need tensor
        automodel_post_iter_func = lambda x: x[1]

        packed_broadcast_producer(
            iterator=self._refit_params_generator(),
            group=self.model_update_group,
            src=0,
            post_iter_func=automodel_post_iter_func,
            buffer_size_bytes=buffer_size_bytes,
            num_buffers=num_buffers,
            use_legacy_packing=use_legacy_packing,
        )

        # Manually move model to cpu for cpu offload case
        # cpu offload needs model on CPU before model forward
        if self.cpu_offload:
            self.model = self.move_to_cpu(self.model)

    @wrap_with_nvtx_name("automodel_policy_worker/prepare_for_lp_inference")
    def prepare_for_lp_inference(self, keep_train_buffers: bool = False) -> None:
        """Put the model in eval mode for logprob inference.

        Args:
            keep_train_buffers: Leave the optimizer state on CUDA because a train
                step is already open. This backend accumulates gradients in
                ``param.grad`` and never offloads them, so unlike the Megatron
                backend there is nothing here that could discard them; the flag
                only suppresses the per-chunk optimizer round trip.
        """
        # onload model to cuda
        if not self.cpu_offload:
            self.move_to_cuda(self.model)
        else:
            self.model = self.move_buffer_to_device(self.model, "cuda")

        self.model.eval()

        # offload optimizer to cpu
        torch.randn(1).cuda()  # wake up torch allocator
        if (
            not keep_train_buffers
            and self.optimizer is not None
            and self.offload_optimizer_for_logprob
        ):
            self.move_optimizer_to_device("cpu")

        gc.collect()
        torch.cuda.empty_cache()

    @wrap_with_nvtx_name("automodel_policy_worker/prepare_for_training")
    def prepare_for_training(self, *args, **kwargs) -> None:
        # onload models and optimizer state to cuda
        if not self.cpu_offload:
            self.move_to_cuda(self.model)
        else:
            # when cpu offload is enabled, the buffers do not get moved
            # to cuda automatically, so we need to do that manually
            self.model = self.move_buffer_to_device(self.model, "cuda")

        self.model.train()
        # Training expects optimizer state on CUDA. Restore unconditionally rather
        # than tracking which path offloaded it; move_optimizer_to_device is a no-op
        # when the state is already resident.
        if self.optimizer is not None and not self.cpu_offload:
            self.move_optimizer_to_device("cuda")

        torch.cuda.empty_cache()

    def finish_inference(self) -> None:
        """Offload model params to CPU after inference. Only used in PPO."""
        self.model = self.move_to_cpu(self.model)
        self.model.eval()

        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    @wrap_with_nvtx_name("automodel_policy_worker/offload_before_refit")
    def offload_before_refit(self) -> None:
        """Offload the optimizer to the CPU."""
        torch.randn(1).cuda()  # wake up torch allocator
        if self.optimizer is not None:
            self.move_optimizer_to_device("cpu")

        if self.pipeline is not None:
            release_pipeline_runtime_state(self.pipeline)
        # Release recompute activations that MoE dispatch state keeps alive;
        # otherwise they pin cached segments and empty_cache() cannot free them.
        release_moe_dispatcher_state(self.model)
        gc.collect()
        torch.cuda.empty_cache()

    @torch.no_grad()
    @wrap_with_nvtx_name("automodel_policy_worker/offload_after_refit")
    def offload_after_refit(self) -> None:
        """Offload as much as possible on the CPU."""
        self.model = self.move_to_cpu(self.model)
        self.model.eval()
        torch.randn(1).cuda()  # wake up torch allocator
        self.offload_before_refit()  # rerun the old offload function

        # Print memory stats after offloading
        allocated = torch.cuda.memory_allocated() / (1024**3)  # Convert to GB
        reserved = torch.cuda.memory_reserved() / (1024**3)  # Convert to GB
        print(
            f"GPU Memory after optimizer offload: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved"
        )

    def move_optimizer_to_device(self, device: str | torch.device) -> None:
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, (DTensor, torch.Tensor)):
                    state[k] = v.to(device)

    def move_to_device(self, model: nn.Module, device: str | torch.device) -> nn.Module:
        model = self.move_buffer_to_device(model, device)
        return model.to(device)

    def move_buffer_to_device(
        self, model: nn.Module, device: str | torch.device
    ) -> nn.Module:
        # FSDP modules do not move buffers to the device automatically
        for v in model.buffers():
            torch.utils.swap_tensors(v, v.to(device))

        return model

    def move_to_cuda(self, model: torch.nn.Module) -> torch.nn.Module:
        model = self.move_to_device(model, "cuda")
        gc.collect()
        torch.cuda.empty_cache()
        return model

    def move_to_cpu(self, model: torch.nn.Module) -> torch.nn.Module:
        model = self.move_to_device(model, "cpu")
        gc.collect()
        torch.cuda.empty_cache()
        return model

    def save_checkpoint(
        self,
        weights_path: str,
        optimizer_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        *,
        is_final_checkpoint: bool,
    ) -> None:
        """Save a checkpoint of the model.

        the optimizer states are saved only if `optimizer` and `optimizer_path` are provided.
        """
        if self.draft_model is not None:
            from nemo_rl.models.automodel.draft.checkpoint import (
                save_checkpoint_with_draft,
            )

            save_checkpoint_with_draft(
                self.checkpoint_manager,
                model=self.model,
                draft_model=self.draft_model,
                composite_model=self.composite_model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                weights_path=weights_path,
                optimizer_path=optimizer_path,
                tokenizer=self.tokenizer if tokenizer_path else None,
                tokenizer_path=tokenizer_path,
                is_final_checkpoint=is_final_checkpoint,
                peft_config=self.peft_config,
                draft_config=self.cfg["draft"],
            )
        else:
            self.checkpoint_manager.save_checkpoint(
                model=self.model,
                weights_path=weights_path,
                optimizer=self.optimizer,
                optimizer_path=optimizer_path,
                scheduler=self.scheduler,
                tokenizer=self.tokenizer if tokenizer_path else None,
                tokenizer_path=tokenizer_path,
                is_final_checkpoint=is_final_checkpoint,
                peft_config=self.peft_config,
                optimizer_part_ids=pipeline_optimizer_part_ids(self.pipeline),
            )

    def finalize_async_save(self) -> None:
        """Block until this worker's in-flight async checkpoint writes complete.

        Overrides the base no-op: this worker initializes the checkpoint manager
        with ``is_async=True``, so the caller-side rename of ``tmp_step_N`` to
        ``step_N`` must wait for the staged writes to land.
        """
        if self.checkpoint_manager is None:
            return
        self.checkpoint_manager.finalize_async_save()

    def load_checkpoint(
        self,
        weights_path: str,
        optimizer_path: Optional[str] = None,
    ) -> None:
        """Load a checkpoint into the model using Automodel Checkpointer."""
        if self.draft_model is not None:
            from nemo_rl.models.automodel.draft.checkpoint import (
                load_checkpoint_with_draft,
            )

            load_checkpoint_with_draft(
                self.checkpoint_manager,
                model=self.model,
                draft_model=self.draft_model,
                composite_model=self.composite_model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                weights_path=weights_path,
                optimizer_path=optimizer_path,
                draft_config=self.cfg["draft"],
            )
        else:
            self.checkpoint_manager.load_checkpoint(
                model=self.model,
                weights_path=weights_path,
                optimizer=self.optimizer,
                optimizer_path=optimizer_path,
                scheduler=self.scheduler,
                optimizer_part_ids=pipeline_optimizer_part_ids(self.pipeline),
            )

    def _init_checkpoint_manager(
        self,
        config_updates: Optional[dict[str, Any]] = None,
    ) -> None:
        """Initialize the AutomodelCheckpointManager for this worker.

        This creates the checkpoint manager bound to this worker's device meshes
        and initializes its underlying checkpointer.

        Args:
            config_updates: Automodel checkpoint fields to set during initialization.
        """
        if self.checkpoint_manager is None:
            self.checkpoint_manager = AutomodelCheckpointManager(
                dp_mesh=self.dp_mesh,
                tp_mesh=self.tp_mesh,
                moe_mesh=self.moe_mesh,
                pp_mesh=self.pp_mesh,
            )
            self.checkpoint_manager.init_checkpointer(
                config_updates=config_updates,
            )


@ray.remote(
    runtime_env=get_runtime_env_for_policy_worker("automodel_policy_worker")
)  # pragma: no cover
class AutomodelPolicyWorker(AutomodelPolicyWorkerImpl):
    pass
