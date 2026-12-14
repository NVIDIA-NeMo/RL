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
from collections.abc import Iterable
from typing import Any, Dict

# Side-effect import: installs the resolver hook that routes FP8-native Mistral 3.5
# configs to Mistral3FP8VLM. Without it, HF's stock FP8Linear path runs and produces
# 0-d weight_scale_inv params that FSDP2 rejects.
import nemo_automodel.components.models.mistral3_vlm  # noqa: F401
import torch
from nemo_automodel._transformers.auto_model import (
    NeMoAutoModelForCausalLM,
    NeMoAutoModelForImageTextToText,
    NeMoAutoModelForTextToWaveform,
)
from nemo_automodel.components.moe.megatron.token_dispatcher import (
    MoEFlexTokenDispatcher,
)
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from nemo_rl.models.policy.utils import is_shared_frozen_lora_param

# Add an entry whenever a model's architecture isn't loadable via
# NeMoAutoModelForCausalLM (e.g. VLMs using ForConditionalGeneration /
# ForImageTextToText). Check MODEL_ARCH_MAPPING in the NeMo automodel registry to see
# which architectures have custom impls:
# https://github.com/NVIDIA-NeMo/Automodel/blob/main/nemo_automodel/_transformers/registry.py#L32-L146
AUTOMODEL_FACTORY: Dict[str, Any] = {
    "qwen2_5_vl": NeMoAutoModelForImageTextToText,
    "qwen2_vl": NeMoAutoModelForImageTextToText,
    "qwen2_5_omni": NeMoAutoModelForTextToWaveform,
    "qwen3_5": NeMoAutoModelForImageTextToText,
    "llava": NeMoAutoModelForImageTextToText,
    "internvl": NeMoAutoModelForImageTextToText,
    "gemma3": NeMoAutoModelForImageTextToText,
    "gemma4": NeMoAutoModelForImageTextToText,
    "gemma4_unified": NeMoAutoModelForImageTextToText,
    "smolvlm": NeMoAutoModelForImageTextToText,
    "mistral3": NeMoAutoModelForImageTextToText,
    "llama4": NeMoAutoModelForImageTextToText,
}


def resolve_model_class(model_name: str) -> Any:
    """Resolve the model class for a model type.

    Args:
        model_name: Model type to resolve.
    """
    return AUTOMODEL_FACTORY.get(model_name.lower(), NeMoAutoModelForCausalLM)


def reference_model_state_items(
    model: nn.Module, *, lora_enabled: bool
) -> Iterable[tuple[str, Tensor]]:
    """Yield the entries to copy for reference scoring.

    LoRA shares frozen base parameters, while buffers such as router bias can change.
    """
    if not lora_enabled:
        return model.state_dict().items()

    return (
        (name, value.detach())
        for name, value in model.state_dict(keep_vars=True).items()
        if not is_shared_frozen_lora_param(value, lora_enabled)
    )


# Per-dispatch tensors that Automodel's flex token-dispatch managers (DeepEP,
# HybridEP, UCCL-EP) keep as attributes. Each dispatch reassigns them, so none
# is needed across steps.
# TODO(https://github.com/NVIDIA-NeMo/Automodel/issues/4401): drop this workaround
# once Automodel releases this state itself.
_MOE_DISPATCH_STATE_ATTRS = (
    "token_probs",
    "token_indices",
    "routing_map",
    "handle",
    "tokens_per_expert",
    "num_permuted_tokens",
    "dispatched_indices",
    "dispatched_probs",
    "dispatched_routing_map",
    "reversed_mapping_for_combine",
)


def release_moe_dispatcher_state(model: nn.Module) -> int:
    """Drop the per-dispatch tensors cached on the model's MoE dispatch managers.

    The managers keep the last dispatch's routing tensors as attributes;
    ``combine`` clears only ``handle`` (and HybridEP's ``num_permuted_tokens``).
    After a backward with activation checkpointing, a manager's last dispatch
    is a recompute, so ``token_probs`` and ``dispatched_probs`` carry a
    ``grad_fn`` that keeps that recompute graph and its saved activations
    alive. With the default manager shared by all layers that is the first MoE
    layer (about 1 GB for Qwen3.5-35B-A3B at 9216 tokens per micro-batch); with
    per-layer managers every layer keeps one. The live blocks pin cached
    allocator segments, so ``torch.cuda.empty_cache()`` cannot return them
    before colocated generation wakes up.

    Args:
        model: Model whose ``token_dispatcher`` attributes are scanned. A
            manager shared across layers is cleared once.

    Returns:
        The number of attributes set to ``None``.
    """
    managers = {}
    for module in model.modules():
        # MoEFlexTokenDispatcher is a plain object held by the experts module,
        # not a submodule, so model.modules() does not yield it.
        dispatcher = getattr(module, "token_dispatcher", None)
        if isinstance(dispatcher, MoEFlexTokenDispatcher):
            manager = getattr(dispatcher, "_comm_manager", None)
            if manager is not None:
                managers[id(manager)] = manager

    cleared = 0
    for manager in managers.values():
        for attr in _MOE_DISPATCH_STATE_ATTRS:
            if getattr(manager, attr, None) is not None:
                setattr(manager, attr, None)
                cleared += 1
    return cleared


def _is_on_target_device(tensor_device: torch.device, target: torch.device) -> bool:
    if tensor_device.type != target.type:
        return False
    return target.index is None or tensor_device.index == target.index


def move_optimizer_state_to_device(
    optimizer: torch.optim.Optimizer, device: str | torch.device
) -> None:
    """Move optimizer state tensors to ``device`` and invalidate stale plan caches.

    Automodel's ``apply_te_patches()`` installs a ``FusedAdam.step`` wrapper
    that caches direct references to per-parameter state tensors in
    ``optimizer.__dict__["_nemo_fused_adam_plans"]``. When any state tensor
    changes device, drop the cached plans before replacing tensors so the old
    device buffers can be freed immediately and subsequent steps rebuild plans
    against the new ``optimizer.state`` tensors. Calls that leave every tensor
    on its current device keep the cached plans intact.

    Args:
        optimizer: Optimizer whose state tensors will be moved.
        device: Target device (e.g. ``"cpu"`` or ``"cuda"``).
    """
    target = torch.device(device)
    needs_move = any(
        isinstance(v, (DTensor, Tensor)) and not _is_on_target_device(v.device, target)
        for state in optimizer.state.values()
        for v in state.values()
    )
    if needs_move:
        optimizer.__dict__.pop("_nemo_fused_adam_plans", None)

    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, (DTensor, Tensor)):
                state[k] = v.to(target)
