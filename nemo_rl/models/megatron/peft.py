# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Connect NeMo RL policy roles to native MLM LoRA configuration and lifecycle."""

from dataclasses import replace

from megatron.core.transformer import MegatronModule
from megatron.training.config import PretrainConfigContainer
from megatron.training.peft import LoRAConfig
from megatron.training.peft.transform import apply_lora

from nemo_rl.models.megatron.community_import import to_torch_dtype
from nemo_rl.models.megatron.runtime import (
    MegatronWorkerState,
    checkpoint_directory,
    get_pg_collection,
    load_worker_checkpoint,
    require_native_checkpoint_metadata,
)
from nemo_rl.models.policy import PolicyConfig


def configure_lora(cfg: PretrainConfigContainer, policy: PolicyConfig) -> None:
    """Map existing policy settings before native validation and finalization."""
    settings = policy["megatron_cfg"].get("peft")
    if not settings or not settings["enabled"]:
        if settings and settings.get("restore_from"):
            raise ValueError(
                "megatron_cfg.peft.restore_from requires peft.enabled=True"
            )
        cfg.model.peft = None
        return
    if policy.get("generation") is not None:
        raise NotImplementedError(
            "Native MLM LoRA training is available, but adapter merging for rollout "
            "refits is not implemented by the MLM bridge. Use a policy without rollout generation."
        )
    if policy["megatron_cfg"].get("freeze_config"):
        raise NotImplementedError(
            "Native MLM LoRA does not yet support combining adapters with freeze_config."
        )
    if policy["megatron_cfg"].get("use_fused_linear_logprobs"):
        raise NotImplementedError(
            "Native MLM LoRA requires module forwards; disable use_fused_linear_logprobs."
        )
    if settings["dim"] is None or settings["alpha"] is None:
        raise ValueError("Enabled Megatron PEFT requires dim and alpha")
    lora = LoRAConfig(
        target_modules=settings["target_modules"],
        exclude_modules=settings["exclude_modules"],
        dim=settings["dim"],
        alpha=settings["alpha"],
        dropout=settings["dropout"],
        dropout_position=settings["dropout_position"],
        lora_A_init_method=settings["lora_A_init_method"],
        lora_B_init_method=settings["lora_B_init_method"],
        a2a_experimental=settings["a2a_experimental"],
        lora_dtype=(
            to_torch_dtype(settings["lora_dtype"].removeprefix("torch."))
            if settings["lora_dtype"] not in (None, "None")
            else None
        ),
    )
    if "share_expert_adapters" in settings:
        lora.share_expert_adapters = settings["share_expert_adapters"]
    cfg.model.peft = lora


def validate_adapter_checkpoint(path: str, expected: LoRAConfig) -> None:
    """Reject legacy or incompatible adapter metadata before loading tensors."""
    # Bridge config reconstruction is optional outside Megatron worker setup.
    from megatron.bridge.conversion.checkpoint import load_model_config

    require_native_checkpoint_metadata(path)
    model_config, _ = load_model_config(checkpoint_directory(path))
    saved = model_config.peft
    if saved is None:
        raise ValueError(f"Checkpoint has no native model.peft configuration: {path}")
    for name in (
        "dim",
        "alpha",
        "canonical_qkv_projections",
        "canonical_mlp_projections",
        "share_expert_adapters",
        "experts_shared_outer_loras",
        "normalize_moe_lora",
    ):
        if getattr(saved, name) != getattr(expected, name):
            raise ValueError(
                f"Checkpoint model.peft.{name} does not match this run: {path}"
            )
    for name in ("target_modules", "exclude_modules"):
        if set(getattr(saved, name)) != set(getattr(expected, name)):
            raise ValueError(
                f"Checkpoint model.peft.{name} does not match this run: {path}"
            )


def prepare_lora_worker_model(
    model: list[MegatronModule],
    *,
    state: MegatronWorkerState,
    restore_from: str | None,
) -> list[MegatronModule]:
    """Load the base, attach adapters and optionally warm start before wrapping."""
    cfg = state.cfg
    # The RL selector accepts concrete iteration directories as well as roots.
    base_cfg = replace(
        cfg,
        model=replace(cfg.model, peft=None),
        checkpoint=replace(cfg.checkpoint, load=None, ckpt_step=None),
    )
    load_worker_checkpoint(
        replace(state, cfg=base_cfg),
        model,
        None,
        None,
        checkpointing_context={},
        restore_training_state=False,
    )
    apply_lora(model, cfg.model.peft, pg_collection=get_pg_collection(model))
    if restore_from is not None:
        donor_cfg = replace(
            cfg,
            checkpoint=replace(
                cfg.checkpoint,
                load=restore_from,
                ckpt_step=None,
                pretrained_checkpoint=None,
                finetune=False,
                load_optim=False,
                load_rng=False,
            ),
        )
        load_worker_checkpoint(
            replace(state, cfg=donor_cfg),
            model,
            None,
            None,
            checkpointing_context={},
            restore_training_state=False,
        )
    return model
