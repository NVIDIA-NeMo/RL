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
"""Setup checks for ``policy.sequence_packing.share_prefixes``."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from nemo_rl.algorithms import opd as opd_module
from nemo_rl.models.megatron.router_replay import router_replay_enabled
from nemo_rl.models.policy.draft_config import coerce_draft_config

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.models.policy import MegatronConfig, PolicyConfig

_OPTION = "policy.sequence_packing.share_prefixes"


def validate_shared_prefix_config(master_config: MasterConfig) -> None:
    """Reject a config that ``policy.sequence_packing.share_prefixes`` cannot run with.

    ``validate_single_controller_config`` runs it on the driver, before any worker
    starts. With the option off, it rejects only the same key on the value model.

    Args:
        master_config: The single-controller config.

    Raises:
        ValueError: If the value model sets the option, or if the option is on and
            another setting does not meet its requirements.
    """
    value_config = master_config.value
    if value_config is not None:
        value_packing_config = value_config.get("sequence_packing")
        if value_packing_config is not None and value_packing_config.get(
            "share_prefixes"
        ):
            raise ValueError(
                "value.sequence_packing.share_prefixes is not supported: the value "
                "model packs without sharing. Remove the key."
            )

    policy_config = master_config.policy
    sequence_packing_config = policy_config.get("sequence_packing")
    if sequence_packing_config is None or not sequence_packing_config.get(
        "share_prefixes"
    ):
        return

    if not sequence_packing_config["enabled"]:
        raise ValueError(f"{_OPTION} requires policy.sequence_packing.enabled=true.")
    max_depth = sequence_packing_config.get("share_prefixes_max_depth", 1)
    if not isinstance(max_depth, int) or max_depth < 1:
        raise ValueError(
            f"{_OPTION}_max_depth must be an integer of at least 1, got {max_depth!r}."
        )
    # A row reads every row of its chain of parents: uncapped multi-level packs of
    # forest rows read tens of millions of tokens in one microbatch.
    if (
        max_depth > 1
        and sequence_packing_config.get("share_prefixes_max_reads") is None
    ):
        raise ValueError(
            f"{_OPTION}_max_depth above 1 requires {_OPTION}_max_reads to be set."
        )
    megatron_config = policy_config.get("megatron_cfg")
    if megatron_config is None or not megatron_config["enabled"]:
        raise ValueError(f"{_OPTION} requires policy.megatron_cfg.enabled=true.")
    megatron_config = cast("MegatronConfig", megatron_config)
    if not master_config.token_capture.enabled:
        raise ValueError(
            f"{_OPTION} requires token_capture.enabled=true: the rollout reassembler "
            "records the prompt length and the prompt digest of every row."
        )
    # The prompt digest covers token ids only, and media is not shifted with a row.
    if policy_config.get("is_vlm"):
        raise ValueError(f"{_OPTION} requires policy.is_vlm=false.")
    # A dependent row's captured routes for the prompt tokens it does not store are
    # dropped, and nothing compares them with its holder row's.
    if router_replay_enabled(policy_config):
        raise ValueError(f"{_OPTION} requires policy.router_replay.enabled=false.")
    # The teacher payload columns are not shifted with the tokens of a row.
    if opd_module.get_opd_full_config(master_config) is not None:
        raise ValueError(
            f"{_OPTION} requires on_policy_distillation.full.enabled=false."
        )
    # zero_train_gen_mismatch needs rows that start on a Mamba chunk boundary, and a
    # dependent row does not. The fused forward rolls labels over the whole packed row.
    for key in ("zero_train_gen_mismatch", "use_fused_linear_logprobs"):
        if megatron_config.get(key):
            raise ValueError(f"{_OPTION} requires policy.megatron_cfg.{key}=false.")
    # A microbatch with a dependent row matches an ordinary pack to rounding, not bit
    # for bit, and Megatron-LM refuses it in batch-invariant mode in its first forward.
    if megatron_config.get("batch_invariant_mode"):
        raise ValueError(
            f"{_OPTION} requires policy.megatron_cfg.batch_invariant_mode=false."
        )
    if "global_aux_loss" in megatron_config["moe_router_load_balancing_type"]:
        raise ValueError(
            f"{_OPTION} requires a policy.megatron_cfg.moe_router_load_balancing_type "
            "without global_aux_loss."
        )

    # Unsupported / untested combinations.
    peft_config = megatron_config.get("peft")
    if peft_config is not None and peft_config["enabled"]:
        raise ValueError(f"{_OPTION} requires policy.megatron_cfg.peft.enabled=false.")
    draft_config = coerce_draft_config(policy_config.get("draft"))
    if draft_config is not None and draft_config.enabled:
        raise ValueError(f"{_OPTION} requires policy.draft.enabled=false.")
    if policy_config.get("quant_cfg") is not None:
        raise ValueError(f"{_OPTION} requires policy.quant_cfg=null.")
    if master_config.loss_fn.score_centering:
        raise ValueError(f"{_OPTION} requires loss_fn.score_centering=false.")
    if master_config.loss_fn.seq_logprob_error_in_loss:
        raise ValueError(f"{_OPTION} requires loss_fn.seq_logprob_error_in_loss=false.")
    if master_config.loss_fn.positive_example_nll_weight != 0:
        raise ValueError(f"{_OPTION} requires loss_fn.positive_example_nll_weight=0.")
    if megatron_config["pipeline_model_parallel_size"] != 1:
        raise ValueError(
            f"{_OPTION} requires policy.megatron_cfg.pipeline_model_parallel_size=1."
        )
    # Inlined check (driver does not import Megatron-LM).
    if (
        megatron_config["moe_token_dispatcher_type"] == "flex"
        and megatron_config.get("moe_flex_dispatcher_backend") == "hybridep"
    ):
        raise ValueError(
            f"{_OPTION} requires policy.megatron_cfg.moe_token_dispatcher_type other "
            "than flex, or a policy.megatron_cfg.moe_flex_dispatcher_backend other "
            "than hybridep."
        )


def validate_shared_prefix_model(
    policy_cfg: PolicyConfig,
    *,
    model_mtp_num_layers: int | None,
    model_slices_inputs: bool,
    model_is_hybrid: bool,
    model_keeps_prefix_on_cp_layouts: bool = False,
) -> None:
    """Reject a model that ``policy.sequence_packing.share_prefixes`` cannot run on.

    Runs once in every policy worker, after the model is built.

    Args:
        policy_cfg: The worker's policy config, with the Megatron backend enabled.
        model_mtp_num_layers: The number of MTP layers in the built model's config.
        model_slices_inputs: Whether the model slices its own inputs for context
            parallelism.
        model_is_hybrid: Whether Megatron Bridge built the model through
            ``HybridModelProvider``.
        model_keeps_prefix_on_cp_layouts: Whether a model that slices its own inputs
            preserves shared-prefix fields on each context-parallel layout
            (``keeps_shared_prefix_on_cp_layouts``).

    Raises:
        NotImplementedError: If the model slices its own inputs and does not keep the
            fields on its layouts, or if it is not a hybrid model.
        ValueError: If ``policy.megatron_cfg.mtp_num_layers`` is not the number of MTP
            layers of the model.
    """
    # The fields that describe a shared prefix to Megatron-LM (NVIDIA/Megatron-LM#8156).
    import dataclasses

    from megatron.core.packed_seq_params import PackedSeqParams

    fields = {field.name for field in dataclasses.fields(PackedSeqParams)}
    missing = {"seq_prefix", "seq_prefix_len", "seq_prefix_halo"} - fields
    if missing:
        raise NotImplementedError(
            f"{_OPTION} needs a Megatron-LM whose PackedSeqParams has the fields "
            f"{sorted(missing)} (NVIDIA/Megatron-LM#8156, and #8157 and #8153 for "
            "Mamba, gated delta product and MoE layers). Set share_prefixes to false."
        )
    # A one-level plan refuses a row that reads from a row that reads itself.
    if policy_cfg["sequence_packing"].get("share_prefixes_max_depth", 1) > 1:
        from megatron.core import shared_prefix as megatron_shared_prefix

        if not getattr(megatron_shared_prefix, "SHARED_PREFIX_MULTI_LEVEL", False):
            raise NotImplementedError(
                f"{_OPTION}_max_depth above 1 needs a Megatron-LM whose shared-prefix "
                "plan reads multi-level packs "
                "(megatron.core.shared_prefix.SHARED_PREFIX_MULTI_LEVEL). Set "
                "share_prefixes_max_depth to 1."
            )
    # Such a model rebuilds a pack for each of its context-parallel layouts from the
    # sequence boundaries alone, and a pack without the fields runs every dependent row
    # without its head. Media are refused on the driver (policy.is_vlm=false): a model
    # merges them into a row after the worker has shifted the row.
    if model_slices_inputs and not model_keeps_prefix_on_cp_layouts:
        raise NotImplementedError(
            f"{_OPTION} does not support a model that slices its own inputs for "
            "context parallelism unless it keeps the shared-prefix fields on the pack "
            "of each layout (keeps_shared_prefix_on_cp_layouts). Set share_prefixes to "
            "false for this model."
        )
    # Not run on another kind of model with the option.
    if not model_is_hybrid:
        raise NotImplementedError(
            f"{_OPTION} needs a model that Megatron Bridge builds through "
            "HybridModelProvider. Set share_prefixes to false for this model."
        )
    # The driver and the worker take the halo from the config key, and the model can
    # differ from the key: the checkpoint sets its MTP layers when the key is absent.
    megatron_config = cast("MegatronConfig", policy_cfg["megatron_cfg"])
    config_depth = megatron_config.get("mtp_num_layers") or 0
    model_depth = model_mtp_num_layers or 0
    if config_depth != model_depth:
        raise ValueError(
            f"{_OPTION} packs rows for {config_depth} MTP layers "
            "(policy.megatron_cfg.mtp_num_layers, 0 when unset), and the model has "
            f"{model_depth}. Set policy.megatron_cfg.mtp_num_layers={model_depth}."
        )
