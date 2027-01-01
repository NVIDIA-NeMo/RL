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
"""Setup checks of the ``policy.sequence_packing.share_prefixes`` packing option.

With the option on, a microbatch stores a prompt once for all the rows that start
with it. The first of those rows, the holder row, stores the prompt whole. Each other
row is a dependent row: it stores the last ``halo`` tokens of the prompt and then its
own tokens. The halo is the number of MTP layers plus one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.models.policy import MegatronConfig, PolicyConfig

_OPTION = "policy.sequence_packing.share_prefixes"


def validate_shared_prefix_config(master_config: MasterConfig) -> None:
    """Reject a config that lacks a prerequisite of ``policy.sequence_packing.share_prefixes``.

    ``validate_single_controller_config`` runs it on the driver, before any worker
    starts. ``check_unsupported_feature`` rejects the settings that the option does
    not support.

    Args:
        master_config: The single-controller config.

    Raises:
        ValueError: If the option is on without sequence packing, the Megatron
            backend or token capture.
    """
    policy_config = master_config.policy
    sequence_packing_config = policy_config.get("sequence_packing")
    if sequence_packing_config is None or not sequence_packing_config.get(
        "share_prefixes"
    ):
        return

    if not sequence_packing_config["enabled"]:
        raise ValueError(f"{_OPTION} requires policy.sequence_packing.enabled=true.")
    megatron_config = policy_config.get("megatron_cfg")
    if megatron_config is None or not megatron_config["enabled"]:
        raise ValueError(f"{_OPTION} requires policy.megatron_cfg.enabled=true.")
    if not master_config.token_capture.enabled:
        raise ValueError(
            f"{_OPTION} requires token_capture.enabled=true: the rollout reassembler "
            "records the prompt length and the prompt digest of every row."
        )


def validate_shared_prefix_model(
    policy_cfg: PolicyConfig,
    *,
    model_mtp_num_layers: int | None,
    model_slices_inputs: bool,
    model_is_hybrid: bool,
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

    Raises:
        NotImplementedError: If the model slices its own inputs, or if it is not a
            hybrid model.
        ValueError: If ``policy.megatron_cfg.mtp_num_layers`` is not the number of MTP
            layers of the model.
    """
    # Such a model merges media into a row after the worker has shifted the row.
    if model_slices_inputs:
        raise NotImplementedError(
            f"{_OPTION} does not support a model that slices its own inputs for "
            "context parallelism. Set share_prefixes to false for this model."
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
