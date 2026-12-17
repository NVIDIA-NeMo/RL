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
"""Run text-only Super VL DPO with complete HelpSteer3 Code split coverage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from nemo_rl.algorithms.dpo import MasterConfig


def prepare_experiment_data(
    config: MasterConfig, *, smoke: bool = False
) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    """Load Code splits and verify complete coverage before reserving GPUs."""
    # Keep model and data dependencies optional for CLI help.
    from examples.supervl35_dpo.data import (
        CompletePreferenceDataset,
        audit_complete_preference_dataset,
        longest_preference_indices,
    )
    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.data.utils import setup_preference_data

    tokenizer = get_tokenizer(config.policy["tokenizer"])
    dataset, validation = setup_preference_data(tokenizer, config.data)
    batch_size = config.policy["train_global_batch_size"]
    dataset = CompletePreferenceDataset(dataset, batch_size)
    coverage: dict[str, Any] = {
        "train": audit_complete_preference_dataset(dataset),
        "validation": {
            name: audit_complete_preference_dataset(split)
            for name, split in validation.items()
        },
        "training_steps_per_epoch": len(dataset) // batch_size,
        "validation_batches_per_pass": {
            name: (len(split) + config.dpo.val_global_batch_size - 1)
            // config.dpo.val_global_batch_size
            for name, split in validation.items()
        },
    }
    if not validation:
        raise ValueError("Complete Code training requires a validation split.")
    if not smoke:
        required_steps = (
            coverage["training_steps_per_epoch"] * config.dpo.max_num_epochs
        )
        if config.dpo.max_num_epochs < 1 or config.dpo.max_num_steps < required_steps:
            raise ValueError(
                f"Complete epochs require at least {required_steps} steps; "
                f"the recipe allows {config.dpo.max_num_steps}."
            )
        if config.dpo.val_batches > 0:
            raise ValueError(
                "Set dpo.val_batches <= 0 to evaluate the complete Code split."
            )
        if not (
            config.dpo.val_at_start
            or config.dpo.val_at_end
            or config.dpo.val_period > 0
        ):
            raise ValueError("Enable validation to evaluate the complete Code split.")
    if smoke:
        indices = longest_preference_indices(
            dataset.source, batch_size * config.dpo.max_num_steps
        )
        selected = CompletePreferenceDataset(
            dataset.source, batch_size, indices=indices
        )
        coverage["full_train"] = coverage["train"]
        coverage["train"] = audit_complete_preference_dataset(selected)
        coverage["training_steps_per_epoch"] = len(selected) // batch_size
        coverage["smoke_selection"] = [
            {
                "source_index": index,
                "length_chosen": selected[position]["length_chosen"],
                "length_rejected": selected[position]["length_rejected"],
            }
            for position, index in enumerate(indices)
        ]
        width = coverage["train"]["max_sequence_length"]
        divisor = config.policy["make_sequence_length_divisible_by"]
        coverage["smoke_padded_sequence_length"] = (
            (width + divisor - 1) // divisor * divisor
        )
        config.data["shuffle"] = False
        dataset = selected
    print("DATA_COVERAGE " + json.dumps(coverage), flush=True)
    return tokenizer, dataset, validation, coverage


def main() -> None:
    """Audit data on CPU, then launch the native DPO training loop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Check all data without requesting GPUs",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run two updates on the longest preference pairs",
    )
    args, overrides = parser.parse_known_args()

    # Training dependencies are optional for CLI help.
    from omegaconf import OmegaConf

    from nemo_rl.algorithms.dpo import MasterConfig, dpo_train, setup
    from nemo_rl.distributed.virtual_cluster import init_ray
    from nemo_rl.telemetry.setup import init_telemetry_driver, shutdown_telemetry
    from nemo_rl.utils.config import load_config, parse_hydra_overrides
    from nemo_rl.utils.logger import get_next_experiment_dir
    from nemo_rl.utils.outdated_config_checks import check_outdated_config

    raw = load_config(str(args.config))
    if (
        raw.policy.optimizer.name
        == "transformer_engine.pytorch.optimizers.fused_adam.FusedAdam"
    ):
        # The DPO base config supplies AdamW-only defaults; FusedAdam rejects them.
        removals = [
            f"~policy.optimizer.kwargs.{key}"
            for key in ("foreach", "fused")
            if key in raw.policy.optimizer.kwargs
        ]
        raw = parse_hydra_overrides(raw, removals)
    if overrides:
        raw = parse_hydra_overrides(raw, overrides)
    resolved = cast(dict[str, Any], OmegaConf.to_container(raw, resolve=True))
    check_outdated_config(resolved)
    config = MasterConfig.model_validate(resolved)
    if args.smoke:
        config.dpo.max_num_steps = 2
        config.dpo.val_at_start = False
        config.dpo.val_at_end = False
        config.dpo.val_period = 0
        config.checkpointing.enabled = False
    tokenizer, dataset, validation, _ = prepare_experiment_data(
        config, smoke=args.smoke
    )
    if args.audit_only:
        return

    config.logger.log_dir = get_next_experiment_dir(config.logger.log_dir)
    init_telemetry_driver(config, algorithm="dpo")
    try:
        init_ray()
        (
            policy,
            cluster,
            train_loader,
            val_loaders,
            loss_fn,
            logger,
            checkpointer,
            save_state,
            master_config,
        ) = setup(config, tokenizer, cast(Any, dataset), validation)
        with checkpointer:
            dpo_train(
                policy,
                train_loader,
                val_loaders,
                tokenizer,
                loss_fn,
                master_config,
                logger,
                checkpointer,
                save_state,
            )
    finally:
        shutdown_telemetry()


if __name__ == "__main__":
    main()
