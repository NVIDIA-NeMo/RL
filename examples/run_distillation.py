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

import argparse
import os

from omegaconf import OmegaConf

from nemo_rl.algorithms.distillation import MasterConfig, distillation_train, setup
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.config.validation import EntryPoint, check_unsupported_feature
from nemo_rl.data.utils import setup_response_data
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.telemetry.setup import init_telemetry_driver, shutdown_telemetry
from nemo_rl.utils.config import (
    load_config,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
)
from nemo_rl.utils.logger import get_next_experiment_dir
from nemo_rl.utils.outdated_config_checks import check_outdated_config


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run distillation training with configuration"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file"
    )

    # Parse known args for the script
    args, overrides = parser.parse_known_args()

    return args, overrides


def main() -> None:
    """Main entry point."""
    # Parse arguments
    register_omegaconf_resolvers()
    args, overrides = parse_args()

    if not args.config:
        args.config = os.path.join(
            os.path.dirname(__file__), "configs", "distillation_math.yaml"
        )

    config = load_config(args.config)
    if overrides:
        config = parse_hydra_overrides(config, overrides)

    config = OmegaConf.to_container(config, resolve=True)
    check_outdated_config(config)
    check_unsupported_feature(config, entrypoint=EntryPoint.DISTILLATION)
    config = MasterConfig.model_validate(config)
    print("Applied CLI overrides")

    # Get the next experiment directory with incremented ID
    config.logger.log_dir = get_next_experiment_dir(config.logger.log_dir)

    # Initialise telemetry on the driver BEFORE init_ray() so the resolved
    # NEMO_RL_OTEL_* env is snapshotted into the Ray runtime_env and inherited
    # by every worker. No-op unless telemetry is on.
    init_telemetry_driver(config, algorithm="distillation")

    try:
        init_ray()

        tokenizer = get_tokenizer(config.policy["tokenizer"])

        if config.policy["generation"] is not None:
            config.policy["generation"] = configure_generation_config(
                config.policy["generation"], tokenizer
            )
        else:
            print("  ⚠️ No generation config found, this may cause issues")

        # setup data
        (
            dataset,
            val_dataset,
            task_to_env,
            val_task_to_env,
        ) = setup_response_data(tokenizer, config.data, config.env)

        (
            student_policy,
            teacher_policy,
            student_generation,
            _nemo_gym,
            dataloader,
            val_dataloader,
            loss_fn,
            logger,
            checkpointer,
            distillation_state,
            master_config,
        ) = setup(config, tokenizer, dataset, val_dataset)

        # The checkpointer owns background async-checkpoint finalization threads;
        # the context manager guarantees they are flushed (rename + delete) on exit.
        with checkpointer:
            distillation_train(
                student_policy,
                teacher_policy,
                student_generation,
                dataloader,
                val_dataloader,
                tokenizer,  # pass tokenizer parameter
                loss_fn,
                task_to_env,
                val_task_to_env,
                logger,
                checkpointer,
                distillation_state,
                master_config,
            )
    finally:
        # Flush on the failure paths too, and before cluster teardown: the OTel
        # SDK's own atexit hook is registered ahead of Ray's and so runs after
        # it. No-op when telemetry is inactive.
        shutdown_telemetry()


if __name__ == "__main__":
    main()
