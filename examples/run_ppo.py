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
import pprint
from typing import Any, cast

from omegaconf import OmegaConf

from nemo_rl.algorithms.ppo import MasterConfig, async_ppo_train, ppo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.config import EntryPoint, validate_config
from nemo_rl.data.utils import setup_response_data
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.models.generation import configure_generation_token_ids
from nemo_rl.telemetry.setup import init_telemetry_driver, shutdown_telemetry
from nemo_rl.utils.config import (
    load_config,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
)
from nemo_rl.utils.logger import get_next_experiment_dir


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run PPO training with configuration")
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
            os.path.dirname(__file__), "configs", "ppo_math_1B.yaml"
        )

    config = load_config(args.config)
    print(f"Loaded configuration from: {args.config}")

    if overrides:
        print(f"Overrides: {overrides}")
        config = parse_hydra_overrides(config, overrides)

    config = cast(dict[str, Any], OmegaConf.to_container(config, resolve=True))
    config = validate_config(
        config, entrypoint=EntryPoint.PPO, config_type=MasterConfig
    )
    print("Applied CLI overrides")

    # Print config
    print("Final config:")
    pprint.pprint(config)

    # Get the next experiment directory with incremented ID
    config.logger.log_dir = get_next_experiment_dir(config.logger.log_dir)
    print(f"📊 Using log directory: {config.logger.log_dir}")
    if config.checkpointing.enabled:
        print(f"📊 Using checkpoint directory: {config.checkpointing.checkpoint_dir}")

    # Initialise telemetry on the driver BEFORE init_ray() so the resolved
    # NEMO_RL_OTEL_* env is snapshotted into the Ray runtime_env and inherited
    # by every worker. No-op unless telemetry is on.
    init_telemetry_driver(config, algorithm="ppo")

    try:
        init_ray()

        # setup tokenizer
        tokenizer = get_tokenizer(config.policy["tokenizer"])
        config.policy["generation"] = configure_generation_token_ids(
            config.policy["generation"], tokenizer
        )

        # setup data
        (
            dataset,
            val_dataset,
            task_to_env,
            val_task_to_env,
        ) = setup_response_data(tokenizer, config.data, config.env)

        (
            policy,
            policy_generation,
            value_model,
            cluster,
            dataloader,
            val_dataloader,
            loss_fn,
            value_loss_fn,
            logger,
            checkpointer,
            ppo_state,
            master_config,
        ) = setup(config, tokenizer, dataset, val_dataset)

        with checkpointer:
            if config.ppo.async_ppo is not None and config.ppo.async_ppo.enabled:
                print("🚀 Running asynchronous PPO training")
                async_ppo_train(
                    policy,
                    policy_generation,
                    value_model,
                    dataloader,
                    val_dataloader,
                    tokenizer,
                    loss_fn,
                    value_loss_fn,
                    task_to_env,
                    val_task_to_env,
                    logger,
                    checkpointer,
                    ppo_state,
                    master_config,
                )
            else:
                print("🚀 Running synchronous PPO training")
                ppo_train(
                    policy,
                    policy_generation,
                    value_model,
                    dataloader,
                    val_dataloader,
                    tokenizer,
                    loss_fn,
                    value_loss_fn,
                    task_to_env,
                    val_task_to_env,
                    logger,
                    checkpointer,
                    ppo_state,
                    master_config,
                )
    finally:
        # Flush on the failure paths too, and before cluster teardown: the OTel
        # SDK's own atexit hook is registered ahead of Ray's and so runs after
        # it. No-op when telemetry is inactive.
        shutdown_telemetry()


if __name__ == "__main__":
    main()
