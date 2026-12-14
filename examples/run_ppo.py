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

from omegaconf import OmegaConf

from nemo_rl.algorithms.ppo import MasterConfig, async_ppo_train, ppo_train, setup
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.config import EntryPoint, check_unsupported_feature
from nemo_rl.data.utils import setup_response_data
from nemo_rl.distributed.virtual_cluster import init_ray
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.generation.interfaces import GenerationInterface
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
    parser = argparse.ArgumentParser(description="Run PPO training with configuration")
    parser.add_argument(
        "--config", type=str, default=None, help="Path to YAML config file"
    )

    # Parse known args for the script
    args, overrides = parser.parse_known_args()

    return args, overrides


def _validate_async_ppo_config(
    config: MasterConfig, policy_generation: GenerationInterface | None
) -> None:
    """Validate Async PPO requirements and unsupported features."""
    generation_config = config.policy["generation"]
    backend = generation_config.get("backend") if generation_config else None
    vllm_config = generation_config.get("vllm_cfg") if generation_config else None
    async_engine = bool(vllm_config and vllm_config.get("async_engine"))
    if backend != "vllm" or not async_engine:
        raise ValueError(
            "Async PPO requires policy.generation.backend=vllm and "
            "policy.generation.vllm_cfg.async_engine=true"
        )
    if not config.loss_fn.use_importance_sampling_correction:
        raise ValueError(
            "Async PPO requires loss_fn.use_importance_sampling_correction=true"
        )
    if config.loss_fn.force_on_policy_ratio:
        raise ValueError("Async PPO requires loss_fn.force_on_policy_ratio=false")
    if generation_config["colocated"]["enabled"]:
        raise ValueError("Async PPO requires non-colocated generation")
    if config.ppo.max_num_epochs != -1:
        raise NotImplementedError(
            "Async PPO does not support an epoch limit; set "
            "ppo.max_num_epochs=-1 and use ppo.max_num_steps to control "
            "training length"
        )

    unsupported_features = {
        "Dynamic sampling": config.ppo.use_dynamic_sampling,
        "Reward scaling": config.ppo.reward_scaling.enabled,
        "Reward shaping": config.ppo.reward_shaping.length_rewards.enabled
        or config.ppo.reward_shaping.looping_rewards.enabled,
        "Multiple dataloaders": config.data["use_multiple_dataloader"],
        "NeMo Gym rollout": bool(config.env.get("should_use_nemo_gym")),
        "FP8 KV-scale synchronization": bool(
            getattr(policy_generation, "requires_kv_scale_sync", False)
        ),
    }
    for feature, enabled in unsupported_features.items():
        if enabled:
            raise NotImplementedError(f"{feature} is not supported with async PPO")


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

    config = OmegaConf.to_container(config, resolve=True)
    check_outdated_config(config)
    config = MasterConfig.model_validate(config)
    check_unsupported_feature(config, entrypoint=EntryPoint.PPO)
    print("Applied CLI overrides")

    if config.ppo.async_ppo is None:
        raise ValueError(
            "ppo.async_ppo: null is only supported by run_single_controller.py; "
            "the legacy PPO entrypoint requires the block."
        )
    if config.ppo.value_training_mode != "whole_batch":
        raise ValueError(
            "ppo.value_training_mode=split is only supported by the "
            "SingleController PPO entrypoint (run_single_controller.py); "
            "the legacy PPO entrypoint requires whole_batch."
        )
    if config.ppo.masked_reward_policy != "exclude":
        raise ValueError(
            "ppo.masked_reward_policy=include is only supported by the "
            "SingleController PPO entrypoint (run_single_controller.py)."
        )
    privilege_cfg = config.value.get("privileged_value")
    if privilege_cfg is not None and privilege_cfg.enabled:
        raise ValueError(
            "value.privileged_value is only supported by "
            "run_single_controller.py; the legacy PPO entrypoint would train "
            "a blind critic."
        )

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
        assert config.policy["generation"] is not None, (
            "A generation config is required for PPO"
        )
        config.policy["generation"] = configure_generation_config(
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

        async_config = config.ppo.async_ppo
        async_ppo_enabled = async_config.enabled
        if async_ppo_enabled:
            _validate_async_ppo_config(config, policy_generation)

        with checkpointer:
            if async_ppo_enabled:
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
