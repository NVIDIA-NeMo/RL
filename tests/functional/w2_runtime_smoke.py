#!/usr/bin/env python3
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Construct and execute one W2 component using its extracted runtime factory."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any


def report(event: str, **fields: Any) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def load_probe_config(repo: Path, model: Path, output: Path) -> Any:
    """Specialize the shipped SingleController recipe for one small GPU."""
    from omegaconf import OmegaConf

    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.utils.config import load_config, register_omegaconf_resolvers

    register_omegaconf_resolvers()
    cfg = load_config(
        repo / "examples/configs/grpo_math_1B_megatron_single_controller.yaml"
    )
    overrides = {
        "policy.model_name": str(model),
        "policy.tokenizer.name": str(model),
        "policy.precision": "bfloat16",
        "policy.automodel_cfg.enabled": False,
        "policy.megatron_cfg.enabled": True,
        "policy.megatron_cfg.tensor_model_parallel_size": 1,
        "policy.megatron_cfg.pipeline_model_parallel_size": 1,
        "policy.megatron_cfg.expert_model_parallel_size": 1,
        "policy.megatron_cfg.expert_tensor_parallel_size": 1,
        "policy.megatron_cfg.context_parallel_size": 1,
        "policy.megatron_cfg.sequence_parallel": False,
        "policy.megatron_cfg.activation_checkpointing": False,
        "policy.megatron_cfg.cuda_graph_impl": "none",
        "policy.megatron_cfg.train_iters": 2,
        "policy.megatron_cfg.optimizer.lr": 0.001,
        "policy.megatron_cfg.optimizer.min_lr": 0.001,
        "policy.megatron_cfg.scheduler.lr_warmup_iters": 0,
        "policy.megatron_cfg.scheduler.lr_warmup_init": 0.001,
        "policy.megatron_cfg.scheduler.lr_decay_style": "constant",
        "policy.train_global_batch_size": 2,
        "policy.train_micro_batch_size": 1,
        "policy.logprob_batch_size": 1,
        "policy.max_total_sequence_length": 256,
        "policy.dynamic_batching.enabled": False,
        "policy.sequence_packing.enabled": False,
        "policy.generation.backend": "vllm",
        "policy.generation.max_new_tokens": 8,
        "policy.generation.temperature": 1.0,
        "policy.generation.top_p": 1.0,
        "policy.generation.top_k": None,
        "policy.generation.vllm_cfg.precision": "bfloat16",
        "policy.generation.vllm_cfg.tensor_parallel_size": 1,
        "policy.generation.vllm_cfg.pipeline_parallel_size": 1,
        "policy.generation.vllm_cfg.expert_parallel_size": 1,
        "policy.generation.vllm_cfg.async_engine": False,
        "policy.generation.vllm_cfg.enforce_eager": True,
        "policy.generation.vllm_cfg.max_model_len": 256,
        "policy.generation.vllm_cfg.gpu_memory_utilization": 0.1,
        "policy.generation.vllm_cfg.skip_tokenizer_init": False,
        "policy.generation.vllm_cfg.load_format": "auto",
        "policy.generation.colocated.enabled": False,
        "policy.generation.colocated.resources.num_nodes": 1,
        "policy.generation.colocated.resources.gpus_per_node": 1,
        "grpo.num_prompts_per_step": 1,
        "grpo.num_generations_per_prompt": 2,
        "grpo.max_num_steps": 2,
        "loss_fn.reference_policy_kl_penalty": 0.0,
        "checkpointing.enabled": False,
        "logger.log_dir": str(output),
        "logger.monitor_gpus": False,
        "logger.wandb_enabled": False,
        "logger.tensorboard_enabled": False,
        "cluster.num_nodes": 1,
        "cluster.gpus_per_node": 1,
        "data_plane.enabled": True,
        "data_plane.impl": "transfer_queue",
        "data_plane.backend": "simple",
        "data_plane.simple.num_storage_units": 1,
        "data_plane.simple.storage_capacity": 1024,
    }
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value, force_add=True)
    config = MasterConfig.model_validate(OmegaConf.to_container(cfg, resolve=True))
    (output / "config.json").write_text(config.model_dump_json(indent=2))
    return config


def exercise_policy(policy: Any, tokenizer: Any) -> dict[str, Any]:
    """Exercise the existing backend API, including a component client proxy."""
    import torch

    from nemo_rl.algorithms.loss.loss_functions import NLLLossFn
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    torch.manual_seed(42)
    ids = torch.randint(100, min(len(tokenizer), 4000), (2, 64))
    mask = torch.ones_like(ids, dtype=torch.float32)
    token_mask = mask.clone()
    token_mask[:, :8] = 0
    batch = BatchedDataDict(
        {
            "input_ids": ids,
            "input_lengths": torch.full((2,), 64, dtype=torch.int32),
            "attention_mask": mask,
            "token_mask": token_mask,
            "sample_mask": torch.ones(2),
        }
    )
    policy.prepare_for_lp_inference()
    before = policy.get_logprobs(batch)["logprobs"].float().cpu().clone()
    assert torch.isfinite(before).all(), "Initial logprobs are nonfinite"
    policy.prepare_for_training()
    steps = []
    for step in range(2):
        result = policy.train(batch, NLLLossFn())
        metrics = {k: float(result[k]) for k in ("loss", "grad_norm")}
        assert all(math.isfinite(v) for v in metrics.values()), metrics
        assert metrics["grad_norm"] > 0, metrics
        steps.append(metrics)
        report("train_step", step=step, **metrics)
    policy.prepare_for_lp_inference()
    after = policy.get_logprobs(batch)["logprobs"].float().cpu()
    assert torch.isfinite(after).all(), "Updated logprobs are nonfinite"
    delta = float((after - before).abs().max())
    assert delta > 1e-6, "Optimizer steps did not change predictions"
    return {
        "steps": steps,
        "max_logprob_change": delta,
    }


def exercise_generation(generation: Any, tokenizer: Any) -> dict[str, Any]:
    """Exercise the existing backend API, including a component client proxy."""
    import torch

    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    prompts = ["The capital of France is", "One plus one equals"]
    encoded = tokenizer(
        prompts, padding=True, return_tensors="pt", padding_side="right"
    )
    batch = BatchedDataDict(
        {
            "input_ids": encoded["input_ids"],
            "input_lengths": encoded["attention_mask"].sum(dim=1).to(torch.int32),
        }
    )
    generation.prepare_for_generation()
    first = generation.generate(batch, greedy=True)
    second = generation.generate(batch, greedy=True)
    lengths = first["generation_lengths"]
    assert bool((lengths > 0).all()), "Empty generation"
    assert torch.isfinite(first["logprobs"]).all(), "Nonfinite generation logprobs"
    assert torch.equal(first["output_ids"], second["output_ids"]), (
        "Greedy generation changed with fixed weights"
    )
    texts = []
    for i, prompt_length in enumerate(batch["input_lengths"]):
        start = int(prompt_length)
        texts.append(
            tokenizer.decode(first["output_ids"][i, start : start + int(lengths[i])])
        )
    return {
        "generation_lengths": lengths.tolist(),
        "texts": texts,
        "deterministic": True,
    }


def policy_probe(cluster: Any, config: Any, tokenizer: Any) -> dict[str, Any]:
    """Construct and exercise the policy using the extracted factory."""
    from nemo_rl.runtime.policy import build_trainer

    report("construct_policy")
    policy, elapsed = build_trainer(
        cluster,
        config,
        tokenizer,
        None,
        weights_path=None,
        optimizer_path=None,
        checkpointing=False,
    )
    try:
        return {"construction_seconds": elapsed, **exercise_policy(policy, tokenizer)}
    finally:
        policy.shutdown()


def generation_probe(cluster: Any, config: Any, tokenizer: Any) -> dict[str, Any]:
    """Construct and exercise generation using the extracted factory."""
    from nemo_rl.runtime.generation import build_generation

    report("construct_generation")
    generation, elapsed = build_generation(cluster, config, tokenizer=tokenizer)
    try:
        return {
            "construction_seconds": elapsed,
            **exercise_generation(generation, tokenizer),
        }
    finally:
        generation.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("policy", "generation"), required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    repo_path = str(args.repo.resolve())
    sys.path.insert(0, repo_path)
    os.environ["PYTHONPATH"] = repo_path + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["NEMO_RL_PY_EXECUTABLES_SYSTEM"] = "1"
    os.environ.setdefault("RAY_process_group_cleanup_enabled", "1")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import ray

    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.data_plane.factory import maybe_configure_data_plane_env
    from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
    from nemo_rl.models.generation import configure_generation_config
    from nemo_rl.utils.venvs import driver_env_for_workers

    config = load_probe_config(args.repo, args.model, args.output_dir)
    tokenizer = get_tokenizer(config.policy["tokenizer"])
    config.policy["generation"] = configure_generation_config(
        config.policy["generation"], tokenizer, is_eval=args.role == "generation"
    )
    maybe_configure_data_plane_env(config.data_plane)
    report(
        "start",
        role=args.role,
        python=sys.version,
        executable=sys.executable,
        packages={
            p: importlib.metadata.version(p) for p in ("torch", "ray", "transformers")
        },
    )
    ray.init(
        address="local",
        num_cpus=8,
        num_gpus=1,
        object_store_memory=256 * 1024 * 1024,
        include_dashboard=False,
        runtime_env={
            "env_vars": driver_env_for_workers(),
            "worker_process_setup_hook": "nemo_rl.distributed.ray_worker_setup.ray_worker_process_setup",
        },
    )
    cluster = None
    started = time.perf_counter()
    try:
        cluster = RayVirtualCluster(
            name="w2-" + args.role,
            bundle_ct_per_node_list=[1],
            use_gpus=True,
            num_gpus_per_node=1,
            max_colocated_worker_groups=1,
        )
        run = policy_probe if args.role == "policy" else generation_probe
        result = run(cluster, config, tokenizer)
        result.update(
            role=args.role, passed=True, seconds=time.perf_counter() - started
        )
        (args.output_dir / "result.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        report("PASS", **result)
    finally:
        if cluster is not None:
            cluster.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
