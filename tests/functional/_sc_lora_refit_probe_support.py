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

"""Import-only support helpers for the SingleController Megatron LoRA refit probe."""

import asyncio
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import patch

import ray
import torch

from examples import run_grpo_single_controller
from nemo_rl.algorithms.single_controller import SingleControllerActor
from nemo_rl.algorithms.single_controller_utils import entrypoint_utils
from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
from nemo_rl.algorithms.single_controller_utils.simulator import SimulatorConfig
from nemo_rl.algorithms.single_controller_utils.watchdog import WatchdogConfig
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.ray_actor_environment_registry import (
    ACTOR_ENVIRONMENT_REGISTRY,
)
from nemo_rl.models.generation.interfaces import GenerationDatumSpec
from nemo_rl.models.generation.vllm.config import VllmConfig

SCORING_WORKER = "tests.functional._sc_lora_refit_vllm.ScoringVllmWorker"
ASYNC_WORKER = (
    "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker"
)
RESULT_PATH_ENV = "SC_LORA_REFIT_PROBE_RESULT_PATH"
PROMPT = "Solve this problem step by step. A shop sells 4 notebooks for 12 dollars."
SUFFIX = (
    " Each notebook costs 12 divided by 4, which is 3 dollars."
    " Therefore, seven notebooks cost 7 times 3, or 21 dollars."
)


def _rms(scores: torch.Tensor) -> float:
    return float(scores.square().mean().sqrt().item())


class _BlockedRolloutGate(asyncio.Event):
    """Keep rollout dispatch closed across super()._sync_weights()'s trailing set()."""

    def __init__(self, gate: asyncio.Event) -> None:
        super().__init__()
        self._gate = gate

    def clear(self) -> None:
        self._gate.clear()

    def set(self) -> None:
        pass

    def is_set(self) -> bool:
        return self._gate.is_set()

    async def wait(self) -> Literal[True]:
        return await self._gate.wait()


def validate_probe_config(config: MasterConfig) -> MasterConfig:
    """Reject resolved configs that would bypass Megatron LoRA merged-refit probing."""
    megatron = config.policy.get("megatron_cfg")
    if not megatron or not megatron["enabled"]:
        raise ValueError(
            "The refit probe requires policy.megatron_cfg.peft.enabled=true"
        )
    peft = megatron.get("peft")
    if not peft or not peft["enabled"]:
        raise ValueError(
            "The refit probe requires policy.megatron_cfg.peft.enabled=true"
        )
    generation = config.policy.get("generation")
    if generation is None or generation["backend"] != "vllm":
        raise ValueError(
            "The refit probe requires async vLLM with merged refit and the scoring worker"
        )
    vllm_generation = cast(VllmConfig, generation)
    vllm_cfg = vllm_generation.get("vllm_cfg")
    if (
        vllm_generation.get("lora_refit_mode") != "merged"
        or not (vllm_cfg and vllm_cfg["async_engine"])
        or vllm_generation.get("worker_extension_cls_fqn") != SCORING_WORKER
    ):
        raise ValueError(
            "The refit probe requires async vLLM with merged refit and the scoring worker"
        )
    colocated = vllm_generation.get("colocated")
    if colocated and colocated["enabled"]:
        raise ValueError("The refit probe requires non-colocated vLLM generation")
    if config.async_rl.trainer_warmup.enabled:
        raise ValueError(
            "The refit probe requires async_rl.trainer_warmup.enabled=false"
        )
    sampler = config.async_rl.sampler
    if (
        getattr(sampler, "max_lookahead_versions", 0) != 0
        or getattr(sampler, "max_staleness_versions", 0) != 0
        or getattr(sampler, "warmup_lookahead_versions", None) not in (None, 0)
    ):
        raise ValueError(
            "The refit probe requires zero sampler lookahead/staleness so scoring runs on an idle engine"
        )
    return config


@ray.remote(num_cpus=1, num_gpus=0)
class _RefitProbeController(SingleControllerActor.__ray_metadata__.modified_class):
    async def _run_pumps(self) -> dict[str, Any]:
        self._probe_passed = False
        self._baseline_ready = False
        self._scoring_worker_id = None
        result = await super()._run_pumps()
        if not self._probe_passed:
            raise AssertionError("No merged refit tracked a measurable LoRA update")
        return {**result, "lora_refit_probe_passed": True}

    async def _rollout_pump(self) -> None:
        # The initial sync precedes the pumps, and training needs this pump's groups.
        tokenizer = get_tokenizer(self._master_config.policy["tokenizer"])
        prompt = tokenizer.encode(PROMPT, add_special_tokens=False)
        suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
        self._token_ids = prompt + suffix
        self._suffix_start = len(prompt)
        (self._scoring_worker,) = self._gen.worker_group.workers
        self._actor_old, actor_repeat = await asyncio.to_thread(
            self._actor_scores, repeats=2
        )
        self._engine_old = await self._engine_scores("before")
        engine_repeat = await self._engine_scores("before_repeat")
        actor_noise = _rms(actor_repeat - self._actor_old)
        engine_noise = _rms(engine_repeat - self._engine_old)
        assert math.isfinite(actor_noise) and math.isfinite(engine_noise)
        self._noise = max(actor_noise, engine_noise, 1e-6)
        self._rollout_trace.emit(
            "lora_probe_baseline",
            token_ids=self._token_ids,
            suffix_start=self._suffix_start,
            actor_scores=self._actor_old.tolist(),
            actor_repeat=actor_repeat.tolist(),
            actor_repeat_error=actor_noise,
            engine_repeat_error=engine_noise,
            repeat_noise=self._noise,
        )
        self._baseline_ready = True
        await super()._rollout_pump()

    def _actor_scores(self, *, repeats: int) -> list[torch.Tensor]:
        data = BatchedDataDict[GenerationDatumSpec](
            input_ids=torch.tensor([self._token_ids]),
            input_lengths=torch.tensor([len(self._token_ids)]),
        )
        self._trainer.prepare_for_lp_inference(keep_train_buffers=True)
        return [
            self._trainer.get_logprobs(data)["logprobs"][
                0, self._suffix_start :
            ].double()
            for _ in range(repeats)
        ]

    async def _engine_scores(self, phase: str) -> torch.Tensor:
        request_id = f"sc-lora-{phase}-{uuid.uuid4().hex}"
        self._rollout_trace.emit(
            "lora_probe_submit",
            phase=phase,
            request_id=request_id,
            trainer_version=self._trainer_version,
        )
        worker_id, scores = await self._scoring_worker.score_fixed_suffix.remote(
            self._token_ids, suffix_start=self._suffix_start, request_id=request_id
        )
        if self._scoring_worker_id is None:
            self._scoring_worker_id = worker_id
        assert worker_id == self._scoring_worker_id, "Scoring switched rollout workers"
        self._rollout_trace.emit(
            "lora_probe_result",
            phase=phase,
            request_id=request_id,
            worker_id=worker_id,
            scores=scores,
        )
        return torch.tensor(scores, dtype=torch.float64)

    async def _sync_weights(
        self, *, calibration_data: BatchedDataDict[Any] | None = None
    ) -> int:
        if not self._baseline_ready or self._probe_passed:
            return await super()._sync_weights(calibration_data=calibration_data)

        assert self._trainer_version >= 1 and self._train_steps >= 1
        assert not self._inflight_by_group_id, "Probe must not span an active rollout"
        # Hold rollout dispatch closed across withheld scoring, refit, and fresh scoring.
        # Wrapping the gate prevents super()._sync_weights()'s trailing set() from
        # waking a waiting rollout coroutine into after_refit.
        gate = self._rollout_permitted
        gate.clear()
        self._rollout_permitted = _BlockedRolloutGate(gate)
        try:
            withheld = await self._engine_scores("withheld")
            aborted = await super()._sync_weights(calibration_data=calibration_data)
            assert not self._inflight_by_group_id, (
                "Probe must not span an active rollout"
            )
            updated = await self._engine_scores("after_refit")
            (actor_new,) = await asyncio.to_thread(self._actor_scores, repeats=1)
            self._check_scores(actor_new=actor_new, withheld=withheld, updated=updated)
            self._probe_passed = True
            return aborted
        finally:
            self._rollout_permitted = gate
            gate.set()

    def _check_scores(
        self, *, actor_new: torch.Tensor, withheld: torch.Tensor, updated: torch.Tensor
    ) -> None:
        for scores in (actor_new, self._actor_old, self._engine_old, withheld, updated):
            assert scores.shape == (len(self._token_ids) - self._suffix_start,)
            assert torch.isfinite(scores).all(), "Non-finite fixed suffix logprobs"
        actor_delta = actor_new - self._actor_old
        signal = _rms(actor_delta)
        withheld_change = _rms(withheld - self._engine_old)
        # Compare changes to remove the fixed Megatron/vLLM BF16 kernel offset.
        withheld_error = _rms(withheld - self._engine_old - actor_delta)
        updated_error = _rms(updated - self._engine_old - actor_delta)
        post_gap = _rms(updated - actor_new)
        base_gap = _rms(self._engine_old - self._actor_old)
        self._rollout_trace.emit(
            "lora_probe_comparison",
            trainer_version=self._trainer_version,
            actor_scores=actor_new.tolist(),
            actor_delta=signal,
            repeat_noise=self._noise,
            withheld_change=withheld_change,
            withheld_delta_error=withheld_error,
            refit_delta_error=updated_error,
            base_cross_backend_gap=base_gap,
            refit_cross_backend_gap=post_gap,
        )
        assert signal > 8 * self._noise, "Optimizer change not resolved above noise"
        assert withheld_change <= 3 * self._noise, "Withheld control did not stay old"
        assert withheld_error >= signal / 2, "Freshness gate accepted stale weights"
        assert updated_error < signal / 2, "Refit did not track the updated actor"
        assert post_gap <= max(2 * base_gap, 0.02), (
            "Actor/vLLM scores disagree after refit"
        )


def run_probe() -> None:
    """Install the probe hooks on the shared SC launcher and run GRPO."""
    load_config = entrypoint_utils._load_config
    watch_controller = entrypoint_utils.run_with_controller_liveness_watch

    def load_probe_config(
        config_path: str, overrides: list[str], *, simulator: SimulatorConfig | None
    ) -> MasterConfig:
        config = load_config(config_path, overrides, simulator=simulator)
        return validate_probe_config(config)

    def watch_probe_controller(
        sc: ray.actor.ActorHandle, watchdog_config: WatchdogConfig
    ) -> dict[str, Any]:
        result = watch_controller(sc, watchdog_config)
        if result.get("lora_refit_probe_passed") is not True:
            raise RuntimeError(
                "SingleController finished without executing the LoRA refit probe"
            )
        result_path = os.environ.get(RESULT_PATH_ENV)
        if result_path:
            path = Path(result_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result) + "\n", encoding="utf-8")
        return result

    with (
        patch.object(entrypoint_utils, "SingleControllerActor", _RefitProbeController),
        patch.object(entrypoint_utils, "_load_config", load_probe_config),
        patch.object(
            entrypoint_utils,
            "run_with_controller_liveness_watch",
            watch_probe_controller,
        ),
        patch.dict(
            ACTOR_ENVIRONMENT_REGISTRY,
            {SCORING_WORKER: ACTOR_ENVIRONMENT_REGISTRY[ASYNC_WORKER]},
        ),
    ):
        run_grpo_single_controller.main()
