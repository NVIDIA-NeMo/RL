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

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

from examples import run_grpo_single_controller
from nemo_rl.algorithms.rollout_checkpointing.trace import RolloutTrace
from nemo_rl.algorithms.single_controller import SingleControllerActor
from nemo_rl.algorithms.single_controller_utils import entrypoint_utils
from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
from nemo_rl.algorithms.single_controller_utils.watchdog import WatchdogConfig
from nemo_rl.distributed.ray_actor_environment_registry import (
    ACTOR_ENVIRONMENT_REGISTRY,
)
from nemo_rl.utils.config import register_omegaconf_resolvers
from tests.functional import _sc_lora_refit_probe_support as probe

_PROBE_CONTROLLER_CLS = probe._RefitProbeController.__ray_metadata__.modified_class
_BASE_CONTROLLER_CLS = SingleControllerActor.__ray_metadata__.modified_class


def _make_valid_config(
    *,
    megatron_enabled: bool = True,
    peft_enabled: bool = True,
    backend: str = "vllm",
    lora_refit_mode: str = "merged",
    async_engine: bool = True,
    worker_extension_cls_fqn: str | None = probe.SCORING_WORKER,
    colocated_enabled: bool = False,
    trainer_warmup_enabled: bool = False,
    max_lookahead_versions: int = 0,
    max_staleness_versions: int = 0,
    warmup_lookahead_versions: int | None = None,
) -> MasterConfig:
    megatron_cfg: dict[str, Any] = {
        "enabled": megatron_enabled,
        "peft": {"enabled": peft_enabled},
    }
    generation_cfg: dict[str, Any] = {
        "backend": backend,
        "lora_refit_mode": lora_refit_mode,
        "vllm_cfg": {"async_engine": async_engine},
        "worker_extension_cls_fqn": worker_extension_cls_fqn,
        "colocated": {"enabled": colocated_enabled},
    }
    return MasterConfig.model_construct(
        policy=cast(
            Any,
            {
                "megatron_cfg": megatron_cfg,
                "generation": generation_cfg,
            },
        ),
        async_rl=cast(
            Any,
            SimpleNamespace(
                trainer_warmup=SimpleNamespace(enabled=trainer_warmup_enabled),
                sampler=SimpleNamespace(
                    max_lookahead_versions=max_lookahead_versions,
                    max_staleness_versions=max_staleness_versions,
                    warmup_lookahead_versions=warmup_lookahead_versions,
                ),
            ),
        ),
    )


def test_validate_probe_config_accepts_valid_config() -> None:
    config = _make_valid_config()
    assert probe.validate_probe_config(config) is config


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"peft_enabled": False}, "peft.enabled=true"),
        ({"megatron_enabled": False}, "peft.enabled=true"),
        ({"backend": "sglang"}, "scoring worker"),
        ({"lora_refit_mode": "native"}, "scoring worker"),
        ({"async_engine": False}, "scoring worker"),
        ({"worker_extension_cls_fqn": None}, "scoring worker"),
        ({"colocated_enabled": True}, "non-colocated"),
        ({"trainer_warmup_enabled": True}, "trainer_warmup.enabled=false"),
        ({"max_lookahead_versions": 1}, "zero sampler lookahead/staleness"),
        ({"max_staleness_versions": 1}, "zero sampler lookahead/staleness"),
        ({"warmup_lookahead_versions": 1}, "zero sampler lookahead/staleness"),
    ],
)
def test_validate_probe_config_rejects_invalid_configs(
    kwargs: dict[str, Any], match: str
) -> None:
    config = _make_valid_config(**kwargs)
    with pytest.raises(ValueError, match=match):
        probe.validate_probe_config(config)


def test_resolved_override_disabling_megatron_lora_raises_before_training() -> None:
    register_omegaconf_resolvers()
    config_path = str(
        Path(__file__).resolve().parents[3]
        / "examples/configs/grpo_math_1B_megatron_single_controller.yaml"
    )
    overrides = [
        "policy.megatron_cfg.peft.enabled=true",
        "policy.generation.backend=vllm",
        "policy.generation.lora_refit_mode=merged",
        "policy.generation.colocated.enabled=false",
        "policy.generation.vllm_cfg.async_engine=true",
        f"policy.generation.worker_extension_cls_fqn={probe.SCORING_WORKER}",
        "async_rl.sampler.max_lookahead_versions=0",
        "policy.megatron_cfg.peft.enabled=false",
    ]
    resolved = entrypoint_utils._load_config(config_path, overrides, simulator=None)
    with pytest.raises(ValueError, match="peft.enabled=true"):
        probe.validate_probe_config(resolved)


def _make_probe_controller() -> Any:
    controller = object.__new__(_PROBE_CONTROLLER_CLS)
    controller._token_ids = list(range(10))
    controller._suffix_start = 4
    controller._actor_old = torch.full((6,), -2.0, dtype=torch.float64)
    controller._engine_old = torch.full((6,), -2.02, dtype=torch.float64)
    controller._noise = 1e-6
    controller._trainer_version = 1
    controller._train_steps = 1
    controller._probe_passed = False
    controller._baseline_ready = True
    controller._inflight_by_group_id = {}
    controller._rollout_permitted = asyncio.Event()
    controller._rollout_permitted.set()
    controller._rollout_trace = RolloutTrace(None)
    return controller


def test_check_scores_accepts_fresh_and_rejects_stale_or_drifted() -> None:
    controller = _make_probe_controller()
    delta = torch.tensor([0.2, -0.3, 0.25, -0.15, 0.35, -0.25], dtype=torch.float64)
    actor_new = controller._actor_old + delta
    withheld = controller._engine_old.clone()
    updated = controller._engine_old + delta * 0.95

    controller._check_scores(actor_new=actor_new, withheld=withheld, updated=updated)

    with pytest.raises(AssertionError, match="Refit did not track the updated actor"):
        controller._check_scores(
            actor_new=actor_new, withheld=withheld, updated=withheld
        )

    with pytest.raises(AssertionError, match="Withheld control did not stay old"):
        controller._check_scores(
            actor_new=actor_new,
            withheld=controller._engine_old + 1e-3,
            updated=updated,
        )

    with pytest.raises(
        AssertionError, match="Optimizer change not resolved above noise"
    ):
        tiny = torch.full((6,), 1e-7, dtype=torch.float64)
        controller._check_scores(
            actor_new=controller._actor_old + tiny,
            withheld=withheld,
            updated=controller._engine_old + tiny,
        )

    with pytest.raises(AssertionError, match="Actor/vLLM scores disagree after refit"):
        controller._check_scores(
            actor_new=actor_new,
            withheld=withheld,
            updated=controller._engine_old + delta + 0.08,
        )


def test_sync_weights_keeps_rollout_gate_closed_through_after_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = _make_probe_controller()
    events: list[str] = []
    delta = torch.tensor([0.2, -0.3, 0.25, -0.15, 0.35, -0.25], dtype=torch.float64)
    actor_new = controller._actor_old + delta

    async def fake_super_sync(self: Any, *, calibration_data: Any = None) -> int:
        events.append("super_sync_start")
        self._rollout_permitted.clear()
        await asyncio.sleep(0)
        events.append("super_sync_end")
        self._rollout_permitted.set()
        return 0

    async def fake_engine_scores(phase: str) -> torch.Tensor:
        events.append(f"engine_{phase}_start")
        await asyncio.sleep(0)
        events.append(f"engine_{phase}_end")
        if phase == "withheld":
            return controller._engine_old.clone()
        return controller._engine_old + delta

    def fake_actor_scores(*, repeats: int) -> list[torch.Tensor]:
        events.append("actor_scores")
        return [actor_new for _ in range(repeats)]

    monkeypatch.setattr(_BASE_CONTROLLER_CLS, "_sync_weights", fake_super_sync)
    controller._engine_scores = fake_engine_scores
    controller._actor_scores = fake_actor_scores

    async def scenario() -> None:
        sync_task = asyncio.create_task(controller._sync_weights())
        await asyncio.sleep(0)

        async def waiting_rollout() -> None:
            events.append("rollout_wait")
            await controller._rollout_permitted.wait()
            events.append("rollout_woke")

        waiter = asyncio.create_task(waiting_rollout())
        await sync_task
        await waiter

    asyncio.run(scenario())

    assert controller._probe_passed is True
    assert controller._rollout_permitted.is_set()
    assert events.index("rollout_woke") > events.index("actor_scores")
    assert events.index("engine_after_refit_end") < events.index("rollout_woke")


def test_sync_weights_skips_before_baseline_and_after_pass_and_rejects_inflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    async def fake_super_sync(self: Any, *, calibration_data: Any = None) -> int:
        calls.append(self._trainer_version)
        return 0

    monkeypatch.setattr(_BASE_CONTROLLER_CLS, "_sync_weights", fake_super_sync)

    controller = _make_probe_controller()
    controller._baseline_ready = False
    controller._trainer_version = 5
    asyncio.run(controller._sync_weights())
    assert calls == [5]
    assert controller._probe_passed is False

    controller._baseline_ready = True
    controller._probe_passed = True
    asyncio.run(controller._sync_weights())
    assert calls == [5, 5]

    controller._probe_passed = False
    controller._inflight_by_group_id = {"g0": (object(), 0)}
    with pytest.raises(AssertionError, match="Probe must not span an active rollout"):
        asyncio.run(controller._sync_weights())


def test_run_probe_enforces_completion_signal_and_writes_result_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result_file = tmp_path / "probe_result.json"
    monkeypatch.setenv(probe.RESULT_PATH_ENV, str(result_file))

    def run_without_probe_flag() -> None:
        assert entrypoint_utils.SingleControllerActor is probe._RefitProbeController
        assert probe.SCORING_WORKER in ACTOR_ENVIRONMENT_REGISTRY
        entrypoint_utils.run_with_controller_liveness_watch(
            cast(Any, object()), WatchdogConfig()
        )

    monkeypatch.setattr(
        entrypoint_utils,
        "run_with_controller_liveness_watch",
        lambda sc, watchdog: {"train_steps": 1, "trainer_version": 1},
    )
    monkeypatch.setattr(run_grpo_single_controller, "main", run_without_probe_flag)

    with pytest.raises(RuntimeError, match="without executing the LoRA refit probe"):
        probe.run_probe()
    assert not result_file.exists()

    monkeypatch.setattr(
        entrypoint_utils,
        "run_with_controller_liveness_watch",
        lambda sc, watchdog: {
            "train_steps": 1,
            "trainer_version": 1,
            "lora_refit_probe_passed": True,
        },
    )
    probe.run_probe()
    saved = json.loads(result_file.read_text(encoding="utf-8"))
    assert saved == {
        "train_steps": 1,
        "trainer_version": 1,
        "lora_refit_probe_passed": True,
    }
