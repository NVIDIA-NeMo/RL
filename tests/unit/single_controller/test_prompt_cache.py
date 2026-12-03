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


import io
import random

import pytest
import torch

from nemo_rl.data.collate_fn import rl_collate_fn
from nemo_rl.data.prompt_cache_dataloader import PromptCacheDataLoader
from nemo_rl.experience.prompt_cache import PromptCache, PromptCacheConfig


def make_loader(config, *, count=8, shuffle=False, batch_size=4):
    dataset = [
        {
            "idx": i,
            "task_name": "task",
            "message_log": [],
            "length": 1,
            "loss_multiplier": 1.0,
            "extra_env_info": {},
        }
        for i in range(count)
    ]
    return PromptCacheDataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=rl_collate_fn,
        seed=7,
        cache_config=config,
        shuffle=shuffle,
        drop_last=True,
    )


def observe(
    cache, index, *, raw=(1, 1), rewards=(0.6, 1.0), length=20, version=7, masked=False
):
    cache.observe(
        ("task", index),
        version=version,
        expected=2,
        raw=raw,
        rewards=rewards,
        mean_length=length,
        masked=masked,
    )


def test_combined_reward_weights_complete_prompt_visits():
    cfg = PromptCacheConfig(probability_curve=((0, 1), (1, 0)))
    cache = PromptCache(cfg, random.Random(21))
    observe(cache, 0)
    cache.log_window()
    assert not cache.should_generate(("task", 0))
    assert not cache.should_generate(("task", 0))
    assert cache.should_generate(("another task", 0))
    observe(cache, 1, raw=(0, 0), rewards=(0, 0), length=50)
    result = cache.log_window()
    assert result["prompt_cache/estimated_reward"] == pytest.approx((0.8 + 0.8 + 0) / 3)
    assert result["prompt_cache/fresh_reward"] == 0
    assert result["prompt_cache/estimated_length"] == 30
    assert result["prompt_cache/cache_hit_fraction"] == pytest.approx(2 / 3)
    assert result["prompt_cache/running_estimated_reward"] == pytest.approx(0.6)
    assert "prompt_cache/estimated_reward" not in cache.log_window()


def test_probability_uses_latest_binary_grade_and_minimum_history():
    cfg = PromptCacheConfig(
        min_observed_groups=2, probability_curve=((0, 1), (0.5, 0.8), (1, 0))
    )
    assert cfg.rerun_probability(0.75) == pytest.approx(0.4)
    cache = PromptCache(cfg, random.Random(21))
    observe(cache, 0, rewards=(0, 0))
    assert cache.should_generate(("task", 0))
    observe(cache, 0, raw=(0, 0), version=6)
    assert not cache.should_generate(("task", 0))
    assert cache.history[("task", 0)].policy_version == 7


@pytest.mark.parametrize(
    "changes",
    [
        {"masked": True},
        {"raw": (1,)},
        {"raw": (1, 0.25)},
        {"rewards": (0.6, float("nan"))},
        {"length": None},
    ],
)
def test_unusable_group_is_not_cached(changes):
    cache = PromptCache(PromptCacheConfig(), random.Random(0))
    observe(cache, 0, **changes)
    assert ("task", 0) not in cache.history
    assert cache.total.fresh == 0


def test_checkpoint_restores_rng_window_and_accepted_remainder():
    cfg = PromptCacheConfig(probability_curve=((0, 1), (0.5, 0.4), (1, 0)))
    loader = make_loader(cfg)
    observe(loader.prompt_cache, 0)
    observe(loader.prompt_cache, 1, raw=(1, 0))
    iterator = iter(loader)
    assert loader.eligible_batch(next(iterator), require_full=True).size == 0
    snapshot = io.BytesIO()
    torch.save(loader.state_dict(), snapshot)

    def finish(current, it):
        batch = current.eligible_batch(next(it), require_full=True)
        return (
            batch["idx"],
            [current.prompt_cache.should_generate(("task", 1)) for _ in range(20)],
            current.prompt_cache.log_window(),
        )

    expected = finish(loader, iterator)
    snapshot.seek(0)
    restored = make_loader(cfg)
    restored.load_state_dict(torch.load(snapshot, weights_only=True))
    assert finish(restored, iter(restored)) == expected
    assert 0 not in expected[0] and len(expected[0]) == 4


def test_windowed_keeps_partial_groups_and_legacy_checkpoint_starts_cold():
    old = make_loader(None)
    next(iter(old))
    cfg = PromptCacheConfig(probability_curve=((0, 1), (1, 0)))
    loader = make_loader(cfg)
    loader.load_state_dict(old.state_dict())
    observe(loader.prompt_cache, 5)
    batch = loader.eligible_batch(next(iter(loader)), require_full=False)
    assert batch["idx"] == [4, 6, 7]


def test_namespace_change_discards_old_grades():
    cache = PromptCache(PromptCacheConfig(), random.Random(1))
    observe(cache, 0)
    new = PromptCache(PromptCacheConfig(namespace="new-grader"), random.Random(2))
    new.load_state_dict(cache.state_dict())
    assert new.should_generate(("task", 0))
    assert new.total.fresh == 0


def test_shuffled_drop_last_requires_evidence_for_the_omitted_prompt():
    loader = make_loader(
        PromptCacheConfig(probability_curve=((0, 1), (1, 0))), count=5, shuffle=True
    )
    for i in range(4):
        observe(loader.prompt_cache, i)
    assert not loader.covers_all_future_draws(4)
    observe(loader.prompt_cache, 4)
    assert loader.covers_all_future_draws(4)
