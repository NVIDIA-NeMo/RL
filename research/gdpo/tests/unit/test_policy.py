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

"""Tests that each policy update pairs its masks with a matching old ELBO."""

import pytest
import torch
from gdpo.policy import GDPOPolicy

from nemo_rl.algorithms.loss.loss_functions import (
    ClippedPGLossConfig,
    ClippedPGLossFn,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


class FakePolicy:
    """Returns logprobs that encode the mask seed and the weights they used."""

    def __init__(self):
        self.version = 0
        self.scored = []
        self.trained = []

    def get_logprobs(self, data, timer=None):
        self.scored.append(data)
        logprobs = data["mask_seed"].double().unsqueeze(-1).expand(-1, 3)
        return BatchedDataDict({"logprobs": logprobs + 0.5 * self.version})

    def train(self, data, loss_fn, **kwargs):
        self.trained.append((data, loss_fn, kwargs))
        self.version += 1
        return {"loss": torch.tensor([float(self.version)])}

    def save_checkpoint(self, path):
        return path


def make_loss_fn(**overrides):
    return ClippedPGLossFn(ClippedPGLossConfig(**overrides))


def make_batch():
    return BatchedDataDict({"input_ids": torch.arange(6).reshape(2, 3)})


def test_every_update_uses_new_masks_and_the_old_elbo_scored_on_them():
    fake = FakePolicy()
    policy = GDPOPolicy(fake, num_iterations=3)
    batch = make_batch()

    batch["prev_logprobs"] = policy.get_logprobs(batch)["logprobs"]
    for _ in range(3):
        policy.train(batch, make_loss_fn())

    seeds = [data["mask_seed"] for data, _, _ in fake.trained]
    assert len({int(seed[0]) for seed in seeds}) == 3
    for seed, (data, _, _) in zip(seeds, fake.trained):
        # No 0.5 offset: every old ELBO predates the first update.
        assert torch.equal(
            data["prev_logprobs"], seed.double().unsqueeze(-1).expand(-1, 3)
        )
    assert "mask_seed" not in batch


def test_each_rollout_batch_draws_new_masks():
    fake = FakePolicy()
    policy = GDPOPolicy(fake, num_iterations=1)
    for _ in range(2):
        policy.get_logprobs(make_batch())
        policy.train(make_batch(), make_loss_fn())
    first, second = (data["mask_seed"] for data, _, _ in fake.trained)
    assert not torch.equal(first, second)


def test_training_without_old_logprobs_is_rejected():
    policy = GDPOPolicy(FakePolicy(), num_iterations=1)
    policy.get_logprobs(make_batch())
    policy.train(make_batch(), make_loss_fn())
    with pytest.raises(RuntimeError, match="call get_logprobs"):
        policy.train(make_batch(), make_loss_fn())


def test_forced_on_policy_ratio_trains_without_old_logprobs():
    fake = FakePolicy()
    policy = GDPOPolicy(fake, num_iterations=1)
    policy.train(make_batch(), make_loss_fn(force_on_policy_ratio=True))
    assert fake.trained[0][0]["mask_seed"].shape == (2,)


def test_other_calls_reach_the_wrapped_policy():
    policy = GDPOPolicy(FakePolicy(), num_iterations=1)
    assert policy.save_checkpoint("step_1") == "step_1"
