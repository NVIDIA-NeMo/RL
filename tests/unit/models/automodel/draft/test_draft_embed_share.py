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
"""A block drafter can train with the policy's embed_tokens and lm_head values."""

import pytest

# Skip entire module if nemo_automodel is not available
try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

import torch
from torch import nn

from nemo_rl.models.automodel.draft.embed_share import copy_policy_embed_and_head

pytestmark = pytest.mark.automodel


class _Policy(nn.Module):
    def __init__(self, vocab: int = 11, hidden: int = 6):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.layers = nn.ModuleList([nn.Linear(hidden, hidden)])
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


class _Draft(nn.Module):
    def __init__(self, vocab: int = 11, hidden: int = 6):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.fc = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.embed_tokens.requires_grad_(False)
        self.lm_head.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.fc(self.embed_tokens(input_ids)))


def test_copy_gives_the_drafter_the_policy_values_without_aliasing():
    torch.manual_seed(0)
    policy, draft = _Policy(), _Draft()
    policy_before = {k: v.clone() for k, v in policy.state_dict().items()}
    fc_before = draft.fc.weight.clone()

    copy_policy_embed_and_head(draft, policy)

    assert torch.equal(draft.embed_tokens.weight, policy.model.embed_tokens.weight)
    assert torch.equal(draft.lm_head.weight, policy.lm_head.weight)
    assert (
        draft.embed_tokens.weight.data_ptr()
        != policy.model.embed_tokens.weight.data_ptr()
    )
    assert all(torch.equal(policy_before[k], v) for k, v in policy.state_dict().items())
    assert torch.equal(draft.fc.weight, fc_before)


def test_copy_follows_a_policy_update():
    torch.manual_seed(1)
    policy, draft = _Policy(), _Draft()
    copy_policy_embed_and_head(draft, policy)
    with torch.no_grad():
        policy.model.embed_tokens.weight.add_(0.5)
        policy.lm_head.weight.mul_(2.0)
    assert not torch.equal(draft.lm_head.weight, policy.lm_head.weight)

    copy_policy_embed_and_head(draft, policy)

    assert torch.equal(draft.embed_tokens.weight, policy.model.embed_tokens.weight)
    assert torch.equal(draft.lm_head.weight, policy.lm_head.weight)


def test_draft_loss_sends_no_gradient_to_the_policy_embed_and_head():
    torch.manual_seed(2)
    policy, draft = _Policy(), _Draft()
    copy_policy_embed_and_head(draft, policy)

    draft(torch.tensor([[1, 2, 3]])).sum().backward()

    assert policy.model.embed_tokens.weight.grad is None
    assert policy.lm_head.weight.grad is None
    assert draft.embed_tokens.weight.grad is None
    assert draft.lm_head.weight.grad is None
    assert draft.fc.weight.grad is not None


def test_copy_rejects_a_vocabulary_mismatch():
    policy, draft = _Policy(vocab=11), _Draft(vocab=12)
    with pytest.raises(ValueError, match="shape"):
        copy_policy_embed_and_head(draft, policy)


def test_copy_rejects_a_trainable_draft_embed_and_head():
    policy, draft = _Policy(), _Draft()
    draft.lm_head.requires_grad_(True)
    with pytest.raises(ValueError, match="train_embed_and_head=false"):
        copy_policy_embed_and_head(draft, policy)


def _check_dtensor_copy(rank: int, init_method: str) -> None:
    from datetime import timedelta

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor

    torch.distributed.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        torch.manual_seed(5)
        mesh = init_device_mesh("cpu", (2,))
        # vocab 11 on 2 ranks: an uneven Shard(0), as FSDP2 shards a parameter.
        policy, draft = _Policy(), _Draft()
        expected = [
            policy.model.embed_tokens.weight.detach().clone(),
            policy.lm_head.weight.detach().clone(),
        ]
        for module in (policy.model.embed_tokens, policy.lm_head):
            module.weight = nn.Parameter(
                distribute_tensor(module.weight.detach(), mesh, [Shard(0)])
            )
        # The draft has its own mesh; a replicated head gives it another layout.
        for module, placement in (
            (draft.embed_tokens, Shard(0)),
            (draft.lm_head, Replicate()),
        ):
            module.weight = nn.Parameter(
                distribute_tensor(module.weight.detach(), mesh, [placement]),
                requires_grad=False,
            )
        draft_params = [draft.embed_tokens.weight, draft.lm_head.weight]

        copy_policy_embed_and_head(draft, policy)

        # Copied in place, so FSDP keeps gathering the same parameters.
        assert draft.embed_tokens.weight is draft_params[0]
        assert draft.lm_head.weight is draft_params[1]
        for param, value in zip(draft_params, expected):
            torch.testing.assert_close(param.full_tensor(), value, rtol=0, atol=0)
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_gloo_available(), reason="Gloo is required"
)
def test_copy_handles_dtensor_policy_and_draft(tmp_path):
    torch.multiprocessing.spawn(
        _check_dtensor_copy,
        args=(f"file://{tmp_path / 'rendezvous'}",),
        nprocs=2,
        join=True,
    )


def test_runtime_copies_the_policy_values_before_each_global_batch():
    runtime_module = pytest.importorskip("nemo_rl.models.automodel.draft.runtime")

    torch.manual_seed(3)
    policy, draft = _Policy(), _Draft()
    runtime = runtime_module._DraftRuntimeBase(
        draft_model=draft, options={}, loss_weight=1.0, dp_group=None
    )
    runtime.share_embed_and_head_with(policy)

    runtime.begin_global_batch(num_microbatch_slots=1)
    assert torch.equal(draft.lm_head.weight, policy.lm_head.weight)

    with torch.no_grad():
        policy.lm_head.weight.add_(1.0)
    runtime.begin_global_batch(num_microbatch_slots=1)
    assert torch.equal(draft.lm_head.weight, policy.lm_head.weight)
    assert torch.equal(draft.embed_tokens.weight, policy.model.embed_tokens.weight)


def test_runtime_rejects_a_vocabulary_mismatch_at_setup():
    runtime_module = pytest.importorskip("nemo_rl.models.automodel.draft.runtime")

    runtime = runtime_module._DraftRuntimeBase(
        draft_model=_Draft(vocab=12), options={}, loss_weight=1.0, dp_group=None
    )
    with pytest.raises(ValueError, match="shape"):
        runtime.share_embed_and_head_with(_Policy(vocab=11))


@pytest.mark.parametrize("share", [False, True])
def test_build_draft_runtime_shares_only_when_configured(share):
    from types import SimpleNamespace

    from nemo_rl.models.automodel.draft.runtime import build_draft_runtime
    from nemo_rl.models.policy import DFlashDraftConfig

    torch.manual_seed(4)
    policy, draft = _Policy(), _Draft()
    draft.config = SimpleNamespace(
        target_layer_ids=[0], block_size=4, sample_from_anchor=False
    )
    draft_config = DFlashDraftConfig(
        enabled=True,
        model_name="draft",
        train_embed_and_head=False,
        share_embed_and_head_with_policy=share,
    )
    runtime = build_draft_runtime(draft, draft_config, policy, {}, dp_group=None)

    runtime.begin_global_batch(num_microbatch_slots=1)

    assert torch.equal(draft.lm_head.weight, policy.lm_head.weight) is share
