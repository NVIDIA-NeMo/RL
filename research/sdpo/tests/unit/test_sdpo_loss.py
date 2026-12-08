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

"""Unit tests for SDPOLossFn.

The loss is called directly with hand-built log-prob tensors, so the tests
run on CPU without a model forward.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError
from sdpo.algorithms.loss import SDPOLossConfig, SDPOLossFn

KL_TYPES = ["reverse", "js", "forward"]


def _avg(metrics: dict, name: str) -> float:
    """Token average from the loss's "<name>/num" and "<name>/den" metrics."""
    return metrics[name + "/num"] / metrics[name + "/den"]


def _loss_fn(kl_type: str = "reverse", clip: float | None = None) -> SDPOLossFn:
    return SDPOLossFn(
        {
            "success_reward_threshold": 1.0,
            "kl_type": kl_type,
            "rollout_importance_sampling_clip": clip,
        }
    )


def _inputs(batch_size=4, seq_len=6, topk=5, vocab_size=32, same=False, seed=0):
    """Full-vocabulary log-probs of student and teacher at the student's top-k.

    Returns (student_logprobs, teacher_logprobs, data): the log-prob tensors
    are [B, S-1, K] and do not sum to 1 over K, as in training.
    """
    generator = torch.Generator().manual_seed(seed)
    student_logits = torch.randn(
        batch_size, seq_len - 1, vocab_size, generator=generator
    )
    teacher_logits = (
        student_logits.clone()
        if same
        else torch.randn(batch_size, seq_len - 1, vocab_size, generator=generator)
    )
    indices = student_logits.topk(topk, dim=-1).indices
    student = F.log_softmax(student_logits, dim=-1).gather(-1, indices)
    teacher = F.log_softmax(teacher_logits, dim=-1).gather(-1, indices)
    data = {
        "input_ids": torch.zeros(batch_size, seq_len, dtype=torch.long),
        "token_mask": torch.ones(batch_size, seq_len),
        "sample_mask": torch.ones(batch_size),
        "sdpo_mask": torch.ones(batch_size),
    }
    return student, teacher, data


def _call(loss_fn, student, teacher, data, **kwargs):
    num_rollouts = torch.tensor(float(data["sample_mask"].sum()))
    return loss_fn(
        student, teacher, None, data, num_rollouts, torch.tensor(1.0), **kwargs
    )


def _with_bucket(logprobs: torch.Tensor) -> torch.Tensor:
    """Probabilities over the K ids plus the remainder bucket."""
    probs = logprobs.exp()
    return torch.cat([probs, 1.0 - probs.sum(-1, keepdim=True)], dim=-1)


def _manual_divergence(kl_type: str, student: torch.Tensor, teacher: torch.Tensor):
    """Per-position divergence over K+1 categories, written out directly."""
    p, q = _with_bucket(student), _with_bucket(teacher)
    if kl_type == "reverse":
        return (p * (p.log() - q.log())).sum(-1)
    if kl_type == "forward":
        return (q * (q.log() - p.log())).sum(-1)
    m = 0.5 * (p + q)
    return 0.5 * (p * (p.log() - m.log())).sum(-1) + 0.5 * (
        q * (q.log() - m.log())
    ).sum(-1)


# ── divergence over the K ids and the remainder bucket ───────────────────────


@pytest.mark.parametrize("kl_type", KL_TYPES)
def test_loss_is_zero_when_teacher_equals_student(kl_type):
    student, teacher, data = _inputs(same=True)
    loss, _ = _call(_loss_fn(kl_type), student, teacher, data)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("kl_type", KL_TYPES)
def test_loss_matches_the_divergence_over_k_plus_one_categories(kl_type):
    student, teacher, data = _inputs()
    loss, metrics = _call(_loss_fn(kl_type), student, teacher, data)

    expected = _manual_divergence(kl_type, student, teacher)
    # All rollouts have the same length, so the loss is the plain mean.
    assert loss.item() == pytest.approx(expected.mean().item(), rel=1e-5)
    assert _avg(metrics, "sdpo/per_pos_kl") == pytest.approx(
        expected.mean().item(), rel=1e-5
    )
    assert loss.item() > 0


def test_reverse_and_forward_kl_differ():
    student, teacher, data = _inputs()
    reverse, _ = _call(_loss_fn("reverse"), student, teacher, data)
    forward, _ = _call(_loss_fn("forward"), student, teacher, data)
    swapped, _ = _call(_loss_fn("reverse"), teacher, student, data)
    assert reverse.item() != pytest.approx(forward.item(), rel=1e-3)
    # Forward KL is the reverse KL with the two sides exchanged.
    assert forward.item() == pytest.approx(swapped.item(), rel=1e-5)


def test_js_is_symmetric_and_bounded_by_log_2():
    student, teacher, data = _inputs()
    loss, _ = _call(_loss_fn("js"), student, teacher, data)
    swapped, _ = _call(_loss_fn("js"), teacher, student, data)
    assert loss.item() == pytest.approx(swapped.item(), rel=1e-5)

    # Nearly disjoint distributions approach the bound without exceeding it.
    one_hot_a = torch.full((1, 1, 2), -30.0)
    one_hot_a[..., 0] = math.log(1 - 1e-6)
    one_hot_b = one_hot_a.flip(-1)
    data = {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        "token_mask": torch.ones(1, 2),
        "sample_mask": torch.ones(1),
        "sdpo_mask": torch.ones(1),
    }
    extreme, _ = _call(_loss_fn("js"), one_hot_a, one_hot_b, data)
    assert 0.9 * math.log(2) < extreme.item() <= math.log(2) + 1e-6


def test_mass_outside_the_ids_is_part_of_the_loss():
    """Student and teacher agree on the K ids but not on how much mass they hold."""
    student = torch.tensor([[[0.5, 0.3]]]).log()  # 0.2 outside
    teacher = torch.tensor([[[0.25, 0.15]]]).log()  # 0.6 outside, same ratio
    data = {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        "token_mask": torch.ones(1, 2),
        "sample_mask": torch.ones(1),
        "sdpo_mask": torch.ones(1),
    }
    loss, _ = _call(_loss_fn("reverse"), student, teacher, data)

    p, q = torch.tensor([0.5, 0.3, 0.2]), torch.tensor([0.25, 0.15, 0.6])
    assert loss.item() == pytest.approx((p * (p / q).log()).sum().item(), rel=1e-5)
    assert loss.item() > 0.1


@pytest.mark.parametrize("kl_type", KL_TYPES)
def test_loss_is_finite_when_the_ids_hold_all_the_mass(kl_type):
    """Near-deterministic tokens: the top-k mass is numerically 1.0."""
    student = torch.tensor([[[0.0, -40.0]]], requires_grad=True)
    teacher = torch.tensor([[[-40.0, 0.0]]])
    data = {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        "token_mask": torch.ones(1, 2),
        "sample_mask": torch.ones(1),
        "sdpo_mask": torch.ones(1),
    }
    loss, _ = _call(_loss_fn(kl_type), student, teacher, data)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(student.grad).all()


# ── masks and averaging ──────────────────────────────────────────────────────


def test_rollouts_without_a_teacher_contribute_zero():
    student, teacher, data = _inputs()
    data["sdpo_mask"] = torch.zeros(4)
    loss, _ = _call(_loss_fn(), student, teacher, data)
    assert loss.item() == 0.0


def test_loss_is_the_token_mean_per_rollout_then_the_mean_over_rollouts():
    student, teacher, data = _inputs(batch_size=3, seq_len=7)
    # Rollout 0 has 6 response positions, rollout 1 has 2, rollout 2 has no teacher.
    data["token_mask"][1, :5] = 0.0
    data["sdpo_mask"] = torch.tensor([1.0, 1.0, 0.0])
    loss, _ = _call(_loss_fn(), student, teacher, data)

    per_position = _manual_divergence("reverse", student, teacher)
    expected = (per_position[0].mean() + per_position[1, 4:].mean() + 0.0) / 3
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    # A token mean over the mini-batch would weigh the long rollout more.
    token_mean = torch.cat([per_position[0], per_position[1, 4:]]).mean()
    assert loss.item() != pytest.approx(token_mean.item(), rel=1e-3)


def test_token_mask_excludes_prompt_positions():
    student, teacher, data = _inputs()
    full, _ = _call(_loss_fn(), student, teacher, data)
    data["token_mask"][:, :3] = 0.0
    masked, _ = _call(_loss_fn(), student, teacher, data)

    expected = _manual_divergence("reverse", student, teacher)[:, 2:].mean()
    assert masked.item() == pytest.approx(expected.item(), rel=1e-5)
    assert masked.item() != pytest.approx(full.item(), rel=1e-3)


# ── truncated rollout importance sampling ────────────────────────────────────


def _with_rollout_logprobs(data, current_logprobs, offset=0.0):
    # generation_logprobs is [B, S]; the loss compares its [:, 1:] slice.
    data["generation_logprobs"] = torch.cat(
        [torch.zeros(current_logprobs.shape[0], 1), current_logprobs - offset], dim=1
    )


def test_importance_weights_are_one_when_on_policy():
    student, teacher, data = _inputs()
    current = -torch.rand(4, 5)
    _with_rollout_logprobs(data, current)
    base, _ = _call(_loss_fn(), student, teacher, data)
    loss, metrics = _call(
        _loss_fn(clip=2.0), student, teacher, data, next_token_logprobs=current
    )
    assert loss.item() == pytest.approx(base.item(), rel=1e-6)
    assert _avg(metrics, "sdpo/rollout_is_ratio_mean") == pytest.approx(1.0, abs=1e-6)
    assert _avg(metrics, "sdpo/rollout_is_clip_frac") == 0.0


def test_importance_weights_are_clipped():
    student, teacher, data = _inputs()
    current = -torch.rand(4, 5)
    _with_rollout_logprobs(data, current, offset=10.0)  # raw ratio e^10
    base, _ = _call(_loss_fn(), student, teacher, data)
    loss, metrics = _call(
        _loss_fn(clip=2.0), student, teacher, data, next_token_logprobs=current
    )
    assert loss.item() == pytest.approx(2.0 * base.item(), rel=1e-5)
    assert _avg(metrics, "sdpo/rollout_is_clip_frac") == pytest.approx(1.0)
    assert _avg(metrics, "sdpo/rollout_is_ratio_mean") == pytest.approx(
        math.exp(10.0), rel=1e-4
    )


def test_importance_weights_carry_no_gradient():
    student, teacher, data = _inputs()
    current = (-torch.rand(4, 5)).requires_grad_()
    _with_rollout_logprobs(data, current.detach(), offset=0.3)
    loss, _ = _call(
        _loss_fn(clip=2.0), student, teacher, data, next_token_logprobs=current
    )
    assert not loss.requires_grad


def test_importance_sampling_needs_both_logprob_inputs():
    student, teacher, data = _inputs()
    with pytest.raises(AssertionError, match="next_token_logprobs"):
        _call(_loss_fn(clip=2.0), student, teacher, data)
    with pytest.raises(AssertionError, match="generation_logprobs"):
        _call(
            _loss_fn(clip=2.0),
            student,
            teacher,
            data,
            next_token_logprobs=-torch.rand(4, 5),
        )


# ── config ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("clip", [0.0, -1.0])
def test_non_positive_clip_is_rejected(clip):
    with pytest.raises(ValueError, match="rollout_importance_sampling_clip"):
        _loss_fn(clip=clip)


@pytest.mark.parametrize("kl_type", ["mixed", "bogus"])
def test_unknown_kl_type_is_rejected(kl_type):
    with pytest.raises(ValueError, match="kl_type"):
        _loss_fn(kl_type)


@pytest.mark.parametrize(
    "removed_key",
    ["tail_mode", "loss_agg_mode", "zero_outside_topk", "mixed_kl_weight"],
)
def test_removed_config_keys_are_rejected(removed_key):
    with pytest.raises(ValidationError):
        SDPOLossConfig(success_reward_threshold=1.0, **{removed_key: "x"})


def test_loss_declares_full_vocabulary_log_probs():
    """prepare_loss_input reads this to skip the top-k renormalization."""
    assert _loss_fn().full_vocab_topk_logprobs is True
