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

"""Sampler KL values and gradients through the shared actor loss."""

from types import SimpleNamespace

import pytest
import torch

from nemo_rl.algorithms.loss.interfaces import MetricNormalizer
from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


def _data(
    logq: torch.Tensor,
    *,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    sample_mask: torch.Tensor,
) -> BatchedDataDict:
    def prepend(tensor: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.pad(tensor, (1, 0))

    return BatchedDataDict(
        {
            "generation_logprobs": prepend(logq),
            "prev_logprobs": prepend(torch.full_like(logq, -2.0)),
            "advantages": prepend(advantages),
            "token_mask": prepend(token_mask),
            "sample_mask": sample_mask,
        }
    )


@pytest.mark.parametrize("estimator", ["k1", "k3"])
@pytest.mark.parametrize("metrics_level", ["minimal", "full"])
def test_sampler_kl_value_gradient_and_zero_advantage(
    estimator: str, metrics_level: str
) -> None:
    logp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    logq = torch.tensor([[-1.5, -1.0]], requires_grad=True)
    data = _data(
        logq,
        advantages=torch.zeros_like(logq),
        token_mask=torch.ones_like(logq),
        sample_mask=torch.ones(1),
    )
    cfg = ClippedPGLossConfig(
        disable_ppo_ratio=True,
        reference_policy_kl_penalty=0,
        sampler_kl_coeff=0.2,
        sampler_kl_estimator=estimator,
        metrics_level=metrics_level,
    )
    loss_fn = ClippedPGLossFn(cfg)
    loss, metrics = loss_fn(
        logp,
        data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(2.0),
    )
    delta = logp.detach() - logq.detach()
    expected = -delta if estimator == "k1" else delta.exp() - 1 - delta
    expected_grad = -torch.ones_like(delta) if estimator == "k1" else delta.exp() - 1
    torch.testing.assert_close(loss, 0.2 * expected.mean())
    loss.backward()
    torch.testing.assert_close(logp.grad, 0.2 * expected_grad / 2)
    assert logq.grad is None
    assert metrics["sampler_kl"] == pytest.approx(expected.mean().item())
    assert loss_fn.metric_normalizations["sampler_kl"] == MetricNormalizer.LOSS_DIVISOR


@pytest.mark.parametrize("estimator", ["k1", "k3"])
@pytest.mark.parametrize("coefficient", [0.0, 0.01])
@pytest.mark.parametrize(
    "advantage_values", [[0.0, 0.0, 0.0], [1.5, 1.5, 1.5], [1.0, -1.0, 0.0]]
)
def test_centered_reinforce_expected_gradient(
    estimator: str, coefficient: float, advantage_values: list[float]
) -> None:
    """Enumerate q exactly: retain covariance signal and add beta*(p-q)."""
    logits = torch.tensor([0.5, -0.3, 0.1], requires_grad=True)
    logp = logits.log_softmax(-1)
    q = torch.tensor([0.5, 0.25, 0.25])
    advantages = torch.tensor(advantage_values)
    data = _data(
        q.log()[:, None],
        advantages=advantages[:, None],
        token_mask=torch.ones(3, 1),
        sample_mask=q,
    )
    data["sampler_topk_logprobs"] = q.log().expand(3, 2, 3)
    cfg = ClippedPGLossConfig(
        disable_ppo_ratio=True,
        score_centering=True,
        reference_policy_kl_penalty=0,
        sampler_kl_coeff=coefficient,
        sampler_kl_estimator=estimator,
        metrics_level="minimal",
    )
    loss, _ = ClippedPGLossFn(cfg)(
        logp[:, None],
        data,
        policy_logprobs_at_sampler_topk=logp.expand(3, 1, 3),
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(1.0),
    )
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits)[0],
        -q * (advantages - (q * advantages).sum())
        + coefficient * (logp.detach().exp() - q),
        atol=2e-7,
        rtol=1e-5,
    )


@pytest.mark.parametrize("estimator", ["k1", "k3"])
@pytest.mark.parametrize("normalization", ["global_token_mean", "sequence_mean"])
def test_sampler_kl_masks_and_microbatch_reduction(
    estimator: str, normalization: str
) -> None:
    logp = torch.tensor(
        [
            [-1.0, -2.0, -3.0],
            [-0.5, float("nan"), -float("inf")],
            [float("nan"), float("inf"), -float("inf")],
        ],
        requires_grad=True,
    )
    logq = torch.tensor(
        [
            [-1.5, -1.0, -2.0],
            [-1.0, -float("inf"), -float("inf")],
            [float("nan"), float("inf"), -float("inf")],
        ]
    )
    tokens = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    samples = torch.tensor([1.0, 0.5, 0.0])
    advantages = torch.tensor([[0.0, -1.0, 2.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    data = _data(logq, advantages=advantages, token_mask=tokens, sample_mask=samples)
    cfg = ClippedPGLossConfig(
        disable_ppo_ratio=True,
        reference_policy_kl_penalty=0,
        sampler_kl_coeff=0.2,
        sampler_kl_estimator=estimator,
        normalization=normalization,
        metrics_level="minimal",
    )
    loss_fn = ClippedPGLossFn(cfg)
    counts = dict(
        global_valid_toks=torch.tensor(3.5), global_valid_seqs=torch.tensor(1.5)
    )
    full_loss, full_metrics = loss_fn(logp, data, **counts)
    full_grad = torch.autograd.grad(full_loss, logp, retain_graph=True)[0]
    split_losses, split_metrics = [], []
    for row in range(3):
        chunk = BatchedDataDict(
            {key: value[row : row + 1] for key, value in data.items()}
        )
        chunk_loss, chunk_metrics = loss_fn(logp[row : row + 1], chunk, **counts)
        split_losses.append(chunk_loss)
        split_metrics.append(chunk_metrics["sampler_kl"])
    split_loss = torch.stack(split_losses).sum()
    torch.testing.assert_close(split_loss, full_loss)
    torch.testing.assert_close(torch.autograd.grad(split_loss, logp)[0], full_grad)
    assert sum(split_metrics) == pytest.approx(full_metrics["sampler_kl"])
    assert torch.isfinite(full_grad).all()
    assert (full_grad[~(tokens * samples[:, None]).bool()] == 0).all()

    delta = torch.where((tokens * samples[:, None]).bool(), logp.detach(), 0.0)
    delta -= torch.where((tokens * samples[:, None]).bool(), logq, 0.0)
    kl = -delta if estimator == "k1" else delta.exp() - 1 - delta
    if normalization == "global_token_mean":
        expected_kl = (kl * tokens * samples[:, None]).sum() / 3.5
    else:
        expected_kl = ((kl * tokens).sum(-1) / tokens.sum(-1) * samples).sum() / 1.5
    assert full_metrics["sampler_kl"] == pytest.approx(expected_kl.item())


@pytest.mark.parametrize("estimator", ["k1", "k3"])
def test_sampler_kl_is_independent_of_actor_rejection(estimator: str) -> None:
    logp = torch.tensor([[-1.0]], requires_grad=True)
    data = _data(
        torch.tensor([[-4.0]]),
        advantages=torch.ones(1, 1),
        token_mask=torch.ones(1, 1),
        sample_mask=torch.ones(1),
    )
    cfg = ClippedPGLossConfig(
        disable_ppo_ratio=True,
        reference_policy_kl_penalty=0,
        sampler_kl_coeff=0.2,
        sampler_kl_estimator=estimator,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="icepop",
        truncated_importance_sampling_ratio_min=0.5,
        truncated_importance_sampling_ratio=2.0,
        metrics_level="minimal",
    )
    loss, _ = ClippedPGLossFn(cfg)(
        logp,
        data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(1.0),
    )
    expected_grad = (
        -0.2 if estimator == "k1" else 0.2 * (torch.exp(torch.tensor(3.0)) - 1)
    )
    torch.testing.assert_close(
        torch.autograd.grad(loss, logp)[0], torch.full_like(logp, expected_grad)
    )


def test_sampler_kl_rejects_full_distillation() -> None:
    with pytest.raises(ValueError, match="sampler_kl_coeff"):
        ClippedPGLossFn(
            ClippedPGLossConfig(disable_ppo_ratio=True, sampler_kl_coeff=0.01),
            opd_full=SimpleNamespace(enabled=True),
        )


def test_disabled_sampler_kl_preserves_reinforce_loss() -> None:
    logp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    advantages = torch.tensor([[2.0, -0.5]])
    data = _data(
        torch.full_like(logp, -3.0),
        advantages=advantages,
        token_mask=torch.ones_like(logp),
        sample_mask=torch.ones(1),
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            disable_ppo_ratio=True,
            reference_policy_kl_penalty=0,
            metrics_level="minimal",
        )
    )
    loss, metrics = loss_fn(
        logp,
        data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(2.0),
    )
    torch.testing.assert_close(loss, -(advantages * logp).mean())
    torch.testing.assert_close(torch.autograd.grad(loss, logp)[0], -advantages / 2)
    assert "sampler_kl" not in metrics
    assert "sampler_kl" not in loss_fn.metric_normalizations
