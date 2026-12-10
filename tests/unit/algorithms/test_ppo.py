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

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

import nemo_rl.algorithms.ppo as ppo_mod
from nemo_rl.algorithms.advantage_estimator import (
    GAEConfig,
    GeneralizedAdvantageEstimator,
    RawRewardAdvantageEstimator,
)
from nemo_rl.algorithms.loss.loss_functions import (
    ClippedPGLossConfig,
    MseValueLossConfig,
    MseValueLossFn,
)
from nemo_rl.algorithms.metric_utils import TOTAL_FLOPS_KEY
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.reward_functions import RewardShapingConfig
from nemo_rl.data import DataConfig
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.models.generation.interfaces import SamplerReplayConfig
from nemo_rl.utils.checkpoint import CheckpointingConfig, CheckpointManager
from nemo_rl.utils.logger import LoggerConfig


def _make_loss_config(
    kl_penalty: float = 0.0,
    kl_type: str = "k1",
    use_kl_in_reward: bool = False,
) -> ClippedPGLossConfig:
    """Construct a minimal ClippedPGLossConfig for advantage-estimator tests.

    The estimator only reads ``use_kl_in_reward``, ``reference_policy_kl_penalty``
    and ``reference_policy_kl_type``; other fields fall back to model defaults.
    """
    return ClippedPGLossConfig(
        reference_policy_kl_penalty=kl_penalty,
        reference_policy_kl_type=kl_type,
        use_kl_in_reward=use_kl_in_reward,
    )


# ============================================================================
# Tests for GeneralizedAdvantageEstimator
# ============================================================================


def test_gae_basic_computation():
    """Test basic GAE computation with known values.

    With gamma=1.0 and lambda=1.0, GAE reduces to Monte Carlo returns
    minus values, so advantages = cumulative_rewards_from_t - V(s_t).
    """
    estimator_config = GAEConfig(gae_lambda=1.0, normalize_advantages=False)
    loss_config = _make_loss_config(kl_penalty=0.0)
    estimator = GeneralizedAdvantageEstimator(estimator_config, loss_config)

    # 1 sample, 4 tokens, all valid
    rewards = torch.tensor([1.0])
    lengths = torch.tensor([4])
    mask = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    values = torch.tensor([[0.5, 0.5, 0.5, 0.5]])

    advantages, returns = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0]]),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
    )

    assert advantages.shape == (1, 4)
    assert returns.shape == (1, 4)
    # returns = advantages + values
    torch.testing.assert_close(returns, advantages + values)


def test_gae_gamma_lambda_zero():
    """Test GAE with lambda=0 (pure TD).

    With lambda=0: A_t = delta_t = r_t + gamma * V(s_{t+1}) - V(s_t).
    Only immediate TD error, no bootstrapping.
    """
    estimator_config = GAEConfig(gae_lambda=0.0, normalize_advantages=False)
    loss_config = _make_loss_config(kl_penalty=0.0)
    estimator = GeneralizedAdvantageEstimator(estimator_config, loss_config)

    rewards = torch.tensor([5.0])
    lengths = torch.tensor([3])
    mask = torch.tensor([[1.0, 1.0, 1.0]])
    values = torch.tensor([[1.0, 2.0, 3.0]])

    advantages, returns = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0]]),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
    )

    # Token-level rewards: [0, 0, 5.0] (terminal reward at last token)
    # delta_0 = 0 + 1.0 * 2.0 - 1.0 = 1.0
    # delta_1 = 0 + 1.0 * 3.0 - 2.0 = 1.0
    # delta_2 = 5.0 + 1.0 * 0.0 - 3.0 = 2.0  (next_values=0 at end)
    expected_advantages = torch.tensor([[1.0, 1.0, 2.0]])
    torch.testing.assert_close(advantages, expected_advantages)


def test_gae_shape_and_masking():
    """Test that GAE correctly handles masked (padding) positions."""
    estimator_config = GAEConfig(normalize_advantages=False)
    loss_config = _make_loss_config(kl_penalty=0.0)
    estimator = GeneralizedAdvantageEstimator(estimator_config, loss_config)

    batch_size = 3
    seq_len = 5
    rewards = torch.tensor([1.0, 2.0, 3.0])
    lengths = torch.tensor([5, 5, 5])
    mask = torch.ones(batch_size, seq_len)
    mask[1, 3:] = 0  # second sample has only 3 valid tokens
    mask[2, 4:] = 0  # third sample has only 4 valid tokens
    values = torch.randn(batch_size, seq_len)

    advantages, returns = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0], [1], [2]]),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
    )

    assert advantages.shape == (batch_size, seq_len)
    assert returns.shape == (batch_size, seq_len)

    # Masked positions should have zero advantages
    assert advantages[1, 3:].abs().sum() == 0
    assert advantages[2, 4:].abs().sum() == 0


def test_gae_normalize_advantages():
    """Test that advantage normalization produces zero mean and unit variance."""
    estimator_config = GAEConfig(normalize_advantages=True)
    loss_config = _make_loss_config(kl_penalty=0.0)
    estimator = GeneralizedAdvantageEstimator(estimator_config, loss_config)

    batch_size = 8
    seq_len = 10
    rewards = torch.randn(batch_size) * 5
    lengths = torch.full((batch_size,), seq_len)
    mask = torch.ones(batch_size, seq_len)
    values = torch.randn(batch_size, seq_len)

    advantages, _ = estimator.compute_advantage(
        prompt_ids=torch.arange(batch_size).unsqueeze(-1),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
    )

    # After whitening, mean should be ~0 and std ~1 across valid tokens
    valid_advs = advantages[mask.bool()]
    assert torch.abs(valid_advs.mean()) < 0.1
    assert torch.abs(valid_advs.std() - 1.0) < 0.2


def test_gae_kl_penalty_in_rewards():
    """Test KL penalty injection into token-level rewards (gated + applied)."""
    estimator_config = GAEConfig(gae_lambda=1.0, normalize_advantages=False)
    loss_config = _make_loss_config(kl_penalty=0.1, kl_type="k1", use_kl_in_reward=True)
    estimator = GeneralizedAdvantageEstimator(estimator_config, loss_config)

    rewards = torch.tensor([1.0])
    lengths = torch.tensor([3])
    mask = torch.tensor([[1.0, 1.0, 1.0]])
    values = torch.zeros(1, 3)
    logprobs = torch.tensor([[-1.0, -2.0, -1.5]])
    reference_logprobs_same = torch.tensor([[-1.0, -2.0, -1.5]])

    # Case 1: logprobs == reference_logprobs → KL=0, advantages should match
    # the no-reference (no-KL) call.
    adv_kl_zero, _ = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0]]),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
        logprobs_policy=logprobs,
        logprobs_reference=reference_logprobs_same,
    )
    adv_no_kl, _ = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0]]),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
    )
    torch.testing.assert_close(adv_kl_zero, adv_no_kl)

    # Case 2: divergent reference_logprobs → KL>0, advantages should differ
    # from the no-KL baseline (the KL penalty subtracts from token rewards).
    reference_logprobs_divergent = torch.tensor([[-3.0, -4.0, -3.5]])
    adv_kl_positive, _ = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0]]),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
        logprobs_policy=logprobs,
        logprobs_reference=reference_logprobs_divergent,
    )
    assert not torch.allclose(adv_kl_positive, adv_no_kl), (
        "Non-zero KL should change advantages relative to the no-KL baseline"
    )

    # Case 3: use_kl_in_reward=False gate → even with divergent reference
    # logprobs, KL must not be applied; advantages should match the no-KL case.
    loss_config_gated_off = _make_loss_config(
        kl_penalty=0.1, kl_type="k1", use_kl_in_reward=False
    )
    estimator_gated_off = GeneralizedAdvantageEstimator(
        estimator_config, loss_config_gated_off
    )
    adv_gate_off, _ = estimator_gated_off.compute_advantage(
        prompt_ids=torch.tensor([[0]]),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
        logprobs_policy=logprobs,
        logprobs_reference=reference_logprobs_divergent,
    )
    torch.testing.assert_close(adv_gate_off, adv_no_kl)


def test_gae_vapo_decoupled_lambda():
    """Test VAPO decoupled GAE: separate lambda for value vs policy."""
    base_config = GAEConfig(
        gae_lambda_value=1.0, gae_lambda_policy=0.5, normalize_advantages=False
    )
    loss_config = _make_loss_config(kl_penalty=0.0)
    estimator = GeneralizedAdvantageEstimator(base_config, loss_config)

    rewards = torch.tensor([1.0, 2.0])
    lengths = torch.tensor([4, 4])
    mask = torch.ones(2, 4)
    values = torch.randn(2, 4)

    advantages, returns = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0], [1]]),
        rewards=rewards,
        mask=mask,
        lengths=lengths,
        values=values,
    )

    # Verify shapes are correct
    assert advantages.shape == (2, 4)
    assert returns.shape == (2, 4)

    # With different lambdas, returns should NOT equal advantages + values
    # because they are computed with different lambda values
    adv_plus_val = advantages + values
    assert not torch.allclose(returns, adv_plus_val, atol=1e-5)


def test_gae_equal_explicit_lambdas_compute_once():
    """Explicit equal policy and value lambdas reuse a single GAE pass."""
    config = GAEConfig(
        gae_lambda_value=1.0,
        gae_lambda_policy=1.0,
        normalize_advantages=False,
    )
    estimator = GeneralizedAdvantageEstimator(config, _make_loss_config(kl_penalty=0.0))
    mask = torch.ones(2, 4)
    values = torch.randn(2, 4)

    with patch.object(
        estimator, "_compute_gae", wraps=estimator._compute_gae
    ) as compute_gae:
        advantages, returns = estimator.compute_advantage(
            prompt_ids=torch.tensor([[0], [1]]),
            rewards=torch.tensor([1.0, 2.0]),
            mask=mask,
            values=values,
        )

    assert compute_gae.call_count == 1
    assert compute_gae.call_args.kwargs["gae_lambda"] == 1.0
    torch.testing.assert_close(returns, advantages + values)


def test_gae_streaming_chunks_match_full_batch_with_nano_config():
    config = GAEConfig(
        gae_lambda=1.0,
        gae_gamma=1.0,
        gae_lambda_value=1.0,
        gae_lambda_policy=1.0,
        length_adaptive_alpha=0.0,
        normalize_advantages=False,
    )
    estimator = GeneralizedAdvantageEstimator(config, _make_loss_config())
    prompt_ids = torch.arange(5).unsqueeze(-1)
    rewards = torch.tensor([1.0, -0.5, 0.25, 2.0, -1.0])
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0],
            [1, 0, 1, 1, 0],
            [1, 1, 0, 1, 1],
            [1, 1, 1, 1, 0],
        ],
        dtype=torch.float32,
    )
    values = torch.tensor(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.2, -0.1, 0.4, 0.0, 0.0],
            [0.3, 0.0, 0.1, -0.2, 0.0],
            [-0.1, 0.2, 0.0, 0.3, 0.4],
            [0.5, 0.2, -0.1, 0.3, 0.0],
        ]
    )

    full_advantages, full_returns = estimator.compute_advantage(
        prompt_ids=prompt_ids,
        rewards=rewards,
        mask=mask,
        values=values,
    )
    chunk_results = [
        estimator.compute_advantage(
            prompt_ids=prompt_ids[chunk],
            rewards=rewards[chunk],
            mask=mask[chunk],
            values=values[chunk],
        )
        for chunk in (slice(0, 1), slice(1, 3), slice(3, 5))
    ]

    torch.testing.assert_close(
        torch.cat([advantages for advantages, _ in chunk_results]), full_advantages
    )
    torch.testing.assert_close(
        torch.cat([returns for _, returns in chunk_results]), full_returns
    )


def test_gae_length_adaptive_lambda():
    """Test VAPO length-adaptive lambda: lambda_policy = 1 - 1/(alpha * length)."""
    config = GAEConfig(length_adaptive_alpha=0.05, normalize_advantages=False)
    loss_config = _make_loss_config(kl_penalty=0.0)
    estimator = GeneralizedAdvantageEstimator(config, loss_config)

    # Two samples with different response lengths
    mask = torch.zeros(2, 10)
    mask[0, :3] = 1  # short response (3 tokens)
    mask[1, :8] = 1  # long response (8 tokens)

    resolved = estimator._resolve_lambda_policy(mask)

    # lambda = 1 - 1/(alpha * length)
    # short: 1 - 1/(0.05 * 3) = 1 - 6.667 -> clamp to 0
    # long: 1 - 1/(0.05 * 8) = 1 - 2.5 -> clamp to 0
    assert isinstance(resolved, torch.Tensor)
    assert resolved.shape == (2,)
    # Both should be clamped to 0 since alpha is small
    assert (resolved >= 0).all()
    assert (resolved <= 1).all()


def test_gae_carry_forward_interior_gap():
    """Carry-forward masking with interior (non-trailing) gaps.

    Verifies that a masked position in the middle of a response does not
    corrupt the GAE accumulators: the advantages at the valid tokens must
    match the case where the gap is simply removed from the sequence.
    """
    estimator_config = GAEConfig(gae_gamma=0.99, normalize_advantages=False)
    loss_config = _make_loss_config(kl_penalty=0.0)
    estimator = GeneralizedAdvantageEstimator(estimator_config, loss_config)

    # 4 valid response tokens, with a gap at position 2 (e.g. a non-assistant
    # turn or a separator). The value at the gap is deliberately huge (999)
    # to make any leakage into the accumulators obvious.
    rewards = torch.tensor([1.0])
    mask_with_gap = torch.tensor([[1.0, 1.0, 0.0, 1.0, 1.0]])
    values_with_gap = torch.tensor([[0.1, 0.2, 999.0, 0.4, 0.5]])

    adv_with_gap, _ = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0]]),
        rewards=rewards,
        mask=mask_with_gap,
        values=values_with_gap,
    )

    # Same sequence with the gap collapsed out (4 contiguous valid tokens).
    mask_no_gap = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
    values_no_gap = torch.tensor([[0.1, 0.2, 0.4, 0.5]])
    adv_no_gap, _ = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0]]),
        rewards=rewards,
        mask=mask_no_gap,
        values=values_no_gap,
    )

    # Valid-token advantages must match: the carry-forward must skip over the
    # masked position rather than propagate the 999 placeholder.
    valid_positions = mask_with_gap[0].bool()
    torch.testing.assert_close(adv_with_gap[0][valid_positions], adv_no_gap[0])
    # Masked position itself should be zero (final mask multiply).
    assert adv_with_gap[0, 2].abs() == 0


# ============================================================================
# Tests for RawRewardAdvantageEstimator
# ============================================================================


def test_raw_reward_basic_broadcast_and_masking():
    """RawRewardAdvantageEstimator broadcasts scalar reward across the response.

    Validates the no-value-model path: advantages are the per-sample reward
    expanded to ``mask.shape``, zero at masked-out positions as with GAE.
    ``returns`` is None since there is no value head.
    """
    estimator_config = GAEConfig(name="raw_reward", normalize_advantages=False)
    loss_config = _make_loss_config(kl_penalty=0.0)
    estimator = RawRewardAdvantageEstimator(estimator_config, loss_config)

    rewards = torch.tensor([2.0, -1.0])
    # Sample 0 has 3 valid tokens, sample 1 has 2 valid tokens.
    mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ]
    )

    advantages, returns = estimator.compute_advantage(
        prompt_ids=torch.tensor([[0], [1]]),
        rewards=rewards,
        mask=mask,
    )

    expected = torch.tensor(
        [
            [2.0, 2.0, 2.0, 0.0],
            [-1.0, -1.0, 0.0, 0.0],
        ]
    )
    torch.testing.assert_close(advantages, expected)
    # RawReward has no value model, so there are no returns to compute.
    assert returns is None


# ============================================================================
# Tests for MseValueLossFn
# ============================================================================


def _make_value_loss_data(
    batch_size: int = 2,
    seq_len: int = 4,
    device: str = "cuda",
) -> tuple[torch.Tensor, BatchedDataDict, torch.Tensor, torch.Tensor]:
    """Create test data for MseValueLossFn."""
    values = torch.randn(batch_size, seq_len, device=device, requires_grad=True)
    returns = torch.randn(batch_size, seq_len, device=device)
    old_values = torch.randn(batch_size, seq_len, device=device)
    token_mask = torch.ones(batch_size, seq_len, device=device)
    sample_mask = torch.ones(batch_size, device=device)

    data = BatchedDataDict(
        {
            "token_mask": token_mask,
            "sample_mask": sample_mask,
            "returns": returns,
            "values": old_values,
        }
    )

    global_valid_seqs = sample_mask.sum()
    global_valid_toks = (token_mask * sample_mask.unsqueeze(-1)).sum()

    return values, data, global_valid_seqs, global_valid_toks


def test_mse_value_loss_basic():
    """Test basic MSE value loss without clipping."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    loss_fn = MseValueLossFn(MseValueLossConfig(scale=1.0, cliprange=None))

    values, data, global_valid_seqs, global_valid_toks = _make_value_loss_data()
    loss, metrics = loss_fn(values, data, global_valid_seqs, global_valid_toks)

    assert loss.ndim == 0  # scalar
    assert loss.item() >= 0  # MSE is non-negative
    assert loss.requires_grad


def test_mse_value_loss_with_clipping():
    """Test clipped MSE value loss."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    loss_fn = MseValueLossFn(MseValueLossConfig(scale=1.0, cliprange=0.2))

    values, data, global_valid_seqs, global_valid_toks = _make_value_loss_data()
    loss, metrics = loss_fn(values, data, global_valid_seqs, global_valid_toks)

    assert loss.ndim == 0
    assert loss.item() >= 0

    # Per-token max guarantee: both branches apply the same 0.5*scale prefactor,
    # so clipped loss must be >= unclipped loss because of torch.max. This
    # would fail if someone refactored the clipped branch to drop torch.max.
    loss_fn_unclipped = MseValueLossFn(MseValueLossConfig(scale=1.0, cliprange=None))
    loss_unclipped, _ = loss_fn_unclipped(
        values.detach().requires_grad_(True), data, global_valid_seqs, global_valid_toks
    )
    assert loss.item() >= loss_unclipped.item() - 1e-6


def test_mse_value_loss_scale():
    """Test that the scale parameter correctly scales the loss."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    values, data, global_valid_seqs, global_valid_toks = _make_value_loss_data()

    loss_fn_1x = MseValueLossFn(MseValueLossConfig(scale=1.0, cliprange=None))
    loss_fn_2x = MseValueLossFn(MseValueLossConfig(scale=2.0, cliprange=None))

    loss_1x, _ = loss_fn_1x(values, data, global_valid_seqs, global_valid_toks)
    loss_2x, _ = loss_fn_2x(
        values.detach().requires_grad_(True), data, global_valid_seqs, global_valid_toks
    )

    torch.testing.assert_close(loss_2x, loss_1x * 2.0)


def test_mse_value_loss_masking():
    """Test that masking correctly excludes tokens/samples from the loss."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    batch_size, seq_len = 2, 4

    values = torch.ones(batch_size, seq_len, device=device, requires_grad=True)
    returns = torch.zeros(batch_size, seq_len, device=device)

    # Mask out second sample entirely
    token_mask = torch.ones(batch_size, seq_len, device=device)
    sample_mask = torch.tensor([1.0, 0.0], device=device)

    data = BatchedDataDict(
        {
            "token_mask": token_mask,
            "sample_mask": sample_mask,
            "returns": returns,
            "values": torch.zeros(batch_size, seq_len, device=device),
        }
    )

    global_valid_toks = (token_mask * sample_mask.unsqueeze(-1)).sum()
    global_valid_seqs = sample_mask.sum()

    loss_fn = MseValueLossFn(MseValueLossConfig(scale=1.0, cliprange=None))
    loss, _ = loss_fn(values, data, global_valid_seqs, global_valid_toks)

    # Loss should only consider first sample: MSE(1, 0) = 1.0
    assert loss.item() > 0


def test_mse_value_loss_perfect_prediction():
    """Test that loss is zero when values exactly match returns."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    batch_size, seq_len = 2, 4
    returns = torch.randn(batch_size, seq_len, device=device)
    values = returns.clone().requires_grad_(True)

    data = BatchedDataDict(
        {
            "token_mask": torch.ones(batch_size, seq_len, device=device),
            "sample_mask": torch.ones(batch_size, device=device),
            "returns": returns,
            "values": returns.clone(),
        }
    )

    global_valid_toks = torch.tensor(
        batch_size * seq_len, dtype=torch.float, device=device
    )
    global_valid_seqs = torch.tensor(batch_size, dtype=torch.float, device=device)

    loss_fn = MseValueLossFn(MseValueLossConfig(scale=1.0, cliprange=None))
    loss, _ = loss_fn(values, data, global_valid_seqs, global_valid_toks)

    assert loss.item() < 1e-6


def test_mse_value_loss_metrics():
    """Test that MseValueLossFn returns expected metric keys."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    loss_fn = MseValueLossFn(MseValueLossConfig(scale=0.4, cliprange=0.2))
    values, data, global_valid_seqs, global_valid_toks = _make_value_loss_data()
    _, metrics = loss_fn(values, data, global_valid_seqs, global_valid_toks)

    expected_keys = {
        "returns_mean",
        "values_mean",
        "values_min",
        "values_max",
        "returns_sq_mean",
        "residual_sq_mean",
        "vf_clipfrac",
    }
    assert expected_keys.issubset(set(metrics.keys()))


def test_mse_value_loss_squeeze_trailing_dim():
    """Test that MseValueLossFn handles [B, S, 1] shaped values correctly."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    batch_size, seq_len = 2, 4

    # Values with trailing singleton: [B, S, 1]
    values_3d = torch.randn(batch_size, seq_len, 1, device=device, requires_grad=True)
    returns = torch.randn(batch_size, seq_len, device=device)

    data = BatchedDataDict(
        {
            "token_mask": torch.ones(batch_size, seq_len, device=device),
            "sample_mask": torch.ones(batch_size, device=device),
            "returns": returns,
            "values": torch.randn(batch_size, seq_len, device=device),
        }
    )

    global_valid_toks = torch.tensor(
        batch_size * seq_len, dtype=torch.float, device=device
    )
    global_valid_seqs = torch.tensor(batch_size, dtype=torch.float, device=device)

    loss_fn = MseValueLossFn(MseValueLossConfig(scale=1.0, cliprange=None))
    loss, _ = loss_fn(values_3d, data, global_valid_seqs, global_valid_toks)

    assert loss.ndim == 0
    assert loss.item() >= 0


# ============================================================================
# Tests for _create_advantage_estimator
# ============================================================================


def test_create_advantage_estimator_gae():
    """Test that _create_advantage_estimator creates a GAE estimator."""
    from types import SimpleNamespace

    from nemo_rl.algorithms.ppo import _create_advantage_estimator

    # loss_fn must be a real ClippedPGLossConfig: the estimator reads
    # .use_kl_in_reward / .reference_policy_kl_* off it.
    master_config = SimpleNamespace(
        ppo=PPOConfig(
            adv_estimator=GAEConfig(),
        ),
        loss_fn=_make_loss_config(kl_penalty=0.0),
    )

    estimator = _create_advantage_estimator(master_config)
    assert isinstance(estimator, GeneralizedAdvantageEstimator)


def test_create_advantage_estimator_raw_reward():
    """PPO factory accepts raw_reward (other group-relative estimators are rejected)."""
    from types import SimpleNamespace

    from nemo_rl.algorithms.advantage_estimator import RawRewardAdvantageEstimator
    from nemo_rl.algorithms.ppo import _create_advantage_estimator

    master_config = SimpleNamespace(
        ppo=PPOConfig(
            adv_estimator={"name": "raw_reward", "normalize_advantages": True},
        ),
        loss_fn={"reference_policy_kl_penalty": 0.0},
    )

    estimator = _create_advantage_estimator(master_config)
    assert isinstance(estimator, RawRewardAdvantageEstimator)


def test_ppo_schema_rejects_unsupported_estimator_name():
    """PPO consumes (advantages, returns), which only GAE/raw_reward return.

    The schema is the real gate, so a group-relative name fails at config load
    rather than at the factory.
    """
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PPOConfig(adv_estimator={"name": "grpo"})


def test_ppo_config_accepts_more_critic_epochs():
    config = PPOConfig(ppo_epochs=1, critic_ppo_epochs=3)

    assert config.critic_ppo_epochs == 3


def test_ppo_config_accepts_independent_actor_and_critic_epoch_counts():
    config = PPOConfig(ppo_epochs=3, critic_ppo_epochs=1)

    assert config.ppo_epochs == 3
    assert config.critic_ppo_epochs == 1


def test_ppo_config_rejects_zero_ppo_epochs():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="ppo_epochs must be at least 1"):
        PPOConfig(ppo_epochs=0)


def test_ppo_config_rejects_zero_critic_ppo_epochs():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="critic_ppo_epochs must be at least 1"):
        PPOConfig(critic_ppo_epochs=0)


def test_create_advantage_estimator_rejects_unsupported_name():
    """The factory still guards names that skipped schema validation.

    model_construct bypasses the Literal, so this branch is reachable and is
    what turns a bad name into a message instead of an UnboundLocalError.
    """
    from types import SimpleNamespace

    from nemo_rl.algorithms.ppo import _create_advantage_estimator

    master_config = SimpleNamespace(
        ppo=PPOConfig.model_construct(
            adv_estimator=GAEConfig.model_construct(name="grpo")
        ),
        loss_fn={"reference_policy_kl_penalty": 0.0},
    )

    with pytest.raises(ValueError, match="only supports 'gae' or 'raw_reward'"):
        _create_advantage_estimator(master_config)


def test_create_advantage_estimator_uses_ppo_config_default():
    """The PPO schema provides the centralized default estimator config."""
    from types import SimpleNamespace

    from nemo_rl.algorithms.ppo import _create_advantage_estimator

    master_config = SimpleNamespace(ppo=PPOConfig(), loss_fn=_make_loss_config())

    assert isinstance(
        _create_advantage_estimator(master_config), GeneralizedAdvantageEstimator
    )


def _make_ppo_loop_batch(
    truncated_samples: tuple[bool, bool] = (False, False),
    *,
    prompt_history: bool = False,
) -> BatchedDataDict:
    batch = BatchedDataDict(
        {
            "message_log": [
                [
                    {
                        "role": "user",
                        "content": "prompt-0",
                        "token_ids": torch.tensor([1]),
                    },
                    {
                        "role": "assistant",
                        "content": "answer-0",
                        "token_ids": torch.tensor([2, 3]),
                        "generation_logprobs": torch.zeros(2),
                    },
                ],
                [
                    {
                        "role": "user",
                        "content": "prompt-1",
                        "token_ids": torch.tensor([1]),
                    },
                    {
                        "role": "assistant",
                        "content": "answer-1",
                        "token_ids": torch.tensor([4, 5]),
                        "generation_logprobs": torch.full((2,), 0.6931472),
                    },
                ],
            ],
            "total_reward": torch.tensor([0.0, 1.0]),
            "loss_multiplier": torch.ones(2),
            "truncated": torch.tensor(truncated_samples, dtype=torch.bool),
            "length": torch.ones(2, dtype=torch.int32),
        }
    )

    if prompt_history:
        for message_log in batch["message_log"]:
            message_log[1:1] = [
                {
                    "role": "assistant",
                    "content": "history",
                    "token_ids": torch.tensor([6, 7]),
                },
                {
                    "role": "user",
                    "content": "follow-up",
                    "token_ids": torch.tensor([8]),
                },
            ]
            message_log.extend(
                [
                    {
                        "role": "tool",
                        "content": "result",
                        "token_ids": torch.tensor([9]),
                    },
                    {
                        "role": "assistant",
                        "content": "final",
                        "token_ids": torch.tensor([10]),
                        "generation_logprobs": torch.tensor([0.0]),
                    },
                ]
            )
        batch["length"] = torch.full((2,), 4, dtype=torch.int32)
    return batch


def _run_mock_ppo_train(
    monkeypatch,
    *,
    async_mode: bool = False,
    checkpoint_path: str | None = None,
    max_num_steps: int,
    ppo_epochs: int,
    seq_logprob_error_threshold: float | None,
    critic_ppo_epochs: int | None = None,
    policy_training_start_step: int = 0,
    warmup_generation_lead_steps: int | None = None,
    overlong_filtering: bool = False,
    truncated_samples: tuple[bool, bool] = (False, False),
    prompt_history: bool = False,
    train_result_extras: dict[str, Any] | None = None,
):
    """Run the real PPO loop with deterministic in-process collaborators."""
    from nemo_rl.algorithms import ppo as ppo_mod

    events: list[str] = []
    sequence_length = 8 if prompt_history else 3

    class DummyAdvantageEstimator:
        def __init__(self):
            self.masks = []

        def compute_advantage(self, **kwargs):
            mask = kwargs["mask"].clone()
            self.masks.append(mask)
            return mask.clone(), mask.clone()

    class DummyTimer:
        def __init__(self, *_args, **_kwargs):
            self._timers = {}

        def time(self, *_args, **_kwargs):
            return nullcontext()

        def start(self, *_args, **_kwargs):
            pass

        def stop(self, *_args, **_kwargs):
            pass

        def get_timing_metrics(self, **_kwargs):
            return {"total_step_time": 1.0}

        def reduce(self, *_args, **_kwargs):
            return 0.0

        def reset(self):
            pass

    class DummyTimeoutChecker:
        def __init__(self, *_args, **_kwargs):
            pass

        def start_iterations(self):
            pass

        def mark_iteration(self):
            pass

        def check_save(self):
            return False

    class DummyMemoryTracker:
        def snapshot_start_of_stage(self, *_args, **_kwargs):
            pass

    class DummyLoader:
        def __init__(self, batches):
            self.batches = batches

        def __iter__(self):
            return iter(self.batches)

        def __len__(self):
            return len(self.batches)

    train_result = {
        "loss": torch.tensor([0.1]),
        "grad_norm": torch.tensor([1.0]),
        "all_mb_metrics": {},
    }
    value_result = {
        "loss": torch.tensor([0.2]),
        "grad_norm": torch.tensor([2.0]),
        "all_mb_metrics": {},
    }

    policy = MagicMock()
    policy.prepare_for_lp_inference.side_effect = lambda: events.append("policy_lp")
    policy.offload_to_cpu.side_effect = lambda: events.append("policy_offload")
    policy.prepare_for_training.side_effect = lambda: events.append("policy_train_prep")
    # A fresh dict per call, as Policy.train returns: the loop may update the
    # result it kept, and a shared dict would carry that into the next epoch.
    policy.train.side_effect = lambda *_args, **_kwargs: (
        events.append("policy_train") or {**train_result, **(train_result_extras or {})}
    )
    policy.get_logprobs.return_value = {"logprobs": torch.zeros(2, sequence_length)}
    policy.get_reference_policy_logprobs.return_value = {
        "reference_logprobs": torch.zeros(2, sequence_length)
    }

    value_model = MagicMock()
    value_model.prepare_for_inference.side_effect = lambda: events.append(
        "value_inference_prep"
    )
    value_model.finish_inference.side_effect = lambda: events.append(
        "value_inference_finish"
    )
    value_model.finish_training.side_effect = lambda: events.append("value_finish")
    value_model.prepare_for_training.side_effect = lambda: events.append(
        "value_train_prep"
    )
    value_model.get_values.return_value = {"values": torch.zeros(2, sequence_length, 1)}
    value_model.train.side_effect = lambda *_args, **_kwargs: (
        events.append("value_train") or value_result
    )

    policy_generation = MagicMock()
    policy_generation.requires_kv_scale_sync = False
    policy_generation.prepare_for_generation.side_effect = lambda: events.append(
        "generation_prepare"
    )
    policy_generation.get_logger_metrics.return_value = {}
    policy_generation.get_step_metrics.return_value = {}

    def fake_rollout(*_args, input_batch, **_kwargs):
        events.append("rollout")
        return input_batch, {"mean_gen_tokens_per_sample": 2.0}

    refit = MagicMock(side_effect=lambda *_args, **_kwargs: events.append("refit"))
    advantage_estimator = DummyAdvantageEstimator()

    monkeypatch.setattr(ppo_mod, "Timer", DummyTimer)
    monkeypatch.setattr(ppo_mod, "TimeoutChecker", DummyTimeoutChecker)
    monkeypatch.setattr(ppo_mod, "MemoryTracker", DummyMemoryTracker)
    monkeypatch.setattr(ppo_mod, "maybe_gpu_profile_step", lambda *_args: None)
    perf_train_results: list[dict[str, Any]] = []

    def capture_performance_metrics(train_results, *_args, **_kwargs):
        perf_train_results.append(train_results)
        return {}

    monkeypatch.setattr(
        ppo_mod, "print_performance_metrics", capture_performance_metrics
    )
    monkeypatch.setattr(
        ppo_mod, "print_efficiency_summary", lambda *_args, **_kwargs: {}
    )
    monkeypatch.setattr(ppo_mod, "scale_rewards", lambda batch, _config: batch)
    monkeypatch.setattr(ppo_mod, "should_use_nemo_gym", lambda _config: False)
    monkeypatch.setattr(ppo_mod, "should_use_async_rollouts", lambda _config: False)
    monkeypatch.setattr(ppo_mod, "run_multi_turn_rollout", fake_rollout)
    monkeypatch.setattr(ppo_mod, "refit_policy_generation", refit)
    monkeypatch.setattr(
        ppo_mod,
        "extract_initial_prompt_messages",
        lambda message_logs, _lengths: message_logs,
    )
    monkeypatch.setattr(
        ppo_mod,
        "_create_advantage_estimator",
        lambda _config: advantage_estimator,
    )

    master_config = SimpleNamespace(
        ppo=PPOConfig(
            async_ppo={
                "enabled": async_mode,
                "warmup_generation_lead_steps": warmup_generation_lead_steps,
            },
            max_num_steps=max_num_steps,
            max_num_epochs=-1 if async_mode else 1,
            max_rollout_turns=1,
            num_prompts_per_step=2,
            num_generations_per_prompt=1,
            overlong_filtering=overlong_filtering,
            policy_training_start_step=policy_training_start_step,
            ppo_epochs=ppo_epochs,
            critic_ppo_epochs=(
                ppo_epochs if critic_ppo_epochs is None else critic_ppo_epochs
            ),
            reward_scaling={"enabled": False},
            reward_shaping=RewardShapingConfig(enabled=False),
            seq_logprob_error_threshold=seq_logprob_error_threshold,
            val_at_start=False,
            val_at_end=False,
            val_period=0,
        ),
        policy={
            "generation": {
                "backend": "vllm",
                "top_k": None,
                "top_p": 1.0,
                "colocated": {"enabled": False},
                "vllm_cfg": {"async_engine": False},
            },
            "max_total_sequence_length": sequence_length,
            "make_sequence_length_divisible_by": 1,
        },
        loss_fn=_make_loss_config(),
        checkpointing=CheckpointingConfig.model_construct(
            enabled=checkpoint_path is not None,
            checkpoint_must_save_by=None,
            save_period=100,
            metric_name=None,
        ),
        cluster=ClusterConfig(num_nodes=1, gpus_per_node=2),
    )

    logger = MagicMock()
    checkpointer = MagicMock()
    checkpointer.save_optimizer = False
    checkpointer.get_latest_checkpoint_path.return_value = checkpoint_path
    checkpointer.init_tmp_checkpoint.return_value = checkpoint_path
    dataloader = DummyLoader(
        [
            _make_ppo_loop_batch(truncated_samples, prompt_history=prompt_history)
            for _ in range(max_num_steps)
        ]
    )
    tokenizer = SimpleNamespace(pad_token_id=0)
    replay_actor = None

    if async_mode:
        from nemo_rl.algorithms import async_utils

        master_config.policy["generation"]["vllm_cfg"]["async_engine"] = True
        master_config.loss_fn.use_importance_sampling_correction = True

        replay_actor = MagicMock()
        replay_actor.has_complete_batch.remote.return_value = True
        replay_actor.sample.remote.return_value = {
            "trajectories": [
                {
                    "batch": _make_ppo_loop_batch(
                        truncated_samples, prompt_history=prompt_history
                    ).slice(i, i + 1),
                    "rollout_metrics": {},
                }
                for i in range(2)
            ],
            "avg_trajectory_age": 0.0,
        }
        replay_actor.size.remote.return_value = 2
        replay_actor.save_to_path.remote.return_value = 2

        collector_actor = MagicMock()
        collector_actor.check_health.remote.return_value = None
        collector_actor.get_status.remote.return_value = {
            "errored": False,
            "running": True,
            "inflight_workers": 0,
            "data_exhausted": False,
        }
        collector_actor.get_efficiency_metrics.remote.return_value = {}
        collector_actor.get_dataloader_state.remote.return_value = {}

        replay_type = MagicMock()
        replay_type.options.return_value.remote.return_value = replay_actor
        collector_type = MagicMock()
        collector_type.options.return_value.remote.return_value = collector_actor
        monkeypatch.setattr(async_utils, "ReplayBuffer", replay_type)
        monkeypatch.setattr(async_utils, "AsyncTrajectoryCollector", collector_type)
        monkeypatch.setattr(ppo_mod, "make_actor_runtime_env", lambda _actor: {})
        monkeypatch.setattr(ppo_mod.ray, "get", lambda value, **_kwargs: value)
        monkeypatch.setattr(ppo_mod.ray, "kill", lambda _actor: None)

        ppo_mod.async_ppo_train(
            policy,
            policy_generation,
            value_model,
            dataloader,
            None,
            tokenizer,
            MagicMock(),
            MagicMock(),
            {},
            None,
            logger,
            checkpointer,
            ppo_mod._default_ppo_save_state(),
            master_config,
        )
    else:
        ppo_mod.ppo_train(
            policy,
            policy_generation,
            value_model,
            dataloader,
            None,
            tokenizer,
            MagicMock(),
            MagicMock(),
            {},
            None,
            logger,
            checkpointer,
            ppo_mod._default_ppo_save_state(),
            master_config,
        )

    return SimpleNamespace(
        policy=policy,
        policy_generation=policy_generation,
        value_model=value_model,
        logger=logger,
        checkpointer=checkpointer,
        advantage_estimator=advantage_estimator,
        refit=refit,
        replay_actor=replay_actor,
        events=events,
        perf_train_results=perf_train_results,
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_ppo_train_excludes_prompt_history_from_loss_masks(
    monkeypatch: pytest.MonkeyPatch, async_mode: bool
) -> None:
    """Both real PPO loops mask history while training every generated turn."""
    harness = _run_mock_ppo_train(
        monkeypatch,
        async_mode=async_mode,
        max_num_steps=1,
        ppo_epochs=1,
        seq_logprob_error_threshold=None,
        prompt_history=True,
    )
    expected = torch.tensor([[0, 0, 0, 0, 1, 1, 0, 1]]).repeat(2, 1)
    for model in (harness.policy, harness.value_model):
        train_data = model.train.call_args.args[0]
        torch.testing.assert_close(train_data["token_mask"], expected)
        torch.testing.assert_close(
            train_data["generation_logprobs"][:, :4], torch.zeros(2, 4)
        )
    torch.testing.assert_close(harness.advantage_estimator.masks[0], expected.float())


def test_ppo_dynamic_sampling_uses_whole_prompt_triviality():
    """PPO must keep a mixed prompt intact even when one rollout has zero LOO std."""
    from nemo_rl.algorithms import ppo as ppo_mod
    from nemo_rl.algorithms.utils import (
        calculate_baseline_and_std_per_prompt,
        calculate_trivial_reward_distributions,
    )

    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    prompt_ids = torch.tensor([[0]] * 4 + [[1]] * 4)
    repeated_batch = BatchedDataDict(
        {
            "message_log": [
                [{"role": "user", "content": f"prompt-{i // 4}"}] for i in range(8)
            ],
            "total_reward": rewards,
        }
    )
    baseline, std, loo_is_trivial = calculate_baseline_and_std_per_prompt(
        prompt_ids,
        rewards,
        torch.ones_like(rewards),
        leave_one_out_baseline=True,
    )
    prompt_is_trivial = calculate_trivial_reward_distributions(
        prompt_ids, rewards, torch.ones_like(rewards)
    )

    assert loo_is_trivial.tolist()[:4] == [True, False, False, False]
    assert prompt_is_trivial.tolist() == [False] * 4 + [True] * 4

    timer = MagicMock()
    timer.time.return_value = nullcontext()
    master_config = SimpleNamespace(
        ppo=SimpleNamespace(
            use_dynamic_sampling=True,
            num_prompts_per_step=1,
            num_generations_per_prompt=4,
            dynamic_sampling_max_gen_batches=2,
        )
    )
    result, is_batch_complete, _, _ = ppo_mod.dynamic_sampling(
        repeated_batch,
        std,
        baseline,
        dynamic_sampling_num_gen_batches=1,
        master_config=master_config,
        timer=timer,
        is_trivial_prompt_distribution=prompt_is_trivial,
    )

    assert is_batch_complete is True
    assert result.size == 4
    torch.testing.assert_close(result["filtered_reward"], rewards[:4])


@pytest.mark.parametrize("async_mode", [False, True])
def test_ppo_train_sums_the_flop_count_over_actor_epochs(monkeypatch, async_mode):
    """policy_training spans every epoch, so the FLOP count has to as well."""
    harness = _run_mock_ppo_train(
        monkeypatch,
        async_mode=async_mode,
        max_num_steps=1,
        ppo_epochs=2,
        seq_logprob_error_threshold=None,
        train_result_extras={
            TOTAL_FLOPS_KEY: 8e12,
            "train_elapsed_seconds": 1.5,
            "num_ranks": 4,
        },
    )

    assert harness.policy.train.call_count == 2
    reported = harness.perf_train_results[-1]
    # Two epochs of 8e12 FLOP over 1.5 s each. Keeping the last epoch alone
    # would report 8e12 against a denominator that covers both.
    assert reported[TOTAL_FLOPS_KEY] == pytest.approx(16e12)
    assert reported["train_elapsed_seconds"] == pytest.approx(3.0)


def test_ppo_train_noncolocated_refit_offload_lifecycle(monkeypatch):
    harness = _run_mock_ppo_train(
        monkeypatch,
        max_num_steps=2,
        ppo_epochs=2,
        seq_logprob_error_threshold=None,
    )

    assert harness.refit.call_count == 2
    assert harness.policy.train.call_count == 4
    assert harness.value_model.train.call_count == 4
    assert harness.value_model.prepare_for_training.call_count == 2
    assert harness.policy.prepare_for_training.call_count == 2
    # One offload after each rollout step; there is no longer an extra policy
    # offload between PPO epochs.
    assert harness.policy.offload_to_cpu.call_count == 2
    harness.policy_generation.prepare_for_generation.assert_not_called()
    assert harness.policy_generation.finish_generation.call_count == 2

    for call in harness.refit.call_args_list:
        assert call.args[0] is harness.policy
        assert call.args[1] is harness.policy_generation
        assert call.args[2] is False

    refit_indices = [
        index for index, event in enumerate(harness.events) if event == "refit"
    ]
    for index in refit_indices:
        assert harness.events[index - 2 : index + 3] == [
            "value_finish",
            "policy_lp",
            "refit",
            "policy_offload",
            "rollout",
        ]


@pytest.mark.parametrize("async_mode", [False, True])
def test_ppo_train_runs_extra_critic_epochs_without_extra_actor_updates(
    monkeypatch, async_mode
):
    harness = _run_mock_ppo_train(
        monkeypatch,
        async_mode=async_mode,
        max_num_steps=1,
        ppo_epochs=2,
        critic_ppo_epochs=3,
        seq_logprob_error_threshold=None,
    )

    assert harness.value_model.train.call_count == 3
    assert harness.policy.train.call_count == 2
    assert harness.value_model.prepare_for_training.call_count == 1
    assert harness.policy.prepare_for_training.call_count == 1
    value_phase = harness.events[
        harness.events.index("value_train_prep") : harness.events.index(
            "policy_train_prep"
        )
    ]
    assert value_phase == [
        "value_train_prep",
        "value_train",
        "value_train",
        "value_train",
        "value_finish",
    ]
    policy_prep_index = harness.events.index("policy_train_prep")
    policy_train_indices = [
        index for index, event in enumerate(harness.events) if event == "policy_train"
    ]
    assert harness.events[policy_prep_index : policy_train_indices[-1] + 1] == [
        "policy_train_prep",
        "policy_train",
        "policy_train",
    ]


@pytest.mark.parametrize("async_mode", [False, True])
def test_ppo_train_critic_keeps_extra_epochs_during_policy_warmup(
    monkeypatch, async_mode
):
    harness = _run_mock_ppo_train(
        monkeypatch,
        async_mode=async_mode,
        max_num_steps=2,
        ppo_epochs=2,
        critic_ppo_epochs=3,
        seq_logprob_error_threshold=None,
        policy_training_start_step=1,
    )

    # Step 0 is critic-only warmup; step 1 trains both. The critic always
    # runs all 3 epochs, independent of the policy warmup gate.
    assert harness.value_model.train.call_count == 6
    assert harness.policy.train.call_count == 2
    assert harness.value_model.prepare_for_training.call_count == 2
    assert harness.policy.prepare_for_training.call_count == 1


@pytest.mark.parametrize("async_mode", [False, True])
def test_ppo_train_critic_warmup_reuses_generation_until_policy_update(
    monkeypatch, async_mode
):
    harness = _run_mock_ppo_train(
        monkeypatch,
        async_mode=async_mode,
        max_num_steps=2,
        ppo_epochs=1,
        seq_logprob_error_threshold=None,
        policy_training_start_step=1,
    )

    assert harness.refit.call_count == (2 if async_mode else 1)
    assert harness.policy_generation.prepare_for_generation.call_count == (
        0 if async_mode else 1
    )
    assert harness.policy.train.call_count == 1
    assert harness.value_model.train.call_count == 2
    assert harness.policy_generation.finish_generation.call_count == (
        0 if async_mode else 2
    )

    if not async_mode:
        rollout_indices = [
            index for index, event in enumerate(harness.events) if event == "rollout"
        ]
        assert harness.events[rollout_indices[1] - 1 : rollout_indices[1] + 1] == [
            "generation_prepare",
            "rollout",
        ]


@pytest.mark.parametrize(
    (
        "policy_training_start_step",
        "warmup_generation_lead_steps",
        "expected_restore_max_age",
    ),
    [
        (0, None, 1),
        (2, 3, 3),
    ],
)
def test_async_ppo_checkpoints_replay_buffer_inside_actor(
    monkeypatch,
    tmp_path,
    policy_training_start_step,
    warmup_generation_lead_steps,
    expected_restore_max_age,
):
    checkpoint_path = tmp_path / "step_0"
    checkpoint_path.mkdir()
    replay_buffer_path = checkpoint_path / "replay_buffer.pt"
    replay_buffer_path.touch()

    harness = _run_mock_ppo_train(
        monkeypatch,
        async_mode=True,
        checkpoint_path=str(checkpoint_path),
        max_num_steps=1,
        ppo_epochs=1,
        seq_logprob_error_threshold=None,
        policy_training_start_step=policy_training_start_step,
        warmup_generation_lead_steps=warmup_generation_lead_steps,
    )

    harness.replay_actor.load_from_path.remote.assert_called_once_with(
        str(replay_buffer_path),
        num_prompts_per_step=2,
        current_training_step=0,
        max_age_steps=expected_restore_max_age,
    )
    harness.replay_actor.load_state_dict.remote.assert_not_called()
    harness.replay_actor.save_to_path.remote.assert_called_once_with(
        str(replay_buffer_path)
    )
    harness.replay_actor.state_dict.remote.assert_not_called()


@pytest.mark.parametrize("async_mode", [False, True])
def test_ppo_train_excludes_overlong_samples_from_advantage(monkeypatch, async_mode):
    harness = _run_mock_ppo_train(
        monkeypatch,
        async_mode=async_mode,
        max_num_steps=1,
        ppo_epochs=1,
        seq_logprob_error_threshold=None,
        overlong_filtering=True,
        truncated_samples=(False, True),
    )

    expected_advantage_mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(
        harness.advantage_estimator.masks[0], expected_advantage_mask
    )


@pytest.mark.parametrize("async_mode", [False, True])
def test_ppo_train_rejects_all_masked_batch(monkeypatch, async_mode):
    with pytest.raises(
        RuntimeError,
        match="no valid response tokens after filtering",
    ):
        _run_mock_ppo_train(
            monkeypatch,
            async_mode=async_mode,
            max_num_steps=1,
            ppo_epochs=1,
            seq_logprob_error_threshold=None,
            overlong_filtering=True,
            truncated_samples=(True, True),
        )


@pytest.mark.parametrize("async_mode", [False, True])
def test_ppo_train_wires_logprob_mask_to_advantage_training_and_metrics(
    monkeypatch, async_mode
):
    harness = _run_mock_ppo_train(
        monkeypatch,
        async_mode=async_mode,
        max_num_steps=1,
        ppo_epochs=1,
        seq_logprob_error_threshold=1.5,
    )

    expected_sample_mask = torch.tensor([1.0, 0.0])
    expected_advantage_mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    torch.testing.assert_close(
        harness.advantage_estimator.masks[0], expected_advantage_mask
    )

    policy_train_data = harness.policy.train.call_args.args[0]
    value_train_data = harness.value_model.train.call_args.args[0]
    torch.testing.assert_close(policy_train_data["sample_mask"], expected_sample_mask)
    torch.testing.assert_close(value_train_data["sample_mask"], expected_sample_mask)

    final_train_metrics = [
        call.args[0]
        for call in harness.logger.log_metrics.call_args_list
        if call.kwargs.get("prefix") == "train"
        and "num_masked_seqs_by_logprob_error" in call.args[0]
    ]
    assert len(final_train_metrics) == 1
    assert final_train_metrics[0]["num_masked_seqs_by_logprob_error"] == 1
    assert final_train_metrics[0]["max_seq_mult_prob_error"] == pytest.approx(2.0)
    assert final_train_metrics[0]["advantages/mean"] == pytest.approx(1.0)
    assert final_train_metrics[0]["advantages/min"] == pytest.approx(1.0)
    assert final_train_metrics[0]["advantages/max"] == pytest.approx(1.0)


def test_compute_critic_metrics_aggregates_and_namespaces_results():
    from nemo_rl.algorithms.ppo import _compute_critic_metrics

    metrics = _compute_critic_metrics(
        {
            "grad_norm": torch.tensor(1.5),
            "loss": torch.tensor(0.25),
            "all_mb_metrics": {
                "lr": [0.1, 0.3],
                "values_min": [-2.0, -1.0],
                "values_max": [1.0, 3.0],
                "num_valid_tokens": [2, 3],
                "returns_mean": [1.0],
                "values_mean": [0.5],
                "returns_sq_mean": [5.0],
                "residual_sq_mean": [1.25],
            },
        }
    )

    assert metrics["critic/grad_norm"] == pytest.approx(1.5)
    assert metrics["critic/loss"] == pytest.approx(0.25)
    assert metrics["critic/lr"] == pytest.approx(0.2)
    assert metrics["critic/values_min"] == pytest.approx(-2.0)
    assert metrics["critic/values_max"] == pytest.approx(3.0)
    assert metrics["critic/num_valid_tokens"] == 5
    assert metrics["critic/explained_var"] == pytest.approx(0.75)


def test_compute_critic_metrics_handles_zero_return_variance():
    from nemo_rl.algorithms.ppo import _compute_critic_metrics

    metrics = _compute_critic_metrics(
        {
            "grad_norm": torch.tensor(0.0),
            "loss": torch.tensor(0.0),
            "all_mb_metrics": {
                "returns_mean": [2.0],
                "values_mean": [2.0],
                "returns_sq_mean": [4.0],
                "residual_sq_mean": [0.0],
            },
        }
    )

    assert metrics["critic/explained_var"] == pytest.approx(1.0)


def test_compute_critic_metrics_rejects_unsupported_metric_type():
    from nemo_rl.algorithms.ppo import _compute_critic_metrics

    with pytest.raises(ValueError, match="Unsupported value-model metric"):
        _compute_critic_metrics(
            {
                "grad_norm": torch.tensor(0.0),
                "loss": torch.tensor(0.0),
                "all_mb_metrics": {"unexpected": 1.0},
            }
        )


# ============================================================================
# Tests for non-colocated setup
# ============================================================================


def _make_noncolocated_setup_config(
    *,
    backend: str = "vllm",
    total_nodes: int = 1,
    total_gpus_per_node: int = 8,
    inference_nodes: int | None = None,
    inference_gpus_per_node: int | None = 2,
    reward_model_gpus_per_node: int | None = None,
    segment_size: int | None = None,
    tensor_parallel_size: int = 1,
):
    """Build the minimal config needed to exercise PPO cluster setup."""
    from nemo_rl.algorithms.ppo import MasterConfig

    data_config: DataConfig = {
        "max_input_seq_length": 1,
        "shuffle": False,
        "num_workers": 0,
        "train": {"dataset_name": "fake-dataset"},
    }
    env_config = {}
    if reward_model_gpus_per_node is not None:
        data_config["train"] = [
            {"dataset_name": "fake-dataset", "env_name": "reward_model"}
        ]
        env_config["reward_model"] = {
            "resources": {
                "num_nodes": 1,
                "gpus_per_node": reward_model_gpus_per_node,
            }
        }

    return MasterConfig.model_construct(
        policy={
            "model_name": "fake-model",
            "train_global_batch_size": 1,
            "train_micro_batch_size": 1,
            "offload_policy_before_refit": False,
            "offload_optimizer_for_refit": True,
            "automodel_cfg": {"enabled": True},
            "megatron_cfg": {"enabled": False},
            "generation": {
                "backend": backend,
                "colocated": {
                    "enabled": False,
                    "resources": {
                        "num_nodes": inference_nodes,
                        "gpus_per_node": inference_gpus_per_node,
                    },
                },
                "vllm_cfg": {
                    "precision": "bf16",
                    "kv_cache_dtype": "auto",
                    "tensor_parallel_size": tensor_parallel_size,
                    "pipeline_parallel_size": 1,
                },
                "vllm_kwargs": {},
                "sglang_cfg": {"quantization": {"scheme": "bf16"}},
            },
        },
        value={
            "megatron_cfg": {
                "enabled": True,
                "context_parallel_size": 1,
            },
            "sequence_packing": {"enabled": False},
        },
        loss_fn=ClippedPGLossConfig(),
        value_loss_fn=MseValueLossConfig(),
        env=env_config,
        data=data_config,
        ppo=PPOConfig(
            max_num_steps=1,
            max_num_epochs=1,
            num_prompts_per_step=1,
            num_generations_per_prompt=1,
            max_rollout_turns=1,
            val_period=0,
            val_batch_size=1,
            val_at_start=False,
            val_at_end=False,
            max_val_samples=1,
            seed=42,
            overlong_filtering=False,
            use_dynamic_sampling=False,
            batch_multiplier=1,
            ppo_epochs=1,
            policy_training_start_step=0,
            reward_shaping={"enabled": False},
            reward_scaling={"enabled": False},
            adv_estimator={"name": "raw_reward"},
        ),
        logger=LoggerConfig.model_construct(),
        cluster=ClusterConfig(
            num_nodes=total_nodes,
            gpus_per_node=total_gpus_per_node,
            segment_size=segment_size,
        ),
        checkpointing=CheckpointingConfig.model_construct(
            enabled=False, save_optimizer=False
        ),
    )


def _patch_ppo_setup_prerequisites(monkeypatch):
    """Replace setup dependencies that are unrelated to resource validation."""
    from nemo_rl.algorithms import ppo as ppo_mod

    class DummyLogger:
        def log_hyperparams(self, *_args, **_kwargs):
            pass

        def log_metrics(self, *_args, **_kwargs):
            pass

    class DummyCheckpointer:
        def get_latest_checkpoint_path(self):
            return None

        def load_training_info(self, _path):
            return None

        # The real resolver: a warm-start test needs the seed's subtree to
        # resolve. It still returns (None, None) when there is no checkpoint,
        # which is what every other test here relies on.
        get_resume_paths = staticmethod(CheckpointManager.get_resume_paths)

    class DummyLoader:
        def __init__(self, *_args, **_kwargs):
            pass

        def __len__(self):
            return 1

    monkeypatch.setattr(ppo_mod, "Logger", lambda *_args, **_kwargs: DummyLogger())
    monkeypatch.setattr(
        ppo_mod,
        "CheckpointManager",
        lambda *_args, **_kwargs: DummyCheckpointer(),
    )
    monkeypatch.setattr(ppo_mod, "StatefulDataLoader", DummyLoader)
    return ppo_mod


def _setup_dataset():
    from unittest.mock import MagicMock

    dataset = MagicMock()
    dataset.__len__.return_value = 1
    return dataset


def _run_noncolocated_setup(monkeypatch, config):
    """Run setup with lightweight workers and return the observable topology."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_calls = []

    class DummyCluster:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.get_placement_groups_called = False
            cluster_calls.append(self)

        def world_size(self):
            return sum(self.kwargs["bundle_ct_per_node_list"])

        def get_master_address_and_port(self):
            return "127.0.0.1", 1234

        def get_placement_groups(self):
            self.get_placement_groups_called = True
            return []

    policy = MagicMock()
    policy.prepare_refit_info.return_value = {"state": "dict"}
    policy.init_collective.return_value = ["policy-future"]
    value_model = MagicMock()
    generation = MagicMock()
    generation.prepare_refit_info.return_value = None
    generation.init_collective.return_value = ["generation-future"]
    policy_factory = MagicMock(return_value=policy)
    value_factory = MagicMock(return_value=value_model)
    generation_factory = MagicMock(return_value=generation)
    weight_sync = MagicMock()
    weight_sync_factory = MagicMock(return_value=weight_sync)
    generation_factory.weight_sync = weight_sync
    generation_factory.weight_sync_factory = weight_sync_factory
    ray_get = MagicMock(side_effect=lambda futures: futures)

    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", DummyCluster)
    monkeypatch.setattr(ppo_mod, "Policy", policy_factory)
    monkeypatch.setattr(ppo_mod, "Value", value_factory)
    generation_cls = (
        "SGLangGeneration"
        if config.policy["generation"]["backend"] == "sglang"
        else "VllmGeneration"
    )
    monkeypatch.setattr(ppo_mod, generation_cls, generation_factory)
    monkeypatch.setattr(ppo_mod, "create_weight_synchronizer", weight_sync_factory)
    monkeypatch.setattr(ppo_mod.ray, "get", ray_get)

    result = ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)
    return (
        result,
        cluster_calls,
        policy,
        generation,
        policy_factory,
        value_factory,
        generation_factory,
        ray_get,
    )


@pytest.mark.parametrize(
    ("refit_transport", "error_match"),
    [
        (
            "vllm_s3_sparse",
            "Remote sparse refit is currently supported only by GRPO",
        ),
        (
            "nixl",
            "PPO refits over the default collective path.*Set "
            "policy.generation.refit_transport=null",
        ),
    ],
)
def test_ppo_rejects_explicit_vllm_refit_transport_before_cluster_creation(
    monkeypatch,
    refit_transport,
    error_match,
):
    """PPO uses its default collective refit path for both cluster layouts."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config()
    config.policy["generation"]["refit_transport"] = refit_transport

    with pytest.raises(ValueError, match=error_match):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


@pytest.mark.parametrize("colocated", [False, True])
def test_ppo_rejects_real_quant_before_cluster_creation(
    monkeypatch: pytest.MonkeyPatch, colocated: bool
) -> None:
    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    generation_cls = MagicMock(
        side_effect=AssertionError("must reject before generation construction")
    )
    monkeypatch.setattr(ppo_mod, "VllmGeneration", generation_cls)
    config = _make_noncolocated_setup_config()
    config.policy["megatron_cfg"]["enabled"] = True
    config.policy["automodel_cfg"]["enabled"] = False
    config.policy["quant_cfg"] = "W4A16_NVFP4_CFG"
    config.policy["generation"].update(quant_cfg=None, real_quant=True)
    config.policy["generation"]["colocated"]["enabled"] = colocated

    with pytest.raises(ValueError, match="real-quant.*PPO.*GRPO or distillation"):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()
    generation_cls.assert_not_called()


@pytest.mark.parametrize("async_ppo_enabled", [False, True])
def test_ppo_rejects_streamed_value_training_before_cluster_creation(
    monkeypatch: pytest.MonkeyPatch, async_ppo_enabled: bool
) -> None:
    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config()
    config.ppo.value_training_mode = "streamed"
    assert config.ppo.async_ppo is not None
    config.ppo.async_ppo.enabled = async_ppo_enabled

    with pytest.raises(
        ValueError, match="value_training_mode=streamed.*SingleController"
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_ppo_rejects_in_loss_filter_before_cluster_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config()
    config.loss_fn.seq_logprob_error_in_loss = True

    with pytest.raises(ValueError, match="seq_logprob_error_in_loss.*PPO"):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_ppo_rejects_sampler_support_replay_before_cluster_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay reads the captured sampler head, which only SingleController stages."""
    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config()
    config.policy["generation"]["sampler_replay"] = SamplerReplayConfig(enabled=True)

    with pytest.raises(ValueError, match="sampler_replay.*legacy PPO trainer"):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_ppo_forced_ratio_requires_one_policy_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config()
    config.loss_fn = config.loss_fn.model_copy(update={"force_on_policy_ratio": True})
    config.ppo = config.ppo.model_copy(update={"ppo_epochs": 4})

    with pytest.raises(AssertionError, match="requires ppo.ppo_epochs=1"):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_ppo_rejects_adaptive_ppo_clip_before_cluster_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config()
    config.loss_fn = config.loss_fn.model_copy(
        update={
            "use_importance_sampling_correction": True,
            "force_on_policy_ratio": True,
            "truncated_importance_sampling_type": "adaptive-ppo-clip",
            "truncated_importance_sampling_ratio": 1.0,
            "truncated_importance_sampling_ratio_min": 0.5,
        }
    )

    with pytest.raises(ValueError, match="adaptive-ppo-clip.*legacy PPO trainer"):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_sglang_is_rejected_before_cluster_creation(monkeypatch):
    """SGLang has no cross-cluster refit path, so setup must reject it early."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config(backend="sglang")

    with pytest.raises(
        NotImplementedError,
        match="Non-colocated PPO generation currently supports only vLLM",
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_inference_must_leave_training_gpus_single_node(monkeypatch):
    """A single-node split must reserve at least one GPU for policy and value."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config(
        total_gpus_per_node=8,
        inference_gpus_per_node=8,
    )

    with pytest.raises(
        AssertionError,
        match="Not enough GPUs for PPO training after reserving",
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_inference_requires_explicit_gpus_per_node_single_node(
    monkeypatch,
):
    """A single-node split cannot infer how many GPUs belong to rollout."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config(inference_gpus_per_node=None)

    with pytest.raises(
        AssertionError,
        match=(
            "policy.generation.colocated.resources.gpus_per_node must be explicitly set"
        ),
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_inference_rejects_multiple_nodes_single_node(monkeypatch):
    """A single-node split cannot allocate multiple rollout nodes."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config(
        total_nodes=1,
        total_gpus_per_node=8,
        inference_nodes=2,
        inference_gpus_per_node=2,
    )

    with pytest.raises(
        AssertionError,
        match="policy.generation.colocated.resources.num_nodes must be 1 or set to null",
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_inference_requires_explicit_num_nodes_multi_node(monkeypatch):
    """A multi-node split must state how many full nodes belong to rollout."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config(
        total_nodes=2,
        inference_nodes=None,
        inference_gpus_per_node=8,
    )

    with pytest.raises(
        AssertionError,
        match=(
            "policy.generation.colocated.resources.num_nodes must be > 0 "
            "when cluster.num_nodes > 1"
        ),
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_inference_requires_explicit_gpus_per_node_multi_node(
    monkeypatch,
):
    """A multi-node split requires full-node GPU allocation for rollout."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config(
        total_nodes=2,
        inference_nodes=1,
        inference_gpus_per_node=None,
    )

    with pytest.raises(
        AssertionError,
        match=(
            "policy.generation.colocated.resources.gpus_per_node must be "
            "explicitly set and equal to cluster.gpus_per_node"
        ),
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_inference_requires_full_node_gpus_multi_node(monkeypatch):
    """A multi-node rollout allocation cannot reserve a partial physical node."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config(
        total_nodes=2,
        total_gpus_per_node=8,
        inference_nodes=1,
        inference_gpus_per_node=4,
    )

    with pytest.raises(
        AssertionError,
        match=(
            "policy.generation.colocated.resources.gpus_per_node must be "
            "explicitly set and equal to cluster.gpus_per_node"
        ),
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_inference_must_leave_training_nodes_multi_node(monkeypatch):
    """A multi-node split must leave at least one node for policy and value."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    config = _make_noncolocated_setup_config(
        total_nodes=2,
        total_gpus_per_node=8,
        inference_nodes=2,
        inference_gpus_per_node=8,
    )

    with pytest.raises(
        AssertionError,
        match="Non-colocated PPO requires both training and inference resources",
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_topology_requires_enough_alive_nodes(monkeypatch):
    """Topology placement fails before creating partially schedulable clusters."""
    from unittest.mock import MagicMock

    ppo_mod = _patch_ppo_setup_prerequisites(monkeypatch)
    cluster_cls = MagicMock()
    monkeypatch.setattr(ppo_mod, "RayVirtualCluster", cluster_cls)
    monkeypatch.setattr(
        ppo_mod,
        "get_ray_cluster_topology",
        lambda: {
            "node-0": ("domain-0", 0),
            "node-1": ("domain-0", 1),
        },
    )
    config = _make_noncolocated_setup_config(
        total_nodes=3,
        inference_nodes=1,
        inference_gpus_per_node=8,
        segment_size=1,
    )

    with pytest.raises(
        AssertionError,
        match="Not enough alive Ray nodes for all PPO roles",
    ):
        ppo_mod.setup(config, MagicMock(), _setup_dataset(), None)

    cluster_cls.assert_not_called()


def test_noncolocated_topology_counts_shared_node_once(monkeypatch):
    """A one-node GPU split must not require two physical Ray nodes."""
    from nemo_rl.algorithms import ppo as ppo_mod

    monkeypatch.setattr(
        ppo_mod,
        "get_ray_cluster_topology",
        lambda: {"node-0": ("domain-0", 0)},
    )
    config = _make_noncolocated_setup_config(
        total_nodes=1,
        total_gpus_per_node=8,
        inference_gpus_per_node=2,
        segment_size=1,
    )

    result, cluster_calls, *_ = _run_noncolocated_setup(monkeypatch, config)

    train_cluster, inference_cluster = result[3]
    assert train_cluster.kwargs["node_resource_constraints"] == [{"domain-0": 0.001}]
    assert inference_cluster.kwargs["node_resource_constraints"] is None
    assert train_cluster.get_placement_groups_called
    assert len(cluster_calls) == 2


def test_noncolocated_multi_node_topology_constraints(monkeypatch):
    """Topology constraints are applied to a successful multi-node train split."""
    from nemo_rl.algorithms import ppo as ppo_mod

    monkeypatch.setattr(
        ppo_mod,
        "get_ray_cluster_topology",
        lambda: {
            "node-0": ("domain-0", 0),
            "node-1": ("domain-0", 1),
            "node-2": ("domain-0", 2),
        },
    )
    config = _make_noncolocated_setup_config(
        total_nodes=3,
        total_gpus_per_node=8,
        inference_nodes=1,
        inference_gpus_per_node=8,
        segment_size=1,
    )

    result, _, *_ = _run_noncolocated_setup(monkeypatch, config)

    train_cluster, inference_cluster = result[3]
    assert train_cluster.kwargs["node_resource_constraints"] == [
        {"domain-0": 0.001},
        {"domain-0": 0.001},
    ]
    assert inference_cluster.kwargs["node_resource_constraints"] is None
    assert train_cluster.get_placement_groups_called


def test_noncolocated_multi_node_inference_topology_constraints(monkeypatch):
    """Multi-node vLLM instances are pinned and initialized eagerly."""
    from nemo_rl.algorithms import ppo as ppo_mod

    monkeypatch.setattr(
        ppo_mod,
        "get_ray_cluster_topology",
        lambda: {
            "node-0": ("domain-0", 0),
            "node-1": ("domain-0", 1),
            "node-2": ("domain-1", 0),
            "node-3": ("domain-1", 1),
        },
    )
    config = _make_noncolocated_setup_config(
        total_nodes=4,
        total_gpus_per_node=8,
        inference_nodes=2,
        inference_gpus_per_node=8,
        segment_size=2,
        tensor_parallel_size=16,
    )

    result, _, _, _, _, _, generation_factory, _ = _run_noncolocated_setup(
        monkeypatch, config
    )

    train_cluster, inference_cluster = result[3]
    assert train_cluster.kwargs["node_resource_constraints"] == [
        {"domain-0": 0.001},
        {"domain-0": 0.001},
    ]
    assert inference_cluster.kwargs["node_resource_constraints"] == [
        {"domain-1": 0.001},
        {"domain-1": 0.001},
    ]
    assert inference_cluster.kwargs["segment_size"] == 2
    generation_factory.init_cluster_placement_groups.assert_called_once_with(
        inference_cluster, config.policy["generation"]
    )


def test_noncolocated_skips_nondivisible_inference_topology_constraints(
    monkeypatch,
    capsys,
):
    """Non-divisible inference instances fall back to unconstrained placement."""
    from nemo_rl.algorithms import ppo as ppo_mod

    monkeypatch.setattr(
        ppo_mod,
        "get_ray_cluster_topology",
        lambda: {
            "node-0": ("domain-0", 0),
            "node-1": ("domain-0", 1),
            "node-2": ("domain-1", 0),
            "node-3": ("domain-1", 1),
            "node-4": ("domain-1", 2),
        },
    )
    config = _make_noncolocated_setup_config(
        total_nodes=5,
        total_gpus_per_node=8,
        inference_nodes=3,
        inference_gpus_per_node=8,
        segment_size=2,
        tensor_parallel_size=16,
    )

    result, _, _, _, _, _, generation_factory, _ = _run_noncolocated_setup(
        monkeypatch, config
    )

    train_cluster, inference_cluster = result[3]
    assert train_cluster.kwargs["node_resource_constraints"] == [
        {"domain-0": 0.001},
        {"domain-0": 0.001},
    ]
    assert inference_cluster.kwargs["node_resource_constraints"] is None
    assert inference_cluster.kwargs["segment_size"] is None
    generation_factory.init_cluster_placement_groups.assert_not_called()
    assert (
        "inference_nodes=3 is not divisible by nodes_per_instance=2"
        in capsys.readouterr().out
    )


def test_noncolocated_vllm_builds_separate_clusters_and_collective(monkeypatch):
    """Verify separate-cluster construction and collective call wiring only.

    The AutoModel and Megatron functional tests cover the real collective handshake.
    """
    config = _make_noncolocated_setup_config(
        total_gpus_per_node=8,
        inference_gpus_per_node=2,
    )
    config.cluster.master_port_range_low = 1400
    config.cluster.master_port_range_high = 1999
    (
        result,
        cluster_calls,
        policy,
        generation,
        policy_factory,
        value_factory,
        generation_factory,
        ray_get,
    ) = _run_noncolocated_setup(monkeypatch, config)

    train_cluster, inference_cluster = result[3]
    assert [cluster.kwargs["name"] for cluster in cluster_calls] == [
        "ppo_train_cluster",
        "ppo_inference_cluster",
    ]
    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [6]
    assert train_cluster.kwargs["max_colocated_worker_groups"] == 2
    assert train_cluster.kwargs["port_range_low"] == 1400
    assert train_cluster.kwargs["port_range_high"] == 1999
    assert inference_cluster.kwargs["bundle_ct_per_node_list"] == [2]
    assert inference_cluster.kwargs["max_colocated_worker_groups"] == 1
    assert inference_cluster.kwargs["port_range_low"] == 1400
    assert inference_cluster.kwargs["port_range_high"] == 1999
    assert policy_factory.call_args.kwargs["cluster"] is train_cluster
    assert value_factory.call_args.kwargs["cluster"] is train_cluster
    assert generation_factory.call_args.kwargs["cluster"] is inference_cluster

    policy.init_collective.assert_called_once_with(
        "127.0.0.1", 1234, 8, train_world_size=6
    )
    generation.init_collective.assert_called_once_with(
        "127.0.0.1", 1234, 8, train_world_size=6
    )
    ray_get.assert_called_once_with(["policy-future", "generation-future"])

    policy.offload_to_cpu.assert_called_once_with()
    value_model = result[2]
    value_model.finish_training.assert_called_once_with()
    policy.prepare_for_training.assert_called_once_with()
    policy.prepare_refit_info.assert_called_once_with()
    generation.prepare_refit_info.assert_called_once_with({"state": "dict"})


def test_noncolocated_vllm_offload_before_refit_uses_weight_synchronizer(monkeypatch):
    config = _make_noncolocated_setup_config(
        total_gpus_per_node=8,
        inference_gpus_per_node=2,
    )
    config.policy["automodel_cfg"]["enabled"] = False
    config.policy["megatron_cfg"]["enabled"] = True
    config.policy["offload_policy_before_refit"] = True

    (
        _,
        _,
        policy,
        generation,
        _,
        _,
        generation_factory,
        _,
    ) = _run_noncolocated_setup(monkeypatch, config)

    weight_sync_factory = generation_factory.weight_sync_factory
    weight_sync = generation_factory.weight_sync
    weight_sync_factory.assert_called_once()
    weight_sync.init_communicator.assert_called_once_with()
    assert generation.weight_synchronizer is weight_sync
    policy.init_collective.assert_not_called()
    generation.init_collective.assert_not_called()


@pytest.mark.parametrize(
    (
        "async_enabled",
        "critic_ppo_epochs",
        "policy_training_start_step",
        "expected_policy_train_iters",
        "expected_value_train_iters",
    ),
    [
        (False, 3, 0, 3, 3),
        (False, 5, 0, 3, 5),
        (True, 3, 0, 30, 30),
        (True, 5, 2, 24, 50),
        (True, 5, 10, 1, 50),
    ],
)
def test_megatron_train_iters_matches_ppo_training_limit(
    monkeypatch,
    async_enabled,
    critic_ppo_epochs,
    policy_training_start_step,
    expected_policy_train_iters,
    expected_value_train_iters,
):
    """Each model's scheduler budget follows its own number of epochs."""
    from nemo_rl.algorithms.ppo import AsyncPPOConfig

    config = _make_noncolocated_setup_config()
    config.policy["automodel_cfg"]["enabled"] = False
    config.policy["megatron_cfg"]["enabled"] = True
    config.ppo.max_num_steps = 10
    config.ppo.max_num_epochs = -1 if async_enabled else 1
    config.ppo.ppo_epochs = 3
    config.ppo.critic_ppo_epochs = critic_ppo_epochs
    config.ppo.policy_training_start_step = policy_training_start_step
    config.ppo.async_ppo = AsyncPPOConfig(enabled=async_enabled)

    _run_noncolocated_setup(monkeypatch, config)

    assert config.policy["megatron_cfg"]["train_iters"] == expected_policy_train_iters
    assert config.value["megatron_cfg"]["train_iters"] == expected_value_train_iters


def test_ppo_setup_rejects_a_warm_start_that_does_not_resolve(monkeypatch, tmp_path):
    """A fresh run's warm-start checkpoint must resolve, or the critic would silently start cold."""
    config = _make_noncolocated_setup_config()
    config.ppo.warm_start_value_checkpoint = str(tmp_path / "typo")

    with pytest.raises(ValueError, match="would silently start cold"):
        _run_noncolocated_setup(monkeypatch, config)


def test_ppo_setup_warm_start_takes_weights_but_not_the_seeds_optimizer(
    monkeypatch, tmp_path
):
    """The seed's Adam state and LR-scheduler step count belong to the run that
    produced it, so a warm start rebuilds both and only the weights carry over."""
    seed = tmp_path / "critic_pretrain" / "step_370"
    (seed / "value" / "weights").mkdir(parents=True)
    (seed / "value" / "optimizer").mkdir()
    config = _make_noncolocated_setup_config()
    config.ppo.warm_start_value_checkpoint = str(seed)

    *_, value_factory, _, _ = _run_noncolocated_setup(monkeypatch, config)

    value_kwargs = value_factory.call_args.kwargs
    assert value_kwargs["weights_path"] == seed / "value" / "weights"
    assert value_kwargs["optimizer_path"] is None


def test_setup_rejects_mask_sample_rules_before_resource_initialization() -> None:
    config = ppo_mod.MasterConfig.model_construct(
        policy={"generation": None},
        value={},
        env={"mask_sample_rules": [{"field": "evaluation_completed", "equals": False}]},
    )
    with (
        patch.object(ppo_mod, "Logger") as logger,
        patch.object(ppo_mod, "RayVirtualCluster") as cluster,
    ):
        with pytest.raises(ValueError, match="mask_sample_rules.*SingleController"):
            ppo_mod.setup(config, MagicMock(), MagicMock(), None)
        logger.assert_not_called()
        cluster.assert_not_called()


@pytest.mark.parametrize("env_config", [{}, {"mask_sample_rules": []}])
def test_colocated_setup_keeps_single_cluster_and_skips_collective(
    monkeypatch, env_config
):
    """The default colocated setup remains unchanged by the cluster split."""
    config = _make_noncolocated_setup_config()
    config.env = env_config
    config.policy["generation"]["colocated"] = {
        "enabled": True,
        "resources": {"num_nodes": None, "gpus_per_node": None},
    }

    result, cluster_calls, policy, generation, *_, ray_get = _run_noncolocated_setup(
        monkeypatch, config
    )

    train_cluster, inference_cluster = result[3]
    assert train_cluster is inference_cluster
    assert len(cluster_calls) == 1
    assert train_cluster.kwargs["name"] == "ppo_policy_cluster"
    assert train_cluster.kwargs["max_colocated_worker_groups"] == 3
    policy.init_collective.assert_not_called()
    generation.init_collective.assert_not_called()
    ray_get.assert_not_called()


def test_colocated_sglang_setup_attaches_weight_synchronizer(monkeypatch):
    """PPO uses the SGLang synchronizer instead of the legacy refit branch."""
    from nemo_rl.algorithms import ppo as ppo_mod

    config = _make_noncolocated_setup_config(backend="sglang")
    config.policy["generation"]["colocated"] = {
        "enabled": True,
        "resources": {"num_nodes": None, "gpus_per_node": None},
    }
    config.policy["refit_buffer_size_gb"] = 1.5

    result, _, policy, generation, _, _, generation_factory, _ = (
        _run_noncolocated_setup(monkeypatch, config)
    )

    synchronizer = generation_factory.weight_sync
    generation_factory.weight_sync_factory.assert_called_once_with(
        policy=policy,
        generation=generation,
        generation_backend="sglang",
        colocated=True,
        refit_buffer_size_gb=1.5,
    )
    assert generation.weight_synchronizer is synchronizer
    synchronizer.init_communicator.assert_called_once_with()
    policy.prepare_refit_info.assert_not_called()
    generation.prepare_refit_info.assert_not_called()
    assert result[3][0] is result[3][1]

    ppo_mod.refit_policy_generation(policy, generation, True)
    synchronizer.sync_weights.assert_called_once_with(timer=None, kv_scales=None)


def test_noncolocated_vllm_multi_node_cluster_and_collective_sizes(monkeypatch):
    """A full inference node is carved out of a three-node PPO allocation."""
    config = _make_noncolocated_setup_config(
        total_nodes=3,
        total_gpus_per_node=8,
        inference_nodes=1,
        inference_gpus_per_node=8,
    )
    result, _, policy, generation, *_ = _run_noncolocated_setup(monkeypatch, config)

    train_cluster, inference_cluster = result[3]
    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [8, 8]
    assert train_cluster.kwargs["max_colocated_worker_groups"] == 2
    assert inference_cluster.kwargs["bundle_ct_per_node_list"] == [8]
    assert inference_cluster.kwargs["max_colocated_worker_groups"] == 1
    policy.init_collective.assert_called_once_with(
        "127.0.0.1", 1234, 24, train_world_size=16
    )
    generation.init_collective.assert_called_once_with(
        "127.0.0.1", 1234, 24, train_world_size=16
    )


def test_noncolocated_vllm_single_node_reserves_reward_model_gpu(monkeypatch):
    """Training receives GPUs left after rollout and reward-model reservations."""
    config = _make_noncolocated_setup_config(
        total_gpus_per_node=8,
        inference_gpus_per_node=2,
        reward_model_gpus_per_node=1,
    )
    result, *_ = _run_noncolocated_setup(monkeypatch, config)

    train_cluster, inference_cluster = result[3]
    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [5]
    assert train_cluster.kwargs["max_colocated_worker_groups"] == 2
    assert inference_cluster.kwargs["bundle_ct_per_node_list"] == [2]
    assert inference_cluster.kwargs["max_colocated_worker_groups"] == 1


def test_noncolocated_reward_model_node_leaves_shared_train_inference_node(
    monkeypatch,
):
    """A dedicated RM node does not consume GPUs on the shared PPO node."""
    config = _make_noncolocated_setup_config(
        total_nodes=2,
        total_gpus_per_node=8,
        inference_gpus_per_node=2,
        reward_model_gpus_per_node=1,
    )

    result, _, policy, generation, *_ = _run_noncolocated_setup(monkeypatch, config)

    train_cluster, inference_cluster = result[3]
    assert train_cluster.kwargs["bundle_ct_per_node_list"] == [6]
    assert inference_cluster.kwargs["bundle_ct_per_node_list"] == [2]
    policy.init_collective.assert_called_once_with(
        "127.0.0.1", 1234, 8, train_world_size=6
    )
    generation.init_collective.assert_called_once_with(
        "127.0.0.1", 1234, 8, train_world_size=6
    )


def _make_async_ppo_config() -> SimpleNamespace:
    from nemo_rl.algorithms.ppo import AsyncPPOConfig

    return SimpleNamespace(
        policy={
            "generation": {
                "backend": "vllm",
                "colocated": {"enabled": False},
                "vllm_cfg": {"async_engine": True},
            }
        },
        loss_fn=ClippedPGLossConfig(
            use_importance_sampling_correction=True,
            reference_policy_kl_penalty=0,
        ),
        ppo=PPOConfig(
            async_ppo=AsyncPPOConfig(enabled=True),
            max_num_epochs=-1,
            policy_training_start_step=0,
            ppo_epochs=1,
            use_dynamic_sampling=False,
            reward_scaling={"enabled": False},
            reward_shaping=RewardShapingConfig(enabled=False),
        ),
        data={"use_multiple_dataloader": False},
        env={},
        checkpointing=CheckpointingConfig.model_construct(checkpoint_must_save_by=None),
    )


def _call_async_ppo_until_guard(
    master_config: SimpleNamespace, *, requires_kv_scale_sync: bool = False
) -> None:
    from nemo_rl.algorithms.ppo import async_ppo_train

    generation = MagicMock()
    generation.requires_kv_scale_sync = requires_kv_scale_sync
    async_ppo_train(
        policy=MagicMock(),
        policy_generation=generation,
        value_model=MagicMock(),
        dataloader=MagicMock(),
        val_dataloader=None,
        tokenizer=MagicMock(),
        loss_fn=MagicMock(),
        value_loss_fn=MagicMock(),
        task_to_env={},
        val_task_to_env=None,
        logger=MagicMock(),
        checkpointer=MagicMock(),
        ppo_save_state=MagicMock(),
        master_config=master_config,
    )


def _validate_async_ppo_entry_config(
    master_config: SimpleNamespace, *, requires_kv_scale_sync: bool = False
) -> None:
    from examples.run_ppo import _validate_async_ppo_config

    generation = MagicMock()
    generation.requires_kv_scale_sync = requires_kv_scale_sync
    _validate_async_ppo_config(master_config, generation)


def test_ppo_include_masked_rewards_requires_whitening() -> None:
    with pytest.raises(ValueError, match="normalize_advantages=true"):
        PPOConfig(
            masked_reward_policy="include",
            adv_estimator=GAEConfig(normalize_advantages=False),
        )
    with pytest.raises(ValueError, match="requires GAE"):
        PPOConfig(
            masked_reward_policy="include", adv_estimator=GAEConfig(name="raw_reward")
        )


@pytest.mark.parametrize(
    "mode,policy,message",
    [
        ("split", "exclude", "value_training_mode=split.*SingleController"),
        ("streamed", "exclude", "value_training_mode=streamed.*SingleController"),
        ("whole_batch", "include", "masked_reward_policy=include.*SingleController"),
    ],
)
def test_legacy_ppo_entrypoint_rejects_single_controller_options(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    policy: str,
    message: str,
) -> None:
    from examples import run_ppo

    init_ray = MagicMock()
    monkeypatch.setattr(run_ppo, "register_omegaconf_resolvers", MagicMock())
    monkeypatch.setattr(
        run_ppo,
        "parse_args",
        lambda: (SimpleNamespace(config="test.yaml"), []),
    )
    monkeypatch.setattr(run_ppo, "load_config", lambda _: {})
    monkeypatch.setattr(run_ppo.OmegaConf, "to_container", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(run_ppo, "check_outdated_config", MagicMock())
    monkeypatch.setattr(
        run_ppo,
        "MasterConfig",
        SimpleNamespace(
            model_validate=lambda _: SimpleNamespace(
                ppo=PPOConfig(value_training_mode=mode, masked_reward_policy=policy)
            )
        ),
    )
    monkeypatch.setattr(run_ppo, "init_ray", init_ray)

    with pytest.raises(ValueError, match=message):
        run_ppo.main()

    init_ray.assert_not_called()


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda cfg: cfg.policy["generation"].update(backend="sglang"),
            "backend=vllm.*async_engine=true",
        ),
        (
            lambda cfg: cfg.policy["generation"]["vllm_cfg"].update(async_engine=False),
            "backend=vllm.*async_engine=true",
        ),
        (
            lambda cfg: setattr(
                cfg.loss_fn, "use_importance_sampling_correction", False
            ),
            "importance_sampling_correction",
        ),
        (
            lambda cfg: setattr(cfg.loss_fn, "force_on_policy_ratio", True),
            "force_on_policy_ratio",
        ),
        (
            lambda cfg: cfg.policy["generation"]["colocated"].update(enabled=True),
            "non-colocated",
        ),
    ],
)
def test_async_ppo_launcher_entry_guards(mutate, message):
    config = _make_async_ppo_config()
    mutate(config)
    with pytest.raises(ValueError, match=message):
        _validate_async_ppo_entry_config(config)


def test_async_ppo_training_loop_rejects_skipped_reference_logprobs_with_kl_penalty():
    config = _make_async_ppo_config()
    config.ppo.skip_reference_policy_logprobs_calculation = True
    config.loss_fn.reference_policy_kl_penalty = 0.1
    with pytest.raises(ValueError, match="Skipping reference logprobs"):
        _call_async_ppo_until_guard(config)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda cfg: setattr(cfg.ppo, "use_dynamic_sampling", True),
            "Dynamic sampling",
        ),
        (
            lambda cfg: setattr(cfg.ppo.reward_scaling, "enabled", True),
            "Reward scaling",
        ),
        (
            lambda cfg: setattr(cfg.ppo.reward_shaping, "enabled", True),
            "Reward shaping",
        ),
        (
            lambda cfg: cfg.data.update(use_multiple_dataloader=True),
            "Multiple dataloaders",
        ),
        (
            lambda cfg: cfg.env.update(should_use_nemo_gym=True),
            "NeMo Gym",
        ),
        (
            lambda cfg: setattr(cfg.ppo, "max_num_epochs", 2),
            "max_num_epochs=-1",
        ),
    ],
)
def test_async_ppo_rejects_unsupported_features(mutate, message):
    config = _make_async_ppo_config()
    mutate(config)
    with pytest.raises(NotImplementedError, match=message):
        _validate_async_ppo_entry_config(config)


def test_async_ppo_rejects_fp8_kv_scale_sync():
    config = _make_async_ppo_config()
    with pytest.raises(NotImplementedError, match="FP8 KV-scale"):
        _validate_async_ppo_entry_config(config, requires_kv_scale_sync=True)


def test_async_ppo_config_warmup_lead_defaults_to_training_age():
    from nemo_rl.algorithms.ppo import AsyncPPOConfig

    config = AsyncPPOConfig(max_trajectory_age_steps=3)

    assert config.resolved_warmup_generation_lead_steps == 3


def test_async_ppo_config_rejects_warmup_lead_below_training_age():
    from pydantic import ValidationError

    from nemo_rl.algorithms.ppo import AsyncPPOConfig

    with pytest.raises(ValidationError, match="warmup_generation_lead_steps"):
        AsyncPPOConfig(
            max_trajectory_age_steps=2,
            warmup_generation_lead_steps=1,
        )


def test_ppo_config_rejects_warmup_lead_without_critic_warmup():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="policy_training_start_step > 0"):
        PPOConfig(
            policy_training_start_step=0,
            async_ppo={
                "enabled": True,
                "warmup_generation_lead_steps": 2,
            },
        )


def test_ppo_config_allows_warmup_lead_with_critic_warmup():
    config = PPOConfig(
        policy_training_start_step=1,
        async_ppo={
            "enabled": True,
            "warmup_generation_lead_steps": 2,
        },
    )

    assert config.async_ppo.warmup_generation_lead_steps == 2


@pytest.mark.parametrize(
    ("step", "expected_lead", "expected_buffer_age"),
    [
        (0, 4, 4),
        (1, 4, 4),
        (2, 3, 4),
        (3, 2, 4),
        (4, 1, 4),
        (5, 1, 4),
        (6, 1, 1),
    ],
)
def test_async_ppo_warmup_window_has_fixed_safe_frontier(
    step, expected_lead, expected_buffer_age
):
    from nemo_rl.algorithms.ppo import (
        _async_ppo_buffer_max_age,
        _async_ppo_generation_lead_steps,
    )

    generation_lead = _async_ppo_generation_lead_steps(
        step=step,
        policy_training_start_step=4,
        max_trajectory_age_steps=1,
        warmup_generation_lead_steps=4,
    )
    buffer_age = _async_ppo_buffer_max_age(
        step=step,
        policy_training_start_step=4,
        max_trajectory_age_steps=1,
        warmup_generation_lead_steps=4,
    )

    assert generation_lead == expected_lead
    if step <= 4:
        assert step + generation_lead <= 5
    assert buffer_age == expected_buffer_age


def test_async_ppo_warmup_window_is_disabled_without_critic_warmup():
    from nemo_rl.algorithms.ppo import (
        _async_ppo_buffer_max_age,
        _async_ppo_generation_lead_steps,
    )

    assert (
        _async_ppo_generation_lead_steps(
            step=0,
            policy_training_start_step=0,
            max_trajectory_age_steps=1,
            warmup_generation_lead_steps=4,
        )
        == 1
    )
    assert (
        _async_ppo_buffer_max_age(
            step=0,
            policy_training_start_step=0,
            max_trajectory_age_steps=1,
            warmup_generation_lead_steps=4,
        )
        == 1
    )


def test_async_ppo_consumes_frozen_policy_rollout_at_safe_warmup_frontier():
    """A rollout banked at version 0 remains usable through the W+A frontier."""
    from nemo_rl.algorithms.async_utils.replay_buffer import ReplayBufferImpl
    from nemo_rl.algorithms.ppo import (
        _async_ppo_buffer_max_age,
        _async_ppo_generation_lead_steps,
    )

    policy_training_start_step = 2
    max_trajectory_age_steps = 1
    warmup_generation_lead_steps = 3
    frontier = policy_training_start_step + max_trajectory_age_steps

    assert (
        _async_ppo_generation_lead_steps(
            step=0,
            policy_training_start_step=policy_training_start_step,
            max_trajectory_age_steps=max_trajectory_age_steps,
            warmup_generation_lead_steps=warmup_generation_lead_steps,
        )
        == frontier
    )

    buffer = ReplayBufferImpl(
        max_size=4,
        drop_incomplete_targets_on_restore=False,
    )
    frozen_rollout = {
        "batch": {"data": "frozen-policy"},
        "rollout_metrics": {},
    }
    assert (
        buffer.add(
            frozen_rollout,
            weight_version=0,
            target_weight_version=frontier,
        )
        == "success"
    )

    frontier_max_age = _async_ppo_buffer_max_age(
        step=frontier,
        policy_training_start_step=policy_training_start_step,
        max_trajectory_age_steps=max_trajectory_age_steps,
        warmup_generation_lead_steps=warmup_generation_lead_steps,
    )
    sample = buffer.sample(
        num_prompt_groups=1,
        current_weight_version=frontier,
        max_age_steps=frontier_max_age,
    )

    assert sample is not None
    assert sample["trajectories"] == [frozen_rollout]
    assert sample["avg_trajectory_age"] == frontier
    assert buffer.size() == 0


def test_async_ppo_completed_resume_exits_before_actor_start(monkeypatch):
    from nemo_rl.algorithms import ppo

    config = _make_async_ppo_config()
    config.ppo.max_num_steps = 10
    config.ppo.max_num_epochs = -1
    config.ppo.val_period = 0
    config.ppo.val_at_start = False
    config.ppo.val_at_end = False
    config.ppo.num_prompts_per_step = 1
    config.ppo.skip_reference_policy_logprobs_calculation = False
    config.checkpointing = CheckpointingConfig.model_construct(
        checkpoint_must_save_by=None, ft_save_period=None
    )
    policy = MagicMock()
    generation = MagicMock()
    generation.requires_kv_scale_sync = False
    value_model = MagicMock()
    checkpointer = MagicMock()
    refit = MagicMock()
    monkeypatch.setattr(ppo, "refit_policy_generation", refit)

    ppo.async_ppo_train(
        policy=policy,
        policy_generation=generation,
        value_model=value_model,
        dataloader=[MagicMock()],
        val_dataloader=None,
        tokenizer=MagicMock(),
        loss_fn=MagicMock(),
        value_loss_fn=MagicMock(),
        task_to_env={},
        val_task_to_env=None,
        logger=MagicMock(),
        checkpointer=checkpointer,
        ppo_save_state={
            "total_steps": 10,
            "consumed_samples": 10,
            "current_epoch": 1,
            "current_step": 0,
            "total_valid_tokens": 0,
        },
        master_config=config,
    )

    refit.assert_not_called()
    checkpointer.shutdown.assert_called_once()
    generation.shutdown.assert_called_once()
    policy.shutdown.assert_called_once()
    value_model.shutdown.assert_called_once()


def test_async_ppo_initial_refit_failure_cleans_up_actors(monkeypatch):
    from unittest.mock import call

    from nemo_rl.algorithms import async_utils, ppo

    config = _make_async_ppo_config()
    config.policy["make_sequence_length_divisible_by"] = 1
    config.ppo.max_num_steps = 2
    config.ppo.max_num_epochs = -1
    config.ppo.val_period = 0
    config.ppo.val_at_start = False
    config.ppo.val_at_end = False
    config.ppo.num_prompts_per_step = 1
    config.ppo.max_rollout_turns = 1
    config.ppo.skip_reference_policy_logprobs_calculation = False
    config.ppo.adv_estimator = GAEConfig(name="raw_reward", normalize_advantages=False)
    config.checkpointing = CheckpointingConfig.model_construct(
        checkpoint_must_save_by=None, ft_save_period=None
    )

    replay_actor = MagicMock()
    collector_actor = MagicMock()
    replay_type = MagicMock()
    replay_type.options.return_value.remote.return_value = replay_actor
    collector_type = MagicMock()
    collector_type.options.return_value.remote.return_value = collector_actor
    monkeypatch.setattr(async_utils, "ReplayBuffer", replay_type)
    monkeypatch.setattr(async_utils, "AsyncTrajectoryCollector", collector_type)
    monkeypatch.setattr(
        ppo,
        "make_actor_runtime_env",
        lambda _actor: {"py_executable": "/tmp/fake-venv/bin/python"},
    )
    monkeypatch.setattr(
        ppo,
        "refit_policy_generation",
        MagicMock(side_effect=RuntimeError("initial refit failed")),
    )
    ray_kill = MagicMock()
    monkeypatch.setattr(ppo.ray, "kill", ray_kill)

    policy = MagicMock()
    generation = MagicMock()
    generation.requires_kv_scale_sync = False
    value_model = MagicMock()
    checkpointer = MagicMock()
    checkpointer.get_latest_checkpoint_path.return_value = None

    with pytest.raises(RuntimeError, match="initial refit failed"):
        ppo.async_ppo_train(
            policy=policy,
            policy_generation=generation,
            value_model=value_model,
            dataloader=[MagicMock()],
            val_dataloader=None,
            tokenizer=MagicMock(),
            loss_fn=MagicMock(),
            value_loss_fn=MagicMock(),
            task_to_env={},
            val_task_to_env=None,
            logger=MagicMock(),
            checkpointer=checkpointer,
            ppo_save_state={
                "total_steps": 0,
                "consumed_samples": 0,
                "current_epoch": 0,
                "current_step": 0,
                "total_valid_tokens": 0,
            },
            master_config=config,
        )

    ray_kill.assert_has_calls(
        [call(collector_actor), call(replay_actor)], any_order=True
    )
    checkpointer.shutdown.assert_called_once()
    generation.shutdown.assert_called_once()
    policy.shutdown.assert_called_once()
    value_model.shutdown.assert_called_once()


@pytest.mark.parametrize("async_engine", [False, True])
def test_validate_dispatches_rollout_by_engine_mode(monkeypatch, async_engine):
    from nemo_rl.algorithms import ppo

    rollout_result = (
        {
            "total_reward": torch.tensor([1.0]),
            "message_log": [[{"role": "assistant", "content": "ok"}]],
        },
        {"mean_gen_tokens_per_sample": 1.0},
    )
    async_rollout = MagicMock(return_value=rollout_result)
    sync_rollout = MagicMock(return_value=rollout_result)
    monkeypatch.setattr(ppo, "run_async_multi_turn_rollout", async_rollout)
    monkeypatch.setattr(ppo, "run_multi_turn_rollout", sync_rollout)

    config = _make_async_ppo_config()
    config.policy["generation"]["vllm_cfg"]["async_engine"] = async_engine
    config.policy["max_total_sequence_length"] = 16
    config.ppo.max_val_samples = 1
    config.ppo.val_batch_size = 1
    config.ppo.max_rollout_turns = 1
    config.logger = LoggerConfig.model_construct()

    ppo.validate(
        policy_generation=MagicMock(),
        val_dataloader=[MagicMock()],
        tokenizer=MagicMock(),
        val_task_to_env={},
        step=1,
        master_config=config,
        logger=None,
    )

    selected_rollout = async_rollout if async_engine else sync_rollout
    unselected_rollout = sync_rollout if async_engine else async_rollout
    selected_rollout.assert_called_once()
    unselected_rollout.assert_not_called()
