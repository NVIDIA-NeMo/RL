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
"""CPU tests for FIPO discounting, actor gradients, and loss integration."""

import math
import pickle
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_rl.algorithms.grpo import GRPOConfig
from nemo_rl.algorithms.loss import (
    ClippedPGLossConfig,
    ClippedPGLossFn,
    FIPOLossConfig,
    SequencePackingLossWrapper,
    prepare_loss_input,
)
from nemo_rl.algorithms.loss.fipo import (
    compute_discounted_future_kl,
    compute_fipo_influence,
    fipo_target_boundaries,
)
from nemo_rl.algorithms.loss.interfaces import (
    SEQ_LOGPROB_KEEP_MASK_KEY,
    MetricNormalizer,
)
from nemo_rl.algorithms.loss.utils import pop_row_outputs, rescale_loss_metrics
from nemo_rl.algorithms.loss.wrapper import StreamingObjectiveLoss
from nemo_rl.algorithms.ppo import PPOConfig
from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.algo import check_common
from nemo_rl.data.multimodal_utils import PackedTensor
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
FIPO_METRICS = {
    "fipo_future_kl",
    "fipo_influence_weight",
    "fipo_safety_triggered_ratio",
    "fipo_clipfrac",
}


def _dense_reference(
    delta: torch.Tensor,
    *,
    mask: torch.Tensor,
    participating: torch.Tensor,
    decay: float,
) -> torch.Tensor:
    t = torch.arange(delta.shape[1], dtype=torch.float64)
    discount = (t[None, :] - t[:, None]).clamp_min_(0).div_(-decay).exp2_().triu_()
    values = delta.double().masked_fill(~(mask & participating), 0.0)
    return (values @ discount.T).masked_fill(~mask, 0.0)


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 16, 64, 128, 512])
@pytest.mark.parametrize("dtype", DTYPES)
def test_discounted_scan_matches_dense(chunk_size: int, dtype: torch.dtype) -> None:
    generator = torch.Generator().manual_seed(124)
    delta = torch.randn(4, 274, generator=generator, dtype=dtype)[:, ::2]
    mask = (torch.rand(4, 274, generator=generator) > 0.65)[:, ::2]
    mask[0] = True
    mask[1, :9] = mask[1, -11:] = mask[1, 25:39] = False
    mask[2] = False
    contributing = torch.rand(delta.shape, generator=generator) > 0.3
    contributing[0] = True
    delta[~(mask & contributing)] = math.nan
    expected = _dense_reference(
        delta, mask=mask, participating=contributing, decay=13.5
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = compute_discounted_future_kl(
            delta,
            response_mask=mask,
            decay_rate=13.5,
            participation_mask=contributing,
            chunk_size=chunk_size,
        )
    if dtype == torch.float64:
        torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-12)
    else:
        torch.testing.assert_close(result, expected.float(), rtol=1e-5, atol=5e-6)
    assert torch.count_nonzero(result[~mask]) == 0


def test_long_context() -> None:
    delta = torch.linspace(-0.2, 0.7, 4096, dtype=torch.float64)[None, :]
    mask = torch.ones_like(delta, dtype=torch.bool)
    mask[:, 7::13] = False
    expected = _dense_reference(delta, mask=mask, participating=mask, decay=32.0)
    actual = compute_discounted_future_kl(
        delta, response_mask=mask, decay_rate=32.0, chunk_size=128
    )
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(0, 8), (4, 0), (1, 1), (3, 7)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_singleton_and_masked_batches(
    shape: tuple[int, int], dtype: torch.dtype
) -> None:
    values = torch.ones(shape, dtype=dtype)
    mask = torch.full(shape, shape == (1, 1))
    actual = compute_discounted_future_kl(
        values, response_mask=mask, decay_rate=2.0, chunk_size=128
    )
    expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    torch.testing.assert_close(actual, mask.to(expected_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("decay", [1e-30, 5e-324, 1e9])
def test_extreme_half_lives(dtype: torch.dtype, decay: float) -> None:
    values = torch.tensor([[2, -1, 3, 5, 7]], dtype=dtype)
    actual = compute_discounted_future_kl(
        values, response_mask=torch.ones_like(values), decay_rate=decay, chunk_size=2
    )
    if decay < 1:
        assert torch.equal(actual, values)
    else:
        torch.testing.assert_close(
            actual, values.flip(1).cumsum(1).flip(1), rtol=1e-8, atol=0
        )


def test_singleton_first_segment_has_no_targets() -> None:
    bounds = fipo_target_boundaries((0, 1, 5), length=4)
    assert bounds == (0, 0, 4)
    delta = torch.ones(1, 4)
    actual = compute_discounted_future_kl(
        delta, response_mask=delta, decay_rate=1, chunk_size=128, cu_seqlens=bounds
    )
    torch.testing.assert_close(actual, torch.tensor([[1.875, 1.75, 1.5, 1.0]]))


@pytest.mark.parametrize("chunk_size", [1, 3, 128])
def test_packed_scan_isolates_segments(chunk_size: int) -> None:
    delta = torch.tensor(
        [[0.0, 0.0, 0.0, 4.0, 0.0, 1.0, -2.0, 7.0]], dtype=torch.float64
    )
    mask = torch.tensor([[1, 1, 1, 1, 0, 1, 1, 1]])
    bounds = [0, 3, 3, 7, 8]
    expected = torch.cat(
        [
            compute_discounted_future_kl(
                delta[:, i:j],
                response_mask=mask[:, i:j],
                decay_rate=2,
                chunk_size=chunk_size,
            )
            for i, j in zip(bounds, bounds[1:])
        ],
        dim=1,
    )
    for offsets in (bounds, torch.tensor(bounds, dtype=torch.int32)):
        actual = compute_discounted_future_kl(
            delta,
            response_mask=mask,
            decay_rate=2,
            cu_seqlens=offsets,
            chunk_size=chunk_size,
        )
        assert torch.equal(actual, expected)
        assert torch.count_nonzero(actual[:, :3]) == 0


@pytest.mark.parametrize(
    "bounds",
    [
        [],
        [0],
        [1, 4],
        [0, 5],
        [0, 3],
        [0, 3, 2, 4],
        [0, -1, 4],
        [0, True, 4],
        [0, 1.5, 4],
        torch.tensor([[0, 4]]),
        torch.tensor([0.0, 4.0]),
    ],
)
def test_invalid_boundaries(bounds: Any) -> None:
    x = torch.ones(1, 4)
    with pytest.raises(ValueError, match="cu_seqlens"):
        compute_discounted_future_kl(
            x, response_mask=x, decay_rate=2, chunk_size=128, cu_seqlens=bounds
        )


def test_invalid_shapes() -> None:
    x = torch.ones(2, 4)
    with pytest.raises(ValueError, match="cu_seqlens"):
        compute_discounted_future_kl(
            x, response_mask=x, decay_rate=2, chunk_size=128, cu_seqlens=[0, 4]
        )
    with pytest.raises(ValueError, match="2D"):
        compute_discounted_future_kl(
            x[0], response_mask=x[0], decay_rate=2, chunk_size=128
        )
    with pytest.raises(ValueError, match="response_mask"):
        compute_discounted_future_kl(x, response_mask=x.T, decay_rate=2, chunk_size=128)
    with pytest.raises(ValueError, match="participation_mask"):
        compute_discounted_future_kl(
            x, response_mask=x, decay_rate=2, chunk_size=128, participation_mask=x.T
        )
    cfg = FIPOLossConfig()
    with pytest.raises(ValueError, match="2D"):
        compute_fipo_influence(
            x[0], prev_logprobs=x[0], advantages=x[0], mask=x[0], cfg=cfg
        )
    for i in range(4):
        tensors = [x] * 4
        tensors[i] = x.T
        with pytest.raises(ValueError, match="same 2D shape"):
            compute_fipo_influence(
                tensors[0],
                prev_logprobs=tensors[1],
                advantages=tensors[2],
                mask=tensors[3],
                cfg=cfg,
            )


@pytest.mark.parametrize("bad", [True, False, 0, -1, math.inf, -math.inf, math.nan])
def test_invalid_scan_parameters(bad: Any) -> None:
    x = torch.ones(1, 2)
    with pytest.raises(ValueError, match="decay_rate"):
        compute_discounted_future_kl(x, response_mask=x, decay_rate=bad, chunk_size=128)
    with pytest.raises(ValueError, match="chunk_size"):
        compute_discounted_future_kl(x, response_mask=x, decay_rate=1, chunk_size=bad)
    with pytest.raises(ValueError, match="ratio_clip_c"):
        compute_fipo_influence(
            x,
            prev_logprobs=x,
            advantages=x,
            mask=x,
            cfg=FIPOLossConfig(),
            ratio_clip_c=bad,
        )


def test_integer_width_and_dual_clip_threshold() -> None:
    x = torch.ones(1, 2)
    with pytest.raises(ValueError, match="chunk_size"):
        compute_discounted_future_kl(x, response_mask=x, decay_rate=1, chunk_size=1.5)
    with pytest.raises(ValueError, match="ratio_clip_c"):
        compute_fipo_influence(
            x,
            prev_logprobs=x,
            advantages=x,
            mask=x,
            cfg=FIPOLossConfig(),
            ratio_clip_c=1.0,
        )


@pytest.mark.parametrize(
    ("clip", "high_only", "expected"),
    [
        (None, False, [2.0, 0.25]),
        (0.2, False, [1.2, 0.8]),
        (0.2, True, [1.2, 1.0]),
        (0.0, False, [1.0, 1.0]),
        (0.0, True, [1.0, 1.0]),
    ],
)
def test_influence_clipping_and_detachment(
    clip: float | None, high_only: bool, expected: list[float]
) -> None:
    curr = torch.tensor([[4.0, 0.25]], dtype=torch.float64).log().requires_grad_()
    prev = torch.zeros_like(curr, requires_grad=True)
    adv = torch.ones_like(curr, requires_grad=True)
    cfg = FIPOLossConfig(decay_rate=1, clip_range=clip, clip_high_only=high_only)
    weights, stats = compute_fipo_influence(
        curr, prev_logprobs=prev, advantages=adv, mask=adv, cfg=cfg
    )
    torch.testing.assert_close(stats["future_kl"], curr.new_tensor([[2.0, 0.25]]).log())
    torch.testing.assert_close(weights, curr.new_tensor([expected]))
    assert torch.equal(stats["influence_weight"], weights)
    assert stats["clipped"].tolist() == [[clip is not None] * 2]
    assert not weights.requires_grad
    assert all(not value.requires_grad for value in stats.values())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("clip", [0.2, 0.3])
def test_weights_stay_inside_configured_bounds(dtype: torch.dtype, clip: float) -> None:
    delta = torch.tensor([[-2.0], [2.0]], dtype=dtype)
    weights, _ = compute_fipo_influence(
        delta,
        prev_logprobs=torch.zeros_like(delta),
        advantages=torch.ones_like(delta),
        mask=torch.ones_like(delta),
        cfg=FIPOLossConfig(clip_range=clip),
    )
    # Scalar comparisons avoid rounding the expected bounds to the weight dtype.
    assert 1 - clip <= weights[0].item() < 1
    assert 1 < weights[1].item() <= 1 + clip


@pytest.mark.parametrize("minimum", [0.0, 0.6, 1.0])
def test_safety_after_range_clipping(minimum: float) -> None:
    ratios = torch.tensor(
        [[2.0, 1 / 64], [2.0, 1.0], [2.0, 1.0], [1.0, 2.0], [2.0, 1.0]]
    )
    adv = torch.tensor([[-1.0, 1.0], [-1.0, 1.0], [0.0, 1.0], [-1.0, 1.0], [1.0, 1.0]])
    cfg = FIPOLossConfig(
        decay_rate=1, clip_range=0.8, safety_threshold=1, safety_min_weight=minimum
    )
    weights, stats = compute_fipo_influence(
        ratios.log(),
        prev_logprobs=torch.zeros_like(adv),
        advantages=adv,
        mask=torch.ones_like(adv),
        cfg=cfg,
    )
    torch.testing.assert_close(
        weights[:, 0], torch.tensor([max(0.25, minimum), 1.0, 1.8, math.sqrt(2), 1.8])
    )
    assert stats["safety_triggered"][:, 0].tolist() == [True, True, False, False, False]
    assert stats["clipped"][:, 0].tolist() == [False, True, True, False, True]


@pytest.mark.parametrize("exclude", [True, False])
def test_dual_clip_changes_contributions_only(exclude: bool) -> None:
    ratios = torch.tensor([[1.0, 4.0, 2.0]], dtype=torch.float64)
    x = torch.ones_like(ratios)
    cfg = FIPOLossConfig(
        decay_rate=1,
        clip_range=None,
        dual_clip_participation_mask=exclude,
        chunk_size=2,
    )
    weights, stats = compute_fipo_influence(
        ratios.log(),
        prev_logprobs=x - 1,
        advantages=x,
        mask=x,
        cfg=cfg,
        ratio_clip_c=2.0,
    )
    expected = x.new_tensor([[2**0.25, 2**0.5, 2.0]])
    if not exclude:
        expected *= x.new_tensor([[2.0, 4.0, 1.0]])
    torch.testing.assert_close(weights, expected)
    torch.testing.assert_close(stats["future_kl"], expected.log())


def test_ratio_at_both_thresholds_contributes_without_safety_clamp() -> None:
    delta = torch.tensor([[math.log(10.0)]], dtype=torch.float64)
    weights, stats = compute_fipo_influence(
        delta,
        prev_logprobs=torch.zeros_like(delta),
        advantages=-delta,
        mask=torch.ones_like(delta),
        cfg=FIPOLossConfig(clip_range=None, safety_threshold=10.0),
        ratio_clip_c=10.0,
    )
    torch.testing.assert_close(stats["future_kl"], delta)
    torch.testing.assert_close(weights, torch.full_like(delta, 10.0))
    assert not stats["safety_triggered"].any()


def test_masked_nonfinite_values() -> None:
    curr = torch.tensor([[0.0, math.nan, math.inf, -math.inf, 1.0]])
    mask = torch.isfinite(curr)
    weights, stats = compute_fipo_influence(
        curr,
        prev_logprobs=torch.where(mask, 0.0, -curr),
        advantages=-curr,
        mask=mask,
        cfg=FIPOLossConfig(decay_rate=1, clip_range=None, safety_threshold=None),
    )
    expected = torch.tensor([[1 / 16, 0.0, 0.0, 0.0, 1.0]])
    torch.testing.assert_close(stats["future_kl"], expected)
    torch.testing.assert_close(weights, expected.exp())
    assert all(value.isfinite().all() for value in stats.values())
    assert not stats["safety_triggered"].any()


@pytest.mark.parametrize("dtype", DTYPES)
def test_unclipped_weight_has_safe_exponent(dtype: torch.dtype) -> None:
    curr = torch.full((2, 64), 1000.0, dtype=dtype)
    curr[1].neg_()
    mask = torch.ones_like(curr)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        weights, stats = compute_fipo_influence(
            curr,
            prev_logprobs=torch.zeros_like(curr),
            advantages=mask,
            mask=mask,
            cfg=FIPOLossConfig(clip_range=None, max_future_kl=1e100),
        )
    assert weights.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert (weights > 0).all()
    assert all(value.isfinite().all() for value in stats.values())
    assert stats["future_kl"][0, -1] == 20
    ceiling = math.log(torch.finfo(weights.dtype).max) / 2
    torch.testing.assert_close(weights[0, 0], weights.new_tensor(math.exp(ceiling)))


def _batch(
    delta: torch.Tensor, *, advantages: torch.Tensor | None = None
) -> tuple[torch.Tensor, BatchedDataDict]:
    batch, length = delta.shape
    prev = delta.new_full((batch, length + 1), -4.0)
    mask = torch.ones_like(prev)
    mask[:, 0] = 0
    adv = torch.ones_like(prev)
    if advantages is not None:
        adv[:, 1:] = advantages
    data = BatchedDataDict(
        {
            "input_ids": torch.zeros_like(prev, dtype=torch.long),
            "prev_logprobs": prev,
            "generation_logprobs": prev.clone(),
            "reference_policy_logprobs": prev - 0.15,
            "advantages": adv,
            "sample_mask": delta.new_ones(batch),
            "token_mask": mask,
        }
    )
    return (prev[:, 1:] + delta).requires_grad_(), data


def _evaluate(
    fn: ClippedPGLossFn, curr: torch.Tensor, data: BatchedDataDict
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    mask = data["token_mask"][:, 1:] * data["sample_mask"][:, None]
    loss, metrics = fn(
        next_token_logprobs=curr,
        data=data,
        global_valid_toks=mask.sum(),
        global_valid_seqs=mask.any(dim=1).sum().float(),
        global_objective_denominator=curr.new_tensor(2.0)
        if fn.normalization == "group_token_mean"
        else None,
    )
    return loss.detach(), torch.autograd.grad(loss, curr)[0], metrics


@pytest.mark.parametrize(
    "normalization", ["global_token_mean", "sequence_mean", "group_token_mean"]
)
@pytest.mark.parametrize("seed", [11, 42])
@pytest.mark.parametrize("mode", ["off", "unit_clip", "unchanged_policy"])
def test_standard_loss_parity(normalization: str, seed: int, mode: str) -> None:
    generator = torch.Generator().manual_seed(seed)
    delta = torch.randn(4, 17, generator=generator) * 0.35
    if mode == "unchanged_policy":
        delta.zero_()
    curr, data = _batch(delta, advantages=torch.randn(4, 17, generator=generator))
    data["token_mask"][:, 1:] = (torch.rand(4, 17, generator=generator) > 0.25).float()
    data["sample_mask"][1] = 0
    group_counts = (
        (data["token_mask"] * data["sample_mask"][:, None]).reshape(2, -1).sum(1)
    )
    data["group_token_mean_inverse_tokens"] = (
        group_counts.reciprocal().repeat_interleave(2)
    )
    baseline = ClippedPGLossFn(ClippedPGLossConfig(normalization=normalization))
    fipo = FIPOLossConfig(enabled=mode != "off", chunk_size=3)
    if mode == "unit_clip":
        fipo = FIPOLossConfig(enabled=True, clip_range=0.0, safety_threshold=None)
    fn = ClippedPGLossFn(ClippedPGLossConfig(normalization=normalization, fipo=fipo))
    expected_loss, expected_grad, expected_metrics = _evaluate(baseline, curr, data)
    loss, grad, metrics = _evaluate(fn, curr, data)
    assert torch.equal(loss, expected_loss)
    assert torch.equal(grad, expected_grad)
    assert {
        k: v for k, v in metrics.items() if k not in FIPO_METRICS
    } == expected_metrics
    if mode == "off":
        assert metrics == expected_metrics
        assert metrics.keys().isdisjoint(FIPO_METRICS)
        assert fn.metric_normalizations == baseline.metric_normalizations
    else:
        assert fn.metric_normalizations == {
            **baseline.metric_normalizations,
            **dict.fromkeys(FIPO_METRICS, MetricNormalizer.TOKENS),
        }
        assert metrics["fipo_influence_weight"] == 1
        if mode == "unchanged_policy":
            assert metrics["fipo_future_kl"] == metrics["fipo_clipfrac"] == 0


@pytest.mark.parametrize("level", ["full", "minimal"])
@pytest.mark.parametrize("safety", [None, 1.2])
def test_signed_actor_gradients_and_metrics(level: str, safety: float | None) -> None:
    ratios = torch.tensor([[1.5], [1.5], [4.0]], dtype=torch.float64)
    curr, data = _batch(
        ratios.log(), advantages=ratios.new_tensor([[1.0], [-1.0], [-1.0]])
    )
    data["sample_mask"][2] = 0
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            fipo=FIPOLossConfig(enabled=True, safety_threshold=safety),
            ratio_clip_max=1.0,
            reference_policy_kl_penalty=0,
            metrics_level=level,
        )
    )
    loss, grad, metrics = _evaluate(fn, curr, data)
    negative_weight = 1.0 if safety else 1.2
    expected_grad = (
        ratios.new_tensor([[-1.2], [negative_weight], [0.0]]) * 1.5 / (2 + 1e-8)
    )
    torch.testing.assert_close(grad, expected_grad)
    torch.testing.assert_close(loss, expected_grad.sum())
    if level == "minimal":
        assert metrics.keys() == fn.metric_normalizations.keys()
    else:
        assert metrics.keys() <= fn.metric_normalizations.keys()
    assert FIPO_METRICS <= metrics.keys()
    assert all(
        fn.metric_normalizations[name] == MetricNormalizer.TOKENS
        for name in FIPO_METRICS
    )
    assert metrics["fipo_future_kl"] == pytest.approx(math.log(1.5))
    assert metrics["fipo_influence_weight"] == pytest.approx(
        (1.2 + negative_weight) / 2
    )
    assert metrics["fipo_safety_triggered_ratio"] == pytest.approx(
        0.5 if safety else 0.0
    )
    assert metrics["fipo_clipfrac"] == pytest.approx(1.0)


@pytest.mark.parametrize("level", ["minimal", "full"])
def test_in_loss_filter_metric_registry(level: str) -> None:
    curr, data = _batch(torch.tensor([[0.0], [2.0]]))
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            fipo=FIPOLossConfig(enabled=True),
            metrics_level=level,
            seq_logprob_error_in_loss=True,
        ),
        seq_logprob_error_threshold=1.5,
    )
    _, _, metrics = _evaluate(fn, curr, data)
    assert pop_row_outputs([metrics]) == {SEQ_LOGPROB_KEEP_MASK_KEY: [1.0, 0.0]}
    assert metrics.keys() == fn.metric_normalizations.keys()
    assert FIPO_METRICS <= metrics.keys()
    assert all(
        fn.metric_normalizations[k] is MetricNormalizer.TOKENS for k in FIPO_METRICS
    )


@pytest.mark.parametrize("cispo", [False, True])
def test_actor_clipping_and_reference_kl(cispo: bool) -> None:
    ratios = torch.tensor([[1.1, 4.0, 0.9]], dtype=torch.float64)
    adv = ratios.new_tensor([[1.0, -1.0, -1.0]])
    curr, data = _batch(ratios.log(), advantages=adv)
    dual = None if cispo else 3.0
    cfg = FIPOLossConfig(
        enabled=True, decay_rate=1.0, clip_range=None, safety_threshold=None
    )
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            fipo=cfg,
            use_cispo=cispo,
            ratio_clip_c=dual,
            reference_policy_kl_penalty=0.25,
        )
    )
    loss, grad, metrics = _evaluate(fn, curr, data)
    baseline = ClippedPGLossFn(
        ClippedPGLossConfig(
            use_cispo=cispo,
            ratio_clip_c=dual,
            reference_policy_kl_penalty=0.25,
        )
    )
    _, _, standard = _evaluate(baseline, curr, data)
    assert metrics["kl_penalty"] == standard["kl_penalty"]
    ratio = (curr - data["prev_logprobs"][:, 1:]).exp()
    if cispo:
        actor = -adv * ratios.clamp(0.8, 1.2) * curr
        middle = 4.0
    else:
        actor = -adv * ratio.clamp_max(3.0)
        middle = 1.0
    weights = ratios.new_tensor(
        [[1.1 * middle**0.5 * 0.9**0.25, middle * 0.9**0.5, 0.9]]
    )
    kl_delta = data["reference_policy_logprobs"][:, 1:] - curr
    kl = (kl_delta.exp() - kl_delta - 1) * (curr - curr.detach()).exp()
    expected = (actor * weights + 0.25 * kl).sum() / (3 + 1e-8)
    torch.testing.assert_close(loss, expected.detach())
    torch.testing.assert_close(grad, torch.autograd.grad(expected, curr)[0])


@pytest.mark.parametrize(
    ("mode", "correction"),
    [
        (None, [[1.0, 2.0], [3.0, 3.0]]),
        ("tis", [[1.0, 1.5], [1.5, 1.5]]),
        ("icepop", [[1.0, 0.0], [0.0, 0.0]]),
        ("seq-mask-tis", [[1.0, 2.0], [0.0, 0.0]]),
    ],
)
def test_rollout_importance_sampling(
    mode: str | None, correction: list[list[float]]
) -> None:
    ratios = torch.tensor([[1.1, 1.05], [0.9, 0.95]], dtype=torch.float64)
    curr, data = _batch(ratios.log())
    data["generation_logprobs"][:, 1:] -= ratios.new_tensor(
        [[1.0, 2.0], [3.0, 3.0]]
    ).log()
    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type=mode,
        truncated_importance_sampling_ratio=1.5 if mode else None,
        truncated_importance_sampling_ratio_min=0.5 if mode else None,
        fipo=FIPOLossConfig(enabled=True, decay_rate=1, clip_range=None),
    )
    loss, grad, metrics = _evaluate(ClippedPGLossFn(cfg), curr, data)
    rollout = ratios.new_tensor(correction)
    weights = ratios.clone()
    weights[:, 0] *= ratios[:, 1].sqrt()
    expected = -ratios * rollout * weights / (4 + 1e-8)
    torch.testing.assert_close(loss, expected.sum())
    torch.testing.assert_close(grad, expected)
    assert metrics["sampling_importance_ratio"] == pytest.approx(rollout.mean().item())


@pytest.mark.parametrize("dtype", DTYPES)
def test_no_valid_tokens_preserves_graph(dtype: torch.dtype) -> None:
    curr, data = _batch(torch.full((2, 3), math.nan, dtype=dtype))
    data["token_mask"].zero_()
    data["advantages"].fill_(math.inf)
    data["prev_logprobs"].fill_(-math.inf)
    fn = ClippedPGLossFn(ClippedPGLossConfig(fipo=FIPOLossConfig(enabled=True)))
    loss, grad, metrics = _evaluate(fn, curr, data)
    assert loss == 0
    assert torch.equal(grad, torch.zeros_like(grad))
    assert all(metrics[name] == 0 for name in FIPO_METRICS)


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_nonfinite_tokens_have_zero_gradient(dtype: torch.dtype) -> None:
    delta = torch.tensor([[0.0, math.nan, math.inf, -math.inf, 0.0]], dtype=dtype)
    curr, data = _batch(delta)
    data["token_mask"][:, 2:5] = 0
    for key in (
        "advantages",
        "prev_logprobs",
        "generation_logprobs",
        "reference_policy_logprobs",
    ):
        data[key][:, 2:5] = -delta[:, 1:4]
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            fipo=FIPOLossConfig(enabled=True), use_importance_sampling_correction=True
        )
    )
    loss, grad, metrics = _evaluate(fn, curr, data)
    assert loss.isfinite() and grad.isfinite().all()
    assert torch.count_nonzero(grad[:, 1:4]) == 0
    assert torch.count_nonzero(grad) == 2
    assert all(math.isfinite(value) for value in metrics.values())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_large_batch_metric_precision(dtype: torch.dtype) -> None:
    delta = torch.ones((513, 128), dtype=dtype)
    delta[0, 0] = 0
    curr, data = _batch(delta, advantages=-torch.ones_like(delta))
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            fipo=FIPOLossConfig(enabled=True, decay_rate=5e-324),
            metrics_level="minimal",
            reference_policy_kl_penalty=0.0,
        )
    )
    loss, metrics = fn(
        next_token_logprobs=curr,
        data=data,
        global_valid_toks=torch.tensor(delta.numel()),
        global_valid_seqs=torch.tensor(len(delta)),
    )
    assert loss.isfinite()
    expected = (delta.numel() - 1) / delta.numel()
    assert metrics["fipo_safety_triggered_ratio"] == pytest.approx(expected)
    assert metrics["fipo_clipfrac"] == pytest.approx(expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_actor_products(dtype: torch.dtype) -> None:
    curr, data = _batch(torch.tensor([[12.0]], dtype=dtype))
    data["generation_logprobs"] -= 11.0
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            fipo=FIPOLossConfig(enabled=True),
            use_importance_sampling_correction=True,
            reference_policy_kl_penalty=0.0,
        )
    )
    loss, grad, metrics = _evaluate(fn, curr, data)
    assert loss.item() == pytest.approx(-math.exp(11.0) * 1.2**2)
    assert grad.item() == 0
    assert metrics["fipo_influence_weight"] == pytest.approx(1.2)
    assert metrics["sampling_importance_ratio"] == pytest.approx(math.exp(11.0))


def test_streaming_survivor_rescaling() -> None:
    curr, data = _batch(
        torch.tensor([[0.1, 0.4, 0.2], [0.3, 0.0, -0.3], [0.2, 0.2, 0.2]])
    )
    data["sample_mask"][2] = 0
    data["token_mask"][1, -1] = 0
    data["advantages"][0, 2] = -1
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            normalization="sequence_mean",
            fipo=FIPOLossConfig(enabled=True),
        )
    )
    _, _, expected = _evaluate(fn, curr, data)
    _, sums = StreamingObjectiveLoss(fn)(
        next_token_logprobs=curr,
        data=data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(1.0),
    )
    metrics = rescale_loss_metrics(
        sums,
        fn.metric_normalizations,
        token_factor=1 / 5,
        sequence_factor=1 / 2,
        loss_divisor_factor=1 / 2,
    )
    for key in FIPO_METRICS | {"loss"}:
        assert metrics[key] == pytest.approx(expected[key])
        assert metrics[key] != 0


def test_packing_wrapper_matches_unpacked() -> None:
    # Fused input preparation supplies float32 log probabilities on both paths.
    curr, data = _batch(torch.tensor([[0.0, 0.0, 0.0], [0.5, -0.25, 0.0]]))
    data["token_mask"][0, 1] = 0
    data["token_mask"][1, -1] = 0
    data["advantages"][1, 1] = -1
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            fipo=FIPOLossConfig(enabled=True, decay_rate=1, clip_range=0.125),
            reference_policy_kl_penalty=0.0,
        ),
        use_fused_linear_logprobs=True,
    )
    loss, grad, metrics = _evaluate(fn, curr, data)
    wrapped = SequencePackingLossWrapper(
        fn, prepare_loss_input, cu_seqlens_q=(0, 4, 7), cu_seqlens_q_padded=(0, 4, 8)
    )
    packed = torch.nn.functional.pad(curr, (0, 1)).reshape(1, -1)
    actual, stats = wrapped(packed, data, torch.tensor(2.0), data["token_mask"].sum())
    torch.testing.assert_close(actual, loss, rtol=0, atol=0)
    assert torch.equal(torch.autograd.grad(actual, curr)[0], grad)
    for key in FIPO_METRICS:
        assert stats[key] == metrics[key]


@pytest.mark.parametrize("layout", ["physical", "targets", "padded", "packed_tensor"])
def test_prepacked_target_alignment(layout: str) -> None:
    curr, data = _batch(torch.tensor([[0.0, 0.0, 0.0, 0.5, 0.25]]))
    if layout == "physical":
        data["cu_seqlens"] = torch.tensor([[0, 3, 6]])
    elif layout == "targets":
        data["cu_seqlens"] = [0, 2, 5]
    elif layout == "packed_tensor":
        data["cu_seqlens"] = PackedTensor(torch.tensor([0, 3, 6]), dim_to_pack=0)
    else:
        data["cu_seqlens"] = [0, 2, 4]
        data["cu_seqlens_padded"] = [torch.tensor([0, 3, 6])]
    fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            fipo=FIPOLossConfig(enabled=True, decay_rate=1, clip_range=None),
            reference_policy_kl_penalty=0.0,
            ratio_clip_max=2.0,
        )
    )
    _, grad, metrics = _evaluate(fn, curr, data)
    future = curr.new_tensor([[0.0, 0.0, 0.3125, 0.625, 0.25]])
    torch.testing.assert_close(grad, -(future + curr.detach() + 4).exp() / 5)
    assert metrics["fipo_future_kl"] == pytest.approx(future.mean().item())


@pytest.mark.parametrize("shape", [(1, 5), (2, 5)])
def test_rejects_ambiguous_prepacked_layout(shape: tuple[int, int]) -> None:
    curr, data = _batch(torch.zeros(shape))
    data["cu_seqlens"] = [0, 2, 4]
    fn = ClippedPGLossFn(ClippedPGLossConfig(fipo=FIPOLossConfig(enabled=True)))
    with pytest.raises(ValueError, match="cu_seqlens"):
        _evaluate(fn, curr, data)


def test_gradcheck_with_fixed_influence_and_pickle() -> None:
    delta = torch.tensor([[0.1, -0.15, 0.05]], dtype=torch.float64)
    adv = delta.new_tensor([[1.0, -2.0, 0.75]])
    curr, data = _batch(delta, advantages=adv)
    cfg = FIPOLossConfig(enabled=True, decay_rate=2.0, clip_range=None)
    fn = ClippedPGLossFn(ClippedPGLossConfig(fipo=cfg, reference_policy_kl_penalty=0.0))
    restored = pickle.loads(pickle.dumps(fn))
    loss, grad, metrics = _evaluate(restored, curr, data)
    assert restored.metric_normalizations == fn.metric_normalizations
    assert metrics == _evaluate(fn, curr, data)[2]
    mask = torch.ones_like(delta, dtype=torch.bool)
    fixed = _dense_reference(delta, mask=mask, participating=mask, decay=2.0).exp()

    def objective(x: torch.Tensor) -> torch.Tensor:
        ratio = (x - data["prev_logprobs"][:, 1:]).exp()
        return -(fixed * adv * ratio).sum() / (3 + 1e-8)

    assert torch.autograd.gradcheck(objective, (curr,))
    torch.testing.assert_close(loss, objective(curr).detach())
    torch.testing.assert_close(grad, torch.autograd.grad(objective(curr), curr)[0])


def test_high_only_requires_clip_range() -> None:
    with pytest.raises(
        ValidationError, match=r"clip_high_only=true requires fipo\.clip_range"
    ):
        FIPOLossConfig(clip_range=None, clip_high_only=True)


def test_yaml_round_trip() -> None:
    loaded = OmegaConf.create("""
    loss_fn:
      fipo:
        enabled: true
        decay_rate: 1.0
        clip_range: null
        safety_threshold: null
        chunk_size: 1
    """)
    cfg = ClippedPGLossConfig.model_validate(OmegaConf.to_container(loaded.loss_fn))
    yaml = OmegaConf.to_yaml(OmegaConf.create(cfg.model_dump()))
    restored = ClippedPGLossConfig.model_validate(
        OmegaConf.to_container(OmegaConf.create(yaml))
    )
    assert restored == cfg
    curr, data = _batch(torch.tensor([[0.0, math.log(4.0)]]))
    _, _, metrics = _evaluate(ClippedPGLossFn(restored), curr, data)
    assert metrics["fipo_influence_weight"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    "entrypoint", [EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.SINGLE_CONTROLLER]
)
@pytest.mark.parametrize(
    "conflict",
    [
        "disable_ppo_ratio",
        "force_on_policy_ratio",
        "sequence_level_importance_ratios",
        "score_centering",
    ],
)
def test_incompatible_loss_settings(entrypoint: EntryPoint, conflict: str) -> None:
    loss = ClippedPGLossConfig(
        fipo=FIPOLossConfig(enabled=True),
        disable_ppo_ratio=conflict == "disable_ppo_ratio",
        force_on_policy_ratio=conflict == "force_on_policy_ratio",
        sequence_level_importance_ratios=conflict == "sequence_level_importance_ratios",
        score_centering=conflict == "score_centering",
    )
    master = MasterConfig.model_construct(
        grpo=None if entrypoint == EntryPoint.PPO else GRPOConfig(),
        ppo=PPOConfig() if entrypoint == EntryPoint.PPO else None,
        loss_fn=loss,
    )
    with pytest.raises(
        ValueError, match=rf"loss_fn\.fipo\.enabled.*loss_fn\.{conflict}"
    ):
        check_common(master, entrypoint=entrypoint)


@pytest.mark.parametrize("cispo", [True, False])
@pytest.mark.parametrize(
    "entrypoint", [EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.SINGLE_CONTROLLER]
)
def test_compatible_loss_settings(cispo: bool, entrypoint: EntryPoint) -> None:
    master = MasterConfig.model_construct(
        grpo=None if entrypoint == EntryPoint.PPO else GRPOConfig(),
        ppo=PPOConfig() if entrypoint == EntryPoint.PPO else None,
        loss_fn=ClippedPGLossConfig(
            fipo=FIPOLossConfig(enabled=True),
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            use_cispo=cispo,
            ratio_clip_c=None if cispo else 3.0,
        ),
    )
    check_common(master, entrypoint=entrypoint)
