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

import math

import pytest
import torch

from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    MasterConfig,
    compute_and_apply_seq_logprob_error_masking,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import (
    CURR_LOGPROBS_KEY,
    ROW_OUTPUTS_KEY,
    SEQ_LOGPROB_ERROR_KEY,
    SEQ_LOGPROB_KEEP_MASK_KEY,
    MetricNormalizer,
)
from nemo_rl.algorithms.loss.utils import (
    pop_row_outputs,
    rescale_loss_metrics,
)
from nemo_rl.algorithms.loss.wrapper import SequencePackingLossWrapper
from nemo_rl.algorithms.utils import compute_seq_logprob_errors
from nemo_rl.config import EntryPoint
from nemo_rl.config.utils import skip_policy_logprob
from nemo_rl.config.validation.incompatible_checks.algo import check_common
from nemo_rl.config.validation.unsupported_checks.algo import (
    check_common as check_common_support,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from tests.unit.algorithms.test_opd_full import _full


def test_legacy_in_loss_filter_rejects_excluded_reward_statistics() -> None:
    config = MasterConfig.model_construct(
        grpo=GRPOConfig(
            num_prompts_per_step=1,
            num_generations_per_prompt=2,
            masked_reward_policy="exclude",
            seq_logprob_error_threshold=2.0,
        ),
        loss_fn=ClippedPGLossConfig(
            force_on_policy_ratio=True, seq_logprob_error_in_loss=True
        ),
        policy={"megatron_cfg": {"enabled": True}, "train_global_batch_size": 2},
    )
    with pytest.raises(ValueError, match="masked_reward_policy.*exclude"):
        check_common(config, entrypoint=EntryPoint.GRPO)
        check_common_support(config, entrypoint=EntryPoint.GRPO)

    for policy in ("include", "exclude_infra"):
        config.grpo.masked_reward_policy = policy
        check_common(config, entrypoint=EntryPoint.GRPO)
        check_common_support(config, entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"force_on_policy_ratio": False}, "force_on_policy_ratio"),
        ({"normalization": "sequence_mean"}, "normalization"),
        ({"positive_example_nll_weight": 0.1}, "NLL"),
    ],
)
def test_in_loss_filter_rejects_incompatible_loss_configuration(
    overrides: dict[str, bool | float], message: str
) -> None:
    """Opting in requires a loss compatible with survivor normalization."""
    cfg = ClippedPGLossConfig(
        force_on_policy_ratio=True, seq_logprob_error_in_loss=True
    )
    cfg = cfg.model_copy(update=overrides)
    config = MasterConfig.model_construct(
        grpo=GRPOConfig(seq_logprob_error_threshold=2.0),
        loss_fn=cfg,
        policy={"megatron_cfg": {"enabled": True}},
    )
    config.policy["train_global_batch_size"] = (
        config.grpo.num_prompts_per_step * config.grpo.num_generations_per_prompt
    )
    with pytest.raises(ValueError, match=message):
        check_common(config, entrypoint=EntryPoint.GRPO)
        check_common_support(config, entrypoint=EntryPoint.GRPO)


def _batch() -> tuple[BatchedDataDict, torch.Tensor]:
    current = torch.full((4, 3), -2.0, dtype=torch.float64)
    # Row 1 fails absolute error (>2) but passes signed geometric-mean TIS:
    # exp(mean(log(4), -log(4))) = 1. Row 2 passes absolute error (1.3)
    # but fails TIS (upper bound 1.2). Row 3 was masked before training.
    delta = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [math.log(4), -math.log(4), 0.0],
            [math.log(1.3), 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    generation = torch.cat([torch.zeros(4, 1), current - delta], dim=1)
    data = BatchedDataDict(
        {
            "token_mask": torch.tensor(
                [[0, 1, 1, 1], [0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 1, 1]],
                dtype=torch.float64,
            ),
            "sample_mask": torch.tensor([1.0, 1.0, 1.0, 0.0], dtype=torch.float64),
            "generation_logprobs": generation,
            "reference_policy_logprobs": generation - 0.2,
            "advantages": torch.tensor(
                [
                    [0.0, 1.0, 2.0, -1.0],
                    [0.0, 2.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 1.0, 1.0, 1.0],
                ],
                dtype=torch.float64,
            ),
        }
    )
    # Deliberately omit prev_logprobs: the single-forward path must not read it.
    return data, current


@pytest.mark.parametrize("chunks", [[4], [1, 1, 1, 1], [2, 2], [1, 3]])
@pytest.mark.parametrize("kl_penalty", [0.0, 0.1])
@pytest.mark.parametrize("metrics_level", ["full", "minimal"])
def test_accumulated_loss_and_gradients_match_upstream_mask(
    chunks, kl_penalty, metrics_level
):
    """Post-backward global scaling matches pre-masking, even with empty chunks."""
    data, values = _batch()
    cfg = ClippedPGLossConfig(
        force_on_policy_ratio=True,
        normalization="global_token_mean",
        reference_policy_kl_penalty=kl_penalty,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="seq-mask-tis",
        truncated_importance_sampling_ratio_min=0.8,
        truncated_importance_sampling_ratio=1.2,
        metrics_level=metrics_level,
    )
    expected_data = data.select_indices(list(range(4)))
    expected_data["sample_mask"] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    expected_lp = values.clone().requires_grad_()
    expected_loss, expected_metrics = ClippedPGLossFn(cfg)(
        next_token_logprobs=expected_lp,
        data=expected_data,
        global_valid_seqs=torch.tensor(2.0),
        global_valid_toks=torch.tensor(4.0),
    )
    expected_loss.backward()

    loss_fn = ClippedPGLossFn(
        cfg.model_copy(update={"seq_logprob_error_in_loss": True}),
        seq_logprob_error_threshold=2.0,
    )
    actual_lp = values.clone().requires_grad_()
    metrics = []
    keep_mask = []
    start = 0
    for size in chunks:
        end = start + size
        loss, chunk_metrics = loss_fn(
            next_token_logprobs=actual_lp[start:end],
            data=data.slice(start, end),
            global_valid_seqs=torch.tensor(3.0),
            global_valid_toks=torch.tensor(6.0),
        )
        loss.backward()
        # The per-row keep mask is not a metric; workers pop it before reduction.
        keep_mask.extend(chunk_metrics.pop(SEQ_LOGPROB_KEEP_MASK_KEY))
        assert chunk_metrics.keys() == loss_fn.metric_normalizations.keys()
        metrics.append(chunk_metrics)
        start = end
    # Only row 1 exceeds the threshold; row 3's own sample_mask is applied later.
    assert keep_mask == [1.0, 0.0, 1.0, 1.0]

    kept_toks = sum(m["seq_logprob_error_valid_tokens"] for m in metrics)
    kept_seqs = sum(m["seq_logprob_error_valid_seqs"] for m in metrics)
    assert kept_toks == 4  # includes the TIS-only rejected row
    assert kept_seqs == 2
    assert sum(m["num_masked_seqs_by_logprob_error"] for m in metrics) == 1
    torch.testing.assert_close(actual_lp.grad * (6 / kept_toks), expected_lp.grad)
    rescaled = [
        rescale_loss_metrics(
            m,
            loss_fn.metric_normalizations,
            token_factor=6 / kept_toks,
            sequence_factor=3 / kept_seqs,
            loss_divisor_factor=6 / kept_toks,
        )
        for m in metrics
    ]
    for key in (
        "loss",
        "is_oob_ratio",
        "token_mult_prob_error",
        "kl_penalty",
        "num_valid_samples",
    ):
        assert sum(m[key] for m in rescaled) == pytest.approx(expected_metrics[key])
    assert sum(m["loss"] for m in rescaled) == pytest.approx(expected_loss.item())
    # Loss-local filtering must not change rollout/advantage bookkeeping.
    assert data["sample_mask"].tolist() == [1.0, 1.0, 1.0, 0.0]


@pytest.mark.parametrize("chunks", [[4], [1, 1, 1, 1], [2, 2], [1, 3]])
@pytest.mark.parametrize("kl_penalty", [0.0, 0.1])
@pytest.mark.parametrize("metrics_level", ["full", "minimal"])
def test_split_api_survivor_division_matches_upstream_mask(
    chunks, kl_penalty, metrics_level
):
    """SingleController's N=1 chunk sums divided by survivors match pre-masking."""
    data, values = _batch()
    cfg = ClippedPGLossConfig(
        force_on_policy_ratio=True,
        normalization="global_token_mean",
        reference_policy_kl_penalty=kl_penalty,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="seq-mask-tis",
        truncated_importance_sampling_ratio_min=0.8,
        truncated_importance_sampling_ratio=1.2,
        metrics_level=metrics_level,
    )
    expected_data = data.select_indices(list(range(4)))
    expected_data["sample_mask"] = torch.tensor([1.0, 0.0, 1.0, 0.0])
    expected_lp = values.clone().requires_grad_()
    expected_loss, expected_metrics = ClippedPGLossFn(cfg)(
        next_token_logprobs=expected_lp,
        data=expected_data,
        global_valid_seqs=torch.tensor(2.0),
        global_valid_toks=torch.tensor(4.0),
    )
    expected_loss.backward()

    loss_fn = ClippedPGLossFn(
        cfg.model_copy(update={"seq_logprob_error_in_loss": True}),
        seq_logprob_error_threshold=2.0,
    )
    actual_lp = values.clone().requires_grad_()
    metrics = []
    start = 0
    for size in chunks:
        end = start + size
        loss, chunk_metrics = loss_fn(
            next_token_logprobs=actual_lp[start:end],
            data=data.slice(start, end),
            global_valid_seqs=torch.tensor(1.0),
            global_valid_toks=torch.tensor(1.0),
        )
        loss.backward()
        chunk_metrics.pop(SEQ_LOGPROB_KEEP_MASK_KEY)
        metrics.append(chunk_metrics)
        start = end

    kept_toks = sum(m["seq_logprob_error_valid_tokens"] for m in metrics)
    kept_seqs = sum(m["seq_logprob_error_valid_seqs"] for m in metrics)
    torch.testing.assert_close(actual_lp.grad / kept_toks, expected_lp.grad)
    rescaled = [
        rescale_loss_metrics(
            m,
            loss_fn.metric_normalizations,
            token_factor=1 / kept_toks,
            sequence_factor=1 / kept_seqs,
            loss_divisor_factor=1 / kept_toks,
        )
        for m in metrics
    ]
    for key in (
        "loss",
        "is_oob_ratio",
        "token_mult_prob_error",
        "kl_penalty",
        "num_valid_samples",
    ):
        assert sum(m[key] for m in rescaled) == pytest.approx(expected_metrics[key])


def test_rescale_loss_metrics_scales_listed_metrics():
    rescaled = rescale_loss_metrics(
        {"tok": 2.0, "seq": 2.0, "raw": 2.0},
        {
            "tok": MetricNormalizer.TOKENS,
            "seq": MetricNormalizer.SEQUENCES,
            "raw": MetricNormalizer.NONE,
        },
        token_factor=3.0,
        sequence_factor=5.0,
        loss_divisor_factor=7.0,
    )
    assert rescaled == {"tok": 6.0, "seq": 10.0, "raw": 2.0}


def test_rescale_loss_metrics_rejects_unlisted_metric():
    with pytest.raises(ValueError, match="'other' is missing"):
        rescale_loss_metrics(
            {"other": 2.0},
            {},
            token_factor=3.0,
            sequence_factor=5.0,
            loss_divisor_factor=3.0,
        )


@pytest.mark.parametrize(
    ("forced", "threshold", "in_loss", "expected"),
    [
        (False, None, False, False),
        (True, None, False, True),
        (True, 2.0, False, False),
        (True, 2.0, True, True),
    ],
)
def test_skip_policy_logprob(forced, threshold, in_loss, expected):
    loss_cfg = ClippedPGLossConfig.model_construct(
        force_on_policy_ratio=forced, seq_logprob_error_in_loss=in_loss
    )
    grpo = GRPOConfig(seq_logprob_error_threshold=threshold)
    assert skip_policy_logprob(loss_cfg, grpo) is expected


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_rejected_nonfinite_logprobs_do_not_poison_loss(bad_value):
    data, values = _batch()
    values[1, :2] = bad_value
    lp = values.requires_grad_()
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            seq_logprob_error_in_loss=True,
            force_on_policy_ratio=True,
            reference_policy_kl_penalty=0,
        ),
        seq_logprob_error_threshold=2.0,
    )
    loss, metrics = loss_fn(
        next_token_logprobs=lp,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(lp.grad).all()
    assert torch.count_nonzero(lp.grad[1]) == 0
    assert metrics["seq_logprob_error_valid_tokens"] == 4


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("poison", ["policy", "reference"])
def test_rejected_nonfinite_logprobs_stay_contained_under_reference_kl(
    bad_value: float, poison: str
) -> None:
    """The KL term must not resurrect a rejected sequence's nonfinite logprob."""
    data, values = _batch()
    if poison == "policy":
        values[1, :2] = bad_value
    else:
        data["reference_policy_logprobs"][1, 1:3] = bad_value
    lp = values.requires_grad_()
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            seq_logprob_error_in_loss=True,
            force_on_policy_ratio=True,
            normalization="global_token_mean",
            reference_policy_kl_penalty=0.1,
        ),
        seq_logprob_error_threshold=2.0,
    )
    loss, metrics = loss_fn(
        next_token_logprobs=lp,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(lp.grad).all()
    assert torch.count_nonzero(lp.grad[1]) == 0
    assert math.isfinite(metrics["kl_penalty"])
    assert metrics["seq_logprob_error_valid_tokens"] == 4


def test_sequence_error_uses_only_loss_tokens_and_preserves_threshold_boundary():
    policy = torch.zeros(3, 3, requires_grad=True)
    generation = torch.tensor(
        [
            [math.log(2), math.log(2), float("nan")],
            [100.0, 100.0, 100.0],
            [0.0, 0.0, 0.0],
        ]
    )
    errors, valid, _ = compute_seq_logprob_errors(
        policy_logprobs=policy,
        generation_logprobs=generation,
        token_mask=torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]),
        sample_mask=torch.tensor([1.0, 0.0, 1.0]),
    )
    assert errors.tolist() == [2.0, 0.0, 0.0]
    assert valid.tolist() == [True, False, False]
    assert not errors.requires_grad


def test_all_rejected_loss_reports_zero_survivors_and_zero_gradient():
    data, values = _batch()
    lp = values.requires_grad_()
    loss, metrics = ClippedPGLossFn(
        ClippedPGLossConfig(
            seq_logprob_error_in_loss=True,
            force_on_policy_ratio=True,
            reference_policy_kl_penalty=0,
        ),
        seq_logprob_error_threshold=0.5,
    )(
        next_token_logprobs=lp,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    loss.backward()
    assert loss.item() == 0
    assert torch.count_nonzero(lp.grad) == 0
    assert metrics["seq_logprob_error_valid_tokens"] == 0
    assert metrics["num_masked_seqs_by_logprob_error"] == 3


def test_in_loss_filter_requires_threshold() -> None:
    cfg = ClippedPGLossConfig(
        force_on_policy_ratio=True, seq_logprob_error_in_loss=True
    )
    config = MasterConfig.model_construct(
        grpo=GRPOConfig(seq_logprob_error_threshold=None), loss_fn=cfg
    )
    with pytest.raises(ValueError, match="requires seq_logprob_error_threshold"):
        check_common(config, entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize("threshold", [None, 2.0])
@pytest.mark.parametrize("force_on_policy_ratio", [False, True])
def test_disabled_in_loss_filter_keeps_existing_loss_contract(
    threshold: float | None, force_on_policy_ratio: bool
) -> None:
    data, values = _batch()
    data["prev_logprobs"] = torch.cat([torch.zeros(4, 1), values], dim=1)
    cfg = ClippedPGLossConfig(
        force_on_policy_ratio=force_on_policy_ratio, reference_policy_kl_penalty=0
    )
    loss_fn = ClippedPGLossFn(cfg, seq_logprob_error_threshold=threshold)
    assert not loss_fn.requires_survivor_normalization
    actual_values = values.clone().requires_grad_()
    expected_values = values.clone().requires_grad_()
    loss, metrics = loss_fn(
        next_token_logprobs=actual_values,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    expected_loss, expected_metrics = ClippedPGLossFn(cfg)(
        next_token_logprobs=expected_values,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    assert metrics["num_valid_samples"] == 3
    assert "seq_logprob_error_valid_tokens" not in metrics
    assert metrics == expected_metrics
    loss.backward()
    expected_loss.backward()
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(actual_values.grad, expected_values.grad)


def test_packed_loss_preserves_sequence_decisions_and_survivor_counts():
    """Per-sequence packing must sum counts, never normalize each sequence alone."""
    data, values = _batch()
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            seq_logprob_error_in_loss=True,
            force_on_policy_ratio=True,
            reference_policy_kl_penalty=0,
        ),
        seq_logprob_error_threshold=2.0,
    )
    expected_lp = values.clone().requires_grad_()
    expected_loss, expected_metrics = loss_fn(
        next_token_logprobs=expected_lp,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    expected_loss.backward()
    packed_lp = values.clone().requires_grad_()
    lengths = (4, 3, 2, 4)
    stream = torch.cat(
        [
            torch.cat([packed_lp[i, : length - 1], torch.zeros(1)])
            for i, length in enumerate(lengths)
        ]
    ).unsqueeze(0)

    def prepare_logprobs(*, logits, data, **_kwargs):
        # Stand in only for the logits-to-logprobs projection. The real wrapper
        # must split the packed stream, slice masks, and aggregate the real loss.
        return {"next_token_logprobs": logits[:, :-1]}, data

    wrapper = SequencePackingLossWrapper(
        loss_fn=loss_fn,
        prepare_fn=prepare_logprobs,
        cu_seqlens_q=torch.tensor([0, 4, 7, 9, 13]),
    )
    loss, metrics = wrapper(
        next_token_logits=stream,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    loss.backward()
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(packed_lp.grad, expected_lp.grad)
    for key in (
        "seq_logprob_error_valid_tokens",
        "seq_logprob_error_valid_seqs",
        "num_masked_seqs_by_logprob_error",
        # Per-sequence keep masks are joined in row order, not summed.
        SEQ_LOGPROB_KEEP_MASK_KEY,
    ):
        assert metrics[key] == expected_metrics[key]


def _loss(emit: bool, *, seq_error: bool = False) -> ClippedPGLossFn:
    return ClippedPGLossFn(
        ClippedPGLossConfig(force_on_policy_ratio=True, reference_policy_kl_penalty=0),
        return_curr_logprobs=emit,
        return_seq_logprob_error=seq_error,
    )


@pytest.mark.parametrize("emit", [False, True])
def test_loss_emits_unmasked_curr_logprobs_only_when_asked(emit):
    data, values = _batch()
    loss_fn = _loss(emit)
    _, metrics = loss_fn(
        next_token_logprobs=values,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    if not emit:
        assert loss_fn.row_output_kinds == {}
        assert ROW_OUTPUTS_KEY not in metrics
        return
    assert loss_fn.row_output_kinds == {CURR_LOGPROBS_KEY: "token"}
    assert list(metrics[ROW_OUTPUTS_KEY]) == [CURR_LOGPROBS_KEY]
    rows = metrics[ROW_OUTPUTS_KEY][CURR_LOGPROBS_KEY]
    # One float32 CPU row per batch row, including the sample_mask=0 row,
    # equal to the forward's logprobs (not masked).
    assert len(rows) == values.shape[0]
    torch.testing.assert_close(torch.stack(rows), values.float())
    assert all(r.dtype == torch.float32 and r.device.type == "cpu" for r in rows)


@pytest.mark.parametrize("in_loss", [False, True])
def test_loss_emits_seq_logprob_error_per_row_with_nan_for_masked_rows(in_loss):
    data, values = _batch()
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            seq_logprob_error_in_loss=in_loss,
            force_on_policy_ratio=True,
            reference_policy_kl_penalty=0,
        ),
        seq_logprob_error_threshold=2.0 if in_loss else None,
        return_seq_logprob_error=True,
    )
    _, metrics = loss_fn(
        next_token_logprobs=values,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    assert loss_fn.row_output_kinds == {SEQ_LOGPROB_ERROR_KEY: "sample"}
    errors = metrics[ROW_OUTPUTS_KEY][SEQ_LOGPROB_ERROR_KEY]
    # Mean of exp(|generation - policy|) over each row's loss tokens; row 3 was
    # masked before training, so it has no valid tokens. The in-loss filter
    # rejects row 1 (4.0 > 2.0), which keeps its error.
    torch.testing.assert_close(
        torch.tensor(errors),
        torch.tensor([1.0, 4.0, 1.3, float("nan")]),
        equal_nan=True,
    )


def test_pop_row_outputs_joins_each_output_in_row_order():
    rows = [torch.tensor([-1.0]), torch.tensor([-2.0, -3.0]), torch.tensor([-4.0])]
    metrics = [
        {
            "loss": 1.0,
            SEQ_LOGPROB_KEEP_MASK_KEY: [1.0],
            ROW_OUTPUTS_KEY: {
                CURR_LOGPROBS_KEY: rows[:1],
                SEQ_LOGPROB_ERROR_KEY: [1.5],
            },
        },
        {
            "loss": 2.0,
            SEQ_LOGPROB_KEEP_MASK_KEY: [0.0],
            ROW_OUTPUTS_KEY: {
                CURR_LOGPROBS_KEY: rows[1:],
                SEQ_LOGPROB_ERROR_KEY: [2.5, 3.5],
            },
        },
        {"loss": 3.0},
    ]
    row_outputs = pop_row_outputs(metrics)
    assert row_outputs[SEQ_LOGPROB_KEEP_MASK_KEY] == [1.0, 0.0]
    assert row_outputs[CURR_LOGPROBS_KEY] == rows
    assert row_outputs[SEQ_LOGPROB_ERROR_KEY] == [1.5, 2.5, 3.5]
    # What is left are plain metrics for the reducers.
    assert metrics == [{"loss": 1.0}, {"loss": 2.0}, {"loss": 3.0}]
    assert pop_row_outputs([{"loss": 1.0}]) == {}


@pytest.mark.parametrize("output", ["return_curr_logprobs", "return_seq_logprob_error"])
def test_row_outputs_reject_enabled_opd_full(output):
    with pytest.raises(ValueError, match="not supported with opd_full"):
        ClippedPGLossFn(
            ClippedPGLossConfig(disable_ppo_ratio=True, reference_policy_kl_penalty=0),
            opd_full=_full(),
            **{output: True},
        )


def test_packed_wrapper_joins_curr_logprobs_rows_in_row_order():
    data, _ = _batch()
    values = -torch.arange(1, 13, dtype=torch.float64).reshape(4, 3) * 0.25
    loss_fn = _loss(True, seq_error=True)
    lengths = (4, 3, 2, 4)
    stream = torch.cat(
        [
            torch.cat([values[i, : length - 1], torch.zeros(1)])
            for i, length in enumerate(lengths)
        ]
    ).unsqueeze(0)

    def prepare_logprobs(*, logits, data, **_kwargs):
        return {"next_token_logprobs": logits[:, :-1]}, data

    wrapper = SequencePackingLossWrapper(
        loss_fn=loss_fn,
        prepare_fn=prepare_logprobs,
        cu_seqlens_q=torch.tensor([0, 4, 7, 9, 13]),
    )
    _, metrics = wrapper(
        next_token_logits=stream,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    _, unpacked = loss_fn(
        next_token_logprobs=values,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    torch.testing.assert_close(
        torch.tensor(metrics[ROW_OUTPUTS_KEY][SEQ_LOGPROB_ERROR_KEY]),
        torch.tensor(unpacked[ROW_OUTPUTS_KEY][SEQ_LOGPROB_ERROR_KEY]),
        equal_nan=True,
    )
    rows = metrics[ROW_OUTPUTS_KEY][CURR_LOGPROBS_KEY]
    assert [r.numel() for r in rows] == [length - 1 for length in lengths]
    for i, (row, length) in enumerate(zip(rows, lengths)):
        torch.testing.assert_close(row, values[i, : length - 1].float())


def test_in_loss_keep_mask_reproduces_the_separate_pass_sample_mask():
    """Applied to sample_mask, the loss's keep mask equals the separate pass's mask.

    That is the mask PPO's critic trains on, so the flag must not change it.
    """
    data, current = _batch()
    separate = data.select_indices(list(range(4)))
    separate["prev_logprobs"] = torch.cat(
        [torch.zeros(4, 1, dtype=current.dtype), current], dim=1
    )
    compute_and_apply_seq_logprob_error_masking(
        separate, rewards=torch.zeros(4), seq_logprob_error_threshold=2.0
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            seq_logprob_error_in_loss=True,
            force_on_policy_ratio=True,
            reference_policy_kl_penalty=0,
        ),
        seq_logprob_error_threshold=2.0,
    )
    _, metrics = loss_fn(
        next_token_logprobs=current,
        data=data,
        global_valid_seqs=torch.tensor(3.0),
        global_valid_toks=torch.tensor(6.0),
    )
    keep = torch.tensor(metrics[SEQ_LOGPROB_KEEP_MASK_KEY], dtype=torch.float64)
    torch.testing.assert_close(data["sample_mask"] * keep, separate["sample_mask"])
    assert separate["sample_mask"].tolist() == [1.0, 0.0, 1.0, 0.0]


def _weighted_error_rows(weights: list[float]) -> BatchedDataDict:
    """Two rows judged at threshold 1.5: row 0 errs 2.0 (fails), row 1 errs 1.3 (passes)."""
    delta = torch.tensor([[math.log(2), math.log(2)], [math.log(1.3), math.log(1.3)]])
    policy = torch.full((2, 2), -1.0)
    return BatchedDataDict(
        {
            "token_mask": torch.ones(2, 3),
            "sample_mask": torch.tensor(weights),
            "prev_logprobs": torch.cat([torch.zeros(2, 1), policy], dim=1),
            "generation_logprobs": torch.cat(
                [torch.zeros(2, 1), policy - delta], dim=1
            ),
        }
    )


@pytest.mark.parametrize("weight", [0.5, 2.0])
def test_sequence_error_ignores_the_sample_weight(weight: float) -> None:
    """A dataset loss_multiplier must not turn exp(|delta|) into exp(w * |delta|)."""
    data = _weighted_error_rows([weight, weight])
    errors, valid, _ = compute_seq_logprob_errors(
        policy_logprobs=data["prev_logprobs"][:, 1:],
        generation_logprobs=data["generation_logprobs"][:, 1:],
        token_mask=data["token_mask"][:, 1:],
        sample_mask=data["sample_mask"],
    )
    torch.testing.assert_close(errors, torch.tensor([2.0, 1.3]))
    assert valid.tolist() == [True, True]


@pytest.mark.parametrize("weight", [0.5, 2.0])
def test_separate_pass_judges_weighted_rows_by_their_unweighted_error(
    weight: float,
) -> None:
    # Weighted, w=0.5 would keep row 0 (exp(0.5 * log 2) = 1.41) and w=2.0
    # would reject row 1 (exp(2 * log 1.3) = 1.69).
    data = _weighted_error_rows([weight, weight])
    metrics = compute_and_apply_seq_logprob_error_masking(
        data, rewards=torch.tensor([1.0, 0.0]), seq_logprob_error_threshold=1.5
    )
    # The rejected row leaves the loss; the kept one keeps its weight.
    assert data["sample_mask"].tolist() == [0.0, weight]
    assert metrics["num_masked_seqs"] == 1
    assert metrics["masked_correct_pct"] == 1.0
    assert metrics["max_seq_mult_prob_error"] == pytest.approx(2.0)
    assert metrics["max_seq_mult_prob_error_after_mask"] == pytest.approx(1.3)


def test_owner_pooling_counts_each_token_once_whatever_the_row_weight() -> None:
    # One owner: row 0 (weight 2.0) errs 2.0, row 1 (weight 0.5) errs 1.0, one
    # token each. Unweighted, the owner errs 1.5; weighting the token counts
    # would give (2 * 2.0 + 0.5 * 1.0) / 2.5 = 1.8 and reject it.
    policy = torch.full((2, 1), -1.0)
    delta = torch.tensor([[math.log(2)], [0.0]])
    data = BatchedDataDict(
        {
            "token_mask": torch.ones(2, 2),
            "sample_mask": torch.tensor([2.0, 0.5]),
            "prev_logprobs": torch.cat([torch.zeros(2, 1), policy], dim=1),
            "generation_logprobs": torch.cat(
                [torch.zeros(2, 1), policy - delta], dim=1
            ),
        }
    )
    metrics = compute_and_apply_seq_logprob_error_masking(
        data,
        rewards=torch.zeros(2),
        seq_logprob_error_threshold=1.6,
        row_owner=torch.tensor([0, 0]),
    )
    assert metrics["num_masked_seqs"] == 0
    assert data["sample_mask"].tolist() == [2.0, 0.5]


@pytest.mark.parametrize(("weight", "threshold"), [(0.5, 2.0), (2.0, 1.5)])
def test_in_loss_guard_and_token_mult_prob_error_ignore_the_sample_weight(
    weight: float, threshold: float
) -> None:
    """Rows 0-2 err 1.0, 4.0 and 1.3 unweighted. Weighted, w=0.5 would keep row 1
    at threshold 2.0 (exp(0.5 * log 4) = 2) and w=2.0 would reject row 2 at 1.5."""
    data, current = _batch()
    data["sample_mask"] = data["sample_mask"] * weight
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            seq_logprob_error_in_loss=True,
            force_on_policy_ratio=True,
            reference_policy_kl_penalty=0,
        ),
        seq_logprob_error_threshold=threshold,
    )
    _, metrics = loss_fn(
        next_token_logprobs=current,
        data=data,
        global_valid_seqs=torch.tensor(3.0 * weight),
        global_valid_toks=torch.tensor(6.0 * weight),
    )
    assert metrics[SEQ_LOGPROB_KEEP_MASK_KEY][:3] == [1.0, 0.0, 1.0]

    # Without the guard every row is measured: mean exp(|delta|) over the
    # weighted tokens, (3 * 1 + 2 * 4 + 1.3) / 6, for any uniform weight.
    _, metrics = ClippedPGLossFn(
        ClippedPGLossConfig(force_on_policy_ratio=True, reference_policy_kl_penalty=0)
    )(
        next_token_logprobs=current,
        data=data,
        global_valid_seqs=torch.tensor(3.0 * weight),
        global_valid_toks=torch.tensor(6.0 * weight),
    )
    assert metrics["token_mult_prob_error"] == pytest.approx((3 + 8 + 1.3) / 6)


@pytest.mark.parametrize("weight", [0.5, 1.0, 2.0])
def test_sequence_importance_ratio_ignores_the_sample_weight(weight: float) -> None:
    """One row, 3 tokens, prev - gen = log 2 each: the ratio is 2 ** 3 = 8 for any
    weight. Weighted, w=0.5 would give 2 ** 1.5 and w=2.0 would give 2 ** 6."""
    current = torch.full((1, 3), -1.0, dtype=torch.float64)
    prev = torch.cat([torch.zeros(1, 1, dtype=torch.float64), current], dim=1)
    token_mask = torch.tensor([[0.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    data = BatchedDataDict(
        {
            "token_mask": token_mask,
            "sample_mask": torch.tensor([weight], dtype=torch.float64),
            "prev_logprobs": prev,
            "generation_logprobs": prev - math.log(2) * token_mask,
            "advantages": torch.ones(1, 4, dtype=torch.float64),
        }
    )
    _, metrics = ClippedPGLossFn(
        ClippedPGLossConfig(
            sequence_level_importance_ratios=True,
            use_importance_sampling_correction=True,
            normalization="sequence_mean",
            reference_policy_kl_penalty=0,
        )
    )(
        next_token_logprobs=current,
        data=data,
        global_valid_seqs=torch.tensor(weight),
        global_valid_toks=torch.tensor(3.0 * weight),
    )
    assert metrics["sampling_importance_ratio"] == pytest.approx(8.0)


@pytest.mark.parametrize("seq_logprob_error_in_loss", [False, True])
def test_token_mult_prob_error_ignores_overflowing_masked_out_tokens(
    seq_logprob_error_in_loss: bool,
) -> None:
    """Guards the zeroing of prev/generation logprobs outside the mask in ClippedPGLossFn:
    without it, exp(|delta|) on a padding, previously masked or rejected token overflows
    to inf and masked_mean's inf * 0 makes token_mult_prob_error NaN."""

    def run(poison: bool) -> dict:
        data, current = _batch()
        if poison:
            generation = data["generation_logprobs"].clone()
            generation[1, 3] = -float("inf")  # padding: token_mask is 0
            generation[3, 1:] = -1e4  # row masked before training
            if seq_logprob_error_in_loss:
                # Row 1 is rejected by the in-loss guard (error > 2.0).
                generation[1, 1] = generation[1, 1] - 1e4
            data["generation_logprobs"] = generation
        _, metrics = ClippedPGLossFn(
            ClippedPGLossConfig(
                seq_logprob_error_in_loss=seq_logprob_error_in_loss,
                force_on_policy_ratio=True,
                reference_policy_kl_penalty=0,
            ),
            seq_logprob_error_threshold=2.0 if seq_logprob_error_in_loss else None,
        )(
            next_token_logprobs=current,
            data=data,
            global_valid_seqs=torch.tensor(3.0),
            global_valid_toks=torch.tensor(6.0),
        )
        return metrics

    clean = run(poison=False)
    poisoned = run(poison=True)
    # Every poisoned token is outside the trained mask, so nothing changes.
    assert math.isfinite(poisoned["token_mult_prob_error"])
    assert poisoned["token_mult_prob_error"] == clean["token_mult_prob_error"]
