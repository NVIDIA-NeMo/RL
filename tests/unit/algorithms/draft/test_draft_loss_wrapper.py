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

import sys
import types
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from nemo_rl.algorithms.loss.draft import DEFAULT_DRAFT_TOKEN_CHUNK_SIZE
from nemo_rl.algorithms.loss.loss_functions import DraftCrossEntropyLossFn
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

DRAFT_STEP_PAYLOAD_KEY = "_draft_step_payload"


def _mock_step_state_without_megatron() -> tuple[types.ModuleType, types.ModuleType]:
    module = types.ModuleType("nemo_rl.models.megatron.draft.step_state")
    module.DRAFT_STEP_PAYLOAD_KEY = DRAFT_STEP_PAYLOAD_KEY
    module.DRAFT_LOSS_METRIC_KEY = "draft_loss"
    module.DRAFT_AUX_LOSS_KEY = "draft_aux_loss_tensor"
    module.DraftStepState = MagicMock()
    package = types.ModuleType("nemo_rl.models.megatron.draft")
    package.step_state = module
    return package, module


@patch("nemo_rl.algorithms.loss.wrapper.DraftCrossEntropyLossFn")
def test_draft_loss_wrapper_combines_policy_and_draft_loss(mock_draft_loss_cls):
    """DraftLossWrapper should add the weighted draft loss to the policy loss."""
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper

    policy_loss = torch.tensor(3.0, requires_grad=True)
    draft_loss = torch.tensor(2.0, requires_grad=True)
    metrics = {"loss": policy_loss.item(), "policy_metric": 1.0}
    next_token_logits = torch.randn(1, 2, 3)
    data = BatchedDataDict({})
    global_valid = torch.tensor(1)

    policy_loss_fn = MagicMock(return_value=(policy_loss, metrics.copy()))
    prepare_fn = MagicMock(return_value=({"prepared": torch.tensor(1.0)}, data))
    draft_loss_fn = MagicMock(return_value=draft_loss)
    mock_draft_loss_cls.return_value = draft_loss_fn

    wrapper = DraftLossWrapper(
        loss_fn=policy_loss_fn,
        prepare_fn=prepare_fn,
        data_dict=data,
        loss_weight=0.5,
    )

    combined_loss, combined_metrics = wrapper(
        next_token_logits=next_token_logits,
        data=data,
        global_valid_seqs=global_valid,
        global_valid_toks=global_valid,
    )

    assert combined_loss.item() == 4.0
    assert combined_metrics["loss"] == policy_loss.item()
    assert combined_metrics["total_loss"] == combined_loss.item()
    assert combined_metrics["draft_loss"] == draft_loss.item()
    assert combined_metrics["policy_metric"] == metrics["policy_metric"]
    combined_loss.backward()
    assert policy_loss.grad.item() == 1.0
    assert draft_loss.grad.item() == 0.5


@patch("nemo_rl.algorithms.loss.wrapper.DraftCrossEntropyLossFn")
def test_draft_loss_wrapper_reports_draft_loss_when_weight_is_zero(
    mock_draft_loss_cls,
):
    """A zero draft-loss weight should not suppress draft-loss reporting."""
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper

    policy_loss = torch.tensor(5.0)
    draft_loss = torch.tensor(1.5)
    next_token_logits = torch.randn(1, 2, 3)
    data = BatchedDataDict({})
    global_valid = torch.tensor(1)

    policy_loss_fn = MagicMock(return_value=(policy_loss, {"loss": policy_loss.item()}))
    prepare_fn = MagicMock(return_value=({"prepared": torch.tensor(1.0)}, data))
    draft_loss_fn = MagicMock(return_value=draft_loss)
    mock_draft_loss_cls.return_value = draft_loss_fn

    wrapper = DraftLossWrapper(
        loss_fn=policy_loss_fn,
        prepare_fn=prepare_fn,
        data_dict=data,
        loss_weight=0.0,
    )

    combined_loss, metrics = wrapper(
        next_token_logits=next_token_logits,
        data=data,
        global_valid_seqs=global_valid,
        global_valid_toks=global_valid,
    )

    assert combined_loss.item() == policy_loss.item()
    assert metrics["loss"] == policy_loss.item()
    assert metrics["total_loss"] == combined_loss.item()
    assert metrics["draft_loss"] == draft_loss.item()


@pytest.mark.parametrize(
    "output_key", ["dflash_output", "dspark_output", "eagle3_output"]
)
def test_draft_loss_wrapper_hides_transient_provider_output_from_policy_loss(
    output_key: str,
) -> None:
    """Packed policy slicing must not index provider-owned transient outputs."""
    from nemo_rl.algorithms.loss.draft import DraftLossStats
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper

    provider_output = object()
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2]]),
            output_key: provider_output,
        }
    )

    def policy_loss(
        next_token_logits,
        policy_data,
        global_valid_seqs,
        global_valid_toks,
        **kwargs,
    ):
        del next_token_logits, global_valid_seqs, global_valid_toks, kwargs
        assert output_key not in policy_data
        policy_data.slice(0, 1)
        return torch.tensor(3.0), {"loss": 3.0}

    provider = MagicMock()
    provider.config.speculator_type = output_key.removesuffix("_output")
    provider.config.plans_anchor_blocks = output_key != "eagle3_output"
    provider.transient_output_keys = frozenset({output_key})
    provider.loss_stats.return_value = DraftLossStats(
        numerators=torch.tensor([2.0]),
        counts=torch.tensor([1.0]),
        weights=torch.ones(1),
    )
    wrapper = DraftLossWrapper(
        loss_fn=policy_loss,
        prepare_fn=MagicMock(),
        data_dict=data,
        loss_weight=0.5,
        draft_provider=provider,
        draft_normalization_counts=torch.tensor([1.0]),
    )

    combined_loss, metrics = wrapper(
        next_token_logits=torch.randn(1, 2, 3),
        data=data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(1.0),
    )

    assert combined_loss.item() == pytest.approx(4.0)
    assert metrics["total_loss"] == pytest.approx(4.0)
    assert data[output_key] is provider_output
    assert provider.loss_stats.call_args.kwargs["data"] is data


@patch("nemo_rl.algorithms.loss.wrapper.DraftCrossEntropyLossFn")
def test_draft_loss_wrapper_forwards_token_chunk_size(mock_draft_loss_cls):
    """The configured tile size must reach the loss fn, not just the wrapper.

    ``policy.draft.token_chunk_size`` only bounds peak activation memory if it
    survives the wrapper hand-off; a default swallowed here would look like a
    silent OOM regression at the tile boundary.
    """
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper

    data = BatchedDataDict({})
    DraftLossWrapper(
        loss_fn=MagicMock(),
        prepare_fn=MagicMock(),
        data_dict=data,
        token_chunk_size=512,
    )
    assert mock_draft_loss_cls.call_args.kwargs["token_chunk_size"] == 512

    mock_draft_loss_cls.reset_mock()
    DraftLossWrapper(loss_fn=MagicMock(), prepare_fn=MagicMock(), data_dict=data)
    assert (
        mock_draft_loss_cls.call_args.kwargs["token_chunk_size"]
        == DEFAULT_DRAFT_TOKEN_CHUNK_SIZE
    )


@patch("nemo_rl.algorithms.loss.loss_functions.streaming_vocab_parallel_soft_ce")
def test_draft_cross_entropy_loss_uses_streaming_path(
    mock_streaming_ce,
):
    """DraftCrossEntropyLossFn should consume one-bin streaming statistics."""
    teacher_logits = torch.randn(2, 3, 5)
    student_logits = torch.randn(2, 3, 5)
    token_mask = torch.ones(2, 3)
    sample_mask = torch.ones(2)
    global_valid = torch.tensor(6.0)
    stats = MagicMock()
    stats.normalized.return_value = torch.tensor(2.0)
    mock_streaming_ce.return_value = stats

    loss_fn = DraftCrossEntropyLossFn(vocab_parallel_group=MagicMock())
    loss = loss_fn(
        teacher_logits=teacher_logits,
        student_logits=student_logits,
        token_mask=token_mask,
        data=BatchedDataDict({"sample_mask": sample_mask}),
        global_valid_seqs=global_valid,
        global_valid_toks=global_valid,
    )

    mock_streaming_ce.assert_called_once()
    call_kwargs = mock_streaming_ce.call_args.kwargs
    assert call_kwargs["student_logits"] is student_logits
    assert call_kwargs["teacher_logits"] is teacher_logits
    assert call_kwargs["token_chunk_size"] == DEFAULT_DRAFT_TOKEN_CHUNK_SIZE
    assert call_kwargs["tp_group"] is loss_fn.vocab_parallel_group
    torch.testing.assert_close(
        call_kwargs["mask"],
        token_mask * sample_mask.unsqueeze(-1),
    )
    stats.normalized.assert_called_once()
    normalization_counts = stats.normalized.call_args.kwargs["normalization_counts"]
    assert normalization_counts.shape == (1,)
    torch.testing.assert_close(
        normalization_counts,
        global_valid.reshape(1),
    )
    assert loss.item() == 2.0


@patch("nemo_rl.algorithms.loss.wrapper.DraftCrossEntropyLossFn")
def test_draft_loss_wrapper_defers_raw_stats_for_split_step(
    mock_draft_loss_cls,
) -> None:
    """Split loss keeps differentiable raw sums and emits detached counts."""
    from nemo_rl.algorithms.loss.draft import DraftLossStats
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper

    policy_loss = torch.tensor(5.0)
    numerator = torch.tensor([12.0], requires_grad=True)
    stats = DraftLossStats(
        numerators=numerator,
        counts=torch.tensor([3.0]),
        weights=torch.ones(1),
    )
    draft_loss_fn = MagicMock()
    draft_loss_fn.loss_stats.return_value = stats
    mock_draft_loss_cls.return_value = draft_loss_fn
    data = BatchedDataDict({})
    wrapper = DraftLossWrapper(
        loss_fn=MagicMock(return_value=(policy_loss, {})),
        prepare_fn=MagicMock(return_value=({}, data)),
        data_dict=data,
        loss_weight=0.5,
        defer_normalization=True,
    )

    payload = object()
    draft_package, step_state_module = _mock_step_state_without_megatron()
    step_state_module.DraftStepState.metric_payload.return_value = payload
    with patch.dict(
        sys.modules,
        {
            "nemo_rl.models.megatron.draft": draft_package,
            "nemo_rl.models.megatron.draft.step_state": step_state_module,
        },
    ):
        combined_loss, metrics = wrapper(
            next_token_logits=torch.randn(1, 2, 3),
            data=data,
            global_valid_seqs=torch.tensor(1.0),
            global_valid_toks=torch.tensor(1.0),
        )

    assert combined_loss.item() == pytest.approx(11.0)
    assert metrics["draft_loss"] == pytest.approx(12.0)
    # The split worker forms total_loss once policy and draft denominators
    # are known; combining their raw numerators here would misreport it.
    assert "total_loss" not in metrics
    assert metrics[DRAFT_STEP_PAYLOAD_KEY] is payload
    step_state_module.DraftStepState.metric_payload.assert_called_once_with(stats)
    draft_loss_fn.assert_not_called()


def test_roll_packed_seq_dim_respects_segment_boundaries():
    """The packed roll must not leak rows across padded segment boundaries."""
    from nemo_rl.algorithms.loss.utils import roll_packed_seq_dim

    cu_seqlens_padded = torch.tensor([0, 4, 8])
    tensor = torch.arange(1, 9, dtype=torch.float32).reshape(1, 8, 1)

    rolled = roll_packed_seq_dim(tensor, cu_seqlens_padded, seq_dim=1)

    expected = torch.tensor([2.0, 3.0, 4.0, 0.0, 6.0, 7.0, 8.0, 0.0]).reshape(1, 8, 1)
    assert torch.equal(rolled, expected)


def test_pack_rolled_draft_token_mask_clamps_inflated_last_segment():
    """The packer absorbs bin-alignment padding into the last sequence's
    effective length, so cu_seqlens can exceed the unpacked row width; only
    the real tokens may carry mask."""
    from nemo_rl.algorithms.loss.utils import pack_rolled_draft_token_mask

    token_mask = torch.tensor([[0.0, 1.0, 1.0]])  # row width 3
    sample_mask = torch.ones(1)
    cu_seqlens = torch.tensor([0, 5])  # inflated past the row width
    cu_seqlens_padded = torch.tensor([0, 8])

    packed = pack_rolled_draft_token_mask(
        token_mask, sample_mask, cu_seqlens, cu_seqlens_padded
    )

    # Left-shifted real mask at the segment start; every slot past the real
    # tokens (including the inflated tail) stays zero.
    expected = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    assert torch.equal(packed, expected)


def _zero_policy_loss(
    next_token_logits, data, global_valid_seqs, global_valid_toks, **kwargs
):
    return torch.zeros(()), {"loss": 0.0}


def _build_draft_batch(draft_vocab_size, d2t):
    """Synthetic 3-sequence batch in both unpacked [B, S] and packed layouts."""
    torch.manual_seed(17)
    vocab_size = 11
    seq_lens = [5, 7, 4]
    padded_lens = [8, 8, 4]  # per-sequence pad to a multiple of 4
    max_len = max(seq_lens)

    cu_seqlens = torch.tensor([0, 5, 12, 16])
    cu_seqlens_padded = torch.tensor([0, 8, 16, 20])
    total_packed = int(cu_seqlens_padded[-1].item())

    batch_size = len(seq_lens)
    logits = torch.zeros(batch_size, max_len, vocab_size)
    student = torch.zeros(batch_size, max_len, draft_vocab_size)
    token_mask = torch.zeros(batch_size, max_len)
    for i, seq_len in enumerate(seq_lens):
        logits[i, :seq_len] = torch.randn(seq_len, vocab_size)
        student[i, :seq_len] = torch.randn(seq_len, draft_vocab_size)
        token_mask[i, 2:seq_len] = 1.0  # first two tokens are "prompt"
    sample_mask = torch.tensor([1.0, 1.0, 0.0])  # last sequence filtered out

    packed_logits = torch.zeros(1, total_packed, vocab_size)
    packed_student = torch.zeros(1, total_packed, draft_vocab_size)
    for i, seq_len in enumerate(seq_lens):
        start = int(cu_seqlens_padded[i].item())
        packed_logits[0, start : start + seq_len] = logits[i, :seq_len]
        packed_student[0, start : start + seq_len] = student[i, :seq_len]

    data = BatchedDataDict(
        {
            "token_mask": token_mask,
            "sample_mask": sample_mask,
            "student_logits": student,
        }
    )
    global_valid_toks = (token_mask * sample_mask.unsqueeze(-1)).sum()
    return {
        "logits": logits,
        "data": data,
        "packed_logits": packed_logits,
        "packed_student": packed_student,
        "cu_seqlens": cu_seqlens,
        "cu_seqlens_padded": cu_seqlens_padded,
        "global_valid_toks": global_valid_toks,
        "d2t": d2t,
        "padded_lens": padded_lens,
    }


def _eagle3_draft_wrapper(d2t, *, defer_normalization=False):
    from nemo_rl.algorithms.loss import prepare_loss_input
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper
    from nemo_rl.models.megatron.draft.training import Eagle3Speculator

    return DraftLossWrapper(
        loss_fn=_zero_policy_loss,
        prepare_fn=partial(
            prepare_loss_input, sampling_params=None, d2t=d2t, chunk_size=None
        ),
        data_dict=BatchedDataDict({}),
        defer_normalization=defer_normalization,
        draft_provider=Eagle3Speculator(
            config=SimpleNamespace(
                speculator_type="eagle3",
                token_chunk_size=DEFAULT_DRAFT_TOKEN_CHUNK_SIZE,
                plans_anchor_blocks=False,
            )
        ),
    )


def _packed_eagle3_data(batch):
    from nemo_rl.models.megatron.draft.training import Eagle3PackedForwardOutput

    return BatchedDataDict(
        {
            "token_mask": batch["data"]["token_mask"],
            "sample_mask": batch["data"]["sample_mask"],
            "eagle3_output": Eagle3PackedForwardOutput(
                student_logits=batch["packed_student"],
                cu_seqlens=batch["cu_seqlens"],
                cu_seqlens_padded=batch["cu_seqlens_padded"],
                d2t=batch["d2t"],
            ),
        }
    )


@pytest.mark.mcore
@pytest.mark.parametrize(
    "draft_vocab_size,d2t",
    [
        (11, None),  # full-vocab draft (scratch)
        (5, torch.tensor([0, 2, 4, 5, 6])),  # pruned draft vocab (d2t mapping)
    ],
)
def test_packed_eagle3_provider_loss_matches_unpacked(draft_vocab_size, d2t):
    """The provider's packed draft CE must equal the unpacked reference."""
    pytest.importorskip("megatron.core")
    from nemo_rl.algorithms.loss import prepare_loss_input
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper

    batch = _build_draft_batch(draft_vocab_size, d2t)

    reference_wrapper = DraftLossWrapper(
        loss_fn=_zero_policy_loss,
        prepare_fn=partial(
            prepare_loss_input, sampling_params=None, d2t=d2t, chunk_size=None
        ),
        data_dict=batch["data"],
    )
    reference_loss, reference_metrics = reference_wrapper(
        next_token_logits=batch["logits"],
        data=batch["data"],
        global_valid_seqs=None,
        global_valid_toks=batch["global_valid_toks"],
    )

    packed_loss, packed_metrics = _eagle3_draft_wrapper(d2t)(
        next_token_logits=batch["packed_logits"],
        data=_packed_eagle3_data(batch),
        global_valid_seqs=None,
        global_valid_toks=batch["global_valid_toks"],
    )

    assert torch.allclose(packed_loss, reference_loss, rtol=1e-5, atol=1e-6)
    assert packed_metrics["draft_loss"] == pytest.approx(
        reference_metrics["draft_loss"], rel=1e-5
    )
    assert packed_metrics["draft_loss"] > 0.0
    assert reference_metrics["loss"] == packed_metrics["loss"] == 0.0
    assert reference_metrics["total_loss"] == pytest.approx(reference_loss.item())
    assert packed_metrics["total_loss"] == pytest.approx(packed_loss.item())


@pytest.mark.mcore
def test_packed_eagle3_deferred_payload_matches_synchronous_loss():
    """Split-step training defers packed draft normalization to finish time.

    The payload must carry the same masked token counts as the unpacked batch,
    so the finish-time normalization reproduces the synchronous loss.
    """
    pytest.importorskip("megatron.core")
    from nemo_rl.models.megatron.draft.step_state import DRAFT_STEP_PAYLOAD_KEY

    batch = _build_draft_batch(11, None)
    global_valid_toks = batch["global_valid_toks"]

    sync_loss, _ = _eagle3_draft_wrapper(None)(
        next_token_logits=batch["packed_logits"],
        data=_packed_eagle3_data(batch),
        global_valid_seqs=None,
        global_valid_toks=global_valid_toks,
    )
    deferred_loss, metrics = _eagle3_draft_wrapper(None, defer_normalization=True)(
        next_token_logits=batch["packed_logits"],
        data=_packed_eagle3_data(batch),
        global_valid_seqs=None,
        global_valid_toks=global_valid_toks,
    )

    stats = metrics[DRAFT_STEP_PAYLOAD_KEY].stats
    assert "total_loss" not in metrics
    assert stats.counts.sum().item() == pytest.approx(global_valid_toks.item())
    assert deferred_loss.item() == pytest.approx(
        (stats.numerators * stats.weights).sum().item()
    )
    assert stats.normalized(
        normalization_counts=global_valid_toks.reshape(1)
    ).item() == pytest.approx(sync_loss.item(), rel=1e-5)


def _run_cp_draft_metrics_are_averaged(rank: int, world_size: int) -> None:
    from nemo_rl.algorithms.loss.wrapper import DraftLossWrapper
    from nemo_rl.models.megatron.draft.step_state import DRAFT_AUX_LOSS_KEY

    # Each CP rank owns different draft windows, so its local draft loss differs.
    local_draft = torch.tensor(2.0 + 4.0 * rank, requires_grad=True)
    local_aux = torch.tensor(1.0 + 2.0 * rank)
    data = BatchedDataDict({DRAFT_AUX_LOSS_KEY: local_aux})
    with patch(
        "nemo_rl.algorithms.loss.wrapper.DraftCrossEntropyLossFn",
        return_value=MagicMock(return_value=local_draft),
    ):
        wrapper = DraftLossWrapper(
            loss_fn=MagicMock(return_value=(torch.tensor(0.0), {"loss": 0.0})),
            prepare_fn=MagicMock(return_value=({}, data)),
            data_dict=data,
            loss_weight=0.5,
            context_parallel_group=torch.distributed.group.WORLD,
        )
        combined_loss, metrics = wrapper(
            next_token_logits=torch.randn(1, 2, 3),
            data=data,
            global_valid_seqs=torch.tensor(1.0),
            global_valid_toks=torch.tensor(1.0),
        )

    # Metrics average over CP (ranks: draft 2+1 and 6+3; aux 1 and 3) ...
    assert metrics["draft_loss"] == pytest.approx(6.0)
    assert metrics["draft_aux_loss"] == pytest.approx(2.0)
    assert metrics["total_loss"] == pytest.approx(3.0)
    # ... but the backward loss stays this rank's own.
    assert combined_loss.item() == pytest.approx(0.5 * (local_draft + local_aux).item())


def test_draft_loss_wrapper_averages_draft_metrics_over_context_parallel(
    distributed_test_runner,
):
    """Metrics come from CP rank 0, so the logged draft loss must cover every rank."""
    distributed_test_runner(
        _run_cp_draft_metrics_are_averaged, world_size=2, backend="gloo"
    )
