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
"""Parity of ``sequence_packing.share_prefixes`` with ordinary packing.

The model is a table lookup. The logits at a token are the row of a trainable table
that a hash of the token's causal history selects. The model reads that history as
attention does: the tokens of the segment up to the token and, for a dependent
segment, before them the head that Megatron-LM's ``get_shared_prefix_plan`` derives
from the three ``PackedSeqParams`` fields. A dependent row therefore gets the logits
of a row that stores its prompt only if the fields name its holder row and its head.

The same rows run twice on the same table through the production path
(``shard_meta_for_dp``, the packing that the worker attaches,
``get_microbatch_iterator``, ``forward_with_post_processing_fn`` with
``LogprobsPostProcessor`` and ``LossPostProcessor``): with the halo in the packing
arguments and without it. Each run must match an fp64 computation on the unpacked
rows in log-probabilities, loss and table gradient. The two runs then agree, and a
scale error common to both fails too.

TP1/CP1 runs in this process on one GPU. The other variants spawn one process per
GPU. A test skips when it lacks its GPUs. With ``NRL_REQUIRE_SHARED_PREFIX_TESTS=1``,
which the Megatron lanes set, it fails instead, except the TP2/CP2 variant: it needs
four GPUs, and a lane guarantees two.
"""

import functools
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import pytest
import torch
import torch.distributed as dist

# Probe the concrete module: test_modelopt_worker_utils.py leaves stub
# ``megatron.bridge`` packages in sys.modules that a package probe accepts.
pytest.importorskip("megatron.bridge.training.utils.packed_seq_utils")

from megatron.core import parallel_state  # noqa: E402
from megatron.core.shared_prefix import get_shared_prefix_plan  # noqa: E402

from nemo_rl.algorithms.logits_sampling_utils import (  # noqa: E402
    TrainingSamplingParams,
)
from nemo_rl.algorithms.loss.interfaces import LossInputType, LossType  # noqa: E402
from nemo_rl.data_plane.interfaces import KVBatchMeta  # noqa: E402
from nemo_rl.data_plane.preshard import shard_meta_for_dp  # noqa: E402
from nemo_rl.data_plane.schema import (  # noqa: E402
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    SHARED_PREFIX,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin  # noqa: E402
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.models.megatron.data import get_microbatch_iterator  # noqa: E402
from nemo_rl.models.megatron.train import (  # noqa: E402
    LogprobsPostProcessor,
    LossPostProcessor,
    forward_with_post_processing_fn,
)
from tests.unit.models.megatron.test_shared_prefix_data import (  # noqa: E402
    skip_or_fail,
)

pytestmark = pytest.mark.mcore

_VOCAB = 128
_FEATURES = 4099
_WIDTH = 40
# fp32 values kept in fp64: the fp64 computation filters top-k on the model's numbers.
_TABLE = torch.randn(
    _FEATURES, _VOCAB, generator=torch.Generator().manual_seed(1234)
).double()
# The model has no matmul, so the error against the fp64 computation is fp32
# rounding. A misrouted log-probability or a CP/TP scale error is orders larger.
_TOLERANCE = 1e-5


@dataclass(frozen=True)
class _Case:
    # (prompt length, rows) per prompt; the rows of all prompts are shuffled.
    prompts: tuple[tuple[int, int], ...] = ((5, 3), (7, 4), (9, 2), (3, 5))
    # Token budget of one microbatch.
    max_tokens: int = 512
    mtp_num_layers: int = 0
    # Whether the batch also holds the rows of _forest_training_rows.
    forest_training: bool = False
    top_k: Optional[int] = None
    # Whether the trainer scores over the sampler's top-k candidates, stored per token.
    sampler_replay: bool = False
    # Length of a prompt that two or more microbatches must each store whole.
    split_prompt: Optional[int] = None


_CASES = {
    "plain": _Case(),
    # MTP depth 1: a dependent row stores the last two tokens of its prompt.
    "mtp": _Case(mtp_num_layers=1),
    # 17 rows of one prompt, a prompt with one row and a prompt of one token.
    "split_group": _Case(
        prompts=((5, 3), (6, 17), (4, 1), (1, 4)), max_tokens=160, split_prompt=6
    ),
    "forest_training": _Case(forest_training=True),
    "top_k": _Case(top_k=96),
    "top_k_replay": _Case(top_k=96, sampler_replay=True),
}


@dataclass
class _Values:
    # [rows, width]; column c holds the log-probability of token c, column 0 holds 0.
    logprobs: torch.Tensor
    loss: float
    # d(loss)/d(table), summed over CP ranks.
    grad: torch.Tensor


def _causal_features(tokens: Sequence[int]) -> list[int]:
    """Return per token the table row that the tokens up to it select."""
    features, state = [], 0
    for token in tokens:
        state = (state * 1_000_003 + token + 1) % (2**61 - 1)
        features.append(state % _FEATURES)
    return features


def _local_positions(bounds: Sequence[int], cp_rank: int, cp_size: int) -> list[int]:
    """Positions of a pack on one CP rank: chunks r and 2*CP-1-r of each segment."""
    return [
        position
        for start, end in zip(bounds, bounds[1:])
        for chunk in (cp_rank, 2 * cp_size - 1 - cp_rank)
        for position in range(start, end)
        if (position - start) * 2 * cp_size // (end - start) == chunk
    ]


def _split(values: torch.Tensor, bounds: torch.Tensor) -> list[list[int]]:
    items, cuts = values.tolist(), bounds.tolist()
    return [items[start:end] for start, end in zip(cuts, cuts[1:])]


class _CausalHistoryModel(torch.nn.Module):
    """Logits from a table row keyed by each token's causal history."""

    def __init__(self, table: torch.Tensor, cp_rank: int, cp_size: int) -> None:
        super().__init__()
        self.table = torch.nn.Parameter(table)
        self.cp_rank = cp_rank
        self.cp_size = cp_size

    def forward(
        self, input_ids: torch.Tensor, packed_seq_params: Any = None, **unused: Any
    ) -> torch.Tensor:
        bounds = packed_seq_params.cu_seqlens_q_padded.tolist()
        local = _local_positions(bounds, self.cp_rank, self.cp_size)
        assert input_ids.shape == (1, len(local)), (input_ids.shape, len(local))
        # The pack as attention sees it: the tokens of every CP rank.
        gathered = [torch.empty_like(input_ids[0]) for _ in range(self.cp_size)]
        cp_group = parallel_state.get_context_parallel_group()
        dist.all_gather(gathered, input_ids[0].contiguous(), group=cp_group)
        tokens = [0] * bounds[-1]
        for rank, rank_tokens in enumerate(gathered):
            positions = _local_positions(bounds, rank, self.cp_size)
            for position, token in zip(positions, rank_tokens.tolist(), strict=True):
                tokens[position] = token
        if packed_seq_params.seq_prefix is None:
            segments = zip(bounds, bounds[1:])
            queries = keys = [list(range(start, end)) for start, end in segments]
        else:
            plan = get_shared_prefix_plan(packed_seq_params, device="cpu")
            queries = _split(plan.q_index, plan.cu_seqlens_q)
            keys = _split(plan.kv_index, plan.cu_seqlens_kv)
        features = [0] * bounds[-1]
        for query, key in zip(queries, keys, strict=True):
            # A query is one of the last keys of its segment and reads up to itself.
            history = _causal_features([tokens[position] for position in key])
            for position, feature in zip(query, history[len(key) - len(query) :]):
                features[position] = feature
        index = [features[position] for position in local]
        return self.table[torch.tensor(index, device=self.table.device)].unsqueeze(0)


class _PolicyGradientLoss:
    """Token-level ``-sum(logprob * advantage * mask) / global_valid_toks``."""

    loss_type = LossType.TOKEN_LEVEL
    input_type = LossInputType.LOGPROB

    def __call__(
        self,
        next_token_logprobs: torch.Tensor,
        data: Any,
        global_valid_toks: torch.Tensor,
        **unused: Any,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        mask = data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1)
        assert next_token_logprobs.shape == mask.shape
        # Top-k filtering leaves -inf on a token outside the support: no loss there.
        outside = torch.isneginf(next_token_logprobs)
        logprobs = torch.where(outside, 0.0, next_token_logprobs)
        weighted = logprobs * data["advantages"][:, 1:] * mask
        return -weighted.sum() / global_valid_toks, {}


# The prompt length of a row's tag, its tokens, its column spans with loss and its
# sample mask.
_Row = tuple[int, list[int], list[tuple[int, int]], float]


def _forest_training_rows(tokens: Callable[[int], list[int]]) -> list[_Row]:
    """Return one group of rows as ``token_capture.forest_training`` makes them.

    The group has two rollouts. Row 0 holds a first call and, after 3 tokens without
    loss, a second call. Row 1 branches after the first call, whose loss row 0 owns.
    Row 2 starts from a rewritten prompt, as after a compaction. Row 3 is the second
    rollout. Rows 4 and 5 have the shape of the rows of an invalid rollout: they copy
    the tokens of row 0, carry no loss and have prompt length 0. Rows 6 and 7 have the
    shape of execution-padding rows: they copy row 3 with its prompt length and its
    token mask, and their sample mask is 0.
    """
    prompt, calls = tokens(5), tokens(7)
    rewritten_prompt = [token % (_VOCAB - 1) + 1 for token in prompt]
    first = prompt + calls + tokens(6)
    rows: list[_Row] = [
        (5, first, [(5, 9), (12, 18)], 1.0),
        (5, prompt + calls + tokens(3), [(12, 15)], 1.0),
        (5, rewritten_prompt + tokens(7), [(5, 12)], 1.0),
        (5, prompt + tokens(8), [(5, 13)], 1.0),
        (0, first, [], 0.0),
        (0, first, [], 0.0),
    ]
    prompt_length, last, loss_spans, _ = rows[3]
    return rows + [(prompt_length, last, loss_spans, 0.0)] * 2


def _build_rows(case: _Case) -> tuple[BatchedDataDict[Any], list[dict[str, int]]]:
    """Return the rows and the two tags that the rollout reassembler gives each row."""
    generator = torch.Generator().manual_seed(21)
    randint = functools.partial(torch.randint, generator=generator)

    def tokens(count: int) -> list[int]:
        return randint(1, _VOCAB, (count,)).tolist()

    rows: list[_Row] = []
    for prompt_length, count in case.prompts:
        prompt = tokens(prompt_length)
        for length in randint(prompt_length + 1, _WIDTH + 1, (count,)).tolist():
            row = prompt + tokens(length - prompt_length)
            rows.append((prompt_length, row, [(prompt_length, length)], 1.0))
    if case.forest_training:
        rows += _forest_training_rows(tokens)
    rows = [rows[index] for index in torch.randperm(len(rows), generator=generator)]
    input_ids = torch.zeros(len(rows), _WIDTH, dtype=torch.long)
    token_mask = torch.zeros(len(rows), _WIDTH)
    for index, (_, row, loss_spans, _) in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(row)
        for start, end in loss_spans:
            token_mask[index, start:end] = 1.0
    sample_mask = torch.tensor([row[3] for row in rows])
    data = {
        "input_ids": input_ids,
        "input_lengths": torch.tensor([len(row) for _, row, *_ in rows]),
        "token_mask": token_mask,
        "sample_mask": sample_mask,
        "advantages": torch.randn(len(rows), _WIDTH, generator=generator),
    }
    if case.mtp_num_layers:
        # The worker adds this column when the model runs MTP.
        data["mtp_loss_mask"] = token_mask * sample_mask.unsqueeze(-1)
    if case.sampler_replay:
        # Column t holds the candidates that token t was drawn from: the top-k ids
        # after the tokens before it, with log-probabilities normalized over them.
        candidate_ids = torch.zeros(len(rows), _WIDTH, case.top_k, dtype=torch.int32)
        candidate_logprobs = torch.zeros(len(rows), _WIDTH, case.top_k)
        for index, (_, row, *_) in enumerate(rows):
            top = _TABLE[torch.tensor(_causal_features(row)[:-1])].topk(case.top_k)
            candidate_ids[index, 1 : len(row)] = top.indices
            candidate_logprobs[index, 1 : len(row)] = top.values.log_softmax(-1)
        data["sampler_topk_token_ids"] = candidate_ids
        data["sampler_topk_logprobs"] = candidate_logprobs
    digests: dict[tuple[int, ...], int] = {}
    tags = [
        {
            PROMPT_LENGTH_TAG: length,
            PROMPT_DIGEST_TAG: digests.setdefault(tuple(row[:length]), len(digests)),
        }
        for length, row, *_ in rows
    ]
    return BatchedDataDict(data), tags


def _pack(
    rows: BatchedDataDict[Any],
    tags: list[dict[str, int]],
    cfg: dict[str, Any],
    *,
    max_tokens: int,
    share: bool,
) -> tuple[BatchedDataDict[Any], list[int], torch.Tensor]:
    """Pack the rows as the driver does and attach the packing as the worker does.

    Returns the rows in the order of the shard with the packing attached, that
    order, and the held count of each row.
    """
    packing = {
        "algorithm": cfg["sequence_packing"]["algorithm"],
        "input_key": "input_ids",
        "input_lengths_key": "input_lengths",
        "sequence_length_pad_multiple": cfg["make_sequence_length_divisible_by"],
        "max_tokens_per_microbatch": max_tokens,
    }
    if share:
        packing["shared_prefix_halo"] = cfg["megatron_cfg"]["mtp_num_layers"] + 1
    meta = KVBatchMeta(
        partition_id="train",
        task_name="train",
        sample_ids=[str(row) for row in range(rows.size)],
        sequence_lengths=rows["input_lengths"].tolist(),
        tags=tags,
    )
    (shard,) = shard_meta_for_dp(meta, dp_world=1, sequence_packing_args=packing)
    order = [int(sample_id) for sample_id in shard.sample_ids]
    data = TQWorkerMixin()._attach_or_repack_pack_metadata(
        rows.select_indices(order), shard
    )
    assert (SHARED_PREFIX in data) == share
    held = torch.zeros(rows.size, dtype=torch.long)
    if share:
        held[order] = data[SHARED_PREFIX]
    return data, order, held


def _run(
    rows: BatchedDataDict[Any],
    tags: list[dict[str, int]],
    case: _Case,
    cfg: dict[str, Any],
    model: _CausalHistoryModel,
    *,
    share: bool,
) -> tuple[_Values, torch.Tensor]:
    """Pack the rows and run both passes as the worker does.

    Returns the values of the run and the held count of each row.
    """
    data, order, held = _pack(rows, tags, cfg, max_tokens=case.max_tokens, share=share)
    sampling = TrainingSamplingParams(
        top_k=case.top_k, sampler_replay=case.sampler_replay
    )
    cp_size = parallel_state.get_context_parallel_world_size()
    valid = rows["token_mask"][:, 1:] * rows["sample_mask"].unsqueeze(-1)

    def forwards(*, train: bool) -> Iterator[tuple[torch.Tensor, Any, int]]:
        iterator, count, *_ = get_microbatch_iterator(
            data.get_batch(batch_idx=0),
            cfg,
            data.size,
            None,
            mtp_enabled=case.mtp_num_layers > 0,
        )
        processor: Any = LogprobsPostProcessor(cfg, sampling_params=sampling)
        if train:
            processor = LossPostProcessor(
                _PolicyGradientLoss(),
                cfg,
                num_microbatches=count,
                sampling_params=sampling,
            )
        for _ in range(count):
            output, post_processor = forward_with_post_processing_fn(
                data_iterator=iterator,
                model=model,
                post_processing_fn=processor,
                global_valid_toks=valid.sum().cuda(),
                sampling_params=sampling,
            )
            yield output, post_processor, count
        assert next(iterator, None) is None

    with torch.no_grad():
        outputs = [
            post(output)[1]["logprobs"] for output, post, _ in forwards(train=False)
        ]
    # The worker returns the microbatches in order: row r is row r of its batch.
    logprobs = torch.empty(rows.size, _WIDTH)
    logprobs[order] = torch.cat(outputs).cpu()

    model.zero_grad()
    loss = 0.0
    for output, loss_fn, count in forwards(train=True):
        # Megatron's schedule scales the loss of a microbatch like this.
        scaled = loss_fn(output)[0] * cp_size / count
        scaled.backward()
        loss += scaled.item() * cp_size
    # Summed over CP ranks: a dropped CP normalization changes this scale only.
    grad = model.table.grad.detach().clone()
    dist.all_reduce(grad, group=parallel_state.get_context_parallel_group())
    return _Values(logprobs, loss, grad.double().cpu()), held


def _truth(rows: BatchedDataDict[Any], top_k: Optional[int]) -> _Values:
    """Compute the unpacked rows in fp64."""
    table = _TABLE.clone().requires_grad_(True)
    features = [_causal_features(row) for row in rows["input_ids"].tolist()]
    logits = table[torch.tensor(features)]
    if top_k is not None:
        kth = logits.detach().topk(top_k).values[..., -1:]
        logits = logits.masked_fill(logits.detach() < kth, -torch.inf)
    targets = rows["input_ids"][:, 1:, None]
    logprobs = torch.log_softmax(logits[:, :-1], dim=-1).gather(-1, targets).squeeze(-1)
    valid = rows["token_mask"][:, 1:] * rows["sample_mask"].unsqueeze(-1)
    loss, _ = _PolicyGradientLoss()(logprobs, rows, global_valid_toks=valid.sum())
    loss.backward()
    logprobs = torch.nn.functional.pad(logprobs.detach(), (1, 0))
    if top_k is not None:
        # The filter returns a log-probability only on a token that carries loss.
        loss_tokens = rows["token_mask"] * rows["sample_mask"].unsqueeze(-1)
        logprobs = torch.where(loss_tokens.bool(), logprobs, 0.0)
    return _Values(logprobs, loss.item(), table.grad)


def _check_case(case: _Case, *, fuse_loss: bool) -> None:
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    cp_rank = parallel_state.get_context_parallel_rank()
    cp_size = parallel_state.get_context_parallel_world_size()
    cfg = {
        "make_sequence_length_divisible_by": (
            2 * tp_size * cp_size if tp_size * cp_size > 1 else 1
        ),
        "sequence_packing": {
            "enabled": True,
            "algorithm": "modified_first_fit_decreasing",
            "fuse_loss": fuse_loss,
        },
        "dynamic_batching": {"enabled": False},
        "megatron_cfg": {
            "tensor_model_parallel_size": tp_size,
            "context_parallel_size": cp_size,
            "pipeline_model_parallel_size": 1,
            "sequence_parallel": tp_size > 1,
            "mtp_num_layers": case.mtp_num_layers,
        },
    }
    rows, tags = _build_rows(case)
    truth = _truth(rows, case.top_k)
    # This rank's vocabulary shard of the table.
    shard = slice(tp_rank * _VOCAB // tp_size, (tp_rank + 1) * _VOCAB // tp_size)
    truth.grad = truth.grad[:, shard]
    model = _CausalHistoryModel(_TABLE[:, shard].float().cuda(), cp_rank, cp_size)
    dense, _ = _run(rows, tags, case, cfg, model, share=False)
    shared, held = _run(rows, tags, case, cfg, model, share=True)

    # Without a dependent row the shared run is the dense run. One dependent row
    # must have the full width, so the shift back reaches the last column.
    assert (held[rows["input_lengths"] == _WIDTH] > 0).any()
    if case.split_prompt is not None:
        prompt_lengths = torch.tensor([tag[PROMPT_LENGTH_TAG] for tag in tags])
        assert (held[prompt_lengths == case.split_prompt] == 0).sum() > 1
    columns = torch.arange(_WIDTH)
    in_row = columns < rows["input_lengths"][:, None]
    # The first token that a row stores has no prediction: a dependent row
    # returns 0 at columns 0 to its held count.
    predicted = columns > held[:, None]
    assert not shared.logprobs[~predicted].any()
    for run, compared in ((dense, in_row), (shared, in_row & predicted)):
        torch.testing.assert_close(
            run.logprobs[compared].double(),
            truth.logprobs[compared].double(),
            atol=_TOLERANCE,
            rtol=0.0,
        )
        assert abs(run.loss - truth.loss) <= _TOLERANCE
        difference = (run.grad - truth.grad).norm()
        assert difference <= _TOLERANCE * truth.grad.norm()


@pytest.fixture(scope="module")
def single_rank_model_parallel(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """TP1/CP1 Megatron parallel state in this process on one GPU."""
    if not torch.cuda.is_available():
        skip_or_fail("the microbatch iterator moves each microbatch to CUDA")
    created = False
    if not dist.is_initialized():
        init_file = tmp_path_factory.mktemp("shared_prefix_oracle") / "pg_init"
        torch.cuda.set_device(0)
        dist.init_process_group(
            backend="nccl", rank=0, world_size=1, init_method=f"file://{init_file}"
        )
        created = True
    elif dist.get_world_size() != 1:
        skip_or_fail("needs a single-rank default process group")
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1, context_parallel_size=1
    )
    try:
        yield
    finally:
        parallel_state.destroy_model_parallel()
        if created:
            dist.destroy_process_group()


@pytest.mark.parametrize("fuse_loss", [False, True], ids=["loss_per_row", "fused_loss"])
@pytest.mark.parametrize("case_name", list(_CASES))
def test_shared_prefixes_match_ordinary_packing(
    single_rank_model_parallel: None, case_name: str, fuse_loss: bool
) -> None:
    _check_case(_CASES[case_name], fuse_loss=fuse_loss)


def _distributed_oracle(
    rank: int, world_size: int, *, tp_size: int, cp_size: int
) -> None:
    del rank, world_size
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
    )
    try:
        for case in _CASES.values():
            for fuse_loss in (False, True):
                _check_case(case, fuse_loss=fuse_loss)
    finally:
        parallel_state.destroy_model_parallel()


@pytest.mark.parametrize(
    "tp_size, cp_size", [(1, 2), (2, 1), (2, 2)], ids=["tp1cp2", "tp2cp1", "tp2cp2"]
)
def test_shared_prefixes_match_ordinary_packing_distributed(
    distributed_test_runner: Callable[..., None], tp_size: int, cp_size: int
) -> None:
    world_size = tp_size * cp_size
    # run_unit.sh guarantees two GPUs. The runner skips a variant that needs more.
    if world_size <= 2 and torch.cuda.device_count() < world_size:
        skip_or_fail(f"needs {world_size} GPUs")
    distributed_test_runner(
        functools.partial(_distributed_oracle, tp_size=tp_size, cp_size=cp_size),
        world_size=world_size,
    )
