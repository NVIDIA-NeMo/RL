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

Each row of ``_CASES`` runs the same rows twice on the same weights through the
worker path (``shard_meta_for_dp``, the packing that the worker attaches,
``get_microbatch_iterator``, ``LogprobsPostProcessor`` and ``LossPostProcessor``):
with the halo in the packing arguments and without it. Each pass also checks what
the iterator emitted for every microbatch.

Most rows use a table lookup as the model. The logits at a token are the row of a
trainable table that a hash of the token's causal history selects. The model reads
that history as attention does: the tokens of the segment up to the token and, for a
dependent segment, before them the head that Megatron-LM's ``get_shared_prefix_plan``
derives from the three ``PackedSeqParams`` fields. A dependent row therefore gets the
logits of a row that stores its prompt only if the fields name its holder row and its
head. Each run must match an fp64 computation on the unpacked rows in
log-probabilities, loss and table gradient. The two runs then agree, and a scale
error common to both fails too. These rows also run at TP 2, at CP 2 and at both.

One row uses a Megatron-LM ``HybridModel`` in fp32: a Mamba layer, an attention layer
and an MLP, then one MTP depth of an attention layer and an MLP. It has no MoE layer,
so no router can send a token with two nearly tied scores to another expert. Its
passes go through ``megatron_forward_backward`` as in
``MegatronPolicyWorker.train_microbatch``, with ``NLLLossFn`` and 1 for the two valid
counts. The run with the option must agree with the run without it in the
log-probabilities, the loss, the MTP loss and the gradient of every parameter. Behind
a Mamba layer they agree to rounding, not bit for bit.

TP1/CP1 runs in this process on one GPU. The other settings spawn one process per
GPU. A test skips when it lacks its GPUs. With ``NRL_REQUIRE_SHARED_PREFIX_TESTS=1``,
which the Megatron lanes set, it fails instead, except at TP2/CP2: that setting needs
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
from megatron.core.models.hybrid.hybrid_model import HybridModel  # noqa: E402
from megatron.core.shared_prefix import get_shared_prefix_plan  # noqa: E402
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.multi_token_prediction import (  # noqa: E402
    MTPLossLoggingHelper,
)
from megatron.core.transformer.transformer_config import (  # noqa: E402
    TransformerConfig,
)

from nemo_rl.algorithms.logits_sampling_utils import (  # noqa: E402
    TrainingSamplingParams,
)
from nemo_rl.algorithms.loss import NLLLossFn  # noqa: E402
from nemo_rl.algorithms.loss.interfaces import LossInputType, LossType  # noqa: E402
from nemo_rl.data_plane.schema import SHARED_PREFIX  # noqa: E402
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.models.megatron.common import get_mtp_metrics  # noqa: E402
from nemo_rl.models.megatron.data import get_microbatch_iterator  # noqa: E402
from nemo_rl.models.megatron.train import (  # noqa: E402
    LogprobsPostProcessor,
    LossPostProcessor,
    forward_with_post_processing_fn,
    megatron_forward_backward,
)
from tests.unit.models.megatron.shared_prefix_builders import (  # noqa: E402
    Prompt,
    Row,
    build_rows,
    check_microbatch,
    local_positions,
    pack_rows,
    policy_cfg,
    skip_or_fail,
)

pytestmark = pytest.mark.mcore

_VOCAB = 128
_FEATURES = 4099
# fp32 values kept in fp64: the fp64 computation filters top-k on the model's numbers.
_TABLE = torch.randn(
    _FEATURES, _VOCAB, generator=torch.Generator().manual_seed(1234)
).double()


# Per prompt, its length and its rows: a count of rows with random lengths, or the
# length of each completion. The rows of all prompts are shuffled.
_Prompts = tuple[tuple[int, int | tuple[int, ...]], ...]


@dataclass(frozen=True)
class _Case:
    prompts: _Prompts = ((5, 3), (7, 4), (9, 2), (3, 5))
    # The table model, compared with the fp64 computation, or the HybridModel,
    # compared with its run without the option.
    hybrid: bool = False
    vocab: int = _VOCAB
    # Columns of the batch. One dependent row must be this long.
    width: int = 40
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
    # The values of sequence_packing.fuse_loss that the row runs with.
    fuse_loss: tuple[bool, ...] = (False, True)
    # Whether the row also runs at TP 2, at CP 2 and at both.
    on_ranks: bool = True
    # Tolerances: absolute on the log-probabilities; the larger of absolute and
    # relative on the loss, the MTP loss and the norm of all gradients; relative on
    # the gradient of each parameter. The table model has no matmul, so its error
    # against the fp64 computation is fp32 rounding. A misrouted log-probability or a
    # CP/TP scale error is orders larger.
    tolerance: tuple[float, float, float] = (1e-5, 1e-5, 1e-5)


_CASES = {
    # MTP depth 1: a dependent row stores the last two tokens of its prompt.
    "mtp": _Case(mtp_num_layers=1),
    # 17 rows of one prompt, a prompt with one row and a prompt of one token.
    "split_group": _Case(
        prompts=((5, 3), (6, 17), (4, 1), (1, 4)), max_tokens=160, split_prompt=6
    ),
    "forest_training": _Case(forest_training=True),
    "top_k": _Case(top_k=96),
    "top_k_replay": _Case(top_k=96, sampler_replay=True),
    # Rows cross the Mamba scan chunk of 128 tokens, and one completion is shorter
    # than the Mamba convolution of 4 tokens. The last prompt has one row. Megatron-LM
    # sums in another order for a dependent row: each tolerance is several times the
    # largest difference measured between the two runs.
    "hybrid_mtp": _Case(
        prompts=((150, (40, 77, 21)), (97, (64, 1, 30)), (33, (12,))),
        hybrid=True,
        vocab=1024,
        width=227,
        mtp_num_layers=1,
        split_prompt=150,
        fuse_loss=(False,),
        on_ranks=False,
        tolerance=(1e-2, 1e-4, 2e-2),
    ),
}


@dataclass
class _Values:
    # [rows, width]; column c holds the log-probability of token c, column 0 holds 0.
    logprobs: torch.Tensor
    # The loss and, for a model with MTP layers, the MTP loss.
    losses: list[float]
    # Parameter name -> d(loss)/d(parameter) in fp64, summed over CP ranks.
    grads: dict[str, torch.Tensor]


def _causal_features(tokens: Sequence[int]) -> list[int]:
    """Return per token the table row that the tokens up to it select."""
    features, state = [], 0
    for token in tokens:
        state = (state * 1_000_003 + token + 1) % (2**61 - 1)
        features.append(state % _FEATURES)
    return features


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
        local = local_positions(bounds, cp_rank=self.cp_rank, cp_size=self.cp_size)
        assert input_ids.shape == (1, len(local)), (input_ids.shape, len(local))
        # The pack as attention sees it: the tokens of every CP rank.
        gathered = [torch.empty_like(input_ids[0]) for _ in range(self.cp_size)]
        cp_group = parallel_state.get_context_parallel_group()
        dist.all_gather(gathered, input_ids[0].contiguous(), group=cp_group)
        tokens = [0] * bounds[-1]
        for rank, rank_tokens in enumerate(gathered):
            positions = local_positions(bounds, cp_rank=rank, cp_size=self.cp_size)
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


def _hybrid_model(case: _Case) -> HybridModel:
    torch.manual_seed(0)
    model_parallel_cuda_manual_seed(0)
    config = TransformerConfig(
        num_layers=3,
        hidden_size=128,
        num_attention_heads=8,
        mamba_num_heads=8,
        mamba_head_dim=32,
        mamba_state_dim=32,
        mamba_num_groups=4,
        normalization="RMSNorm",
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        apply_rope_fusion=True,
        use_cpu_initialization=True,
        # Above the default of 0.02. At this value a dependent row that reads the
        # wrong prompt fails the log-probability check.
        init_method_std=0.1,
        # The worker sets this on every model.
        calculate_per_token_loss=True,
        # The MTP loss weighs as much as the main loss in the gradient.
        mtp_loss_scaling_factor=1.0,
    )
    model = HybridModel(
        config=config,
        vocab_size=case.vocab,
        max_sequence_length=case.width,
        hybrid_layer_pattern="M*-/*-",
        position_embedding_type="rope",
    )
    return model.cuda()


def _forest_training_rows(tokens: Callable[[int], list[int]]) -> list[Row]:
    """Return one group of rows as ``token_capture.forest.enabled`` makes them.

    The group has two rollouts. Row 0 holds a first call and, after 3 tokens without
    loss, a second call. Row 1 branches after the first call, whose loss row 0 owns.
    Row 2 starts from a rewritten prompt, as after a compaction. Row 3 is the second
    rollout. Rows 4 and 5 have the shape of the rows of an invalid rollout: they copy
    the tokens of row 0, carry no loss and have prompt length 0. Rows 6 and 7 have the
    shape of execution-padding rows: they copy row 3 with its token mask, and their
    prompt length and their sample mask are 0.
    """
    prompt, calls = tokens(5), tokens(7)
    rewritten_prompt = [token % (_VOCAB - 1) + 1 for token in prompt]
    first = prompt + calls + tokens(6)
    rows: list[Row] = [
        (5, first, [(5, 9), (12, 18)], 1.0),
        (5, prompt + calls + tokens(3), [(12, 15)], 1.0),
        (5, rewritten_prompt + tokens(7), [(5, 12)], 1.0),
        (5, prompt + tokens(8), [(5, 13)], 1.0),
        (0, first, [], 0.0),
        (0, first, [], 0.0),
    ]
    _, last, loss_spans, _ = rows[3]
    return rows + [(0, last, loss_spans, 0.0)] * 2


def _build_rows(case: _Case) -> tuple[BatchedDataDict[Any], list[Prompt]]:
    """Return the rows of a case and the tags of each row."""
    generator = torch.Generator().manual_seed(21)
    randint = functools.partial(torch.randint, generator=generator)

    def tokens(count: int) -> list[int]:
        return randint(1, case.vocab, (count,)).tolist()

    rows: list[Row] = []
    for prompt_length, completions in case.prompts:
        prompt = tokens(prompt_length)
        if isinstance(completions, int):
            lengths = randint(
                prompt_length + 1, case.width + 1, (completions,)
            ).tolist()
        else:
            lengths = [prompt_length + completion for completion in completions]
        for length in lengths:
            row = prompt + tokens(length - prompt_length)
            rows.append((prompt_length, row, [(prompt_length, length)], 1.0))
    if case.forest_training:
        rows += _forest_training_rows(tokens)
    rows = [rows[index] for index in torch.randperm(len(rows), generator=generator)]
    data, prompts = build_rows(rows, width=case.width)
    data["advantages"] = torch.randn(len(rows), case.width, generator=generator)
    if case.sampler_replay:
        # Column t holds the candidates that token t was drawn from: the top-k ids
        # after the tokens before it, with log-probabilities normalized over them.
        candidate_ids = torch.zeros(
            len(rows), case.width, case.top_k, dtype=torch.int32
        )
        candidate_logprobs = torch.zeros(len(rows), case.width, case.top_k)
        for index, (_, row, *_) in enumerate(rows):
            top = _TABLE[torch.tensor(_causal_features(row)[:-1])].topk(case.top_k)
            candidate_ids[index, 1 : len(row)] = top.indices
            candidate_logprobs[index, 1 : len(row)] = top.values.log_softmax(-1)
        data["sampler_topk_token_ids"] = candidate_ids
        data["sampler_topk_logprobs"] = candidate_logprobs
    return data, prompts


def _run(
    case: _Case,
    cfg: dict[str, Any],
    model: torch.nn.Module,
    rows: BatchedDataDict[Any],
    prompts: list[Prompt],
    *,
    share: bool,
) -> tuple[_Values, torch.Tensor]:
    """Pack the rows and run both passes as the worker does.

    Returns the values of the run and the held count of each row.
    """
    data, order = pack_rows(rows, prompts, cfg, max_tokens=case.max_tokens, share=share)
    held = torch.zeros(rows.size, dtype=torch.long)
    if share:
        held[order] = data[SHARED_PREFIX]
    tags = [prompts[row] for row in order]
    count = len(data.micro_batch_indices[0])
    sampling = TrainingSamplingParams(
        top_k=case.top_k, sampler_replay=case.sampler_replay
    )
    cp_group = parallel_state.get_context_parallel_group()
    cp_rank = parallel_state.get_context_parallel_rank()
    cp_size = parallel_state.get_context_parallel_world_size()
    # The worker passes 1 for a Megatron-LM model and divides the gradients when it
    # finishes the step.
    valid = rows["token_mask"][:, 1:] * rows["sample_mask"].unsqueeze(-1)
    valid_toks = (torch.tensor(1.0) if case.hybrid else valid.sum()).cuda()

    def run_pass(processor: Any) -> list[dict[str, Any]]:
        """Run one pass over the microbatches and return what each one reports."""
        train = isinstance(processor, LossPostProcessor)
        batch = data.get_batch(batch_idx=0)
        if train and case.mtp_num_layers:
            # The worker adds this column when the model runs MTP.
            mask = batch["token_mask"] * batch["sample_mask"].unsqueeze(-1)
            batch["mtp_loss_mask"] = mask
        iterator, _, micro_batch_size, _, seq_length = get_microbatch_iterator(
            batch, cfg, data.size, None, mtp_enabled=case.mtp_num_layers > 0
        )
        microbatches = list(iterator)
        slices = zip(batch.micro_batch_indices[0], microbatches, strict=True)
        for (start, end), microbatch in slices:
            check_microbatch(
                microbatch,
                batch.slice(start, end),
                tags[start:end],
                halo=case.mtp_num_layers + 1,
                cp_rank=cp_rank,
                cp_size=cp_size,
            )
        iterator = iter(microbatches)
        model.train(train)
        if case.hybrid:
            return megatron_forward_backward(
                model=model,
                data_iterator=iterator,
                num_microbatches=count,
                seq_length=seq_length,
                mbs=micro_batch_size,
                post_processing_fn=processor,
                forward_only=not train,
                global_valid_seqs=valid_toks,
                global_valid_toks=valid_toks,
                sampling_params=sampling,
            )
        reported = []
        for _ in range(count):
            output, post_processor = forward_with_post_processing_fn(
                data_iterator=iterator,
                model=model,
                post_processing_fn=processor,
                global_valid_toks=valid_toks,
                sampling_params=sampling,
            )
            loss, report = post_processor(output)
            if train:
                # Megatron-LM's schedule scales the loss of a microbatch like this.
                loss = loss * cp_size / count
                loss.backward()
                report["loss"] = loss.item() * cp_size
            reported.append(report)
        return reported

    with torch.no_grad():
        reports = run_pass(LogprobsPostProcessor(cfg, sampling_params=sampling))
    # The worker returns the microbatches in order: row r is row r of its batch.
    logprobs = torch.empty(rows.size, case.width)
    logprobs[order] = torch.cat([report["logprobs"] for report in reports]).cpu()

    model.zero_grad()
    loss_fn = NLLLossFn() if case.hybrid else _PolicyGradientLoss()
    reports = run_pass(
        LossPostProcessor(
            loss_fn, cfg, num_microbatches=count, sampling_params=sampling
        )
    )
    grads = {}
    for name, parameter in model.named_parameters():
        # Summed over CP ranks: a dropped CP normalization changes this scale only.
        grad = parameter.grad.detach().clone()
        dist.all_reduce(grad, group=cp_group)
        grads[name] = grad.double().cpu()
    losses = [sum(float(report["loss"]) for report in reports)]
    if case.hybrid:
        # With calculate_per_token_loss Megatron-LM returns the mean over the MTP
        # targets of the pass, so the read passes no scale.
        losses.append(get_mtp_metrics()["mtp_1_loss"])
    return _Values(logprobs, losses, grads), held


def _truth(rows: BatchedDataDict[Any], top_k: Optional[int]) -> _Values:
    """Compute the unpacked rows on the table in fp64."""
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
    return _Values(logprobs, [loss.item()], {"table": table.grad})


def _norm(grads: dict[str, torch.Tensor]) -> float:
    """Return the norm of the gradients of all parameters together."""
    return torch.cat([grad.flatten() for grad in grads.values()]).norm().item()


def _check_case(case: _Case, *, fuse_loss: bool) -> None:
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    tp_size = parallel_state.get_tensor_model_parallel_world_size()
    cp_rank = parallel_state.get_context_parallel_rank()
    cp_size = parallel_state.get_context_parallel_world_size()
    cfg = policy_cfg(
        divisible_by=2 * tp_size * cp_size if tp_size * cp_size > 1 else 1,
        fuse_loss=fuse_loss,
        tensor_model_parallel_size=tp_size,
        context_parallel_size=cp_size,
        sequence_parallel=tp_size > 1,
        mtp_num_layers=case.mtp_num_layers,
    )
    rows, prompts = _build_rows(case)
    # This rank's vocabulary shard of the table.
    shard = slice(tp_rank * _VOCAB // tp_size, (tp_rank + 1) * _VOCAB // tp_size)
    if case.hybrid:
        model: torch.nn.Module = _hybrid_model(case)
    else:
        model = _CausalHistoryModel(_TABLE[:, shard].float().cuda(), cp_rank, cp_size)
    dense, _ = _run(case, cfg, model, rows, prompts, share=False)
    shared, held = _run(case, cfg, model, rows, prompts, share=True)

    # Without a dependent row the shared run is the dense run. One dependent row
    # must have the full width, so the shift back reaches the last column.
    assert (held[rows["input_lengths"] == case.width] > 0).any()
    if case.split_prompt is not None:
        prompt_lengths = torch.tensor([length for length, _ in prompts])
        assert (held[prompt_lengths == case.split_prompt] == 0).sum() > 1
    columns = torch.arange(case.width)
    in_row = columns < rows["input_lengths"][:, None]
    # The first token that a row stores has no prediction: a dependent row
    # returns 0 at columns 0 to its held count.
    predicted = columns > held[:, None]
    assert not shared.logprobs[~predicted].any()
    if case.hybrid:
        reference, runs = dense, [(shared, in_row & predicted)]
    else:
        reference = _truth(rows, case.top_k)
        reference.grads["table"] = reference.grads["table"][:, shard]
        runs = [(dense, in_row), (shared, in_row & predicted)]
    logprob_tolerance, scalar_tolerance, gradient_tolerance = case.tolerance
    for run, compared in runs:
        torch.testing.assert_close(
            run.logprobs[compared].double(),
            reference.logprobs[compared].double(),
            atol=logprob_tolerance,
            rtol=0.0,
        )
        assert [*run.losses, _norm(run.grads)] == pytest.approx(
            [*reference.losses, _norm(reference.grads)],
            rel=scalar_tolerance,
            abs=scalar_tolerance,
        )
        for name, grad in reference.grads.items():
            assert grad.norm() > 0, name
            difference = (run.grads[name] - grad).norm()
            assert difference <= gradient_tolerance * grad.norm(), name


@pytest.fixture(scope="module")
def single_rank_model_parallel(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """TP1/CP1 Megatron parallel state in this process on one GPU."""
    if not torch.cuda.is_available():
        skip_or_fail("the microbatch iterator moves each microbatch to CUDA")
    created = False
    if not dist.is_initialized():
        init_file = tmp_path_factory.mktemp("shared_prefix_parity") / "pg_init"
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


@pytest.fixture
def megatron_process_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Hold the process-wide state that a Megatron-LM model writes.

    The attention backend of the model needs the three switches at 1. They get their
    earlier state back after the test. The tracker keeps the MTP metrics of a process.
    """
    for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.setenv(name, "1")
    MTPLossLoggingHelper.reset_metrics_tracker()
    yield
    MTPLossLoggingHelper.reset_metrics_tracker()


@pytest.mark.usefixtures("single_rank_model_parallel", "megatron_process_state")
@pytest.mark.parametrize(
    ("case_name", "fuse_loss"),
    [
        pytest.param(
            name,
            fuse_loss,
            id=f"{name}-{'fused_loss' if fuse_loss else 'loss_per_row'}",
        )
        for name, case in _CASES.items()
        for fuse_loss in case.fuse_loss
    ],
)
def test_shared_prefixes_match_ordinary_packing(
    case_name: str, fuse_loss: bool
) -> None:
    _check_case(_CASES[case_name], fuse_loss=fuse_loss)


def _check_cases_on_ranks(
    rank: int, world_size: int, *, tp_size: int, cp_size: int
) -> None:
    del rank, world_size
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
    )
    try:
        for case in _CASES.values():
            if case.on_ranks:
                for fuse_loss in case.fuse_loss:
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
        functools.partial(_check_cases_on_ranks, tp_size=tp_size, cp_size=cp_size),
        world_size=world_size,
    )
