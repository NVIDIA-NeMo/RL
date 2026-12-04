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
"""Parity of ``sequence_packing.share_prefixes`` with ordinary packing on real layers.

The model is a Megatron-LM ``HybridModel`` in fp32: a Mamba layer, an attention layer
and an MLP, then one MTP depth of an attention layer and an MLP. It has no MoE layer,
so no router can send a token with two nearly tied scores to another expert.

The same rows run twice on the same weights through the production path
(``shard_meta_for_dp``, the packing that the worker attaches,
``get_microbatch_iterator``, and ``megatron_forward_backward`` with
``LogprobsPostProcessor`` and ``LossPostProcessor``): with the halo in the packing
arguments and without it. The training pass builds the batch and the iterator as
``MegatronPolicyWorker.train_microbatch`` does, with ``NLLLossFn`` as the loss. It
passes 1 for the two valid counts, so the loss and the gradients are not divided by
the count of valid tokens. The test reads the MTP loss with ``get_mtp_metrics``. The
two runs must agree in the log-probabilities, the loss, the MTP loss and the gradient
of every parameter. Behind a Mamba layer they agree to rounding, not bit for bit.

A ``HybridModel`` with MTP layers accepts the position embedding types ``rope`` and
``none``, so its outputs do not depend on the values of ``position_ids``. A hook on
its embedding therefore checks that each token arrives with the position of its
column.

The test needs one GPU and skips without one. With
``NRL_REQUIRE_SHARED_PREFIX_TESTS=1``, which the Megatron lanes set, it fails instead.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from typing import Any

import pytest
import torch

# Probe the concrete module: test_modelopt_worker_utils.py leaves stub
# ``megatron.bridge`` packages in sys.modules that a package probe accepts.
pytest.importorskip("megatron.bridge.training.utils.packed_seq_utils")

from megatron.core.models.hybrid.hybrid_model import HybridModel  # noqa: E402
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.multi_token_prediction import (  # noqa: E402
    MTPLossLoggingHelper,
)
from megatron.core.transformer.transformer_config import (  # noqa: E402
    TransformerConfig,
)

from nemo_rl.algorithms.loss import NLLLossFn  # noqa: E402
from nemo_rl.data_plane.schema import (  # noqa: E402
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.models.megatron.common import get_mtp_metrics  # noqa: E402
from nemo_rl.models.megatron.data import get_microbatch_iterator  # noqa: E402
from nemo_rl.models.megatron.train import (  # noqa: E402
    LogprobsPostProcessor,
    LossPostProcessor,
    megatron_forward_backward,
)
from nemo_rl.models.policy.workers.megatron_policy_worker import (  # noqa: E402
    _model_needs_router_padding_mask,
)
from tests.unit.models.megatron.test_shared_prefix_data import (  # noqa: E402
    _policy_cfg,
)

# The packing step, and the fixture of the TP1/CP1 Megatron parallel state in this
# process.
from tests.unit.models.megatron.test_shared_prefix_logprob_oracle import (  # noqa: E402
    _pack,
    single_rank_model_parallel,  # noqa: F401
)

pytestmark = pytest.mark.mcore

_VOCAB = 1024
# (prompt length, completion lengths) per prompt. Rows cross the Mamba scan chunk of
# 128 tokens, and one completion is shorter than the Mamba convolution of 4 tokens.
# The last prompt has one row.
_PROMPTS = ((150, (40, 77, 21)), (97, (64, 1, 30)), (33, (12,)))
_WIDTH = max(prompt + max(completions) for prompt, completions in _PROMPTS)
# Token budget of one microbatch. Each run takes more than one microbatch.
_MAX_TOKENS = 512
_CFG = _policy_cfg(mtp_num_layers=1)
# The two runs differ by fp32 rounding: Megatron-LM sums in another order for a
# dependent row. Each tolerance is several times the largest difference measured.
# Absolute, on the log-probabilities.
_LOGPROB_TOLERANCE = 1e-2
# Relative, on the loss, the MTP loss and the gradient norm.
_SCALAR_TOLERANCE = 1e-4
# Relative, on the gradient of each parameter.
_GRADIENT_TOLERANCE = 2e-2


@dataclass
class _Values:
    # [rows, width]; column c holds the log-probability of token c, column 0 holds 0.
    logprobs: torch.Tensor
    loss: float
    mtp_loss: float
    # Parameter name -> fp64 gradient.
    grads: dict[str, torch.Tensor]
    # Per row, the count of leading prompt tokens that it leaves to its holder row.
    held: torch.Tensor
    # Whether every token reached the embedding with the position of its column.
    positions_follow_columns: bool


def _build_model(seed: int) -> HybridModel:
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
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
        vocab_size=_VOCAB,
        max_sequence_length=_WIDTH,
        hybrid_layer_pattern="M*-/*-",
        position_embedding_type="rope",
    )
    return model.cuda()


def _build_rows(seed: int) -> tuple[BatchedDataDict[Any], list[dict[str, int]]]:
    """Return the rows and the two tags that the rollout reassembler gives each row.

    A token id is in one prompt or in one completion, once. It therefore names the
    column of its token.
    """
    generator = torch.Generator().manual_seed(seed)
    tokens = iter((torch.randperm(_VOCAB - 1, generator=generator) + 1).tolist())
    # The digest of a row's prompt, the prompt length and the tokens.
    rows: list[tuple[int, int, list[int]]] = []
    for digest, (prompt_length, completions) in enumerate(_PROMPTS):
        prompt = list(islice(tokens, prompt_length))
        for completion in completions:
            row = prompt + list(islice(tokens, completion))
            rows.append((digest, prompt_length, row))
    rows = [rows[index] for index in torch.randperm(len(rows), generator=generator)]
    input_ids = torch.zeros(len(rows), _WIDTH, dtype=torch.long)
    token_mask = torch.zeros(len(rows), _WIDTH)
    for index, (_, prompt_length, row) in enumerate(rows):
        input_ids[index, : len(row)] = torch.tensor(row)
        token_mask[index, prompt_length : len(row)] = 1.0
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": torch.tensor([len(row) for *_, row in rows]),
            "token_mask": token_mask,
            "sample_mask": torch.ones(len(rows)),
        }
    )
    tags = [
        {PROMPT_LENGTH_TAG: prompt_length, PROMPT_DIGEST_TAG: digest}
        for digest, prompt_length, _ in rows
    ]
    return data, tags


def _run(
    model: HybridModel,
    rows: BatchedDataDict[Any],
    tags: list[dict[str, int]],
    *,
    share: bool,
) -> _Values:
    """Pack the rows and run both passes as the worker does."""
    data, order, held = _pack(rows, tags, _CFG, max_tokens=_MAX_TOKENS, share=share)

    # The column of each token id. Token id 0 pads `rows`, and the MTP block fills
    # with it after its roll: it reaches the embedding with position 0.
    column_of = torch.zeros(_VOCAB, dtype=torch.long)
    column_of[rows["input_ids"]] = torch.arange(_WIDTH).expand(rows.size, -1)
    column_of[0] = 0
    column_of = column_of.cuda()
    embedded: list[bool] = []

    def check_positions(module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        positions = column_of[kwargs["input_ids"]]
        embedded.append(torch.equal(kwargs["position_ids"], positions))

    hook = model.embedding.register_forward_pre_hook(check_positions, with_kwargs=True)

    # The log-probability pass: no gradients and no MTP loss mask.
    model.eval()
    iterator, count, micro_batch_size, _, padded_seq_length = get_microbatch_iterator(
        data.get_batch(batch_idx=0), _CFG, data.size, None, mtp_enabled=True
    )
    with torch.no_grad():
        outputs = megatron_forward_backward(
            model=model,
            data_iterator=iterator,
            num_microbatches=count,
            seq_length=padded_seq_length,
            mbs=micro_batch_size,
            post_processing_fn=LogprobsPostProcessor(_CFG),
            forward_only=True,
        )
    # The worker returns the microbatches in order: row r is row r of its batch.
    logprobs = torch.empty(rows.size, _WIDTH)
    logprobs[order] = torch.cat([output["logprobs"] for output in outputs]).cpu()

    # The training pass. The worker adds the MTP loss mask to the batch.
    model.train()
    batch = data.get_batch(batch_idx=0)
    batch["mtp_loss_mask"] = batch["token_mask"] * batch["sample_mask"].unsqueeze(-1)
    iterator, count, micro_batch_size, _, padded_seq_length = get_microbatch_iterator(
        batch,
        _CFG,
        data.size,
        None,
        mtp_enabled=True,
        # As the worker sets it: False for a model that updates no expert bias.
        create_router_padding_mask=_model_needs_router_padding_mask(
            model, pack_sequences=True
        ),
    )
    assert count > 1
    model.zero_grad()
    # The worker passes 1 here and divides the gradients when it finishes the step.
    placeholder = torch.tensor(1.0, device="cuda")
    microbatch_metrics = megatron_forward_backward(
        model=model,
        data_iterator=iterator,
        num_microbatches=count,
        seq_length=padded_seq_length,
        mbs=micro_batch_size,
        post_processing_fn=LossPostProcessor(NLLLossFn(), _CFG, num_microbatches=count),
        global_valid_seqs=placeholder,
        global_valid_toks=placeholder,
    )
    hook.remove()
    return _Values(
        logprobs=logprobs,
        loss=sum(metrics["loss"] for metrics in microbatch_metrics),
        # With calculate_per_token_loss Megatron-LM returns the mean over the MTP
        # targets of the pass, so the read passes no scale.
        mtp_loss=get_mtp_metrics()["mtp_1_loss"],
        grads={
            name: parameter.grad.double().cpu()
            for name, parameter in model.named_parameters()
        },
        held=held,
        positions_follow_columns=bool(embedded) and all(embedded),
    )


def _norm(grads: dict[str, torch.Tensor]) -> float:
    """Return the norm of the gradients of all parameters together."""
    return torch.cat([grad.flatten() for grad in grads.values()]).norm().item()


@pytest.fixture
def fresh_mtp_metrics() -> Iterator[None]:
    """Clear the tracker in which Megatron-LM keeps the MTP metrics of a process."""
    MTPLossLoggingHelper.reset_metrics_tracker()
    yield
    MTPLossLoggingHelper.reset_metrics_tracker()


@pytest.fixture
def attention_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hold the process-wide switches that Megatron-LM writes when it builds a model.

    The attention backend of the model needs the three at 1. They get their earlier
    state back after the test.
    """
    for name in ("NVTE_FLASH_ATTN", "NVTE_FUSED_ATTN", "NVTE_UNFUSED_ATTN"):
        monkeypatch.setenv(name, "1")


@pytest.mark.usefixtures(
    "single_rank_model_parallel", "fresh_mtp_metrics", "attention_switches"
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shared_prefixes_match_ordinary_packing_on_a_hybrid_model(seed: int) -> None:
    model = _build_model(seed)
    rows, tags = _build_rows(seed)
    dense = _run(model, rows, tags, share=False)
    shared = _run(model, rows, tags, share=True)

    # Without a dependent row the shared run is the dense run.
    assert (shared.held > 0).sum() > 1
    assert dense.positions_follow_columns
    assert shared.positions_follow_columns
    columns = torch.arange(_WIDTH)
    in_row = columns < rows["input_lengths"][:, None]
    # The first token that a row stores has no prediction: a dependent row
    # returns 0 at columns 0 to its held count.
    predicted = columns > shared.held[:, None]
    assert not shared.logprobs[~predicted].any()
    compared = in_row & predicted
    torch.testing.assert_close(
        shared.logprobs[compared],
        dense.logprobs[compared],
        atol=_LOGPROB_TOLERANCE,
        rtol=0.0,
    )
    assert shared.loss == pytest.approx(dense.loss, rel=_SCALAR_TOLERANCE)
    assert shared.mtp_loss == pytest.approx(dense.mtp_loss, rel=_SCALAR_TOLERANCE)
    assert _norm(shared.grads) == pytest.approx(
        _norm(dense.grads), rel=_SCALAR_TOLERANCE
    )
    for name, grad in dense.grads.items():
        assert grad.norm() > 0, name
        difference = (shared.grads[name] - grad).norm()
        assert difference <= _GRADIENT_TOLERANCE * grad.norm(), name
