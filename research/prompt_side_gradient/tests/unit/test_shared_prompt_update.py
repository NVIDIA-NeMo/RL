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
"""The gradient of the shared-prompt update against that of full-sequence passes."""

import pytest
import torch
import torch.nn.functional as F
from prompt_side_gradient import shared_prompt_update
from prompt_side_gradient.shared_prompt_update import (
    PromptGradientConfig,
    SharedPromptUpdate,
    select_positions,
    shared_prefix_length,
)
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

VOCAB_SIZE = 211
PROMPT_LENGTH = 57
RESPONSE_LENGTHS = (9, 1, 14)
ROW_WEIGHTS = (1.0, -0.6, 0.45)
# The last prompt token is replayed: its logits score the first response token.
PREFIX_LENGTH = PROMPT_LENGTH - 1
# At the default initialization the prompt-side term is a small part of the gradient;
# with the parameters times 3 it is the larger part.
PARAMETER_SCALE = 3.0
TOLERANCE = 1e-9
# In half precision the update and the full passes round differently.
HALF_PRECISION_COSINE = 0.99
MODEL_SHAPE = dict(
    vocab_size=VOCAB_SIZE,
    hidden_size=64,
    intermediate_size=160,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=512,
)


def _rms_norm_in_input_dtype(self, hidden_states):
    """RMS norm that does not round to single precision as the stock one does."""
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))


class KeyValueGraphCut:
    """Takes the keys and values of chosen positions out of the graph of a full pass."""

    def __init__(self, model):
        self.in_graph = None
        for layer in model.model.layers:
            attention = layer.self_attn
            # The key as attention sees it: after the key norm where the model has one.
            getattr(attention, "k_norm", attention.k_proj).register_forward_hook(
                self._cut
            )
            attention.v_proj.register_forward_hook(self._cut)

    def _cut(self, module, inputs, output):
        if self.in_graph is None:
            return None
        in_graph = self.in_graph.view(1, -1, *([1] * (output.dim() - 2)))
        return torch.where(in_graph, output, output.detach())


def _weighted_nll(logits, input_ids, token_mask):
    """Sum over rows of weight * mean negative log-probability of the trained tokens."""
    log_probs = -F.cross_entropy(
        logits[:, :-1].transpose(1, 2), input_ids[:, 1:], reduction="none"
    )
    mask = token_mask[:, 1:].to(log_probs.dtype)
    row_nll = -(log_probs * mask).sum(dim=1) / mask.sum(dim=1)
    return (row_nll * torch.tensor(ROW_WEIGHTS).to(log_probs)).sum()


def _take_gradient(model):
    gradient = torch.cat(
        [
            torch.zeros_like(parameter).flatten()
            if parameter.grad is None
            else parameter.grad.flatten()
            for parameter in model.parameters()
        ]
    )
    model.zero_grad(set_to_none=True)
    return gradient


def _full_sequence_gradient(model, cut, input_ids, token_mask, prefix_positions):
    """Gradient of full passes with only `prefix_positions` of the prefix in the graph."""
    if prefix_positions is not None:
        in_graph = torch.ones(
            input_ids.shape[1], dtype=torch.bool, device=input_ids.device
        )
        in_graph[:PREFIX_LENGTH] = False
        in_graph[prefix_positions] = True
        cut.in_graph = in_graph
    logits = model(input_ids=input_ids, use_cache=False).logits
    _weighted_nll(logits, input_ids, token_mask).backward()
    cut.in_graph = None
    return _take_gradient(model)


def _shared_prompt_gradient(model, config, input_ids, token_mask):
    update = SharedPromptUpdate(model, config)
    shared = update.forward(input_ids, token_mask)
    loss = _weighted_nll(
        shared.logits,
        input_ids[:, shared.prefix_length :],
        token_mask[:, shared.prefix_length :],
    )
    update.backward(shared, loss)
    return _take_gradient(model)


def _small_random_model(family):
    torch.manual_seed(0)
    if family == "qwen3":
        model = Qwen3ForCausalLM(Qwen3Config(head_dim=16, **MODEL_SHAPE))
    else:
        model = Qwen2ForCausalLM(Qwen2Config(**MODEL_SHAPE))
    for parameter in model.parameters():
        parameter.data.mul_(PARAMETER_SCALE)
    model.train()
    return model


@pytest.fixture(params=["qwen3", "qwen2"])
def model(request, monkeypatch):
    """Double-precision model, on which the update equals full passes up to rounding."""
    model = _small_random_model(request.param)
    for module in model.modules():
        if type(module).__name__.endswith("RMSNorm"):
            monkeypatch.setattr(type(module), "forward", _rms_norm_in_input_dtype)
    return model.double()


@pytest.fixture
def batch():
    """Rows of one prompt with responses of different lengths, right-padded."""
    generator = torch.Generator().manual_seed(1)
    sequence_length = PROMPT_LENGTH + max(RESPONSE_LENGTHS)
    input_ids = torch.zeros(len(RESPONSE_LENGTHS), sequence_length, dtype=torch.long)
    token_mask = torch.zeros_like(input_ids)
    input_ids[:, :PROMPT_LENGTH] = torch.randint(
        1, VOCAB_SIZE, (PROMPT_LENGTH,), generator=generator
    )
    for row, response_length in enumerate(RESPONSE_LENGTHS):
        response = slice(PROMPT_LENGTH, PROMPT_LENGTH + response_length)
        input_ids[row, response] = torch.randint(
            1, VOCAB_SIZE, (response_length,), generator=generator
        )
        token_mask[row, response] = 1
    return input_ids, token_mask


def test_replay_logits_match_full_forward(model, batch):
    input_ids, token_mask = batch
    with torch.no_grad():
        full_logits = model(input_ids=input_ids, use_cache=False).logits
        shared = SharedPromptUpdate(
            model, PromptGradientConfig(mode="detached")
        ).forward(input_ids, token_mask)
    assert shared.prefix_length == PREFIX_LENGTH
    assert torch.allclose(
        shared.logits, full_logits[:, PREFIX_LENGTH:], rtol=0, atol=TOLERANCE
    )


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
@pytest.mark.parametrize(
    "selection, prefix_positions",
    [
        (dict(mode="exact"), None),
        (dict(mode="detached"), []),
        (
            dict(mode="sparse", num_leading_positions=3, num_trailing_positions=5),
            [0, 1, 2, 51, 52, 53, 54, 55],
        ),
        (dict(mode="sparse", block_fraction=0.25, block_size=8), "selected"),
        (
            dict(
                mode="sparse", num_leading_positions=1, block_fraction=0.4, block_size=4
            ),
            "selected",
        ),
        (dict(mode="sparse", block_fraction=1.0, block_size=8), None),
    ],
)
def test_gradient_matches_full_sequence_passes(
    model, batch, monkeypatch, gradient_checkpointing, selection, prefix_positions
):
    input_ids, token_mask = batch
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    selected = []
    original_select_positions = shared_prompt_update.select_positions

    def recording_select_positions(config, key_value_grad_square):
        selected.append(original_select_positions(config, key_value_grad_square))
        return selected[-1]

    monkeypatch.setattr(
        shared_prompt_update, "select_positions", recording_select_positions
    )

    gradient = _shared_prompt_gradient(
        model, PromptGradientConfig(**selection), input_ids, token_mask
    )

    if prefix_positions == "selected":
        prefix_positions = selected[0].tolist()
        assert 0 < len(prefix_positions) < PREFIX_LENGTH
    expected = _full_sequence_gradient(
        model, KeyValueGraphCut(model), input_ids, token_mask, prefix_positions
    )
    assert (gradient - expected).norm() / expected.norm() < TOLERANCE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("family", ["qwen3", "qwen2"])
@pytest.mark.parametrize("weights_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "selection, prefix_positions",
    [
        (dict(mode="exact"), None),
        (dict(mode="detached"), []),
        (
            dict(mode="sparse", num_leading_positions=3, num_trailing_positions=5),
            [0, 1, 2, 51, 52, 53, 54, 55],
        ),
        (dict(mode="sparse", block_fraction=1.0, block_size=8), None),
    ],
)
def test_half_precision_gradient_is_close_to_full_sequence_passes(
    batch, family, weights_dtype, selection, prefix_positions
):
    """The half-precision kernels: single-precision weights under autocast, or bf16 weights."""
    model = _small_random_model(family).to("cuda", weights_dtype)
    input_ids, token_mask = (tensor.to("cuda") for tensor in batch)
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=weights_dtype == torch.float32
    ):
        gradient = _shared_prompt_gradient(
            model, PromptGradientConfig(**selection), input_ids, token_mask
        )
        expected = _full_sequence_gradient(
            model, KeyValueGraphCut(model), input_ids, token_mask, prefix_positions
        )
    cosine = F.cosine_similarity(gradient.float(), expected.float(), dim=0)
    assert cosine > HALF_PRECISION_COSINE


def test_detached_mode_drops_a_large_part_of_this_gradient(model, batch):
    input_ids, token_mask = batch
    exact = _shared_prompt_gradient(
        model, PromptGradientConfig(mode="exact"), input_ids, token_mask
    )
    detached = _shared_prompt_gradient(
        model, PromptGradientConfig(mode="detached"), input_ids, token_mask
    )
    assert (exact - detached).norm() / exact.norm() > 0.1


def test_shared_prefix_stops_where_rows_differ():
    input_ids = torch.tensor([[5, 6, 7, 8, 9, 3], [5, 6, 7, 4, 9, 3]])
    token_mask = torch.tensor([[0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1]])
    assert shared_prefix_length(input_ids, token_mask) == 3


def test_shared_prefix_stops_ahead_of_the_first_trained_token():
    input_ids = torch.tensor([[5, 6, 7, 8, 9, 3], [5, 6, 7, 8, 9, 2]])
    token_mask = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1]])
    assert shared_prefix_length(input_ids, token_mask) == 2


def test_shared_prefix_leaves_one_position_to_replay():
    input_ids = torch.tensor([[5, 6, 7], [5, 6, 7]])
    assert shared_prefix_length(input_ids, torch.zeros_like(input_ids)) == 2


def test_rows_without_a_shared_leading_token_are_rejected():
    input_ids = torch.tensor([[5, 6, 7], [4, 6, 7]])
    with pytest.raises(ValueError, match="share no leading token"):
        shared_prefix_length(input_ids, torch.tensor([[0, 0, 1], [0, 0, 1]]))


def test_select_positions_takes_ends_and_largest_blocks():
    key_value_grad_square = torch.zeros(18)
    key_value_grad_square[9] = 3.0
    key_value_grad_square[4] = 1.0
    config = PromptGradientConfig(
        mode="sparse",
        num_leading_positions=2,
        num_trailing_positions=1,
        block_fraction=0.2,
        block_size=4,
    )
    assert select_positions(config, key_value_grad_square).tolist() == [
        0,
        1,
        8,
        9,
        10,
        11,
        17,
    ]


def test_sparse_mode_without_a_selection_is_rejected():
    with pytest.raises(ValueError, match="selects no position"):
        PromptGradientConfig(mode="sparse")


@pytest.mark.parametrize("mode", ["exact", "detached"])
def test_selection_outside_sparse_mode_is_rejected(mode):
    with pytest.raises(ValueError, match="apply to prompt_gradient.mode 'sparse'"):
        PromptGradientConfig(mode=mode, block_fraction=0.25)


def test_eager_attention_is_rejected(model, batch):
    input_ids, token_mask = batch
    model.config._attn_implementation = "eager"
    update = SharedPromptUpdate(model, PromptGradientConfig(mode="exact"))
    with pytest.raises(RuntimeError, match="not 'eager'"):
        update.forward(input_ids, token_mask)


def test_unsupported_model_type_is_rejected():
    llama = LlamaForCausalLM(LlamaConfig(**MODEL_SHAPE))
    with pytest.raises(NotImplementedError, match="model types"):
        SharedPromptUpdate(llama, PromptGradientConfig(mode="exact"))
