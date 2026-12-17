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
"""The shared-prompt microbatch loop against the ordinary Automodel one."""

from contextlib import nullcontext

import pytest
import torch
from prompt_side_gradient.forward_backward import (
    drop_leading_positions,
    shared_prompt_forward_backward,
)
from prompt_side_gradient.shared_prompt_update import (
    PromptGradientConfig,
    SharedPromptUpdate,
)
from transformers import Qwen3Config, Qwen3ForCausalLM

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn, NLLLossFn
from nemo_rl.algorithms.loss.interfaces import LossInputType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import ProcessedInputs, ProcessedMicrobatch
from nemo_rl.models.automodel.train import (
    LossPostProcessor,
    automodel_forward_backward,
)

VOCAB_SIZE = 211
PROMPT_LENGTH = 23
RESPONSE_LENGTHS = (7, 2, 11)
NUM_MICROBATCHES = 2


@pytest.fixture
def model():
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=VOCAB_SIZE,
            hidden_size=64,
            intermediate_size=160,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=512,
        )
    )
    model.train()
    return model


def _microbatches():
    """Microbatches of one prompt each, with the fields of a GRPO training batch."""
    generator = torch.Generator().manual_seed(1)
    num_rows = len(RESPONSE_LENGTHS)
    sequence_length = PROMPT_LENGTH + max(RESPONSE_LENGTHS)
    microbatches = []
    for _ in range(NUM_MICROBATCHES):
        input_ids = torch.zeros(num_rows, sequence_length, dtype=torch.long)
        token_mask = torch.zeros(num_rows, sequence_length)
        input_ids[:, :PROMPT_LENGTH] = torch.randint(
            1, VOCAB_SIZE, (PROMPT_LENGTH,), generator=generator
        )
        for row, response_length in enumerate(RESPONSE_LENGTHS):
            response = slice(PROMPT_LENGTH, PROMPT_LENGTH + response_length)
            input_ids[row, response] = torch.randint(
                1, VOCAB_SIZE, (response_length,), generator=generator
            )
            token_mask[row, response] = 1
        sampled_logprobs = -torch.rand(num_rows, sequence_length, generator=generator)
        data_dict = BatchedDataDict(
            {
                "input_ids": input_ids,
                "input_lengths": torch.tensor(RESPONSE_LENGTHS) + PROMPT_LENGTH,
                "token_mask": token_mask,
                "sample_mask": torch.ones(num_rows),
                "advantages": torch.randn(
                    num_rows, sequence_length, generator=generator
                ),
                "prev_logprobs": sampled_logprobs,
                "generation_logprobs": sampled_logprobs,
                "reference_policy_logprobs": sampled_logprobs - 0.1,
            }
        )
        microbatches.append(
            ProcessedMicrobatch(
                data_dict=data_dict,
                processed_inputs=ProcessedInputs(
                    input_ids=input_ids,
                    seq_len=sequence_length,
                    attention_mask=torch.ones(
                        num_rows, sequence_length, dtype=torch.bool
                    ),
                    position_ids=torch.arange(sequence_length).repeat(num_rows, 1),
                ),
                original_batch_size=num_rows,
                original_seq_len=sequence_length,
            )
        )
    return microbatches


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


def _loss_post_processor(loss_fn):
    return LossPostProcessor(
        loss_fn=loss_fn,
        cfg={},
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
    )


def _normalizers(microbatches):
    """Valid sequences and tokens of the global batch that the microbatches form."""
    valid_seqs = sum(mb.data_dict["sample_mask"].sum() for mb in microbatches)
    valid_toks = sum(mb.data_dict["token_mask"][:, 1:].sum() for mb in microbatches)
    return valid_seqs, valid_toks


@pytest.mark.parametrize(
    "make_loss_fn",
    [
        NLLLossFn,
        lambda: ClippedPGLossFn(ClippedPGLossConfig(reference_policy_kl_penalty=0.01)),
    ],
    ids=["nll", "clipped_pg"],
)
def test_exact_mode_reproduces_the_ordinary_update(model, make_loss_fn):
    loss_post_processor = _loss_post_processor(make_loss_fn())
    global_valid_seqs, global_valid_toks = _normalizers(_microbatches())

    expected_results = automodel_forward_backward(
        model=model,
        data_iterator=iter(_microbatches()),
        post_processing_fn=loss_post_processor,
        device_mesh=None,
        padding_token_id=0,
        autocast_context_factory=nullcontext,
        global_valid_seqs=global_valid_seqs,
        global_valid_toks=global_valid_toks,
        num_valid_microbatches=NUM_MICROBATCHES,
    )
    expected_gradient = _take_gradient(model)

    seen_microbatches = []
    results = shared_prompt_forward_backward(
        SharedPromptUpdate(model, PromptGradientConfig(mode="exact")),
        iter(_microbatches()),
        loss_post_processor,
        autocast_context_factory=nullcontext,
        global_valid_seqs=global_valid_seqs,
        global_valid_toks=global_valid_toks,
        sampling_params=None,
        sequence_dim=1,
        dp_size=1,
        num_global_batches=1,
        num_valid_microbatches=NUM_MICROBATCHES,
        on_microbatch_start=seen_microbatches.append,
    )
    gradient = _take_gradient(model)

    assert seen_microbatches == list(range(NUM_MICROBATCHES))
    assert (gradient - expected_gradient).norm() / expected_gradient.norm() < 1e-4
    assert len(results) == len(expected_results)
    for (loss, metrics), (expected_loss, expected_metrics) in zip(
        results, expected_results
    ):
        assert torch.allclose(loss, expected_loss, rtol=1e-5, atol=1e-6)
        assert metrics.keys() == expected_metrics.keys()
        assert metrics["num_valid_samples"] == expected_metrics["num_valid_samples"]


def test_detached_mode_changes_the_gradient(model):
    loss_post_processor = _loss_post_processor(NLLLossFn())
    global_valid_seqs, global_valid_toks = _normalizers(_microbatches())
    gradients = {}
    for mode in ("exact", "detached"):
        shared_prompt_forward_backward(
            SharedPromptUpdate(model, PromptGradientConfig(mode=mode)),
            iter(_microbatches()),
            loss_post_processor,
            autocast_context_factory=nullcontext,
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
            sampling_params=None,
            sequence_dim=1,
            dp_size=1,
            num_global_batches=1,
            num_valid_microbatches=NUM_MICROBATCHES,
            on_microbatch_start=lambda microbatch_index: None,
        )
        gradients[mode] = _take_gradient(model)
    difference = (gradients["exact"] - gradients["detached"]).norm()
    assert difference / gradients["exact"].norm() > 1e-3


def test_padding_microbatch_is_rejected(model):
    with pytest.raises(RuntimeError, match="padding microbatch"):
        shared_prompt_forward_backward(
            SharedPromptUpdate(model, PromptGradientConfig(mode="exact")),
            iter(_microbatches()),
            _loss_post_processor(NLLLossFn()),
            autocast_context_factory=nullcontext,
            global_valid_seqs=torch.tensor(1.0),
            global_valid_toks=torch.tensor(1.0),
            sampling_params=None,
            sequence_dim=1,
            dp_size=1,
            num_global_batches=1,
            num_valid_microbatches=0,
            on_microbatch_start=lambda microbatch_index: None,
        )


def test_loss_on_logits_is_rejected(model):
    loss_fn = NLLLossFn()
    loss_fn.input_type = LossInputType.LOGIT
    with pytest.raises(NotImplementedError, match="next-token log-probabilities"):
        shared_prompt_forward_backward(
            SharedPromptUpdate(model, PromptGradientConfig(mode="exact")),
            iter(_microbatches()),
            _loss_post_processor(loss_fn),
            autocast_context_factory=nullcontext,
            global_valid_seqs=torch.tensor(1.0),
            global_valid_toks=torch.tensor(1.0),
            sampling_params=None,
            sequence_dim=1,
            dp_size=1,
            num_global_batches=1,
            num_valid_microbatches=NUM_MICROBATCHES,
            on_microbatch_start=lambda microbatch_index: None,
        )


def test_drop_leading_positions_slices_sequence_aligned_tensors_only():
    data_dict = BatchedDataDict(
        {
            "input_ids": torch.arange(10).view(2, 5),
            "teacher_topk_logits": torch.arange(30).view(2, 5, 3),
            "sample_mask": torch.ones(2),
            "prompt_ids": ["a", "b"],
        }
    )
    dropped = drop_leading_positions(data_dict, 3)
    assert dropped["input_ids"].tolist() == [[3, 4], [8, 9]]
    assert dropped["teacher_topk_logits"].shape == (2, 2, 3)
    assert dropped["sample_mask"].shape == (2,)
    assert dropped["prompt_ids"] == ["a", "b"]
    assert data_dict["input_ids"].shape == (2, 5)
