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
import itertools
import math
import pickle

import pytest
import torch
from pydantic import ValidationError

from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    create_advantage_estimator,
)
from nemo_rl.algorithms.grpo import GRPOConfig, MasterConfig
from nemo_rl.algorithms.logits_sampling_utils import TrainingSamplingParams
from nemo_rl.algorithms.loss import (
    ClippedPGLossConfig,
    ClippedPGLossFn,
    DistillationLossConfig,
    DistillationLossFn,
    DPOLossConfig,
    DPOLossFn,
    NLLLossFn,
    prepare_loss_input,
)
from nemo_rl.algorithms.loss.clipped_pg import clipped_pg_diagnostic_metrics
from nemo_rl.algorithms.loss.cross_tokenizer.loss_utils import (
    build_exact_token_map,
    chunk_average_log_probs,
    localize_alignment,
    valid_chunk_mask,
)
from nemo_rl.algorithms.loss.cross_tokenizer.projection_based import (
    CrossTokenizerDistillationLossConfig,
    CrossTokenizerDistillationLossFn,
)
from nemo_rl.algorithms.loss.interfaces import MetricNormalizer
from nemo_rl.algorithms.utils import calculate_kl
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.algo import check_common
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.model_utils import (
    cp_shift_next,
    vocab_parallel_gather_columns,
)
from nemo_rl.utils.tensor_ops import masked_mean


def setup_dpo_loss_test_data(vocab_size=16, batch_size=1):
    seq_len = 4
    data = {
        "input_ids": torch.arange(vocab_size / 2)
        .reshape(2 * batch_size, 4)
        .to(torch.int64)
        .to("cuda"),
        "token_mask": torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]]).to("cuda"),
        "sample_mask": torch.tensor([1, 1]).to("cuda"),
        "reference_policy_logprobs": torch.zeros((2 * batch_size, seq_len)).to("cuda"),
    }

    next_token_logits = torch.zeros((2 * batch_size, seq_len, vocab_size)).to("cuda")
    return data, next_token_logits


def test_nll_loss():
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    loss_fn = NLLLossFn()

    vocab_size = 8
    data = {
        "input_ids": torch.arange(vocab_size / 2)
        .unsqueeze(0)
        .to(torch.int64)
        .to("cuda"),
        "token_mask": torch.tensor([[0, 0, 1, 1]]).to("cuda"),
        "sample_mask": torch.tensor([1]).to("cuda"),
        "num_valid_tokens_in_batch": torch.tensor([2]),
    }

    ### assume we predict the correct token with high probability
    next_token_logits = (
        torch.tensor(
            [
                [0, 999.0, 0, 0, 0, 0, 0, 0],
                [0, 0, 999.0, 0, 0, 0, 0, 0],
                [0, 0, 0, 999.0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0.0, 0, 0, 0],  ## unused because we don't have a label
            ]
        )
        .unsqueeze(0)
        .to("cuda")
    )
    loss_input, data = prepare_loss_input(next_token_logits, data, loss_fn)
    loss, metrics_dict = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["token_mask"] * data["sample_mask"].unsqueeze(-1)
        ),
        **loss_input,
    )
    torch.testing.assert_close(loss.cpu(), torch.tensor(0.0))
    # Check the metrics dictionary contains the expected values
    assert metrics_dict["num_unmasked_tokens"] == 2

    ## now assume we predict the incorrect token with high probability
    next_token_logits = (
        torch.tensor(
            [
                [999.0, 0, 0, 0, 0, 0, 0, 0],
                [0, 999.0, 0, 0, 0, 0, 0, 0],
                [0, 0, 999.0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
            ]
        )
        .unsqueeze(0)
        .to("cuda")
    )
    loss_input, data = prepare_loss_input(next_token_logits, data, loss_fn)
    loss, metrics_dict = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["token_mask"] * data["sample_mask"].unsqueeze(-1)
        ),
        **loss_input,
    )
    ## loss per token is 999, and we have two unmasked tokens
    ## NLLLossFn averages the loss over unmasked tokens
    torch.testing.assert_close(loss.cpu(), torch.tensor(999.0))
    assert metrics_dict["num_unmasked_tokens"] == 2


def test_dpo_loss():
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    vocab_size = 16
    batch_size = 1
    num_unmasked_tokens = 2
    data, next_token_logits = setup_dpo_loss_test_data(
        vocab_size=vocab_size,
        batch_size=batch_size,
    )
    loss_fn = DPOLossFn(
        cfg=DPOLossConfig(
            reference_policy_kl_penalty=0.0,
            preference_loss_weight=1.0,
            sft_loss_weight=0.0,
            preference_average_log_probs=False,
            sft_average_log_probs=False,
        )
    )

    loss_input, data = prepare_loss_input(next_token_logits, data, loss_fn)
    loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["token_mask"] * data["sample_mask"].unsqueeze(-1)
        ),
        **loss_input,
    )

    ## chosen and rejected errors are the same, so difference between them is 0
    assert torch.isclose(loss.cpu(), -torch.nn.functional.logsigmoid(torch.tensor(0.0)))

    loss_fn_with_sft = DPOLossFn(
        cfg=DPOLossConfig(
            reference_policy_kl_penalty=0.0,
            preference_loss_weight=1.0,
            sft_loss_weight=0.5,
            preference_average_log_probs=False,
            sft_average_log_probs=False,
        )
    )

    loss_input, data = prepare_loss_input(next_token_logits, data, loss_fn_with_sft)
    loss_sft, _ = loss_fn_with_sft(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )

    expected_sft_loss = (
        -(
            torch.nn.functional.log_softmax(torch.tensor([[0.0] * vocab_size]), dim=-1)[
                :, 0
            ].sum()
        )
        * num_unmasked_tokens
        * batch_size
    )
    expected_preference_loss = -torch.nn.functional.logsigmoid(torch.tensor(0.0))
    assert torch.isclose(
        loss_sft.cpu(),
        0.5 * expected_sft_loss + expected_preference_loss,
    )


def test_dpo_loss_varying_sequence_lengths():
    """Test DPO loss with varying sequence lengths and preference_average_log_probs=True."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    # Create DPO loss function with preference_average_log_probs=True
    dpo_loss_fn_no_avg = DPOLossFn(
        DPOLossConfig(
            reference_policy_kl_penalty=0.1,
            preference_loss_weight=1.0,
            sft_loss_weight=0.5,
            preference_average_log_probs=False,
            sft_average_log_probs=False,
        )
    )
    dpo_loss_fn_avg = DPOLossFn(
        DPOLossConfig(
            reference_policy_kl_penalty=0.1,
            preference_loss_weight=1.0,
            sft_loss_weight=0.5,
            preference_average_log_probs=True,
            sft_average_log_probs=True,
        )
    )

    # Create test data with varying sequence lengths
    # Batch size 4 (2 pairs of chosen/rejected)
    # Sequence lengths: [3, 5, 4, 6]
    batch_size = 4
    max_seq_len = 6
    vocab_size = 10

    # Create input_ids with varying lengths
    input_ids = torch.zeros((batch_size, max_seq_len), dtype=torch.long).to("cuda")
    input_ids[0, :3] = torch.arange(3)  # length 3
    input_ids[1, :5] = torch.arange(5)  # length 5
    input_ids[2, :4] = torch.arange(4)  # length 4
    input_ids[3, :6] = torch.arange(6)  # length 6

    # Create token masks based on sequence lengths
    token_mask = torch.zeros((batch_size, max_seq_len)).to("cuda")
    token_mask[0, :3] = 1.0
    token_mask[1, :5] = 1.0
    token_mask[2, :4] = 1.0
    token_mask[3, :6] = 1.0

    # Create sample mask (all valid)
    sample_mask = torch.ones(batch_size).to("cuda")

    # Create reference policy logprobs
    # Make chosen responses have slightly higher logprobs than rejected
    reference_policy_logprobs = torch.zeros((batch_size, max_seq_len)).to("cuda")
    # Create next token logits
    next_token_logits = torch.zeros((batch_size, max_seq_len, vocab_size)).to("cuda")

    # Create batched data dictionary
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "reference_policy_logprobs": reference_policy_logprobs,
            "token_mask": token_mask,
            "sample_mask": sample_mask,
        }
    )

    # Compute no averaging loss
    loss_input, data = prepare_loss_input(next_token_logits, data, dpo_loss_fn_no_avg)
    _, metrics = dpo_loss_fn_no_avg(
        data=data,
        global_valid_seqs=torch.sum(sample_mask),
        global_valid_toks=torch.sum(sample_mask.unsqueeze(-1) * token_mask),
        **loss_input,
    )

    # Compute averaging loss
    loss_input, data = prepare_loss_input(next_token_logits, data, dpo_loss_fn_avg)
    _, metrics_avg = dpo_loss_fn_avg(
        data=data,
        global_valid_seqs=torch.sum(sample_mask),
        global_valid_toks=torch.sum(sample_mask.unsqueeze(-1) * token_mask),
        **loss_input,
    )

    # Compute expected losses
    num_unmasked_tokens = token_mask[:, 1:][::2].sum().item()
    logprobs = torch.nn.functional.log_softmax(next_token_logits[:, 1:], dim=-1)
    token_logprobs = logprobs.gather(
        dim=-1, index=input_ids[:, 1:].unsqueeze(-1)
    ).squeeze(-1)
    expected_per_token_sft_loss = -(token_logprobs[::2] * token_mask[:, 1:][::2])
    ## sum across tokens in an example, average across examples
    expected_sft_loss_no_avg = expected_per_token_sft_loss.sum(-1).mean()
    ## average across tokens in an example, then average across examples
    expected_sft_loss_avg = expected_per_token_sft_loss.sum() / num_unmasked_tokens

    assert torch.isclose(torch.tensor(metrics["sft_loss"]), expected_sft_loss_no_avg)
    assert torch.isclose(torch.tensor(metrics_avg["sft_loss"]), expected_sft_loss_avg)


def test_dpo_sft_matches_nll_loss():
    """Test that DPO SFT loss matches NLL loss when preference_loss_weight=0."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    # Setup test data
    vocab_size = 8
    batch_size = 2
    dpo_data = {
        "input_ids": torch.randint(0, vocab_size, (batch_size * 2, 5))
        .to(torch.int64)
        .to("cuda"),
        "token_mask": torch.tensor(
            [[0, 0, 1, 1, 0], [0, 0, 1, 1, 1], [0, 1, 1, 1, 1], [0, 1, 1, 1, 0]]
        ).to("cuda"),
        "sample_mask": torch.tensor([1, 1, 1, 1]).to("cuda"),
        "reference_policy_logprobs": torch.randn((4, 5)).to("cuda"),
    }

    ## when computing the sft loss in DPO, we only use the chosen samples
    sft_data = {
        "input_ids": dpo_data["input_ids"][::2],
        "token_mask": dpo_data["token_mask"][::2],
        "sample_mask": dpo_data["sample_mask"][::2],
    }

    # Create next token logits that will give non-zero loss
    ## * 2 for chosen/rejected
    next_token_logits = torch.randn((batch_size * 2, 5, vocab_size)).to("cuda")

    # Compute NLL loss
    nll_loss_fn = NLLLossFn()
    loss_input, sft_data = prepare_loss_input(
        next_token_logits[::2], sft_data, nll_loss_fn
    )
    nll_loss, _ = nll_loss_fn(
        data=sft_data,
        global_valid_seqs=None,
        global_valid_toks=torch.sum(
            sft_data["sample_mask"].unsqueeze(-1) * torch.sum(sft_data["token_mask"])
        ),
        **loss_input,
    )

    # Compute DPO loss with preference_loss_weight=0
    dpo_loss_fn = DPOLossFn(
        cfg=DPOLossConfig(
            reference_policy_kl_penalty=0.0,
            preference_loss_weight=0.0,  # Disable preference loss
            sft_loss_weight=1.0,  # Only use SFT loss
            preference_average_log_probs=False,
            sft_average_log_probs=False,
        )
    )
    loss_input, dpo_data = prepare_loss_input(next_token_logits, dpo_data, dpo_loss_fn)
    dpo_loss, _ = dpo_loss_fn(
        data=dpo_data,
        global_valid_seqs=torch.sum(dpo_data["sample_mask"]),
        global_valid_toks=torch.sum(
            dpo_data["sample_mask"].unsqueeze(-1) * dpo_data["token_mask"]
        ),
        **loss_input,
    )

    # Verify losses match
    ## since DPO SFT loss just sums across tokens in a batch and then averages over the batch,
    ## we need to re-normalize by multiplying by the batch size and dividing by the total number
    ## of unmasked chosen tokens
    scaled_dpo_loss = (
        dpo_loss
        * (torch.sum(sft_data["sample_mask"]))
        / torch.sum(
            sft_data["sample_mask"].unsqueeze(-1) * torch.sum(sft_data["token_mask"])
        )
    )
    torch.testing.assert_close(scaled_dpo_loss, nll_loss)


def _setup_clipped_pg_test_data(batch_size=1, seq_len=4, vocab_size=8, device="cuda"):
    """Sets up basic mock data structure. Tests should fill values."""
    input_ids = torch.randint(  # Input IDs only needed if original loss fn used
        0, vocab_size, (batch_size, seq_len), dtype=torch.int64, device=device
    )
    # Default mask: Mask first token [[0, 1, 1, 1]]
    token_mask = torch.ones((batch_size, seq_len), dtype=torch.int64, device=device)
    token_mask[:, 0] = 0
    # sample_mask needs shape [B]
    sample_mask = torch.ones(batch_size, dtype=torch.int64, device=device)

    # Simple default values, tests overwrite these
    advantages = torch.zeros((batch_size, seq_len), device=device)
    prev_logprobs = torch.zeros((batch_size, seq_len), device=device)
    reference_policy_logprobs = torch.zeros((batch_size, seq_len), device=device)
    generation_logprobs = torch.zeros((batch_size, seq_len), device=device)

    data = BatchedDataDict(
        {
            "input_ids": input_ids,  # Include for completeness
            "token_mask": token_mask,
            "sample_mask": sample_mask,
            "advantages": advantages,
            "prev_logprobs": prev_logprobs,
            "reference_policy_logprobs": reference_policy_logprobs,
            "generation_logprobs": generation_logprobs,
        }
    )
    # Return seq_len and vocab_size needed by tests
    return data, batch_size, seq_len, vocab_size


# Helper to create logits that yield specific target log probs after log_softmax
def _create_exact_logits(
    target_curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
):
    """Constructs logits such that log_softmax results in target_curr_lp_masked."""
    dummy_logits = torch.full(
        (batch_size, seq_len, vocab_size), -100.0, device=device
    )  # Start very low

    # Loss fn uses logits[:, :-1] and gathers based on next_tokens = input_ids[:, 1:]
    # We need to set logits for indices i=0..S-2 of the sliced logits tensor.
    # These correspond to target logprobs at indices 0..S-2 of target_curr_lp_masked.
    num_effective_pos = target_curr_lp_masked.shape[1]
    for batch_idx, i in itertools.product(range(batch_size), range(num_effective_pos)):
        logit_idx = i  # Index in the sliced logits tensor (dummy_logits[:, 0:S-1, :])
        data_idx = i + 1  # Index in the original input_ids to find the target token

        target_token_id = input_ids[batch_idx, data_idx].item()
        # Keep target_lp as a 0-dim tensor for torch ops
        target_lp = target_curr_lp_masked[batch_idx, i]

        # Handle target_lp = 0 case separately
        if torch.isclose(target_lp, torch.tensor(0.0, device=device)):
            dummy_logits[batch_idx, logit_idx, target_token_id] = (
                100.0  # Large positive logit
            )
        elif target_lp < 0:
            # Set target token logit to 0
            dummy_logits[batch_idx, logit_idx, target_token_id] = 0.0
            # Set one distractor token logit using the formula
            distractor_token_id = (target_token_id + 1) % vocab_size
            # Ensure distractor isn't same as target if vocab_size=1 (edge case)
            if distractor_token_id == target_token_id:
                distractor_token_id = (target_token_id + 2) % vocab_size
            distractor_logit = torch.log(torch.exp(-target_lp) - 1.0)
            dummy_logits[batch_idx, logit_idx, distractor_token_id] = distractor_logit
        else:  # target_lp > 0 is not supported by this method
            raise ValueError(
                "Target log probability must be negative or zero for this construction"
            )
    return dummy_logits


# Simplified PPO Clipping Test using original Loss
def test_clipped_pg_loss_ppo_clipping():
    """Tests PPO clipping calculations directly."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(reference_policy_kl_penalty=0.0)
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    # Use non-zero prev_lp to allow ratios > 1 with valid curr_lp <= 0
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    # Target Curr logprobs (masked pos 1, 2, 3) - design for clipping
    # Target ratios: 0.5 (<0.8), 1.0 (in [0.8, 1.2]), 1.5 (>1.2)
    # Curr = log(Ratio) + Prev
    curr_lp_masked = torch.tensor(
        [[-1.69315, -1.0, -0.59453]], device=device
    )  # approx log(0.5)-1, log(1)-1, log(1.5)-1

    # Fill full tensors (only need first dim for B=1)
    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked

    # --- Hand Calculation ---
    ratios = torch.exp(curr_lp_masked - prev_lp_masked)  # approx [0.5, 1.0, 1.5]
    assert torch.allclose(
        ratios, torch.tensor([[0.5, 1.0, 1.5]], device=device), rtol=1e-3
    )

    ratios_clamped = torch.clamp(
        ratios, 1.0 - cfg.ratio_clip_min, 1.0 + cfg.ratio_clip_max
    )  # [0.8, 1.0, 1.2]
    assert torch.allclose(
        ratios_clamped, torch.tensor([[0.8, 1.0, 1.2]], device=device), rtol=1e-3
    )

    loss1 = -adv_masked * ratios  # approx -[1*0.5, -1*1.0, 2*1.5] = [-0.5, 1.0, -3.0]
    assert torch.allclose(
        loss1, torch.tensor([[-0.5, 1.0, -3.0]], device=device), rtol=1e-3
    )

    loss2 = -adv_masked * ratios_clamped  # -[1*0.8, -1*1.0, 2*1.2] = [-0.8, 1.0, -2.4]
    assert torch.allclose(
        loss2, torch.tensor([[-0.8, 1.0, -2.4]], device=device), rtol=1e-3
    )

    max_loss = torch.maximum(loss1, loss2)  # approx [-0.5, 1.0, -2.4]
    assert torch.allclose(
        max_loss, torch.tensor([[-0.5, 1.0, -2.4]], device=device), rtol=1e-3
    )

    expected_loss = torch.mean(
        max_loss
    )  # approx (-0.5 + 1.0 - 2.4) / 3 = -1.9 / 3 = -0.6333
    assert torch.allclose(
        expected_loss, torch.tensor(-0.6333, device=device), rtol=1e-3
    )

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss)


# Simplified REINFORCE Test using original Loss
def test_clipped_pg_loss_reinforce_mode():
    """Tests REINFORCE mode calculations directly."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        disable_ppo_ratio=True,
        ratio_clip_min=0.0,
        ratio_clip_max=0.0,
    )
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    curr_lp_masked = torch.tensor([[-0.5, -1.0, -1.5]], device=device)

    data["advantages"][0, 1:] = adv_masked
    data["_test_curr_logprobs"] = curr_lp_masked
    data["prev_logprobs"][0, 1:] = torch.zeros_like(curr_lp_masked)

    # --- Hand Calculation ---
    expected_loss_per_token = -adv_masked * curr_lp_masked  # [0.5, -1.0, 3.0]
    assert torch.allclose(
        expected_loss_per_token,
        torch.tensor([[0.5, -1.0, 3.0]], device=device),
        rtol=1e-3,
    )

    expected_loss = torch.mean(expected_loss_per_token)  # 2.5 / 3 = 0.8333
    assert torch.allclose(expected_loss, torch.tensor(0.8333, device=device), rtol=1e-3)

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss)


@pytest.mark.parametrize("force_on_policy_ratio", [False, True])
@pytest.mark.parametrize("reference_policy_kl_penalty", [0.0, 0.01])
@pytest.mark.parametrize("metrics_level", ["full", "minimal"])
@pytest.mark.parametrize("normalization", ["sequence_mean", "global_token_mean"])
def test_clipped_pg_loss_sanitizes_masked_operands(
    force_on_policy_ratio, reference_policy_kl_penalty, metrics_level, normalization
):
    data, _, _, _ = _setup_clipped_pg_test_data(seq_len=5, device="cpu")
    data["advantages"][:, 1:] = 1.0
    data["prev_logprobs"][:, 1:] = torch.tensor([[0.0, -0.3, -float("inf"), -0.5]])
    data["generation_logprobs"][:, 1:] = torch.tensor([[0.0, -12.564064, -0.25, -0.5]])
    curr = torch.tensor([[0.0, -float("inf"), -0.25, -0.5]], requires_grad=True)
    data["token_mask"][0, 2] = 0
    if not force_on_policy_ratio:
        data["token_mask"][0, 3] = 0
    data["generation_logprobs"][0, 2] = -float("inf")
    data["reference_policy_logprobs"][0, 2] = float("nan")
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=reference_policy_kl_penalty,
            force_on_policy_ratio=force_on_policy_ratio,
            metrics_level=metrics_level,
            normalization=normalization,
        )
    )
    counts = dict(global_valid_seqs=torch.tensor(2), global_valid_toks=torch.tensor(4))
    loss, metrics = loss_fn(next_token_logprobs=curr, data=data, **counts)
    loss.backward()

    # Compare with finite placeholders using the same mask and global denominator.
    expected_data = data.copy()
    expected_data["token_mask"] = data["token_mask"].clone()
    mask = expected_data["token_mask"].bool()
    for field in (
        "prev_logprobs",
        "generation_logprobs",
        "reference_policy_logprobs",
    ):
        expected_data[field] = torch.where(mask, data[field], 0.0)
    expected_curr = torch.where(mask[:, 1:], curr.detach(), 0.0).requires_grad_()
    expected_loss, expected_metrics = loss_fn(
        next_token_logprobs=expected_curr, data=expected_data, **counts
    )
    expected_loss.backward()
    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(curr.grad, expected_curr.grad)
    assert torch.isfinite(loss)
    assert torch.isfinite(curr.grad).all()
    assert curr.grad[0, 1] == 0
    assert curr.grad[0, 0] != 0  # A finite zero logprob is still a valid token.
    if not force_on_policy_ratio:
        assert curr.grad[0, 2] == 0
    if reference_policy_kl_penalty == 0:
        num_valid_tokens = 3 if force_on_policy_ratio else 2
        expected_loss_value = (
            -num_valid_tokens / 4 if normalization == "global_token_mean" else -0.5
        )
        expected_gradient = (
            -0.25
            if normalization == "global_token_mean"
            else -1 / (2 * num_valid_tokens)
        )
        assert loss.item() == pytest.approx(expected_loss_value)
        assert curr.grad[0, 0].item() == pytest.approx(expected_gradient)
    if metrics_level == "full":
        assert metrics["gen_kl_error"] == pytest.approx(0.0)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics == pytest.approx(expected_metrics)


@pytest.mark.parametrize("metrics_level", ["full", "minimal"])
@pytest.mark.parametrize(
    "difference", [0.0, -torch.finfo(torch.float32).eps, float("nan")]
)
def test_clipped_pg_counts_valid_logprob_mismatches(
    metrics_level: str, difference: float
) -> None:
    data, _, _, _ = _setup_clipped_pg_test_data(batch_size=2, seq_len=5, device="cpu")
    data["prev_logprobs"].fill_(-1.0)
    data["generation_logprobs"].fill_(-1.0)
    data["generation_logprobs"][0, 1] += difference
    data["generation_logprobs"][0, 3] = float("nan")
    data["generation_logprobs"][1, :] = float("nan")
    data["token_mask"][0, 3:] = 0
    data["sample_mask"][1] = 0
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            metrics_level=metrics_level,
            use_importance_sampling_correction=False,
        )
    )

    _, metrics = loss_fn(
        next_token_logprobs=data["prev_logprobs"][:, 1:],
        data=data,
        global_valid_seqs=torch.tensor(1),
        global_valid_toks=torch.tensor(2),
    )

    assert metrics["gen_prev_logprob_mismatch_tokens"] == (difference != 0)
    assert (
        loss_fn.metric_normalizations["gen_prev_logprob_mismatch_tokens"]
        is MetricNormalizer.NONE
    )
    if difference != 0 and math.isfinite(difference) and metrics_level == "full":
        assert metrics["gen_kl_error"] == 0


@pytest.mark.parametrize("seq_logprob_error_in_loss", [False, True])
def test_clipped_pg_loss_tokenless_rows_are_not_survivors(seq_logprob_error_in_loss):
    data, _, _, _ = _setup_clipped_pg_test_data(seq_len=3, device="cpu")
    data["token_mask"][:, 1:] = 0
    curr = torch.full((1, 2), -float("inf"), requires_grad=True)
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            force_on_policy_ratio=True,
            seq_logprob_error_in_loss=seq_logprob_error_in_loss,
        ),
        seq_logprob_error_threshold=2.0 if seq_logprob_error_in_loss else None,
    )
    loss, metrics = loss_fn(
        next_token_logprobs=curr,
        data=data,
        global_valid_seqs=torch.tensor(1),
        global_valid_toks=torch.tensor(2),
    )
    loss.backward()
    assert loss.item() == 0.0
    torch.testing.assert_close(curr.grad, torch.zeros_like(curr))
    assert metrics["num_valid_samples"] == 0
    if seq_logprob_error_in_loss:
        assert metrics["seq_logprob_error_valid_tokens"] == 0
        assert metrics["seq_logprob_error_valid_seqs"] == 0


def _clipped_pg_diagnostics(
    ratios: torch.Tensor, mask: torch.Tensor
) -> dict[str, torch.Tensor]:
    logprobs = torch.zeros_like(ratios)
    return clipped_pg_diagnostic_metrics(
        curr_logprobs=logprobs,
        prev_logprobs=logprobs,
        generation_logprobs=logprobs,
        ratios=ratios,
        ratios_clamped=ratios.clamp(0.8, 1.2),
        mask=mask,
        global_valid_toks=torch.tensor(1.0),
        reference_policy_kl_type="k3",
    )


def test_clipped_pg_diagnostics_take_an_empty_microbatch() -> None:
    """A rank whose microbatch is only a failed rollout's empty placeholder row
    gets zero-size ratios; min/max must not raise on them."""
    empty = torch.zeros(1, 0)

    metrics = _clipped_pg_diagnostics(empty, empty)

    assert metrics["probs_ratio_min"].item() == float("inf")
    assert metrics["probs_ratio_max"].item() == float("-inf")
    assert metrics["probs_ratio_clamped_min"].item() == float("inf")
    assert metrics["probs_ratio_clamped_max"].item() == float("-inf")


def test_clipped_pg_diagnostics_min_max_follow_the_mask() -> None:
    ratios = torch.tensor([[0.5, 1.1, 3.0, 9.0]])
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0]])

    metrics = _clipped_pg_diagnostics(ratios, mask)

    assert metrics["probs_ratio_min"].item() == pytest.approx(0.5)
    assert metrics["probs_ratio_max"].item() == pytest.approx(3.0)
    assert metrics["probs_ratio_clamped_min"].item() == pytest.approx(0.8)
    assert metrics["probs_ratio_clamped_max"].item() == pytest.approx(1.2)

    # A fully masked microbatch yields the same sentinels as an empty one.
    masked_out = _clipped_pg_diagnostics(ratios, torch.zeros_like(mask))
    assert masked_out["probs_ratio_min"].item() == float("inf")
    assert masked_out["probs_ratio_max"].item() == float("-inf")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_clipped_pg_loss_top_p_support_mismatch_backward():
    data, _, _, _ = _setup_clipped_pg_test_data(seq_len=3, vocab_size=4, device="cuda")
    data["input_ids"][:] = torch.tensor([[0, 0, 3]], device="cuda")
    data["advantages"][:, 1:] = 1.0
    logits = torch.tensor(
        [[[2.0, 1.0, 0.0, -10.0]] * 3], device="cuda", requires_grad=True
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(reference_policy_kl_penalty=0.0, force_on_policy_ratio=True)
    )
    loss_input, data = prepare_loss_input(
        logits, data, loss_fn, sampling_params=TrainingSamplingParams(top_p=0.95)
    )
    assert torch.isneginf(loss_input["next_token_logprobs"][0, 1])
    assert not loss_input["policy_support_mask"][0, 1]
    assert data["token_mask"][0, 2] == 1
    loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.tensor(1, device="cuda"),
        global_valid_toks=torch.tensor(2, device="cuda"),
        **loss_input,
    )
    loss.backward()
    assert loss.item() == pytest.approx(-0.5)
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0].count_nonzero() > 0
    assert logits.grad[0, 1].count_nonzero() == 0


def test_clipped_pg_loss_force_on_policy_ratio():
    """Tests that force_on_policy_ratio forces ratios to 1.0 while keeping gradients."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0, force_on_policy_ratio=True
    )
    loss_fn = ClippedPGLossFn(cfg)

    # Use same logprob pattern as PPO clipping test to ensure
    # that without the flag, ratios would be [0.5, 1.0, 1.5]
    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    curr_lp_masked = torch.tensor(
        [[-1.69315, -1.0, -0.59453]], device=device
    )  # approx log(0.5)-1, log(1)-1, log(1.5)-1

    # Fill full tensors (only need first dim for B=1)
    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked

    # Hand-calculated expected loss when ratios are forced to 1.0
    ratios = torch.ones_like(adv_masked, device=device)
    loss_per_token = -adv_masked * ratios  # [-1.0, 1.0, -2.0]
    expected_loss = torch.mean(loss_per_token)  # (-1 + 1 - 2) / 3 = -0.6666...

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, metrics = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )

    # Loss should match the on-policy expectation
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-3, atol=1e-3)

    # Ratios and their metrics should all be exactly 1.0
    assert metrics["probs_ratio"] == 1.0
    assert metrics["probs_ratio_clamped"] == 1.0
    assert metrics["probs_ratio_min"] == 1.0
    assert metrics["probs_ratio_max"] == 1.0
    assert metrics["probs_ratio_clamped_min"] == 1.0
    assert metrics["probs_ratio_clamped_max"] == 1.0


def test_clipped_pg_loss_force_on_policy_ratio_ignores_prev_logprobs():
    """Tests that force_on_policy_ratio ignores prev_logprobs from data.

    When force_on_policy_ratio=True, the loss function should use
    curr_logprobs.detach() as prev_logprobs, so the actual prev_logprobs in
    data are irrelevant. This allows skipping the expensive prev_logprobs
    computation upstream.
    """
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        force_on_policy_ratio=True,
    )
    loss_fn = ClippedPGLossFn(cfg)

    curr_lp = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp, input_ids, batch_size, seq_len, vocab_size, device
    )

    # Run with correct prev_logprobs
    data_1, _, _, _ = _setup_clipped_pg_test_data(device=device)
    data_1["prev_logprobs"][0, 1:] = curr_lp
    loss_input_1, data_1 = prepare_loss_input(dummy_logits.clone(), data_1, loss_fn)
    loss_1, metrics_1 = loss_fn(
        data=data_1,
        global_valid_seqs=torch.sum(data_1["sample_mask"]),
        global_valid_toks=torch.sum(
            data_1["sample_mask"].unsqueeze(-1) * data_1["token_mask"]
        ),
        **loss_input_1,
    )

    # Run with wildly different prev_logprobs (should be ignored)
    data_2, _, _, _ = _setup_clipped_pg_test_data(device=device)
    data_2["prev_logprobs"][0, 1:] = torch.tensor([-10.0, -10.0, -10.0], device=device)
    loss_input_2, data_2 = prepare_loss_input(dummy_logits.clone(), data_2, loss_fn)
    loss_2, metrics_2 = loss_fn(
        data=data_2,
        global_valid_seqs=torch.sum(data_2["sample_mask"]),
        global_valid_toks=torch.sum(
            data_2["sample_mask"].unsqueeze(-1) * data_2["token_mask"]
        ),
        **loss_input_2,
    )

    # Both should produce identical loss and ratios since prev_logprobs is ignored
    torch.testing.assert_close(loss_1, loss_2)
    assert metrics_1["probs_ratio"] == metrics_2["probs_ratio"] == 1.0


@pytest.mark.parametrize(
    "setting", ["reference_policy_kl_type", "truncated_importance_sampling_type"]
)
def test_clipped_pg_loss_config_rejects_unknown_types(setting):
    """An unknown KL or truncated-IS type fails when the config is built."""
    with pytest.raises(ValidationError, match="literal_error"):
        ClippedPGLossConfig(**{setting: "unknown"})


@pytest.mark.parametrize(
    "incompatible_config",
    [
        {"disable_ppo_ratio": True},
        {"force_on_policy_ratio": True},
        {"ratio_clip_c": 3.0},
        {"sequence_level_importance_ratios": True, "normalization": "sequence_mean"},
    ],
)
def test_clipped_pg_loss_rejects_incompatible_cispo(incompatible_config):
    """CISPO must reject configs that conflict with its semantics.

    - disable_ppo_ratio removes the pi_theta / pi_theta_old ratio that CISPO
      uses as the importance weight, so they are mutually exclusive.
    - force_on_policy_ratio requires TIS correction, which this config omits.
    - sequence_level_importance_ratios changes the token-level IS weights that
      CISPO is defined over.
    - ratio_clip_c (dual clipping) runs after the CISPO loss assembly inside
      ClippedPGLossFn and would silently overwrite it.
    """
    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_cispo=True,
        **incompatible_config,
    )
    with pytest.raises(ValueError, match="cispo"):
        check_common(
            MasterConfig.model_construct(grpo=GRPOConfig(), loss_fn=cfg),
            entrypoint=EntryPoint.GRPO,
        )


@pytest.mark.parametrize(
    ("ratio_clip_min", "ratio_clip_max"),
    [
        pytest.param(0.5, 1.0, id="matching-tis-bounds"),
        pytest.param(0.2, 0.2, id="independent-tis-bounds"),
    ],
)
def test_clipped_pg_loss_single_forward_cispo(
    ratio_clip_min: float, ratio_clip_max: float
) -> None:
    data, _, _, _ = _setup_clipped_pg_test_data(device="cpu")
    del data["prev_logprobs"]
    curr = torch.tensor([[-3.0, -2.0, -1.0]], requires_grad=True)
    data["advantages"][0, 1:] = torch.tensor([1.0, -2.0, 3.0])
    data["generation_logprobs"][:, 1:] = curr.detach() - torch.log(
        torch.tensor([[0.1, 1.0, 10.0]])
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            use_cispo=True,
            force_on_policy_ratio=True,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="tis",
            truncated_importance_sampling_ratio_min=0.5,
            truncated_importance_sampling_ratio=2.0,
            ratio_clip_min=ratio_clip_min,
            ratio_clip_max=ratio_clip_max,
            reference_policy_kl_penalty=0.0,
        )
    )
    loss, _ = loss_fn(
        next_token_logprobs=curr,
        data=data,
        global_valid_seqs=torch.tensor(1),
        global_valid_toks=torch.tensor(3),
    )
    # Weights [0.5, 1, 2] give losses [1.5, -4, 6] and gradients [-0.5, 2, -6].
    torch.testing.assert_close(loss, torch.tensor(7.0 / 6.0))
    loss.backward()
    torch.testing.assert_close(curr.grad, torch.tensor([[-1.0 / 6.0, 2.0 / 3.0, -2.0]]))


def test_clipped_pg_loss_cispo():
    """Tests CISPO (Clipped IS-weight Policy Optimization) path in ClippedPGLossFn.

    Uses the same data pattern as test_clipped_pg_loss_ppo_clipping: ratios are
    [0.5, 1.0, 1.5] and clamp to [0.8, 1.0, 1.2]. CISPO formula:

        L = -advantages * clip(ratio, 1-eps, 1+eps).detach() * curr_logprobs

    The IS weight is clipped and stop-gradiented; gradients flow only through
    curr_logprobs.
    """
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(reference_policy_kl_penalty=0.0, use_cispo=True)
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    # Target ratios: 0.5, 1.0, 1.5 -> after clip(0.2, 0.2): 0.8, 1.0, 1.2
    curr_lp_masked = torch.tensor(
        [[-1.69315, -1.0, -0.59453]], device=device
    )  # approx log(0.5)-1, log(1)-1, log(1.5)-1

    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked

    # --- Hand calculation: CISPO loss = -A * clip(r, 1-ε, 1+ε) * curr_lp (ratio stop-grad) ---
    ratios = torch.exp(curr_lp_masked - prev_lp_masked)  # [0.5, 1.0, 1.5]
    ratios_clamped = torch.clamp(
        ratios, 1.0 - cfg.ratio_clip_min, 1.0 + cfg.ratio_clip_max
    )  # [0.8, 1.0, 1.2]
    cispo_loss_per_token = -adv_masked * ratios_clamped * curr_lp_masked
    expected_loss = torch.mean(cispo_loss_per_token)

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-3, atol=1e-3)


def test_clipped_pg_loss_cispo_with_importance_sampling_correction():
    """Tests CISPO with the off-policy IS correction used by the shipped recipe.

    CISPO builds clip_loss = -A * clip(ratio).detach() * curr_lp. When
    use_importance_sampling_correction=True, the shared GRPO loss path also
    multiplies it token-wise by the actor-vs-generation IS weight
    exp(prev_lp - generation_lp).
    """
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_cispo=True,
        use_importance_sampling_correction=True,
    )
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    curr_lp_masked = torch.tensor([[-1.69315, -1.0, -0.59453]], device=device)
    gen_lp_masked = torch.tensor([[-0.5, -1.5, -0.8]], device=device)

    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked
    data["generation_logprobs"][0, 1:] = gen_lp_masked

    ratios = torch.exp(curr_lp_masked - prev_lp_masked)
    ratios_clamped = torch.clamp(
        ratios, 1.0 - cfg.ratio_clip_min, 1.0 + cfg.ratio_clip_max
    )
    cispo_loss_per_token = -adv_masked * ratios_clamped * curr_lp_masked
    importance_weights = torch.exp(prev_lp_masked - gen_lp_masked)
    expected_loss = torch.mean(importance_weights * cispo_loss_per_token)

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("kl_type", ["k1", "k2", "k3"])
def test_calculate_kl(kl_type):
    """Tests KL calculations."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    logprobs = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    logprobs_reference = torch.tensor([[-0.0, -15.0, -30.0]], device=device)

    # test un-clamped KL
    expected_kl = {
        "k1": torch.tensor([[-1.0, 14.0, 29.0]], device=device),
        "k2": torch.tensor([[0.5, 98.0, 420.5]], device=device),
        "k3": torch.tensor([[0.7183, 13.0, 28.0]], device=device),
    }
    kl = calculate_kl(
        logprobs=logprobs,
        logprobs_reference=logprobs_reference,
        kl_type=kl_type,
        input_clamp_value=None,
        output_clamp_value=None,
    )
    assert torch.allclose(kl, expected_kl[kl_type], rtol=1e-3)

    # test clamped KL
    expected_kl_clamped = {
        "k1": torch.tensor([[-1.0, 10.0, 10.0]], device=device),
        "k2": torch.tensor([[0.5, 10.0, 10.0]], device=device),
        "k3": torch.tensor([[0.7183, 10.0, 10.0]], device=device),
    }
    kl_clamped = calculate_kl(
        logprobs=logprobs,
        logprobs_reference=logprobs_reference,
        kl_type=kl_type,
        input_clamp_value=20.0,
        output_clamp_value=10.0,
    )
    assert torch.allclose(kl_clamped, expected_kl_clamped[kl_type], rtol=1e-3)


def test_calculate_kl_detaches_importance_sampling_when_input_clamped():
    """Input-clamped KL terms should not keep score-function gradients alive."""
    logprobs = torch.tensor([[-3.0, -1.0]], requires_grad=True)
    logprobs_reference = torch.zeros_like(logprobs)
    importance_sampling_weights = torch.exp(logprobs - logprobs.detach())

    kl = calculate_kl(
        logprobs=logprobs,
        logprobs_reference=logprobs_reference,
        kl_type="k3",
        input_clamp_value=2.0,
        output_clamp_value=None,
        importance_sampling_weights=importance_sampling_weights,
    )

    expected_kl = torch.tensor([[4.389056, 0.7182818]])
    torch.testing.assert_close(kl.detach(), expected_kl)

    kl.sum().backward()

    torch.testing.assert_close(
        logprobs.grad,
        torch.tensor([[0.0, -1.0]]),
        atol=1e-6,
        rtol=1e-6,
    )


def test_calculate_kl_output_clamp_includes_importance_sampling_weight():
    """Output clamping should apply after IS weighting and block IS gradients."""
    logprobs = torch.tensor([[-1.0]], requires_grad=True)
    logprobs_reference = torch.zeros_like(logprobs)
    importance_sampling_weights = 100.0 * torch.exp(logprobs - logprobs.detach())

    kl = calculate_kl(
        logprobs=logprobs,
        logprobs_reference=logprobs_reference,
        kl_type="k3",
        input_clamp_value=None,
        output_clamp_value=1.0,
        importance_sampling_weights=importance_sampling_weights,
    )

    torch.testing.assert_close(kl.detach(), torch.tensor([[1.0]]))

    kl.sum().backward()

    torch.testing.assert_close(
        logprobs.grad,
        torch.zeros_like(logprobs),
        atol=1e-6,
        rtol=1e-6,
    )


# Simplified KL Penalty Test using original Loss
@pytest.mark.parametrize(
    "top_k, kept_positions, expected_token_mask, expected_loss_value",
    [
        # No filtering: every position contributes to the KL mean.
        (None, [0, 1, 2], [[0, 1, 1, 1]], 0.0362),
        # top_k=1 keeps only the argmax token
        # _create_exact_logits puts the target at logit 0 and one distractor at log(exp(-lp) - 1),
        # so the target is the argmax only where lp > log(0.5): position 0 (lp=0) survives,
        # positions 1 and 2 become -inf for the actor; unfiltered KL keeps all positions.
        (1, [0, 1, 2], [[0, 1, 1, 1]], 0.0362),
    ],
)
def test_clipped_pg_loss_kl_penalty(
    top_k, kept_positions, expected_token_mask, expected_loss_value
):
    """Tests KL penalty calculations directly, with and without top-k filtering."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    # --- Test Setup ---
    cfg = ClippedPGLossConfig(reference_policy_kl_penalty=0.1)
    loss_fn = ClippedPGLossFn(cfg)
    sampling_params = TrainingSamplingParams(top_k=top_k)

    adv_masked = torch.tensor([[0.0, 0.0, 0.0]], device=device)
    curr_lp_masked = torch.tensor([[0.0, -1.0, -2.0]], device=device)
    ref_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    prev_lp_masked = torch.tensor([[0.0, 0.0, 0.0]], device=device)

    data["advantages"][0, 1:] = adv_masked
    data["reference_policy_logprobs"][0, 1:] = ref_lp_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked
    data["_test_curr_logprobs"] = curr_lp_masked

    # --- Hand Calculation ---
    # Actor loss is 0. Total loss = kl_beta * mean(kl_term over the kept positions)
    # kl_term = exp(ref - curr) - (ref - curr) - 1
    r = ref_lp_masked - curr_lp_masked  # [-1.0, 0.0, 1.0]
    assert torch.allclose(r, torch.tensor([[-1.0, 0.0, 1.0]], device=device), rtol=1e-3)

    kl_term_per_token = torch.exp(r) - r - 1  # [0.368, 0.0, 0.718]
    assert torch.allclose(
        kl_term_per_token, torch.tensor([[0.368, 0.0, 0.718]], device=device), rtol=1e-3
    )

    # Unfiltered reference KL uses all positions regardless of actor support.
    expected_kl_mean = torch.mean(kl_term_per_token[0, kept_positions])
    expected_loss = cfg.reference_policy_kl_penalty * expected_kl_mean
    assert torch.allclose(
        expected_loss, torch.tensor(expected_loss_value, device=device), rtol=1e-3
    )

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(
        dummy_logits, data, loss_fn, sampling_params=sampling_params
    )
    # Actor support filtering does not narrow the shared reference-KL mask.
    assert torch.equal(
        data["token_mask"], torch.tensor(expected_token_mask, device=device)
    )

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss)


@pytest.mark.parametrize("use_on_policy_kl_approximation", [False, True])
def test_clipped_pg_loss_kl_gradient_includes_sampling_term(
    use_on_policy_kl_approximation,
):
    """Tests that KL gradients include the sampled-policy score term."""
    curr_logprobs = torch.tensor([[-1.2, -0.7]])
    prev_logprobs = torch.tensor([[-1.0, -0.8]])
    generation_logprobs = torch.tensor([[-1.5, -0.4]])
    reference_policy_logprobs = torch.tensor([[-0.9, -1.1]])
    advantages = torch.tensor([[0.4, -0.2]])
    beta = 0.3

    def loss_gradient(reference_policy_kl_penalty):
        next_token_logprobs = curr_logprobs.clone().requires_grad_(True)
        data = BatchedDataDict(
            {
                "input_ids": torch.zeros((1, 3), dtype=torch.int64),
                "token_mask": torch.tensor([[0, 1, 1]]),
                "sample_mask": torch.tensor([1]),
                "advantages": torch.cat([torch.zeros((1, 1)), advantages], dim=-1),
                "prev_logprobs": torch.cat(
                    [torch.zeros((1, 1)), prev_logprobs], dim=-1
                ),
                "generation_logprobs": torch.cat(
                    [torch.zeros((1, 1)), generation_logprobs], dim=-1
                ),
                "reference_policy_logprobs": torch.cat(
                    [torch.zeros((1, 1)), reference_policy_logprobs], dim=-1
                ),
            }
        )
        cfg = ClippedPGLossConfig(
            reference_policy_kl_penalty=reference_policy_kl_penalty,
            use_on_policy_kl_approximation=use_on_policy_kl_approximation,
        )
        loss_fn = ClippedPGLossFn(cfg)
        loss, _ = loss_fn(
            next_token_logprobs=next_token_logprobs,
            data=data,
            global_valid_seqs=torch.sum(data["sample_mask"]),
            global_valid_toks=torch.sum(
                data["sample_mask"].unsqueeze(-1) * data["token_mask"]
            ),
        )
        loss.backward()
        return next_token_logprobs.grad

    actual_kl_gradient = loss_gradient(beta) - loss_gradient(0.0)
    log_ratio = reference_policy_logprobs - curr_logprobs
    kl = torch.exp(log_ratio) - 1 - log_ratio
    kl_gradient = 1 - torch.exp(log_ratio)
    if use_on_policy_kl_approximation:
        kl_weight = torch.exp(curr_logprobs - generation_logprobs)
    else:
        kl_weight = torch.ones_like(curr_logprobs)
    expected_kl_gradient = beta * kl_weight * (kl + kl_gradient) / curr_logprobs.numel()

    torch.testing.assert_close(actual_kl_gradient, expected_kl_gradient)


# Masking tests - Should work with original Loss Fn if needed, but less critical
def test_clipped_pg_loss_masking():
    """Tests the effect of token_mask and sample_mask."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    batch_size = 2
    seq_len = 4
    device = "cuda"
    # Use original loss function for masking tests, as it involves interactions
    # that the Testable class might obscure slightly.
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(
        batch_size=batch_size, seq_len=seq_len, device=device
    )
    # Need some realistic-ish logits and logprobs for masking test
    dummy_logits = torch.randn(batch_size, seq_len, vocab_size, device=device)

    # Ensure logprobs used by the loss fn make sense relative to advantages
    data["prev_logprobs"] = torch.randn_like(data["prev_logprobs"]) * 0.1
    data["reference_policy_logprobs"] = (
        torch.randn_like(data["reference_policy_logprobs"]) * 0.1
    )
    # Make advantages non-zero
    data["advantages"] = torch.randn_like(data["advantages"]) + 1.0

    cfg = ClippedPGLossConfig(reference_policy_kl_penalty=0.1)
    loss_fn = ClippedPGLossFn(cfg)  # Use original loss fn
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    # --- Test 1: Token Mask ---
    # Default mask: [[0, 1, 1, 1], [0, 1, 1, 1]] -> 3 tokens per sample
    loss_default, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )

    # Modify token_mask for batch item 0 to mask one more token (pos 1)
    data_mod_token = data.copy()
    data_mod_token["token_mask"] = data["token_mask"].clone()
    data_mod_token["token_mask"][0, 1] = (
        0  # New mask: [[0, 0, 1, 1], [0, 1, 1, 1]] -> 2 tokens sample 0, 3 tokens sample 1
    )

    loss_token_masked, _ = loss_fn(
        data=data_mod_token,
        global_valid_seqs=torch.sum(data_mod_token["sample_mask"]),
        global_valid_toks=torch.sum(
            data_mod_token["sample_mask"].unsqueeze(-1) * data_mod_token["token_mask"]
        ),
        **loss_input,
    )
    # Loss should change if a potentially contributing token is masked
    assert not torch.isclose(loss_default, loss_token_masked, atol=1e-4), (
        "Token mask did not change loss as expected"
    )

    # --- Test 2: Sample Mask ---
    data_mod_sample = data.copy()
    data_mod_sample["sample_mask"] = torch.tensor(
        [1, 0], dtype=torch.int64, device=device
    )  # Ignore item 1

    loss_sample_masked, _ = loss_fn(
        data=data_mod_sample,
        global_valid_seqs=torch.sum(data_mod_sample["sample_mask"]),
        global_valid_toks=torch.sum(
            data_mod_sample["sample_mask"].unsqueeze(-1) * data_mod_sample["token_mask"]
        ),
        **loss_input,
    )

    # Manually create data dict for only batch 0
    data_only_b0_dict = {}
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            if key == "sample_mask":
                data_only_b0_dict[key] = value[0:1]
            else:
                data_only_b0_dict[key] = value[0:1]
        else:
            data_only_b0_dict[key] = value
    data_only_b0 = BatchedDataDict(data_only_b0_dict)

    logits_only_b0 = dummy_logits[0:1]
    loss_input, data_only_b0 = prepare_loss_input(logits_only_b0, data_only_b0, loss_fn)
    loss_only_b0, _ = loss_fn(
        data=data_only_b0,
        global_valid_seqs=torch.sum(data_only_b0["sample_mask"]),
        global_valid_toks=torch.sum(
            data_only_b0["sample_mask"].unsqueeze(-1) * data_only_b0["token_mask"]
        ),
        **loss_input,
    )

    torch.testing.assert_close(loss_sample_masked, loss_only_b0)


def test_clipped_pg_loss_zero_mask():
    """Tests the case where the combined mask sum is zero."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)
    # Need dummy logits
    dummy_logits = torch.randn(1, seq_len, vocab_size, device=device)

    cfg = ClippedPGLossConfig(reference_policy_kl_penalty=0.1)
    loss_fn = ClippedPGLossFn(cfg)  # Use original loss fn
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    # Set token mask to all zeros
    data["token_mask"] = torch.zeros_like(data["token_mask"])

    loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )

    # Loss should be exactly zero
    torch.testing.assert_close(loss, torch.tensor(0.0, device=device))


def test_clipped_pg_loss_on_policy_kl_importance_sampling():
    """Tests PPO loss with KL penalty and importance sampling enabled."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_on_policy_kl_approximation=True,
        use_importance_sampling_correction=True,
    )
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    curr_lp_masked = torch.tensor(
        [[-1.69315, -1.0, -0.59453]], device=device
    )  # approx log(0.5)-1, log(1)-1, log(1.5)-1

    ref_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)

    # For Importance Sampling
    gen_lp_masked = torch.tensor([[-0.5, -1.5, -0.8]], device=device)

    # Fill full tensors
    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked
    data["generation_logprobs"][0, 1:] = gen_lp_masked
    data["reference_policy_logprobs"][0, 1:] = ref_lp_masked

    # --- Hand Calculation ---
    # Actor Loss Calculation
    actor_importance_weights = torch.exp(
        prev_lp_masked - gen_lp_masked
    )  # exp([-1 - (-0.5), -1 - (-1.5), -1 - (-0.8)]) = [0.6065, 1.6487, 0.8187]
    assert torch.allclose(
        actor_importance_weights,
        torch.tensor([[0.6065, 1.6487, 0.8187]], device=device),
        rtol=1e-3,
    )

    ratios = torch.exp(curr_lp_masked - prev_lp_masked)  # [0.5, 1.0, 1.5]
    assert torch.allclose(
        ratios, torch.tensor([[0.5, 1.0, 1.5]], device=device), rtol=1e-3
    )

    ratios_clamped = torch.clamp(
        ratios, 1.0 - cfg.ratio_clip_min, 1.0 + cfg.ratio_clip_max
    )  # [0.8, 1.0, 1.2]
    assert torch.allclose(
        ratios_clamped, torch.tensor([[0.8, 1.0, 1.2]], device=device), rtol=1e-3
    )

    loss1 = -adv_masked * ratios  # [-0.5, 1.0, -3.0]
    assert torch.allclose(
        loss1, torch.tensor([[-0.5, 1.0, -3.0]], device=device), rtol=1e-3
    )

    loss2 = -adv_masked * ratios_clamped  # [-0.8, 1.0, -2.4]
    assert torch.allclose(
        loss2, torch.tensor([[-0.8, 1.0, -2.4]], device=device), rtol=1e-3
    )

    max_loss = torch.maximum(loss1, loss2)  # [-0.5, 1.0, -2.4]
    assert torch.allclose(
        max_loss, torch.tensor([[-0.5, 1.0, -2.4]], device=device), rtol=1e-3
    )

    importance_weighted_max_loss = (
        actor_importance_weights * max_loss
    )  # [0.6065*(-0.5), 1.6487*1.0, 0.8187*(-2.4)] = [-0.30325, 1.6487, -1.96488]
    assert torch.allclose(
        importance_weighted_max_loss,
        torch.tensor([[-0.30325, 1.6487, -1.96488]], device=device),
        rtol=1e-3,
    )

    expected_actor_loss = torch.mean(importance_weighted_max_loss)  # -0.2065
    assert torch.allclose(
        expected_actor_loss, torch.tensor(-0.2065, device=device), rtol=1e-3
    )

    # KL Loss Calculation
    kl_importance_weights = torch.exp(
        curr_lp_masked - gen_lp_masked
    )  # exp([-1.69315 - (-0.5), -1 - (-1.5), -0.59453 - (-0.8)]) = [0.3033, 1.6487, 1.2281]
    assert torch.allclose(
        kl_importance_weights,
        torch.tensor([[0.3033, 1.6487, 1.2281]], device=device),
        rtol=1e-3,
    )

    r = (
        ref_lp_masked - curr_lp_masked
    )  # [-1.0 - (-1.69315), -1.0 - (-1.0), -1.0 - (-0.59453)] = [0.69315, 0.0, -0.40547]
    assert torch.allclose(
        r, torch.tensor([[0.69315, 0.0, -0.40547]], device=device), rtol=1e-3
    )

    kl_term_per_token = (
        torch.exp(r) - r - 1
    )  # [exp(0.69315)-0.69315-1, exp(0)-0-1, exp(-0.40547)-(-0.40547)-1] = [0.3069, 0.0, 0.0721]
    assert torch.allclose(
        kl_term_per_token,
        torch.tensor([[0.3069, 0.0, 0.0721]], device=device),
        rtol=1e-3,
    )
    # Apply importance weights to KL loss
    # kl_term = importance_weights * kl_beta * kl_indiv
    importance_weighted_kl_term_per_token = (
        kl_importance_weights * kl_term_per_token
    )  # [0.3033*0.3069, 1.6487*0.0, 1.2281*0.0721] = [0.09308, 0.0, 0.08855]
    assert torch.allclose(
        importance_weighted_kl_term_per_token,
        torch.tensor([[0.09308, 0.0, 0.08855]], device=device),
        rtol=1e-3,
    )

    expected_kl_mean = torch.mean(
        importance_weighted_kl_term_per_token
    )  # mean([0.09308, 0.0, 0.08855]) = 0.060543
    expected_kl_loss = (
        cfg.reference_policy_kl_penalty * expected_kl_mean
    )  # 0.1 * 0.060543 = 0.0060543

    expected_total_loss = (
        expected_actor_loss + expected_kl_loss
    )  # -0.2065 + 0.0060543 = -0.2004457

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_total_loss, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("sequence_level_importance_ratios", [True, False])
def test_clipped_pg_loss_on_policy_truncated_importance_sampling(
    sequence_level_importance_ratios,
):
    """Tests PPO loss with truncated importance sampling enabled."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_ratio=0.8,
        truncated_importance_sampling_type="tis",
    )
    if sequence_level_importance_ratios:
        cfg.sequence_level_importance_ratios = True
        cfg.normalization = "sequence_mean"
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    # approx log(0.5)-1, log(1)-1, log(1.5)-1
    curr_lp_masked = torch.tensor([[-1.69315, -1.0, -0.59453]], device=device)
    ref_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    # for importance sampling
    gen_lp_masked = torch.tensor([[-0.5, -1.5, -0.8]], device=device)

    # Fill full tensors
    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked
    data["generation_logprobs"][0, 1:] = gen_lp_masked
    data["reference_policy_logprobs"][0, 1:] = ref_lp_masked

    # --- Hand Calculation ---

    # sequence-level: [[0.9086, 0.9086, 0.9086]]
    # token-level: [[0.5, 1.0, 1.5]]
    if sequence_level_importance_ratios:
        log_ratios = curr_lp_masked - prev_lp_masked
        seq_log_ratios_mean = torch.mean(log_ratios, dim=-1).unsqueeze(-1)
        ratios = seq_log_ratios_mean.exp().repeat(1, adv_masked.shape[1])
    else:
        ratios = torch.exp(curr_lp_masked - prev_lp_masked)

    # sequence-level: [[0.9086, 0.9086, 0.9086]]
    # token-level: [[0.8, 1.0, 1.2]]
    clip_min = cfg.ratio_clip_min
    clip_max = cfg.ratio_clip_max
    ratios_clamped = torch.clamp(ratios, 1.0 - clip_min, 1.0 + clip_max)

    # sequence-level: [[-0.9086, 0.9086, -1.8171]]
    # token-level: [[-0.5, 1.0, -3.0]]
    loss1 = -adv_masked * ratios

    # sequence-level: [[-0.9086, 0.9086, -1.8171]]
    # token-level: [[-0.8, 1.0, -2.4]]
    loss2 = -adv_masked * ratios_clamped

    # sequence-level: [[-0.9086, 0.9086, -1.8171]]
    # token-level: [[-0.5, 1.0, -2.4]]
    max_loss = torch.maximum(loss1, loss2)
    if sequence_level_importance_ratios:
        assert torch.allclose(
            max_loss,
            torch.tensor([[-0.9086, 0.9086, -1.8171]], device=device),
            rtol=1e-3,
        )
    else:
        assert torch.allclose(
            max_loss,
            torch.tensor([[-0.5, 1.0, -2.4]], device=device),
            rtol=1e-3,
        )

    # sequence-level: [[0.8187]]
    # token-level: [[0.6065, 1.6487, 0.8187]]
    if sequence_level_importance_ratios:
        actor_importance_weights = torch.exp(
            (prev_lp_masked - gen_lp_masked).sum(dim=-1).unsqueeze(-1)
        )
    else:
        actor_importance_weights = torch.exp(prev_lp_masked - gen_lp_masked)

    # sequence-level: [[0.8000]]
    # token-level: [[0.6065, 0.8000, 0.8000]]
    truncated_actor_importance_weights = torch.clamp(
        actor_importance_weights, max=cfg.truncated_importance_sampling_ratio
    )

    # sequence-level: [[-0.7268, 0.7268, -1.4537]]
    # token-level: [[-0.3033, 0.8000, -1.9200]]
    importance_weighted_max_loss = truncated_actor_importance_weights * max_loss
    if sequence_level_importance_ratios:
        assert torch.allclose(
            importance_weighted_max_loss,
            torch.tensor([[-0.7268, 0.7268, -1.4537]], device=device),
            rtol=1e-3,
        )
    else:
        assert torch.allclose(
            importance_weighted_max_loss,
            torch.tensor([[-0.3033, 0.8000, -1.9200]], device=device),
            rtol=1e-3,
        )

    # sequence-level: -0.4846
    # token-level: -0.4744
    expected_loss = torch.mean(importance_weighted_max_loss)
    if sequence_level_importance_ratios:
        assert torch.allclose(
            expected_loss, torch.tensor(-0.4846, device=device), rtol=1e-3
        )
    else:
        assert torch.allclose(
            expected_loss, torch.tensor(-0.4744, device=device), rtol=1e-3
        )

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss, atol=1e-4, rtol=1e-3)


def test_clipped_pg_loss_icepop_importance_sampling():
    """Tests ClippedPGLossFn with ICE-POP truncated importance sampling.

    Uses reference bounds min=0.5, max=5.
    """
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="icepop",
        truncated_importance_sampling_ratio=5.0,  # max (ref)
        truncated_importance_sampling_ratio_min=0.5,  # min (ref)
    )
    loss_fn = ClippedPGLossFn(cfg)

    # On-policy (curr = prev) → ratios = 1, clip_loss = -adv
    prev_lp = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    # Token 1 has very stale gen logprob → IS weight > 5 → filtered by ICE-POP
    gen_lp = torch.tensor([[-0.5, -3.5, -0.8]], device=device)
    adv = torch.tensor([[1.0, -1.0, 2.0]], device=device)

    data["advantages"][0, 1:] = adv
    data["prev_logprobs"][0, 1:] = prev_lp
    data["generation_logprobs"][0, 1:] = gen_lp

    # IS weights = exp(prev-gen) = exp([-0.5, 2.5, -0.2]) ≈ [0.6065, 12.182, 0.8187]
    # ICE-POP [0.5, 5]: keep=[T, F, T] (12.182 > 5 → zeroed)
    iw = torch.exp(prev_lp - gen_lp)
    filtered_iw = torch.where((iw >= 0.5) & (iw <= 5.0), iw, torch.zeros_like(iw))
    expected_loss = torch.mean(filtered_iw * (-adv))

    dummy_logits = _create_exact_logits(
        prev_lp, data["input_ids"], batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)
    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize(
    ("trainer_lp", "rollout_lp", "gate_min", "actor_min", "expected_weight"),
    [
        (math.log(0.1), math.log(0.001), 0.5, 0.0, 0.0),  # 100 > 5
        (math.log(0.1), math.log(0.5), 0.5, 1.0, 0.0),  # 0.2 < 0.5
        (math.log(0.4), math.log(0.1), 0.5, 1.0, 2.0),  # retained, capped
        (math.log(0.4), math.log(0.5), 0.5, 1.0, 1.0),  # retained, floored
        (-1.0, math.nan, 0.0, 1.0, 0.0),
        (-1.0, -math.inf, 0.0, 1.0, 0.0),
        (-1000.0, -1.0, 0.5, 1.0, 0.0),  # underflow to zero, rejected
        (-1000.0, -1.0, 0.0, 1.0, 1.0),  # finite zero, retained
    ],
)
def test_icepop_gates_raw_ratio_before_actor_bounds(
    trainer_lp: float,
    rollout_lp: float,
    gate_min: float,
    actor_min: float,
    expected_weight: float,
) -> None:
    data, _, _, _ = _setup_clipped_pg_test_data(seq_len=2, device="cpu")
    data["advantages"][0, 1] = 1.0
    data["generation_logprobs"][0, 1] = rollout_lp
    curr_lp = torch.tensor([[trainer_lp]], requires_grad=True)
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            force_on_policy_ratio=True,
            truncated_importance_sampling_type="icepop",
            truncated_importance_sampling_ratio_min=gate_min,
            truncated_importance_sampling_ratio=5.0,
            actor_importance_sampling_ratio_min=actor_min,
            actor_importance_sampling_ratio_max=2.0,
        )
    )

    loss, metrics = loss_fn(
        next_token_logprobs=curr_lp,
        data=data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(1.0),
    )
    loss.backward()

    assert metrics["is_oob_ratio"] == float(expected_weight == 0.0)
    assert metrics["sampling_importance_ratio"] == pytest.approx(expected_weight)
    torch.testing.assert_close(curr_lp.grad, torch.tensor([[-expected_weight]]))


@pytest.mark.parametrize("actor_max,expected_oob", [(None, 1.0 / 3.0), (1.5, 0.0)])
def test_clipped_pg_loss_reports_is_oob_ratio_tis(
    actor_max: float | None, expected_oob: float
) -> None:
    device = "cpu"
    data, _, seq_len, _ = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        actor_importance_sampling_ratio_max=actor_max,
        truncated_importance_sampling_type="tis",
        truncated_importance_sampling_ratio=2.0,
    )
    loss_fn = ClippedPGLossFn(cfg)

    data["advantages"][0, 1:] = torch.tensor([1.0, 1.0, 1.0])
    data["prev_logprobs"][0, 1:] = torch.log(torch.tensor([1.0, 3.0, 0.5]))
    data["generation_logprobs"][0, 1:] = torch.zeros(3)
    next_token_logprobs = torch.zeros((1, seq_len - 1))

    _, metrics = loss_fn(
        next_token_logprobs=next_token_logprobs,
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
    )

    # TIS counts after the actor cap: the raw ratio of 3 may already be 1.5.
    assert metrics["is_oob_ratio"] == pytest.approx(expected_oob)


@pytest.mark.parametrize("tis_type", ["tis", "icepop", "seq-mask-tis"])
def test_clipped_pg_loss_rejects_tis_min_above_max(tis_type):
    cfg = ClippedPGLossConfig(
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type=tis_type,
        truncated_importance_sampling_ratio=1.0,
        truncated_importance_sampling_ratio_min=2.0,
    )

    with pytest.raises(
        ValueError,
        match=(
            "truncated_importance_sampling_ratio_min must be <= "
            "truncated_importance_sampling_ratio"
        ),
    ):
        check_common(
            MasterConfig.model_construct(grpo=GRPOConfig(), loss_fn=cfg),
            entrypoint=EntryPoint.GRPO,
        )


@pytest.mark.parametrize(
    "tis_min,expected_weights,expected_oob_ratio",
    [
        (None, torch.tensor([0.1, 1.0, 2.0]), 1.0 / 3.0),
        (0.5, torch.tensor([0.5, 1.0, 2.0]), 2.0 / 3.0),
    ],
)
def test_clipped_pg_loss_tis_min_bound_defaults_to_zero(
    tis_min, expected_weights, expected_oob_ratio
):
    device = "cpu"
    data, _, seq_len, _ = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        force_on_policy_ratio=True,
        truncated_importance_sampling_type="tis",
        truncated_importance_sampling_ratio=2.0,
        truncated_importance_sampling_ratio_min=tis_min,
    )
    loss_fn = ClippedPGLossFn(cfg)

    data["advantages"][0, 1:] = torch.ones(3)
    data["generation_logprobs"][0, 1:] = torch.zeros(3)
    next_token_logprobs = torch.log(torch.tensor([[0.1, 1.0, 3.0]]))

    loss, metrics = loss_fn(
        next_token_logprobs=next_token_logprobs,
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
    )

    expected_loss = -expected_weights.mean()
    torch.testing.assert_close(loss, expected_loss)
    assert metrics["is_oob_ratio"] == pytest.approx(expected_oob_ratio)


def _check_importance_sampling_config(cfg: ClippedPGLossConfig) -> None:
    check_common(
        MasterConfig.model_construct(grpo=GRPOConfig(), loss_fn=cfg),
        entrypoint=EntryPoint.GRPO,
    )


@pytest.mark.parametrize("ratio_min", [None, 0.0, -0.1])
@pytest.mark.parametrize(
    "gating,expected_loss,expected_oob",
    [
        # Row 1 has Bernoulli KL 0.0201/3 <= 0.01 but TV 0.1/3 > 0.01.
        ("binary_kl", -6.25 / 9, 1 / 3),
        ("tv", -3.0 / 9, 2 / 3),
    ],
)
def test_seq_mask_tis_divergence_gate(gating, expected_loss, expected_oob, ratio_min):
    data, batch_size, seq_len, _ = _setup_clipped_pg_test_data(
        batch_size=3, device="cpu"
    )
    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="seq-mask-tis",
        is_correction_gating=gating,
        truncated_importance_sampling_ratio_min=ratio_min,
        truncated_importance_sampling_ratio=0.01,
        force_on_policy_ratio=True,
    )
    _check_importance_sampling_config(cfg)
    loss_fn = ClippedPGLossFn(cfg)
    log = lambda p: torch.log(torch.tensor(p)).item()  # noqa: E731
    data["advantages"][:, 1:] = 1.0
    data["generation_logprobs"][:, 1:] = torch.tensor(
        [
            [log(0.5), log(0.5), log(0.5)],
            [log(0.4), log(0.5), log(0.5)],
            [log(0.1), log(0.5), log(0.5)],
        ]
    )

    loss, metrics = loss_fn(
        next_token_logprobs=torch.full((batch_size, seq_len - 1), log(0.5)),
        data=data,
        global_valid_seqs=torch.tensor(float(batch_size)),
        global_valid_toks=torch.tensor(float(batch_size * (seq_len - 1))),
    )

    # Kept rows keep raw token IS: row 0 is [1, 1, 1], row 1 is [1.25, 1, 1].
    torch.testing.assert_close(loss, torch.tensor(expected_loss))
    assert metrics["is_oob_ratio"] == pytest.approx(expected_oob)


@pytest.mark.parametrize("gating", ["binary_kl", "tv"])
@pytest.mark.parametrize("ratio_clip_c", [None, 3.0])
@pytest.mark.parametrize("keep", [(False, True), (True, True), (False, False)])
def test_seq_mask_tis_rejects_overflow_before_ppo_backward(
    gating: str, ratio_clip_c: float | None, keep: tuple[bool, bool]
) -> None:
    data, _, _, _ = _setup_clipped_pg_test_data(batch_size=2, seq_len=2, device="cpu")
    data["advantages"][:, 1] = -1.0
    data["generation_logprobs"][:, 1] = -0.5
    data["prev_logprobs"][:, 1] = torch.where(torch.tensor(keep), -0.5, -100.0)
    curr = torch.tensor([[-0.5], [-0.5 + math.log(1.1)]], requires_grad=True)
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            ratio_clip_c=ratio_clip_c,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="seq-mask-tis",
            is_correction_gating=gating,
            truncated_importance_sampling_ratio=0.01,
            actor_importance_sampling_ratio_min=1.0,
            actor_importance_sampling_ratio_max=1.0,
        )
    )
    loss, metrics = loss_fn(
        next_token_logprobs=curr,
        data=data,
        global_valid_seqs=torch.tensor(2.0),
        global_valid_toks=torch.tensor(2.0),
    )
    loss.backward()

    # Rejected rows would overflow exp(curr - prev), even with a zero IS weight.
    expected = torch.tensor([[1.0], [1.1]]) * torch.tensor(keep)[:, None] / 2
    torch.testing.assert_close(loss, expected.sum())
    torch.testing.assert_close(curr.grad, expected)
    assert metrics["is_oob_ratio"] == pytest.approx(1 - sum(keep) / 2)
    assert metrics["sampling_importance_ratio"] == pytest.approx(sum(keep) / 2)
    assert metrics["num_valid_samples"] == 2
    assert metrics["probs_ratio_clamped"] == pytest.approx(
        expected.sum().item() + 1.2 * (2 - sum(keep)) / 2
    )


@pytest.mark.parametrize("gating", ["binary_kl", "tv"])
def test_seq_mask_tis_preserves_nan_on_kept_row(gating: str) -> None:
    data, _, _, _ = _setup_clipped_pg_test_data(seq_len=2, device="cpu")
    data["advantages"][0, 1] = -1.0
    data["generation_logprobs"][0, 1] = data["prev_logprobs"][0, 1] = -0.5
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="seq-mask-tis",
            is_correction_gating=gating,
            truncated_importance_sampling_ratio=0.01,
        )
    )
    loss, metrics = loss_fn(
        next_token_logprobs=torch.tensor([[math.nan]]),
        data=data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(1.0),
    )
    assert metrics["is_oob_ratio"] == 0.0
    assert torch.isnan(loss)


@pytest.mark.parametrize("rejected_weight", [1.0, 0.5])
def test_seq_mask_tis_pinned_weights_include_rejected_row_in_mean(
    rejected_weight: float,
) -> None:
    data, _, _, _ = _setup_clipped_pg_test_data(batch_size=2, seq_len=3, device="cpu")
    data["sample_mask"] = torch.tensor([1.0, rejected_weight])
    data["advantages"][:, 1:] = 1.0
    data["generation_logprobs"][:, 1:] = torch.tensor([[0.5], [0.2]]).log()
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            force_on_policy_ratio=True,
            truncated_importance_sampling_type="seq-mask-tis",
            truncated_importance_sampling_ratio_min=0.5,
            truncated_importance_sampling_ratio=1.5,
            actor_importance_sampling_ratio_min=1.0,
            actor_importance_sampling_ratio_max=1.0,
        )
    )

    loss, metrics = loss_fn(
        next_token_logprobs=torch.full((2, 2), math.log(0.4)),
        data=data,
        global_valid_seqs=torch.tensor(1.0 + rejected_weight),
        global_valid_toks=torch.tensor(2.0 * (1.0 + rejected_weight)),
    )

    # Raw row ratios 0.8 and 2.0 become token weights [1, 1] and [0, 0].
    kept_share = 1.0 / (1.0 + rejected_weight)
    assert metrics["is_oob_ratio"] == pytest.approx(1.0 - kept_share)
    assert metrics["sampling_importance_ratio"] == pytest.approx(kept_share)
    torch.testing.assert_close(loss, torch.tensor(-kept_share))


@pytest.mark.parametrize("tis_type", ["icepop", "seq-mask-tis"])
def test_ratio_gates_require_lower_bound(tis_type: str) -> None:
    cfg = ClippedPGLossConfig(
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type=tis_type,
        truncated_importance_sampling_ratio=1.5,
    )
    with pytest.raises(ValueError, match="truncated_importance_sampling_ratio_min"):
        _check_importance_sampling_config(cfg)


def test_seq_mask_tis_divergence_gate_validation():
    with pytest.raises(ValueError, match="ratio_min <= 0"):
        _check_importance_sampling_config(
            ClippedPGLossConfig(
                use_importance_sampling_correction=True,
                truncated_importance_sampling_type="seq-mask-tis",
                is_correction_gating="binary_kl",
                truncated_importance_sampling_ratio_min=0.001,
                truncated_importance_sampling_ratio=0.01,
            )
        )
    with pytest.raises(
        ValueError, match="requires loss_fn.truncated_importance_sampling"
    ):
        _check_importance_sampling_config(
            ClippedPGLossConfig(
                use_importance_sampling_correction=True,
                truncated_importance_sampling_type="icepop",
                is_correction_gating="tv",
                truncated_importance_sampling_ratio_min=0.5,
                truncated_importance_sampling_ratio=5.0,
            )
        )
    with pytest.raises(
        ValueError,
        match="actor_importance_sampling_ratio_min cannot exceed",
    ):
        _check_importance_sampling_config(
            ClippedPGLossConfig(
                use_importance_sampling_correction=True,
                actor_importance_sampling_ratio_min=2.0,
                actor_importance_sampling_ratio_max=1.0,
            )
        )


def test_seq_mask_tis_binary_kl_retains_near_identical_policy():
    """Float32 cancellation in Bernoulli KL must not drop near-identical policies."""
    data, batch_size, seq_len, _ = _setup_clipped_pg_test_data(
        batch_size=1, device="cpu"
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="seq-mask-tis",
            is_correction_gating="binary_kl",
            truncated_importance_sampling_ratio_min=None,
            truncated_importance_sampling_ratio=0.01,
            force_on_policy_ratio=True,
        )
    )
    p = torch.linspace(0.01, 0.99, 99)[3]  # ~0.04
    q = p + 1e-6
    data["advantages"][:, 1:] = 1.0
    data["generation_logprobs"][:, 1:] = torch.log(p).item()

    loss, metrics = loss_fn(
        next_token_logprobs=torch.full((batch_size, seq_len - 1), torch.log(q).item()),
        data=data,
        global_valid_seqs=torch.tensor(float(batch_size)),
        global_valid_toks=torch.tensor(float(batch_size * (seq_len - 1))),
    )

    assert metrics["is_oob_ratio"] == pytest.approx(0.0)
    torch.testing.assert_close(loss, -(q / p))


@pytest.mark.parametrize("gating", ["binary_kl", "tv"])
@pytest.mark.parametrize("cutoff", [0.05, math.inf])
@pytest.mark.parametrize(
    ("gen_bad", "prev_bad", "seq_len", "use_force_on_policy"),
    [
        (float("nan"), -0.5, 4, True),
        (
            float("inf"),
            -1e-4,
            101,
            True,
        ),  # +inf must not be hidden by probability clamping
        (float("-inf"), -0.5, 4, True),
        (float("-inf"), float("-inf"), 4, False),
        (-6.0, float("-inf"), 4, False),
    ],
)
def test_seq_mask_tis_divergence_gate_rejects_nonfinite_tokens(
    gating, gen_bad, prev_bad, seq_len, use_force_on_policy, cutoff: float
):
    """Any non-finite valid-token logprob must drop the sequence regardless of length."""
    data, batch_size, _, _ = _setup_clipped_pg_test_data(
        batch_size=1, seq_len=seq_len, device="cpu"
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="seq-mask-tis",
            is_correction_gating=gating,
            truncated_importance_sampling_ratio=cutoff,
            force_on_policy_ratio=use_force_on_policy,
            disable_ppo_ratio=not use_force_on_policy,
        )
    )
    log_half = torch.log(torch.tensor(0.5)).item()
    data["advantages"][:, 1:] = 1.0
    data["generation_logprobs"][:, 1:] = log_half
    data["generation_logprobs"][0, 1] = gen_bad
    data["prev_logprobs"][:, 1:] = log_half
    data["prev_logprobs"][0, 1] = prev_bad
    curr_logprobs = torch.full((batch_size, seq_len - 1), log_half)
    if use_force_on_policy:
        curr_logprobs[0, 0] = prev_bad

    loss, metrics = loss_fn(
        next_token_logprobs=curr_logprobs,
        data=data,
        global_valid_seqs=torch.tensor(float(batch_size)),
        global_valid_toks=torch.tensor(float(batch_size * (seq_len - 1))),
    )

    assert metrics["is_oob_ratio"] == pytest.approx(1.0)
    torch.testing.assert_close(loss, torch.tensor(0.0))


def test_actor_importance_sampling_ratio_bounds():
    data, batch_size, seq_len, _ = _setup_clipped_pg_test_data(
        batch_size=2, device="cpu"
    )
    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            actor_importance_sampling_ratio_min=0.5,
            actor_importance_sampling_ratio_max=2.0,
            force_on_policy_ratio=True,
        )
    )
    log4 = torch.log(torch.tensor(4.0)).item()
    data["advantages"][:, 1:] = 1.0
    data["generation_logprobs"][:, 1:] = torch.tensor(
        [[-log4, log4, 0.0], [float("nan"), float("inf"), float("-inf")]]
    )

    loss, _ = loss_fn(
        next_token_logprobs=torch.zeros((batch_size, seq_len - 1)),
        data=data,
        global_valid_seqs=torch.tensor(float(batch_size)),
        global_valid_toks=torch.tensor(float(batch_size * (seq_len - 1))),
    )

    # Row 0 finite weights [4, 0.25, 1] clamp to [2, 0.5, 1] (sum=3.5).
    # Row 1 weights [nan, 0, +inf]: finite 0 clamps to min=0.5, non-finite map to 0.0 (sum=0.5).
    torch.testing.assert_close(loss, torch.tensor(-(3.5 + 0.5) / 6))


@pytest.mark.parametrize(
    ("use_is", "ratio_min", "ratio_max", "reject"),
    [
        (True, 0.5, None, True),
        (True, 0.0, 2.0, True),
        (True, 0.0, None, False),
        (False, 0.5, 2.0, False),
    ],
)
def test_score_centering_only_rejects_active_actor_is_bounds(
    use_is, ratio_min, ratio_max, reject
):
    cfg = ClippedPGLossConfig(
        score_centering=True,
        use_importance_sampling_correction=use_is,
        actor_importance_sampling_ratio_min=ratio_min,
        actor_importance_sampling_ratio_max=ratio_max,
    )
    if reject:
        with pytest.raises(
            ValueError, match="score_centering.*actor importance-sampling"
        ) as exc:
            _check_importance_sampling_config(cfg)
        assert f"min={ratio_min!r}, max={ratio_max!r}" in str(exc.value)
        assert "loss_fn.actor_importance_sampling_ratio_min=0" in str(exc.value)
        assert "loss_fn.actor_importance_sampling_ratio_max=null" in str(exc.value)
    else:
        _check_importance_sampling_config(cfg)


def test_binary_kl_gating_preserves_extreme_logprob_tail_without_flooring():
    """Extreme trainer logprob (-100) must not be floored away by a probability clamp."""
    num_tokens = 1000
    data, _, _, _ = _setup_clipped_pg_test_data(
        batch_size=1, seq_len=num_tokens + 1, device="cpu"
    )
    token_mask = torch.ones((1, num_tokens + 1))
    token_mask[:, 0] = 0.0
    data["token_mask"] = token_mask
    data["advantages"] = torch.ones((1, num_tokens + 1))

    log_half = torch.log(torch.tensor(0.5)).item()
    # 1 token has rollout prob 0.5 vs trainer logprob -100; 999 tokens match at 0.5.
    # Exact mean binary KL = 0.5 * (log(0.5) + 100 + log(0.5)) / 1000 ~= 0.0493 > 0.01.
    prev_lp = torch.full((1, num_tokens), log_half)
    prev_lp[0, 0] = -100.0
    curr_lp = prev_lp.clone().requires_grad_(True)
    gen_lp = torch.full((1, num_tokens), log_half)
    data["prev_logprobs"][:, 1:] = prev_lp
    data["generation_logprobs"][:, 1:] = gen_lp

    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            normalization="sequence_mean",
            reference_policy_kl_penalty=0.0,
            force_on_policy_ratio=True,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="seq-mask-tis",
            is_correction_gating="binary_kl",
            truncated_importance_sampling_ratio=0.01,
        )
    )
    loss, metrics = loss_fn(
        next_token_logprobs=curr_lp,
        data=data,
        global_valid_seqs=torch.tensor(1.0),
        global_valid_toks=torch.tensor(float(num_tokens)),
    )
    loss.backward()

    assert metrics["is_oob_ratio"] == pytest.approx(1.0)
    torch.testing.assert_close(curr_lp.grad, torch.zeros_like(curr_lp))


def test_binary_kl_gating_zero_complement_boundaries():
    """At trainer probability one, KL is zero for a match and infinite otherwise."""
    data, _, _, _ = _setup_clipped_pg_test_data(batch_size=2, seq_len=3, device="cpu")
    token_mask = torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    data["token_mask"] = token_mask
    data["advantages"] = torch.ones((2, 3))

    # Row 0: both rollout and trainer have prob=1 (logprob=0) -> KL=0 (kept).
    # Row 1: rollout prob=exp(-0.5) < 1 while trainer prob=1 -> KL=+inf (rejected).
    prev_lp = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    curr_lp = prev_lp.clone().requires_grad_(True)
    data["prev_logprobs"][:, 1:] = prev_lp
    data["generation_logprobs"][:, 1:] = torch.tensor([[0.0, 0.0], [-0.5, 0.0]])

    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            normalization="sequence_mean",
            reference_policy_kl_penalty=0.0,
            force_on_policy_ratio=True,
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="seq-mask-tis",
            is_correction_gating="binary_kl",
            truncated_importance_sampling_ratio=0.01,
        )
    )
    loss, metrics = loss_fn(
        next_token_logprobs=curr_lp,
        data=data,
        global_valid_seqs=torch.tensor(2.0),
        global_valid_toks=torch.tensor(4.0),
    )
    loss.backward()

    assert metrics["is_oob_ratio"] == pytest.approx(0.5)
    assert torch.isfinite(loss)
    torch.testing.assert_close(curr_lp.grad[1], torch.zeros_like(curr_lp.grad[1]))
    assert torch.all(curr_lp.grad[0] != 0)


@pytest.mark.parametrize("rejected_prob", [0.1, 0.37])
@pytest.mark.parametrize("use_force_on_policy", [True, False])
@pytest.mark.parametrize(
    ("actor_is_min", "actor_is_max", "expected_token0_grad"),
    [
        # Paper Equations 9-11: retain detached token IS ratio (0.5 / 0.4 = 1.25 -> 5/48).
        pytest.param(0.0, None, 5.0 / 48.0, id="paper-token-is"),
        # Gating-only ablation: clamp actor IS weights to 1.0 (-> 1/12).
        pytest.param(1.0, 1.0, 1.0 / 12.0, id="gating-only-ablation"),
    ],
)
def test_flash_reinforce_end_to_end_objective_and_gradients(
    use_force_on_policy,
    actor_is_min,
    actor_is_max,
    expected_token0_grad,
    rejected_prob: float,
):
    """FlashREINFORCE advantage + sequence_mean + binary_kl gate matches paper gradients."""
    batch_size, seq_len = 3, 5
    data, _, _, _ = _setup_clipped_pg_test_data(
        batch_size=batch_size, seq_len=seq_len, device="cpu"
    )
    # Variable valid response lengths: 2, 4, 3 tokens (row 0, row 1, row 2).
    token_mask = torch.tensor(
        [
            [0.0, 1.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0, 1.0, 0.0],
        ]
    )
    data["token_mask"] = token_mask

    loss_cfg = ClippedPGLossConfig(
        normalization="sequence_mean",
        reference_policy_kl_penalty=0.0,
        force_on_policy_ratio=use_force_on_policy,
        disable_ppo_ratio=not use_force_on_policy,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="seq-mask-tis",
        is_correction_gating="binary_kl",
        truncated_importance_sampling_ratio=0.01,
        actor_importance_sampling_ratio_min=actor_is_min,
        actor_importance_sampling_ratio_max=actor_is_max,
    )
    estimator = create_advantage_estimator(
        AdvEstimatorConfig(name="flash_reinforce"), loss_cfg
    )
    rewards = torch.tensor([1.0, 0.0, 2.0])  # mean = 1.0 -> adv = [0.0, -1.0, 1.0]
    advantages = estimator.compute_advantage(
        prompt_ids=torch.arange(batch_size).unsqueeze(-1),
        rewards=rewards,
        mask=token_mask,
    )
    data["advantages"] = advantages

    log = lambda p: torch.log(torch.tensor(p)).item()  # noqa: E731
    # At 0.37 the last row's KL is 0.0114 over three tokens, but 0.0085 with padding.
    curr_lp = torch.full((batch_size, seq_len - 1), log(0.5), requires_grad=True)
    gen_lp = torch.tensor(
        [
            [log(0.5), log(0.5), log(0.5), log(0.5)],
            [log(0.4), log(0.5), log(0.5), log(0.5)],
            [log(rejected_prob), log(0.5), log(0.5), log(0.5)],
        ]
    )
    data["prev_logprobs"][:, 1:] = curr_lp.detach()
    data["generation_logprobs"][:, 1:] = gen_lp

    loss_fn = ClippedPGLossFn(loss_cfg)
    loss, metrics = loss_fn(
        next_token_logprobs=curr_lp,
        data=data,
        global_valid_seqs=torch.tensor(float(batch_size)),
        global_valid_toks=token_mask[:, 1:].sum(),
    )
    loss.backward()

    # Row 2 rejected, rows 0 and 1 kept -> is_oob_ratio = 1/3.
    assert metrics["is_oob_ratio"] == pytest.approx(1.0 / 3.0)
    # Exact paper gradient: dL/dlog_pi[i, t] = -(1 / B) * I[D_i <= delta] * w[i, t] * A_i / |o_i|.
    # Row 0: A_0 = 0 -> 0; Row 1: token 0 uses w[1,0] (1.25 or 1.0), tokens 1..3 use 1.0; Row 2: gated out -> 0.
    expected_grad = torch.zeros_like(curr_lp)
    expected_grad[1, 0] = expected_token0_grad
    expected_grad[1, 1:4] = 1.0 / 12.0
    torch.testing.assert_close(curr_lp.grad, expected_grad)


def test_clipped_pg_loss_seq_mask_tis():
    """Tests ClippedPGLossFn with seq-mask-tis, including nan_to_num on -inf.

    Uses reference bounds min=0.999, max=1.002.
    """
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="seq-mask-tis",
        truncated_importance_sampling_ratio=1.002,  # max (ref)
        truncated_importance_sampling_ratio_min=0.999,  # min (ref)
    )
    loss_fn = ClippedPGLossFn(cfg)

    # On-policy (curr = prev), gen very close to prev
    # geo_mean = exp(mean([0.0005]*3)) = exp(0.0005) ≈ 1.0005 → in [0.999, 1.002] → kept
    prev_lp = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    gen_lp = torch.tensor([[-1.0005, -1.0005, -1.0005]], device=device)
    adv = torch.tensor([[1.0, -1.0, 2.0]], device=device)

    data["advantages"][0, 1:] = adv
    data["prev_logprobs"][0, 1:] = prev_lp
    data["generation_logprobs"][0, 1:] = gen_lp

    iw = torch.exp(prev_lp - gen_lp)
    expected_loss = torch.mean(iw * (-adv))

    dummy_logits = _create_exact_logits(
        prev_lp, data["input_ids"], batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)
    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss, atol=1e-4, rtol=1e-3)

    # nan_to_num: inject -inf → loss must stay finite
    data["generation_logprobs"][0, 2] = float("-inf")
    actual_loss2, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )
    assert not torch.isnan(actual_loss2), "Loss is NaN — nan_to_num fix not working"
    assert not torch.isinf(actual_loss2), "Loss is inf — nan_to_num fix not working"


def test_masked_mean_all_zeros():
    """Test masked_mean function with all zeros mask."""
    values = torch.tensor([1.0, 2.0, 3.0, 4.0])
    mask = torch.zeros_like(values)

    # All zeros mask should return 0
    result = masked_mean(values, mask)
    print(result)
    torch.testing.assert_allclose(result, torch.tensor(0.0))

    # With check_zero_mask=False
    mask[0] = 1
    result = masked_mean(values, mask)
    torch.testing.assert_allclose(result, torch.tensor(1.0))

    # Case 2: dim is not None
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    mask = torch.zeros_like(values)
    result = masked_mean(values, mask, dim=1)
    torch.testing.assert_allclose(result, torch.tensor([0.0, 0.0]))


def test_clipped_pg_loss_dual_clip():
    """
    Tests dual clipping in PPO loss function.

    Dual clipping prevents excessive policy updates when dealing with:
    1. Strongly negative advantages
    2. Very large probability ratios (when curr_logprobs >> prev_logprobs)

    This test verifies that when advantages are negative, ratio_clip_c serves as an upper
    bound on the loss.
    """
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(reference_policy_kl_penalty=0.0, ratio_clip_c=3.0)
    loss_fn = ClippedPGLossFn(cfg)

    # Create test data with a mix of advantages: positive, slightly negative, strongly negative
    adv_masked = torch.tensor([[1.0, -1.0, -4.0]], device=device)

    # Set up target logprobs to test various probability ratios
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -3.0]], device=device)
    curr_lp_masked = torch.tensor(
        [[-1.69315, -1.0, -0.69741]], device=device
    )  # approx log(0.5)-1, log(1)-1, log(10)-3

    ratios = torch.exp(curr_lp_masked - prev_lp_masked)  # approx [0.5, 1.0, 1.5]
    assert torch.allclose(
        ratios, torch.tensor([[0.5, 1.0, 10.0]], device=device), rtol=1e-3
    )

    # Fill full tensors (only need first dim for B=1)
    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked

    # --- Hand Calculation ---
    # Actor Loss Calculation
    ratios_clamped = torch.clamp(
        ratios, 1.0 - cfg.ratio_clip_min, 1.0 + cfg.ratio_clip_max
    )  # [0.8, 1.0, 1.2]
    assert torch.allclose(
        ratios_clamped, torch.tensor([[0.8, 1.0, 1.2]], device=device), rtol=1e-3
    )

    # Standard PPO clipping
    loss1 = -adv_masked * ratios  # -[1*0.5, -1*1.0, -4*10.] = [-0.5, 1.0, 40.]
    assert torch.allclose(
        loss1, torch.tensor([[-0.5, 1.0, 40.0]], device=device), rtol=1e-3
    )

    loss2 = -adv_masked * ratios_clamped  # -[1*0.8, -1*1.0, -4*1.2] = [-0.8, 1.0, 4.8]
    assert torch.allclose(
        loss2, torch.tensor([[-0.8, 1.0, 4.8]], device=device), rtol=1e-3
    )

    max_loss = torch.maximum(loss1, loss2)  # [-0.5, 1.0, 40.]
    assert torch.allclose(
        max_loss, torch.tensor([[-0.5, 1.0, 40.0]], device=device), rtol=1e-3
    )

    # Dual clipping
    loss3 = (
        -adv_masked * cfg.ratio_clip_c
    )  # -[1*3.0, -1*3.0, -4*3.0] = [-3.0, 3.0, 12.0]
    assert torch.allclose(
        loss3, torch.tensor([[-3.0, 3.0, 12.0]], device=device), rtol=1e-3
    )
    min_loss = torch.minimum(max_loss, loss3)  # [-3.0, 1.0, 12.0]
    assert torch.allclose(
        min_loss, torch.tensor([[-3.0, 1.0, 12.0]], device=device), rtol=1e-3
    )

    # For negative advantages, dual clipping reduces the loss from 40.0 to 12.0
    clip_loss = torch.where(adv_masked < 0, min_loss, max_loss)  # [-0.5, 1.0, 12.0]
    assert torch.allclose(
        clip_loss, torch.tensor([[-0.5, 1.0, 12.0]], device=device), rtol=1e-3
    ), f"clip_loss is {clip_loss}, expected [[-0.5, 1.0, 12.0]]"

    expected_loss = torch.mean(clip_loss)  # (-0.5 + 1.0 + 12.0) / 3 = 12.5 / 3 = 4.1667
    assert torch.allclose(expected_loss, torch.tensor(4.1667, device=device), rtol=1e-3)

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss)


def test_clipped_pg_loss_entropy():
    """Tests approximate entropy calculation in ClippedPGLossFn."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(reference_policy_kl_penalty=0.0)
    loss_fn = ClippedPGLossFn(cfg)

    # Log probs for 3 tokens (default token_mask is [0, 1, 1, 1], so 3 unmasked after slicing)
    # curr_lp_masked: log probabilities from the current policy (model output)
    # gen_lp_masked: log probabilities from the generation policy (from data)
    curr_lp_masked = torch.tensor([[-0.5, -1.0, -1.5]], device=device)
    gen_lp_masked = torch.tensor([[-0.6, -1.1, -1.6]], device=device)

    # prev_lp_masked is needed for actor loss but not directly for this entropy formula
    prev_lp_masked = torch.tensor([[-0.4, -0.9, -1.4]], device=device)

    data["prev_logprobs"][0, 1:] = prev_lp_masked
    data["generation_logprobs"][0, 1:] = gen_lp_masked
    # _create_exact_logits needs input_ids
    data["input_ids"] = torch.randint(0, vocab_size, (1, seq_len), device=device)

    # seq_entropy_approx = -masked_mean(torch.exp(curr_logprobs - generation_logprobs) * curr_logprobs, mask)
    # curr_lp_masked represents curr_logprobs for the hand calculation.
    # gen_lp_masked represents generation_logprobs.
    importance_weight_factor = torch.exp(curr_lp_masked - gen_lp_masked)
    entropy_terms = importance_weight_factor * curr_lp_masked
    expected_entropy = -torch.mean(
        entropy_terms
    )  # torch.mean because default mask applies to these 3 terms

    dummy_logits = _create_exact_logits(
        curr_lp_masked, data["input_ids"], batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    _, metrics = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )

    torch.testing.assert_close(
        torch.tensor(metrics["approx_entropy"], device=device),
        expected_entropy,
        rtol=1e-3,
        atol=1e-5,
    )


def test_clipped_pg_loss_gspo():
    """Tests GSPO path in ClippedPGLossFn."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        sequence_level_importance_ratios=True,
        normalization="sequence_mean",
    )
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    # Use non-zero prev_lp to allow ratios > 1 with valid curr_lp <= 0
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    # Target Curr logprobs (masked pos 1, 2, 3) - design for clipping
    # Target ratios: 0.5 (<0.8), 1.0 (in [0.8, 1.2]), 1.5 (>1.2)
    # Curr = log(Ratio) + Prev
    curr_lp_masked = torch.tensor(
        [[-1.69315, -1.0, -0.59453]], device=device
    )  # approx log(0.5)-1, log(1)-1, log(1.5)-1

    # Fill full tensors (only need first dim for B=1)
    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked

    # --- Hand Calculation ---
    log_ratios = curr_lp_masked - prev_lp_masked
    seq_log_ratios_mean = torch.mean(log_ratios, dim=-1).unsqueeze(-1)
    ratios = seq_log_ratios_mean.exp().repeat(1, 3)
    assert torch.allclose(
        ratios, torch.tensor([[0.9086, 0.9086, 0.9086]], device=device), rtol=1e-3
    )

    ratios_clamped = torch.clamp(
        ratios, 1.0 - cfg.ratio_clip_min, 1.0 + cfg.ratio_clip_max
    )
    assert torch.allclose(
        ratios_clamped,
        torch.tensor([[0.9086, 0.9086, 0.9086]], device=device),
        rtol=1e-3,
    )

    loss1 = -adv_masked * ratios
    assert torch.allclose(
        loss1, torch.tensor([[-0.9086, 0.9086, -1.8171]], device=device), rtol=1e-3
    )

    loss2 = -adv_masked * ratios_clamped
    assert torch.allclose(
        loss2, torch.tensor([[-0.9086, 0.9086, -1.8171]], device=device), rtol=1e-3
    )

    max_loss = torch.maximum(loss1, loss2)
    assert torch.allclose(
        max_loss, torch.tensor([[-0.9086, 0.9086, -1.8171]], device=device), rtol=1e-3
    )

    expected_loss = torch.mean(max_loss)
    assert torch.allclose(
        expected_loss, torch.tensor(-0.6057, device=device), rtol=1e-3
    )

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss)


def test_clipped_pg_loss_gspo_batch_size_2():
    """Tests non-unit batch size GSPO path in ClippedPGLossFn."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(
        batch_size=2, device=device
    )

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        sequence_level_importance_ratios=True,
        normalization="sequence_mean",
    )
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0], [1.0, -1.0, 2.0]], device=device)
    # Use non-zero prev_lp to allow ratios > 1 with valid curr_lp <= 0
    prev_lp_masked = torch.tensor(
        [[-1.0, -1.0, -1.0], [-2.0, -2.0, -2.0]], device=device
    )
    # Target Curr logprobs (masked pos 1, 2, 3) - design for clipping
    # Target ratios: 0.5 (<0.8), 1.0 (in [0.8, 1.2]), 1.5 (>1.2)
    # Curr = log(Ratio) + Prev
    curr_lp_masked = torch.tensor(
        [[-1.69315, -1.0, -0.59453], [-1.69315, -1.0, -0.59453]], device=device
    )  # approx log(0.5)-1, log(1)-1, log(1.5)-1

    # Fill full tensors (only need first dim for B=1)
    data["advantages"][:, 1:] = adv_masked
    data["prev_logprobs"][:, 1:] = prev_lp_masked

    # --- Hand Calculation ---
    log_ratios = curr_lp_masked - prev_lp_masked
    seq_log_ratios_mean = torch.mean(log_ratios, dim=-1).unsqueeze(-1)
    ratios = seq_log_ratios_mean.exp().repeat(1, 3)
    assert torch.allclose(
        ratios,
        torch.tensor(
            [[0.9086, 0.9086, 0.9086], [2.4697, 2.4697, 2.4697]], device=device
        ),
        rtol=1e-3,
    )

    ratios_clamped = torch.clamp(
        ratios, 1.0 - cfg.ratio_clip_min, 1.0 + cfg.ratio_clip_max
    )
    assert torch.allclose(
        ratios_clamped,
        torch.tensor([[0.9086, 0.9086, 0.9086], [1.2, 1.2, 1.2]], device=device),
        rtol=1e-3,
    )

    loss1 = -adv_masked * ratios
    assert torch.allclose(
        loss1,
        torch.tensor(
            [[-0.9086, 0.9086, -1.8171], [-2.4697, 2.4697, -4.9394]], device=device
        ),
        rtol=1e-3,
    )

    loss2 = -adv_masked * ratios_clamped
    assert torch.allclose(
        loss2,
        torch.tensor(
            [[-0.9086, 0.9086, -1.8171], [-1.2000, 1.2000, -2.4000]], device=device
        ),
        rtol=1e-3,
    )

    max_loss = torch.maximum(loss1, loss2)
    assert torch.allclose(
        max_loss,
        torch.tensor(
            [[-0.9086, 0.9086, -1.8171], [-1.2000, 2.4697, -2.4000]], device=device
        ),
        rtol=1e-3,
    )

    expected_loss = torch.mean(max_loss)
    assert torch.allclose(
        expected_loss, torch.tensor(-0.4912, device=device), rtol=1e-3
    )

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(1) * data["token_mask"]
        ),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_loss)


def test_clipped_pg_loss_sequence_importance_ratio_averages_per_sample():
    """Sequence-level importance-ratio metrics average one weight per sample."""
    data, batch_size, seq_len, _ = _setup_clipped_pg_test_data(
        batch_size=2, seq_len=3, device="cpu"
    )
    data["generation_logprobs"][:, 1] = -torch.log(torch.tensor([2.0, 4.0]))

    loss_fn = ClippedPGLossFn(
        ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            use_importance_sampling_correction=True,
            sequence_level_importance_ratios=True,
            normalization="sequence_mean",
        )
    )
    _, metrics = loss_fn(
        next_token_logprobs=torch.zeros((batch_size, seq_len - 1)),
        data=data,
        global_valid_seqs=data["sample_mask"].sum(),
        global_valid_toks=(
            data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1)
        ).sum(),
    )

    assert metrics["sampling_importance_ratio"] == pytest.approx(3.0)


def test_clipped_pg_loss_gspo_importance_sampling_correction():
    """Tests GSPO w/ importance sampling correction in ClippedPGLossFn."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"
    data, batch_size, seq_len, vocab_size = _setup_clipped_pg_test_data(device=device)

    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        sequence_level_importance_ratios=True,
        normalization="sequence_mean",
    )
    loss_fn = ClippedPGLossFn(cfg)

    adv_masked = torch.tensor([[1.0, -1.0, 2.0]], device=device)
    prev_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)
    curr_lp_masked = torch.tensor(
        [[-1.69315, -1.0, -0.59453]], device=device
    )  # approx log(0.5)-1, log(1)-1, log(1.5)-1

    ref_lp_masked = torch.tensor([[-1.0, -1.0, -1.0]], device=device)

    # For Importance Sampling
    gen_lp_masked = torch.tensor([[-0.5, -1.5, -0.8]], device=device)

    # Fill full tensors
    data["advantages"][0, 1:] = adv_masked
    data["prev_logprobs"][0, 1:] = prev_lp_masked
    data["generation_logprobs"][0, 1:] = gen_lp_masked
    data["reference_policy_logprobs"][0, 1:] = ref_lp_masked

    # --- Hand Calculation ---
    # Actor Loss Calculation
    actor_importance_weights = torch.exp(
        (prev_lp_masked - gen_lp_masked).sum(dim=-1).unsqueeze(-1)
    )  # exp([-1 - (-0.5), -1 - (-1.5), -1 - (-0.8)]) = [0.6065, 1.6487, 0.8187]
    assert torch.allclose(
        actor_importance_weights,
        torch.tensor([[0.8187]], device=device),
        rtol=1e-3,
    )

    log_ratios = curr_lp_masked - prev_lp_masked
    seq_log_ratios_mean = torch.mean(log_ratios, dim=-1).unsqueeze(-1)
    ratios = seq_log_ratios_mean.exp().repeat(1, 3)
    assert torch.allclose(
        ratios, torch.tensor([[0.9086, 0.9086, 0.9086]], device=device), rtol=1e-3
    )

    ratios_clamped = torch.clamp(
        ratios, 1.0 - cfg.ratio_clip_min, 1.0 + cfg.ratio_clip_max
    )
    assert torch.allclose(
        ratios_clamped,
        torch.tensor([[0.9086, 0.9086, 0.9086]], device=device),
        rtol=1e-3,
    )

    loss1 = -adv_masked * ratios
    assert torch.allclose(
        loss1, torch.tensor([[-0.9086, 0.9086, -1.8171]], device=device), rtol=1e-3
    )

    loss2 = -adv_masked * ratios_clamped
    assert torch.allclose(
        loss2, torch.tensor([[-0.9086, 0.9086, -1.8171]], device=device), rtol=1e-3
    )

    max_loss = torch.maximum(loss1, loss2)
    assert torch.allclose(
        max_loss, torch.tensor([[-0.9086, 0.9086, -1.8171]], device=device), rtol=1e-3
    )

    importance_weighted_max_loss = actor_importance_weights * max_loss
    assert torch.allclose(
        importance_weighted_max_loss,
        torch.tensor([[-0.7439, 0.7439, -1.4877]], device=device),
        rtol=1e-3,
    )

    expected_actor_loss = torch.mean(importance_weighted_max_loss)
    assert torch.allclose(
        expected_actor_loss, torch.tensor(-0.4959, device=device), rtol=1e-3
    )

    input_ids = data["input_ids"]
    dummy_logits = _create_exact_logits(
        curr_lp_masked, input_ids, batch_size, seq_len, vocab_size, device
    )
    loss_input, data = prepare_loss_input(dummy_logits, data, loss_fn)

    actual_loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(data["sample_mask"] * data["token_mask"]),
        **loss_input,
    )
    torch.testing.assert_close(actual_loss, expected_actor_loss, atol=1e-4, rtol=1e-3)


def setup_distillation_test_data(batch_size=2, seq_len=4, vocab_size=8, topk=64):
    """Setup test data for distillation loss function tests."""
    if not torch.cuda.is_available():
        pytest.skip("No GPU available")

    device = "cuda"

    # Set seed for reproducibility
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    # Create input data
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    input_lengths = torch.tensor([seq_len] * batch_size, device=device)
    token_mask = torch.ones((batch_size, seq_len), device=device)
    sample_mask = torch.ones(batch_size, device=device)

    # Create teacher top-k logits and indices
    teacher_topk_logits = torch.randn((batch_size, seq_len, topk), device=device)
    teacher_topk_indices = torch.randint(
        0, vocab_size, (batch_size, seq_len, topk), device=device
    )

    data = {
        "input_ids": input_ids,
        "input_lengths": input_lengths,
        "token_mask": token_mask,
        "sample_mask": sample_mask,
        "teacher_topk_logits": teacher_topk_logits,
        "teacher_topk_indices": teacher_topk_indices,
    }

    # Create student logits
    student_logits = torch.randn((batch_size, seq_len, vocab_size), device=device)

    return data, student_logits


@pytest.mark.parametrize("kl_type", ["forward", "reverse", "mixed"])
@pytest.mark.parametrize("zero_outside_topk", [True, False])
def test_distillation_loss_different_settings(kl_type, zero_outside_topk):
    """Test different distillation loss settings."""
    data, student_logits = setup_distillation_test_data()

    loss_fn = DistillationLossFn(
        DistillationLossConfig(
            kl_type=kl_type,
            mixed_kl_weight=0.3,
            zero_outside_topk=zero_outside_topk,
        )
    )

    loss_input, data = prepare_loss_input(student_logits, data, loss_fn)
    loss, metrics = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )

    # Verify loss
    if zero_outside_topk:
        if kl_type == "forward":
            assert torch.allclose(loss, torch.tensor(-0.9636520743370056))
        elif kl_type == "reverse":
            assert torch.allclose(loss, torch.tensor(-490.5150451660156))
        elif kl_type == "mixed":
            assert torch.allclose(loss, torch.tensor(-343.6496276855469))
    else:
        if kl_type == "forward":
            assert torch.allclose(loss, torch.tensor(0.5783048868179321))
        elif kl_type == "reverse":
            assert torch.allclose(loss, torch.tensor(0.5811167359352112))
        elif kl_type == "mixed":
            assert torch.allclose(loss, torch.tensor(0.5802732110023499))

    # Verify metrics dictionary
    assert isinstance(metrics, dict)
    assert "loss" in metrics


@pytest.mark.parametrize("k", [1, 32, 64, 1000000])
@pytest.mark.parametrize("zero_outside_topk", [True, False])
def test_distillation_loss_topk_filtering(k, zero_outside_topk):
    """Test top-k filtering functionality with various k values."""
    data, student_logits = setup_distillation_test_data(topk=k)

    loss_fn = DistillationLossFn(
        DistillationLossConfig(
            kl_type="forward",
            mixed_kl_weight=0.5,
            zero_outside_topk=zero_outside_topk,
        )
    )

    loss_input, data = prepare_loss_input(student_logits, data, loss_fn)
    loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )

    # Verify loss is calculated correctly with top-k filtering
    assert loss.dim() == 0
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)

    # For k=1, we expect only the top-1 token to be considered
    if k == 1:
        assert isinstance(loss, torch.Tensor)

    # For large k values, we expect normal behavior
    if k >= 32:
        assert isinstance(loss, torch.Tensor)
        assert loss.item() != 0.0  # Should have some meaningful loss


def test_distillation_loss_invalid_k_zero():
    """Test that k=0 should raise a ValueError."""
    # Test with k=0 which should be invalid
    data, student_logits = setup_distillation_test_data(topk=0)

    loss_fn = DistillationLossFn(
        DistillationLossConfig(
            kl_type="forward",
            mixed_kl_weight=0.5,
            zero_outside_topk=False,
        )
    )

    # This should raise a ValueError for k=0
    with pytest.raises(ValueError, match="topk must be positive"):
        prepare_loss_input(student_logits, data, loss_fn)


def test_distillation_loss_gradient_flow():
    """Test gradient flow in distillation loss function."""
    data, student_logits = setup_distillation_test_data()

    # Make student_logits require gradients
    student_logits.requires_grad_(True)

    loss_fn = DistillationLossFn(
        DistillationLossConfig(
            kl_type="forward",
            mixed_kl_weight=0.5,
            zero_outside_topk=False,
        )
    )

    loss_input, data = prepare_loss_input(student_logits, data, loss_fn)
    loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )

    # Compute gradients
    loss.backward()

    # Verify gradients are computed and non-zero
    assert student_logits.grad is not None
    assert not torch.allclose(
        student_logits.grad, torch.zeros_like(student_logits.grad)
    )


def test_distillation_loss_edge_cases():
    """Test distillation loss with edge cases."""
    data, student_logits = setup_distillation_test_data()

    loss_fn = DistillationLossFn(
        DistillationLossConfig(
            kl_type="forward",
            mixed_kl_weight=0.5,
            zero_outside_topk=False,
        )
    )

    # Test with all-zero logits
    zero_logits = torch.zeros_like(student_logits)
    loss_input, data = prepare_loss_input(zero_logits, data, loss_fn)
    loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)

    # Test with very large logits
    large_logits = torch.ones_like(student_logits) * 100.0
    loss_input, data = prepare_loss_input(large_logits, data, loss_fn)
    loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)

    # Test with very small logits
    small_logits = torch.ones_like(student_logits) * -100.0
    loss_input, data = prepare_loss_input(small_logits, data, loss_fn)
    loss, _ = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)


def test_distillation_loss_fn_initialization():
    """Test DistillationLossFn initialization."""
    # Test with default values
    default_config = DistillationLossConfig(
        kl_type="forward",
        mixed_kl_weight=0.5,
        zero_outside_topk=False,
    )
    loss_fn = DistillationLossFn(default_config)
    assert loss_fn.kl_type == "forward"
    assert loss_fn.mixed_kl_weight == 0.5
    assert not loss_fn.zero_outside_topk

    # Test with custom values
    custom_config = DistillationLossConfig(
        kl_type="reverse",
        mixed_kl_weight=0.3,
        zero_outside_topk=True,
    )
    loss_fn = DistillationLossFn(custom_config)
    assert loss_fn.kl_type == "reverse"
    assert loss_fn.mixed_kl_weight == 0.3
    assert loss_fn.zero_outside_topk


def test_distillation_loss_fn_call():
    """Test DistillationLossFn call interface."""
    data, student_logits = setup_distillation_test_data()

    loss_fn = DistillationLossFn(
        DistillationLossConfig(
            kl_type="forward",
            mixed_kl_weight=0.5,
            zero_outside_topk=False,
        )
    )

    loss_input, data = prepare_loss_input(student_logits, data, loss_fn)
    loss, metrics = loss_fn(
        data=data,
        global_valid_seqs=torch.sum(data["sample_mask"]),
        global_valid_toks=torch.sum(
            data["sample_mask"].unsqueeze(-1) * data["token_mask"]
        ),
        **loss_input,
    )

    # Verify return types
    assert isinstance(loss, torch.Tensor)
    assert isinstance(metrics, dict)

    # Verify loss is scalar
    assert loss.dim() == 0

    # Verify metrics contains expected fields
    expected_fields = ["loss"]
    for field in expected_fields:
        assert field in metrics


# ---------------------------------------------------------------------------
# CrossTokenizerDistillationLossFn — CPU synthetic-tensor coverage for the
# gold path (KL on the exact-mapped common partition + L1 on the uncommon
# tail) and the next-token CE term. Unlike the DistillationLossFn tests
# above, these run on CPU: the gold and CE paths use no GPU-pinned ops, and
# ``group_all_reduce_sum`` falls back to the local sum when torch.distributed
# is not initialized.
# ---------------------------------------------------------------------------

_CT_V_STUDENT = 6
_CT_V_TEACHER = 5
_CT_TOPK = 2
_CT_TEMPERATURE = 2.0


def _write_ct_projection(tmp_path):
    """Dense top-k projection with two strict exact maps (s0->t0, s5->t4).

    Strict exact-map rule: slot-0 weight 1.0 and a ``-1`` sentinel in slot 1.
    The four middle rows are fuzzy (0.7/0.3, both slots real) so they fall in
    the uncommon partition. Result: common student {0, 5} / teacher {0, 4};
    uncommon teacher {1, 2, 3}.
    """
    v_s, v_t, k = _CT_V_STUDENT, _CT_V_TEACHER, _CT_TOPK
    indices = torch.full((v_s, k), -1, dtype=torch.long)
    likelihoods = torch.zeros((v_s, k), dtype=torch.float32)
    indices[0, 0], likelihoods[0, 0] = 0, 1.0
    indices[v_s - 1, 0], likelihoods[v_s - 1, 0] = v_t - 1, 1.0
    for s, (t1, t2) in {1: (1, 2), 2: (2, 3), 3: (3, 1), 4: (1, 3)}.items():
        indices[s, 0], indices[s, 1] = t1, t2
        likelihoods[s, 0], likelihoods[s, 1] = 0.7, 0.3
    path = tmp_path / "ct_projection.pt"
    torch.save({"indices": indices, "likelihoods": likelihoods}, path)
    return str(path)


def _ct_loss_fn(projection_path, *, gold_loss, teacher_weights=(1.0,)):
    # Per-teacher metadata as ``setup`` passes it: parallel lists, one entry
    # per teacher (here a single teacher).
    return CrossTokenizerDistillationLossFn(
        CrossTokenizerDistillationLossConfig(
            gold_loss=gold_loss,
            xtoken_loss=False,
            temperature=_CT_TEMPERATURE,
            vocab_topk=4,
            uncommon_topk=8192,
            reverse_kl=False,
            exact_token_match_only=False,
            kl_loss_weight=1.0,
            ce_loss_scale=1.0,
            dynamic_loss_scaling=False,
            kd_loss_mode="sum",
            alpha=1.0,
            normalize_teacher_by_vocab=False,
        ),
        student_vocab_size=_CT_V_STUDENT,
        projection_matrix_paths=[projection_path],
        teacher_vocab_sizes=[_CT_V_TEACHER],
        teacher_weights=list(teacher_weights),
        teacher_gold_loss=[None],
        teacher_xtoken_loss=[None],
    )


def _ct_gold_data(student_chunk_id, teacher_chunk_id, pair_valid, sample_mask):
    """Flat CT loss data dict the gold path consumes.

    ``_ct_gold_prep`` reads the ``alignment_*`` keys via ``localize_alignment``
    plus ``sample_mask``. ``pair_is_correct`` is unused by the gold path, so
    it is filled with correctly shaped ones.
    """
    b, t_s = student_chunk_id.shape
    max_pairs = pair_valid.shape[1]
    return BatchedDataDict(
        {
            "input_ids": torch.zeros((b, t_s), dtype=torch.long),
            "input_lengths": torch.full((b,), t_s, dtype=torch.long),
            "token_mask": torch.ones((b, t_s)),
            "sample_mask": sample_mask,
            "alignment_pair_valid": pair_valid,
            "alignment_pair_is_correct": torch.ones((b, max_pairs), dtype=torch.bool),
            "alignment_student_chunk_id": student_chunk_id,
            "alignment_teacher_chunk_id": teacher_chunk_id,
        }
    )


def _ct_gold_prep(logits, teacher_logits, data):
    """Mirror ``prepare_loss_input``'s shared prep for the single-rank (no-CP)
    gold path: student logits + localized, next-token-shifted align."""
    student_logits = logits
    align = localize_alignment(data, teacher_seq_len=teacher_logits.shape[1])
    align.student_chunk_id = cp_shift_next(align.student_chunk_id, None, fill=-1)
    align.teacher_chunk_id = cp_shift_next(align.teacher_chunk_id, None, fill=-1)
    return student_logits, align


def test_cross_tokenizer_gold_loss_matches_reference(tmp_path):
    """Gold path == (KL on common + L1 on uncommon) * T**2, with no CE term.

    Independently recomputes ``kl_common`` from the public helpers, pinning
    the next-token shift, chunk averaging, common-index slice, forward-KL
    direction, sample_mask gating, valid-chunk normalization, and the T**2
    combination.
    """
    torch.manual_seed(0)
    path = _write_ct_projection(tmp_path)
    loss_fn = _ct_loss_fn(path, gold_loss=True)

    student_chunk_id = torch.tensor([[0, 0, 1]], dtype=torch.long)
    teacher_chunk_id = torch.tensor([[0, 0, 1]], dtype=torch.long)
    pair_valid = torch.ones((1, 2), dtype=torch.bool)
    sample_mask = torch.tensor([1.0])
    data = _ct_gold_data(student_chunk_id, teacher_chunk_id, pair_valid, sample_mask)

    logits = torch.randn(1, 3, _CT_V_STUDENT)
    teacher_logits = torch.randn(1, 3, _CT_V_TEACHER)

    student_logits, align = _ct_gold_prep(logits, teacher_logits, data)
    loss, kl_common, l1_uncommon, n_valid, _ = loss_fn._compute_gold(
        student_logits,
        teacher_logits,
        align,
        projection_matrix_path=loss_fn.projection_matrix_paths[0],
        teacher_vocab_size=loss_fn.teacher_vocab_sizes[0],
        xtoken_loss=loss_fn.xtoken_loss,
    )

    assert torch.isfinite(loss)
    assert kl_common.item() >= 0.0
    assert l1_uncommon.item() >= 0.0
    assert n_valid.item() == 2

    # Combination + temperature**2 scaling (gold step 6); no CE term.
    T = _CT_TEMPERATURE
    assert torch.allclose(loss, (kl_common + l1_uncommon) * (T * T), atol=1e-6)

    # Reference recompute of kl_common from the public helpers.
    exact = build_exact_token_map(
        path, logits.device, xtoken_loss=False, teacher_vocab_size=_CT_V_TEACHER
    )
    assert exact["common_student"].tolist() == [0, 5]
    assert exact["common_teacher"].tolist() == [0, 4]

    s_lp = torch.log_softmax(logits.float() / T, dim=-1)[:, :-1]
    t_lp = torch.log_softmax(teacher_logits / T, dim=-1)[:, :-1]
    s_chunks, s_sizes = chunk_average_log_probs(s_lp, student_chunk_id[:, 1:], 2)
    t_chunks, t_sizes = chunk_average_log_probs(t_lp, teacher_chunk_id[:, 1:], 2)
    vc = valid_chunk_mask(s_sizes, t_sizes, pair_valid) & sample_mask.bool().unsqueeze(
        -1
    )
    sc = s_chunks[:, :, exact["common_student"]]
    tc = t_chunks[:, :, exact["common_teacher"]]
    per_chunk = (
        torch.nn.functional.kl_div(sc, tc, reduction="none", log_target=True).sum(
            dim=-1
        )
        * vc
    )
    expected_kl_common = per_chunk.sum() / vc.float().sum().clamp(min=1.0)
    assert torch.allclose(kl_common, expected_kl_common, atol=1e-5)


def test_cross_tokenizer_gold_loss_all_samples_masked_is_zero(tmp_path):
    """sample_mask all-zero -> zero loss and zero valid chunks (the gold path
    consults sample_mask, not just the geometric chunk mask)."""
    path = _write_ct_projection(tmp_path)
    loss_fn = _ct_loss_fn(path, gold_loss=True)

    student_chunk_id = torch.tensor([[0, 0, 1]], dtype=torch.long)
    data = _ct_gold_data(
        student_chunk_id,
        student_chunk_id.clone(),
        torch.ones((1, 2), dtype=torch.bool),
        torch.zeros(1),  # every sample masked out
    )
    logits = torch.randn(1, 3, _CT_V_STUDENT)
    teacher_logits = torch.randn(1, 3, _CT_V_TEACHER)

    student_logits, align = _ct_gold_prep(logits, teacher_logits, data)
    loss, _, _, n_valid, _ = loss_fn._compute_gold(
        student_logits,
        teacher_logits,
        align,
        projection_matrix_path=loss_fn.projection_matrix_paths[0],
        teacher_vocab_size=loss_fn.teacher_vocab_sizes[0],
        xtoken_loss=loss_fn.xtoken_loss,
    )
    assert n_valid.item() == 0
    assert torch.equal(loss.detach(), torch.zeros(()))


def test_cross_tokenizer_mismatched_per_teacher_lists_raises(tmp_path):
    """Unequal-length per-teacher lists fail loudly at construction."""
    # Two weights but a single entry in every other per-teacher list.
    with pytest.raises(ValueError, match="per-teacher lists must be equal length"):
        _ct_loss_fn(
            _write_ct_projection(tmp_path), gold_loss=False, teacher_weights=[1.0, 1.0]
        )


def test_cross_tokenizer_ce_uniform_logits_equals_log_vocab(tmp_path):
    """_compute_ce on uniform logits equals log(V_student) per valid token."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    b, t_s = 1, 5
    logits = torch.zeros(b, t_s, _CT_V_STUDENT)  # uniform -> CE == log(V)
    data = BatchedDataDict(
        {
            "input_ids": torch.randint(0, _CT_V_STUDENT, (b, t_s)),
            "token_mask": torch.ones(b, t_s),
            "sample_mask": torch.ones(b),
        }
    )
    gvt = (data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1)).sum()
    ce = loss_fn._compute_ce(logits, data, gvt)
    assert torch.allclose(ce, torch.log(torch.tensor(float(_CT_V_STUDENT))), atol=1e-5)


def test_cross_tokenizer_ce_respects_sample_mask(tmp_path):
    """A masked sample must not contribute to _compute_ce: the B=2 result with
    sample 1 masked equals the CE over sample 0 alone."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    b, t_s = 2, 5
    torch.manual_seed(0)
    logits = torch.randn(b, t_s, _CT_V_STUDENT)
    input_ids = torch.randint(0, _CT_V_STUDENT, (b, t_s))
    token_mask = torch.ones(b, t_s)

    data_masked = BatchedDataDict(
        {
            "input_ids": input_ids,
            "token_mask": token_mask,
            "sample_mask": torch.tensor([1.0, 0.0]),
        }
    )
    gvt_masked = (token_mask[:, 1:] * data_masked["sample_mask"].unsqueeze(-1)).sum()
    ce_masked = loss_fn._compute_ce(logits, data_masked, gvt_masked)

    data_single = BatchedDataDict(
        {
            "input_ids": input_ids[:1],
            "token_mask": token_mask[:1],
            "sample_mask": torch.tensor([1.0]),
        }
    )
    gvt_single = (token_mask[:1, 1:] * data_single["sample_mask"].unsqueeze(-1)).sum()
    ce_single = loss_fn._compute_ce(logits[:1], data_single, gvt_single)

    assert torch.allclose(ce_masked, ce_single, atol=1e-6)


def test_cross_tokenizer_prepare_loss_input_partitions_canonical_ce(
    tmp_path, monkeypatch
):
    """Automodel CP assigns one disjoint canonical CE window to each rank."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    full_logprobs = torch.tensor([[-1.0, -2.0, -3.0]], requires_grad=True)
    token_mask = torch.tensor([[1.0, 1.0, 0.0, 1.0]])
    cp_group = object()
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[0, 1, 2, 3]]),
            "token_mask": token_mask,
            "sample_mask": torch.ones(1),
        }
    )

    monkeypatch.setattr(
        "nemo_rl.algorithms.loss.loss_input.prepare_xtoken_cross_tokenizer_loss_input",
        lambda *args, **kwargs: (torch.empty(0), {}, {}, None, cp_group),
    )
    monkeypatch.setattr(
        "nemo_rl.algorithms.loss.loss_input.get_cp_sharded_next_token_logprobs",
        lambda *args, **kwargs: full_logprobs,
    )
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda group: 1)

    loss_input, prepared_data = prepare_loss_input(
        torch.empty(0),
        data,
        loss_fn,
        context_parallel_group=cp_group,
        cp_sharder=object(),
    )

    torch.testing.assert_close(
        loss_input["student_next_token_logprobs"], torch.tensor([[-3.0, 0.0]])
    )
    torch.testing.assert_close(
        loss_input["student_next_token_mask"], torch.tensor([[1.0, 0.0]])
    )
    assert prepared_data is data


def test_cross_tokenizer_prepare_loss_input_rejects_nondivisible_cp_window(
    tmp_path, monkeypatch
):
    """Automodel CP rejects canonical CE windows that cannot partition evenly."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    next_token_logprobs = torch.tensor(
        [[-1.0, -2.0, -3.0, -4.0, -5.0]], requires_grad=True
    )
    cp_group = object()
    data = BatchedDataDict(
        {
            "input_ids": torch.zeros((1, 6), dtype=torch.long),
            "token_mask": torch.ones((1, 6)),
            "sample_mask": torch.ones(1),
        }
    )

    monkeypatch.setattr(
        "nemo_rl.algorithms.loss.loss_input.prepare_xtoken_cross_tokenizer_loss_input",
        lambda *args, **kwargs: (torch.empty(0), {}, {}, None, cp_group),
    )
    monkeypatch.setattr(
        "nemo_rl.algorithms.loss.loss_input.get_cp_sharded_next_token_logprobs",
        lambda *args, **kwargs: next_token_logprobs,
    )
    monkeypatch.setattr("torch.distributed.get_world_size", lambda group: 4)

    with pytest.raises(ValueError, match=r"sequence_length=6, cp_size=4"):
        prepare_loss_input(
            torch.empty(0),
            data,
            loss_fn,
            context_parallel_group=cp_group,
            cp_sharder=object(),
        )


def test_cross_tokenizer_precomputed_ce_reduces_partitioned_cp_window(
    tmp_path, monkeypatch
):
    """Precomputed CE sums CP-window values while preserving local gradients."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    data = BatchedDataDict({"sample_mask": torch.ones(1)})
    next_token_logprobs = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    next_token_mask = torch.ones_like(next_token_logprobs)
    cp_group = object()
    reduce_calls = []

    def reduce_sum(value, group):
        reduce_calls.append((value.detach().clone(), group))
        return value

    monkeypatch.setattr(
        "nemo_rl.algorithms.loss.cross_tokenizer.projection_based.group_all_reduce_sum_with_grad",
        reduce_sum,
    )

    ce = loss_fn._compute_ce(
        torch.empty(0),
        data,
        torch.tensor(2.0),
        student_next_token_logprobs=next_token_logprobs,
        student_next_token_mask=next_token_mask,
        cp_group=cp_group,
    )

    torch.testing.assert_close(ce, torch.tensor(1.5))
    ce.backward()
    torch.testing.assert_close(
        next_token_logprobs.grad,
        torch.tensor([[-0.5, -0.5]]),
    )
    assert len(reduce_calls) == 1
    torch.testing.assert_close(reduce_calls[0][0], torch.tensor(1.5))
    assert reduce_calls[0][1] is cp_group


def test_cross_tokenizer_partitioned_cp_ce_matches_cp1_value_and_gradient(tmp_path):
    """Summed CP2 CE windows are numerically identical to the CP1 full CE."""
    loss_fn = _ct_loss_fn(_write_ct_projection(tmp_path), gold_loss=False)
    data = BatchedDataDict(
        {
            "token_mask": torch.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
            "sample_mask": torch.tensor([1.0, 0.0]),
        }
    )
    global_valid_toks = torch.tensor(2.0)
    full_mask = data["token_mask"].roll(shifts=-1, dims=1)
    full_mask[:, -1] = 0

    cp1_logprobs = torch.tensor(
        [[-1.0, -2.0, -3.0], [-10.0, -20.0, -30.0]], requires_grad=True
    )
    cp1_loss = loss_fn._compute_ce(
        torch.empty(0),
        data,
        global_valid_toks,
        student_next_token_logprobs=cp1_logprobs,
        student_next_token_mask=full_mask[:, :-1],
        cp_group=None,
    )
    cp1_loss.backward()

    cp2_logprobs = cp1_logprobs.detach().clone().requires_grad_(True)
    cp2_padded = torch.cat([cp2_logprobs, torch.zeros_like(cp2_logprobs[:, :1])], dim=1)
    cp2_local_seq_len = cp2_padded.shape[1] // 2
    cp2_losses = []
    for cp_rank in range(2):
        seq_start = cp_rank * cp2_local_seq_len
        cp2_losses.append(
            loss_fn._compute_ce(
                torch.empty(0),
                data,
                global_valid_toks,
                student_next_token_logprobs=cp2_padded.narrow(
                    1, seq_start, cp2_local_seq_len
                ),
                student_next_token_mask=full_mask.narrow(
                    1, seq_start, cp2_local_seq_len
                ),
                cp_group=None,
            )
        )
    cp2_loss = sum(cp2_losses)
    cp2_loss.backward()

    torch.testing.assert_close(cp2_loss, cp1_loss)
    torch.testing.assert_close(cp2_logprobs.grad, cp1_logprobs.grad)


# ── Metric-normalization advertisement (PR #2683) ─────────────────────────


class TestMetricNormalizationAdvertisement:
    """Losses advertise per-metric global denominators (MetricNormalizer)
    built from the same flags that pick the denominators inside __call__."""

    def test_default_grpo_config(self):
        norms = ClippedPGLossFn(ClippedPGLossConfig()).metric_normalizations
        # loss/KL follow the objective reduction's divisor
        assert norms["loss"] is MetricNormalizer.LOSS_DIVISOR
        assert norms["kl_penalty"] is MetricNormalizer.LOSS_DIVISOR
        assert norms["sampling_importance_ratio"] is MetricNormalizer.TOKENS
        for key in (
            "probs_ratio",
            "probs_ratio_clamped",
            "token_mult_prob_error",
            "token_abs_logprob_error",
            "gen_kl_error",
            "policy_kl_error",
            "js_divergence_error",
            "approx_entropy",
        ):
            assert norms[key] is MetricNormalizer.TOKENS
        # raw counts / local means / extrema are never rescaled
        assert norms["num_valid_samples"] is MetricNormalizer.NONE
        assert norms["positive_nll_loss"] is MetricNormalizer.NONE
        assert norms["probs_ratio_min"] is MetricNormalizer.NONE
        assert norms["probs_ratio_max"] is MetricNormalizer.NONE
        # no TIS configured → the metric is never emitted, so not advertised
        assert "is_oob_ratio" not in norms

    def test_gspo_config_keys_on_sequence_flags(self):
        norms = ClippedPGLossFn(
            ClippedPGLossConfig(
                normalization="sequence_mean",
                sequence_level_importance_ratios=True,
                use_importance_sampling_correction=True,
            )
        ).metric_normalizations
        assert norms["loss"] is MetricNormalizer.LOSS_DIVISOR
        assert norms["kl_penalty"] is MetricNormalizer.LOSS_DIVISOR
        assert norms["sampling_importance_ratio"] is MetricNormalizer.SEQUENCES
        # the always-token diagnostics do NOT follow loss_type
        assert norms["token_mult_prob_error"] is MetricNormalizer.TOKENS
        assert norms["probs_ratio"] is MetricNormalizer.TOKENS

    def test_seq_mask_tis_with_global_token_mean(self):
        """is_oob_ratio keys on the TIS type, not loss_type: seq-mask-tis
        reduces it by global_valid_seqs even under a token-level loss
        (PR #2683 review, F-SEQ)."""
        norms = ClippedPGLossFn(
            ClippedPGLossConfig(
                normalization="global_token_mean",
                use_importance_sampling_correction=True,
                truncated_importance_sampling_type="seq-mask-tis",
                truncated_importance_sampling_ratio=2.0,
                truncated_importance_sampling_ratio_min=0.5,
            )
        ).metric_normalizations
        assert norms["loss"] is MetricNormalizer.LOSS_DIVISOR
        assert norms["is_oob_ratio"] is MetricNormalizer.SEQUENCES

    def test_tis_under_sequence_level_loss_stays_tokens(self):
        """The converse mismatch: tis normalizes is_oob_ratio by tokens even
        when the loss itself is sequence-level."""
        norms = ClippedPGLossFn(
            ClippedPGLossConfig(
                normalization="sequence_mean",
                use_importance_sampling_correction=True,
                truncated_importance_sampling_type="tis",
                truncated_importance_sampling_ratio=2.0,
            )
        ).metric_normalizations
        assert norms["loss"] is MetricNormalizer.LOSS_DIVISOR
        assert norms["is_oob_ratio"] is MetricNormalizer.TOKENS

    def test_nll_loss_advertises_counts_as_none(self):
        norms = NLLLossFn().metric_normalizations
        assert norms["loss"] is MetricNormalizer.TOKENS
        assert norms["num_unmasked_tokens"] is MetricNormalizer.NONE
        assert norms["num_valid_samples"] is MetricNormalizer.NONE

    @pytest.mark.parametrize(
        "normalization,sequence_level_importance_ratios",
        [
            ("global_token_mean", False),
            ("sequence_mean", False),
            ("sequence_mean", True),
        ],
    )
    @pytest.mark.parametrize(
        "correction", [None, "untruncated", "tis", "icepop", "seq-mask-tis"]
    )
    def test_minimal_metrics_preserve_loss_and_drop_diagnostics(
        self,
        normalization: str,
        sequence_level_importance_ratios: bool,
        correction: str | None,
    ) -> None:
        if correction == "seq-mask-tis" and sequence_level_importance_ratios:
            pytest.skip("seq-mask-tis requires token-level importance ratios")
        torch.manual_seed(42)
        data, batch_size, seq_len, _ = _setup_clipped_pg_test_data(
            batch_size=2, seq_len=6, device="cpu"
        )
        data["token_mask"][0, -2:] = 0
        data["sample_mask"][1] = 0
        data["advantages"] = torch.randn(batch_size, seq_len)
        data["prev_logprobs"] = -torch.rand(batch_size, seq_len)
        data["generation_logprobs"] = -torch.rand(batch_size, seq_len)
        curr_logprobs = -torch.rand(batch_size, seq_len - 1)
        global_valid_seqs = data["sample_mask"].sum().float()
        global_valid_toks = (
            (data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1))
            .sum()
            .float()
        )

        config = ClippedPGLossConfig(
            reference_policy_kl_penalty=0.0,
            normalization=normalization,
            sequence_level_importance_ratios=sequence_level_importance_ratios,
            use_importance_sampling_correction=correction is not None,
        )
        if correction in ("tis", "icepop", "seq-mask-tis"):
            config.truncated_importance_sampling_type = correction
            config.truncated_importance_sampling_ratio = 2.0
            config.truncated_importance_sampling_ratio_min = 0.5
        full_loss, full_metrics = ClippedPGLossFn(config)(
            curr_logprobs,
            data,
            global_valid_seqs,
            global_valid_toks,
        )
        minimal_loss_fn = ClippedPGLossFn(
            config.model_copy(update={"metrics_level": "minimal"})
        )
        minimal_loss, minimal_metrics = minimal_loss_fn(
            curr_logprobs,
            data,
            global_valid_seqs,
            global_valid_toks,
        )

        torch.testing.assert_close(full_loss, minimal_loss)
        assert "gen_kl_error" in full_metrics
        assert "gen_kl_error" not in minimal_metrics
        expected_normalizations = {
            "loss": MetricNormalizer.LOSS_DIVISOR,
            "kl_penalty": MetricNormalizer.LOSS_DIVISOR,
            "num_valid_samples": MetricNormalizer.NONE,
            "policy_support_excluded_tokens": MetricNormalizer.NONE,
            "positive_nll_loss": MetricNormalizer.NONE,
            "token_mult_prob_error": MetricNormalizer.TOKENS,
            "gen_prev_logprob_mismatch_tokens": MetricNormalizer.NONE,
            "token_abs_logprob_error": MetricNormalizer.TOKENS,
        }
        if correction is not None:
            expected_normalizations["sampling_importance_ratio"] = (
                MetricNormalizer.SEQUENCES
                if sequence_level_importance_ratios
                else MetricNormalizer.TOKENS
            )
        if correction in ("tis", "icepop", "seq-mask-tis"):
            expected_normalizations["is_oob_ratio"] = (
                MetricNormalizer.SEQUENCES
                if correction == "seq-mask-tis"
                else MetricNormalizer.TOKENS
            )
        assert minimal_metrics.keys() == minimal_loss_fn.metric_normalizations.keys()
        assert minimal_loss_fn.metric_normalizations == expected_normalizations
        for name, value in minimal_metrics.items():
            assert value == pytest.approx(full_metrics[name])
        # Only the first sample's first three next-token positions are valid.
        expected_mismatch = (
            (data["generation_logprobs"][0, 1:4] - data["prev_logprobs"][0, 1:4])
            .abs()
            .exp()
            .mean()
        )
        assert minimal_metrics["token_mult_prob_error"] == pytest.approx(
            expected_mismatch.item()
        )
        expected_abs_diff = (
            (data["generation_logprobs"][0, 1:4] - data["prev_logprobs"][0, 1:4])
            .abs()
            .mean()
        )
        assert minimal_metrics["token_abs_logprob_error"] == pytest.approx(
            expected_abs_diff.item()
        )

    def test_clipped_pg_metrics_use_one_host_transfer(self, monkeypatch):
        stacked_values = ()
        cpu_calls = 0

        class FakeStackedMetrics:
            def cpu(self):
                nonlocal cpu_calls
                cpu_calls += 1
                return self

            def tolist(self):
                return [0.0] * len(stacked_values)

        def fake_stack(values):
            nonlocal stacked_values
            stacked_values = values
            return FakeStackedMetrics()

        monkeypatch.setattr(torch, "stack", fake_stack)
        data, _, _, _ = _setup_clipped_pg_test_data(
            batch_size=2, seq_len=6, device="cpu"
        )
        ClippedPGLossFn(
            ClippedPGLossConfig(
                metrics_level="minimal", reference_policy_kl_penalty=0.0
            )
        )(
            data["prev_logprobs"][:, 1:].clone(),
            data,
            data["sample_mask"].sum().float(),
            (data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1))
            .sum()
            .float(),
        )

        assert len(stacked_values) == 8
        assert cpu_calls == 1

    @pytest.mark.parametrize("metrics_level", ["full", "minimal"])
    def test_torch_compile_is_lazy_pickleable_and_independent_of_metrics(
        self, monkeypatch, metrics_level
    ):
        compile_call = {}

        def fake_compile(fn, **kwargs):
            compile_call["fn"] = fn
            compile_call["kwargs"] = kwargs
            return fn

        monkeypatch.setattr(torch, "compile", fake_compile)
        loss_fn = ClippedPGLossFn(
            ClippedPGLossConfig(
                enable_torch_compile=True,
                metrics_level=metrics_level,
                reference_policy_kl_penalty=0.0,
            )
        )

        assert loss_fn._compiled_actor_objective is None
        assert compile_call == {}

        # Ray serializes the loss before the worker sees it, so compilation
        # must happen lazily after deserialization.
        loss_fn = pickle.loads(pickle.dumps(loss_fn))
        data, _, _, _ = _setup_clipped_pg_test_data(
            batch_size=2, seq_len=6, device="cpu"
        )
        curr_logprobs = data["prev_logprobs"][:, 1:].clone()
        loss_fn(
            curr_logprobs,
            data,
            data["sample_mask"].sum().float(),
            (data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1))
            .sum()
            .float(),
        )

        assert loss_fn._compiled_actor_objective is compile_call["fn"]
        assert compile_call["kwargs"] == {
            "dynamic": True,
            "fullgraph": True,
            "mode": "max-autotune-no-cudagraphs",
        }


@pytest.mark.parametrize("normalization", ["global_token_mean", "sequence_mean"])
def test_split_rescale_matches_sync_normalization(normalization):
    """Metric parity of split-API rescale vs sync normalization.

    Sync path: the loss runs per microbatch with the TRUE global valid
    counts; downstream sums the per-microbatch fragments. Split path: the
    loss runs per microbatch with placeholder global_valid_*=1 (raw sums)
    and the trainer rescales the summed fragments by the advertised
    denominator at finish. The two must agree for every advertised metric
    (PR #2683 review, F-TESTGAP — metric half; uses seq-mask-tis so the
    flag-keyed F-SEQ metrics are exercised too).
    """
    torch.manual_seed(1234)
    cfg = ClippedPGLossConfig(
        normalization=normalization,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="seq-mask-tis",
        truncated_importance_sampling_ratio=1.5,
        truncated_importance_sampling_ratio_min=0.7,
    )
    loss_fn = ClippedPGLossFn(cfg)

    batch_size, seq_len = 4, 8
    microbatches = []
    for _ in range(2):
        data, *_ = _setup_clipped_pg_test_data(
            batch_size=batch_size, seq_len=seq_len, device="cpu"
        )
        data["advantages"] = torch.randn(batch_size, seq_len)
        data["prev_logprobs"] = -torch.rand(batch_size, seq_len)
        data["generation_logprobs"] = -torch.rand(batch_size, seq_len)
        data["reference_policy_logprobs"] = -torch.rand(batch_size, seq_len)
        # drop one sample + a few tokens so the valid counts are non-trivial
        data["sample_mask"] = torch.tensor([1, 1, 1, 0], dtype=torch.int64)
        data["token_mask"][0, -2:] = 0
        logprobs = -torch.rand(batch_size, seq_len - 1)
        microbatches.append((data, logprobs))

    total_seqs = sum(d["sample_mask"].sum() for d, _ in microbatches).float()
    total_toks = sum(
        (d["token_mask"][:, 1:] * d["sample_mask"].unsqueeze(-1)).sum()
        for d, _ in microbatches
    ).float()

    # Sync style: true global counts per call; fragments summed downstream.
    sync_totals: dict[str, float] = {}
    for data, logprobs in microbatches:
        _, metrics = loss_fn(logprobs, data, total_seqs, total_toks)
        for key, value in metrics.items():
            sync_totals[key] = sync_totals.get(key, 0.0) + value

    # Split style: placeholder counts per call; raw sums rescaled at finish
    # by the advertised denominator.
    one = torch.tensor(1.0)
    raw_totals: dict[str, float] = {}
    for data, logprobs in microbatches:
        _, metrics = loss_fn(logprobs, data, one, one)
        for key, value in metrics.items():
            raw_totals[key] = raw_totals.get(key, 0.0) + value

    norms = loss_fn.metric_normalizations
    # Per microbatch: rows 0-2 kept (5 + 7 + 7 response tokens), row 3 dropped.
    assert total_toks.item() == 38.0
    assert total_seqs.item() == 6.0
    denominators = {
        MetricNormalizer.TOKENS: 38.0,
        MetricNormalizer.SEQUENCES: 6.0,
        # The gradient divides by valid tokens or valid sequences.
        MetricNormalizer.LOSS_DIVISOR: 38.0
        if normalization == "global_token_mean"
        else 6.0,
    }
    for key, kind in norms.items():
        if kind is MetricNormalizer.NONE:
            continue  # extrema/counts: identical fragments in both styles
        denom = denominators[kind]
        assert raw_totals[key] / denom == pytest.approx(
            sync_totals[key], rel=1e-5, abs=1e-7
        ), f"metric {key!r} (normalizer={kind}) diverges between sync and split"
    # counts pass through unchanged in both styles
    assert raw_totals["num_valid_samples"] == pytest.approx(
        sync_totals["num_valid_samples"]
    )


# ---------------------------------------------------------------------------
# vocab_parallel_gather_columns / same_tokenizer_topk_kl subset-softmax equivalence
# (issue #3272): the K-subset renormalization cancels the full-vocab
# partition function, so gathering K columns and softmaxing within the
# subset must reproduce the previous full-vocab-log-softmax-then-renorm
# form exactly — values and gradients.
# ---------------------------------------------------------------------------


def test_vocab_parallel_gather_columns_no_tp():
    """No-TP path: plain column slice, upcast to fp32."""
    logits = torch.randn(2, 3, 10, dtype=torch.bfloat16)
    idx = torch.tensor([1, 4, 7])
    out = vocab_parallel_gather_columns(logits, idx, tp_group=None)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, logits[..., idx].float())


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_subset_softmax_matches_full_vocab_reference(temperature):
    """log_softmax_K(logits[..., idx] / T) == full log_softmax -> slice ->
    renorm, for both the forward value and the gradient w.r.t. logits."""
    torch.manual_seed(0)
    batch, seq, vocab, k = 2, 6, 64, 8
    idx = torch.randperm(vocab)[:k].sort().values
    base = torch.randn(batch, seq, vocab)

    # reference: previous full-vocab formulation
    ref_logits = base.clone().requires_grad_(True)
    full = torch.log_softmax(ref_logits.float() / temperature, dim=-1)
    gathered = full[..., idx]
    ref = gathered - torch.logsumexp(gathered, dim=-1, keepdim=True)

    # new: subset softmax over gathered columns
    new_logits = base.clone().requires_grad_(True)
    new = torch.log_softmax(
        vocab_parallel_gather_columns(new_logits, idx, tp_group=None) / temperature,
        dim=-1,
    )

    torch.testing.assert_close(new, ref, atol=1e-6, rtol=1e-6)
    ref.sum().backward()
    new.sum().backward()
    torch.testing.assert_close(new_logits.grad, ref_logits.grad, atol=1e-6, rtol=1e-6)


def test_vocab_parallel_gather_columns_tp_sharded(monkeypatch):
    """TP path via an emulated 2-rank group: running the production code per
    vocab shard and summing (what ``all_reduce(SUM)`` does — each column is
    owned by exactly one rank) must reproduce the full-logits column slice,
    and each shard's backward must receive exactly its own columns' grads."""
    import nemo_rl.distributed.model_utils as mu

    torch.manual_seed(7)
    batch, seq, vocab, k = 2, 5, 32, 6
    full = torch.randn(batch, seq, vocab)
    idx = torch.randperm(vocab)[:k].sort().values
    v_local = vocab // 2
    shards = [
        full[..., :v_local].clone().requires_grad_(True),
        full[..., v_local:].clone().requires_grad_(True),
    ]

    outputs = []
    for rank in (0, 1):
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda g=None: 2)
        monkeypatch.setattr(torch.distributed, "get_rank", lambda g=None, _r=rank: _r)
        monkeypatch.setattr(
            torch.distributed, "all_reduce", lambda t, op=None, group=None: None
        )
        outputs.append(
            mu.vocab_parallel_gather_columns(shards[rank], idx, tp_group=object())
        )
    combined = outputs[0] + outputs[1]

    truth = full[..., idx].float()
    torch.testing.assert_close(combined, truth)

    grad_out = torch.randn_like(combined)
    combined.backward(grad_out)
    ref = full.clone().requires_grad_(True)
    ref[..., idx].float().backward(grad_out)
    torch.testing.assert_close(shards[0].grad, ref.grad[..., :v_local])
    torch.testing.assert_close(shards[1].grad, ref.grad[..., v_local:])


# ---------------------------------------------------------------------------
# Score centering (arXiv:2609.20807)
# ---------------------------------------------------------------------------


def _score_centering_distributions(vocab: int, *, seed: int):
    """Trainer logits z and a sampler q that disagrees with p on a 4-token head.

    The head holds p's two likeliest and two rarest tokens, with sampler masses
    that push p / q out of the TIS band [0.2, 5] on both sides, so truncation is
    active and plain TIS keeps a drift. q's tail is exactly ``rho * p``, the
    paper's top-k tail model, so the centering identity is exact rather than
    approximate.
    """
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(vocab, generator=generator, dtype=torch.float64)
    p = torch.softmax(z, -1)
    order = torch.argsort(p, descending=True)
    head = torch.cat([order[:2], order[-2:]])
    tail = torch.ones(vocab, dtype=torch.bool)
    tail[head] = False
    q = torch.empty_like(p)
    q[head] = torch.tensor([0.02, 0.3, 0.4, 0.1], dtype=torch.float64)
    q[tail] = p[tail] * (1.0 - q[head].sum()) / p[tail].sum()
    ratios = p[head] / q[head]
    assert (ratios > 5.0).any() and (ratios < 0.2).any()
    return z, q, head


def _expected_gradient_under_sampler(loss_fn, z, q, head, advantage=1.0):
    """E_{y ~ q}[grad_z loss(y)] for one generated token with the given advantage."""
    top_k = head.numel()
    expected = torch.zeros_like(z)
    for y in range(z.numel()):
        logits = z.clone().requires_grad_(True)
        logprobs = torch.log_softmax(logits, -1)
        # A two-token row: position 0 is the prompt, position 1 the sampled token.
        data = BatchedDataDict(
            {
                "input_ids": torch.tensor([[0, y]]),
                "advantages": torch.tensor([[0.0, advantage]], dtype=torch.float64),
                # The trainer's own previous log-prob: one optimizer step per batch.
                "prev_logprobs": torch.stack(
                    [torch.zeros(()), logprobs[y].detach()]
                ).unsqueeze(0),
                "generation_logprobs": torch.stack(
                    [torch.zeros(()), q[y].log()]
                ).unsqueeze(0),
                "reference_policy_logprobs": torch.zeros(1, 2, dtype=torch.float64),
                "token_mask": torch.tensor([[0.0, 1.0]], dtype=torch.float64),
                "sample_mask": torch.tensor([1.0], dtype=torch.float64),
                "sampler_topk_logprobs": torch.stack(
                    [torch.zeros(top_k, dtype=torch.float64), q[head].log()]
                ).unsqueeze(0),
            }
        )
        loss, metrics = loss_fn(
            next_token_logprobs=logprobs[y].reshape(1, 1),
            policy_logprobs_at_sampler_topk=logprobs[head].reshape(1, 1, top_k),
            data=data,
            global_valid_seqs=torch.tensor(1.0),
            global_valid_toks=torch.tensor(1.0),
        )
        loss.backward()
        expected += q[y] * logits.grad
    return expected, metrics


@pytest.mark.parametrize("normalization", ["global_token_mean", "sequence_mean"])
@pytest.mark.parametrize("mode", ["off", "is", "tis", "icepop", "adaptive-ppo-clip"])
def test_score_centering_cancels_the_drift_under_the_sampler(mode, normalization):
    """With the switch on, the sampler-expected update is zero under a constant advantage.

    That is the paper's defining property: a constant advantage carries no
    learning signal, and any remaining update is drift toward the sampler.
    """
    z, q, head = _score_centering_distributions(12, seed=0)
    truncated = mode in ("tis", "icepop", "adaptive-ppo-clip")
    common = dict(
        reference_policy_kl_penalty=0.0,
        normalization=normalization,
        use_importance_sampling_correction=mode != "off",
        truncated_importance_sampling_type=mode if truncated else None,
        truncated_importance_sampling_ratio=5.0 if truncated else None,
        truncated_importance_sampling_ratio_min=0.2 if truncated else None,
        # adaptive-ppo-clip requires it; prev_logprobs is the trainer's own, so
        # the other modes' gradients are the same either way.
        force_on_policy_ratio=mode == "adaptive-ppo-clip",
    )
    plain = ClippedPGLossFn(ClippedPGLossConfig(**common))
    centered = ClippedPGLossFn(ClippedPGLossConfig(score_centering=True, **common))

    drift, _ = _expected_gradient_under_sampler(plain, z, q, head)
    if mode != "is":
        assert drift.abs().max() > 1e-3

    cancelled, metrics = _expected_gradient_under_sampler(centered, z, q, head)
    torch.testing.assert_close(cancelled, torch.zeros_like(z), atol=1e-9, rtol=0.0)
    torch.testing.assert_close(
        torch.tensor(metrics["score_centering_head_mass"], dtype=torch.float64),
        q[head].sum(),
    )
    assert "score_centering_head_mass" in centered.metric_normalizations
    assert "score_centering_head_mass" not in plain.metric_normalizations


def _shared_ratio_tail_distributions(tail_ratio: float):
    """Trainer logits z and a sampler q whose tail tokens share one ratio p / q.

    The head holds three tokens with ratios p / q of 80, 5.3 and 0.1, and a
    free token that normalizes q. The tail is exactly ``p / tail_ratio``, the
    paper's top-k tail model, so the whole tail sits at ``1 / rho =
    tail_ratio`` and a ratio filter keeps or drops it whole.
    """
    generator = torch.Generator().manual_seed(18)
    z = torch.randn(16, generator=generator, dtype=torch.float64) * 2.0
    p = torch.softmax(z, -1)
    order = torch.argsort(p, descending=True)
    fixed, free = order[[0, 2, -1]], order[1]
    head = torch.cat([fixed, free.reshape(1)])
    tail = torch.ones(16, dtype=torch.bool)
    tail[head] = False
    q = torch.empty_like(p)
    q[fixed] = p[fixed] / torch.tensor([80.0, 5.3, 0.1], dtype=torch.float64)
    q[tail] = p[tail] / tail_ratio
    q[free] = 1.0 - q[fixed].sum() - q[tail].sum()
    assert q[free] > 0
    return z, q, head


# Ratios against adaptive-ppo-clip's lo = 0.2, hi = 5 + k and outer = 50: the
# head's 80 is dropped for either sign of the advantage, its 5.3 for a positive
# one unless k = 0.5 lifts hi past it, and its 0.1 for a negative one. A tail at
# ratio 60 is dropped for either sign, at 8.0 for a positive advantage, at 0.1
# for a negative one, and at 1.0 never.
@pytest.mark.parametrize("k", [0.0, 0.5])
@pytest.mark.parametrize("tail_ratio", [1.0, 0.1, 8.0, 60.0])
@pytest.mark.parametrize("advantage", [1.0, -1.0], ids=["positive", "negative"])
def test_score_centering_cancels_the_adaptive_ppo_clip_drift(advantage, tail_ratio, k):
    """adaptive-ppo-clip's closed form holds for kept and dropped head ids and tails.

    The filter keeps a token at its raw ratio or drops it by the sign of its
    advantage, with an upper bound the controller moves between steps; the
    centering must follow both, and keep or drop the modeled tail whole.
    """
    z, q, head = _shared_ratio_tail_distributions(tail_ratio)
    common = dict(
        reference_policy_kl_penalty=0.0,
        use_importance_sampling_correction=True,
        truncated_importance_sampling_type="adaptive-ppo-clip",
        truncated_importance_sampling_ratio=5.0,
        truncated_importance_sampling_ratio_min=0.2,
        force_on_policy_ratio=True,
    )
    plain = ClippedPGLossFn(ClippedPGLossConfig(**common))
    centered = ClippedPGLossFn(ClippedPGLossConfig(score_centering=True, **common))
    for loss_fn in (plain, centered):
        loss_fn.set_adaptive_ppo_clip_k(k)

    drift, _ = _expected_gradient_under_sampler(plain, z, q, head, advantage=advantage)
    assert drift.abs().max() > 1e-3

    cancelled, _ = _expected_gradient_under_sampler(
        centered, z, q, head, advantage=advantage
    )
    torch.testing.assert_close(cancelled, torch.zeros_like(z), atol=1e-9, rtol=0.0)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(
            use_importance_sampling_correction=True,
            truncated_importance_sampling_type="seq-mask-tis",
            truncated_importance_sampling_ratio=2.0,
            truncated_importance_sampling_ratio_min=0.5,
        ),
        dict(
            use_importance_sampling_correction=True,
            sequence_level_importance_ratios=True,
            normalization="sequence_mean",
        ),
    ],
)
def test_score_centering_rejects_unsupported_importance_sampling(overrides):
    cfg = ClippedPGLossConfig(
        reference_policy_kl_penalty=0.0, score_centering=True, **overrides
    )
    with pytest.raises(ValueError, match="score_centering"):
        check_common(
            MasterConfig.model_construct(grpo=GRPOConfig(), loss_fn=cfg),
            entrypoint=EntryPoint.GRPO,
        )
