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

from types import SimpleNamespace

import pytest
import torch

from nemo_rl.algorithms.logits_sampling_utils import (
    TrainingSamplingParams,
    apply_temperature_scaling,
    apply_top_k_top_p,
    need_temperature_scaling,
)
from nemo_rl.algorithms.loss.interfaces import LossInputType
from nemo_rl.algorithms.loss.loss_input import prepare_loss_input
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
    ],
)
@pytest.mark.parametrize("top_k", [None, 5])
def test_apply_top_k_top_p_accepts_noncontiguous_logits(
    device: str, top_k: int | None
) -> None:
    """Top-p filtering should support non-contiguous multi-sequence logits."""
    torch.manual_seed(1234)
    full_logits = torch.randn(2, 6, 17, device=device, dtype=torch.float32)
    logits = full_logits[:, :-1, :]

    assert logits.shape == (2, 5, 17)
    assert logits.stride() == (102, 17, 1)
    assert not logits.is_contiguous()

    filtered_logits, keep_mask = apply_top_k_top_p(logits, top_k=top_k, top_p=0.9)
    reference_logits, reference_mask = apply_top_k_top_p(
        logits.contiguous(), top_k=top_k, top_p=0.9
    )

    assert keep_mask is not None
    assert reference_mask is not None
    assert filtered_logits.shape == logits.shape
    assert filtered_logits.dtype == logits.dtype
    assert filtered_logits.device == logits.device
    assert keep_mask.shape == logits.shape
    assert keep_mask.device == logits.device
    torch.testing.assert_close(filtered_logits, reference_logits, rtol=0, atol=0)
    torch.testing.assert_close(keep_mask, reference_mask, rtol=0, atol=0)


def test_apply_temperature_scaling_preserves_raw_logits_by_default() -> None:
    """Default temperature scaling does not mutate the caller's raw logits."""
    logits = torch.tensor([[[2.0, 4.0, 6.0]]])
    raw_copy = logits.clone()

    assert not need_temperature_scaling(None)
    assert not need_temperature_scaling(TrainingSamplingParams(temperature=1.0))
    assert need_temperature_scaling(TrainingSamplingParams(temperature=0.5))

    same = apply_temperature_scaling(logits, TrainingSamplingParams(temperature=1.0))
    assert same.data_ptr() == logits.data_ptr()

    scaled = apply_temperature_scaling(logits, TrainingSamplingParams(temperature=2.0))
    torch.testing.assert_close(scaled, raw_copy / 2.0)
    torch.testing.assert_close(logits, raw_copy)
    assert scaled.data_ptr() != logits.data_ptr()

    in_place = apply_temperature_scaling(
        logits, TrainingSamplingParams(temperature=2.0), in_place=True
    )
    assert in_place.data_ptr() == logits.data_ptr()
    torch.testing.assert_close(logits, raw_copy / 2.0)


def test_prepare_loss_input_applies_temperature_before_top_p_without_mutating_logits() -> (
    None
):
    """prepare_loss_input scales logits before top-k/top-p and keeps input raw."""
    torch.manual_seed(7)
    logits = torch.randn(2, 5, 16, dtype=torch.float32)
    raw_copy = logits.clone()
    input_ids = torch.randint(0, 16, (2, 5))
    data = BatchedDataDict({"input_ids": input_ids})
    loss_fn = SimpleNamespace(input_type=LossInputType.LOGPROB)
    sampling_params = TrainingSamplingParams(temperature=0.5, top_p=0.8)

    loss_input, _ = prepare_loss_input(
        logits,
        data,
        loss_fn,  # type: ignore[arg-type]
        sampling_params=sampling_params,
    )

    # Caller's raw logits tensor is untouched.
    torch.testing.assert_close(logits, raw_copy)

    # Matches explicit temperature -> top-p -> log_softmax order (vLLM sampler order).
    expected_scaled = raw_copy[:, :-1, :] / 0.5
    expected_filtered, _ = apply_top_k_top_p(expected_scaled, top_k=None, top_p=0.8)
    expected_logprobs = (
        torch.nn.functional.log_softmax(expected_filtered, dim=-1)
        .gather(-1, input_ids[:, 1:].unsqueeze(-1))
        .squeeze(-1)
    )
    torch.testing.assert_close(loss_input["next_token_logprobs"], expected_logprobs)


def test_prepare_loss_input_skips_temperature_for_fused_linear_logprobs() -> None:
    """Precomputed 2D fused linear logprobs must not be divided by temperature."""
    precomputed_logprobs = torch.tensor([[-1.0, -2.0, -3.0, -4.0]])
    data = BatchedDataDict({"input_ids": torch.tensor([[0, 1, 2, 3, 4]])})
    loss_fn = SimpleNamespace(
        input_type=LossInputType.LOGPROB,
        use_fused_linear_logprobs=True,
    )

    loss_input, _ = prepare_loss_input(
        precomputed_logprobs,
        data,
        loss_fn,  # type: ignore[arg-type]
        sampling_params=TrainingSamplingParams(temperature=0.5),
    )

    torch.testing.assert_close(loss_input["next_token_logprobs"], precomputed_logprobs)


def test_prepare_packed_loss_input_reuses_logits_storage_with_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chunked packed loss with reuse_logits_storage scales in-place (no full copy)."""
    from nemo_rl.algorithms.loss import loss_input as loss_input_mod

    seen: dict[str, object] = {}

    def _fake_packed_logprobs(logits, *args, **kwargs):
        seen["logits"] = logits
        seen["reuse_logits_storage"] = kwargs["reuse_logits_storage"]
        return torch.zeros(1, 3)

    monkeypatch.setattr(
        loss_input_mod,
        "from_parallel_logits_to_logprobs_packed_sequences",
        _fake_packed_logprobs,
    )

    # Non-leaf tensor (matching model output in real training)
    base = torch.ones(1, 4, 8, dtype=torch.bfloat16, requires_grad=True)
    logits = base * 3.0
    raw_ptr = logits.data_ptr()
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2, 3, 4]]),
            "cu_seqlens": torch.tensor([0, 4], dtype=torch.int32),
        }
    )
    loss_fn = SimpleNamespace(input_type=LossInputType.LOGPROB)

    loss_input_mod.prepare_packed_loss_input(
        logits,
        data,
        loss_fn,  # type: ignore[arg-type]
        cu_seqlens_q=(0, 4),
        cu_seqlens_q_padded=(0, 4),
        vocab_parallel_rank=0,
        vocab_parallel_group=object(),  # type: ignore[arg-type]
        sampling_params=TrainingSamplingParams(temperature=1.5),
        chunk_size=2,
        reuse_logits_storage=True,
    )

    assert seen["reuse_logits_storage"] is True
    assert seen["logits"] is logits
    assert logits.data_ptr() == raw_ptr
    torch.testing.assert_close(logits.detach(), torch.full_like(logits, 2.0))
