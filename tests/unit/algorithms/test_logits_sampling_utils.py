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

import pytest
import torch

from nemo_rl.algorithms.logits_sampling_utils import apply_top_k_top_p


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("top_k,top_p", [(1, 0.9), (5, 0.95), (20, 0.95), (20, 0.5)])
def test_topk_topp_fast_path_matches_full_sort_reference(
    dtype: torch.dtype, top_k: int, top_p: float
) -> None:
    """O(K) top-k + top-p path must match the full-vocab sort reference across dtypes."""
    from nemo_rl.algorithms.logits_sampling_utils import _sort_top_k_top_p_chunk

    torch.manual_seed(2026)
    logits = torch.randn(16, 257, dtype=dtype)
    fast_logits, fast_mask = apply_top_k_top_p(
        logits, top_k=top_k, top_p=top_p, chunk_size=7
    )
    ref_logits, ref_mask = _sort_top_k_top_p_chunk(logits, top_k=top_k, top_p=top_p)

    assert fast_mask is not None
    assert fast_logits.dtype == dtype
    torch.testing.assert_close(fast_mask, ref_mask, rtol=0, atol=0)
    torch.testing.assert_close(fast_logits, ref_logits, rtol=0, atol=0, equal_nan=True)


def test_topk_topp_fast_path_handles_boundary_ties_and_all_equal_rows() -> None:
    """Rows with ties at the k-th threshold must fall back to exact full-sort parity."""
    from nemo_rl.algorithms.logits_sampling_utils import _sort_top_k_top_p_chunk

    logits = torch.tensor(
        [
            [5.0, 4.0, 3.0, 3.0, 3.0, 1.0, 0.0],  # 3-way tie at k=3 boundary
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],  # all equal
            [9.0, 8.0, 7.0, 6.0, 1.0, 0.0, -1.0],  # strictly distinct (fast path)
        ],
        dtype=torch.float32,
    )
    fast_logits, fast_mask = apply_top_k_top_p(logits, top_k=3, top_p=0.95)
    ref_logits, ref_mask = _sort_top_k_top_p_chunk(logits, top_k=3, top_p=0.95)

    assert fast_mask is not None
    torch.testing.assert_close(fast_mask, ref_mask, rtol=0, atol=0)
    torch.testing.assert_close(fast_logits, ref_logits, rtol=0, atol=0)


def test_topk_topp_autograd_backward_masks_filtered_gradients() -> None:
    """Backward pass must zero gradients strictly on filtered-out tokens."""
    torch.manual_seed(7)
    logits = torch.randn(4, 64, dtype=torch.float32, requires_grad=True)
    filtered, keep_mask = apply_top_k_top_p(logits, top_k=8, top_p=0.9)
    assert keep_mask is not None
    log_probs = torch.log_softmax(filtered, dim=-1)
    # Pick the argmax (guaranteed kept) to form a finite scalar loss.
    targets = logits.detach().argmax(dim=-1, keepdim=True)
    loss = -log_probs.gather(-1, targets).mean()
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert (logits.grad[~keep_mask] == 0.0).all()
    assert logits.grad[keep_mask].abs().sum().item() > 0.0
