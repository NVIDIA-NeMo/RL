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

"""Unit tests for ChunkedLocalLogprob in get_next_token_logprobs_from_logits."""

from __future__ import annotations

import pytest
import torch

from nemo_rl.distributed.model_utils import get_next_token_logprobs_from_logits


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("chunk_size", [1, 5, 16])
def test_chunked_local_logprob_fwd_bwd_matches_unchunked(
    dtype: torch.dtype,
    chunk_size: int,
) -> None:
    """Chunked local path must match unchunked FP32 log_softmax in both fwd and bwd."""
    torch.manual_seed(2026)
    bsz, seq_len, vocab = 2, 13, 67
    input_ids = torch.randint(0, vocab, (bsz, seq_len), dtype=torch.long)
    grad_weights = torch.randn((bsz, seq_len - 1), dtype=torch.float32)

    logits_ref = torch.randn((bsz, seq_len, vocab), dtype=dtype, requires_grad=True)
    logits_chk = logits_ref.detach().clone().requires_grad_(True)

    lp_ref = get_next_token_logprobs_from_logits(input_ids, logits_ref, chunk_size=None)
    lp_chk = get_next_token_logprobs_from_logits(
        input_ids, logits_chk, chunk_size=chunk_size
    )

    assert lp_chk.dtype == torch.float32
    torch.testing.assert_close(lp_chk, lp_ref, atol=1e-5, rtol=1e-5)

    (lp_ref * grad_weights).sum().backward()
    (lp_chk * grad_weights).sum().backward()

    assert logits_chk.grad is not None and logits_ref.grad is not None
    assert logits_chk.grad.dtype == dtype
    assert float(logits_chk.grad[:, -1, :].abs().max().item()) == 0.0
    atol = 1e-5 if dtype == torch.float32 else 1e-2
    rtol = 1e-5 if dtype == torch.float32 else 1e-2
    torch.testing.assert_close(
        logits_chk.grad.float(), logits_ref.grad.float(), atol=atol, rtol=rtol
    )


def test_select_logprob_backend_fallback_and_validation(monkeypatch) -> None:
    """CPU always selects 'torch'; invalid backend env raises ValueError."""
    from nemo_rl.distributed.logprob_kernels import select_logprob_backend

    cpu = torch.device("cpu")
    monkeypatch.delenv("NRL_LOGPROB_KERNEL_BACKEND", raising=False)
    assert select_logprob_backend(cpu, torch.bfloat16) == "torch"
    monkeypatch.setenv("NRL_LOGPROB_KERNEL_BACKEND", "torch")
    assert select_logprob_backend(cpu, torch.float32) == "torch"
    monkeypatch.setenv("NRL_LOGPROB_KERNEL_BACKEND", "invalid_backend")
    with pytest.raises(ValueError, match="NRL_LOGPROB_KERNEL_BACKEND"):
        select_logprob_backend(cpu, torch.bfloat16)
    monkeypatch.setenv("NRL_LOGPROB_KERNEL_BACKEND", "cutile")
    with pytest.raises(RuntimeError, match="cuda.tile"):
        select_logprob_backend(cpu, torch.bfloat16)
    monkeypatch.setenv("NRL_LOGPROB_KERNEL_BACKEND", "cute")
    with pytest.raises(RuntimeError, match="CuTe DSL"):
        select_logprob_backend(cpu, torch.bfloat16)


def test_select_logprob_backend_auto_prefers_cute_over_cutile(monkeypatch) -> None:
    """Auto dispatch prefers CuTe DSL over cuTile when both are available."""
    import nemo_rl.distributed.logprob_kernels as lk

    monkeypatch.delenv("NRL_LOGPROB_KERNEL_BACKEND", raising=False)
    monkeypatch.setattr(lk, "cute_logprob_available", lambda d, dt: True)
    monkeypatch.setattr(lk, "cutile_logprob_available", lambda d, dt: True)
    assert lk.select_logprob_backend(torch.device("cpu"), torch.bfloat16) == "cute"

    monkeypatch.setattr(lk, "cute_logprob_available", lambda d, dt: False)
    assert lk.select_logprob_backend(torch.device("cpu"), torch.bfloat16) == "cutile"

    monkeypatch.setattr(lk, "cutile_logprob_available", lambda d, dt: False)
    assert lk.select_logprob_backend(torch.device("cpu"), torch.bfloat16) == "torch"


def test_select_cute_vec_alignment() -> None:
    """Vector width dispatch chooses 32B -> 16B -> scalar based on V and pointer alignment."""
    from nemo_rl.distributed.logprob_kernels import _select_cute_vec

    x16 = torch.empty((2, 32), dtype=torch.bfloat16)
    vec16, align16 = _select_cute_vec(x16)
    if x16.data_ptr() % 32 == 0:
        assert (vec16, align16) == (16, 32)
    else:
        assert (vec16, align16) == (8, 16)

    x_odd = torch.empty((2, 137), dtype=torch.bfloat16)
    assert _select_cute_vec(x_odd) == (1, 2)
