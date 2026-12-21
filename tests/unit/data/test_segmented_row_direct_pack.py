import pytest
import torch

from nemo_rl.data.segmented_row import (
    SegmentedRow,
    pack_segmented_rows,
    pad_segmented_rows,
)
from nemo_rl.distributed.model_utils import _get_tokens_on_this_cp_rank


def _reference_megatron_cp_shard(
    dense_routed: torch.Tensor,
    seq_lengths: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_padded: torch.Tensor | None,
    cp_rank: int,
    cp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact reference logic from nemo_rl/models/megatron/data.py:_shard_routed_experts_for_cp."""
    batch_size = seq_lengths.shape[0]
    topk = dense_routed.shape[-1]
    all_routed, cp_routed = [], []
    for b in range(batch_size):
        seq_len = int(seq_lengths[b])
        if cu_seqlens_padded is not None:
            padded_len = int(cu_seqlens_padded[b + 1] - cu_seqlens_padded[b])
        else:
            padded_len = int(cu_seqlens[b + 1] - cu_seqlens[b])
        re = dense_routed[b, :seq_len]
        if padded_len > seq_len:
            default_route = torch.arange(topk, dtype=re.dtype, device=re.device).view(1, 1, topk)
            pad_rows = default_route.expand(padded_len - seq_len, re.shape[1], topk)
            re = torch.cat((re, pad_rows), dim=0)
        all_routed.append(re)
        re_cp = _get_tokens_on_this_cp_rank(re, cp_rank, cp_size, seq_dim=0) if cp_size > 1 else re
        cp_routed.append(re_cp)
    return torch.cat(all_routed, dim=0).unsqueeze(0), torch.cat(cp_routed, dim=0).unsqueeze(0)


def _make_multiturn_rows(lengths, layers=4, topk=4):
    shared_sys = torch.randint(0, 64, (5, layers, topk), dtype=torch.int16)
    rows = []
    for total in lengths:
        rem = total - 5
        if rem <= 0:
            rows.append(SegmentedRow.from_segments([shared_sys[:total]]))
            continue
        t1 = max(1, rem // 3)
        t2 = max(1, rem // 3)
        t3 = rem - t1 - t2
        segs = [shared_sys]
        for sz in (t1, t2, t3):
            if sz > 0:
                segs.append(torch.randint(0, 64, (sz, layers, topk), dtype=torch.int16))
        rows.append(SegmentedRow.from_segments(segs))
    return rows


@pytest.mark.parametrize("cp_size", [1, 2, 4, 8])
def test_pack_segmented_rows_0bit_parity_with_megatron_cp_sharding(cp_size):
    lengths = [13, 7, 29, 16, 41]
    align = cp_size * 2 if cp_size > 1 else 1
    padded_lens = [((n + align - 1) // align) * align for n in lengths]
    cu_seqlens = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32)
    cu_seqlens_padded = torch.tensor([0] + list(torch.tensor(padded_lens).cumsum(0).tolist()), dtype=torch.int32)
    seq_lengths = torch.tensor(lengths, dtype=torch.int32)

    rows = _make_multiturn_rows(lengths, layers=4, topk=4)
    dense = pad_segmented_rows(rows, -1, max(lengths))

    got_full = pack_segmented_rows(rows, seq_lengths, cu_seqlens, cu_seqlens_padded, cp_rank=0, cp_size=1)
    for cp_rank in range(cp_size):
        ref_full, ref_cp = _reference_megatron_cp_shard(
            dense, seq_lengths, cu_seqlens, cu_seqlens_padded, cp_rank=cp_rank, cp_size=cp_size
        )
        got_cp = pack_segmented_rows(rows, seq_lengths, cu_seqlens, cu_seqlens_padded, cp_rank=cp_rank, cp_size=cp_size)
        assert torch.equal(got_cp, ref_cp), f"CP shard mismatch at cp_size={cp_size}, cp_rank={cp_rank}"
        assert torch.equal(got_full, ref_full), f"Full packed mismatch at cp_size={cp_size}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_pack_segmented_rows_pinned_cuda_0bit_parity():
    lengths = [19, 5, 37, 11]
    cp_size = 4
    align = cp_size * 2
    padded_lens = [((n + align - 1) // align) * align for n in lengths]
    cu_seqlens = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0).tolist()), dtype=torch.int32, device="cuda")
    cu_seqlens_padded = torch.tensor([0] + list(torch.tensor(padded_lens).cumsum(0).tolist()), dtype=torch.int32, device="cuda")
    seq_lengths = torch.tensor(lengths, dtype=torch.int32, device="cuda")

    rows = _make_multiturn_rows(lengths, layers=6, topk=4)
    dense_cuda = pad_segmented_rows(rows, -1, max(lengths), pin_memory=True).to("cuda", non_blocking=True)

    for cp_rank in range(cp_size):
        _, ref_cp = _reference_megatron_cp_shard(
            dense_cuda, seq_lengths, cu_seqlens, cu_seqlens_padded, cp_rank=cp_rank, cp_size=cp_size
        )
        got_cp = pack_segmented_rows(
            rows, seq_lengths, cu_seqlens, cu_seqlens_padded,
            cp_rank=cp_rank, cp_size=cp_size, pin_memory=True,
        ).to("cuda", non_blocking=True)
        assert got_cp.device.type == "cuda"
        assert torch.equal(got_cp, ref_cp)
