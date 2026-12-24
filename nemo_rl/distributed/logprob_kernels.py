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

"""Optional fused single-pass online-softmax logprob kernels (CuTe DSL >= 4.6, cuTile).

Used by :class:`nemo_rl.distributed.model_utils.ChunkedLocalLogprob` to avoid
materializing intermediate FP32 ``[chunk, V]`` buffers and multi-pass HBM traffic
during RL logprob forward and backward passes. Falls back cleanly to chunked
PyTorch when neither optional kernel backend is available.

Override backend selection via ``NRL_LOGPROB_KERNEL_BACKEND``:
``auto`` (default) | ``cute`` | ``cutile`` | ``torch``.
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any, Callable, Literal

import torch

BackendName = Literal["cute", "cutile", "torch"]

_LOG2E = 1.0 / math.log(2.0)
_LN2 = math.log(2.0)
_NEG_LARGE = -3.4028234663852886e38

# --- Optional CuTe DSL (public nvidia-cutlass-dsl >= 4.6) detection ---
try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
    from cutlass.utils import SmemAllocator

    _HAS_CUTE = (
        hasattr(cute, "kernel")
        and hasattr(cute, "compile")
        and hasattr(cute, "arch")
        and hasattr(cute.arch, "barrier")
        and hasattr(cute.arch, "shuffle_sync_bfly")
    )
except Exception:
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    make_fake_compact_tensor = None  # type: ignore[assignment]
    make_fake_stream = None  # type: ignore[assignment]
    SmemAllocator = None  # type: ignore[assignment]
    _HAS_CUTE = False

# --- Optional cuTile (cuda.tile) detection ---
try:
    import cuda.tile as ct

    _HAS_CUTILE = hasattr(ct, "kernel") and hasattr(ct, "launch")
except Exception:
    ct = None  # type: ignore[assignment]
    _HAS_CUTILE = False

_CUTE_THREADS = 256
_CUTE_WARP_SIZE = 32
_CUTE_NUM_WARPS = _CUTE_THREADS // _CUTE_WARP_SIZE
_CUTE_VEC = 8
_CUTE_CTA_SPAN = _CUTE_THREADS * _CUTE_VEC  # 2048 elements per CTA

_CUTILE_BLOCK_SIZE = 4096

_CUTE_LOCK = threading.Lock()
_CUTE_FWD_CACHE: dict[tuple[str, str], Callable[..., Any]] = {}
_CUTE_BWD_CACHE: dict[tuple[str, str], Callable[..., Any]] = {}


def _device_arch_key(device: torch.device) -> str:
    env_arch = os.environ.get("CUTE_DSL_ARCH", "").strip()
    if env_arch:
        return env_arch
    try:
        major, minor = torch.cuda.get_device_capability(device)
        return f"sm_{major}{minor}"
    except Exception:
        return "cuda"


def cute_logprob_available(device: torch.device, dtype: torch.dtype) -> bool:
    """Return True when public CuTe DSL fused logprob kernels can run on ``device``/``dtype``."""
    if not _HAS_CUTE or device.type != "cuda":
        return False
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 9
    except Exception:
        return False


def cutile_logprob_available(device: torch.device, dtype: torch.dtype) -> bool:
    """Return True when cuTile fused logprob kernels can run on ``device``/``dtype``."""
    if not _HAS_CUTILE or device.type != "cuda":
        return False
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 10
    except Exception:
        return False


def select_logprob_backend(device: torch.device, dtype: torch.dtype) -> BackendName:
    """Select the active kernel backend for :class:`ChunkedLocalLogprob`."""
    override = os.environ.get("NRL_LOGPROB_KERNEL_BACKEND", "auto").strip().lower()
    if override == "torch":
        return "torch"
    if override == "cute":
        if not cute_logprob_available(device, dtype):
            raise RuntimeError(
                f"NRL_LOGPROB_KERNEL_BACKEND=cute requested, but CuTe DSL "
                f"is unavailable for device={device}, dtype={dtype}."
            )
        return "cute"
    if override == "cutile":
        if not cutile_logprob_available(device, dtype):
            raise RuntimeError(
                f"NRL_LOGPROB_KERNEL_BACKEND=cutile requested, but cuda.tile "
                f"is unavailable for device={device}, dtype={dtype}."
            )
        return "cutile"
    if override != "auto":
        raise ValueError(
            "NRL_LOGPROB_KERNEL_BACKEND must be 'auto', 'cute', 'cutile', or 'torch', "
            f"got {override!r}."
        )
    if cutile_logprob_available(device, dtype):
        return "cutile"
    if cute_logprob_available(device, dtype):
        return "cute"
    return "torch"


# ---------------------------------------------------------------------------
# Backend 1: Public CuTe DSL (nvidia-cutlass-dsl >= 4.6) online-softmax kernels
# ---------------------------------------------------------------------------

if _HAS_CUTE:

    @cute.jit
    def _cute_exp_f32(x: cutlass.Float32) -> cutlass.Float32:
        return cute.math.exp2(x * cutlass.Float32(_LOG2E), fastmath=False)

    @cute.kernel
    def _cute_online_logprob_fwd_kernel(
        Logits: cute.Tensor,
        Targets: cute.Tensor,
        LP: cute.Tensor,
        LSE: cute.Tensor,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()

        V = Logits.shape[1]
        warp_id = tidx // _CUTE_WARP_SIZE
        lane = tidx % _CUTE_WARP_SIZE

        smem = SmemAllocator()
        m_smem = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_CUTE_NUM_WARPS,)), byte_alignment=16
        )
        d_smem = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout((_CUTE_NUM_WARPS,)), byte_alignment=16
        )

        m_local = cutlass.Float32(_NEG_LARGE)
        d_local = cutlass.Float32(0.0)

        # Vectorized 8-wide loads when V is divisible by 8 (true for all standard LLM vocabs).
        if (V % _CUTE_VEC) == cutlass.Int32(0):
            g_tiled = cute.zipped_divide(Logits, (1, _CUTE_VEC))
            num_vecs = V // _CUTE_VEC
            vec_idx = tidx
            while vec_idx < num_vecs:
                g_vec = g_tiled[((0, None), (row, vec_idx))]
                r_vec = cute.make_rmem_tensor(
                    cute.make_layout((_CUTE_VEC,)), Logits.element_type
                )
                cute.autovec_copy(g_vec, r_vec)
                vals = r_vec.load().to(cutlass.Float32)
                vx = vals[0]
                for j in cutlass.range_constexpr(1, _CUTE_VEC):
                    vx = cute.arch.fmax(vx, vals[j])
                m_new = cute.arch.fmax(m_local, vx)
                d_local = d_local * _cute_exp_f32(m_local - m_new)
                m_local = m_new
                for j in cutlass.range_constexpr(_CUTE_VEC):
                    d_local = d_local + _cute_exp_f32(vals[j] - m_local)
                vec_idx = vec_idx + _CUTE_THREADS
        else:
            col = tidx
            while col < V:
                tv_f = cutlass.Float32(Logits[row, col])
                m_new = cute.arch.fmax(m_local, tv_f)
                d_local = d_local * _cute_exp_f32(m_local - m_new) + _cute_exp_f32(
                    tv_f - m_new
                )
                m_local = m_new
                col = col + _CUTE_THREADS

        for shift in cutlass.range_constexpr(5):
            off: cutlass.Constexpr[int] = 16 >> shift
            om = cute.arch.shuffle_sync_bfly(m_local, offset=off)
            od = cute.arch.shuffle_sync_bfly(d_local, offset=off)
            m_new = cute.arch.fmax(m_local, om)
            d_local = d_local * _cute_exp_f32(m_local - m_new) + od * _cute_exp_f32(
                om - m_new
            )
            m_local = m_new

        if lane == cutlass.Int32(0):
            m_smem[warp_id] = m_local
            d_smem[warp_id] = d_local
        cute.arch.barrier()

        if tidx == cutlass.Int32(0):
            row_m = m_smem[0]
            row_d = d_smem[0]
            for w in cutlass.range_constexpr(1, _CUTE_NUM_WARPS):
                om = m_smem[w]
                od = d_smem[w]
                m_new = cute.arch.fmax(row_m, om)
                row_d = row_d * _cute_exp_f32(row_m - m_new) + od * _cute_exp_f32(
                    om - m_new
                )
                row_m = m_new
            row_lse = row_m + cute.math.log2(row_d, fastmath=False) * cutlass.Float32(
                _LN2
            )
            tgt = cutlass.Int32(Targets[row])
            tgt_f = cutlass.Float32(Logits[row, tgt])
            LSE[row] = row_lse
            LP[row] = tgt_f - row_lse

    @cute.jit
    def _cute_host_fwd(
        Logits: cute.Tensor,
        Targets: cute.Tensor,
        LP: cute.Tensor,
        LSE: cute.Tensor,
        stream,
    ) -> None:
        M = Logits.shape[0]
        _cute_online_logprob_fwd_kernel(Logits, Targets, LP, LSE).launch(
            grid=(M, 1, 1), block=(_CUTE_THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def _cute_online_logprob_bwd_kernel(
        Logits: cute.Tensor,
        Targets: cute.Tensor,
        LSE: cute.Tensor,
        GradOut: cute.Tensor,
        DLogits: cute.Tensor,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, row, _ = cute.arch.block_idx()

        V = Logits.shape[1]
        col = bidx * _CUTE_CTA_SPAN + tidx * _CUTE_VEC
        if col < V:
            row_lse = LSE[row]
            g = GradOut[row]
            tgt = cutlass.Int32(Targets[row])

            if (V % _CUTE_VEC) == cutlass.Int32(0) and col + _CUTE_VEC <= V:
                vec_idx = bidx * _CUTE_THREADS + tidx
                g_in = cute.zipped_divide(Logits, (1, _CUTE_VEC))[
                    ((0, None), (row, vec_idx))
                ]
                g_out = cute.zipped_divide(DLogits, (1, _CUTE_VEC))[
                    ((0, None), (row, vec_idx))
                ]
                r_in = cute.make_rmem_tensor(
                    cute.make_layout((_CUTE_VEC,)), Logits.element_type
                )
                r_out_f32 = cute.make_rmem_tensor(
                    cute.make_layout((_CUTE_VEC,)), cutlass.Float32
                )
                cute.autovec_copy(g_in, r_in)
                vals = r_in.load().to(cutlass.Float32)
                for j in cutlass.range_constexpr(_CUTE_VEC):
                    ind = (
                        cutlass.Float32(1.0)
                        if (col + j == tgt)
                        else cutlass.Float32(0.0)
                    )
                    r_out_f32[j] = g * (ind - _cute_exp_f32(vals[j] - row_lse))
                r_out = cute.make_rmem_tensor(
                    cute.make_layout((_CUTE_VEC,)), DLogits.element_type
                )
                r_out.store(r_out_f32.load().to(DLogits.element_type))
                cute.autovec_copy(r_out, g_out)
            else:
                for j in cutlass.range_constexpr(_CUTE_VEC):
                    cj = col + j
                    if cj < V:
                        val_f = cutlass.Float32(Logits[row, cj])
                        ind = (
                            cutlass.Float32(1.0)
                            if (cj == tgt)
                            else cutlass.Float32(0.0)
                        )
                        dj = g * (ind - _cute_exp_f32(val_f - row_lse))
                        DLogits[row, cj] = DLogits.element_type(dj)

    @cute.jit
    def _cute_host_bwd(
        Logits: cute.Tensor,
        Targets: cute.Tensor,
        LSE: cute.Tensor,
        GradOut: cute.Tensor,
        DLogits: cute.Tensor,
        stream,
    ) -> None:
        M = Logits.shape[0]
        V = Logits.shape[1]
        grid_x = (V + _CUTE_CTA_SPAN - 1) // _CUTE_CTA_SPAN
        _cute_online_logprob_bwd_kernel(Logits, Targets, LSE, GradOut, DLogits).launch(
            grid=(grid_x, M, 1), block=(_CUTE_THREADS, 1, 1), stream=stream
        )


def _torch_to_cute_dtype(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    return cutlass.Float32


def _get_cute_fwd(dtype: torch.dtype, device: torch.device) -> Callable[..., Any]:
    key = (str(dtype), _device_arch_key(device))
    fn = _CUTE_FWD_CACHE.get(key)
    if fn is None:
        with _CUTE_LOCK:
            fn = _CUTE_FWD_CACHE.get(key)
            if fn is None:
                sym_m, sym_v = cute.sym_int32(), cute.sym_int32()
                dt = _torch_to_cute_dtype(dtype)
                fn = cute.compile(
                    _cute_host_fwd,
                    make_fake_compact_tensor(
                        dt, (sym_m, sym_v), stride_order=(1, 0), assumed_align=16
                    ),
                    make_fake_compact_tensor(
                        cutlass.Int64, (sym_m,), stride_order=(0,), assumed_align=8
                    ),
                    make_fake_compact_tensor(
                        cutlass.Float32, (sym_m,), stride_order=(0,), assumed_align=4
                    ),
                    make_fake_compact_tensor(
                        cutlass.Float32, (sym_m,), stride_order=(0,), assumed_align=4
                    ),
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    options="--enable-tvm-ffi",
                )
                _CUTE_FWD_CACHE[key] = fn
    return fn


def _get_cute_bwd(dtype: torch.dtype, device: torch.device) -> Callable[..., Any]:
    key = (str(dtype), _device_arch_key(device))
    fn = _CUTE_BWD_CACHE.get(key)
    if fn is None:
        with _CUTE_LOCK:
            fn = _CUTE_BWD_CACHE.get(key)
            if fn is None:
                sym_m, sym_v = cute.sym_int32(), cute.sym_int32()
                dt = _torch_to_cute_dtype(dtype)
                fn = cute.compile(
                    _cute_host_bwd,
                    make_fake_compact_tensor(
                        dt, (sym_m, sym_v), stride_order=(1, 0), assumed_align=16
                    ),
                    make_fake_compact_tensor(
                        cutlass.Int64, (sym_m,), stride_order=(0,), assumed_align=8
                    ),
                    make_fake_compact_tensor(
                        cutlass.Float32, (sym_m,), stride_order=(0,), assumed_align=4
                    ),
                    make_fake_compact_tensor(
                        cutlass.Float32, (sym_m,), stride_order=(0,), assumed_align=4
                    ),
                    make_fake_compact_tensor(
                        dt, (sym_m, sym_v), stride_order=(1, 0), assumed_align=16
                    ),
                    make_fake_stream(use_tvm_ffi_env_stream=True),
                    options="--enable-tvm-ffi",
                )
                _CUTE_BWD_CACHE[key] = fn
    return fn


def online_logprob_fwd_cute(
    logits_2d: torch.Tensor,
    targets_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = logits_2d.detach().contiguous()
    t = targets_1d.detach().to(dtype=torch.int64, device=x.device).contiguous()
    m = int(x.shape[0])
    out_lp = torch.empty((m,), dtype=torch.float32, device=x.device)
    out_lse = torch.empty((m,), dtype=torch.float32, device=x.device)
    if m > 0:
        _get_cute_fwd(x.dtype, x.device)(x, t, out_lp, out_lse)
    return out_lp, out_lse


def online_logprob_bwd_cute(
    logits_2d: torch.Tensor,
    targets_1d: torch.Tensor,
    lse_1d: torch.Tensor,
    grad_out_1d: torch.Tensor,
) -> torch.Tensor:
    x = logits_2d.detach().contiguous()
    t = targets_1d.detach().to(dtype=torch.int64, device=x.device).contiguous()
    lse = lse_1d.detach().to(dtype=torch.float32, device=x.device).contiguous()
    g = grad_out_1d.detach().to(dtype=torch.float32, device=x.device).contiguous()
    dlogits = torch.empty_like(x)
    if int(x.shape[0]) > 0:
        _get_cute_bwd(x.dtype, x.device)(x, t, lse, g, dlogits)
    return dlogits


# ---------------------------------------------------------------------------
# Backend 2: cuTile (cuda.tile) single-pass TMA online-softmax fwd + 2D bwd
# ---------------------------------------------------------------------------

if _HAS_CUTILE:

    @ct.kernel(occupancy=2)
    def _cutile_online_logprob_fwd_kernel(
        logits,
        targets,
        out_lp,
        out_lse,
        num_tiles: ct.Constant[int],
        BLOCK_SIZE: ct.Constant[int],
    ):
        row = ct.bid(0)
        m = ct.full((1,), -math.inf, dtype=ct.float32)
        d = ct.full((1,), 0.0, dtype=ct.float32)

        for tile_idx in range(num_tiles):
            x = ct.astype(
                ct.load(
                    logits,
                    index=(row, tile_idx),
                    shape=(1, BLOCK_SIZE),
                    padding_mode=ct.PaddingMode.NEG_INF,
                ).reshape((BLOCK_SIZE,)),
                ct.float32,
            )
            m_tile = ct.max(x, 0, keepdims=True)
            m_new = ct.maximum(m, m_tile)
            d = d * ct.exp2((m - m_new) * _LOG2E) + ct.sum(
                ct.exp2((x - m_new) * _LOG2E), 0, keepdims=True
            )
            m = m_new

        lse = m + ct.log(d)
        tgt = ct.gather(targets, (row,), check_bounds=False)
        tgt_val = ct.astype(
            ct.gather(logits, (row, tgt), check_bounds=False), ct.float32
        )
        ct.scatter(out_lse, (row,), lse.reshape(()), check_bounds=False)
        ct.scatter(out_lp, (row,), tgt_val - lse.reshape(()), check_bounds=False)

    @ct.kernel(occupancy=4)
    def _cutile_online_logprob_bwd_kernel(
        logits,
        targets,
        lse,
        grad_out,
        dlogits,
        BLOCK_SIZE: ct.Constant[int],
    ):
        tile_idx = ct.bid(0)
        row = ct.bid(1)
        cols = tile_idx * BLOCK_SIZE + ct.arange(BLOCK_SIZE, dtype=ct.int32)
        x = ct.astype(
            ct.load(
                logits,
                index=(row, tile_idx),
                shape=(1, BLOCK_SIZE),
                padding_mode=ct.PaddingMode.NEG_INF,
            ).reshape((BLOCK_SIZE,)),
            ct.float32,
        )
        row_lse = ct.gather(lse, (row,), check_bounds=False)
        g = ct.gather(grad_out, (row,), check_bounds=False)
        tgt = ct.astype(ct.gather(targets, (row,), check_bounds=False), ct.int32)
        probs = ct.exp2((x - row_lse) * _LOG2E)
        is_tgt = ct.astype(ct.equal(cols, tgt), ct.float32)
        dx = g * (is_tgt - probs)
        ct.scatter(
            dlogits,
            (row, cols),
            ct.astype(dx, dlogits.dtype),
            check_bounds=True,
        )


def online_logprob_fwd_cutile(
    logits_2d: torch.Tensor,
    targets_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = logits_2d.detach().contiguous()
    t = targets_1d.detach().to(dtype=torch.int64, device=x.device).contiguous()
    m, v = int(x.shape[0]), int(x.shape[1])
    out_lp = torch.empty((m,), dtype=torch.float32, device=x.device)
    out_lse = torch.empty((m,), dtype=torch.float32, device=x.device)
    if m > 0:
        num_tiles = (v + _CUTILE_BLOCK_SIZE - 1) // _CUTILE_BLOCK_SIZE
        ct.launch(
            torch.cuda.current_stream(x.device),
            (m, 1, 1),
            _cutile_online_logprob_fwd_kernel,
            (x, t, out_lp, out_lse, num_tiles, _CUTILE_BLOCK_SIZE),
        )
    return out_lp, out_lse


def online_logprob_bwd_cutile(
    logits_2d: torch.Tensor,
    targets_1d: torch.Tensor,
    lse_1d: torch.Tensor,
    grad_out_1d: torch.Tensor,
) -> torch.Tensor:
    x = logits_2d.detach().contiguous()
    t = targets_1d.detach().to(dtype=torch.int64, device=x.device).contiguous()
    lse = lse_1d.detach().to(dtype=torch.float32, device=x.device).contiguous()
    g = grad_out_1d.detach().to(dtype=torch.float32, device=x.device).contiguous()
    m, v = int(x.shape[0]), int(x.shape[1])
    dlogits = torch.empty_like(x)
    if m > 0:
        num_tiles = (v + _CUTILE_BLOCK_SIZE - 1) // _CUTILE_BLOCK_SIZE
        ct.launch(
            torch.cuda.current_stream(x.device),
            (num_tiles, m, 1),
            _cutile_online_logprob_bwd_kernel,
            (x, t, lse, g, dlogits, _CUTILE_BLOCK_SIZE),
        )
    return dlogits
