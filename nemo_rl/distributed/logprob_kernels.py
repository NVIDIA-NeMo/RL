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

"""Fused single-pass online-softmax logprob forward/backward GPU kernels.

Provides optional accelerated backends for :class:`ChunkedLocalLogprob` so
non-TP local logprob computation avoids materializing any ``[B, S, V]`` FP32
probability tensor while running at full single-pass memory bandwidth:

- **CuTe DSL** (``nvidia-cutlass-dsl >= 4.6``, public API: ``SmemAllocator``,
  ``cute.zipped_divide``, ``cute.autovec_copy``, ``cute.math.exp2(..., fastmath=True)``,
  register ping-pong software pipelining, 256-bit/128-bit vector loads/stores,
  and zero-spill backward target fixup).
- **cuTile** (``cuda.tile`` on Blackwell+ / CUDA 13.1+).
- **PyTorch fallback** (always available, chunked FP32 logsumexp).

Backend selection can be overridden with ``NRL_LOGPROB_KERNEL_BACKEND``
(``auto`` | ``cute`` | ``cutile`` | ``torch``).
"""

import math
import os
import threading
from typing import Any, Callable

import torch

_LOG2E = 1.0 / math.log(2.0)
_LN2 = math.log(2.0)
_NEG_LARGE = -3.4028234663852886e38

_CUTE_THREADS = 256
_CUTE_WARP_SIZE = 32
_CUTE_NUM_WARPS = _CUTE_THREADS // _CUTE_WARP_SIZE
_CUTE_BWD_CTA_SPAN = 32768  # 32K elems/CTA -> 8 steady-state ping-pong tiles at VEC=16

_CUTILE_BLOCK_SIZE = 4096

_CUTE_LOCK = threading.Lock()
_CUTE_FWD_CACHE: dict[tuple[str, str, int], Callable[..., Any]] = {}
_CUTE_BWD_CACHE: dict[tuple[str, str, int], Callable[..., Any]] = {}


def _device_arch_key(device: torch.device) -> str:
    env_arch = os.environ.get("CUTE_DSL_ARCH", "").strip()
    if env_arch:
        return env_arch
    try:
        major, minor = torch.cuda.get_device_capability(device)
        return f"sm_{major}{minor}"
    except Exception:
        return "cuda"


def _supported_dtype(dtype: torch.dtype) -> bool:
    return dtype in (torch.bfloat16, torch.float16, torch.float32)


def _select_cute_vec(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> tuple[int, int]:
    """Choose the widest aligned vector width (32B -> 16B -> scalar) for ``x``."""
    v = int(x.shape[1])
    elem_bytes = int(x.element_size())
    x_ptr = int(x.data_ptr())
    out_ptr = int(out.data_ptr()) if out is not None else 0

    for align_bytes in (32, 16):
        vec = align_bytes // elem_bytes
        if (
            vec >= 4
            and (v % vec) == 0
            and (x_ptr % align_bytes) == 0
            and (out_ptr % align_bytes) == 0
        ):
            return vec, align_bytes
    return 1, elem_bytes


try:
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor
    from cutlass.utils import SmemAllocator

    _HAS_CUTE = hasattr(cute, "autovec_copy") and hasattr(cute, "zipped_divide")
except Exception:  # pragma: no cover - optional runtime dependency
    cutlass = None  # type: ignore[assignment]
    cute = None  # type: ignore[assignment]
    make_fake_compact_tensor = None  # type: ignore[assignment]
    SmemAllocator = None  # type: ignore[assignment]
    _HAS_CUTE = False

try:
    import cuda.tile as ct

    _HAS_CUTILE = True
except Exception:  # pragma: no cover - optional runtime dependency
    ct = None  # type: ignore[assignment]
    _HAS_CUTILE = False


if _HAS_CUTE:

    @cute.jit
    def _cute_exp2_fast(x: cutlass.Float32) -> cutlass.Float32:
        return cute.math.exp2(x, fastmath=True)

    @cute.kernel
    def _cute_online_logprob_fwd_kernel(
        Logits: cute.Tensor,
        Targets: cute.Tensor,
        LP: cute.Tensor,
        LSE: cute.Tensor,
        VEC: cutlass.Constexpr,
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
        log2e = cutlass.Float32(_LOG2E)

        if cutlass.const_expr(VEC > 1):
            g_tiled = cute.zipped_divide(Logits, (1, VEC))
            num_vecs = V // VEC

            # Ping-pong register software pipeline: issue next LDG.256/LDG.128
            # before executing fmax + MUFU.EX2 on the current vector.
            r0 = cute.make_rmem_tensor(cute.make_layout((VEC,)), Logits.element_type)
            r1 = cute.make_rmem_tensor(cute.make_layout((VEC,)), Logits.element_type)

            vi = tidx
            if vi < num_vecs:
                cute.autovec_copy(g_tiled[((0, None), (row, vi))], r0)
                vi = vi + _CUTE_THREADS

                while vi + _CUTE_THREADS < num_vecs:
                    cute.autovec_copy(g_tiled[((0, None), (row, vi))], r1)
                    vals0 = r0.load().to(cutlass.Float32)
                    vx0 = vals0[0]
                    for j in cutlass.range_constexpr(1, VEC):
                        vx0 = cute.arch.fmax(vx0, vals0[j])
                    m_new0 = cute.arch.fmax(m_local, vx0)
                    if m_new0 > m_local:
                        d_local = d_local * _cute_exp2_fast((m_local - m_new0) * log2e)
                        m_local = m_new0
                    neg_m0 = -m_local * log2e
                    for j in cutlass.range_constexpr(VEC):
                        d_local = d_local + _cute_exp2_fast(vals0[j] * log2e + neg_m0)

                    cute.autovec_copy(
                        g_tiled[((0, None), (row, vi + _CUTE_THREADS))], r0
                    )
                    vals1 = r1.load().to(cutlass.Float32)
                    vx1 = vals1[0]
                    for j in cutlass.range_constexpr(1, VEC):
                        vx1 = cute.arch.fmax(vx1, vals1[j])
                    m_new1 = cute.arch.fmax(m_local, vx1)
                    if m_new1 > m_local:
                        d_local = d_local * _cute_exp2_fast((m_local - m_new1) * log2e)
                        m_local = m_new1
                    neg_m1 = -m_local * log2e
                    for j in cutlass.range_constexpr(VEC):
                        d_local = d_local + _cute_exp2_fast(vals1[j] * log2e + neg_m1)

                    vi = vi + 2 * _CUTE_THREADS

                if vi < num_vecs:
                    cute.autovec_copy(g_tiled[((0, None), (row, vi))], r1)
                    vals0 = r0.load().to(cutlass.Float32)
                    vx0 = vals0[0]
                    for j in cutlass.range_constexpr(1, VEC):
                        vx0 = cute.arch.fmax(vx0, vals0[j])
                    m_new0 = cute.arch.fmax(m_local, vx0)
                    if m_new0 > m_local:
                        d_local = d_local * _cute_exp2_fast((m_local - m_new0) * log2e)
                        m_local = m_new0
                    neg_m0 = -m_local * log2e
                    for j in cutlass.range_constexpr(VEC):
                        d_local = d_local + _cute_exp2_fast(vals0[j] * log2e + neg_m0)

                    vals1 = r1.load().to(cutlass.Float32)
                    vx1 = vals1[0]
                    for j in cutlass.range_constexpr(1, VEC):
                        vx1 = cute.arch.fmax(vx1, vals1[j])
                    m_new1 = cute.arch.fmax(m_local, vx1)
                    if m_new1 > m_local:
                        d_local = d_local * _cute_exp2_fast((m_local - m_new1) * log2e)
                        m_local = m_new1
                    neg_m1 = -m_local * log2e
                    for j in cutlass.range_constexpr(VEC):
                        d_local = d_local + _cute_exp2_fast(vals1[j] * log2e + neg_m1)
                else:
                    vals0 = r0.load().to(cutlass.Float32)
                    vx0 = vals0[0]
                    for j in cutlass.range_constexpr(1, VEC):
                        vx0 = cute.arch.fmax(vx0, vals0[j])
                    m_new0 = cute.arch.fmax(m_local, vx0)
                    if m_new0 > m_local:
                        d_local = d_local * _cute_exp2_fast((m_local - m_new0) * log2e)
                        m_local = m_new0
                    neg_m0 = -m_local * log2e
                    for j in cutlass.range_constexpr(VEC):
                        d_local = d_local + _cute_exp2_fast(vals0[j] * log2e + neg_m0)
        else:
            col = tidx
            while col < V:
                tv_f = cutlass.Float32(Logits[row, col])
                m_new = cute.arch.fmax(m_local, tv_f)
                d_local = d_local * _cute_exp2_fast(
                    (m_local - m_new) * log2e
                ) + _cute_exp2_fast((tv_f - m_new) * log2e)
                m_local = m_new
                col = col + _CUTE_THREADS

        for shift in cutlass.range_constexpr(5):
            off: cutlass.Constexpr[int] = 16 >> shift
            om = cute.arch.shuffle_sync_bfly(m_local, offset=off)
            od = cute.arch.shuffle_sync_bfly(d_local, offset=off)
            m_new = cute.arch.fmax(m_local, om)
            d_local = d_local * _cute_exp2_fast(
                (m_local - m_new) * log2e
            ) + od * _cute_exp2_fast((om - m_new) * log2e)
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
                row_d = row_d * _cute_exp2_fast(
                    (row_m - m_new) * log2e
                ) + od * _cute_exp2_fast((om - m_new) * log2e)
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
        VEC: cutlass.Constexpr,
        stream,
    ) -> None:
        M = Logits.shape[0]
        _cute_online_logprob_fwd_kernel(Logits, Targets, LP, LSE, VEC).launch(
            grid=(M, 1, 1), block=(_CUTE_THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def _cute_online_logprob_bwd_kernel(
        Logits: cute.Tensor,
        Targets: cute.Tensor,
        LSE: cute.Tensor,
        GradOut: cute.Tensor,
        DLogits: cute.Tensor,
        VEC: cutlass.Constexpr,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, row, _ = cute.arch.block_idx()

        V = Logits.shape[1]
        log2e = cutlass.Float32(_LOG2E)
        neg_lse_log2e = -LSE[row] * log2e
        g = GradOut[row]
        neg_g = -g
        tgt = cutlass.Int32(Targets[row])

        if cutlass.const_expr(VEC > 1):
            num_vecs = V // VEC
            cta_vecs: cutlass.Constexpr[int] = _CUTE_BWD_CTA_SPAN // VEC
            start_v = bidx * cta_vecs
            end_v = start_v + cta_vecs
            if end_v > num_vecs:
                end_v = num_vecs

            g_in_tiled = cute.zipped_divide(Logits, (1, VEC))
            g_out_tiled = cute.zipped_divide(DLogits, (1, VEC))

            r0 = cute.make_rmem_tensor(cute.make_layout((VEC,)), Logits.element_type)
            r1 = cute.make_rmem_tensor(cute.make_layout((VEC,)), Logits.element_type)

            vi = start_v + tidx
            if vi < end_v:
                cute.autovec_copy(g_in_tiled[((0, None), (row, vi))], r0)
                vi_cur = vi
                vi_nxt = vi + _CUTE_THREADS

                while vi_nxt + _CUTE_THREADS < end_v:
                    cute.autovec_copy(g_in_tiled[((0, None), (row, vi_nxt))], r1)
                    vals0 = r0.load().to(cutlass.Float32)
                    out_f0 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), cutlass.Float32
                    )
                    for j in cutlass.range_constexpr(VEC):
                        out_f0[j] = neg_g * _cute_exp2_fast(
                            vals0[j] * log2e + neg_lse_log2e
                        )
                    out0 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), DLogits.element_type
                    )
                    out0.store(out_f0.load().to(DLogits.element_type))
                    cute.autovec_copy(out0, g_out_tiled[((0, None), (row, vi_cur))])

                    vi_cur = vi_nxt + _CUTE_THREADS
                    cute.autovec_copy(g_in_tiled[((0, None), (row, vi_cur))], r0)
                    vals1 = r1.load().to(cutlass.Float32)
                    out_f1 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), cutlass.Float32
                    )
                    for j in cutlass.range_constexpr(VEC):
                        out_f1[j] = neg_g * _cute_exp2_fast(
                            vals1[j] * log2e + neg_lse_log2e
                        )
                    out1 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), DLogits.element_type
                    )
                    out1.store(out_f1.load().to(DLogits.element_type))
                    cute.autovec_copy(out1, g_out_tiled[((0, None), (row, vi_nxt))])

                    vi_nxt = vi_cur + _CUTE_THREADS

                if vi_nxt < end_v:
                    cute.autovec_copy(g_in_tiled[((0, None), (row, vi_nxt))], r1)
                    vals0 = r0.load().to(cutlass.Float32)
                    out_f0 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), cutlass.Float32
                    )
                    for j in cutlass.range_constexpr(VEC):
                        out_f0[j] = neg_g * _cute_exp2_fast(
                            vals0[j] * log2e + neg_lse_log2e
                        )
                    out0 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), DLogits.element_type
                    )
                    out0.store(out_f0.load().to(DLogits.element_type))
                    cute.autovec_copy(out0, g_out_tiled[((0, None), (row, vi_cur))])

                    vals1 = r1.load().to(cutlass.Float32)
                    out_f1 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), cutlass.Float32
                    )
                    for j in cutlass.range_constexpr(VEC):
                        out_f1[j] = neg_g * _cute_exp2_fast(
                            vals1[j] * log2e + neg_lse_log2e
                        )
                    out1 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), DLogits.element_type
                    )
                    out1.store(out_f1.load().to(DLogits.element_type))
                    cute.autovec_copy(out1, g_out_tiled[((0, None), (row, vi_nxt))])
                else:
                    vals0 = r0.load().to(cutlass.Float32)
                    out_f0 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), cutlass.Float32
                    )
                    for j in cutlass.range_constexpr(VEC):
                        out_f0[j] = neg_g * _cute_exp2_fast(
                            vals0[j] * log2e + neg_lse_log2e
                        )
                    out0 = cute.make_rmem_tensor(
                        cute.make_layout((VEC,)), DLogits.element_type
                    )
                    out0.store(out_f0.load().to(DLogits.element_type))
                    cute.autovec_copy(out0, g_out_tiled[((0, None), (row, vi_cur))])

            # Same-thread single-element target fixup after the vectorized loop:
            # avoids dynamic register indexing (zero local-memory spills) and
            # requires no barrier because the owning thread already issued STG.
            if tgt >= cutlass.Int32(0) and tgt < V:
                v_tgt = tgt // VEC
                if v_tgt >= start_v and v_tgt < end_v:
                    if tidx == (v_tgt - start_v) % _CUTE_THREADS:
                        val_t = cutlass.Float32(Logits[row, tgt])
                        DLogits[row, tgt] = DLogits.element_type(
                            g
                            * (
                                cutlass.Float32(1.0)
                                - _cute_exp2_fast(val_t * log2e + neg_lse_log2e)
                            )
                        )
        else:
            start_c = bidx * _CUTE_BWD_CTA_SPAN
            end_c = start_c + _CUTE_BWD_CTA_SPAN
            if end_c > V:
                end_c = V
            col = start_c + tidx
            while col < end_c:
                val_f = cutlass.Float32(Logits[row, col])
                dj = neg_g * _cute_exp2_fast(val_f * log2e + neg_lse_log2e)
                if col == tgt:
                    dj = dj + g
                DLogits[row, col] = DLogits.element_type(dj)
                col = col + _CUTE_THREADS

    @cute.jit
    def _cute_host_bwd(
        Logits: cute.Tensor,
        Targets: cute.Tensor,
        LSE: cute.Tensor,
        GradOut: cute.Tensor,
        DLogits: cute.Tensor,
        VEC: cutlass.Constexpr,
        stream,
    ) -> None:
        M = Logits.shape[0]
        V = Logits.shape[1]
        grid_x = (V + _CUTE_BWD_CTA_SPAN - 1) // _CUTE_BWD_CTA_SPAN
        _cute_online_logprob_bwd_kernel(
            Logits, Targets, LSE, GradOut, DLogits, VEC
        ).launch(grid=(grid_x, M, 1), block=(_CUTE_THREADS, 1, 1), stream=stream)


def _torch_to_cute_dtype(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return cutlass.BFloat16
    if dtype == torch.float16:
        return cutlass.Float16
    if dtype == torch.float32:
        return cutlass.Float32
    raise ValueError(f"Unsupported dtype for CuTe DSL logprob kernel: {dtype}")


def _get_cute_fwd(
    dtype: torch.dtype, device: torch.device, vec: int, align_bytes: int
) -> Callable[..., Any]:
    key = (str(dtype), _device_arch_key(device), vec)
    fn = _CUTE_FWD_CACHE.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_FWD_CACHE.get(key)
        if fn is None:
            cdtype = _torch_to_cute_dtype(dtype)
            sym_m = cute.sym_int()
            sym_v = cute.sym_int(divisibility=vec)
            t_logits = make_fake_compact_tensor(
                cdtype, (sym_m, sym_v), stride_order=(1, 0), assumed_align=align_bytes
            )
            t_targets = make_fake_compact_tensor(
                cutlass.Int64, (sym_m,), stride_order=(0,), assumed_align=8
            )
            t_f32 = make_fake_compact_tensor(
                cutlass.Float32, (sym_m,), stride_order=(0,), assumed_align=4
            )
            t_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                _cute_host_fwd,
                t_logits,
                t_targets,
                t_f32,
                t_f32,
                vec,
                t_stream,
                options="--enable-tvm-ffi",
            )
            _CUTE_FWD_CACHE[key] = fn
        return fn


def _get_cute_bwd(
    dtype: torch.dtype, device: torch.device, vec: int, align_bytes: int
) -> Callable[..., Any]:
    key = (str(dtype), _device_arch_key(device), vec)
    fn = _CUTE_BWD_CACHE.get(key)
    if fn is not None:
        return fn
    with _CUTE_LOCK:
        fn = _CUTE_BWD_CACHE.get(key)
        if fn is None:
            cdtype = _torch_to_cute_dtype(dtype)
            sym_m = cute.sym_int()
            sym_v = cute.sym_int(divisibility=vec)
            t_logits = make_fake_compact_tensor(
                cdtype, (sym_m, sym_v), stride_order=(1, 0), assumed_align=align_bytes
            )
            t_targets = make_fake_compact_tensor(
                cutlass.Int64, (sym_m,), stride_order=(0,), assumed_align=8
            )
            t_f32 = make_fake_compact_tensor(
                cutlass.Float32, (sym_m,), stride_order=(0,), assumed_align=4
            )
            t_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            fn = cute.compile(
                _cute_host_bwd,
                t_logits,
                t_targets,
                t_f32,
                t_f32,
                t_logits,
                vec,
                t_stream,
                options="--enable-tvm-ffi",
            )
            _CUTE_BWD_CACHE[key] = fn
        return fn


def cute_logprob_available(device: torch.device, dtype: torch.dtype) -> bool:
    if not (_HAS_CUTE and device.type == "cuda" and _supported_dtype(dtype)):
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 9
    except Exception:
        return False


def online_logprob_fwd_cute(
    logits_2d: torch.Tensor,
    targets_1d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = logits_2d.detach().contiguous()
    t = targets_1d.detach().to(dtype=torch.int64, device=x.device).contiguous()
    m = int(x.shape[0])
    lp = torch.empty((m,), device=x.device, dtype=torch.float32)
    lse = torch.empty((m,), device=x.device, dtype=torch.float32)
    if m > 0:
        vec, align_bytes = _select_cute_vec(x)
        _get_cute_fwd(x.dtype, x.device, vec, align_bytes)(x, t, lp, lse)
    return lp, lse


def online_logprob_bwd_cute(
    logits_2d: torch.Tensor,
    targets_1d: torch.Tensor,
    lse_1d: torch.Tensor,
    grad_out_1d: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x = logits_2d.detach().contiguous()
    t = targets_1d.detach().to(dtype=torch.int64, device=x.device).contiguous()
    lse = lse_1d.detach().to(dtype=torch.float32, device=x.device).contiguous()
    g = grad_out_1d.detach().to(dtype=torch.float32, device=x.device).contiguous()
    dlogits = out if (out is not None and out.is_contiguous()) else torch.empty_like(x)
    if int(x.shape[0]) > 0:
        vec, align_bytes = _select_cute_vec(x, dlogits)
        _get_cute_bwd(x.dtype, x.device, vec, align_bytes)(x, t, lse, g, dlogits)
    if out is not None and dlogits is not out:
        out.copy_(dlogits)
        return out
    return dlogits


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


def cutile_logprob_available(device: torch.device, dtype: torch.dtype) -> bool:
    if not (_HAS_CUTILE and device.type == "cuda" and _supported_dtype(dtype)):
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
        return major >= 10
    except Exception:
        return False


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
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    x = logits_2d.detach().contiguous()
    t = targets_1d.detach().to(dtype=torch.int64, device=x.device).contiguous()
    lse = lse_1d.detach().to(dtype=torch.float32, device=x.device).contiguous()
    g = grad_out_1d.detach().to(dtype=torch.float32, device=x.device).contiguous()
    m, v = int(x.shape[0]), int(x.shape[1])
    dlogits = out if (out is not None and out.is_contiguous()) else torch.empty_like(x)
    if m > 0:
        num_tiles = (v + _CUTILE_BLOCK_SIZE - 1) // _CUTILE_BLOCK_SIZE
        ct.launch(
            torch.cuda.current_stream(x.device),
            (num_tiles, m, 1),
            _cutile_online_logprob_bwd_kernel,
            (x, t, lse, g, dlogits, _CUTILE_BLOCK_SIZE),
        )
    if out is not None and dlogits is not out:
        out.copy_(dlogits)
        return out
    return dlogits


def select_logprob_backend(device: torch.device, dtype: torch.dtype) -> str:
    """Return ``'cute'``, ``'cutile'``, or ``'torch'`` for ``ChunkedLocalLogprob``."""
    override = os.environ.get("NRL_LOGPROB_KERNEL_BACKEND", "auto").strip().lower()
    if override == "torch":
        return "torch"
    if override == "cute":
        if cute_logprob_available(device, dtype):
            return "cute"
        raise RuntimeError(
            "NRL_LOGPROB_KERNEL_BACKEND=cute requested, but CuTe DSL "
            "(nvidia-cutlass-dsl >= 4.6) is unavailable for this device/dtype."
        )
    if override == "cutile":
        if cutile_logprob_available(device, dtype):
            return "cutile"
        raise RuntimeError(
            "NRL_LOGPROB_KERNEL_BACKEND=cutile requested, but cuTile (cuda.tile) "
            "is unavailable for this device/dtype."
        )
    if override != "auto":
        raise ValueError(
            f"Unsupported NRL_LOGPROB_KERNEL_BACKEND={override!r}; "
            "expected 'auto', 'cute', 'cutile', or 'torch'."
        )
    if cute_logprob_available(device, dtype):
        return "cute"
    if cutile_logprob_available(device, dtype):
        return "cutile"
    return "torch"
