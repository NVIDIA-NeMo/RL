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
"""Trainer-side TRACE QAT: rollout-guided fake quantization.

The routed experts train in BF16 on NVFP4 fake-quantized operands
(``NRL_TRACE_QAT_LAYERS``): the fc1 and fc2 inputs per token and the expert
weights per tensor, mirroring what the NVFP4 rollout quantizes. On the guided
layers (``NRL_TRACE_LAYERS``) the activation fake quantization follows the
rollout: each element takes the E2M1 neighbour whose mantissa bit matches the
rollout's code, under the rollout's own per-token and block scales.

Transport: the rollout appends each sample's TRACE rows to its routed-experts
tensor (see :mod:`nemo_rl.quantization.trace.layout`), so they reach the
trainer with the routes. :func:`split_trace_rows` strips them before router
replay consumes the routes and attaches per-layer :class:`TraceReplay` FIFOs
aligned with ``RouterReplay`` across microbatches, 1F1B / VPP schedules, and
backward activation recomputation.

* fc1: ``MoELayer.preprocess`` (routing and shared experts already consumed
  the unquantized hidden states).
* fc2: a ``linear_fc2`` forward pre-hook; the guidance travels with the tokens
  through the same dispatch (HybridEP ``dispatch_with_permute`` or a replay of
  the alltoall dispatcher's movement) and is matched to rows by expert id.
* weights: replaced in place by their fake quantization once per optimizer
  step, inside ``TEGroupedLinear.forward`` (after the parameter all-gather).

Activations use an exact straight-through estimator returning ``q`` directly;
for the weights the FP32 main parameters take the gradient.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch

from nemo_rl.quantization.trace import layout as trace_layout

QAT_LAYERS_ENV = "NRL_TRACE_QAT_LAYERS"

_LAYOUT: Optional[trace_layout.TraceLayout] = None
_QAT_EPOCH = 0
_INSTALLED_MODEL_IDS: set[int] = set()
_LOGGED_INSTALL = False
_QUANTIZED_MODULES: list[Any] = []
_QAT_LAYERS_CACHE: tuple[Optional[str], frozenset[int]] = (None, frozenset())


def qat_layers() -> frozenset[int]:
    global _QAT_LAYERS_CACHE
    raw = os.environ.get(QAT_LAYERS_ENV)
    if raw != _QAT_LAYERS_CACHE[0]:
        _QAT_LAYERS_CACHE = (raw, frozenset(trace_layout._parse_layers(raw)))
    return _QAT_LAYERS_CACHE[1]


def _qat_layer(layer: int) -> bool:
    return layer in qat_layers()


def layout_for_megatron_config(cfg: Any) -> trace_layout.TraceLayout:
    return trace_layout.layout_from_env(
        topk=int(cfg.moe_router_topk),
        hidden_size=int(cfg.hidden_size),
        moe_intermediate_size=int(cfg.moe_ffn_hidden_size),
    )


class TraceReplay:
    """Per-layer TRACE payload FIFO mirrored to ``RouterReplay``'s lifecycle."""

    def __init__(self, layer_idx: int) -> None:
        self.layer_idx = layer_idx
        self.action: Optional[str] = None  # "forward" | "backward" | None
        self.target_entry: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.replay_backward_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.active_entry: Optional[tuple[torch.Tensor, torch.Tensor]] = None
        self.fc2_guide: Optional[tuple[torch.Tensor, torch.Tensor, list[int]]] = None
        self.fc2_probs: Optional[torch.Tensor] = None

    def set_target(self, entry: Optional[tuple[torch.Tensor, torch.Tensor]]) -> None:
        self.target_entry = entry

    def clear(self) -> None:
        self.action = None
        self.target_entry = None
        self.replay_backward_list.clear()
        self.active_entry = None
        self.fc2_guide = None
        self.fc2_probs = None

    def begin_layer_forward(
        self, *, training: bool = True
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """Select the current microbatch's ``(trace_rows, layer_routes)`` for this layer."""
        self.fc2_guide = None
        self.fc2_probs = None
        if self.action == "backward":
            self.active_entry = (
                self.replay_backward_list.pop(0) if self.replay_backward_list else None
            )
        else:
            self.active_entry = self.target_entry
            if (
                self.action == "forward"
                and self.target_entry is not None
                and training
                and not torch.is_grad_enabled()
            ):
                # Activation checkpointing runs the original training forward under
                # torch.no_grad() and replays the layer during backward. Non-checkpointed
                # training forwards have grad enabled and never replay; eval/logprob
                # forwards have training=False (and clear_router_replay runs).
                self.replay_backward_list.append(self.target_entry)
        return self.active_entry


def _iter_non_mtp_moe_layers(model: Any):
    """Yield non-MTP ``MoELayer`` modules across model chunks."""
    if model is None:
        return
    from megatron.core.transformer.moe.moe_layer import MoELayer

    from nemo_rl.models.megatron.router_replay import (
        _iter_model_modules_with_mtp_ancestry,
    )

    chunks = model if isinstance(model, (list, tuple)) else [model]
    for chunk in chunks:
        for module, beneath_mtp in _iter_model_modules_with_mtp_ancestry(chunk):
            if not beneath_mtp and isinstance(module, MoELayer):
                yield module


def set_trace_replay_forward(model: Any) -> None:
    if not trace_layout.trace_requested():
        return
    for module in _iter_non_mtp_moe_layers(model):
        tr: Optional[TraceReplay] = getattr(module, "_nrl_trace_replay", None)
        if tr is not None:
            tr.action = "forward"


def set_trace_replay_backward(model: Any) -> None:
    if not trace_layout.trace_requested():
        return
    for module in _iter_non_mtp_moe_layers(model):
        tr: Optional[TraceReplay] = getattr(module, "_nrl_trace_replay", None)
        if tr is not None:
            tr.action = "backward"


def clear_trace_replay(model: Optional[Any] = None) -> None:
    if model is not None and trace_layout.trace_requested():
        for module in _iter_non_mtp_moe_layers(model):
            tr: Optional[TraceReplay] = getattr(module, "_nrl_trace_replay", None)
            if tr is not None:
                tr.clear()


def _resolve_route_layer_map(
    model_config: Any, payload_layers: int, extra_rows: int
) -> tuple[int, bool, dict[int, int]]:
    """Return ``(base_layers, has_trace_rows, layer_idx -> route_col)``."""
    from nemo_rl.models.megatron.router_replay import router_replay_layout

    total = int(getattr(model_config, "num_layers"))
    if payload_layers in (total, total + extra_rows):
        return total, payload_layers > total, {i: i for i in range(total)}
    moe_layer_numbers = list(router_replay_layout(model_config).moe_layer_numbers)
    num_moe = len(moe_layer_numbers)
    if payload_layers in (num_moe, num_moe + extra_rows):
        return (
            num_moe,
            payload_layers > num_moe,
            {ln - 1: idx for idx, ln in enumerate(moe_layer_numbers)},
        )
    raise ValueError(
        f"TRACE: routed_experts has {payload_layers} layer rows, "
        f"expected num_layers={total} or num_moe_layers={num_moe} (+ extra_rows={extra_rows})"
    )


def split_trace_rows(
    model: Any,
    model_config: Any,
    routed_experts: torch.Tensor,
    split_for_sp,
) -> torch.Tensor:
    """Strip TRACE rows from ``[T, L + R, K]`` and attach them to layer replays."""
    global _LAYOUT
    requested = trace_layout.trace_requested()
    if requested and _LAYOUT is None:
        _LAYOUT = layout_for_megatron_config(model_config)
    if qat_layers() and model is not None:
        install_qat(model)
    if not requested:
        return routed_experts
    assert _LAYOUT is not None
    from nemo_rl.models.megatron import trace_dispatch

    r = _LAYOUT.extra_rows
    dispatch = trace_dispatch.current()
    if dispatch is None:
        payload_width = routed_experts.size(1)
    else:
        routes_only, rows_local = dispatch.local_guidance(
            routed_experts, model_config, split_for_sp, r
        )
        payload_width = routes_only.size(1) + r
    base_layers, has_trace, layer_to_col = _resolve_route_layer_map(
        model_config, payload_width, r
    )
    if not has_trace:
        if model is not None:
            for module in _iter_non_mtp_moe_layers(model):
                tr: Optional[TraceReplay] = getattr(module, "_nrl_trace_replay", None)
                if tr is not None:
                    tr.set_target(None)
        return routed_experts

    if dispatch is None:
        rows_local = split_for_sp(
            model_config, routed_experts[:, base_layers:, :]
        ).contiguous()
        # Copy routes off the larger combined buffer so long-lived routes never pin TRACE rows.
        routes_only = routed_experts[:, :base_layers, :].contiguous()
    routes_local = split_for_sp(model_config, routes_only)
    if model is not None:
        for module in _iter_non_mtp_moe_layers(model):
            tr = getattr(module, "_nrl_trace_replay", None)
            if tr is None:
                continue
            col = layer_to_col.get(tr.layer_idx)
            if col is None:
                tr.set_target(None)
            else:
                tr.set_target((rows_local, routes_local[:, col, :].contiguous()))
    return routes_only


class _GuidedFakeQuant(torch.autograd.Function):
    """Exact straight-through estimator returning ``q`` directly (no BF16 absorption error)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        lsb: Optional[torch.Tensor],
        valid: Optional[torch.Tensor],
        token_scale: Optional[torch.Tensor],
        block_scale: Optional[torch.Tensor],
    ) -> torch.Tensor:
        from nemo_rl.quantization.trace.nudge_triton import nvfp4_fakequant_fast

        return nvfp4_fakequant_fast(
            x.detach(),
            lsb,
            valid,
            rollout_token_scale=token_scale,
            rollout_block_scale=block_scale,
        )

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None, None, None


def _fake_quant(
    x: torch.Tensor,
    lsb: Optional[torch.Tensor] = None,
    valid: Optional[torch.Tensor] = None,
    token_scale: Optional[torch.Tensor] = None,
    block_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-token NVFP4 fake quantization of ``x`` [M, K], exact straight-through."""
    return _GuidedFakeQuant.apply(x, lsb, valid, token_scale, block_scale)


def _fc1(moe_layer: Any, layer: int, hidden_states: torch.Tensor) -> torch.Tensor:
    shape = hidden_states.shape
    x = hidden_states.reshape(-1, shape[-1])
    tr: Optional[TraceReplay] = getattr(moe_layer, "_nrl_trace_replay", None)
    entry = (
        tr.begin_layer_forward(training=bool(getattr(moe_layer, "training", True)))
        if tr is not None
        else None
    )
    rows = entry[0] if entry is not None else None
    if (
        _LAYOUT is None
        or rows is None
        or rows.shape[0] != x.shape[0]
        or layer not in _LAYOUT.fc1_records
    ):
        return _fake_quant(x).view(shape)
    dec = trace_layout.decode_fc1(_LAYOUT, rows, layer)
    return _fake_quant(x, dec.lsb, dec.valid, dec.token_scale, dec.block_scale).view(
        shape
    )


def _install_fc1_patch() -> None:
    from megatron.core.transformer.moe.moe_layer import MoELayer

    if getattr(MoELayer, "_nrl_trace_fc1", False):
        return
    orig = MoELayer.preprocess

    def preprocess(self, hidden_states, *args, **kwargs):
        # Routing and shared experts already consumed unquantized hidden states.
        if getattr(self, "_nrl_trace_qat", False):
            layer = self.layer_number - 1
            hidden_states = _fc1(self, layer, hidden_states)
        return orig(self, hidden_states, *args, **kwargs)

    MoELayer.preprocess = preprocess
    MoELayer._nrl_trace_fc1 = True


def _build_fc2_side_payload(
    tr: Optional[TraceReplay],
    layer: int,
    n_tokens: int,
    hidden: int,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Pack ``[marker | R3 expert ids | fc2 slots]`` into a BF16 tensor view."""
    if tr is None or tr.active_entry is None:
        return None
    rows, layer_routes = tr.active_entry
    if rows.shape[0] != n_tokens:
        raise RuntimeError(
            f"TRACE fc2 L{layer}: local trace rows {rows.shape[0]} != hidden tokens {n_tokens}"
        )
    dec = trace_layout.decode_fc2(_LAYOUT, rows, layer)
    topk = _LAYOUT.topk
    # Preserve the signed route dtype and its -1 sentinel through expert dispatch.
    id_bytes = layer_routes.element_size() * topk
    nbytes = hidden * torch.finfo(dtype).bits // 8
    g = torch.zeros(n_tokens, nbytes, dtype=torch.uint8, device=rows.device)
    g[:, 0 : trace_layout.MARKER_BYTES] = torch.where(
        dec.valid.view(-1, 1), trace_layout.MARKER, 0
    ).to(torch.uint8)
    o = trace_layout.MARKER_BYTES
    g[:, o : o + id_bytes] = (
        layer_routes.contiguous().view(torch.uint8).view(n_tokens, id_bytes)
    )
    o += id_bytes
    slots = dec.slots.reshape(n_tokens, -1)
    if o + slots.shape[1] > nbytes:
        raise RuntimeError(
            f"TRACE fc2 payload {o + slots.shape[1]} B exceeds the {nbytes} B hidden row"
        )
    g[:, o : o + slots.shape[1]] = slots
    return g.view(dtype).view(n_tokens, hidden)


def _decode_fc2_side_rows(
    g: torch.Tensor, expert_of_row: torch.Tensor, *, id_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    topk, nb = _LAYOUT.topk, _LAYOUT.fc2_slot_bytes
    id_bytes = id_dtype.itemsize * topk
    m = trace_layout.MARKER_BYTES
    # Explicit width: an EP rank can receive zero rows.
    b = (
        g.contiguous()
        .view(torch.uint8)
        .view(g.shape[0], g.shape[-1] * g.element_size())
    )
    marker_ok = (b[:, 0:m] == trace_layout.MARKER).all(dim=1)
    ids = (
        b[:, m : m + id_bytes]
        .clone(memory_format=torch.contiguous_format)
        .view(id_dtype)
    )
    hit = ids == expert_of_row.view(-1, 1)
    k = hit.to(torch.int8).argmax(dim=1)
    slots = b[:, m + id_bytes : m + id_bytes + topk * nb].view(-1, topk, nb)
    rows = slots[torch.arange(slots.shape[0], device=slots.device), k]
    return rows, marker_ok & hit.any(dim=1)


def _splits_to_list(splits: Any) -> Optional[list[int]]:
    """Convert CPU tensor/sequence splits to a Python list without GPU sync."""
    if isinstance(splits, torch.Tensor):
        return splits.tolist() if splits.device.type == "cpu" else None
    return list(splits)


def _side_dispatch_fc2(moe_layer, hidden_states: torch.Tensor) -> None:
    layer = moe_layer.layer_number - 1
    if layer not in _LAYOUT.fc2_records:
        return
    tr: Optional[TraceReplay] = getattr(moe_layer, "_nrl_trace_replay", None)
    if tr is None or tr.active_entry is None:
        return
    from megatron.core.transformer.moe import fused_a2a

    mgr = getattr(moe_layer.token_dispatcher, "_comm_manager", None)
    if mgr is None:
        return  # alltoall: handled in dispatch_postprocess
    if type(mgr).__name__ != "_HybridEPManager" or mgr.handle is None:
        raise RuntimeError("TRACE fc2 supports the HybridEP and alltoall dispatchers")
    n = hidden_states.shape[0]
    g = _build_fc2_side_payload(
        tr, layer, n, hidden_states.shape[-1], hidden_states.dtype
    )
    if g is None:
        return
    if mgr._padded_num_tokens is not None and n < mgr._padded_num_tokens:
        g = torch.cat(
            [g, g.new_zeros((mgr._padded_num_tokens - n, g.shape[-1]))], dim=0
        )
    fused = moe_layer.config.moe_permute_fusion_into_hybridep
    with torch.no_grad():
        out = fused_a2a._hybrid_ep_buffer.dispatch_with_permute(
            hidden=g,
            scaling_factor=None,
            handle=mgr.handle,
            pad_multiple=mgr.pad_multiple,
            num_permuted_tokens=mgr.num_permuted_tokens,
            **({"fuse_permute_dispatch": fused} if fused else {}),
        )
    g_rows = out[0]
    tpe_raw = mgr.get_number_of_tokens_per_expert()
    tpe_list = _splits_to_list(tpe_raw)
    tpe = tpe_raw.to(g_rows.device)
    local = torch.repeat_interleave(
        torch.arange(tpe.numel(), device=g_rows.device), tpe
    )
    if local.numel() != g_rows.shape[0]:
        raise RuntimeError(
            f"TRACE fc2: {g_rows.shape[0]} dispatched rows vs {local.numel()} expert slots"
        )
    expert = local + int(moe_layer.local_expert_indices[0])
    tr.fc2_guide = (
        *_decode_fc2_side_rows(g_rows, expert, id_dtype=tr.active_entry[1].dtype),
        tpe_list if tpe_list is not None else tpe.tolist(),
    )


def _alltoall_fc2_rows(
    td, tr: TraceReplay, layer: int, n_rows: int, tokens_per_expert
) -> None:
    """Replay the alltoall dispatcher's token movement on the guidance payload."""
    from megatron.core.tensor_parallel import (
        all_to_all,
        gather_from_sequence_parallel_region,
    )
    from megatron.core.transformer.moe.moe_utils import permute, sort_chunks_by_idxs

    if tr.active_entry is None:
        return
    if td.drop_and_pad:
        raise NotImplementedError(
            "TRACE fc2 does not support moe_pad_expert_input_to_capacity (drop_and_pad)"
        )
    n_tok = td.hidden_shape_before_permute[0]
    id_dtype = tr.active_entry[1].dtype
    need = (
        trace_layout.MARKER_BYTES
        + id_dtype.itemsize * _LAYOUT.topk
        + _LAYOUT.topk * _LAYOUT.fc2_slot_bytes
    )
    width = -(-need // 128) * 64
    g = _build_fc2_side_payload(tr, layer, n_tok, width, torch.bfloat16)
    if g is None:
        return
    with torch.no_grad():
        g = permute(
            g,
            td.routing_map,
            num_out_tokens=td.num_out_tokens,
            fused=td.config.moe_permute_fusion,
        )[0]
        g = all_to_all(td.ep_group, g, td.output_splits, td.input_splits)
        if td.tp_size > 1:
            sizes = (
                None if td.output_splits_tp is None else td.output_splits_tp.tolist()
            )
            g = gather_from_sequence_parallel_region(
                g, group=td.tp_group, output_split_sizes=sizes
            )
        if td.num_local_experts > 1:
            g = sort_chunks_by_idxs(
                g,
                td.num_global_tokens_per_local_expert.ravel(),
                td.sort_input_by_local_experts,
                fused=td.config.moe_permute_fusion,
            )[0]
    if g.shape[0] != n_rows:
        raise RuntimeError(
            f"TRACE fc2 alltoall replay: {g.shape[0]} rows vs {n_rows} expert rows"
        )
    tpe_list = _splits_to_list(tokens_per_expert)
    tpe = torch.as_tensor(tokens_per_expert, device=g.device)
    local = torch.repeat_interleave(torch.arange(tpe.numel(), device=g.device), tpe)
    expert = local + int(td.local_expert_indices[0])
    tr.fc2_guide = (
        *_decode_fc2_side_rows(g, expert, id_dtype=id_dtype),
        tpe_list if tpe_list is not None else tpe.tolist(),
    )


def _pad_guide_to_splits(rows, valid, unpadded: list[int], padded: list[int]):
    """Lay guidance rows out like TEGroupedMLP's per-expert quantization padding."""
    if list(unpadded) == list(padded):
        return rows, valid
    out_r = rows.new_zeros((sum(padded), rows.shape[1]))
    out_v = valid.new_zeros((sum(padded),))
    u = torch.tensor(unpadded, dtype=torch.int64)
    shift = (
        torch.tensor(padded, dtype=torch.int64).cumsum(0)
        - u.cumsum(0)
        - (torch.tensor(padded) - u)
    )
    dst = (torch.arange(int(u.sum())) + torch.repeat_interleave(shift, u)).to(
        rows.device, non_blocking=True
    )
    out_r[dst] = rows
    out_v[dst] = valid
    return out_r, out_v


def _fc2(tr: TraceReplay, layer: int, x: torch.Tensor, m_splits) -> torch.Tensor:
    guide = tr.fc2_guide
    probs = tr.fc2_probs
    tr.fc2_guide = None
    tr.fc2_probs = None
    tr.active_entry = None
    if guide is None:
        return _fake_quant(x)
    slots, valid, unpadded = guide
    padded = list(m_splits) if m_splits is not None else unpadded
    if len(padded) != len(unpadded) or sum(padded) != x.shape[0]:
        raise RuntimeError(
            f"TRACE fc2 L{layer}: fc2 rows {x.shape[0]} / splits {padded} do not match "
            f"guidance splits {unpadded}"
        )
    slots, valid = _pad_guide_to_splits(slots, valid, unpadded, padded)
    lsb, tok, blk = trace_layout.split_fc2_slot(_LAYOUT, slots)
    if probs is not None:
        # Training multiplies router probs into the fc2 input; rescale the rollout scale.
        probs = probs.reshape(-1, 1).float()
        if probs.shape[0] != x.shape[0]:
            ones = torch.ones_like(probs[:, 0], dtype=torch.bool)
            probs, _ = _pad_guide_to_splits(probs, ones, unpadded, padded)
        tok = tok * probs.view(-1)
    return _fake_quant(x, lsb, valid, tok, blk)


def _validate_moe_layer_for_trace(module: Any, *, guided: bool) -> None:
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.token_dispatcher import (
        MoEAlltoAllTokenDispatcher,
    )

    if not isinstance(module.experts, TEGroupedMLP):
        raise NotImplementedError(
            "TRACE QAT requires TEGroupedMLP with moe_grouped_gemm=true"
        )
    if getattr(module.experts, "_with_fused_impl", False):
        raise RuntimeError(
            "TRACE QAT does not support "
            "use_transformer_engine_op_fuser=true for the routed experts"
        )
    cfg = module.config
    if getattr(cfg, "expert_tensor_parallel_size", 1) != 1:
        raise NotImplementedError(
            "TRACE QAT requires Megatron expert_tensor_parallel_size=1"
        )
    if getattr(cfg, "moe_shared_expert_overlap", False) and getattr(
        module, "use_shared_expert", False
    ):
        raise NotImplementedError(
            "TRACE QAT does not support moe_shared_expert_overlap=True "
            "(would quantize BF16 shared experts)"
        )
    if getattr(cfg, "moe_apply_probs_on_input", False):
        raise NotImplementedError("TRACE QAT does not support moe_apply_probs_on_input")
    if getattr(cfg, "moe_latent_size", None):
        raise NotImplementedError("TRACE QAT does not support moe_latent_size")
    if guided:
        td = module.token_dispatcher
        mgr = getattr(td, "_comm_manager", None)
        is_alltoall = isinstance(td, MoEAlltoAllTokenDispatcher)
        is_hybridep = mgr is not None and type(mgr).__name__ == "_HybridEPManager"
        if not is_alltoall and not is_hybridep:
            raise NotImplementedError(
                "TRACE fc2 supports MoEAlltoAllTokenDispatcher and HybridEP only, "
                f"got {type(td).__name__}"
            )
        if is_alltoall and getattr(td, "drop_and_pad", False):
            raise NotImplementedError(
                "TRACE fc2 does not support moe_pad_expert_input_to_capacity (drop_and_pad)"
            )


@torch.no_grad()
def _quantize_weights(module: Any) -> None:
    """Replace each expert weight by its per-tensor NVFP4 fake quantization.

    Saves a BF16 backup of the authoritative parameter values so
    :func:`restore_bf16_weights` can restore them before ``optimizer.step()``,
    refit, or checkpointing. Required for ``use_precision_aware_optimizer=true``
    (where ``p.data`` aliases the master weights directly) and skipped steps.
    """
    from nemo_rl.quantization.trace.nudge_triton import nvfp4_fakequant_fast

    backup = getattr(module, "_nrl_bf16_backup", None)
    if backup is not None:
        # Restore authoritative BF16 weights before re-quantizing (never double-QDQ).
        for p, orig_w in backup:
            p.data.copy_(orig_w)
        module._nrl_bf16_backup = None

    saved: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
    done = 0
    for name, p in module.named_parameters(recurse=False):
        if not name.startswith("weight") or p.dim() != 2:
            continue
        saved.append((p, p.data.clone()))
        amax = (
            torch.linalg.vector_norm(p.detach(), float("inf")).float().clamp_min(1e-8)
        )
        q = nvfp4_fakequant_fast(
            p.detach(), global_encode=torch.reciprocal(amax / 2688.0)
        )
        p.data.copy_(q)
        done += 1
    if not done:
        raise RuntimeError(
            "TRACE QAT found no per-expert 2-D weight to fake-quantize in "
            f"{type(module).__name__}"
        )
    module._nrl_bf16_backup = saved
    if module not in _QUANTIZED_MODULES:
        _QUANTIZED_MODULES.append(module)


@torch.no_grad()
def restore_bf16_weights(*, advance_epoch: bool = False) -> None:
    """Restore unquantized BF16 weights on all QAT modules and advance QAT epoch."""
    global _QAT_EPOCH
    restored = False
    for module in _QUANTIZED_MODULES:
        backup = getattr(module, "_nrl_bf16_backup", None)
        if backup is None:
            continue
        for p, orig_w in backup:
            p.data.copy_(orig_w)
        module._nrl_bf16_backup = None
        restored = True
    if restored or advance_epoch:
        _QAT_EPOCH += 1


def install_qat(model: Any) -> None:
    """Validate and install TRACE QAT hooks once per model instance."""
    global _LOGGED_INSTALL
    model_id = id(model)
    if model_id in _INSTALLED_MODEL_IDS:
        return
    from megatron.core.extensions.transformer_engine import TEGroupedLinear
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.token_dispatcher import (
        MoEAlltoAllTokenDispatcher,
    )

    if not getattr(TEGroupedLinear, "_nrl_trace_qat", False):
        # Fake-quantize inside forward after DDP's overlapped parameter all-gather.
        orig_fwd = TEGroupedLinear.forward

        def forward(self, x, m_splits, *a, **k):
            if getattr(self, "_nrl_qat_epoch", None) not in (None, _QAT_EPOCH):
                _quantize_weights(self)
                self._nrl_qat_epoch = _QAT_EPOCH
            return orig_fwd(self, x, m_splits, *a, **k)

        TEGroupedLinear.forward = forward
        TEGroupedLinear._nrl_trace_qat = True

    _install_fc1_patch()

    if not getattr(MoELayer, "_nrl_trace_fc2", False):
        orig_dispatch = MoELayer.dispatch

        def dispatch(self, hidden_states, probs):
            out = orig_dispatch(self, hidden_states, probs)
            if _LAYOUT is not None and getattr(self, "_nrl_trace_qat", False):
                _side_dispatch_fc2(self, hidden_states)
            return out

        MoELayer.dispatch = dispatch
        MoELayer._nrl_trace_fc2 = True

    if not getattr(MoEAlltoAllTokenDispatcher, "_nrl_trace_fc2", False):
        orig_dpp = MoEAlltoAllTokenDispatcher.dispatch_postprocess

        def dispatch_postprocess(self, global_input_tokens, global_probs):
            out = orig_dpp(self, global_input_tokens, global_probs)
            tr: Optional[TraceReplay] = getattr(self, "_nrl_trace_replay", None)
            if (
                tr is not None
                and _LAYOUT is not None
                and tr.layer_idx in _LAYOUT.fc2_records
            ):
                _alltoall_fc2_rows(self, tr, tr.layer_idx, out[0].shape[0], out[1])
            return out

        MoEAlltoAllTokenDispatcher.dispatch_postprocess = dispatch_postprocess
        MoEAlltoAllTokenDispatcher._nrl_trace_fc2 = True

    if not getattr(TEGroupedMLP, "_nrl_trace_fc2", False):
        orig_mlp_fwd = TEGroupedMLP.forward

        def mlp_forward(self, hidden, tokens_per_expert, permuted_probs, *a, **k):
            tr: Optional[TraceReplay] = getattr(self, "_nrl_trace_replay", None)
            if tr is not None:
                tr.fc2_probs = (
                    permuted_probs.detach() if permuted_probs is not None else None
                )
            return orig_mlp_fwd(
                self, hidden, tokens_per_expert, permuted_probs, *a, **k
            )

        TEGroupedMLP.forward = mlp_forward
        TEGroupedMLP._nrl_trace_fc2 = True

    # Reference scoring can install QAT before the first replay creates _LAYOUT.
    guided = trace_layout._parse_layers(os.environ.get(trace_layout.LAYERS_ENV))
    n = 0
    for module in _iter_non_mtp_moe_layers(model):
        layer = module.layer_number - 1
        if not _qat_layer(layer):
            continue
        _validate_moe_layer_for_trace(module, guided=layer in guided)
        module._nrl_trace_qat = True
        for lin in (module.experts.linear_fc1, module.experts.linear_fc2):
            if not hasattr(lin, "_nrl_qat_epoch"):
                lin._nrl_qat_epoch = -1
        tr = getattr(module, "_nrl_trace_replay", None)
        if tr is None:
            tr = TraceReplay(layer)
            module._nrl_trace_replay = tr
            module.token_dispatcher._nrl_trace_replay = tr
            module.experts._nrl_trace_replay = tr
        if not getattr(module.experts.linear_fc2, "_nrl_trace_fc2_hook", False):

            def pre(mod, args, tr=tr, layer=layer):
                splits = args[1] if len(args) > 1 else None
                if isinstance(splits, torch.Tensor):
                    splits = splits.tolist()
                return (_fc2(tr, layer, args[0], splits), *args[1:])

            module.experts.linear_fc2.register_forward_pre_hook(pre)
            module.experts.linear_fc2._nrl_trace_fc2_hook = True
        n += 1

    _INSTALLED_MODEL_IDS.add(model_id)
    if not _LOGGED_INSTALL and n > 0:
        _LOGGED_INSTALL = True
        print(
            f"[trace] QAT fake quantization on {n} MoE layers, rollout guidance on "
            f"{len(guided)}",
            flush=True,
        )
