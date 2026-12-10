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
"""Rollout Routing Replay (R3) for the Automodel policy backend.

vLLM records the top-k experts it routed each token to during rollout
(``routed_experts``, shape ``[B, S, layer slots, topk]``). Small numerical
differences between vLLM and the training forward flip near-tied routing decisions,
and the flips compound across layers and positions until a token's logprob can differ
by tens of nats. Replaying the rollout selection through Automodel's per-gate
``RouterReplay`` hooks makes the policy score each token through the experts that
generated it. Only the discrete selection is replayed; routing weights are still
computed from the live router, so gradients keep flowing into it.
"""

import types
from collections.abc import Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Iterator, Optional, cast

import torch
from nemo_automodel._transformers.registry import ModelRegistry
from nemo_automodel.components.moe.router_replay import RouterReplay
from torch import nn

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import ProcessedMicrobatch
from nemo_rl.models.generation.interfaces import ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL
from nemo_rl.models.megatron.router_replay import router_replay_enabled
from nemo_rl.models.policy import AutomodelConfig, PolicyConfig


@dataclass
class ReplayGate:
    """A policy MoE gate whose expert selection nemo-rl can replay."""

    name: str  # module name, for error messages
    layer: Optional[int]  # index i of the ``layers.<i>`` decoder block owning the gate
    num_experts: Optional[int]
    handle: RouterReplay
    # Execution-order route slots for looped models (one entry per visit of this layer).
    # None for non-looped models.
    decoder_visit_slots: Optional[tuple[int, ...]] = None
    moe_visit_slots: Optional[tuple[int, ...]] = None
    num_decoder_visits: Optional[int] = None


def validate_automodel_router_replay_config(config: PolicyConfig) -> None:
    """Reject setups where R3 cannot get routes or gate tokens would not align with them.

    Raises:
        ValueError: If generation is not vLLM (the only backend that returns routes),
            or policy.automodel_cfg is disabled.
        NotImplementedError: If sequence packing, context parallelism or sequence
            parallelism is on; the gate would then see tokens that do not line up with
            the ``[batch, seq]`` routes.
    """
    if not router_replay_enabled(config):
        return
    generation = config.get("generation")
    if generation is None or generation["backend"] != "vllm":
        raise ValueError(
            "policy.router_replay.enabled requires vLLM generation, which returns the "
            "rollout routed_experts."
        )
    automodel_cfg = config["automodel_cfg"]
    if not automodel_cfg["enabled"]:
        raise ValueError(
            "validate_automodel_router_replay_config needs policy.automodel_cfg.enabled."
        )
    automodel_cfg = cast(AutomodelConfig, automodel_cfg)
    packing = config.get("sequence_packing")
    unsupported = {
        "sequence_packing": bool(packing and packing["enabled"]),
        "context_parallel_size > 1": automodel_cfg["context_parallel_size"] > 1,
        "sequence_parallel": automodel_cfg["sequence_parallel"],
    }
    enabled = [name for name, on in unsupported.items() if on]
    if enabled:
        raise NotImplementedError(
            "policy.router_replay.enabled with the automodel backend does not "
            f"support {enabled} yet."
        )


def require_automodel_moe_model(
    automodel_kwargs: dict[str, Any], model_config: Any
) -> None:
    """Reject models that load through HF, whose MoE gates have no replay hooks.

    Call after ``force_hf`` is settled; otherwise HF rejects the injected
    ``moe_overrides`` with an opaque ``TypeError``.

    Raises:
        ValueError: If ``force_hf`` is set or the architecture has no Automodel
            implementation.
    """
    architectures = getattr(model_config, "architectures", None) or []
    if (
        automodel_kwargs.get("force_hf")
        or not architectures
        or architectures[0] not in ModelRegistry.model_arch_name_to_cls
    ):
        raise ValueError(
            "policy.router_replay.enabled needs an Automodel MoE implementation with "
            f"replay hooks, but this model loads through HF (architectures={architectures}, "
            f"force_hf={bool(automodel_kwargs.get('force_hf'))})."
        )


def enable_routing_replay_in_automodel_kwargs(automodel_kwargs: dict[str, Any]) -> None:
    """Build every Automodel MoE gate with a ``RouterReplay`` handle."""
    overrides = automodel_kwargs.get("moe_overrides") or {}
    automodel_kwargs["moe_overrides"] = {**overrides, "enable_routing_replay": True}


def _decoder_layer_index(module_name: str) -> Optional[int]:
    """Index ``i`` of the ``layers.<i>`` block that owns ``module_name``, if any."""
    parts = module_name.split(".")
    for prev, part in zip(parts, parts[1:]):
        if prev == "layers" and part.isdigit():
            return int(part)
    return None


def _loop_config(
    model: nn.Module, model_config: Any = None
) -> tuple[int, int, int, int]:
    """Return ``(core_start, core_end, num_passes, num_hidden_layers)`` for a looped model.

    Models without a ``loop_config`` (or with an empty core / single pass) return
    ``(0, 0, 1, 0)``.
    """
    cfg = model_config if model_config is not None else getattr(model, "config", None)
    if cfg is None:
        return 0, 0, 1, 0
    get_text = getattr(cfg, "get_text_config", None)
    text_cfg = get_text() if callable(get_text) else cfg
    loop = getattr(text_cfg, "loop_config", None)
    if loop is None:
        return 0, 0, 1, 0
    if isinstance(loop, Mapping):
        core_start = int(loop["core_start"])
        core_end = int(loop["core_end"])
        num_passes = int(loop["num_passes"])
    else:
        core_start = int(loop.core_start)
        core_end = int(loop.core_end)
        num_passes = int(loop.num_passes)
    num_hidden_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    if (
        core_start < 0
        or core_end < core_start
        or num_passes < 1
        or (num_hidden_layers > 0 and core_end > num_hidden_layers)
    ):
        raise ValueError(
            f"Invalid loop_config (core_start={core_start}, core_end={core_end}, "
            f"num_passes={num_passes}, num_hidden_layers={num_hidden_layers}): "
            "expected 0 <= core_start <= core_end (<= num_hidden_layers when set) "
            "and num_passes >= 1."
        )
    if core_start == core_end or num_passes == 1:
        return 0, 0, 1, 0
    return core_start, core_end, num_passes, num_hidden_layers


def _replaying_apply(handle: RouterReplay, indices: torch.Tensor) -> torch.Tensor:
    """Swap in the replay target; tokens marked keep-live retain the gate's own selection."""
    replay = handle._nrl_replay
    if replay is None:
        return RouterReplay.apply(handle, indices)
    target, keep_live = replay
    if target.dim() == indices.dim() + 1:
        visit = int(getattr(handle, "visit", 0))
        if not (0 <= visit < target.shape[0]):
            raise ValueError(
                f"RouterReplay visit index {visit} is out of range for "
                f"{target.shape[0]} replay visits."
            )
        target = target[visit]
        keep_live = keep_live[visit]
    else:
        visit = 0
    if target.shape != indices.shape:
        raise ValueError(
            f"Replay indices shape {tuple(target.shape)} does not match the gate selection "
            f"shape {tuple(indices.shape)}; routed_experts must cover the same tokens and topk."
        )
    handle._nrl_consulted = True
    handle._nrl_consulted_visits.add(visit)
    return torch.where(
        keep_live.to(indices.device),
        indices,
        target.to(device=indices.device, dtype=indices.dtype),
    )


def router_replay_gates(model: nn.Module, model_config: Any = None) -> list[ReplayGate]:
    """The policy's MoE gates in layer order, each set up for nemo-rl replay.

    Replay is installed on these instances only (Automodel's own ``RouterReplay`` API is
    untouched). MTP gates are excluded: vLLM never routes them.

    For looped models (those carrying ``loop_config`` on ``model_config`` or
    ``model.config``), each gate also records its execution-order visit slots so core
    layers replay the rollout routing of every loop pass.
    """
    gates = []
    for name, module in model.named_modules():
        handle = getattr(module, "router_replay", None)
        if handle is None or any(part.startswith("mtp") for part in name.split(".")):
            continue
        handle._nrl_replay = None
        handle._nrl_consulted = False
        handle._nrl_consulted_visits = set()
        handle.apply = types.MethodType(_replaying_apply, handle)
        gates.append(
            ReplayGate(
                name=name,
                layer=_decoder_layer_index(name),
                # The standard Gate names it n_experts; Gemma4Gate names it num_experts.
                num_experts=getattr(module, "n_experts", None)
                or getattr(module, "num_experts", None),
                handle=handle,
            )
        )

    core_start, core_end, num_passes, num_hidden_layers = _loop_config(
        model, model_config
    )
    if gates and num_passes > 1:
        missing_layer = [g.name for g in gates if g.layer is None]
        if missing_layer:
            raise ValueError(
                f"Looped router replay requires layers.<i> decoder indices on every MoE "
                f"gate, but {missing_layer} have none."
            )
        layer_ids = [cast(int, g.layer) for g in gates]
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError(
                f"Looped router replay expects at most one MoE gate per decoder layer, "
                f"got layer indices {layer_ids}."
            )
        num_layers = max(num_hidden_layers, max(layer_ids) + 1, core_end)
        core = list(range(core_start, core_end))
        decoder_visits = [
            *range(core_start),
            *(core * num_passes),
            *range(core_end, num_layers),
        ]
        gate_layer_set = set(layer_ids)
        moe_visits = [layer for layer in decoder_visits if layer in gate_layer_set]
        for gate in gates:
            gid = cast(int, gate.layer)
            gate.decoder_visit_slots = tuple(
                row for row, layer in enumerate(decoder_visits) if layer == gid
            )
            gate.moe_visit_slots = tuple(
                row for row, layer in enumerate(moe_visits) if layer == gid
            )
            gate.num_decoder_visits = len(decoder_visits)
    return gates


def _payload_slots(
    gates: list[ReplayGate], num_payload_layers: int
) -> list[tuple[int, ...]]:
    """Which ``routed_experts`` layer slot(s) each gate replays, one per visit.

    vLLM may emit one slot per MoE layer visit, or one per decoder layer visit (hybrid
    models such as NemotronH also count Mamba/attention layers, and looped models such
    as Inkling 2 emit one row per visit of each core layer in execution order).
    """
    if any(g.decoder_visit_slots is not None for g in gates):
        if not all(
            g.decoder_visit_slots is not None
            and g.moe_visit_slots is not None
            and g.num_decoder_visits is not None
            for g in gates
        ):
            raise ValueError(
                "Inconsistent looped ReplayGate metadata: all gates must carry visit slots."
            )
        moe_slots = [cast(tuple[int, ...], g.moe_visit_slots) for g in gates]
        decoder_slots = [cast(tuple[int, ...], g.decoder_visit_slots) for g in gates]
        num_moe_visits = sum(len(slots) for slots in moe_slots)
        if num_payload_layers == num_moe_visits:
            return moe_slots
        min_decoder_visits = max(cast(int, g.num_decoder_visits) for g in gates)
        if num_payload_layers >= min_decoder_visits:
            return decoder_slots
        raise ValueError(
            f"routed_experts has {num_payload_layers} layer slots, which matches neither "
            f"the {num_moe_visits} MoE layer visits nor the {min_decoder_visits} "
            f"decoder-layer visits (slots {decoder_slots})."
        )
    if num_payload_layers == len(gates):
        return [(i,) for i in range(len(gates))]
    layers = [gate.layer for gate in gates if gate.layer is not None]
    if len(layers) != len(gates) or max(layers) >= num_payload_layers:
        raise ValueError(
            f"routed_experts has {num_payload_layers} layer slots, which matches neither the "
            f"{len(gates)} MoE gates nor their decoder-layer indices "
            f"{[gate.layer for gate in gates]}."
        )
    return [(layer,) for layer in layers]


def microbatch_routed_experts(
    data_dict: BatchedDataDict[Any], input_ids: torch.Tensor
) -> torch.Tensor:
    """The microbatch's ``routed_experts`` (token-aligned with ``input_ids``), padding unreplayed.

    Right padding of ``routed_experts`` is 0 on the driver path (``[0, ..., 0]`` rows would
    repeat one expert) and -1 from the data plane; positions past each sequence's
    ``input_lengths`` get the missing-route sentinel so they keep the live selection.

    Raises:
        ValueError: If the microbatch has no ``routed_experts`` or they are not
            ``[batch, seq, layer slots, topk]`` aligned with ``input_ids``.
    """
    routed_experts = data_dict.get("routed_experts")
    if routed_experts is None:
        raise ValueError(
            "policy.router_replay.enabled but this microbatch carries no routed_experts. "
            "The rollout must return them (vLLM enable_return_routed_experts, set by "
            "configure_vllm_for_router_replay), and every data path from the rollout to "
            "this forward must keep the field (TQ field selection, or an algorithm's own "
            "data whitelist)."
        )
    if routed_experts.dim() != 4 or tuple(routed_experts.shape[:2]) != tuple(
        input_ids.shape
    ):
        raise ValueError(
            f"routed_experts {tuple(routed_experts.shape)} must be [batch, seq, layer slots, topk] "
            f"aligned with input_ids {tuple(input_ids.shape)}."
        )
    lengths = data_dict["input_lengths"].to(routed_experts.device)
    positions = torch.arange(routed_experts.shape[1], device=routed_experts.device)
    padding = positions.unsqueeze(0) >= lengths.unsqueeze(1)
    return routed_experts.masked_fill(
        padding[:, :, None, None], ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL
    )


def _validated_targets(
    gates: list[ReplayGate], routed_experts: torch.Tensor
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per-gate replay targets and keep-live masks.

    Single-visit gates get ``([tokens, topk], [tokens, 1])``; looped gates get
    ``([visits, tokens, topk], [visits, tokens, 1])``. Only all-sentinel rows mean
    "no route captured" and keep the live selection. Any other invalid row (partially
    negative, out of range, or repeating an expert) is corruption.
    """
    batch, seq, num_payload_layers, topk = routed_experts.shape
    slots_per_gate = _payload_slots(gates, num_payload_layers)
    flat_slots = [slot for gate_slots in slots_per_gate for slot in gate_slots]
    slot_owner = [
        (gate_idx, visit_idx)
        for gate_idx, gate_slots in enumerate(slots_per_gate)
        for visit_idx in range(len(gate_slots))
    ]
    device = "cuda" if torch.cuda.is_available() else routed_experts.device
    targets = (
        routed_experts[:, :, flat_slots]
        .reshape(batch * seq, len(flat_slots), topk)
        .to(device)
    )
    keep_live = (targets == ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL).all(
        dim=-1, keepdim=True
    )
    unbounded = torch.iinfo(torch.int64).max
    num_experts = torch.tensor(
        [
            unbounded
            if gates[gate_idx].num_experts is None
            else gates[gate_idx].num_experts
            for gate_idx, _ in slot_owner
        ],
        device=device,
    ).view(1, -1, 1)
    sorted_targets = torch.sort(targets, dim=-1)[0]
    repeats = sorted_targets[..., 1:] == sorted_targets[..., :-1]
    invalid = ~keep_live.squeeze(-1) & (
        ((targets < 0) | (targets >= num_experts)).any(dim=-1) | repeats.any(dim=-1)
    )
    if invalid.any():
        row, slot_pos = (int(i) for i in invalid.nonzero()[0])
        gate_idx, visit_idx = slot_owner[slot_pos]
        gate = gates[gate_idx]
        visit_note = (
            f" (visit {visit_idx})" if len(slots_per_gate[gate_idx]) > 1 else ""
        )
        raise ValueError(
            f"Corrupt routed_experts for MoE gate {gate.name}{visit_note}: token "
            f"{row % seq} of microbatch sample {row // seq} has route "
            f"{targets[row, slot_pos].tolist()}. Experts must be distinct ids in "
            f"[0, {gate.num_experts}); only an all-{ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL} row "
            "marks a missing route."
        )

    per_gate: list[tuple[torch.Tensor, torch.Tensor]] = []
    offset = 0
    for gate_slots in slots_per_gate:
        n_visits = len(gate_slots)
        if n_visits == 1:
            g_target = targets[:, offset]
            g_keep = keep_live[:, offset]
        else:
            g_target = (
                targets[:, offset : offset + n_visits].transpose(0, 1).contiguous()
            )
            g_keep = (
                keep_live[:, offset : offset + n_visits].transpose(0, 1).contiguous()
            )
        per_gate.append((g_target, g_keep))
        offset += n_visits
    return per_gate


@contextmanager
def replay_routes(
    gates: list[ReplayGate], routed_experts: torch.Tensor
) -> Iterator[None]:
    """Replay ``routed_experts`` ([B, S, layer slots, topk], aligned with input_ids) on ``gates``.

    Wrap both the forward and the backward of a microbatch so activation-checkpoint
    recomputation replays the same selection.

    Raises:
        ValueError: If the routes do not match the gates' layer slots or contain a
            corrupt row.
        RuntimeError: If a gate never consulted its replay handle during the block,
            or a looped gate did not replay every pass.
    """
    per_gate = _validated_targets(gates, routed_experts)
    try:
        for gate, (target, keep_live) in zip(gates, per_gate):
            gate.handle._nrl_replay = (target, keep_live)
            gate.handle._nrl_consulted = False
            gate.handle._nrl_consulted_visits = set()
        yield
        # A gate class that builds a RouterReplay handle but never calls
        # replay_selection would otherwise route live without any error.
        skipped = [g.name for g in gates if not g.handle._nrl_consulted]
        if skipped:
            raise RuntimeError(
                f"R3: MoE gates {skipped} own a RouterReplay handle but never consulted "
                "it, so their rollout routes were not replayed; this gate class does not "
                "support routing replay."
            )
        incomplete = []
        for gate, (target, _) in zip(gates, per_gate):
            if target.dim() == 3:
                missing = sorted(
                    set(range(target.shape[0])) - gate.handle._nrl_consulted_visits
                )
                if missing:
                    incomplete.append(f"{gate.name} (missing visits {missing})")
        if incomplete:
            raise RuntimeError(
                f"R3: Looped MoE gates {incomplete} did not replay every pass; "
                "ensure the model sets gate.router_replay.visit for each pass."
            )
    finally:
        for gate in gates:
            gate.handle._nrl_replay = None
            gate.handle._nrl_consulted_visits = set()
            if hasattr(gate.handle, "visit"):
                gate.handle.visit = 0


def microbatch_replay_context(
    gates: Optional[list[ReplayGate]], processed_mb: ProcessedMicrobatch
) -> AbstractContextManager[None]:
    """Replay the microbatch's rollout routes on ``gates``; a no-op when ``gates`` is None."""
    if gates is None:
        return nullcontext()
    routed_experts = microbatch_routed_experts(
        processed_mb.data_dict, processed_mb.processed_inputs.input_ids
    )
    return replay_routes(gates, routed_experts)
