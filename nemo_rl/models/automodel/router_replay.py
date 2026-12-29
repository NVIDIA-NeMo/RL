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
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import torch
from nemo_automodel._transformers.registry import ModelRegistry
from nemo_automodel.components.distributed.context_parallel import (
    ContextParallelSharder,
)
from nemo_automodel.components.moe.router_replay import RouterReplay
from torch import nn

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import ProcessedMicrobatch
from nemo_rl.models.generation.interfaces import ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL


@dataclass
class ReplayGate:
    """A policy MoE gate whose expert selection nemo-rl can replay."""

    name: str  # module name, for error messages
    layer: Optional[int]  # index i of the ``layers.<i>`` decoder block owning the gate
    num_experts: Optional[int]
    handle: RouterReplay
    # ``routed_experts`` slot of each visit, in order; None unless the model is looped.
    slots: Optional[list[int]] = None


def loop_visit_slots(model: nn.Module, layer: Optional[int]) -> Optional[list[int]]:
    """Slots a decoder layer occupies in the rollout's per-visit ``routed_experts``.

    vLLM emits one slot per layer *visit*: the prelude, every cycle of the loop block, then
    the coda. Returns None when the model is not looped.
    """
    config = getattr(model, "config", None)
    config = getattr(config, "text_config", config)
    cycles = getattr(config, "loop_cycles", None)
    if layer is None or not isinstance(cycles, int) or cycles < 2:
        return None
    prelude = config.loop_prelude_layers
    loop = config.loop_layers
    if layer < prelude:
        return [layer]
    if layer < prelude + loop:
        return [layer + cycle * loop for cycle in range(cycles)]
    return [layer + (cycles - 1) * loop]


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


def _replaying_apply(handle: RouterReplay, indices: torch.Tensor) -> torch.Tensor:
    """Swap in the replay target; tokens marked keep-live retain the gate's own selection."""
    replay = handle._nrl_replay
    if replay is None:
        return RouterReplay.apply(handle, indices)
    handle._nrl_consulted = True
    target, keep_live = replay
    if target.dim() == indices.dim() + 1:
        # Looped layer: the model sets ``handle.visit`` before each run.
        target, keep_live = target[:, handle.visit], keep_live[:, handle.visit]
    if target.shape != indices.shape:
        raise ValueError(
            f"Replay indices shape {tuple(target.shape)} does not match the gate selection "
            f"shape {tuple(indices.shape)}; routed_experts must cover the same tokens and topk."
        )
    return torch.where(
        keep_live.to(indices.device),
        indices,
        target.to(device=indices.device, dtype=indices.dtype),
    )


def router_replay_gates(model: nn.Module) -> list[ReplayGate]:
    """The policy's MoE gates in layer order, each set up for nemo-rl replay.

    Replay is installed on these instances only (Automodel's own ``RouterReplay`` API is
    untouched). MTP gates are excluded: vLLM never routes them.
    """
    gates = []
    for name, module in model.named_modules():
        handle = getattr(module, "router_replay", None)
        if handle is None or any(part.startswith("mtp") for part in name.split(".")):
            continue
        handle._nrl_replay = None
        handle._nrl_consulted = False
        handle.apply = types.MethodType(_replaying_apply, handle)
        gates.append(
            ReplayGate(
                name=name,
                layer=_decoder_layer_index(name),
                slots=loop_visit_slots(model, _decoder_layer_index(name)),
                # The standard Gate names it n_experts; Gemma4Gate names it num_experts.
                num_experts=getattr(module, "n_experts", None)
                or getattr(module, "num_experts", None),
                handle=handle,
            )
        )
    return gates


def _payload_layers(
    gates: list[ReplayGate], num_payload_layers: int
) -> list[list[int]]:
    """Which ``routed_experts`` layer slots each gate replays (one per run of the gate).

    vLLM may emit one slot per MoE layer, or one per decoder layer (hybrid models such as
    NemotronH also count Mamba/attention layers); the latter is indexed by decoder layer.
    A looped model has one slot per layer visit; its gates carry their own ``slots``.
    """
    if any(gate.slots is not None for gate in gates):
        if (
            any(gate.slots is None for gate in gates)
            or max(slot for gate in gates for slot in gate.slots) >= num_payload_layers
        ):
            raise ValueError(
                f"routed_experts has {num_payload_layers} layer visit slots, which do not cover "
                f"the loop slots {[gate.slots for gate in gates]} of the MoE gates."
            )
        return [list(gate.slots) for gate in gates]
    if num_payload_layers == len(gates):
        return [[i] for i in range(len(gates))]
    layers = [gate.layer for gate in gates if gate.layer is not None]
    if len(layers) != len(gates) or max(layers) >= num_payload_layers:
        raise ValueError(
            f"routed_experts has {num_payload_layers} layer slots, which matches neither the "
            f"{len(gates)} MoE gates nor their decoder-layer indices "
            f"{[gate.layer for gate in gates]}."
        )
    return [[layer] for layer in layers]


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
    gates: list[ReplayGate],
    routed_experts: torch.Tensor,
    *,
    cp_sharder: ContextParallelSharder | None,
    original_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-gate replay targets ``[tokens, gates, topk]`` and keep-live mask ``[tokens, gates, 1]``.

    Only all-sentinel rows mean "no route captured" and keep the live selection. Any other
    invalid row (partially negative, out of range, or repeating an expert) is corruption.
    """
    batch, seq, num_payload_layers, topk = routed_experts.shape
    gate_slots = _payload_layers(gates, num_payload_layers)
    # One target per gate run: a looped gate contributes one entry per visit.
    slots = [slot for per_gate in gate_slots for slot in per_gate]
    run_gates = [gate for gate, per_gate in zip(gates, gate_slots) for _ in per_gate]
    device = "cuda" if torch.cuda.is_available() else routed_experts.device
    targets = (
        routed_experts[:, :, slots].reshape(batch * seq, len(slots), topk).to(device)
    )
    keep_live = (targets == ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL).all(
        dim=-1, keepdim=True
    )
    unbounded = torch.iinfo(torch.int64).max
    num_experts = torch.tensor(
        [unbounded if g.num_experts is None else g.num_experts for g in run_gates],
        device=device,
    ).view(1, -1, 1)
    sorted_targets = torch.sort(targets, dim=-1)[0]
    repeats = sorted_targets[..., 1:] == sorted_targets[..., :-1]
    invalid = ~keep_live.squeeze(-1) & (
        ((targets < 0) | (targets >= num_experts)).any(dim=-1) | repeats.any(dim=-1)
    )
    if invalid.any():
        row, gate_idx = (int(i) for i in invalid.nonzero()[0])
        gate = run_gates[gate_idx]
        sample, local_token = divmod(row, seq)
        if cp_sharder is None:
            token = local_token
        else:
            positions = cp_sharder.shard_token_tensor(
                torch.arange(original_seq_len), seq_dim=0, fill=-1
            )
            token = int(positions[local_token])
        raise ValueError(
            f"Corrupt routed_experts for MoE gate {gate.name}: token "
            f"{token} of microbatch sample {sample} has route "
            f"{targets[row, gate_idx].tolist()}. Experts must be distinct ids in "
            f"[0, {gate.num_experts}); only an all-{ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL} row "
            "marks a missing route."
        )
    return targets, keep_live


@contextmanager
def replay_routes(
    gates: list[ReplayGate],
    routed_experts: torch.Tensor,
    *,
    cp_sharder: ContextParallelSharder | None = None,
) -> Iterator[torch.Tensor]:
    """Replay ``routed_experts`` ([B, S, layer slots, topk], aligned with input_ids) on ``gates``.

    Wrap both the forward and the backward of a microbatch so activation-checkpoint
    recomputation replays the same selection.

    Yields:
        A mask of token-layer pairs that keep the live routing decision.

    Raises:
        ValueError: If the routes do not match the gates' layer slots or contain a
            corrupt row.
        RuntimeError: If a gate never consulted its replay handle during the block,
            i.e. its routing was not replayed.
    """
    original_seq_len = routed_experts.shape[1]
    if cp_sharder is not None:
        routed_experts = cp_sharder.shard_token_tensor(
            routed_experts, seq_dim=1, fill=ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL
        )
    targets, keep_live = _validated_targets(
        gates, routed_experts, cp_sharder=cp_sharder, original_seq_len=original_seq_len
    )
    try:
        run = 0
        for gate in gates:
            if gate.slots is None:
                gate.handle._nrl_replay = (targets[:, run], keep_live[:, run])
                run += 1
            else:
                visits = len(gate.slots)
                gate.handle._nrl_replay = (
                    targets[:, run : run + visits],
                    keep_live[:, run : run + visits],
                )
                run += visits
            gate.handle._nrl_consulted = False
        yield keep_live
        # A gate class that builds a RouterReplay handle but never calls
        # replay_selection would otherwise route live without any error.
        skipped = [g.name for g in gates if not g.handle._nrl_consulted]
        if skipped:
            raise RuntimeError(
                f"R3: MoE gates {skipped} own a RouterReplay handle but never consulted "
                "it, so their rollout routes were not replayed; this gate class does not "
                "support routing replay."
            )
    finally:
        for gate in gates:
            gate.handle._nrl_replay = None


def microbatch_replay_context(
    gates: Optional[list[ReplayGate]],
    processed_mb: ProcessedMicrobatch,
    *,
    cp_sharder: ContextParallelSharder | None,
) -> AbstractContextManager[torch.Tensor | None]:
    """Replay the microbatch's rollout routes on ``gates``; a no-op when ``gates`` is None."""
    if gates is None:
        return nullcontext()
    routed_experts = microbatch_routed_experts(
        processed_mb.data_dict, processed_mb.processed_inputs.input_ids
    )
    return replay_routes(gates, routed_experts, cp_sharder=cp_sharder)
