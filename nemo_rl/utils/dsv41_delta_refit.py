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
"""Delta refit for DeepSeek-V4.1: a refit sends the parts of the model that changed.

Always on for a model whose export has DeepSeek-V4.1 checkpoint names. A check, not needed for
training: NRL_DSV41_DELTA_REFIT=verify follows each delta refit by a full one and lets the engines
compare their weights after the two (NRL_DSV41_DELTA_REFIT_VERIFY_EVERY=N: every N-th refit).

A refit moves the whole model in the engine's format: 93374 tensors, 278 GiB, 97% of it the
routed experts (packed MXFP4 and their scales). Every byte goes through a pipeline-parallel
broadcast and an expert-parallel all-gather inside the trainer and then through one NCCL
broadcast over all trainer and engine ranks. With the trainer's weights on the engine's grid
(megatron_policy_worker._Dsv41EngineGridWeights) and a learning rate of 1e-6, no routed-expert
code changes from one refit to the next, so almost all of that traffic re-delivers bytes the
engine has.

The model is cut into units, each trainer rank fingerprints the source tensors it owns, and a
refit sends only the units with a changed fingerprint:

  unit 2N      decoder layer N without its routed experts
  unit 2N+1    the routed experts of decoder layer N
  unit 2L      everything outside the decoder layers (embedding, head, final norms)

A refit that sends anything sends all the units outside the routed experts (3% of the bytes,
and they change with every optimizer step), so the engine has one kind of partial load: a
layer without its MoE module, which then also keeps its post-load state (TRT-LLM's
pre-reload and post-load hooks are not run on it).

The unit of a tensor is a function of its checkpoint name, so the trainer (which filters the
Bridge's conversion tasks) and the engines (which filter the refit metadata) agree on the
sequence of tensors without exchanging it. What they exchange is one small mask per refit,
broadcast on the refit group before the packed buffers: a byte per unit, and a last byte
that announces a full pass after the delta pass (``verify``: the engine hashes its weights
after each of the two passes and reports every tensor that differs).

The first refit, and any refit after the refit group was rebuilt, sends every unit.
"""

import os
import re
from typing import Iterable, Optional

import torch

ENV = "NRL_DSV41_DELTA_REFIT"
# Verify every n-th refit only (the others stay delta-only, so the deltas accumulate).
ENV_VERIFY_EVERY = "NRL_DSV41_DELTA_REFIT_VERIFY_EVERY"
# Entry the trainer adds to the refit metadata; the engines take it out again. Its presence
# turns the mask on for the engines, so the two sides cannot disagree about the protocol.
MARKER = "__dsv41_delta_refit_mask__"

# Checkpoint tensors the rollout engine does not hold (the DSpark draft block, the vision tower):
# it drops them from a refit, so an export that has them cannot be cut into units both sides agree on.
ENGINE_DROPS_PREFIXES = ("mtp.", "vision.", "aligner.")
ENGINE_DROPS_KEYS = ("image_start", "image_end", "image_newline")

_LAYER = re.compile(r"^layers\.(\d+)\.")
_EXPERT = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")


def verify_requested() -> bool:
    """Whether each delta refit is followed by a full pass that the engines check their weights against."""
    return os.environ.get(ENV, "").strip().lower() == "verify"


def verify_every() -> int:
    value = os.environ.get(ENV_VERIFY_EVERY, "").strip()
    return max(1, int(value)) if value.isdigit() else 1


def engine_drops(name: str) -> bool:
    return name.startswith(ENGINE_DROPS_PREFIXES) or name in ENGINE_DROPS_KEYS


def num_layers_of(names: Iterable[str]) -> int:
    layers = [int(m.group(1)) for m in map(_LAYER.match, names) if m is not None]
    return max(layers) + 1 if layers else 0


def unit_of(name: str, num_layers: int) -> int:
    match = _EXPERT.match(name)
    if match is not None:
        return 2 * int(match.group(1)) + 1
    match = _LAYER.match(name)
    if match is not None:
        return 2 * int(match.group(1))
    return 2 * num_layers


def num_units(num_layers: int) -> int:
    return 2 * num_layers + 1


def describe(units: Iterable[int], num_layers: int) -> str:
    units = set(units)
    experts = sum(1 for u in units if u < 2 * num_layers and u % 2 == 1)
    layers = sum(1 for u in units if u < 2 * num_layers and u % 2 == 0)
    return (
        f"{layers} of {num_layers} layers, the routed experts of {experts}, "
        f"{'with' if 2 * num_layers in units else 'without'} embedding / head"
    )


# ---------------------------------------------------------------------- #
#  Fingerprint
# ---------------------------------------------------------------------- #
# K exact weighted sums of the tensor's 16-bit lanes (weights of 15 random bits, so a product
# fits in 31 bits and a chunk's sum is exact in int64), chained over the chunks with an odd
# multiplier, plus the lane count. A fingerprint is only ever compared with an earlier one of
# the same tensor in the same process. A change goes unnoticed only if all K sums of the
# differences vanish: impossible for one changed lane, about 2**-45 for unrelated changes.
_K = 3
_CHUNK = 1 << 24
_MULTIPLIER = -7046029254386353131  # 0x9E3779B97F4A7C15 as int64 (odd)
_weights: dict = {}


def _lane_weights(device: torch.device) -> torch.Tensor:
    weights = _weights.get(device)
    if weights is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(0x5EED41)
        weights = torch.randint(
            1, 1 << 15, (_K, _CHUNK), generator=generator, dtype=torch.int32
        ).to(device)
        _weights[device] = weights
    return weights


def release() -> None:
    """Free the lane weights (192 MB per device)."""
    _weights.clear()


def fingerprint(tensor: torch.Tensor, zero_sign_free: bool = False) -> torch.Tensor:
    """int64 [K + 1] on the tensor's device.

    ``zero_sign_free``: -0.0 counts as +0.0. For the sources of the MXFP4 export only: its
    code takes the sign from ``value < 0``, so the two zeros give the same bytes, and a
    weight held at zero changes the sign of its zero with every update of its master.
    """
    data = tensor.detach()
    if zero_sign_free and data.is_floating_point():
        data = data + 0
    flat = data.contiguous().reshape(-1)
    if flat.dtype.itemsize % 2:
        flat = flat.view(torch.uint8)
        if flat.numel() % 2:
            flat = torch.cat([flat, flat.new_zeros(1)])
    lanes = flat.view(torch.int16)
    weights = _lane_weights(lanes.device)
    acc = torch.zeros(_K + 1, dtype=torch.int64, device=lanes.device)
    acc[_K] = lanes.numel()
    for start in range(0, lanes.numel(), _CHUNK):
        chunk = lanes[start : start + _CHUNK].to(torch.int32)
        sums = (weights[:, : chunk.numel()] * chunk).sum(dim=1, dtype=torch.int64)
        acc[:_K] = acc[:_K] * _MULTIPLIER + sums
    return acc


def close_units(flags: torch.Tensor, num_layers: int) -> torch.Tensor:
    """A refit that sends anything sends every unit outside the routed experts.

    Those units are 3% of the bytes and change with every optimizer step, and the engine
    then has one kind of partial load to get right: a layer without its MoE module.
    """
    if bool(flags.max().item()):
        flags[0 : 2 * num_layers : 2] = 1
        flags[2 * num_layers] = 1
    return flags


def task_unit(task, num_layers: int) -> Optional[int]:
    """The unit of a Bridge conversion task, from the checkpoint names it maps to."""
    hf_param = getattr(task.mapping, "hf_param", None)
    names = list(hf_param.values()) if isinstance(hf_param, dict) else [hf_param]
    if not names or not all(isinstance(name, str) for name in names):
        return None
    units = {unit_of(name, num_layers) for name in names}
    return units.pop() if len(units) == 1 else None


class WatchedTasks(list):
    """A task list that knows which task the Bridge's export loop is working on."""

    current: int = -1

    def __iter__(self):
        for index in range(len(self)):
            self.current = index
            yield self[index]


def _zero_sign_free(task) -> bool:
    """True for the sources of the MXFP4 export (see ``fingerprint``)."""
    mapping = task.mapping
    if type(mapping).__name__ not in ("_MXFP4ExpertMapping", "_MXFP4GatedExpertMapping"):
        return False
    quantize_here = getattr(mapping, "_quantize_here", None)
    return bool(quantize_here()) if callable(quantize_here) else False


class TrainerPlan:
    """Trainer side. Built during the metadata pass; asked for a plan at every refit."""

    def __init__(self, tasks: list):
        self.all_tasks = list(tasks)
        self.tasks = WatchedTasks(tasks)
        self._seen: list = []  # (index of the task being exported, name), in export order
        self.names: list = []
        self.name_units: list = []
        self.name_bytes: list = []
        self.task_units: list = []
        self.zero_sign_free: list = []
        self.num_layers = 0
        self.units = 0
        self.refits = 0
        self._prev_fp: Optional[torch.Tensor] = None
        self._prev_group = None
        self._row_units: Optional[torch.Tensor] = None

    def note(self, name: str) -> None:
        self._seen.append((self.tasks.current, name))

    def finish(self, info: dict) -> bool:
        """Check that tasks and names fall into the same units; False turns the delta off."""
        reason = self._check(info)
        ok = torch.tensor([0 if reason else 1], dtype=torch.int32, device="cuda")
        if torch.distributed.is_initialized():
            # One decision for all trainer ranks: they must speak the same protocol.
            torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
        enabled = bool(ok.item())
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0 or reason:
            experts = sum(1 for unit in self.name_units if unit < 2 * self.num_layers and unit % 2)
            print(
                f"[delta-refit] {'on' if enabled else 'OFF (full refits)'}"
                + (f": {reason}" if reason else "")
                + f"; {len(self.names)} tensors, {sum(self.name_bytes) / 2**30:.1f} GiB in "
                f"{self.units} units ({self.num_layers} layers; routed experts {experts} tensors, "
                f"{sum(b for b, u in zip(self.name_bytes, self.name_units) if u < 2 * self.num_layers and u % 2) / 2**30:.1f} GiB); "
                f"{sum(self.zero_sign_free)} of {len(self.all_tasks)} sources compared without the sign of zero",
                flush=True,
            )
        self._seen = []
        return enabled

    def _check(self, info: dict) -> str:
        names = [name for _index, name in self._seen]
        if names != list(info):
            return "the export yielded a name more than once"
        layers = num_layers_of(names)
        if layers == 0 or not any(_EXPERT.match(name) for name in names):
            return "no DeepSeek-V4.1 checkpoint names in the export"
        dropped = [name for name in names if engine_drops(name)]
        if dropped:
            return f"the export has {len(dropped)} tensors the engine does not hold, e.g. {dropped[:2]}"
        self.num_layers, self.units = layers, num_units(layers)
        self.names = names
        self.name_units = [unit_of(name, layers) for name in names]
        self.name_bytes = [
            int(torch.Size(shape).numel()) * dtype.itemsize for shape, dtype in info.values()
        ]
        self.task_units = [task_unit(task, layers) for task in self.all_tasks]
        if any(unit is None for unit in self.task_units):
            bad = [
                str(getattr(task, "param_name", "?"))
                for task, unit in zip(self.all_tasks, self.task_units)
                if unit is None
            ]
            return f"{len(bad)} conversion tasks map to more than one unit, e.g. {bad[:2]}"
        last = -1
        for (index, name), unit in zip(self._seen, self.name_units):
            if index < last or index < 0 or self.task_units[index] != unit:
                return (
                    f"{name} (unit {unit}) came out of task {index}"
                    f"{'' if index < 0 else f' (unit {self.task_units[index]})'}"
                )
            last = index
        self.zero_sign_free = [_zero_sign_free(task) for task in self.all_tasks]
        return ""

    def plan(self, group) -> dict:
        """Fingerprint this rank's sources, agree on the units to send, and announce them.

        Runs on every trainer rank. Ends with the mask broadcast on the refit group, which the
        engines are waiting for.
        """
        import time

        start = time.perf_counter()
        device = torch.device("cuda", torch.cuda.current_device())
        fps, rows, always = [], [], []
        with torch.no_grad():
            for task, unit, free in zip(self.all_tasks, self.task_units, self.zero_sign_free):
                weight = task.param_weight
                if weight is None:
                    continue
                if not isinstance(weight, torch.Tensor) or weight.device.type != "cuda":
                    always.append(unit)
                    continue
                fps.append(fingerprint(weight, free))
                rows.append(unit)
            fp = torch.stack(fps) if fps else torch.zeros((0, _K + 1), dtype=torch.int64, device=device)
            row_units = torch.tensor(rows, dtype=torch.int64, device=device)
            flags = torch.zeros(self.units, dtype=torch.int32, device=device)
            first = (
                self._prev_fp is None
                or self._prev_group is not group
                or self._prev_fp.shape != fp.shape
            )
            # [routed-expert sources changed, routed-expert sources, other sources changed, other
            # sources]: summed over the ranks. A routed expert has one owner; the other tensors
            # are counted once per expert-parallel replica.
            counts = torch.zeros(4, dtype=torch.int64, device=device)
            is_expert = (row_units % 2 == 1) & (row_units < 2 * self.num_layers)
            counts[1], counts[3] = is_expert.sum(), (~is_expert).sum()
            if first:
                flags.fill_(1)
                counts[0], counts[2] = counts[1], counts[3]
            else:
                changed = (fp != self._prev_fp).any(dim=1)
                flags[row_units[changed]] = 1
                counts[0], counts[2] = (changed & is_expert).sum(), (changed & ~is_expert).sum()
                for unit in always:
                    flags[unit] = 1
            torch.cuda.synchronize()
            fingerprint_s = time.perf_counter() - start
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
                torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
            close_units(flags, self.num_layers)
            self.refits += 1
            full = bool(flags.min().item())
            verify = verify_requested() and not full and self.refits % verify_every() == 0
            mask = torch.zeros(self.units + 1, dtype=torch.uint8, device=device)
            mask[: self.units] = flags.to(torch.uint8)
            mask[self.units] = 1 if verify else 0
            # The previous state is void from here on: a refit that fails half way leaves
            # the engines in an unknown state, and the next one must send everything.
            self._prev_fp = None
            group.broadcast(mask, src=0)
            torch.cuda.current_stream().synchronize()
            selected = set(torch.nonzero(flags).flatten().tolist())
        return {
            "selected": selected,
            "tasks": [t for t, u in zip(self.all_tasks, self.task_units) if u in selected],
            "names": [n for n, u in zip(self.names, self.name_units) if u in selected],
            "bytes": sum(b for b, u in zip(self.name_bytes, self.name_units) if u in selected),
            "verify": verify,
            "full": full,
            "first": first,
            "counts": counts.tolist(),
            "fp": fp,
            "group": group,
            "fingerprint_s": fingerprint_s,
            "plan_s": time.perf_counter() - start - fingerprint_s,
        }

    def commit(self, plan: dict) -> None:
        self._prev_fp, self._prev_group = plan["fp"], plan["group"]

    @staticmethod
    def guard(iterator, names: list):
        """The export must yield exactly the tensors the engines are going to unpack."""
        position = 0
        for name, tensor in iterator:
            if position >= len(names) or name != names[position]:
                want = names[position] if position < len(names) else "nothing more"
                raise RuntimeError(
                    f"delta refit: the export yielded {name!r} where the plan has {want!r} "
                    f"(tensor {position} of {len(names)})"
                )
            position += 1
            yield name, tensor
        if position != len(names):
            raise RuntimeError(
                f"delta refit: the export ended after {position} of {len(names)} tensors"
            )
