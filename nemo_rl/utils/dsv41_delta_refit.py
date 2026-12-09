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
"""Delta refit and engine-grid weight snapping for DeepSeek-V4.1.

Partitions DeepSeek-V4.1 exported weights into per-layer non-expert units (``2N``),
per-layer routed-expert units (``2N + 1``), and a global unit (``2L``). Each
trainer rank fingerprints its local source tensors and agrees on the changed
units before broadcasting a compact byte mask to the TRT-LLM engines so
unchanged routed-expert layers are skipped.

The first refit, and any refit after the refit group is rebuilt, sends all units.
"""

import re
import time
from collections.abc import Iterable, Iterator
from typing import Any, Optional

import torch

# Entry the trainer adds to the refit metadata; engines strip it before reload.
# Its presence enables the unit-mask protocol on both sides.
MARKER = "__dsv41_delta_refit_mask__"

# Checkpoint tensors the text rollout engine does not hold (DSpark draft, vision).
ENGINE_DROPS_PREFIXES = ("mtp.", "vision.", "aligner.")
ENGINE_DROPS_KEYS = ("image_start", "image_end", "image_newline")

_LAYER = re.compile(r"^layers\.(\d+)\.")
_EXPERT = re.compile(r"^layers\.(\d+)\.ffn\.experts\.")


def engine_drops(name: str) -> bool:
    """Return whether the DeepSeek-V4.1 text rollout engine ignores ``name``."""
    return name.startswith(ENGINE_DROPS_PREFIXES) or name in ENGINE_DROPS_KEYS


def num_layers_of(names: Iterable[str]) -> int:
    """Return the number of decoder layers inferred from DeepSeek-V4.1 names."""
    layers = [int(m.group(1)) for m in map(_LAYER.match, names) if m is not None]
    return max(layers) + 1 if layers else 0


def unit_of(name: str, num_layers: int) -> int:
    """Map a DeepSeek-V4.1 checkpoint tensor name to its delta-refit unit id."""
    match = _EXPERT.match(name)
    if match is not None:
        return 2 * int(match.group(1)) + 1
    match = _LAYER.match(name)
    if match is not None:
        return 2 * int(match.group(1))
    return 2 * num_layers


def num_units(num_layers: int) -> int:
    """Return total delta-refit units (non-expert + routed-expert per layer, plus global)."""
    return 2 * num_layers + 1


# ---------------------------------------------------------------------- #
#  Fingerprint
# ---------------------------------------------------------------------- #
# K exact weighted sums of 16-bit lanes (15-bit random weights so products fit
# in 31 bits and chunk sums are exact in int64), chained across chunks with an
# odd multiplier, plus the lane count.
_K = 3
_CHUNK = 1 << 24
_MULTIPLIER = -7046029254386353131  # 0x9E3779B97F4A7C15 as int64 (odd)
_LANE_WEIGHTS: dict[torch.device, torch.Tensor] = {}


def _lane_weights(device: torch.device) -> torch.Tensor:
    weights = _LANE_WEIGHTS.get(device)
    if weights is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(0x5EED41)
        weights = torch.randint(
            1, 1 << 15, (_K, _CHUNK), generator=generator, dtype=torch.int32
        ).to(device)
        _LANE_WEIGHTS[device] = weights
    return weights


def fingerprint(tensor: torch.Tensor, zero_sign_free: bool = False) -> torch.Tensor:
    """Compute an exact ``int64[K + 1]`` fingerprint on ``tensor.device``.

    When ``zero_sign_free`` is True, ``-0.0`` is normalized to ``+0.0`` to match
    MXFP4 export semantics where zero sign bits encode identically.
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
    """When any unit changes, include all non-expert units (layers + global)."""
    if bool(flags.max().item()):
        flags[0 : 2 * num_layers : 2] = 1
        flags[2 * num_layers] = 1
    return flags


def task_unit(task: Any, num_layers: int) -> Optional[int]:
    """Return the single delta-refit unit a Bridge conversion task maps to, or None."""
    hf_param = getattr(task.mapping, "hf_param", None)
    names = list(hf_param.values()) if isinstance(hf_param, dict) else [hf_param]
    if not names or not all(isinstance(name, str) for name in names):
        return None
    units = {unit_of(name, num_layers) for name in names}
    return units.pop() if len(units) == 1 else None


class WatchedTasks(list):
    """Task list recording the current task index during Bridge export."""

    current: int = -1

    def __iter__(self) -> Iterator[Any]:
        for index in range(len(self)):
            self.current = index
            yield self[index]


def _zero_sign_free(task: Any) -> bool:
    """Return True for MXFP4 export source tasks where -0.0 and +0.0 pack identically."""
    mapping = task.mapping
    if type(mapping).__name__ not in (
        "_MXFP4ExpertMapping",
        "_MXFP4GatedExpertMapping",
    ):
        return False
    quantize_here = getattr(mapping, "_quantize_here", None)
    return bool(quantize_here()) if callable(quantize_here) else False


class TrainerPlan:
    """Trainer-side delta-refit planner built during metadata preparation."""

    def __init__(self, tasks: list[Any]) -> None:
        self.all_tasks = list(tasks)
        self.tasks = WatchedTasks(tasks)
        self._seen: list[tuple[int, str]] = []
        self.names: list[str] = []
        self.name_units: list[int] = []
        self.name_bytes: list[int] = []
        self.task_units: list[Optional[int]] = []
        self.zero_sign_free: list[bool] = []
        self.num_layers = 0
        self.units = 0
        self.refits = 0
        self._prev_fp: Optional[torch.Tensor] = None
        self._prev_group: Any = None

    def note(self, name: str) -> None:
        """Record exported tensor ``name`` under the active conversion task index."""
        self._seen.append((self.tasks.current, name))

    def finish(self, info: dict[str, tuple[torch.Size, torch.dtype]]) -> bool:
        """Validate unit alignment across ranks; return False to fall back to full refit."""
        reason = self._check(info)
        if torch.distributed.is_initialized():
            device = "cuda" if torch.distributed.get_backend() == "nccl" else "cpu"
            ok = torch.tensor([0 if reason else 1], dtype=torch.int32, device=device)
            # All trainer ranks must agree on enabling the mask protocol.
            torch.distributed.all_reduce(ok, op=torch.distributed.ReduceOp.MIN)
            enabled = bool(ok.item())
        else:
            enabled = not reason
        if (
            not torch.distributed.is_initialized()
            or torch.distributed.get_rank() == 0
            or reason
        ):
            experts = sum(
                1 for unit in self.name_units if unit < 2 * self.num_layers and unit % 2
            )
            expert_gib = (
                sum(
                    b
                    for b, u in zip(self.name_bytes, self.name_units)
                    if u < 2 * self.num_layers and u % 2
                )
                / 2**30
            )
            print(
                f"[delta-refit] {'on' if enabled else 'OFF (full refits)'}"
                + (f": {reason}" if reason else "")
                + f"; {len(self.names)} tensors, {sum(self.name_bytes) / 2**30:.1f} GiB in "
                f"{self.units} units ({self.num_layers} layers; routed experts {experts} tensors, "
                f"{expert_gib:.1f} GiB); "
                f"{sum(self.zero_sign_free)} of {len(self.all_tasks)} sources zero-sign-free",
                flush=True,
            )
        self._seen = []
        return enabled

    def _check(self, info: dict[str, tuple[torch.Size, torch.dtype]]) -> str:
        names = [name for _index, name in self._seen]
        if names != list(info):
            return "the export yielded a name more than once"
        layers = num_layers_of(names)
        if layers == 0 or not any(_EXPERT.match(name) for name in names):
            return "no DeepSeek-V4.1 checkpoint names in the export"
        dropped = [name for name in names if engine_drops(name)]
        if dropped:
            return (
                f"the export has {len(dropped)} tensors the engine does not hold, "
                f"e.g. {dropped[:2]}"
            )
        self.num_layers, self.units = layers, num_units(layers)
        self.names = names
        self.name_units = [unit_of(name, layers) for name in names]
        self.name_bytes = [
            int(torch.Size(shape).numel()) * dtype.itemsize
            for shape, dtype in info.values()
        ]
        self.task_units = [task_unit(task, layers) for task in self.all_tasks]
        if any(unit is None for unit in self.task_units):
            bad = [
                str(getattr(task, "param_name", "?"))
                for task, unit in zip(self.all_tasks, self.task_units)
                if unit is None
            ]
            return (
                f"{len(bad)} conversion tasks map to more than one unit, e.g. {bad[:2]}"
            )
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

    def plan(self, group: Any) -> dict[str, Any]:
        """Fingerprint local sources, agree on changed units, and broadcast the mask."""
        start = time.perf_counter()
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        fps: list[torch.Tensor] = []
        rows: list[int] = []
        always: list[int] = []
        with torch.no_grad():
            for task, unit, free in zip(
                self.all_tasks, self.task_units, self.zero_sign_free
            ):
                weight = task.param_weight
                if weight is None or unit is None:
                    continue
                if (
                    not isinstance(weight, torch.Tensor)
                    or weight.device.type != device.type
                ):
                    always.append(unit)
                    continue
                fps.append(fingerprint(weight, free))
                rows.append(unit)
            fp = (
                torch.stack(fps)
                if fps
                else torch.zeros((0, _K + 1), dtype=torch.int64, device=device)
            )
            row_units = torch.tensor(rows, dtype=torch.int64, device=device)
            flags = torch.zeros(self.units, dtype=torch.int32, device=device)
            first = (
                self._prev_fp is None
                or self._prev_group is not group
                or self._prev_fp.shape != fp.shape
            )
            counts = torch.zeros(4, dtype=torch.int64, device=device)
            is_expert = (row_units % 2 == 1) & (row_units < 2 * self.num_layers)
            counts[1], counts[3] = is_expert.sum(), (~is_expert).sum()
            if first:
                flags.fill_(1)
                counts[0], counts[2] = counts[1], counts[3]
            else:
                changed = (fp != self._prev_fp).any(dim=1)
                flags[row_units[changed]] = 1
                counts[0] = (changed & is_expert).sum()
                counts[2] = (changed & ~is_expert).sum()
                for unit in always:
                    flags[unit] = 1
            if device.type == "cuda":
                torch.cuda.synchronize()
            fingerprint_s = time.perf_counter() - start
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX)
                torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
            close_units(flags, self.num_layers)
            self.refits += 1
            full = bool(flags.min().item())
            mask = flags.to(torch.uint8)
            # Void previous fingerprint until commit(): a mid-refit failure forces a full refit.
            self._prev_fp = None
            group.broadcast(mask, src=0)
            if device.type == "cuda":
                torch.cuda.current_stream().synchronize()
            selected = set(torch.nonzero(flags).flatten().tolist())
        return {
            "selected": selected,
            "tasks": [
                t for t, u in zip(self.all_tasks, self.task_units) if u in selected
            ],
            "names": [n for n, u in zip(self.names, self.name_units) if u in selected],
            "bytes": sum(
                b for b, u in zip(self.name_bytes, self.name_units) if u in selected
            ),
            "full": full,
            "first": first,
            "counts": counts.tolist(),
            "fp": fp,
            "group": group,
            "fingerprint_s": fingerprint_s,
            "plan_s": time.perf_counter() - start - fingerprint_s,
        }

    def commit(self, plan: dict[str, Any]) -> None:
        """Record the completed refit's fingerprints as the new baseline."""
        self._prev_fp, self._prev_group = plan["fp"], plan["group"]

    @staticmethod
    def guard(
        iterator: Iterable[tuple[str, torch.Tensor]], names: list[str]
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Assert that the filtered export yields the exact tensor sequence planned."""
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


def refit_skips_task(task: Any, *, skip_mtp: bool = False) -> bool:
    """Return True for init-only buffers, frozen Engram tables, and unheld MTP tasks."""
    mapping = getattr(task, "mapping", None)
    if mapping is None:
        return False
    if type(mapping).__name__ == "InitOnlyMapping":
        return True
    hf_param = getattr(mapping, "hf_param", None)
    names = hf_param.values() if isinstance(hf_param, dict) else [hf_param]
    for name in names:
        if not isinstance(name, str):
            return False
        if ".engram.embed." in name:
            weight = getattr(task, "param_weight", None)
            if weight is not None and weight.requires_grad:
                raise ValueError(
                    f"{name} is trainable; skipping it during refit would leave "
                    "the engine on stale Engram weights."
                )
            return True
        if skip_mtp and name.startswith("mtp."):
            return True
    return False


def is_dsv41_model(model: Any) -> bool:
    """Return whether ``model`` (wrapped or unwrapped) is a DeepSeek-V4.1 Megatron model."""
    from megatron.core.utils import unwrap_model

    core = unwrap_model(model)
    config = getattr(core, "config", None)
    return (
        getattr(config, "dsv4_version", None) == "v4.1"
        or type(core).__name__ == "DeepSeekV41Model"
    )


_MXFP4_TABLES: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _mxfp4_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    tables = _MXFP4_TABLES.get(device)
    if tables is None:
        bounds = torch.tensor(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
            dtype=torch.float32,
            device=device,
        )
        values = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
            dtype=torch.float32,
            device=device,
        )
        tables = (bounds, values)
        _MXFP4_TABLES[device] = tables
    return tables


class Dsv41EngineGridWeights:
    """Snap DeepSeek-V4.1 weights back onto the engine's MXFP4/FP8 grid after each step.

    Activates only for DeepSeek-V4.1 models whose matched parameters start on
    the engine grid; no-op for all other architectures.
    """

    RULES = (
        (
            "mxfp4",
            re.compile(
                r"[.]mlp[.]experts[.](?:local_experts[.][0-9]+[.])?linear_fc[12][.]weight[0-9]*$"
            ),
        ),
        (
            "fp8",
            re.compile(
                r"[.]self_attention[.]linear_(?:q_down_proj|q_up_proj|kv_proj|o_group_proj|proj)(?:[.]weight)?$"
            ),
        ),
        (
            "fp8",
            re.compile(r"[.]core_attention[.]indexer[.]linear_wq_b[.]weight$"),
        ),
        (
            "fp8",
            re.compile(r"[.]mlp[.]shared_experts[.]linear_fc[12][.]weight$"),
        ),
        ("fp8", re.compile(r"[.]engram[.]wkv[.]weight$")),
    )

    @classmethod
    def kind_of(cls, name: str, param: torch.Tensor) -> Optional[str]:
        """Return quantization kind ('mxfp4', 'fp8'), 'shape' if misaligned, or None."""
        if "dspark." in name:
            return None
        kind = next((k for k, rule in cls.RULES if rule.search("." + name)), None)
        if kind is None:
            return None
        if param.ndim != 2 or (kind == "mxfp4" and param.shape[1] % 32):
            return "shape"
        return kind

    @classmethod
    def applies(cls, model: Any) -> bool:
        """Return True only for DeepSeek-V4.1 models carrying matched grid weights."""
        if not is_dsv41_model(model):
            return False
        return any(
            cls.kind_of(name, param) is not None
            for name, param in model.named_parameters()
        )

    @staticmethod
    def on_grid(kind: str, weight: torch.Tensor, halves: bool) -> torch.Tensor:
        """Project ``weight`` onto its MXFP4 or block-32 FP8 quantization grid."""
        from megatron.bridge.models.conversion import quantization_utils as qu

        e8m0 = torch.float8_e8m0fnu
        rows, cols = weight.shape
        x = weight.to(torch.float32)
        if kind == "mxfp4":
            x = x.reshape(rows, cols // 32, 32)
            scale = qu.scale_from_amax(x.abs().amax(dim=-1), qu.FP4_E2M1_MAX, e8m0)[
                :, :, None
            ]
            n = x / scale
            bounds, values = _mxfp4_tables(x.device)
            magnitude = values[torch.bucketize(n.abs(), bounds)]
            out = torch.where(n < 0, -magnitude, magnitude) * scale
            return out.reshape(rows, cols).to(weight.dtype)
        if halves:
            return torch.cat(
                [
                    Dsv41EngineGridWeights.on_grid(kind, part, False)
                    for part in torch.chunk(weight, 2, dim=0)
                ]
            )
        block_rows, block_cols = (rows + 31) // 32, (cols + 31) // 32
        if (block_rows * 32, block_cols * 32) != (rows, cols):
            x = torch.nn.functional.pad(
                x, (0, block_cols * 32 - cols, 0, block_rows * 32 - rows)
            )
        blocks = x.view(block_rows, 32, block_cols, 32).transpose(1, 2)
        scale = qu.scale_from_amax(
            blocks.abs().amax(dim=(-1, -2)), qu.FP8_E4M3_MAX, e8m0
        )[:, :, None, None]
        out = (blocks / scale).to(torch.float8_e4m3fn).to(torch.float32) * scale
        out = out.transpose(1, 2).reshape(block_rows * 32, block_cols * 32)[
            :rows, :cols
        ]
        return out.to(weight.dtype)

    def __init__(self, worker: Any) -> None:
        self.tensors: list[tuple[str, torch.Tensor, bool]] = []
        self.steps = 0
        if not self.applies(worker.model):
            return
        cfg = worker.cfg["megatron_cfg"]["optimizer"]
        if (
            cfg.get("use_precision_aware_optimizer", False)
            and cfg.get("store_param_remainders", True)
            and not cfg.get("optimizer_cpu_offload", False)
        ):
            raise RuntimeError(
                "Engine-grid training requires policy.megatron_cfg.optimizer."
                "store_param_remainders=false so FP32 master weights accumulate updates."
            )
        with torch.no_grad():
            for name, param in worker.model.named_parameters():
                kind = self.kind_of(name, param)
                if kind is None or kind == "shape":
                    continue
                halves = kind == "fp8" and "linear_fc1" in name
                if int((self.on_grid(kind, param.data, halves) != param.data).sum()):
                    continue
                self.tensors.append((kind, param, halves))

    def snap(self) -> None:
        """Snap all tracked weights onto the engine grid in place."""
        with torch.no_grad():
            for kind, param, halves in self.tensors:
                param.data.copy_(self.on_grid(kind, param.data, halves))
        self.steps += 1
