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
"""Opt-in GPU memory diagnostics for policy training.

``NRL_MEMORY_DEBUG`` (any value except empty, ``0`` or ``false``) prints, per rank and training phase, the memory allocated
now, the peak allocated since the previous phase, the allocator's reservation and
the whole device's usage (including NCCL and other processes), as lines starting
with ``[NRL_MEM]``.

``NRL_MEMORY_SNAPSHOT_DIR=<dir>`` also records allocator history during the first
``NRL_MEMORY_SNAPSHOT_STEPS`` (default 2) training steps. Ranks listed in
``NRL_MEMORY_SNAPSHOT_RANKS`` (default ``0``; every integer in the value counts, so
``r0r128`` works where a config parser would mangle ``0,128``) dump ``rank<r>_step<n>.pickle`` after
each recorded step, and any rank dumps ``rank<r>_oom.pickle`` when training fails
with an OOM or a NCCL error. Open the pickles at https://pytorch.org/memory_viz.
"""

import os
import re
from typing import Optional

import torch

_GIB = 1024**3


def memory_debug_enabled() -> bool:
    return os.environ.get("NRL_MEMORY_DEBUG", "").lower() not in ("", "0", "false")


def log_cuda_memory(tag: str, rank: Optional[int] = None) -> None:
    """Print current/peak/reserved/device memory for ``tag``, then reset the peak."""
    if not memory_debug_enabled() or not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info()
    print(
        f"[NRL_MEM] rank={rank} {tag}: "
        f"alloc={torch.cuda.memory_allocated() / _GIB:.2f} "
        f"peak={torch.cuda.max_memory_allocated() / _GIB:.2f} "
        f"reserved={torch.cuda.memory_reserved() / _GIB:.2f} "
        f"device_used={(total - free) / _GIB:.2f} GiB",
        flush=True,
    )
    torch.cuda.reset_peak_memory_stats()


class MemorySnapshotRecorder:
    """Records allocator history for the first few training steps (see module doc)."""

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.dir = os.environ.get("NRL_MEMORY_SNAPSHOT_DIR")
        self.steps = int(os.environ.get("NRL_MEMORY_SNAPSHOT_STEPS", "2"))
        ranks = os.environ.get("NRL_MEMORY_SNAPSHOT_RANKS", "0")
        self.dump_ranks = {int(r) for r in re.findall(r"\d+", ranks)}
        self.step = 0
        self.recording = False

    @property
    def enabled(self) -> bool:
        return bool(self.dir) and torch.cuda.is_available()

    def start_step(self) -> None:
        if not self.enabled or self.recording or self.step >= self.steps:
            return
        os.makedirs(self.dir, exist_ok=True)
        torch.cuda.memory._record_memory_history(
            enabled="all", context="all", stacks="python", max_entries=1_000_000
        )
        self.recording = True

    def _dump(self, name: str) -> None:
        path = os.path.join(self.dir, f"rank{self.rank}_{name}.pickle")
        torch.cuda.memory._dump_snapshot(path)
        print(f"[NRL_MEM] rank={self.rank} memory snapshot: {path}", flush=True)

    def end_step(self) -> None:
        if not self.recording:
            return
        self.step += 1
        if self.rank in self.dump_ranks:
            self._dump(f"step{self.step}")
        if self.step >= self.steps:
            torch.cuda.memory._record_memory_history(enabled=None)
            self.recording = False

    def on_failure(self) -> None:
        if self.recording:
            try:
                self._dump("oom")
            except Exception as e:  # never mask the original error
                print(f"[NRL_MEM] rank={self.rank} snapshot dump failed: {e}")
