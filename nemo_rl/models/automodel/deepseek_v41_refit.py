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

"""DeepSeek V4.1 checkpoint precision and owner-sharded Engram export."""

import torch
from nemo_automodel.components.models.deepseek_v41.state_dict_adapter import (
    DeepseekV41StateDictAdapter,
)
from torch import nn
from torch.distributed.tensor import DTensor, Shard

from nemo_rl.config.constants import ENGRAM_ROW_SLICE_MARKER

# Bound staging on non-owner ranks independently of the embedding table size.
_REFIT_ROW_CHUNK_BYTES = 64 * 1024**2


def refit_fp32_keys(
    model: nn.Module, state_dict: dict[str, torch.Tensor]
) -> frozenset[str]:
    """Keep V4.1 mHC, sinks, router and head in the adapter's export precision."""
    # Native HF modules have no AutoModel adapter.
    adapter = getattr(model, "state_dict_adapter", None)
    if not isinstance(adapter, DeepseekV41StateDictAdapter):
        return frozenset()
    return frozenset(
        key
        for key, dtype in adapter.forced_hf_dtype_mapping(state_dict).items()
        if dtype == "float32"
    )


def engram_row_slices(
    model: nn.Module,
    views: list[tuple[str, torch.Tensor]],
    process_group: torch.distributed.ProcessGroup,
) -> list[tuple[str, torch.Tensor]]:
    """Split the adapter's logical Engram table into rank-local refit views."""
    # A model without a state-dict adapter may also return the DTensor unchanged.
    adapter = getattr(model, "state_dict_adapter", None)
    if len(views) != 1 or not isinstance(adapter, DeepseekV41StateDictAdapter):
        raise TypeError(
            f"Expected rank-local tensors for {[name for name, _ in views]}"
        )
    fqn, view = views[0]
    if not isinstance(view, DTensor):
        raise TypeError(
            f"Expected an Engram DTensor for {fqn!r}, got {type(view).__name__}"
        )
    if (
        not fqn.endswith(".engram.embed.weight")
        or view.ndim != 2
        or view.placements != (Shard(0),)
        or view.device_mesh.get_group() is not process_group
    ):
        raise TypeError(
            f"Expected a 2D Shard(0) Engram table on the owner mesh for {fqn!r}, "
            f"got shape={tuple(view.shape)}, placements={view.placements}, "
            f"mesh={view.device_mesh}, expected group={process_group.group_name}"
        )

    # The adapter trims padding, so the last owner may have fewer or no rows.
    local = view.to_local()
    owners = view.device_mesh.size()
    start = view.device_mesh.get_local_rank() * ((view.size(0) + owners - 1) // owners)
    chunk_rows = max(
        1, _REFIT_ROW_CHUNK_BYTES // (view.size(1) * torch.bfloat16.itemsize)
    )
    # vLLM's load_engram_rows needs global offsets because its TP shards follow hash heads.
    slices = []
    for offset in range(0, local.size(0), chunk_rows):
        chunk = local[offset : offset + chunk_rows]
        key = f"{fqn}{ENGRAM_ROW_SLICE_MARKER}{start + offset}_{chunk.size(0)}"
        slices.append((key, chunk))
    return slices
