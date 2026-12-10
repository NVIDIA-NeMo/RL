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
"""Refit helpers for model-owned (owner-sharded) DTensor parameters.

Some AutoModel models keep a huge parameter (for example the Qwen4 PLE n-gram
embedding table) sharded across an owner group and consume the local shard
directly. Such parameters carry the ``_nemo_model_owned_grad_divisor`` marker
and must never be materialized with ``DTensor.full_tensor()``. The helpers here
export their rank-local HF checkpoint views and, for colocated IPC refit,
broadcast the disjoint views one at a time so each rollout rank receives the
complete checkpoint-key stream.
"""

import math
from typing import Generator

import torch
from torch import nn
from torch.distributed.tensor import DTensor

MODEL_OWNED_GRAD_DIVISOR_ATTR = "_nemo_model_owned_grad_divisor"


def get_model_owned_grad_divisor(parameter: nn.Parameter | None) -> float | None:
    """Read and validate AutoModel's model-owned DTensor marker."""
    if parameter is None:
        return None
    raw_divisor = getattr(parameter, MODEL_OWNED_GRAD_DIVISOR_ATTR, None)
    if raw_divisor is None:
        return None
    if isinstance(raw_divisor, bool) or not isinstance(raw_divisor, (int, float)):
        raise TypeError(
            f"{MODEL_OWNED_GRAD_DIVISOR_ATTR} must be a positive number, "
            f"got {type(raw_divisor).__name__}"
        )
    divisor = float(raw_divisor)
    if not math.isfinite(divisor) or divisor <= 0:
        raise ValueError(
            f"{MODEL_OWNED_GRAD_DIVISOR_ATTR} must be finite and positive, "
            f"got {raw_divisor!r}"
        )
    return divisor


def mark_owner_sharded_tables(model: nn.Module) -> int:
    """Mark owner-sharded embedding tables that carry no model-owned marker.

    Newer AutoModel (e.g. the Qwen4-35B-A3B support) converts each Engram
    n-gram table to a ``Shard(0)`` DTensor in
    ``_nemo_prepare_model_owned_dtensors`` and has FSDP ignore it, but sets no
    ``_nemo_model_owned_grad_divisor``. Without the marker, refit treats the
    table as an ordinary DTensor: the state-dict adapter exports only this
    rank's checkpoint shards, so the manifest (from one rank) and the streamed
    keys (from every rank) disagree. NeMo RL only uses the marker to select
    the disjoint-view refit path, so a divisor of 1.0 is enough.

    Idempotent; call it before building a refit manifest or stream, since
    ``Module.to()`` may swap DTensor parameters and drop attributes.

    Returns:
        The number of parameters newly marked.
    """
    marked = 0
    for module in model.modules():
        if not callable(getattr(module, "parallelize_weight", None)):
            continue
        if getattr(module, "owner_group_pending", True) or getattr(
            module, "process_group", None
        ) is None:
            continue
        weight = getattr(module, "weight", None)
        if isinstance(weight, DTensor) and get_model_owned_grad_divisor(weight) is None:
            setattr(weight, MODEL_OWNED_GRAD_DIVISOR_ATTR, 1.0)
            marked += 1
    return marked


def get_model_owned_process_group(
    parameter: nn.Parameter,
) -> torch.distributed.ProcessGroup:
    """Resolve the owner group from a marked model-owned DTensor's mesh."""
    if not isinstance(parameter, DTensor):
        raise TypeError(
            f"A parameter marked with {MODEL_OWNED_GRAD_DIVISOR_ATTR} must be "
            f"a DTensor, got {type(parameter).__name__}"
        )
    if parameter.device_mesh.ndim != 1:
        raise ValueError(
            "Model-owned DTensor refit requires a one-dimensional owner mesh, "
            f"got ndim={parameter.device_mesh.ndim}"
        )
    return parameter.device_mesh.get_group()


def gather_model_owned_manifest(
    local_manifest: dict[str, tuple[torch.Size, torch.dtype]],
    process_group: torch.distributed.ProcessGroup,
) -> dict[str, tuple[torch.Size, torch.dtype]]:
    """Collect the disjoint HF views of one model-owned DTensor (metadata only)."""
    gathered: list[dict[str, tuple[torch.Size, torch.dtype]] | None] = [
        None
    ] * torch.distributed.get_world_size(process_group)
    torch.distributed.all_gather_object(gathered, local_manifest, group=process_group)

    merged: dict[str, tuple[torch.Size, torch.dtype]] = {}
    for owner_rank, manifest in enumerate(gathered):
        if manifest is None:
            raise RuntimeError(
                f"Missing model-owned refit manifest from owner rank {owner_rank}"
            )
        for name, metadata in manifest.items():
            if name in merged:
                raise ValueError(
                    "Model-owned HF checkpoint views must have one owner; "
                    f"{name!r} was exported by multiple ranks"
                )
            merged[name] = metadata
    return merged


def replicate_model_owned_hf_tensors(
    local_tensors: list[tuple[str, torch.Tensor]],
    *,
    process_group: torch.distributed.ProcessGroup,
    target_dtype: torch.dtype,
    device: torch.device,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Broadcast disjoint checkpoint views one at a time for rollout refit.

    A rank holds at most one remote physical checkpoint view in addition to its
    normal refit staging buffers; ``full_tensor()`` is never called.
    """
    local_by_name = dict(local_tensors)
    if len(local_by_name) != len(local_tensors):
        raise ValueError("Model-owned HF checkpoint view names must be unique per rank")
    local_metadata = [(name, tuple(tensor.shape)) for name, tensor in local_tensors]
    owner_world_size = torch.distributed.get_world_size(process_group)
    gathered_metadata: list[list[tuple[str, tuple[int, ...]]] | None] = [
        None
    ] * owner_world_size
    torch.distributed.all_gather_object(
        gathered_metadata, local_metadata, group=process_group
    )

    owner_global_ranks = torch.distributed.get_process_group_ranks(process_group)
    owner_group_rank = torch.distributed.get_rank(process_group)
    seen_names: set[str] = set()
    ordered_metadata: list[tuple[int, str, tuple[int, ...]]] = []
    for source_group_rank, source_metadata in enumerate(gathered_metadata):
        if source_metadata is None:
            raise RuntimeError(
                "Missing model-owned tensor metadata from owner rank "
                f"{source_group_rank}"
            )
        for name, shape in source_metadata:
            if name in seen_names:
                raise ValueError(
                    "Model-owned HF checkpoint views must have one owner; "
                    f"{name!r} was exported by multiple ranks"
                )
            seen_names.add(name)
            ordered_metadata.append((source_group_rank, name, shape))

    if owner_group_rank == 0:
        tensor_bytes = [
            torch.Size(shape).numel() * target_dtype.itemsize
            for _, _, shape in ordered_metadata
        ]
        print(
            "Model-owned refit: broadcasting "
            f"{len(ordered_metadata)} checkpoint views "
            f"({sum(tensor_bytes) / 1024**3:.2f} GiB logical total, "
            f"{max(tensor_bytes, default=0) / 1024**2:.2f} MiB largest view) "
            f"across {owner_world_size} owner ranks one view at a time",
            flush=True,
        )

    for source_group_rank, name, shape in ordered_metadata:
        if source_group_rank == owner_group_rank:
            tensor = local_by_name[name].to(target_dtype, non_blocking=True).contiguous()
            if tuple(tensor.shape) != shape:
                raise ValueError(
                    f"Local model-owned tensor shape changed for {name!r}: "
                    f"{tuple(tensor.shape)} != {shape}"
                )
        else:
            tensor = torch.empty(shape, dtype=target_dtype, device=device)

        torch.distributed.broadcast(
            tensor, src=owner_global_ranks[source_group_rank], group=process_group
        )
        yield name, tensor
        del tensor


def snapshot_model_owned_markers(model: nn.Module) -> dict[str, float]:
    """Record the model-owned marker of every parameter by FQN."""
    return {
        name: divisor
        for name, parameter in model.named_parameters()
        if (divisor := get_model_owned_grad_divisor(parameter)) is not None
    }


def restore_model_owned_markers(model: nn.Module, markers: dict[str, float]) -> None:
    """Re-attach markers that ``Module.to()`` may have dropped."""
    if not markers:
        return
    parameter_map = dict(model.named_parameters())
    for name, divisor in markers.items():
        parameter = parameter_map.get(name)
        if parameter is None:
            raise RuntimeError(
                f"Model device conversion removed model-owned parameter {name!r}"
            )
        if not isinstance(parameter, DTensor):
            raise TypeError(
                "Model-owned parameter must remain a DTensor after device "
                f"conversion: {name!r} became {type(parameter).__name__}"
            )
        setattr(parameter, MODEL_OWNED_GRAD_DIVISOR_ATTR, divisor)
