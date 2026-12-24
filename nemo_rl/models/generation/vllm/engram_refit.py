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

"""Stream DeepSeek V4.1 Engram rows into vLLM's local MXFP8 tables."""

import re
from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, cast

import torch

from nemo_rl.config.constants import ENGRAM_ROW_SLICE_MARKER
from nemo_rl.models.generation.vllm.quantization.fp8_train_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    MXFP8_VALUE_DTYPE,
)

if TYPE_CHECKING:
    # Avoid importing the CUDA model stack outside the vLLM worker.
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding
    from vllm.models.deepseek_v41.nvidia.vl_model import DeepseekV41ForCausalLM


@torch.no_grad()
def load_engram_rows(
    model: "DeepseekV41ForCausalLM", name: str, payload: torch.Tensor
) -> bool:
    """Consume a row slice on every TP rank, quantizing only locally owned rows."""
    base, marker, bounds = name.rpartition(ENGRAM_ROW_SLICE_MARKER)
    if not marker:
        return False
    if not re.fullmatch(r"layers\.\d+\.engram\.embed\.weight", base):
        raise ValueError(f"Unsupported DeepSeek V4.1 row slice: {name}")
    start, count = map(int, bounds.split("_"))
    (mapped,) = model.hf_to_vllm_mapper.apply_list([base])
    table = cast(
        "ParallelEngramEmbedding", model.get_submodule(mapped.removesuffix(".weight"))
    )
    if not 0 <= start < start + count <= table.num_embeddings:
        raise ValueError(
            f"Engram row slice exceeds table bounds for {name}: "
            f"[{start}, {start + count}) must be within [0, {table.num_embeddings})"
        )
    if payload.shape != (count, table.dim) or payload.dtype != torch.bfloat16:
        raise ValueError(
            f"Invalid Engram payload for {name}: expected {(count, table.dim)} "
            f"torch.bfloat16, got {tuple(payload.shape)} {payload.dtype}"
        )

    lo, hi = table.vocab_start_idx, table.vocab_end_idx
    # Peer and DP-shared tables do not have one private shard per lookup range.
    if (
        table.peer_rows
        or table.dp_shared_memory
        or not 0 <= lo < hi <= table.num_embeddings
        or table.block_size != MXFP8_BLOCK_SIZE
        or table.dim % MXFP8_BLOCK_SIZE
    ):
        raise ValueError(
            f"Unsupported Engram shard layout for {name}: peer_rows={table.peer_rows}, "
            f"dp_shared_memory={table.dp_shared_memory}, rows=[{lo}, {hi}) "
            f"of {table.num_embeddings}, dim={table.dim}, "
            f"block_size={table.block_size} (expected {MXFP8_BLOCK_SIZE})"
        )

    first, last = max(start, lo), min(start + count, hi)
    if first >= last:
        return True

    weight, scale = table.weight, table.weight_scale_inv
    weight_shape = (hi - lo, table.dim)
    scale_shape = (hi - lo, table.dim // MXFP8_BLOCK_SIZE)
    if (
        weight.is_meta
        or scale.is_meta
        or weight.dtype != MXFP8_VALUE_DTYPE
        or scale.dtype != MXFP8_SCALE_DTYPE
        or weight.shape != weight_shape
        or scale.shape != scale_shape
    ):
        raise ValueError(
            f"Unsupported Engram MXFP8 storage for {name}: "
            f"expected weight {weight_shape} {MXFP8_VALUE_DTYPE}, "
            f"got {tuple(weight.shape)} {weight.dtype} on {weight.device}, "
            f"expected scale {scale_shape} {MXFP8_SCALE_DTYPE}, "
            f"got {tuple(scale.shape)} {scale.dtype} on {scale.device}"
        )

    # Keep the optional vLLM quantization backend off unrelated refit paths.
    from vllm.model_executor.model_loader.reload.direct import mark_loaded

    from nemo_rl.models.generation.vllm.quantization.fp8 import quantize_mxfp8_weight

    rows = payload[first - start : last - start].contiguous()
    # Packed BF16 views can be contiguous without the kernel's 16-byte alignment.
    if rows.data_ptr() % 16:
        rows = rows.clone()
    values, scales = quantize_mxfp8_weight(rows)
    weight[first - lo : last - lo].copy_(values)
    scale[first - lo : last - lo].copy_(scales)
    # Report both parameters to direct reload when the last local row arrives.
    if last == hi:
        mark_loaded(model, mapped)
        mark_loaded(model, f"{mapped}_scale_inv")
    return True


def load_deepseek_v41_weights(
    model: "DeepseekV41ForCausalLM", policy_weights: Iterable[tuple[str, torch.Tensor]]
) -> Iterator[tuple[str, torch.Tensor]]:
    """Write Engram rows in place and yield the remaining HF weights to vLLM."""
    for name, tensor in policy_weights:
        # vLLM only allocates visual gate biases when it builds vision layers.
        if name.endswith(".ffn.gate.bias_vl") and model.config.vision_n_layers == 0:
            continue
        if not load_engram_rows(model, name, tensor):
            yield name, tensor
