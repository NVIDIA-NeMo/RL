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
from typing import Any, Optional

import torch

from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.async_utils import call_data_plane
from nemo_rl.data_plane.schema import (
    PREFIX_BLOCKS_TAG,
    PROMPT_LENGTH_TAG,
    ROUTER_EXCLUDED_ROWS,
    forest_step_padding_id,
)
from nemo_rl.experience.payload import VIOLATION_TAG_KEYS


async def pad_forest_step_rows(
    dp_client: Any,
    barrier: DataPlaneCheckpointBarrier,
    meta: KVBatchMeta,
    row_multiple: int,
) -> tuple[KVBatchMeta, Optional[KVBatchMeta]]:
    """Pad a Forest training batch once to the policy and critic row multiple.

    Pad rows copy the last row under new sample IDs with ``sample_mask``
    zeroed and router-excluded, so they extend the last group: the advantage
    stage splits a batch by group only when each group's rows are contiguous.
    A pad row has prompt length 0 and no prefix blocks, so it stores all its tokens
    and holds no tokens for another row when rows share prefixes.
    Returns the padded meta and the pad rows' meta for post-step cleanup, or
    ``(meta, None)``.
    """
    num_pad = -meta.size % row_multiple
    if num_pad == 0:
        return meta, None
    assert meta.tags is not None
    source = meta.size - 1
    source_id = meta.sample_ids[source]
    pad_ids = [forest_step_padding_id(source_id, index) for index in range(num_pad)]
    # Fetch the source once and write it once per copy, so no data-plane
    # call repeats a sample ID.
    fields = await call_data_plane(
        dp_client,
        "get_samples",
        offload_sync=True,
        sample_ids=[source_id],
        partition_id=meta.partition_id,
        select_fields=list(meta.fields or []),
    )
    fields["sample_mask"] = torch.zeros_like(fields["sample_mask"])
    # Copies are not data, so routers skip them even when the source is real.
    fields[ROUTER_EXCLUDED_ROWS] = torch.ones_like(fields[ROUTER_EXCLUDED_ROWS])
    # Ownerless padding of the source's dispatch group.
    tag = (
        dict(meta.tags[source])
        | {
            "logical_rollout_id": None,
            "logical_slot": None,
            "segment_index": None,
            "segment_count": 0,
            "is_execution_padding": True,
            "uses_borrowed_input": True,
        }
        | {key: 0 for key in VIOLATION_TAG_KEYS if key in meta.tags[source]}
        # Routers skip the tokens a row stores, not a prompt that another row holds for it.
        | ({PROMPT_LENGTH_TAG: 0} if PROMPT_LENGTH_TAG in meta.tags[source] else {})
        | ({PREFIX_BLOCKS_TAG: []} if PREFIX_BLOCKS_TAG in meta.tags[source] else {})
    )
    async with barrier.mutation("other"):
        for pad_id in pad_ids:
            await call_data_plane(
                dp_client,
                "put_samples",
                offload_sync=True,
                sample_ids=[pad_id],
                partition_id=meta.partition_id,
                fields=fields,
                tags=[dict(tag)],
            )
    pad_meta = KVBatchMeta(
        partition_id=meta.partition_id,
        task_name=meta.task_name,
        sample_ids=pad_ids,
        fields=list(meta.fields or []),
        sequence_lengths=(
            [meta.sequence_lengths[source]] * num_pad
            if meta.sequence_lengths is not None
            else None
        ),
        tags=[dict(tag) for _ in pad_ids],
    )
    return meta.concat(pad_meta), pad_meta
