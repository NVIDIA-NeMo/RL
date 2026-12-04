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
"""Shared prefixes on the rows of ``token_capture.forest.enabled``, on CPU.

Uses real capture, staging and finalization, the driver's ``shard_meta_for_dp`` and
the controller's advantage stage. Generation and storage are doubles.
"""

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("nemo_gym", reason="requires the paired Gym checkout")

from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
from nemo_rl.algorithms.forest_utils.utils import pad_forest_step_rows
from nemo_rl.algorithms.single_controller_utils.utils import tensor_field
from nemo_rl.data_plane import KVBatchMeta
from nemo_rl.data_plane.adapters.noop import NoOpDataPlaneClient
from nemo_rl.data_plane.grouping import row_group_ids
from nemo_rl.data_plane.preshard import shard_meta_for_dp
from nemo_rl.data_plane.schema import (
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    ROUTER_EXCLUDED_ROWS,
    SHARED_PREFIX,
)
from nemo_rl.data_plane.tq_token_sink import TQTokenSink, TQTokenSource
from nemo_rl.experience.rollout_reassembler import RolloutReassembler
from nemo_rl.models.generation.capture_context import decide_capture_input
from tests.unit.experience.test_logical_owner_finalization import (
    capture_segment,
    finalize,
    gym_harness,
)
from tests.unit.single_controller.test_logical_advantage import _controller

pytestmark = pytest.mark.nemo_gym


@pytest.fixture
def captured(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple]:
    """Capture harness, data plane, finalizer and the root prompt a test may rewrite."""
    plane = NoOpDataPlaneClient()
    plane.register_partition("staged", [], 128, ["finalize"])
    plane.register_partition("train", [], 128, ["train"])
    source = TQTokenSource(plane, staging_partition="staged")
    root_prompt = [10, 11]
    harness = gym_harness.make_capture_harness(
        monkeypatch,
        tmp_path,
        sink=TQTokenSink(plane, staging_partition="staged"),
        fetch_prefix=lambda keys: source.fetch_prefix_chains(keys).expanded,
        root_prompt=root_prompt,
        decide_input=decide_capture_input,
    )
    finalizer = RolloutReassembler(
        plane,
        partition_id="train",
        staging_partition="staged",
        pad_token_id=0,
        max_seq_len=1024,
    )
    yield harness, plane, finalizer, root_prompt
    harness.client.close()
    asyncio.run(harness.ledger.close())
    plane.close()


def _held_counts(meta: KVBatchMeta) -> list[int]:
    """Per row, the prompt tokens the driver leaves to the holder row of its prompt.

    All rows fit one microbatch, and MTP is off, so a dependent row keeps one token.
    """
    (shard,) = shard_meta_for_dp(
        meta,
        dp_world=1,
        sequence_packing_args={
            "algorithm": "modified_first_fit_decreasing",
            "input_key": "input_ids",
            "input_lengths_key": "input_lengths",
            "sequence_length_pad_multiple": 1,
            "max_tokens_per_microbatch": 1024,
            "shared_prefix_halo": 1,
        },
    )
    held = dict(zip(shard.sample_ids, shard.extra_info[SHARED_PREFIX], strict=True))
    return [held[sample_id] for sample_id in meta.sample_ids]


def test_rows_with_the_group_prompt_share_it_and_each_rollout_keeps_one_advantage(
    captured: tuple,
) -> None:
    """One branch and one compaction: which rows share, and the advantages."""
    harness, plane, finalizer, root_prompt = captured
    # Rollout group_g0: a first call, two continuations of it (a branch), then a new
    # root with a rewritten prompt (a compaction). Rollout group_g1: one call.
    first = gym_harness.assert_clean(harness.post("group_g0", gym_harness.HISTORY))
    branches = [
        gym_harness.assert_clean(
            harness.post(
                "group_g0",
                gym_harness.HISTORY
                + first["output"]
                + [{"role": "user", "content": f"observation {index}"}],
            )
        )
        for index in range(2)
    ]
    root_prompt[:] = [12, 13]
    rewritten = gym_harness.assert_clean(harness.post("group_g0", gym_harness.HISTORY))
    root_prompt[:] = [10, 11]
    manifest = harness.manifest("group_g0")
    first_call = manifest.records[0].model_call_id
    assert [record.parent_call_id for record in manifest.records] == [
        None,
        first_call,
        first_call,
        None,
    ]
    branched = {
        "scope": "group_g0",
        "manifest": manifest,
        "ids": [reply["id"] for reply in (first, *branches, rewritten)],
    }
    sibling = capture_segment(harness, "group_g1")

    meta = finalize(finalizer, [[branched], [sibling]]).meta

    assert meta.sample_ids == [
        "group_g0_s0",  # first call and the first continuation
        "group_g0_s1",  # first call and the second continuation
        "group_g0_s2",  # the rewritten root
        "group_g1_s0",
    ]
    tags = meta.tags
    assert row_group_ids(meta) == ["group"] * 4
    assert [tag[PROMPT_LENGTH_TAG] for tag in tags] == [2, 2, 2, 2]
    digests = [tag[PROMPT_DIGEST_TAG] for tag in tags]
    # Three rows start with the group's prompt and one with the rewritten prompt.
    assert digests[0] == digests[1] == digests[3]
    assert digests[0] != digests[2]
    data = plane.get_samples(meta.sample_ids, "train", meta.fields)
    token_mask = tensor_field(data, "token_mask").bool()
    # No prompt token that a row may share carries loss.
    assert not token_mask[:, :2].any()
    # The rows with the group's prompt store it once, across both rollouts.
    assert _held_counts(meta) == [0, 1, 0, 1]

    _, has_training_tokens = asyncio.run(_controller(meta, data)._advantage_stage(meta))
    assert has_training_tokens
    advantages = tensor_field(data, "advantages")
    # Rewards 1 and 2 give the rollouts -0.5 and +0.5. The three rows of group_g0 carry
    # its one value.
    assert [advantages[row][token_mask[row]].unique().tolist() for row in range(4)] == [
        [-0.5],
        [-0.5],
        [-0.5],
        [0.5],
    ]
    assert data["sample_mask"].flatten().tolist() == [1, 1, 1, 1]


def test_the_rows_of_a_rejected_rollout_do_not_share(captured: tuple) -> None:
    """Rows that publish a copy of a verified row's tokens get prompt length 0."""
    harness, plane, finalizer, _ = captured
    verified = [capture_segment(harness, "group_g0") for _ in range(3)]
    rejected = capture_segment(harness, "group_g1", child=True)
    # Corrupt a committed call, so that rollout group_g1 fails verification.
    key = rejected["manifest"].records[-1].staging_key
    plane._partitions["staged"].rows[key]["digest_bytes"][0] ^= 1

    meta = finalize(finalizer, [verified, [rejected]]).meta

    assert [tag["uses_borrowed_input"] for tag in meta.tags] == [False] * 3 + [True]
    input_ids = tensor_field(
        plane.get_samples(meta.sample_ids, "train", ["input_ids"]), "input_ids"
    )
    # Every published row starts with the group's prompt, borrowed or not.
    assert input_ids[:, :2].tolist() == [[10, 11]] * 4
    # Only the three rows of the verified rollout may share it.
    assert [tag[PROMPT_LENGTH_TAG] for tag in meta.tags] == [2, 2, 2, 0]
    digests = [tag[PROMPT_DIGEST_TAG] for tag in meta.tags]
    assert len(set(digests[:3])) == 1
    assert digests[0] != digests[3]
    assert _held_counts(meta) == [0, 1, 1, 0]


def test_execution_padding_rows_store_their_prompt(captured: tuple) -> None:
    """The controller gives its padding rows prompt length 0, so no row holds their prompt."""
    harness, plane, finalizer, _ = captured
    owners = [[capture_segment(harness, scope)] for scope in ("group_g0", "group_g1")]
    meta = finalize(finalizer, owners).meta
    assert _held_counts(meta) == [0, 1]

    padded, padding = asyncio.run(
        pad_forest_step_rows(plane, DataPlaneCheckpointBarrier(), meta, 4)
    )

    assert padded.sample_ids == meta.sample_ids + padding.sample_ids
    is_padding = [tag["is_execution_padding"] for tag in padded.tags]
    assert is_padding == [False, False, True, True]
    assert [tag[PROMPT_LENGTH_TAG] for tag in padded.tags] == [2, 2, 0, 0]
    # A dispatch with a row that lacks the digest tag packs without sharing.
    assert all(PROMPT_DIGEST_TAG in tag for tag in padded.tags)
    # The expert-bias statistics skip the tokens a copy stores, so it stores them all.
    assert _held_counts(padded) == [0, 1, 0, 0]
    data = plane.get_samples(
        padded.sample_ids, "train", ["sample_mask", ROUTER_EXCLUDED_ROWS]
    )
    assert tensor_field(data, ROUTER_EXCLUDED_ROWS).flatten().tolist() == [
        False,
        False,
        True,
        True,
    ]
    assert tensor_field(data, "sample_mask").flatten().tolist() == [1, 1, 0, 0]
