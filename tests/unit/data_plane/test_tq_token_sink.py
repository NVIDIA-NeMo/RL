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

"""TQTokenSink / TQTokenSource against a live TQ backend.

Runs NeMo-Gym's installable conformance kit (golden call sequences →
byte-exact digests, manifests, and linearized rows) over the TransferQueue
implementations — the framework-CI half of Gym's published conformance
contract (the other half runs inside Gym itself, verifying its digest
implementation against the same golden_vectors.json) — plus the
protocol edges the kit does not cover (missing keys, stage failure shape).
"""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

nemo_gym = pytest.importorskip("nemo_gym.token_id_capture.staging")

# The request-metadata keys the Megatron chat endpoint writes for the prompt
# preparer; the tests below play that endpoint.
from megatron.core.inference.inference_request import (  # noqa: E402
    PREFIX_EOS_TOKEN_ID_FIELD,
    PREFIX_EXPANDED_TOKEN_COUNT_FIELD,
    PREFIX_MEDIA_COUNT_FIELD,
    PREFIX_TEMPLATE_TOKEN_IDS_FIELD,
)
from nemo_gym.token_id_capture.staging.protocols import (  # noqa: E402
    StagingSink as TokenSinkProtocol,
)
from nemo_gym.token_id_capture.staging.protocols import (  # noqa: E402
    StagingSource as TokenSourceProtocol,
)

from nemo_rl.data_plane.schema import (  # noqa: E402
    ROUTED_EXPERTS_FIELD,
    SAMPLER_TOPK_FIELDS,
    SAMPLER_TOPK_LOGPROBS_FIELD,
    SAMPLER_TOPK_TOKEN_IDS_FIELD,
)
from nemo_rl.data_plane.tq_token_sink import (  # noqa: E402
    MEDIA_METADATA_FIELDS,
    MEDIA_STAGING_FIELDS,
    MEDIA_TENSOR_COLUMNS,
    STAGING_FIELDS,
    ChainPrefixCache,
    StagedPrefix,
    TQTokenSink,
    TQTokenSource,
    generation_cut_staging_key,
    resolve_admission_prefix,
    resolve_admission_prefix_chains,
    validate_media_tensors,
)
from nemo_rl.models.generation.megatron.token_capture import (  # noqa: E402
    MEDIA_PREV_COUNT_KEY,
    MEDIA_PREV_SIZES_KEY,
    MINF_CAPTURE_PARAMS_FIELD,
    TQMegatronPromptPreparer,
    TQMegatronTokenStager,
    _delta_align_minf_routing_indices,
    _new_media_tensors,
    slice_media_tensors,
)
from nemo_rl.models.generation.openai_server_utils import ThinkTagIds  # noqa: E402
from tests.unit.data_plane.token_capture_test_fixtures import (  # noqa: E402
    build_fixture_artifacts,
    fixture_names,
)

STAGING_PARTITION = "rollout_staging_test"
STAGING_PARTITION_TOPK = "rollout_staging_topk_test"

pytestmark = pytest.mark.nemo_gym


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


@pytest.mark.nemo_gym
def test_gym_staging_package_is_importable_in_the_nemo_gym_lane():
    """The --nemo-gym-only lane installs the extra; a missing staging package
    means the Gym pin moved off the capture branch and every capture test
    below has silently degraded to a skip."""
    import nemo_gym.token_id_capture.staging  # noqa: F401


class _RecordingClient:
    """Pass-through DataPlaneClient that records put/get/clear traffic."""

    def __init__(self, client, *, fail_put: Exception | None = None, fail_clear=None):
        self.client = client
        self.puts: list[list[str]] = []
        self.put_kwargs: list[dict] = []
        self.gets: list[list[str]] = []
        self.clears: list[list[str]] = []
        self.fail_put = fail_put
        self.fail_clear = fail_clear

    def register_partition(self, **kwargs):
        return self.client.register_partition(**kwargs)

    def put_samples(self, **kwargs):
        self.puts.append(list(kwargs["fields"].keys()))
        self.put_kwargs.append(kwargs)
        if self.fail_put is not None:
            raise self.fail_put
        return self.client.put_samples(**kwargs)

    def get_samples(self, **kwargs):
        self.gets.append(list(kwargs["select_fields"]))
        return self.client.get_samples(**kwargs)

    def clear_samples(self, **kwargs):
        self.clears.append(list(kwargs["sample_ids"] or []))
        if self.fail_clear is not None:
            raise self.fail_clear
        return self.client.clear_samples(**kwargs)


MEDIA_PARTITION = "rollout_staging_media_test"


@pytest.fixture()
def media_partition(tq_client):
    tq_client.register_partition(
        partition_id=MEDIA_PARTITION,
        fields=STAGING_FIELDS + list(MEDIA_STAGING_FIELDS),
        num_samples=64,
        consumer_tasks=["finalize"],
    )
    yield MEDIA_PARTITION
    tq_client.clear_samples(sample_ids=None, partition_id=MEDIA_PARTITION)


def _still(*, dtype=torch.bfloat16, sizes=((2, 4), (4, 2)), patch_size=2):
    """Packed-patch still images: ``sizes`` are (h, w) per image."""
    sizes_t = torch.tensor(sizes, dtype=torch.int32)
    patches = int((sizes_t[:, 0] * sizes_t[:, 1]).sum()) // patch_size**2
    feature = 3 * patch_size**2
    imgs = torch.arange(patches * feature, dtype=torch.float32).reshape(
        1, patches, feature
    )
    return {"imgs": imgs.to(dtype), "imgs_sizes": sizes_t}


def _video(*, frames=(1,), patch_size=2, dtype=torch.float16):
    per_frame = [(2, 2)] * sum(frames)
    bundle = _still(dtype=dtype, sizes=per_frame, patch_size=patch_size)
    bundle["num_frames"] = torch.tensor(frames, dtype=torch.int32)
    return bundle


def _assert_same_tensor(actual, expected):
    assert actual.dtype == expected.dtype
    assert tuple(actual.shape) == tuple(expected.shape)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_media_rows_round_trip_in_a_single_put(tq_client, media_partition):
    client = _RecordingClient(tq_client)
    sink = TQTokenSink(
        client,
        staging_partition=media_partition,
        capture_media=True,
        media_pixel_dtype=torch.bfloat16,
    )
    source = TQTokenSource(
        client, staging_partition=media_partition, capture_media=True
    )
    chain, _, _ = build_fixture_artifacts("worked_example")
    single, _, _ = build_fixture_artifacts("single_call")
    records = [*chain[:2], single[0]]
    still, video = _still(), _video(frames=(1,), dtype=torch.bfloat16)
    bundles = [still, video, None]  # bf16 still, one-frame video, text call
    for record, bundle in zip(records, bundles, strict=True):
        assert sink.stage(record, attachments=bundle).ok
    # TQ keeps one dtype per field across live rows (a mismatch is swallowed by
    # the controller and drops the row's shape metadata), so the text call's
    # sentinels must share each column's dtype with the real rows.
    # Read rows separately: real patches [N, 3*P*P] and empty [1, 1]
    # sentinels cannot share one jagged tensor. Production fetch_media also
    # excludes empty rows before batching real media.
    raw_rows = [
        tq_client.get_samples(
            partition_id=media_partition,
            sample_ids=[record.staging_key],
            select_fields=list(MEDIA_TENSOR_COLUMNS.values()),
        )
        for record in records
    ]
    for column in MEDIA_TENSOR_COLUMNS.values():
        dtypes = {row[column].dtype for row in raw_rows}
        assert len(dtypes) == 1, (column, dtypes)
    # One put per call, each carrying token, flag, and tensor columns.
    assert len(client.puts) == 3
    for fields in client.puts:
        assert set(MEDIA_STAGING_FIELDS) <= set(fields)
        assert set(STAGING_FIELDS) <= set(fields)

    keys = [record.staging_key for record in records]
    fetched = source.fetch_for_finalization(keys)
    assert client.gets[-1] == STAGING_FIELDS + MEDIA_METADATA_FIELDS
    assert [item.media_present for item in fetched] == [True, True, False]
    assert [item.media_has_frames for item in fetched] == [False, True, False]

    [got_still] = source.fetch_media([fetched[0]])
    _assert_same_tensor(got_still.imgs, still["imgs"])
    _assert_same_tensor(got_still.imgs_sizes, still["imgs_sizes"])
    assert got_still.num_frames is None
    [got_video] = source.fetch_media([fetched[1]])
    _assert_same_tensor(got_video.imgs, video["imgs"])
    _assert_same_tensor(got_video.num_frames, video["num_frames"])
    assert client.gets[-1] == list(MEDIA_TENSOR_COLUMNS.values())
    # Rows that cannot share one nested column are rejected before the read.
    reads = len(client.gets)
    with pytest.raises(ValueError, match="uniform media_has_frames"):
        source.fetch_media([fetched[0], fetched[1]])
    with pytest.raises(ValueError, match="media_present=True"):
        source.fetch_media([fetched[2]])
    assert len(client.gets) == reads
    assert source.fetch_media([]) == []


def test_batched_media_read_returns_ragged_rows_in_request_order(
    tq_client, media_partition
):
    client = _RecordingClient(tq_client)
    sink = TQTokenSink(
        client,
        staging_partition=media_partition,
        capture_media=True,
        media_pixel_dtype=torch.bfloat16,
    )
    source = TQTokenSource(
        client, staging_partition=media_partition, capture_media=True
    )
    records, _, _ = build_fixture_artifacts("worked_example")
    small = _still(sizes=((2, 2),))
    large = _still(sizes=((4, 4), (2, 6)))
    assert sink.stage(records[0], attachments=small).ok
    assert sink.stage(records[1], attachments=large).ok
    fetched = source.fetch_for_finalization([r.staging_key for r in records[:2]])
    reads = len(client.gets)
    parts = source.fetch_media([fetched[1], fetched[0]])
    assert len(client.gets) == reads + 1  # one batched tensor read
    _assert_same_tensor(parts[0].imgs, large["imgs"])
    _assert_same_tensor(parts[1].imgs, small["imgs"])
    _assert_same_tensor(parts[0].imgs_sizes, large["imgs_sizes"])


def test_text_only_partition_never_touches_media_columns(tq_client, staging_partition):
    client = _RecordingClient(tq_client)
    sink = TQTokenSink(client, staging_partition=staging_partition)
    source = TQTokenSource(client, staging_partition=staging_partition)
    records, _, _ = build_fixture_artifacts("single_call")
    assert sink.stage(records[0]).ok
    assert not (set(MEDIA_STAGING_FIELDS) & set(client.puts[0]))
    [item] = source.fetch_for_finalization([records[0].staging_key])
    assert client.gets[-1] == STAGING_FIELDS
    assert (item.media_present, item.media_has_frames) == (False, False)
    with pytest.raises(ValueError, match="media-enabled"):
        source.fetch_media([item])
    # A text-only sink must reject attachments rather than drop them.
    result = sink.stage(records[0], attachments=_still())
    assert not result.ok and "media-enabled" in (result.error or "")
    assert len(client.puts) == 1


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: {},
        lambda b: {"imgs": b["imgs"]},  # missing imgs_sizes
        lambda b: {**b, "extra": torch.ones(1)},
        lambda b: {**b, "imgs": b["imgs"].tolist()},
        lambda b: {**b, "imgs": b["imgs"][:, :0]},
        lambda b: {**b, "imgs": b["imgs"].to(torch.int64)},
        lambda b: {**b, "imgs": b["imgs"].to(torch.float16)},  # not the column dtype
        lambda b: {**b, "imgs": b["imgs"][0]},  # 2-D
        lambda b: {**b, "imgs": b["imgs"][:, :, :11]},  # not 3*P*P
        lambda b: {**b, "imgs_sizes": b["imgs_sizes"].to(torch.float32)},
        lambda b: {**b, "imgs_sizes": b["imgs_sizes"] + 1},  # not patch aligned
        lambda b: {**b, "imgs_sizes": b["imgs_sizes"][:1]},  # patch total mismatch
        lambda b: {**b, "imgs_sizes": b["imgs_sizes"] * 0},
        lambda b: {**b, "num_frames": torch.tensor([1], dtype=torch.int32)},  # sum != N
        lambda b: {**b, "num_frames": torch.tensor([[2]], dtype=torch.int32)},
        lambda b: {**b, "num_frames": torch.tensor([2.0])},
        lambda b: {**b, "num_frames": torch.tensor([2**31], dtype=torch.int64)},
        lambda b: "not a mapping",
    ],
)
def test_malformed_media_fails_before_any_put(tq_client, media_partition, mutate):
    client = _RecordingClient(tq_client)
    sink = TQTokenSink(
        client,
        staging_partition=media_partition,
        capture_media=True,
        media_pixel_dtype=torch.bfloat16,
    )
    records, _, _ = build_fixture_artifacts("single_call")
    result = sink.stage(records[0], attachments=mutate(_still()))
    assert not result.ok
    assert client.puts == []
    assert client.clears == []


def test_validate_media_tensors_preserves_dtypes():
    assert validate_media_tensors(None) is None
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        media = validate_media_tensors(_still(dtype=dtype))
        assert media.imgs.dtype is dtype
        assert media.imgs_sizes.dtype is torch.int32
    video = validate_media_tensors(_video(frames=(2, 1)))
    assert video.num_frames.dtype is torch.int32
    assert video.patch_size == 2
    sizes64 = _still()
    sizes64["imgs_sizes"] = sizes64["imgs_sizes"].to(torch.int64)
    assert validate_media_tensors(sizes64).imgs_sizes.dtype is torch.int64


def test_failed_combined_write_discards_the_attempted_key(tq_client, media_partition):
    client = _RecordingClient(tq_client, fail_put=RuntimeError("storage down"))
    sink = TQTokenSink(
        client,
        staging_partition=media_partition,
        capture_media=True,
        media_pixel_dtype=torch.bfloat16,
    )
    records, _, _ = build_fixture_artifacts("single_call")
    result = sink.stage(records[0], attachments=_still())
    assert not result.ok and "storage down" in (result.error or "")
    assert client.clears == [[records[0].staging_key]]
    source = TQTokenSource(
        tq_client, staging_partition=media_partition, capture_media=True
    )
    with pytest.raises(KeyError):
        source.fetch([records[0].staging_key])


def test_cleanup_failure_still_reports_the_stage_failure(
    tq_client, media_partition, caplog
):
    client = _RecordingClient(
        tq_client,
        fail_put=RuntimeError("storage down"),
        fail_clear=RuntimeError("cleanup down"),
    )
    sink = TQTokenSink(
        client,
        staging_partition=media_partition,
        capture_media=True,
        media_pixel_dtype=torch.bfloat16,
    )
    records, _, _ = build_fixture_artifacts("single_call")
    with caplog.at_level("ERROR", logger="nemo_rl.data_plane.tq_token_sink"):
        result = sink.stage(records[0], attachments=_still())
    assert not result.ok and "storage down" in (result.error or "")
    assert client.clears == [[records[0].staging_key]]
    assert any("orphaned" in message for message in caplog.messages)


def test_tq_sink_source_passes_gym_golden_vectors():
    """Gym publishes a fixed wire contract independent of this repo's own
    fixtures; this catches drift in Gym's digest scheme that
    token_capture_test_fixtures.py cannot, since it computes its expected
    digests by calling Gym's own digest functions."""
    from nemo_gym.token_id_capture.staging.conformance import assert_golden_vectors

    assert_golden_vectors()


@pytest.fixture()
def staging_partition(tq_client):
    tq_client.register_partition(
        partition_id=STAGING_PARTITION,
        fields=list(STAGING_FIELDS) + [ROUTED_EXPERTS_FIELD],
        num_samples=64,
        consumer_tasks=["finalize"],
    )
    yield STAGING_PARTITION
    tq_client.clear_samples(sample_ids=None, partition_id=STAGING_PARTITION)


def test_implementations_satisfy_protocols(tq_client, staging_partition):
    sink = TQTokenSink(tq_client, staging_partition=staging_partition)
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    assert isinstance(sink, TokenSinkProtocol)
    assert isinstance(source, TokenSourceProtocol)


@pytest.mark.parametrize(
    "fixture_name", ["worked_example", "single_call", "mixed_weight_versions"]
)
def test_tq_sink_source_passes_conformance(tq_client, staging_partition, fixture_name):
    assert fixture_name in fixture_names()
    sink = TQTokenSink(tq_client, staging_partition=staging_partition)
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    records, _, _ = build_fixture_artifacts(fixture_name)
    for record in records:
        assert sink.stage(record).ok
    snapshots = source.fetch([record.staging_key for record in records])
    # The source returns extras-free base snapshots; every base field (all
    # digest inputs) must round-trip byte-exactly.
    assert [snapshot.model_dump() for snapshot in snapshots] == [
        record.model_dump(exclude={"extras"}) for record in records
    ]


def test_fetch_missing_key_raises_keyerror(tq_client, staging_partition):
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    with pytest.raises(KeyError):
        source.fetch(["ghost_rollout/ghost_call"])


def test_fetch_for_finalization_is_small_typed_and_identity_preserving(
    tq_client, staging_partition
):
    class RecordingClient:
        def __init__(self, client):
            self.client = client
            self.select_fields = None

        def get_samples(self, **kwargs):
            self.select_fields = list(kwargs["select_fields"])
            return self.client.get_samples(**kwargs)

    sink = TQTokenSink(tq_client, staging_partition=staging_partition)
    records, _, _ = build_fixture_artifacts("single_call")
    assert sink.stage(records[0]).ok
    recording_client = RecordingClient(tq_client)
    source = TQTokenSource(recording_client, staging_partition=staging_partition)

    fetched = source.fetch_for_finalization([records[0].staging_key])

    assert recording_client.select_fields == STAGING_FIELDS
    assert "routed_experts" not in recording_client.select_fields
    assert len(fetched) == 1
    assert fetched[0].staging_key == records[0].staging_key
    assert fetched[0].snapshot.model_call_id == records[0].model_call_id
    assert fetched[0].routed_len == 0
    assert fetched[0].fragment is None
    # The snapshot is a normally validated base model, never model_construct'd.
    from nemo_gym.token_id_capture.staging.records import StagedCallBaseSnapshot

    assert type(fetched[0].snapshot) is StagedCallBaseSnapshot
    assert not hasattr(fetched[0].snapshot, "extras")


def test_fetch_for_finalization_rejects_duplicate_request_keys(
    tq_client, staging_partition
):
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    with pytest.raises(KeyError, match="duplicate keys"):
        source.fetch_for_finalization(["r/c", "r/c"])


@pytest.fixture()
def staging_partition_with_topk(tq_client):
    tq_client.register_partition(
        partition_id=STAGING_PARTITION_TOPK,
        fields=list(STAGING_FIELDS) + list(SAMPLER_TOPK_FIELDS),
        num_samples=64,
        consumer_tasks=["finalize"],
    )
    yield STAGING_PARTITION_TOPK
    tq_client.clear_samples(sample_ids=None, partition_id=STAGING_PARTITION_TOPK)


def test_stage_sampler_topk_rides_the_staged_row(
    tq_client, staging_partition_with_topk
):
    sink = TQTokenSink(tq_client, staging_partition=staging_partition_with_topk)
    source = TQTokenSource(tq_client, staging_partition=staging_partition_with_topk)
    records, _, _ = build_fixture_artifacts("worked_example")
    k = 3
    staged = {}
    for call_idx, record in enumerate(records):
        generated = int(sum(record.token_mask_delta))
        ids = torch.arange(generated * k, dtype=torch.int32).reshape(generated, k)
        ids = ids + 100 * (call_idx + 1)
        logprobs = -(torch.arange(generated * k, dtype=torch.float32) + 1) / 10
        logprobs = logprobs.reshape(generated, k)
        assert sink.stage(
            record,
            attachments={
                "sampler_topk_token_ids": ids,
                "sampler_topk_logprobs": logprobs,
            },
        ).ok
        staged[record.staging_key] = (ids, logprobs)
    keys = [record.staging_key for record in records]

    fetched = source.fetch_for_finalization(keys, include_sampler_topk=True)

    for item in fetched:
        ids, logprobs = staged[item.staging_key]
        assert item.sampler_topk[0].dtype == torch.int32
        assert item.sampler_topk[1].dtype == torch.float32
        assert torch.equal(item.sampler_topk[0], ids)
        assert torch.equal(item.sampler_topk[1], logprobs)
    # Auxiliary attachments leave the digest-covered columns untouched.
    assert [item.snapshot.model_dump() for item in fetched] == [
        record.model_dump(exclude={"extras"}) for record in records
    ]
    assert all(
        item.sampler_topk is None for item in source.fetch_for_finalization(keys)
    )


def test_sampler_topk_and_media_share_one_put():
    records, _, _ = build_fixture_artifacts("single_call")
    sink = object.__new__(TQTokenSink)
    sink._capture_media = True
    sink._media_pixel_dtype = torch.bfloat16
    sink._store = MagicMock()
    media = _still()
    ids, logprobs = torch.zeros(1, 2, dtype=torch.int32), torch.zeros(1, 2)
    assert sink.stage(
        records[0],
        attachments={
            **media,
            "sampler_topk_token_ids": ids,
            "sampler_topk_logprobs": logprobs,
        },
    ).ok
    sink._store.put.assert_called_once()
    fields = sink._store.put.call_args.args[1]
    assert fields["media_present"].item()
    torch.testing.assert_close(fields["sampler_topk_token_ids"], ids.unsqueeze(0))
    torch.testing.assert_close(fields["sampler_topk_logprobs"], logprobs.unsqueeze(0))
    assert fields["media_imgs"].dtype == media["imgs"].dtype
    sink._store.clear.assert_not_called()


def test_sampler_topk_write_failure_discards_partial_row():
    records, _, _ = build_fixture_artifacts("single_call")
    record = records[0]
    sink = object.__new__(TQTokenSink)
    sink._capture_media = False
    sink._store = MagicMock()
    partial = {}

    def partial_put(key, fields, **kwargs):
        partial[key] = {"token_ids_delta": fields["token_ids_delta"]}
        assert "sampler_topk_token_ids" in fields
        assert "sampler_topk_logprobs" in fields
        raise RuntimeError("sampler column write failed")

    sink._store.put.side_effect = partial_put
    sink._store.clear.side_effect = lambda keys: [
        partial.pop(key, None) for key in keys
    ]
    result = sink.stage(
        record,
        attachments={
            "sampler_topk_token_ids": torch.zeros(1, 2, dtype=torch.int32),
            "sampler_topk_logprobs": torch.zeros(1, 2),
        },
    )
    assert not result.ok
    assert "sampler column write failed" in result.error
    sink._store.put.assert_called_once()
    sink._store.clear.assert_called_once_with([record.staging_key])
    assert partial == {}


@pytest.mark.parametrize("missing", ["sampler_topk_token_ids", "sampler_topk_logprobs"])
def test_sampler_topk_incomplete_attachments_fail_before_write(missing):
    records, _, _ = build_fixture_artifacts("single_call")
    sink = object.__new__(TQTokenSink)
    sink._capture_media = False
    sink._store = MagicMock()
    attachments = {
        "sampler_topk_token_ids": torch.zeros(1, 2, dtype=torch.int32),
        "sampler_topk_logprobs": torch.zeros(1, 2),
    }
    del attachments[missing]
    assert not sink.stage(records[0], attachments=attachments).ok
    sink._store.put.assert_not_called()


def test_fetch_topk_fails_for_a_row_without_it(tq_client, staging_partition_with_topk):
    sink = TQTokenSink(tq_client, staging_partition=staging_partition_with_topk)
    source = TQTokenSource(tq_client, staging_partition=staging_partition_with_topk)
    records, _, _ = build_fixture_artifacts("single_call", rollout_id="no_topk")
    assert sink.stage(records[0]).ok

    with pytest.raises(KeyError):
        source.fetch_for_finalization(
            [records[0].staging_key], include_sampler_topk=True
        )


def test_stage_failure_reports_not_raises(staging_partition):
    class ExplodingClient:
        def put_samples(self, **kwargs):
            raise RuntimeError("controller down")

    sink = TQTokenSink(ExplodingClient(), staging_partition=staging_partition)
    records, _, _ = build_fixture_artifacts("single_call")
    result = sink.stage(records[0])
    assert not result.ok
    assert result.staging_key == records[0].staging_key
    assert "controller down" in (result.error or "")


def test_sink_clear_drops_rows(tq_client, staging_partition):
    sink = TQTokenSink(tq_client, staging_partition=staging_partition)
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    records, _, _ = build_fixture_artifacts("single_call")
    for record in records:
        assert sink.stage(record).ok
    keys = [record.staging_key for record in records]
    assert len(source.fetch(keys)) == len(keys)
    sink.clear(keys)
    with pytest.raises(KeyError):
        source.fetch(keys)


def test_fetch_prefix_chains_expanded_empty(tq_client, staging_partition):
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    assert source.fetch_prefix_chains([]).expanded == []


def test_fetch_prefix_chains_expanded_single_key(tq_client, staging_partition):
    sink = TQTokenSink(tq_client, staging_partition=staging_partition)
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    records, _, _ = build_fixture_artifacts("single_call")
    record = records[0]
    assert sink.stage(record).ok
    result = source.fetch_prefix_chains([record.staging_key]).expanded
    assert result == record.token_ids_delta


def test_fetch_prefix_chains_expanded_three_keys_concatenates(
    tq_client, staging_partition
):
    sink = TQTokenSink(tq_client, staging_partition=staging_partition)
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    records, _, _ = build_fixture_artifacts("worked_example")
    for record in records:
        assert sink.stage(record).ok
    keys = [record.staging_key for record in records]
    result = source.fetch_prefix_chains(keys).expanded
    expected = [t for record in records for t in record.token_ids_delta]
    assert result == expected


def test_fetch_prefix_chains_expanded_missing_key_raises_keyerror(
    tq_client, staging_partition
):
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    with pytest.raises(KeyError):
        source.fetch_prefix_chains(["ghost_rollout/ghost_call"]).expanded


def test_fetch_prefix_chains_expanded_rejects_duplicates(tq_client, staging_partition):
    source = TQTokenSource(tq_client, staging_partition=staging_partition)
    with pytest.raises(KeyError, match="duplicates"):
        source.fetch_prefix_chains(["r/c", "r/c"]).expanded


# ── Megatron stager / preparer ───────────────────────────────────────────────


def _minf_media_tensors():
    """Packed patches the toy encoder consumed: one 4x4 image, patch 2 -> 4 patches."""
    return {
        "imgs": torch.arange(4 * 12, dtype=torch.float32).reshape(1, 4, 12),
        "imgs_sizes": torch.tensor([[4, 4]], dtype=torch.int32),
    }


def _minf_two_image_tensors():
    """Turn 2's engine tensors: image 1's four patches followed by image 2's four."""
    return {
        "imgs": torch.arange(8 * 12, dtype=torch.float32).reshape(1, 8, 12),
        "imgs_sizes": torch.tensor([[4, 4], [4, 4]], dtype=torch.int32),
    }


def _minf_payload(*, multimodal: bool, media_tensors=...):
    """A finished MInf payload. Multimodal: the image placeholder expanded to three 99s."""
    if not multimodal:
        return SimpleNamespace(
            prompt_token_ids=[10, 11],
            generated_token_ids=[12, 13],
            generated_log_probs=[-0.25, -0.5],
        )
    return SimpleNamespace(
        prompt_token_ids=[80, 99, 99, 99, 81],
        generated_token_ids=[12, 2],
        generated_log_probs=[-0.25, -0.5],
        media_tensors=_minf_media_tensors() if media_tensors is ... else media_tensors,
    )


# The Megatron worker pins the media column to the vision encoder's weight
# dtype; MInf hands the stager float32 pixels, so every staged row is a cast.
MEGATRON_PIXEL_DTYPE = torch.bfloat16


def _megatron_sink(tq_client, partition, *, media: bool = False) -> TQTokenSink:
    """A sink matching ``partition``'s schema, pinned to the vision weight dtype."""
    return TQTokenSink(
        tq_client,
        staging_partition=partition,
        capture_media=media,
        media_pixel_dtype=MEGATRON_PIXEL_DTYPE if media else None,
    )


def _stage_root(
    tq_client,
    partition,
    payload,
    *,
    rollout_id="minf-r0",
    model_call_id="c1",
    media: bool = False,
):
    stager = TQMegatronTokenStager(_megatron_sink(tq_client, partition, media=media))
    root = nemo_gym.CaptureAdmission(
        capture_key=rollout_id, model_call_id=model_call_id, mode="text"
    )
    result = stager.stage(
        "minf-response-1",
        payload,
        finished_metadata=SimpleNamespace(policy_epoch=[(0, 7)]),
        offload_params={"ng_capture": root.model_dump(mode="json")},
    )
    assert result is not None
    return stager, result.response_metadata["ng_commit_coords"]


@pytest.mark.parametrize("multimodal", [False, True], ids=["text", "multimodal"])
def test_megatron_stager_writes_canonical_row_and_returns_coords(
    tq_client, request, multimodal
):
    """The expanded delta is the canonical row. A VLM call also stages the
    engine's media tensors in the shared media columns of the same key; a text
    call stages none."""
    partition = request.getfixturevalue(
        "media_partition" if multimodal else "staging_partition"
    )
    _, coords = _stage_root(
        tq_client, partition, _minf_payload(multimodal=multimodal), media=multimodal
    )
    assert coords["staging_key"] == "minf-r0/c1"
    assert coords["weight_version"] == 7
    assert coords["disposition"] == "staged"
    source = TQTokenSource(
        tq_client, staging_partition=partition, capture_media=multimodal
    )
    [fetched] = source.fetch_for_finalization(["minf-r0/c1"])
    chains = source.fetch_prefix_chains(["minf-r0/c1"])

    if not multimodal:
        assert fetched.snapshot.token_ids_delta == [10, 11, 12, 13]
        assert fetched.snapshot.token_mask_delta == [0.0, 0.0, 1.0, 1.0]
        assert fetched.snapshot.generation_log_probs_delta == [0.0, 0.0, -0.25, -0.5]
        assert fetched.extras is None
        assert fetched.media_present is False
        assert chains.expanded == [10, 11, 12, 13]
        assert chains.media_count == 0
        with pytest.raises(ValueError, match="media-enabled"):
            source.fetch_media([fetched])
        return

    assert fetched.snapshot.token_ids_delta == [80, 99, 99, 99, 81, 12, 2]
    assert fetched.snapshot.token_mask_delta == [0.0] * 5 + [1.0, 1.0]
    assert fetched.snapshot.generation_log_probs_delta == [0.0] * 5 + [-0.25, -0.5]
    assert (coords["prev_len"], coords["delta_len"]) == (0, 7)
    assert chains.expanded == [80, 99, 99, 99, 81, 12, 2]
    assert chains.media_count == 1
    # Media rides the shared columns rather than a geometry summary in extras.
    assert not fetched.extras
    assert fetched.media_present is True and fetched.media_has_frames is False
    [media] = source.fetch_media([fetched])
    # MInf's float32 pixels reach TQ in the pinned vision weight dtype.
    assert media.imgs.dtype == MEGATRON_PIXEL_DTYPE
    assert torch.equal(media.imgs, _minf_media_tensors()["imgs"].to(media.imgs.dtype))
    assert media.imgs_sizes.tolist() == [[4, 4]]
    assert media.num_frames is None


@pytest.mark.parametrize(
    "media_tensors",
    [
        pytest.param(
            {
                "imgs": torch.zeros(1, 4, 768, dtype=torch.bfloat16),
                "imgs_sizes": torch.tensor([[32, 32]], dtype=torch.int32),
            },
            id="media",
        ),
        pytest.param(
            {
                "imgs": torch.arange(4 * 768, dtype=torch.float32).reshape(1, 4, 768),
                "imgs_sizes": torch.tensor([[32, 32]], dtype=torch.int32),
            },
            id="media-float32-cast",
        ),
        pytest.param(None, id="text"),
        pytest.param({}, id="empty-media-mapping"),
    ],
)
def test_megatron_stager_passes_media_tensors_as_attachments(media_tensors):
    """The stager hands MInf's media tensors to Gym as attachments (nothing is
    parked on the sink), casting only ``imgs`` to the sink's pinned pixel dtype
    when MInf's float32 differs from it; a call without media tensors (absent
    or empty) reaches Gym with attachments=None."""
    sink = MagicMock(spec=TQTokenSink)
    sink.media_pixel_dtype = torch.bfloat16
    stager = TQMegatronTokenStager(sink)
    capture = MagicMock()
    capture.complete_call.return_value = MagicMock(
        model_dump=lambda mode: {"disposition": "staged"}
    )
    stager._capture = capture
    payload = (
        _minf_payload(multimodal=False)
        if media_tensors is None
        else _minf_payload(multimodal=True, media_tensors=media_tensors)
    )
    result = stager._stage_admitted(
        payload,
        call=SimpleNamespace(admission=SimpleNamespace(prev_len=0)),
        minf_params={MEDIA_PREV_COUNT_KEY: 0, MEDIA_PREV_SIZES_KEY: []},
    )
    assert result.response_metadata == {"ng_commit_coords": {"disposition": "staged"}}
    attachments = capture.complete_call.call_args.kwargs["attachments"]
    if not media_tensors:
        assert attachments is None
        return
    assert attachments["imgs_sizes"] is media_tensors["imgs_sizes"]
    if media_tensors["imgs"].dtype == torch.bfloat16:
        assert attachments["imgs"] is media_tensors["imgs"]
    else:
        assert attachments["imgs"].dtype == torch.bfloat16
        assert torch.equal(
            attachments["imgs"], media_tensors["imgs"].to(torch.bfloat16)
        )
        # The payload view the adapter reads is left untouched.
        assert media_tensors["imgs"].dtype == torch.float32


def _split_delta(record) -> tuple[list[int], list[int], list[float]]:
    """Split a fixture record's delta into (prompt ids, generated ids, logprobs)."""
    generated_start = record.token_mask_delta.index(1.0)
    return (
        record.token_ids_delta[:generated_start],
        record.token_ids_delta[generated_start:],
        record.generation_log_probs_delta[generated_start:],
    )


def _example_admission(record, parent_coords=None):
    """The Gym admission for a fixture record; a child chains off its parent's coords."""
    if parent_coords is None:
        return nemo_gym.CaptureAdmission(
            capture_key=record.capture_key,
            model_call_id=record.model_call_id,
            mode="text",
        )
    return nemo_gym.CaptureAdmission(
        capture_key=record.capture_key,
        model_call_id=record.model_call_id,
        parent_call_id=record.parent_call_id,
        prev_len=record.prev_len,
        mode="token_in",
        staging_chain=[parent_coords["staging_key"]],
        parent_chain_hash=parent_coords["chain_hash"],
    )


def _rerendered_turn2_template(root, child) -> tuple[list[int], list[int], int]:
    """Turn 2 as the chat template renders it: (template prefix, template, EOS).

    The template re-renders turn 1's assistant text with a different id (90 in
    place of the staged ids) and closes it with EOS; the staged ids must win.
    """
    turn1_prompt, _, _ = _split_delta(root)
    eos_token_id = root.token_ids_delta[-1]
    template_prefix = turn1_prompt + [90, eos_token_id]
    turn2_prompt, _, _ = _split_delta(child)
    return template_prefix, template_prefix + turn2_prompt, eos_token_id


def _stage_example_through_megatron(
    tq_client, partition, root, child, *, policy_epoch
) -> list[dict]:
    """Drive the two-turn rollout through the Megatron glue; return both coords.

    Turn 2 goes ``prepare_prompt`` -> ``stage`` through the ``offload_params``
    the preparer returned, the one Megatron-only handoff.
    """
    stager = TQMegatronTokenStager(TQTokenSink(tq_client, staging_partition=partition))
    preparer = TQMegatronPromptPreparer(
        TQTokenSource(tq_client, staging_partition=partition),
        bridge=False,
    )

    def stage(record, prompt, offload_params):
        _, generated, logprobs = _split_delta(record)
        result = stager.stage(
            f"minf-{record.model_call_id}",
            SimpleNamespace(
                prompt_token_ids=prompt,
                generated_token_ids=generated,
                generated_log_probs=logprobs,
            ),
            finished_metadata=SimpleNamespace(policy_epoch=policy_epoch),
            offload_params=offload_params,
        )
        assert result is not None
        return result.response_metadata["ng_commit_coords"]

    turn1_prompt, _, _ = _split_delta(root)
    root_coords = stage(
        root,
        turn1_prompt,
        {"ng_capture": _example_admission(root).model_dump(mode="json")},
    )
    template_prefix, template, eos_token_id = _rerendered_turn2_template(root, child)
    prepared = preparer.prepare_prompt(
        template,
        offload_params={
            "ng_capture": _example_admission(child, root_coords).model_dump(
                mode="json"
            ),
            PREFIX_TEMPLATE_TOKEN_IDS_FIELD: template_prefix,
            PREFIX_EOS_TOKEN_ID_FIELD: eos_token_id,
        },
    )
    return [root_coords, stage(child, prepared.prompt, prepared.offload_params)]


def _stage_example_through_vllm(
    tq_client, partition, root, child, *, weight_versions
) -> list[dict]:
    """Drive the two-turn rollout through the vLLM worker's glue; return both coords.

    ``weight_versions`` is (version at begin, version at finish); they differ
    when a refit lands while the call is in flight.
    """
    from nemo_rl.models.generation.openai_server_utils import replace_prefix_tokens
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )
    from tests.unit.models.generation.test_vllm_token_capture_hosting import (
        _FakeRequest,
        _served_content,
        _worker_with_capture,
    )

    worker = _worker_with_capture(TQTokenSink(tq_client, staging_partition=partition))
    worker._chain_prefix.install(TQTokenSource(tq_client, staging_partition=partition))
    admitted_version, finished_version = weight_versions

    def call(record, request, prompt, **begin_kwargs):
        _, generated, logprobs = _split_delta(record)
        worker._rollout_weight_version = admitted_version
        VllmAsyncGenerationWorkerImpl._begin_request_capture(
            worker, request, prompt, **begin_kwargs
        )
        worker._rollout_weight_version = finished_version
        content = VllmAsyncGenerationWorkerImpl._finish_request_capture(
            worker, request, _served_content(generated, logprobs)
        )
        return content["ng_commit_coords"]

    turn1_prompt, _, _ = _split_delta(root)
    root_coords = call(
        root,
        _FakeRequest(
            ng_capture=_example_admission(root).model_dump(mode="json"), stream=False
        ),
        turn1_prompt,
    )
    request = _FakeRequest(
        ng_capture=_example_admission(child, root_coords).model_dump(mode="json"),
        stream=False,
    )
    admission = worker._capture_admission(request)
    prefix = worker._resolve_admission_prefix(admission)
    template_prefix, template, eos_token_id = _rerendered_turn2_template(root, child)
    # preprocess_chat's splice, with the prefix the worker resolved through TQ.
    prompt = replace_prefix_tokens(
        None, prefix, template_prefix, template, eos_token_id=eos_token_id
    )
    return [
        root_coords,
        call(child, request, prompt, admission=admission, prefix_token_ids=prefix),
    ]


@pytest.mark.parametrize("refit_mid_request", [False, True], ids=["steady", "refit"])
@pytest.mark.parametrize("backend", ["megatron", "vllm"])
def test_backend_capture_glue_reproduces_the_gym_worked_example(
    tq_client, staging_partition, backend, refit_mid_request
):
    """Both backends must stage the same rows for the same generation.

    Each backend's real glue is driven through Gym's ``worked_example`` as one
    two-turn rollout (text root, then a ``staging_chain`` continuation whose
    turn-1 tokens the chat template re-rendered) and must reproduce the
    fixture's staged records byte-for-byte, digests included, plus the matching
    commit coordinates. Reproducing one golden artifact is what makes the
    backends interchangeable, and a bug they share still fails.
    ``test_finalize_rollout_reproduces_the_golden_row`` finalizes exactly these
    records, so the finalizer is covered transitively.

    With ``refit`` the weights change while each call is in flight; both
    backends must still stamp the version the call was admitted under.
    """
    records, receipt, _ = build_fixture_artifacts("worked_example")
    root, child = records
    version = root.weight_version

    if backend == "megatron":
        # The engine reports the admission epoch plus one boundary per refit.
        policy_epoch = [(0, version)]
        if refit_mid_request:
            policy_epoch.append((2, version + 1))
        coords = _stage_example_through_megatron(
            tq_client, staging_partition, root, child, policy_epoch=policy_epoch
        )
    else:
        coords = _stage_example_through_vllm(
            tq_client,
            staging_partition,
            root,
            child,
            weight_versions=(version, version + int(refit_mid_request)),
        )

    # The manifest row also carries attribution-only fields (response_id,
    # admitted_at, the fingerprints) that commit coords never report, so
    # compare on the fields both models share.
    coord_fields = set(receipt.manifest[0].model_fields) & set(
        nemo_gym.CommitCoords.model_fields
    )
    assert [c["disposition"] for c in coords] == ["staged", "staged"]
    assert [{name: c[name] for name in coord_fields} for c in coords] == [
        manifest.model_dump(include=coord_fields) for manifest in receipt.manifest
    ]
    rows = TQTokenSource(tq_client, staging_partition=staging_partition).fetch(
        [record.staging_key for record in records]
    )
    assert [row.model_dump() for row in rows] == [
        record.model_dump(exclude={"extras"}) for record in records
    ]


def test_megatron_stager_writes_routed_experts_with_the_canonical_row(
    tq_client, staging_partition
):
    """MInf routes ride the staged row as a delta-aligned ``routed_experts`` extra.

    The worked-example test above pins the token columns for both backends; this
    pins the Megatron-only route column, including the all ``-1`` terminal row
    MInf never records (routes exist for every token but the last).
    """
    stager = TQMegatronTokenStager(
        TQTokenSink(tq_client, staging_partition=staging_partition)
    )
    payload = SimpleNamespace(
        prompt_token_ids=[10, 11],
        generated_token_ids=[12, 13],
        generated_log_probs=[-0.25, -0.5],
        routing_indices=torch.tensor(
            [
                [[1, 2], [3, 4]],
                [[5, 6], [7, 8]],
                [[9, 10], [11, 12]],
            ],
            dtype=torch.int32,
        ),
    )
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c1",
        mode="text",
    )

    result = stager.stage(
        "minf-response-1",
        payload,
        finished_metadata=SimpleNamespace(policy_epoch=[(0, 7)]),
        offload_params={"ng_capture": admission.model_dump(mode="json")},
    )

    assert result is not None
    coords = result.response_metadata["ng_commit_coords"]
    assert coords["staging_key"] == "minf-r0/c1"
    assert coords["weight_version"] == 7
    assert coords["disposition"] == "staged"
    [snapshot] = TQTokenSource(tq_client, staging_partition=staging_partition).fetch(
        ["minf-r0/c1"]
    )
    assert snapshot.token_ids_delta == [10, 11, 12, 13]
    assert snapshot.token_mask_delta == [0.0, 0.0, 1.0, 1.0]
    assert snapshot.generation_log_probs_delta == [0.0, 0.0, -0.25, -0.5]
    [fetched] = TQTokenSource(
        tq_client, staging_partition=staging_partition
    ).fetch_for_finalization(["minf-r0/c1"], include_route_fragments=True)
    assert fetched.routed_len == 4
    assert fetched.fragment is not None
    assert fetched.fragment.routes.tolist() == [
        [[1, 2], [3, 4]],
        [[5, 6], [7, 8]],
        [[9, 10], [11, 12]],
        [[-1, -1], [-1, -1]],
    ]
    [without_routes] = TQTokenSource(
        tq_client, staging_partition=staging_partition
    ).fetch_for_finalization(["minf-r0/c1"])
    # routed_len is transport metadata carried even when the route payload is
    # left in TQ (deferred finalization); only the fragment is omitted.
    assert without_routes.routed_len == 4
    assert without_routes.fragment is None


@pytest.mark.parametrize(
    ("routes", "total_tokens", "prev_len", "match"),
    [
        pytest.param(
            torch.zeros((2, 2), dtype=torch.int32),
            3,
            0,
            r"shape \[tokens, layers, topk\]",
            id="rank",
        ),
        pytest.param(
            torch.zeros((1, 1, 2), dtype=torch.int32),
            3,
            0,
            "one row for every non-final token",
            id="row-count",
        ),
        pytest.param(
            torch.zeros((2, 0, 2), dtype=torch.int32),
            3,
            0,
            "dimensions must be positive",
            id="zero-layers",
        ),
        pytest.param(
            torch.zeros((2, 1, 0), dtype=torch.int32),
            3,
            0,
            "dimensions must be positive",
            id="zero-topk",
        ),
        pytest.param(
            torch.zeros((2, 1, 2), dtype=torch.int32),
            3,
            4,
            "prev_len must be in",
            id="prev-len",
        ),
    ],
)
def test_delta_align_minf_routing_indices_rejects_malformed_routes(
    routes, total_tokens, prev_len, match
):
    with pytest.raises(ValueError, match=match):
        _delta_align_minf_routing_indices(
            routes,
            total_tokens=total_tokens,
            prev_len=prev_len,
        )


def test_delta_align_minf_routing_indices_checks_model_route_dims():
    routes = torch.zeros((3, 4, 2), dtype=torch.int32)

    aligned = _delta_align_minf_routing_indices(
        routes, total_tokens=4, prev_len=0, expected_route_dims=(4, 2)
    )
    assert tuple(aligned.shape) == (4, 4, 2)

    # One pipeline stage's worth of layers instead of the whole model's.
    with pytest.raises(ValueError, match=r"got \(4, 2\), expected \(8, 2\)"):
        _delta_align_minf_routing_indices(
            routes, total_tokens=4, prev_len=0, expected_route_dims=(8, 2)
        )


def test_megatron_stager_rejects_misaligned_routes(tq_client, staging_partition):
    stager = TQMegatronTokenStager(
        TQTokenSink(tq_client, staging_partition=staging_partition)
    )
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c1",
        mode="text",
    )

    result = stager.stage(
        "minf-response-1",
        SimpleNamespace(
            prompt_token_ids=[10, 11],
            generated_token_ids=[12],
            generated_log_probs=[-0.25],
            routing_indices=torch.tensor([[[1, 2]]], dtype=torch.int32),
        ),
        finished_metadata=SimpleNamespace(policy_epoch=[(0, 7)]),
        offload_params={"ng_capture": admission.model_dump(mode="json")},
    )

    assert result is not None
    assert (
        result.response_metadata["ng_commit_coords"]["disposition"] == "capture_failed"
    )


def test_megatron_stager_delta_aligns_token_in_routes(tq_client, staging_partition):
    stager = TQMegatronTokenStager(
        TQTokenSink(tq_client, staging_partition=staging_partition),
        require_routed_experts=True,
    )
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=3,
        mode="token_in",
        required_prefix_token_ids=[10, 11, 12],
        parent_chain_hash="00" * 32,
    )
    routes = torch.arange(5 * 2 * 2, dtype=torch.int32).reshape(5, 2, 2)

    result = stager.stage(
        "minf-response-2",
        SimpleNamespace(
            prompt_token_ids=[10, 11, 12, 13],
            generated_token_ids=[14, 15],
            generated_log_probs=[-0.25, -0.5],
            routing_indices=routes,
        ),
        finished_metadata=SimpleNamespace(policy_epoch=[(0, 7)]),
        offload_params={"ng_capture": admission.model_dump(mode="json")},
    )

    assert result is not None
    coords = result.response_metadata["ng_commit_coords"]
    assert coords["disposition"] == "staged"
    [fetched] = TQTokenSource(
        tq_client, staging_partition=staging_partition
    ).fetch_for_finalization(["minf-r0/c2"], include_route_fragments=True)
    assert fetched.snapshot.token_ids_delta == [13, 14, 15]
    # One leading boundary row: the parent's last token (12), routed only by
    # this call's prefill.
    assert fetched.routed_len == 4
    assert fetched.fragment is not None
    assert fetched.fragment.routes.tolist() == [
        routes[2].tolist(),
        routes[3].tolist(),
        routes[4].tolist(),
        [[-1, -1], [-1, -1]],
    ]


def test_megatron_stager_requires_routes_when_router_replay_is_enabled(
    tq_client, staging_partition, caplog
):
    stager = TQMegatronTokenStager(
        TQTokenSink(tq_client, staging_partition=staging_partition),
        require_routed_experts=True,
    )
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c1",
        mode="text",
    )

    with caplog.at_level(
        "ERROR", logger="nemo_rl.models.generation.megatron.token_capture"
    ):
        result = stager.stage(
            "minf-response-1",
            SimpleNamespace(
                prompt_token_ids=[10],
                generated_token_ids=[11],
                generated_log_probs=[-0.1],
                routing_indices=None,
            ),
            finished_metadata=SimpleNamespace(policy_epoch=[(0, 7)]),
            offload_params={"ng_capture": admission.model_dump(mode="json")},
        )

    assert result is not None
    assert (
        result.response_metadata["ng_commit_coords"]["disposition"] == "capture_failed"
    )
    # Any exception inside stage() poisons the call identically; pin the cause.
    assert "carries no routing_indices" in caplog.text


def test_fetch_prefix_chains_counts_media_items_from_columns(
    tq_client, media_partition
):
    """media_prev_count comes from the small media columns, not extras."""
    sink = TQTokenSink(
        tq_client,
        staging_partition=media_partition,
        capture_media=True,
        media_pixel_dtype=torch.bfloat16,
    )
    still = {
        "imgs": torch.zeros(1, 4, 768, dtype=torch.bfloat16),
        "imgs_sizes": torch.tensor([[32, 32]], dtype=torch.int32),
    }
    video = {
        "imgs": torch.zeros(1, 12, 768, dtype=torch.bfloat16),
        "imgs_sizes": torch.tensor([[32, 32]] * 3, dtype=torch.int32),
        "num_frames": torch.tensor([3], dtype=torch.int32),
    }
    # Stage three roots through Gym's capture core: one still, one text, one video.
    from nemo_gym.token_id_capture.staging.capture import RolloutTokenCapture

    capture = RolloutTokenCapture(sink=sink, weight_version_fn=lambda: 0)
    for call_id, media in (("c1", still), ("c2", None), ("c3", video)):
        call = capture.begin_call(
            nemo_gym.CaptureAdmission(
                capture_key="r0", model_call_id=call_id, mode="text"
            )
        )
        coords = capture.complete_call(
            call,
            prompt_token_ids=[1],
            generated_token_ids=[2],
            generated_logprobs=[-0.5],
            attachments=media,
        )
        assert coords.disposition == "staged", coords
    source = TQTokenSource(
        tq_client, staging_partition=media_partition, capture_media=True
    )
    chains = source.fetch_prefix_chains(["r0/c1", "r0/c2", "r0/c3"])
    assert chains.expanded == [1, 2] * 3
    assert chains.media_count == 2
    # Per item, the (h, w) rows it staged: one for the still, three for the video.
    assert chains.media_sizes == (((32, 32),), ((32, 32), (32, 32), (32, 32)))
    # The token-only reader never selects media columns.
    text_source = TQTokenSource(tq_client, staging_partition=media_partition)
    assert text_source.fetch_prefix_chains(["r0/c1", "r0/c3"]).media_count == 0


_PREPARER_CASES = {
    # (root payload or None for an inline prefix, prev_len, prompt, template prefix,
    #  eos ids, media count the chat endpoint reports (None: text history),
    #  expected prompt, expected required prefix, expected media_prev_count,
    #  expected expanded prefix token count (None: not written))
    "staging_chain": (
        SimpleNamespace(
            prompt_token_ids=[10, 11],
            generated_token_ids=[12, 99],
            generated_log_probs=[-0.25, -0.5],
        ),
        4,
        [80, 81, 99, 20, 21],
        [80, 81, 99],
        # Megatron-LM releases without expanded-prefix stitching sent one EOS id.
        99,
        None,
        [10, 11, 12, 99, 20, 21],
        [10, 11, 12, 99],
        0,
        None,
    ),
    "capture_admission": (
        None,
        4,
        [80, 81, 99, 20, 21],
        [80, 81, 99],
        [99],
        None,
        [10, 11, 12, 99, 20, 21],
        [10, 11, 12, 99],
        0,
        None,
    ),
    "multimodal_chain": (
        _minf_payload(multimodal=True),
        7,
        [80, 99, 81, 13, 2, 20, 99, 21],
        [80, 99, 81, 13, 2],
        [2, 11],
        1,
        [80, 99, 99, 99, 81, 12, 2, 20, 99, 21],
        [80, 99, 99, 99, 81, 12, 2],
        1,
        7,
    ),
}


@pytest.mark.parametrize("prefix_source", list(_PREPARER_CASES))
@pytest.mark.parametrize("bridge", [False, True], ids=["splice", "bridge"])
def test_megatron_prompt_preparer_splices_resolved_prefix(
    tq_client, request, prefix_source, bridge
):
    (
        root_payload,
        prev_len,
        prompt,
        template_prefix,
        eos,
        endpoint_media_count,
        expected_prompt,
        expected_required,
        expected_media_prev_count,
        expected_expanded_count,
    ) = _PREPARER_CASES[prefix_source]
    media = prefix_source == "multimodal_chain"
    partition = request.getfixturevalue(
        "media_partition" if media else "staging_partition"
    )
    stager = None
    if root_payload is not None:
        stager, root_coords = _stage_root(
            tq_client, partition, root_payload, media=media
        )
        admission_kwargs = {
            "staging_chain": [root_coords["staging_key"]],
            "parent_chain_hash": root_coords["chain_hash"],
        }
    else:
        admission_kwargs = {
            "required_prefix_token_ids": expected_required,
            "parent_chain_hash": _digest("chain:c1"),
        }

    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=prev_len,
        mode="token_in",
        **admission_kwargs,
    )
    preparer = TQMegatronPromptPreparer(
        TQTokenSource(tq_client, staging_partition=partition, capture_media=media),
        bridge=bridge,
    )
    offload_params = {
        "ng_capture": admission.model_dump(mode="json"),
        PREFIX_TEMPLATE_TOKEN_IDS_FIELD: template_prefix,
        PREFIX_EOS_TOKEN_ID_FIELD: eos,
    }
    if endpoint_media_count is not None:
        offload_params[PREFIX_MEDIA_COUNT_FIELD] = endpoint_media_count

    result = preparer.prepare_prompt(prompt, offload_params=offload_params)

    assert result.prompt == expected_prompt
    assert result.offload_params is not None
    assert (
        result.offload_params["ng_capture"]["required_prefix_token_ids"]
        == expected_required
    )
    assert result.offload_params[MINF_CAPTURE_PARAMS_FIELD] == {
        MEDIA_PREV_COUNT_KEY: expected_media_prev_count,
        # Sizes of the staged items, so the stager can re-check them.
        MEDIA_PREV_SIZES_KEY: [[[4, 4]]] * expected_media_prev_count,
    }
    assert (
        result.offload_params.get(PREFIX_EXPANDED_TOKEN_COUNT_FIELD)
        == expected_expanded_count
    )

    if not media:
        return
    two_images = _minf_two_image_tensors()
    turn2 = stager.stage(
        "minf-response-2",
        SimpleNamespace(
            prompt_token_ids=[80, 99, 99, 99, 81, 12, 2, 20, 99, 99, 99, 21],
            generated_token_ids=[30],
            generated_log_probs=[-0.1],
            media_tensors=two_images,
        ),
        finished_metadata=SimpleNamespace(policy_epoch=[(0, 7)]),
        offload_params=result.offload_params,
    )
    coords2 = turn2.response_metadata["ng_commit_coords"]
    assert coords2["disposition"] == "staged"
    assert (coords2["prev_len"], coords2["delta_len"]) == (7, 6)
    source = TQTokenSource(tq_client, staging_partition=partition, capture_media=True)
    chains = source.fetch_prefix_chains(
        [root_coords["staging_key"], coords2["staging_key"]]
    )
    assert chains.expanded == [80, 99, 99, 99, 81, 12, 2, 20, 99, 99, 99, 21, 30]
    assert chains.media_count == 2
    # Turn 2's row holds only the media new to it.
    [fetched2] = source.fetch_for_finalization([coords2["staging_key"]])
    assert fetched2.media_present is True
    [media2] = source.fetch_media([fetched2])
    assert torch.equal(
        media2.imgs, two_images["imgs"][:, 4:, :].to(MEGATRON_PIXEL_DTYPE)
    )
    assert media2.imgs_sizes.tolist() == [[4, 4]]


def test_megatron_stager_rejects_a_resized_retained_image(tq_client, media_partition):
    """Turn 2 resends image 1 at a new size with the same patch count. A
    count-only check passes and the trainer would get turn 1's pixels; the
    stager must fail the call instead, as the vLLM worker does."""
    stager, root_coords = _stage_root(
        tq_client, media_partition, _minf_payload(multimodal=True), media=True
    )
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=7,
        mode="token_in",
        staging_chain=[root_coords["staging_key"]],
        parent_chain_hash=root_coords["chain_hash"],
    )
    preparer = TQMegatronPromptPreparer(
        TQTokenSource(tq_client, staging_partition=media_partition, capture_media=True),
        bridge=False,
    )
    prepared = preparer.prepare_prompt(
        [80, 99, 81, 13, 2, 20, 99, 21],
        offload_params={
            "ng_capture": admission.model_dump(mode="json"),
            PREFIX_TEMPLATE_TOKEN_IDS_FIELD: [80, 99, 81, 13, 2],
            PREFIX_EOS_TOKEN_ID_FIELD: [2],
            PREFIX_MEDIA_COUNT_FIELD: 1,
        },
    )
    assert prepared.offload_params[MINF_CAPTURE_PARAMS_FIELD] == {
        MEDIA_PREV_COUNT_KEY: 1,
        MEDIA_PREV_SIZES_KEY: [[[4, 4]]],
    }
    resized = _minf_two_image_tensors()
    resized["imgs_sizes"] = torch.tensor([[2, 8], [4, 4]], dtype=torch.int32)
    payload = SimpleNamespace(
        prompt_token_ids=[80, 99, 99, 99, 81, 12, 2, 20, 99, 99, 99, 21],
        generated_token_ids=[30],
        generated_log_probs=[-0.1],
        media_tensors=resized,
    )
    with pytest.raises(ValueError, match="retained media geometry changed"):
        _new_media_tensors(payload, prepared.offload_params[MINF_CAPTURE_PARAMS_FIELD])
    result = stager.stage(
        "minf-response-2",
        payload,
        finished_metadata=SimpleNamespace(policy_epoch=[(0, 7)]),
        offload_params=prepared.offload_params,
    )
    coords = result.response_metadata["ng_commit_coords"]
    assert coords["disposition"] == "capture_failed"
    with pytest.raises(KeyError):
        TQTokenSource(tq_client, staging_partition=media_partition).fetch(
            ["minf-r0/c2"]
        )


@pytest.mark.parametrize(
    ("endpoint_media_count", "carried"),
    [
        pytest.param(2, 2, id="count-mismatch"),
        pytest.param(None, 0, id="history-without-media"),
    ],
)
def test_megatron_prompt_preparer_rejects_inconsistent_media_prefix(
    tq_client, media_partition, endpoint_media_count, carried
):
    """The chat history and the staged chain must agree on the prefix's media.

    Otherwise the engine would expand the wrong placeholders after the prefix
    (or, with no count at all, re-expand the prefix's own media tokens).
    """
    _, root_coords = _stage_root(
        tq_client, media_partition, _minf_payload(multimodal=True), media=True
    )
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=7,
        mode="token_in",
        staging_chain=[root_coords["staging_key"]],
        parent_chain_hash=root_coords["chain_hash"],
    )
    offload_params = {
        "ng_capture": admission.model_dump(mode="json"),
        PREFIX_TEMPLATE_TOKEN_IDS_FIELD: [80, 99, 81, 13, 2],
        PREFIX_EOS_TOKEN_ID_FIELD: [2],
    }
    if endpoint_media_count is not None:
        offload_params[PREFIX_MEDIA_COUNT_FIELD] = endpoint_media_count
    preparer = TQMegatronPromptPreparer(
        TQTokenSource(tq_client, staging_partition=media_partition, capture_media=True),
        bridge=False,
    )

    with pytest.raises(
        ValueError, match=f"history carries {carried}, the staged chain 1"
    ):
        preparer.prepare_prompt(
            [80, 99, 81, 13, 2, 20, 99, 21], offload_params=offload_params
        )


def test_megatron_prompt_preparer_preserves_template_close() -> None:
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=3,
        mode="token_in",
        required_prefix_token_ids=[10, 1, 30],
        parent_chain_hash=_digest("chain:c1"),
    )
    preparer = TQMegatronPromptPreparer(
        MagicMock(spec=TQTokenSource),
        bridge=False,
        thinking_markers=ThinkTagIds(open=1, close=2, turn_end=11),
    )
    result = preparer.prepare_prompt(
        [10, 1, 99, 2, 11, 10, 1],
        offload_params={
            "ng_capture": admission.model_dump(mode="json"),
            PREFIX_TEMPLATE_TOKEN_IDS_FIELD: [10, 1, 99, 2, 11],
            PREFIX_EOS_TOKEN_ID_FIELD: 11,
        },
    )
    assert result.prompt == [10, 1, 30, 2, 11, 10, 1]


@pytest.mark.parametrize("eos", ["2", [], [2, "11"], [True], 2.0])
def test_megatron_prompt_preparer_rejects_malformed_eos_ids(eos):
    """Only an int or a non-empty list of ints is a usable EOS set."""
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=2,
        mode="token_in",
        required_prefix_token_ids=[10, 2],
        parent_chain_hash=_digest("chain:c1"),
    )
    preparer = TQMegatronPromptPreparer(MagicMock(spec=TQTokenSource), bridge=False)

    with pytest.raises(ValueError, match="no valid EOS token ids"):
        preparer.prepare_prompt(
            [9, 2, 20],
            offload_params={
                "ng_capture": admission.model_dump(mode="json"),
                PREFIX_TEMPLATE_TOKEN_IDS_FIELD: [9, 2],
                PREFIX_EOS_TOKEN_ID_FIELD: eos,
            },
        )


def _tito_append_admission():
    return nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=2,
        mode="token_in",
        required_prefix_token_ids=[10, 2],
        parent_chain_hash=_digest("chain:c1"),
    )


def test_megatron_prompt_preparer_prepends_the_parent_to_appended_tokens():
    """A token-in/token-out request submits only the tokens after its parent."""
    preparer = TQMegatronPromptPreparer(MagicMock(spec=TQTokenSource), bridge=False)

    result = preparer.prepare_prompt(
        [20, 21],
        offload_params={
            "ng_capture": _tito_append_admission().model_dump(mode="json"),
            "ng_tito_append": True,
        },
    )

    assert result.prompt == [10, 2, 20, 21]
    assert result.offload_params["ng_capture"]["required_prefix_token_ids"] == [10, 2]


def test_megatron_prompt_preparer_rejects_appended_tokens_with_splice_metadata():
    preparer = TQMegatronPromptPreparer(MagicMock(spec=TQTokenSource), bridge=False)

    with pytest.raises(ValueError, match="not a rendered history to splice"):
        preparer.prepare_prompt(
            [20, 21],
            offload_params={
                "ng_capture": _tito_append_admission().model_dump(mode="json"),
                "ng_tito_append": True,
                PREFIX_TEMPLATE_TOKEN_IDS_FIELD: [9, 2],
                PREFIX_EOS_TOKEN_ID_FIELD: [2],
            },
        )


@pytest.mark.parametrize(
    "endpoint_reports_count", [True, False], ids=["with-count", "without-count"]
)
def test_megatron_prompt_preparer_text_mode_drops_endpoint_media_count(
    endpoint_reports_count,
):
    """A text admission splices nothing, so no prefix media count may remain.

    The chat endpoint reports the history's media count whenever an assistant
    turn preceded by media exists (e.g. a dataset-provided turn); left in place
    without an expanded-prefix count the engine rejects the request, and an
    expanded count of 0 would still miscount this request's media. Only
    omitting the key makes the engine expand every placeholder itself. Without
    a reported count the params pass through unchanged.
    """
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0", model_call_id="c1", mode="text"
    )
    prompt = [80, 99, 81, 13, 2, 20, 99, 21]
    offload_params = {
        "ng_capture": admission.model_dump(mode="json"),
        PREFIX_TEMPLATE_TOKEN_IDS_FIELD: [80, 99, 81, 13, 2],
        PREFIX_EOS_TOKEN_ID_FIELD: [2],
    }
    if endpoint_reports_count:
        offload_params[PREFIX_MEDIA_COUNT_FIELD] = 1
    original_offload_params = dict(offload_params)
    preparer = TQMegatronPromptPreparer(MagicMock(spec=TQTokenSource), bridge=False)

    result = preparer.prepare_prompt(prompt, offload_params=offload_params)

    assert result.prompt == prompt
    assert PREFIX_MEDIA_COUNT_FIELD not in result.offload_params
    assert PREFIX_EXPANDED_TOKEN_COUNT_FIELD not in result.offload_params
    expected_params = dict(original_offload_params)
    expected_params.pop(PREFIX_MEDIA_COUNT_FIELD, None)
    assert result.offload_params == expected_params
    assert offload_params == original_offload_params


def test_megatron_stager_stamps_admission_epoch_when_request_spans_refit(
    tq_client, staging_partition, caplog
):
    """A request straddling a refit is stamped with its admission epoch, not masked.

    Mirrors vLLM, which freezes the version at begin_call. The engine stamps the
    admission epoch first and appends a boundary per refit, so epochs only grow.
    """
    stager = TQMegatronTokenStager(_megatron_sink(tq_client, staging_partition))
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c1",
        mode="text",
    )
    with caplog.at_level(
        "WARNING", logger="nemo_rl.models.generation.megatron.token_capture"
    ):
        result = stager.stage(
            "minf-response-1",
            SimpleNamespace(
                prompt_token_ids=[10],
                generated_token_ids=[11, 12],
                generated_log_probs=[-0.1, -0.2],
            ),
            finished_metadata=SimpleNamespace(policy_epoch=[(0, 7), (1, 8), (2, 9)]),
            offload_params={"ng_capture": admission.model_dump(mode="json")},
        )
    assert result is not None
    coords = result.response_metadata["ng_commit_coords"]
    assert coords["disposition"] == "staged"
    assert coords["weight_version"] == 7
    assert stager.epoch_span_count == 1
    assert any("spans policy epochs [7, 8, 9]" in r.message for r in caplog.records)


def _minf_payload_without(field: str):
    fields = {
        "prompt_token_ids": [10, 11],
        "generated_token_ids": [12, 13],
        "generated_log_probs": [-0.25, -0.5],
    }
    del fields[field]
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    ("payload", "minf_params", "view_error"),
    [
        *(
            pytest.param(_minf_payload_without(field), None, None, id=f"no-{field}")
            for field in (
                "prompt_token_ids",
                "generated_token_ids",
                "generated_log_probs",
            )
        ),
        # The engine saw one image but the parent chain claims two were staged.
        pytest.param(
            _minf_payload(multimodal=True),
            {MEDIA_PREV_COUNT_KEY: 2, MEDIA_PREV_SIZES_KEY: [[[4, 4]], [[4, 4]]]},
            (ValueError, "exceeds"),
            id="media-prev-count-exceeds",
        ),
        # The chain staged image 1 at 4x4; the engine re-saw it at 2x8.
        pytest.param(
            _minf_payload(multimodal=True),
            {MEDIA_PREV_COUNT_KEY: 1, MEDIA_PREV_SIZES_KEY: [[[2, 8]]]},
            (ValueError, "retained media geometry changed"),
            id="media-prev-sizes-changed",
        ),
        # Count and sizes disagree: the preparer never writes that.
        pytest.param(
            _minf_payload(multimodal=True),
            {MEDIA_PREV_COUNT_KEY: 1, MEDIA_PREV_SIZES_KEY: []},
            (ValueError, "media_prev_sizes"),
            id="media-prev-sizes-count-mismatch",
        ),
        pytest.param(
            _minf_payload(multimodal=True),
            {MEDIA_PREV_COUNT_KEY: 1, MEDIA_PREV_SIZES_KEY: [[[4]]]},
            (ValueError, "media_prev_sizes"),
            id="media-prev-sizes-malformed",
        ),
        pytest.param(
            _minf_payload(multimodal=True, media_tensors=[torch.zeros(1, 4, 12)]),
            {MEDIA_PREV_COUNT_KEY: 1, MEDIA_PREV_SIZES_KEY: [[[4, 4]]]},
            (TypeError, "media_tensors must be a mapping, got list"),
            id="media-tensors-list",
        ),
        pytest.param(
            _minf_payload(multimodal=False),
            ["not", "a", "dict"],
            (TypeError, "capture params must be a dict, got list"),
            id="minf-params-list",
        ),
        # Media attachments against a text-only partition.
        pytest.param(
            _minf_payload(multimodal=True), None, None, id="media-on-text-partition"
        ),
    ],
)
def test_megatron_stager_poisons_malformed_payloads_with_capture_failed(
    tq_client, staging_partition, payload, minf_params, view_error
):
    """Extraction and payload-view errors return ``capture_failed`` coords, not ``None``.

    Gym maps returned failed coords to ``worker_capture_failed`` (as for
    vLLM); a ``None`` result would instead surface as
    ``worker_response_missing_commit_coordinates``. That covers
    ``_new_media_tensors``, which runs after ``begin_call``
    and before Gym's extraction: a ``media_prev_count`` the engine's media
    cannot satisfy, a non-mapping ``media_tensors`` or non-dict capture params
    (which without the explicit type checks would escape as ``AttributeError``
    or be silently treated as empty), and media staged against a text-only
    partition all poison the call rather than the server.
    """
    if view_error is not None:
        error_type, match = view_error
        with pytest.raises(error_type, match=match):
            _new_media_tensors(payload, minf_params)
    stager = TQMegatronTokenStager(_megatron_sink(tq_client, staging_partition))
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c1",
        mode="text",
    )
    offload_params = {"ng_capture": admission.model_dump(mode="json")}
    if minf_params is not None:
        offload_params[MINF_CAPTURE_PARAMS_FIELD] = minf_params

    result = stager.stage(
        "minf-response-1",
        payload,
        finished_metadata=SimpleNamespace(policy_epoch=[(0, 7)]),
        offload_params=offload_params,
    )

    assert result is not None
    coords = result.response_metadata["ng_commit_coords"]
    assert coords["disposition"] == "capture_failed"
    assert coords["weight_version"] == 7
    with pytest.raises(KeyError):
        TQTokenSource(tq_client, staging_partition=staging_partition).fetch(
            ["minf-r0/c1"]
        )


@pytest.mark.parametrize(
    ("with_capture_metadata", "policy_epoch"),
    [
        pytest.param(False, [(0, 7)], id="missing-capture-metadata"),
        pytest.param(True, [], id="no-policy-epoch-boundaries"),
        pytest.param(True, [(0, "x")], id="invalid-policy-epoch"),
        pytest.param(True, [(0, -1)], id="negative-policy-epoch"),
    ],
)
def test_megatron_stager_declines_ineligible_requests(
    tq_client, staging_partition, with_capture_metadata, policy_epoch
):
    stager = TQMegatronTokenStager(_megatron_sink(tq_client, staging_partition))
    admission = nemo_gym.CaptureAdmission(
        capture_key="minf-r0",
        model_call_id="c1",
        mode="text",
    )
    result = stager.stage(
        "minf-response-1" if with_capture_metadata else "ordinary-request",
        SimpleNamespace(
            prompt_token_ids=[10],
            generated_token_ids=[11],
            generated_log_probs=[-0.1],
        ),
        finished_metadata=SimpleNamespace(policy_epoch=policy_epoch),
        offload_params=(
            {"ng_capture": admission.model_dump(mode="json")}
            if with_capture_metadata
            else None
        ),
    )
    assert result is None


class _RecordingSource:
    """Stand-in for TQTokenSource: records fetched keys, serves two tokens and one media item per key."""

    def __init__(self):
        self.calls = []

    def fetch_prefix_chains(self, keys):
        self.calls.append(list(keys))
        return StagedPrefix(
            expanded=[int(k[1:]) * 10 + i for k in keys for i in range(2)],
            media_count=len(keys),
        )


@pytest.mark.parametrize("flat", [False, True], ids=["fetch_chains", "fetch"])
def test_chain_prefix_cache_fetches_only_uncached_suffix(flat):
    """``fetch_chains`` serves the Megatron preparer, flat ``fetch`` the vLLM
    worker; both fill the same cache entry, so a chain first read flat still
    reports its real media count afterwards without another TQ read."""
    source = _RecordingSource()
    cache = ChainPrefixCache(source)
    fetch = cache.fetch if flat else (lambda keys: cache.fetch_chains(keys).expanded)

    assert fetch(["k1", "k2"]) == [10, 11, 20, 21]
    assert fetch(["k1", "k2", "k3"]) == [10, 11, 20, 21, 30, 31]
    assert fetch(["k1", "k2"]) == [10, 11, 20, 21]
    assert source.calls == [["k1", "k2"], ["k3"]]
    assert cache.fetch_chains(["k1", "k2", "k3"]) == StagedPrefix(
        expanded=[10, 11, 20, 21, 30, 31], media_count=3
    )
    assert source.calls == [["k1", "k2"], ["k3"]]


def test_chain_prefix_cache_requires_an_installed_source():
    cache = ChainPrefixCache()
    with pytest.raises(RuntimeError, match="setup_token_capture"):
        cache.fetch_chains(["k1"])
    source = _RecordingSource()
    cache.install(source)
    assert cache.fetch_chains(["k1"]).expanded == [10, 11]


def test_chain_prefix_cache_evicts_oldest_insertion_past_256_entries():
    source = _RecordingSource()
    cache = ChainPrefixCache(source)
    for i in range(257):
        cache.fetch_chains([f"k{i}"])
    # k0 was the first insertion and is gone; k1 is still a hit.
    calls_before = len(source.calls)
    cache.fetch_chains(["k1"])
    assert len(source.calls) == calls_before
    cache.fetch_chains(["k0"])
    assert len(source.calls) == calls_before + 1


@pytest.mark.parametrize(
    ("resolve", "wrap"),
    [
        pytest.param(
            resolve_admission_prefix, lambda ids, media_count: ids, id="vllm-flat"
        ),
        pytest.param(
            resolve_admission_prefix_chains,
            lambda ids, media_count: StagedPrefix(
                expanded=ids, media_count=media_count
            ),
            id="megatron-chains",
        ),
    ],
)
def test_resolve_admission_prefix_dispatches_on_admission_shape(resolve, wrap):
    """Text -> empty; inline prefix -> its ids, no media; chain -> cache fetch."""
    source = _RecordingSource()
    cache = ChainPrefixCache(source)
    text = SimpleNamespace(mode="text", staging_chain=[], required_prefix_token_ids=[])
    inline = SimpleNamespace(
        mode="token_in", staging_chain=[], required_prefix_token_ids=[7, 8]
    )
    chained = SimpleNamespace(
        mode="token_in", staging_chain=["k1"], required_prefix_token_ids=[]
    )

    assert resolve(text, cache) == wrap([], 0)
    assert resolve(inline, cache) == wrap([7, 8], 0)
    assert resolve(chained, cache) == wrap([10, 11], 1)
    assert source.calls == [["k1"]]


def test_megatron_preparer_resolves_chains_through_the_shared_cache():
    source = _RecordingSource()
    preparer = TQMegatronPromptPreparer(source, bridge=False)
    assert isinstance(preparer._chain_prefix, ChainPrefixCache)

    child = nemo_gym.CaptureAdmission(
        capture_key="r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=2,
        mode="token_in",
        staging_chain=["k1"],
        parent_chain_hash="a" * 64,
    )
    grandchild = nemo_gym.CaptureAdmission(
        capture_key="r0",
        model_call_id="c3",
        parent_call_id="c2",
        prev_len=4,
        mode="token_in",
        staging_chain=["k1", "k2"],
        parent_chain_hash="b" * 64,
    )
    for admission, prompt, template_prefix, media_count in (
        (child, [80, 99, 5], [80, 99], 1),
        (grandchild, [80, 81, 82, 99, 6], [80, 81, 82, 99], 2),
    ):
        result = preparer.prepare_prompt(
            prompt,
            offload_params={
                "ng_capture": admission.model_dump(mode="json"),
                PREFIX_TEMPLATE_TOKEN_IDS_FIELD: template_prefix,
                PREFIX_EOS_TOKEN_ID_FIELD: 99,
                PREFIX_MEDIA_COUNT_FIELD: media_count,
            },
        )
        # A cache hit still reports the chain's media count and full length.
        assert (
            result.offload_params[PREFIX_EXPANDED_TOKEN_COUNT_FIELD]
            == admission.prev_len
        )
    # k1 was cached by the child call; the grandchild fetched only k2.
    assert source.calls == [["k1"], ["k2"]]


@pytest.mark.parametrize(
    ("media_tensors", "prev_count", "expected"),
    [
        # Packed patches, two 4x4 images of 4 patches each: drop image 1.
        (
            {
                "imgs": torch.arange(96.0).reshape(1, 8, 12),
                "imgs_sizes": torch.tensor([[4, 4], [4, 4]]),
            },
            1,
            {
                "imgs": torch.arange(48.0, 96.0).reshape(1, 4, 12),
                "imgs_sizes": torch.tensor([[4, 4]]),
            },
        ),
        # Nothing already staged: unchanged.
        (
            {
                "imgs": torch.arange(96.0).reshape(1, 8, 12),
                "imgs_sizes": torch.tensor([[4, 4], [4, 4]]),
            },
            0,
            {
                "imgs": torch.arange(96.0).reshape(1, 8, 12),
                "imgs_sizes": torch.tensor([[4, 4], [4, 4]]),
            },
        ),
        # Everything already staged: no media for this call.
        (
            {
                "imgs": torch.arange(96.0).reshape(1, 8, 12),
                "imgs_sizes": torch.tensor([[4, 4], [4, 4]]),
            },
            2,
            None,
        ),
        # Video: one 2-frame video already staged, one 1-frame video new.
        (
            {
                "imgs": torch.arange(144.0).reshape(1, 12, 12),
                "imgs_sizes": torch.tensor([[4, 4], [4, 4], [4, 4]]),
                "num_frames": torch.tensor([2, 1]),
            },
            1,
            {
                "imgs": torch.arange(96.0, 144.0).reshape(1, 4, 12),
                "imgs_sizes": torch.tensor([[4, 4]]),
                "num_frames": torch.tensor([1]),
            },
        ),
    ],
    ids=["patches", "none-staged", "all-staged", "video"],
)
def test_slice_media_tensors_keeps_only_new_items(media_tensors, prev_count, expected):
    sliced = slice_media_tensors(validate_media_tensors(media_tensors), prev_count)
    if expected is None:
        assert sliced is None
        return
    assert set(sliced) == set(expected)
    for name, value in expected.items():
        assert torch.equal(sliced[name], value), name


@pytest.mark.parametrize(
    ("media_tensors", "prev_count", "error"),
    [
        (
            {"imgs": torch.ones(1, 4, 12), "imgs_sizes": torch.tensor([[4, 4]])},
            2,
            "exceeds",
        ),
        # No per-item geometry at all: nothing says where image 1 ends.
        ({"imgs": torch.ones(1, 4, 12)}, 1, "require 'imgs_sizes'"),
        # 5 patches cannot tile two 4x4 images (8 patches of size 2).
        (
            {
                "imgs": torch.ones(1, 5, 12),
                "imgs_sizes": torch.tensor([[4, 4], [4, 4]]),
            },
            1,
            "describe 8 patches but imgs holds 5",
        ),
        # Rows that do not divide into whole patches of size 2.
        (
            {
                "imgs": torch.ones(1, 2, 12),
                "imgs_sizes": torch.tensor([[2, 3], [3, 4]]),
            },
            1,
            "divisible by the patch size",
        ),
        # Padded pixels [N, C, H, W] are not the packed layout the sink accepts.
        (
            {
                "imgs": torch.ones(2, 3, 4, 4),
                "imgs_sizes": torch.tensor([[4, 4], [4, 4]]),
            },
            1,
            r"must be \[1, total_patches, 3\*P\*P\]",
        ),
        # num_frames that does not partition the imgs_sizes rows.
        (
            {
                "imgs": torch.ones(1, 8, 12),
                "imgs_sizes": torch.tensor([[4, 4], [4, 4]]),
                "num_frames": torch.tensor([3]),
            },
            1,
            "does not partition",
        ),
    ],
    ids=[
        "exceeds",
        "no-geometry",
        "non-dividing",
        "mid-patch",
        "padded-pixels",
        "frames-do-not-tile",
    ],
)
def test_slice_media_tensors_rejects_inconsistent_geometry(
    media_tensors, prev_count, error
):
    """The layout checks are the sink's (``validate_media_tensors``); the
    slicer only adds the item-count bound."""
    with pytest.raises(ValueError, match=error):
        slice_media_tensors(validate_media_tensors(media_tensors), prev_count)


def test_generation_prefix_batch_round_trips_ragged_rows(tq_client, staging_partition):
    client = _RecordingClient(tq_client)
    sink = TQTokenSink(client, staging_partition=staging_partition)
    records, _, _ = build_fixture_artifacts("worked_example")
    more_records, _, _ = build_fixture_artifacts(
        "single_call", rollout_id="a-different-length-rollout-id"
    )
    records.extend(more_records)
    keys = sink.stage_generation_prefix_batch(
        records,
        checkpoint_id="batch-checkpoint",
        chunk_sequences=list(range(len(records))),
    )

    assert keys == [
        generation_cut_staging_key(
            "batch-checkpoint",
            record.capture_key,
            record.model_call_id,
            chunk_sequence=sequence,
        )
        for sequence, record in enumerate(records)
    ]
    assert len(client.put_kwargs) == 1
    assert client.put_kwargs[0]["sample_ids"] == keys
    assert [tag["digest"] for tag in client.put_kwargs[0]["tags"]] == [
        record.digest for record in records
    ]
    restored = TQTokenSource(tq_client, staging_partition=staging_partition).fetch(keys)
    assert [row.model_dump() for row in restored] == [
        record.model_dump(exclude={"extras"}) for record in records
    ]


def test_generation_prefix_batch_matches_single_rows_with_routes_and_topk(
    tq_client, media_partition
):
    from nemo_rl.utils.routed_experts_codec import encode_routed_experts

    client = _RecordingClient(tq_client)
    sink = TQTokenSink(
        client,
        staging_partition=media_partition,
        capture_media=True,
        media_pixel_dtype=torch.bfloat16,
    )
    source = TQTokenSource(
        client, staging_partition=media_partition, capture_media=True
    )
    chain, _, _ = build_fixture_artifacts("worked_example")
    single, _, _ = build_fixture_artifacts("single_call")
    records = [
        record.model_copy(
            update={
                "extras": {
                    "routed_experts": encode_routed_experts(
                        torch.arange(
                            len(record.token_ids_delta) * 4, dtype=torch.int16
                        ).reshape(-1, 2, 2)
                        + offset
                    )
                }
            }
        )
        for offset, record in enumerate([*chain[:2], single[0]])
    ]
    # Score centering stages each token's sampler top-k beside its routes.
    topk = [
        {
            SAMPLER_TOPK_TOKEN_IDS_FIELD: torch.arange(
                len(record.token_ids_delta) * 2, dtype=torch.int32
            ).reshape(-1, 2)
            + offset,
            SAMPLER_TOPK_LOGPROBS_FIELD: torch.full(
                (len(record.token_ids_delta), 2), -0.5 - offset
            ),
        }
        for offset, record in enumerate(records)
    ]

    single_keys = []
    for sequence, (record, attachments) in enumerate(zip(records, topk, strict=True)):
        single_keys += sink.stage_generation_prefix_batch(
            [record],
            checkpoint_id="single-cut",
            chunk_sequences=[sequence],
            attachments=[attachments],
        )
    puts_before = len(client.puts)
    batched_keys = sink.stage_generation_prefix_batch(
        records,
        checkpoint_id="batched-cut",
        chunk_sequences=list(range(len(records))),
        attachments=topk,
    )
    assert len(client.puts) - puts_before == 1

    single = source.fetch_for_finalization(
        single_keys, include_route_fragments=True, include_sampler_topk=True
    )
    batched = source.fetch_for_finalization(
        batched_keys, include_route_fragments=True, include_sampler_topk=True
    )
    for expected, actual, attachments in zip(single, batched, topk, strict=True):
        assert actual.snapshot == expected.snapshot
        assert actual.extras == expected.extras
        assert actual.routed_len == expected.routed_len
        assert actual.fragment.encoding == expected.fragment.encoding
        _assert_same_tensor(actual.fragment.routes, expected.fragment.routes)
        assert actual.media_present is False
        _assert_same_tensor(actual.sampler_topk[0], expected.sampler_topk[0])
        _assert_same_tensor(actual.sampler_topk[1], expected.sampler_topk[1])
        _assert_same_tensor(
            actual.sampler_topk[0], attachments[SAMPLER_TOPK_TOKEN_IDS_FIELD]
        )


@pytest.mark.parametrize(
    "second_routes",
    [
        # A column only the first row has would be dropped by the TensorDict.
        None,
        # Same shape but another dtype: stack_or_nest would promote it.
        (torch.int32, (2, 2)),
        # Another trailing dim: stack_or_nest would nest it.
        (torch.int16, (2, 3)),
    ],
)
def test_generation_prefix_batch_rejects_mixed_layouts_before_writing(second_routes):
    from nemo_rl.utils.routed_experts_codec import encode_routed_experts

    class UnexpectedClient:
        def put_samples(self, **kwargs):
            pytest.fail("a mixed-layout batch must not reach TQ")

    def routed(record, dtype, trailing):
        routes = torch.zeros(len(record.token_ids_delta), *trailing, dtype=dtype)
        return record.model_copy(
            update={"extras": {"routed_experts": encode_routed_experts(routes)}}
        )

    sink = TQTokenSink(UnexpectedClient(), staging_partition="test")
    records, _, _ = build_fixture_artifacts("worked_example")
    assert (
        sink.stage_generation_prefix_batch(
            [], checkpoint_id="checkpoint", chunk_sequences=[]
        )
        == []
    )
    second = records[1] if second_routes is None else routed(records[1], *second_routes)
    with pytest.raises(ValueError, match="different layouts"):
        sink.stage_generation_prefix_batch(
            [routed(records[0], torch.int16, (2, 2)), second],
            checkpoint_id="checkpoint",
            chunk_sequences=[0, 1],
        )


def test_generation_prefix_batch_failure_discards_every_key_and_raises():
    """A failed put may have written some fields, so every key is discarded."""

    class FailingClient:
        def __init__(self):
            self.calls = 0
            self.cleared = []

        def put_samples(self, **kwargs):
            self.calls += 1
            raise RuntimeError("injected partial batch write")

        def clear_samples(self, **kwargs):
            self.cleared.extend(kwargs["sample_ids"])

    client = FailingClient()
    sink = TQTokenSink(client, staging_partition="test")
    records, _, _ = build_fixture_artifacts("worked_example")
    with pytest.raises(RuntimeError, match="injected partial batch write"):
        sink.stage_generation_prefix_batch(
            records,
            checkpoint_id="checkpoint",
            chunk_sequences=list(range(len(records))),
        )

    assert client.calls == 1
    assert client.cleared == [
        generation_cut_staging_key(
            "checkpoint",
            record.rollout_id,
            record.model_call_id,
            chunk_sequence=sequence,
        )
        for sequence, record in enumerate(records)
    ]
