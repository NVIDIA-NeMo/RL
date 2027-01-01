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
"""Worker-owned image capture through the real sink and ordinary finalizer."""

import asyncio
import inspect
import json
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("nemo_gym.token_id_capture.staging")

from nemo_gym.token_id_capture.adapters.vllm import (
    MEDIA_SPANS_FIELD,
    VLLMCaptureAdapter,
)
from nemo_gym.token_id_capture.staging.capture import RolloutTokenCapture
from nemo_gym.token_id_capture.staging.records import (
    CallRecord,
    CaptureAdmission,
    RolloutReceipt,
)

from nemo_rl.algorithms.async_utils.replay_buffer import DataPlaneCheckpointBarrier
from nemo_rl.algorithms.forest_utils.utils import pad_forest_step_rows
from nemo_rl.data.captured_media import (
    MEDIA_TENSOR_DIGESTS_FIELD,
    CapturedMedia,
    MediaCaptureRejected,
    MediaColumnSpec,
    media_tensor_digests,
    pack_images,
    verify_restored_media,
)
from nemo_rl.data.captured_media import (
    capture_processed_media as _capture_processed_media,
)
from nemo_rl.data.multimodal_utils import reassemble_packed_multimodal, row_shapes_key
from nemo_rl.data_plane.adapters.noop import NoOpDataPlaneClient
from nemo_rl.data_plane.schema import DP_TRAIN_FIELDS
from nemo_rl.data_plane.tq_token_sink import (
    MEDIA_HAS_FRAMES_FIELD,
    MEDIA_IMGS_FIELD,
    MEDIA_IMGS_SIZES_FIELD,
    MEDIA_METADATA_DIGEST_FIELD,
    MEDIA_NUM_FRAMES_FIELD,
    MEDIA_PRESENT_FIELD,
    MEDIA_STAGING_FIELDS,
    MEDIA_TENSOR_COLUMNS,
    ROUTED_EXTRAS_METADATA_FIELD,
    STAGING_FIELDS,
    ChainPrefixCache,
    TQTokenSink,
    TQTokenSource,
)
from nemo_rl.experience.rollout_reassembler import RolloutReassembler
from nemo_rl.experience.route_assembly import verify_route_fragment_integrity
from nemo_rl.models.generation.openai_server_utils import splice_prefix_tokens
from nemo_rl.models.generation.prefix_recovery import PrefixRecovery
from nemo_rl.models.generation.prefix_recovery.recovery import _ResolvedGenerationCut
from nemo_rl.models.generation.vllm.vllm_worker_async import (
    VllmAsyncGenerationWorkerImpl,
)

pytestmark = pytest.mark.nemo_gym


def capture_processed_media(prompt, **kwargs):
    # Tiny fixtures use one-pixel patches; the worker supplies the model's size.
    kwargs.setdefault("patch_size", 1)
    kwargs.setdefault("image_token_id", 18)
    return _capture_processed_media(prompt, **kwargs)


def packed(pixels):
    frames = pixels.unsqueeze(0) if pixels.ndim == 3 else pixels
    return frames.permute(0, 2, 3, 1).reshape(-1, 3)


@dataclass(frozen=True)
class Span:
    offset: int
    length: int
    is_embed: torch.Tensor | None = None


def engine_prompt(tokens, images=(), patch_size=1):
    """Images are ordered (span, CHW pixels) pairs.

    Each image is handed over patch-packed, as vLLM's dynamic-resolution tiler does.
    """
    items = []
    for span, pixels in images:
        sizes = list(pixels.shape[-2:])
        data = {
            "pixel_values_flat": pack_images(
                pixels.unsqueeze(0), torch.tensor([sizes]), patch_size=patch_size
            )[0],
            "imgs_sizes": sizes,
            "num_tokens_per_image": span.length
            if span.is_embed is None
            else int(span.is_embed.sum()),
        }
        items.append(SimpleNamespace(get_data=lambda data=data: data))
    return {
        "prompt_token_ids": tokens,
        "mm_placeholders": {"image": [span for span, _ in images]},
        "mm_kwargs": {"image": items},
    }


@pytest.fixture
def dp():
    client = NoOpDataPlaneClient()
    client.register_partition(
        partition_id="staging",
        fields=STAGING_FIELDS + list(MEDIA_STAGING_FIELDS) + ["routed_experts"],
        num_samples=64,
        consumer_tasks=["finalize"],
    )
    client.register_partition(
        partition_id="train",
        fields=list(DP_TRAIN_FIELDS)
        + [
            "pixel_values",
            "imgs_sizes",
            "num_frames",
            "media_token_validity_mask",
        ],
        num_samples=64,
        consumer_tasks=["train"],
    )
    return client


def stage(
    dp,
    prompt,
    *,
    parent=None,
    retained=(),
    call_id="c1",
    rollout_id="r0",
    routes=False,
    partition="staging",
    sink=None,
    expect="staged",
    generation_token_ids=(31, 2),
):
    sink = sink or TQTokenSink(
        dp,
        staging_partition=partition,
        capture_media=True,
        media_pixel_dtype=torch.float32,
    )
    capture = RolloutTokenCapture(
        sink=sink, weight_version_fn=lambda: 3, adapter=VLLMCaptureAdapter()
    )
    prev_len = parent.cum_len if parent is not None else 0
    media = capture_processed_media(prompt, prev_len=prev_len, retained=retained)
    admission = CaptureAdmission(
        capture_key=rollout_id,
        model_call_id=call_id,
        mode="text" if parent is None else "token_in",
        parent_call_id=parent.model_call_id if parent else None,
        prev_len=prev_len,
        required_prefix_token_ids=prompt["prompt_token_ids"][:prev_len],
        parent_chain_hash=parent.chain_hash if parent else None,
    )
    assert len(generation_token_ids) == 2
    message = {
        "generation_token_ids": list(generation_token_ids),
        "generation_log_probs": [-0.25, -0.5],
    }
    if routes:
        message["routed_experts"] = torch.zeros(
            len(prompt["prompt_token_ids"]) + 2, 1, 1, dtype=torch.int16
        )
    payload = {
        "prompt_token_ids": prompt["prompt_token_ids"],
        "choices": [{"message": message}],
        MEDIA_SPANS_FIELD: [item.to_dict() for item in media.items],
    }
    attachments = media.tensors
    if routes:
        routed = VllmAsyncGenerationWorkerImpl._delta_align_routed_experts(
            payload,
            prev_len=prev_len,
            prompt_len=len(prompt["prompt_token_ids"]),
            generated_len=len(generation_token_ids),
        )
        attachments = {**(attachments or {}), "routed_experts": routed}
    # Pixels and routes ride beside the record as attachments: one sink write.
    coords = capture.complete_call_from_response(
        capture.begin_call(admission), payload, attachments=attachments
    )
    assert coords.disposition == expect
    if expect != "staged":
        return coords, media
    record = CallRecord(
        **coords.model_dump(exclude={"capture_key", "disposition"}),
        mode=admission.mode,
        response_id=f"response-{call_id}",
    )
    return record, media


def staged_media(dp, *keys, partition="staging"):
    """Read the media of the given call rows the way the finalizer does."""
    source = TQTokenSource(dp, staging_partition=partition, capture_media=True)
    items = source.fetch_for_finalization(list(keys))
    return source.fetch_media(items)


class RecordingClient:
    """NoOp client wrapper recording which columns each read selected."""

    def __init__(self, client):
        self.client = client
        self.gets = []

    def __getattr__(self, name):
        return getattr(self.client, name)

    def get_samples(self, *args, **kwargs):
        select = kwargs.get("select_fields", args[2] if len(args) > 2 else None)
        self.gets.append(list(select))
        return self.client.get_samples(*args, **kwargs)

    def tensor_reads(self):
        return [g for g in self.gets if set(g) & set(MEDIA_TENSOR_COLUMNS.values())]


def receipt(*records, rollout_id="r0", terminal=None):
    return RolloutReceipt(
        capture_key=rollout_id,
        manifest=list(records),
        terminal_model_call_id=terminal or records[-1].model_call_id,
        terminal_selection="declared",
    ).model_dump()


def finalizer(dp, **kwargs):
    kwargs.setdefault("capture_media", True)
    if kwargs["capture_media"]:
        kwargs.setdefault(
            "media_columns", MediaColumnSpec(pixel_dtype=torch.float32, patch_size=1)
        )
    return RolloutReassembler(
        dp,
        partition_id="train",
        staging_partition="staging",
        pad_token_id=0,
        max_seq_len=1000,
        **kwargs,
    )


def test_two_turn_images_are_captured_once_and_survive_restart(dp, tmp_path):
    a = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
    b = torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)
    root, media = stage(dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]))
    prefix = [10, 18, 18, 11, 31, 2]
    child, _ = stage(
        dp,
        engine_prompt(prefix + [12, 18, 18, 11], [(Span(1, 2), a), (Span(7, 2), b)]),
        parent=root,
        retained=media.items,
        call_id="c2",
    )
    [root_media, child_media] = staged_media(dp, root.staging_key, child.staging_key)
    assert root_media.imgs.numel() == a.numel()
    assert child_media.imgs.numel() == b.numel()
    # Both the descriptor and pixels are restored with the ordinary call rows.
    dp.save_checkpoint(tmp_path / "checkpoint")
    restored = NoOpDataPlaneClient()
    restored.load_checkpoint(tmp_path / "checkpoint")
    row = finalizer(restored).finalize_rollout("r0", receipt(root, child), reward=1.0)
    assert row.valid, row.rejection_reason
    assert row.token_ids == prefix + [12, 18, 18, 11, 31, 2]
    assert row.token_mask == [0.0] * 4 + [1.0] * 2 + [0.0] * 4 + [1.0] * 2
    assert row.logprobs == [0.0] * 4 + [-0.25, -0.5] + [0.0] * 4 + [-0.25, -0.5]
    assert row.media["imgs_sizes"].as_tensor().tolist() == [[2, 3], [4, 2]]
    assert row.media["num_frames"].as_tensor().tolist() == [1, 1]
    pixels = row.media["pixel_values"].as_tensor()
    torch.testing.assert_close(pixels[:6], packed(a), rtol=0, atol=0)
    torch.testing.assert_close(pixels[6:], packed(b), rtol=0, atol=0)


def test_publication_packs_mixed_rows_and_cleans_all_call_media(dp):
    a = torch.ones(3, 2, 3)
    root, _ = stage(dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]))
    # An off-chain root is cleanup-owned but never contributes pixels.
    discarded, _ = stage(
        dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), a * 9)]), call_id="discarded"
    )
    text, _ = stage(dp, engine_prompt([10, 11]), rollout_id="text")
    result = finalizer(dp).finalize_group(
        "g0",
        ["r0", "text", "bad"],
        [
            receipt(root, discarded, terminal="c1"),
            receipt(text, rollout_id="text"),
            None,
        ],
        [1.0, 0.0, 0.0],
        mask_sample=[False] * 3,
        fallback_weight_version=3,
        prompt_idx=0,
        canonical_sample_ids=["g0_g0", "g0_g1", "g0_g2"],
    )
    assert result.valid_row_count == 2
    # One of the two valid rows carries media; the rejected row does not count.
    assert result.metrics["finalize/media_row_rate"] == 0.5
    fields = dp.get_samples(result.meta.sample_ids, "train", result.meta.fields)
    assert fields["sample_mask"].tolist() == [1.0, 1.0, 0.0]
    materialized = dict(fields)
    reassemble_packed_multimodal(materialized, result.meta.tags)
    assert materialized["pixel_values"].row_shapes() == [[[6, 3]], [], []]
    torch.testing.assert_close(materialized["pixel_values"].as_tensor(), packed(a))
    assert dp.list_sample_ids("staging") == []


@pytest.mark.parametrize(
    "corruption, reason",
    [
        ("missing", "invalid_media_columns:"),
        ("geometry", "invalid_media_columns:"),
        ("dtype", "invalid_media_columns:"),
        ("frames_flag", "invalid_media_columns:"),
        ("orphan_frames_flag", "invalid_staging_row:"),
        ("metadata_digest", "invalid_staging_row:"),
    ],
)
def test_missing_or_corrupt_media_rejects_rollout(dp, corruption, reason):
    root, _ = stage(
        dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), torch.ones(3, 2, 3))])
    )
    stored = dp._partitions["staging"].rows[root.staging_key]
    if corruption == "missing":
        del stored[MEDIA_IMGS_FIELD]
    elif corruption == "geometry":
        stored[MEDIA_IMGS_SIZES_FIELD][0] += 1
    elif corruption == "dtype":
        stored[MEDIA_IMGS_FIELD] = stored[MEDIA_IMGS_FIELD].to(torch.int64)
    elif corruption == "frames_flag":
        # A still flagged as video reads the all-zero num_frames sentinel.
        stored[MEDIA_HAS_FRAMES_FIELD] = torch.tensor(True)
    elif corruption == "metadata_digest":
        # The finalizer must reject, not crash, on a checksum mismatch.
        stored[MEDIA_METADATA_DIGEST_FIELD][0] ^= 1
    else:
        stored[MEDIA_PRESENT_FIELD] = torch.tensor(False)
        stored[MEDIA_HAS_FRAMES_FIELD] = torch.tensor(True)
    row = finalizer(dp).finalize_rollout("r0", receipt(root), reward=1.0)
    assert not row.valid
    assert row.rejection_reason.startswith(reason), row.rejection_reason
    assert row.media is None


def test_image_free_continuation_has_no_pixel_column(dp):
    a = torch.ones(3, 2, 3)
    root, media = stage(dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]))
    child, descriptor = stage(
        dp,
        engine_prompt([10, 18, 18, 11, 31, 2, 50], [(Span(1, 2), a)]),
        parent=root,
        retained=media.items,
        call_id="c2",
    )
    assert descriptor.items == ()
    child_row = dp._partitions["staging"].rows[child.staging_key]
    # Every row of a media partition carries the columns; this one is flagged
    # empty and holds sentinels, so the finalizer never reads its tensors. The
    # sentinels keep each column's dtype: TQ allows one dtype per field.
    assert child_row[MEDIA_PRESENT_FIELD].item() is False
    root_row = dp._partitions["staging"].rows[root.staging_key]
    for column in MEDIA_TENSOR_COLUMNS.values():
        assert child_row[column].dtype is root_row[column].dtype, column
    client = RecordingClient(dp)
    row = finalizer(client).finalize_rollout("r0", receipt(root, child), reward=1.0)
    assert row.valid, row.rejection_reason
    assert row.media["imgs_sizes"].as_tensor().tolist() == [[2, 3]]
    [tensor_read] = client.tensor_reads()
    assert tensor_read == list(MEDIA_TENSOR_COLUMNS.values())


def test_repeated_asset_occurrences_remain_distinct(dp):
    a = torch.ones(3, 2, 3)
    root, _ = stage(
        dp, engine_prompt([10, 18, 18, 11, 18, 18], [(Span(1, 2), a), (Span(4, 2), a)])
    )
    row = finalizer(dp).finalize_rollout("r0", receipt(root), reward=1.0)
    assert row.valid
    assert row.media["pixel_values"].as_tensor().shape == (12, 3)


def test_patch_order_matches_bridge_dynamic_images():
    frames = torch.arange(96, dtype=torch.float32).reshape(2, 3, 4, 4)
    result = pack_images(frames, torch.tensor([[4, 4], [4, 4]]), patch_size=2)
    expected = torch.stack(
        [
            frame[:, y : y + 2, x : x + 2].reshape(-1)
            for frame in frames
            for y in (0, 2)
            for x in (0, 2)
        ]
    ).unsqueeze(0)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_pixel_snapshot_owns_storage_and_preserves_dtype(dtype):
    a = torch.arange(18, dtype=dtype).reshape(3, 2, 3)
    original = packed(a.clone())
    prompt = engine_prompt([18, 18], [(Span(0, 2), a)])
    media = capture_processed_media(prompt, prev_len=0)
    # Zero the tensor the capture actually read; the CHW input `a` was copied by packing.
    prompt["mm_kwargs"]["image"][0].get_data()["pixel_values_flat"].zero_()
    torch.testing.assert_close(media.tensors["imgs"][0], original, rtol=0, atol=0)


@pytest.mark.parametrize("change", ["length", "size", "dropped", "cache_reference"])
def test_changed_retained_images_fail_before_inference(change):
    a = torch.ones(3, 2, 3)
    first = capture_processed_media(
        engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]), prev_len=0
    )
    image = torch.ones(3, 3, 2) if change == "size" else a
    span = Span(1, 1 if change == "length" else 2)
    prompt = engine_prompt(
        [10, 18, 18, 11, 31, 2, 50], [] if change == "dropped" else [(span, image)]
    )
    if change == "cache_reference":
        prompt["mm_kwargs"]["image"][0] = None
    with pytest.raises(MediaCaptureRejected) as excinfo:
        capture_processed_media(prompt, prev_len=6, retained=first.items)
    # A changed retained image carries its own code so the worker's HTTP 400
    # (and its log line) distinguish it from other capture-time rejections.
    expected = (
        "retained_media_changed"
        if change in ("length", "size")
        else "media_capture_rejected"
    )
    assert excinfo.value.code == expected


def test_splice_coordinates_handle_reasoning_shift_and_repeated_pad_runs():
    a, b = torch.ones(3, 2, 3), torch.ones(3, 3, 2)
    original = [10, 18, 18, 11, 77, 78, 31, 2]
    first = capture_processed_media(
        engine_prompt(original, [(Span(1, 2), a)]), prev_len=0
    )
    # The template drops old reasoning; the new image uses the same pad run.
    template = [10, 18, 18, 11, 31, 2, 12, 18, 18, 11]
    splice = splice_prefix_tokens(
        tokenizer=SimpleNamespace(eos_token_id=2),
        model_prefix_token_ids=original,
        template_prefix_token_ids=template[:6],
        template_token_ids=template,
        eos_token_id=2,
    )
    prompt = engine_prompt(template, [(Span(1, 2), a), (Span(7, 2), b)])
    captured = capture_processed_media(
        prompt, prev_len=len(original), retained=first.items, splice=splice
    )
    assert captured.items[0].embedding_spans[0][0] == 9
    assert prompt["mm_placeholders"]["image"][1].offset == 9
    assert splice.token_ids == original + [12, 18, 18, 11]


def test_continuation_captures_only_new_media_and_rejects_changed_pixels():
    from nemo_rl.data_plane.tq_token_sink import StagedMediaTensors

    a, b = torch.ones(3, 2, 3), torch.full((3, 3, 2), 7.0)
    original = [10, 18, 18, 11, 77, 78, 31, 2]
    first = capture_processed_media(
        engine_prompt(original, [(Span(1, 2), a)]), prev_len=0
    )
    template = [10, 18, 18, 11, 31, 2, 12, 18, 18, 11]
    splice = splice_prefix_tokens(
        tokenizer=SimpleNamespace(eos_token_id=2),
        model_prefix_token_ids=original,
        template_prefix_token_ids=template[:6],
        template_token_ids=template,
        eos_token_id=2,
    )
    retained = (StagedMediaTensors(**first.tensors, num_frames=None),)
    prompt = engine_prompt(template, [(Span(1, 2), a), (Span(7, 2), b)])
    media = capture_processed_media(
        prompt,
        prev_len=len(original),
        retained=first.items,
        retained_tensors=retained,
        splice=splice,
    )
    assert [item.placeholder_offset for item in media.items] == [9]
    assert [span.offset for span in prompt["mm_placeholders"]["image"]] == [1, 9]
    torch.testing.assert_close(media.tensors["imgs"][0], packed(b), rtol=0, atol=0)
    with pytest.raises(
        MediaCaptureRejected, match="Retained processed media changed"
    ) as excinfo:
        capture_processed_media(
            engine_prompt(template, [(Span(1, 2), a + 3), (Span(7, 2), b)]),
            prev_len=len(original),
            retained=first.items,
            retained_tensors=retained,
            splice=splice,
        )
    assert excinfo.value.code == "retained_media_changed"
    # A rewritten context starts a root and records its own current pixels.
    rewritten = capture_processed_media(
        engine_prompt([10, 18, 18, 11], [(Span(1, 2), a + 3)]),
        prev_len=0,
        retained_tensors=(),
    )
    torch.testing.assert_close(rewritten.tensors["imgs"][0], packed(a + 3))
    with pytest.raises(ValueError, match="do not cover"):
        capture_processed_media(
            engine_prompt(template, [(Span(1, 2), a), (Span(7, 2), b)]),
            prev_len=len(original),
            retained=first.items,
            retained_tensors=(),
            splice=splice,
        )


def test_delta_storage_rejects_retained_geometry_changes():
    a = torch.ones(3, 2, 3)
    first = capture_processed_media(
        engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]), prev_len=0
    )
    with pytest.raises(ValueError, match="Retained media"):
        capture_processed_media(
            engine_prompt(
                [10, 18, 18, 11, 31, 2, 50], [(Span(1, 2), torch.ones(3, 3, 2))]
            ),
            prev_len=6,
            retained=first.items,
        )


def test_changed_retained_pad_run_cannot_steal_the_next_image():
    a = torch.ones(3, 2, 3)
    original = [10, 18, 18, 18, 18, 11, 2, 31, 2]
    first = capture_processed_media(
        engine_prompt(original, [(Span(1, 4), a)]), prev_len=0
    )
    template_prefix = [10, 18, 18, 11, 2, 31, 2]
    template = template_prefix + [12, 18, 18, 11]
    splice = splice_prefix_tokens(
        tokenizer=SimpleNamespace(eos_token_id=2),
        model_prefix_token_ids=original,
        template_prefix_token_ids=template_prefix,
        template_token_ids=template,
        eos_token_id=2,
    )
    with pytest.raises(ValueError, match="Retained media"):
        capture_processed_media(
            engine_prompt(template, [(Span(1, 2), a), (Span(8, 2), a)]),
            prev_len=len(original),
            retained=first.items,
            splice=splice,
        )


def test_noncontiguous_embedding_mask_is_rejected():
    with pytest.raises(ValueError, match="contiguous"):
        capture_processed_media(
            engine_prompt(
                [18, 0, 18],
                [(Span(0, 3, torch.tensor([True, False, True])), torch.ones(3, 2, 3))],
            ),
            prev_len=0,
        )


def test_span_mask_is_preserved_on_remap():
    mask = torch.tensor([False, True, True, False])
    splice = splice_prefix_tokens(
        tokenizer=SimpleNamespace(eos_token_id=2),
        model_prefix_token_ids=[10, 77, 31, 2],
        template_prefix_token_ids=[10, 31, 2],
        template_token_ids=[10, 31, 2, 11, 18, 18, 12],
        eos_token_id=2,
    )
    prompt = engine_prompt(
        [10, 31, 2, 11, 18, 18, 12], [(Span(3, 4, mask), torch.ones(3, 2, 3))]
    )
    captured = capture_processed_media(prompt, prev_len=4, splice=splice)
    assert captured.items[0].embedding_spans[0][0] == 5
    assert prompt["mm_placeholders"]["image"][0].is_embed is mask


def test_failed_combined_write_is_capture_failed_and_leaves_no_row(dp, monkeypatch):
    """Tokens and pixels share one write: a failure is reported at call time
    (no ``staged`` coords for a row the finalizer would have to reject) and the
    attempted key is discarded."""
    sink = TQTokenSink(
        dp,
        staging_partition="staging",
        capture_media=True,
        media_pixel_dtype=torch.float32,
    )
    cleared = []

    def fail(*args, **kwargs):
        raise OSError("media write failed")

    monkeypatch.setattr(sink._store, "put", fail)
    monkeypatch.setattr(sink._store, "clear", lambda keys: cleared.append(list(keys)))
    coords, _ = stage(
        dp,
        engine_prompt([18, 18], [(Span(0, 2), torch.ones(3, 2, 3))]),
        sink=sink,
        expect="capture_failed",
    )
    assert coords.staging_key is None
    assert cleared == [["r0/c1"]]
    assert dp.list_sample_ids("staging") == []


def test_media_chain_reads_present_rows_once_in_chain_order(dp):
    """Media on calls one and two, none on three: one batched tensor read for
    the two present keys, in chain order, concatenated for the learner."""
    a, b = torch.ones(3, 2, 3), torch.full((3, 4, 2), 2.0)
    c1, media1 = stage(dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]))
    p1 = [10, 18, 18, 11, 31, 2]
    c2, media2 = stage(
        dp,
        engine_prompt(p1 + [12, 18, 18, 11], [(Span(1, 2), a), (Span(7, 2), b)]),
        parent=c1,
        retained=media1.items,
        call_id="c2",
    )
    p2 = p1 + [12, 18, 18, 11, 31, 2]
    c3, media3 = stage(
        dp,
        engine_prompt(p2 + [50], [(Span(1, 2), a), (Span(7, 2), b)]),
        parent=c2,
        retained=media1.items + media2.items,
        call_id="c3",
    )
    assert media3.tensors is None
    client = RecordingClient(dp)
    row = finalizer(client).finalize_rollout("r0", receipt(c1, c2, c3), reward=1.0)
    assert row.valid, row.rejection_reason
    assert len(client.tensor_reads()) == 1
    assert row.media["imgs_sizes"].as_tensor().tolist() == [[2, 3], [4, 2]]
    pixels = row.media["pixel_values"].as_tensor()
    torch.testing.assert_close(pixels[:6], packed(a), rtol=0, atol=0)
    torch.testing.assert_close(pixels[6:], packed(b), rtol=0, atol=0)


def test_text_rollout_in_media_partition_issues_no_tensor_read(dp):
    root, _ = stage(dp, engine_prompt([10, 11]))
    child, _ = stage(dp, engine_prompt([10, 11, 31, 2, 12]), parent=root, call_id="c2")
    client = RecordingClient(dp)
    row = finalizer(client).finalize_rollout("r0", receipt(root, child), reward=1.0)
    assert row.valid, row.rejection_reason
    assert row.media is None
    assert client.tensor_reads() == []
    # The base read still carried the presence flags.
    assert all(MEDIA_PRESENT_FIELD in read for read in client.gets[:1])


def test_mixed_image_and_video_chain_is_rejected_before_any_tensor_read(dp):
    a = torch.ones(3, 2, 3)
    root, media = stage(dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]))
    child, _ = stage(
        dp,
        engine_prompt(
            [10, 18, 18, 11, 31, 2, 18, 18], [(Span(1, 2), a), (Span(6, 2), a)]
        ),
        parent=root,
        retained=media.items,
        call_id="c2",
    )
    # Forge the child into a (well-formed) one-frame video row.
    child_row = dp._partitions["staging"].rows[child.staging_key]
    child_row[MEDIA_HAS_FRAMES_FIELD] = torch.tensor(True)
    child_row[MEDIA_NUM_FRAMES_FIELD] = torch.tensor([1], dtype=torch.int32)
    client = RecordingClient(dp)
    row = finalizer(client).finalize_rollout("r0", receipt(root, child), reward=1.0)
    assert not row.valid
    assert row.rejection_reason.startswith("media_chain_incompatible:mixed")
    assert client.tensor_reads() == []


def test_text_only_partition_finalizes_without_media_columns():
    client = NoOpDataPlaneClient()
    client.register_partition(
        partition_id="staging",
        fields=list(STAGING_FIELDS),
        num_samples=8,
        consumer_tasks=["finalize"],
    )
    client.register_partition(
        partition_id="train",
        fields=list(DP_TRAIN_FIELDS),
        num_samples=8,
        consumer_tasks=["train"],
    )
    sink = TQTokenSink(client, staging_partition="staging", capture_media=False)
    record, _ = stage(client, engine_prompt([10, 11]), sink=sink)
    assert not (
        set(MEDIA_STAGING_FIELDS) & set(client._partitions["staging"].rows["r0/c1"])
    )
    recording = RecordingClient(client)
    row = finalizer(recording, capture_media=False).finalize_rollout(
        "r0", receipt(record), reward=1.0
    )
    assert row.valid, row.rejection_reason
    assert row.media is None
    assert all(not (set(MEDIA_STAGING_FIELDS) & set(read)) for read in recording.gets)


def test_media_and_routes_share_extras_integrity(dp):
    root, _ = stage(
        dp,
        engine_prompt([10, 18, 18, 11], [(Span(1, 2), torch.ones(3, 2, 3))]),
        routes=True,
    )
    row = finalizer(dp, router_replay_enabled=True).finalize_rollout(
        "r0", receipt(root), reward=1.0
    )
    assert row.valid, row.rejection_reason
    assert row.media and row.routed_experts is not None


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("verify_pixels", [False, True])
def test_worker_restart_validates_retained_media(
    dp, inline, verify_pixels, monkeypatch
):
    a = torch.ones(3, 2, 3)
    root, _ = stage(dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]))
    source = TQTokenSource(dp, staging_partition="staging", capture_media=True)
    if not verify_pixels:
        monkeypatch.setattr(
            source,
            "fetch_media",
            lambda _: pytest.fail("ordinary lookup fetched pixels"),
        )
    worker = SimpleNamespace(
        _capture_media=True,
        _hash_captured_media=False,
        _capture_image_token_id=18,
        _capture_patch_size=1,
        _capture_media_family="omni",
        _capture_spatial_merge_size=None,
        _capture_cast_pixel_dtype=None,
        _staging_source=source,
        _chain_prefix=ChainPrefixCache(source),
    )
    prefix = [10, 18, 18, 11, 31, 2]
    admission = CaptureAdmission(
        capture_key="r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=len(prefix),
        mode="token_in",
        parent_chain_hash=root.chain_hash,
        required_prefix_token_ids=prefix if inline else [],
        staging_chain=[] if inline else [root.staging_key],
    )
    descriptor = VllmAsyncGenerationWorkerImpl._capture_request_media(
        worker,
        engine_prompt(prefix + [50], [(Span(1, 2), a)]),
        admission=admission,
        verify_retained_media=verify_pixels,
    )
    assert descriptor.items == ()
    assert descriptor.tensors is None
    with pytest.raises(ValueError, match="Retained media"):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker,
            engine_prompt(prefix + [50], [(Span(1, 2), torch.ones(3, 3, 2))]),
            admission=admission,
            verify_retained_media=verify_pixels,
        )

    if verify_pixels:
        with pytest.raises(
            MediaCaptureRejected, match="Retained processed media changed"
        ) as excinfo:
            VllmAsyncGenerationWorkerImpl._capture_request_media(
                worker,
                engine_prompt(prefix + [50], [(Span(1, 2), a + 1)]),
                admission=admission,
                verify_retained_media=True,
            )
        assert excinfo.value.code == "retained_media_changed"


def _stage_media_prefix(dp, tokens, prompt):
    """Capture a media call with prefix cuts on and stage its first prefix row.

    Returns the worker, the captured media, and the row's staging key; the row
    is written exactly as a checkpoint cut writes it.
    """
    worker = SimpleNamespace(
        _capture_media=True,
        _hash_captured_media=True,
        _capture_image_token_id=18,
        _capture_patch_size=1,
        _capture_media_family="omni",
        _capture_spatial_merge_size=None,
        _capture_cast_pixel_dtype=None,
    )
    admission = CaptureAdmission(
        rollout_id="r0", model_call_id="c1", prev_len=0, mode="text"
    )
    media = VllmAsyncGenerationWorkerImpl._capture_request_media(
        worker, prompt, admission=admission
    )
    sink = TQTokenSink(
        dp,
        staging_partition="staging",
        capture_media=True,
        media_pixel_dtype=torch.float32,
    )
    capture = RolloutTokenCapture(
        sink=sink, weight_version_fn=lambda: 3, adapter=VLLMCaptureAdapter()
    )
    record = capture.build_prefix_record(
        capture.begin_call(admission),
        prompt_token_ids=tokens,
        generated_token_ids=[31],
        generated_logprobs=[-0.25],
        extras=VllmAsyncGenerationWorkerImpl._generation_cut_record_payload(
            worker, SimpleNamespace(media=media)
        ),
    )
    [staged_key] = sink.stage_generation_prefix_batch(
        [record], checkpoint_id="checkpoint-1", chunk_sequences=[0]
    )
    return worker, media, staged_key


@pytest.mark.parametrize(
    ("tokens", "make_prompt", "pixels"),
    [
        pytest.param(
            [10, 18, 18, 11],
            lambda tokens, pixels: engine_prompt(tokens, [(Span(1, 2), pixels)]),
            torch.arange(18, dtype=torch.float32).reshape(3, 2, 3),
            id="image",
        ),
        pytest.param(
            # Two temporal tubelets separated by timestamp text.
            [10, 90, 18, 18, 91, 18, 18, 11],
            lambda tokens, frames: video_prompt(tokens, [(Span(1, 6), frames)]),
            torch.arange(48, dtype=torch.float32).reshape(4, 3, 2, 2),
            id="video",
        ),
    ],
)
def test_generation_prefix_restore_verifies_media_by_digest_without_pixels(
    dp, tokens, make_prompt, pixels
):
    worker, media, staging_key = _stage_media_prefix(
        dp, tokens, make_prompt(tokens, pixels)
    )
    assert media.tensor_digests == media_tensor_digests(media.tensors)
    # Only a video call carries frame counts, so only its digests cover them.
    is_video = media.items[0].modality == "video"
    assert ("num_frames" in media.tensor_digests) is is_video

    client = RecordingClient(dp)
    source = TQTokenSource(client, staging_partition="staging", capture_media=True)
    [chunk] = source.fetch_for_finalization([staging_key])
    assert not chunk.media_present
    restored = VllmAsyncGenerationWorkerImpl._restore_generation_cut_media(
        worker, _verified_snapshot(chunk)
    )
    assert restored == CapturedMedia(
        items=media.items, tensors=None, tensor_digests=media.tensor_digests
    )
    assert not client.tensor_reads()

    resumed = CaptureAdmission(
        rollout_id="r0-a1", model_call_id="c2", prev_len=0, mode="text"
    )
    verified = VllmAsyncGenerationWorkerImpl._capture_request_media(
        worker,
        make_prompt(tokens, pixels),
        admission=resumed,
        restored=restored,
    )
    torch.testing.assert_close(verified.tensors["imgs"], media.tensors["imgs"])

    with pytest.raises(
        MediaCaptureRejected, match=r"changed tensors: \['imgs'\]"
    ) as error:
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker,
            make_prompt(tokens, torch.full_like(pixels, 9)),
            admission=resumed,
            restored=restored,
        )
    assert error.value.code == "retained_media_changed"


def _media_prefix_chunk(dp):
    tokens = [10, 18, 18, 11]
    pixels = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
    worker, _, staging_key = _stage_media_prefix(
        dp, tokens, engine_prompt(tokens, [(Span(1, 2), pixels)])
    )
    source = TQTokenSource(dp, staging_partition="staging", capture_media=True)
    [chunk] = source.fetch_for_finalization([staging_key])
    return worker, chunk


def _verified_snapshot(chunk):
    """A one-chunk prefix as resolve_restore verifies it: the chunk's record with its extras."""
    return SimpleNamespace(
        extras=chunk.extras,
        token_ids_delta=chunk.snapshot.token_ids_delta,
        prev_len=chunk.snapshot.prev_len,
    )


def test_generation_prefix_media_restore_fails_closed_without_extras(dp):
    # The prefix digest covers the extras, so only a writer bug drops them.
    worker, chunk = _media_prefix_chunk(dp)

    with pytest.raises(MediaCaptureRejected, match="media metadata is missing"):
        VllmAsyncGenerationWorkerImpl._restore_generation_cut_media(
            worker, _verified_snapshot(replace(chunk, extras=None))
        )


def test_generation_cut_rebuild_rejects_extras_after_the_first_chunk(dp):
    _, chunk = _media_prefix_chunk(dp)
    later = replace(chunk, extras={MEDIA_SPANS_FIELD: []})
    recovery = SimpleNamespace(
        _parts=SimpleNamespace(router_replay=False, sampler_top_k=0)
    )
    admission = SimpleNamespace(
        generation_cut=SimpleNamespace(staging_keys=("chunk-0", "chunk-1"))
    )

    # The check runs before the admission or recovery state is consulted.
    with pytest.raises(RuntimeError, match="only the first generation-cut chunk"):
        PrefixRecovery._rebuild_prefix(recovery, admission, [], [chunk, later])


def _image_media() -> CapturedMedia:
    return capture_processed_media(
        engine_prompt([10, 18, 18, 11], [(Span(1, 2), torch.ones(3, 2, 3))]),
        prev_len=0,
    )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda media: replace(media, items=()),
            r"items equal: False; changed tensors: \[\]",
        ),
        (
            lambda media: replace(
                media,
                tensors={**media.tensors, "imgs": media.tensors["imgs"] + 1},
            ),
            r"items equal: True; changed tensors: \['imgs'\]",
        ),
    ],
    ids=["items", "bytes"],
)
def test_verify_restored_media_rejects_changed_items_or_tensors(change, match):
    def hashed(media: CapturedMedia) -> CapturedMedia:
        # As reprocessing does whenever prefix cuts are on.
        return replace(media, tensor_digests=media_tensor_digests(media.tensors))

    media = hashed(_image_media())
    restored = replace(media, tensors=None)
    verify_restored_media(media, restored)

    with pytest.raises(MediaCaptureRejected, match=match) as error:
        verify_restored_media(hashed(change(media)), restored)
    assert error.value.code == "retained_media_changed"


def test_media_tensor_digests_fingerprint_dtype_shape_and_bytes():
    pixels = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    digests = media_tensor_digests({"imgs": pixels, "imgs_sizes": torch.ones(1, 2)})

    assert list(digests) == ["imgs", "imgs_sizes"]
    assert digests["imgs"]["dtype"] == "torch.bfloat16"
    assert digests["imgs"]["shape"] == [2, 3]
    assert media_tensor_digests({"imgs": pixels.clone()}) == {"imgs": digests["imgs"]}
    reshaped = media_tensor_digests({"imgs": pixels.reshape(3, 2)})["imgs"]
    assert reshaped["sha256"] == digests["imgs"]["sha256"]
    assert reshaped["shape"] != digests["imgs"]["shape"]
    assert media_tensor_digests(None) == {}


@pytest.mark.parametrize("with_routed_experts", [False, True])
def test_worker_completion_stages_pixels_and_only_returns_capture_coordinates(
    dp, monkeypatch, with_routed_experts
):
    from nemo_gym.token_id_capture.adapters.vllm import VLLMCaptureAdapter

    def forbidden_codec(*args, **kwargs):
        pytest.fail("captured routes must remain tensors alongside media")

    for target in (
        "nemo_rl.utils.routed_experts_codec.encode_routed_experts",
        "nemo_rl.utils.routed_experts_codec.decode_routed_experts",
        "nemo_rl.experience.route_assembly.encode_routed_experts",
    ):
        monkeypatch.setattr(target, forbidden_codec)
    worker = object.__new__(VllmAsyncGenerationWorkerImpl)
    worker._init_token_capture_state()
    sink = TQTokenSink(
        dp,
        staging_partition="staging",
        capture_media=True,
        media_pixel_dtype=torch.float32,
    )
    worker._capture_sink = sink
    worker.token_capture = RolloutTokenCapture(
        sink=sink,
        weight_version_fn=lambda: 0,
        adapter=VLLMCaptureAdapter(),
    )
    request = SimpleNamespace(
        ng_capture={"capture_key": "r0", "model_call_id": "c1", "mode": "text"}
    )
    descriptor = capture_processed_media(
        engine_prompt([18, 18], [(Span(0, 2), torch.ones(3, 2, 3))]),
        prev_len=0,
    )
    worker._begin_request_capture(request, [18, 18], media=descriptor)
    content = {
        "choices": [
            {
                "message": {
                    "content": "done",
                    "generation_token_ids": [2],
                    "generation_log_probs": [-0.5],
                }
            }
        ]
    }
    routes = torch.arange(6, dtype=torch.int16).reshape(3, 1, 2)
    if with_routed_experts:
        content["choices"][0]["message"]["routed_experts"] = routes
    response = worker._finish_request_capture(request, content)
    assert response["ng_commit_coords"]["disposition"] == "staged"
    assert "media" not in response and MEDIA_SPANS_FIELD not in response
    assert "routed_experts" not in response["choices"][0]["message"]
    json.dumps(response)
    assert len(worker._capture_registry) == 0
    [media] = staged_media(dp, "r0/c1")
    torch.testing.assert_close(media.imgs, torch.ones(1, 6, 3))
    if with_routed_experts:
        source = TQTokenSource(dp, staging_partition="staging", capture_media=True)
        [fetched] = source.fetch_for_finalization(
            ["r0/c1"], include_route_fragments=True
        )
        torch.testing.assert_close(fetched.fragment.routes, routes)
        assert verify_route_fragment_integrity(
            fetched.fragment,
            extras_digest_version=fetched.snapshot.extras_digest_version,
            expected_extras_digest=fetched.snapshot.extras_digest,
        )


def video_prompt(tokens, videos, images=()):
    """Use the exact vLLM 0.25.1 per-video processor field names."""
    prompt = engine_prompt(tokens, images)
    spans, items = [], []
    for span, frames in videos:
        data = {
            "pixel_values_flat_video": frames,
            "video_num_patches": torch.tensor(frames.shape[0]),
            "frames_indices": torch.arange(frames.shape[0]),
            "frame_duration_ms": torch.tensor(500),
        }
        spans.append(span)
        items.append(SimpleNamespace(get_data=lambda data=data: data))
    prompt["mm_placeholders"]["video"] = spans
    prompt["mm_kwargs"]["video"] = items
    return prompt


def test_native_video_keeps_frames_and_timestamp_separated_embeddings(dp):
    frames = torch.arange(48, dtype=torch.float32).reshape(4, 3, 2, 2)
    # Two temporal tubelets: timestamp text separates their image-context runs.
    tokens = [10, 90, 18, 18, 91, 18, 18, 11]
    record, media = stage(dp, video_prompt(tokens, [(Span(1, 6), frames)]))
    assert media.items[0].modality == "video"
    assert media.items[0].embedding_spans == ((2, 2), (5, 2))
    assert media.items[0].placeholder_length == 6
    row = finalizer(dp).finalize_rollout("r0", receipt(record), reward=1.0)
    assert row.valid, row.rejection_reason
    torch.testing.assert_close(
        row.media["pixel_values"].as_tensor(), packed(frames), rtol=0, atol=0
    )
    assert row.media["imgs_sizes"].as_tensor().tolist() == [[2, 2]] * 4
    assert row.media["num_frames"].as_tensor().tolist() == [4]


def test_video_frame_groups_survive_checkpoint(dp, tmp_path):
    frames_a, frames_b = torch.ones(2, 3, 2, 2), torch.full((4, 3, 4, 2), 9.0)
    tokens = [10, 90, 18, 91, 18, 11]
    root, media = stage(dp, video_prompt(tokens, [(Span(1, 4), frames_a)]))
    prefix = tokens + [31, 2]
    child, _ = stage(
        dp,
        video_prompt(
            prefix + [90, 18, 91, 18],
            [(Span(1, 4), frames_a), (Span(len(prefix), 4), frames_b)],
        ),
        parent=root,
        retained=media.items,
        call_id="c2",
    )
    [child_media] = staged_media(dp, child.staging_key)
    assert child_media.imgs.numel() == frames_b.numel()
    assert child_media.num_frames.tolist() == [4]
    dp.save_checkpoint(tmp_path / "video")
    restored = NoOpDataPlaneClient()
    restored.load_checkpoint(tmp_path / "video")
    row = finalizer(restored).finalize_rollout("r0", receipt(root, child), reward=1.0)
    assert row.valid, row.rejection_reason
    assert row.media["num_frames"].as_tensor().tolist() == [2, 4]
    assert row.media["imgs_sizes"].as_tensor().tolist() == [[2, 2]] * 2 + [[4, 2]] * 4
    torch.testing.assert_close(
        row.media["pixel_values"].as_tensor(),
        torch.cat([packed(frames_a), packed(frames_b)]),
        rtol=0,
        atol=0,
    )


def test_mixed_image_video_capture_is_explicitly_unsupported():
    with pytest.raises(ValueError, match="image-only or video-only"):
        capture_processed_media(
            video_prompt(
                [18, 90, 18],
                [(Span(1, 2), torch.ones(2, 3, 2, 2))],
                [(Span(0, 1), torch.ones(3, 2, 2))],
            ),
            prev_len=0,
        )


@pytest.mark.parametrize("change", ["frames", "timestamps"])
def test_changed_retained_video_is_rejected(change):
    frames = torch.arange(48, dtype=torch.float32).reshape(4, 3, 2, 2)
    tokens = [90, 18, 91, 18]
    media = capture_processed_media(
        video_prompt(tokens, [(Span(0, 4), frames)]), prev_len=0, image_token_id=18
    )
    if change == "frames":
        frames = frames[:2]
    else:
        tokens[0] = 92
    with pytest.raises(ValueError, match="Retained media"):
        capture_processed_media(
            video_prompt(tokens + [31, 2, 50], [(Span(0, 4), frames)]),
            prev_len=6,
            retained=media.items,
            image_token_id=18,
        )


def test_video_placeholder_remap_preserves_all_timestamp_tokens():
    frames = torch.ones(4, 3, 2, 2)
    original = [10, 77, 90, 18, 91, 18, 31, 2]
    first = capture_processed_media(
        video_prompt(original, [(Span(2, 4), frames)]), prev_len=0, image_token_id=18
    )
    template_prefix = [10, 90, 18, 91, 18, 31, 2]
    template = template_prefix + [92, 18, 93, 18]
    splice = splice_prefix_tokens(
        tokenizer=SimpleNamespace(eos_token_id=2),
        model_prefix_token_ids=original,
        template_prefix_token_ids=template_prefix,
        template_token_ids=template,
        eos_token_id=2,
    )
    prompt = video_prompt(template, [(Span(1, 4), frames), (Span(7, 4), frames)])
    added = capture_processed_media(
        prompt,
        prev_len=len(original),
        retained=first.items,
        splice=splice,
        image_token_id=18,
    )
    assert [span.offset for span in prompt["mm_placeholders"]["video"]] == [2, 8]
    assert added.items[0].embedding_spans == ((9, 1), (11, 1))
    assert splice.token_ids == original + [92, 18, 93, 18]


@pytest.mark.parametrize(
    "column, reason",
    [
        (MEDIA_IMGS_FIELD, "invalid_media_columns:"),
        (MEDIA_IMGS_SIZES_FIELD, "invalid_media_columns:"),
        (MEDIA_NUM_FRAMES_FIELD, "invalid_media_columns:"),
        (MEDIA_PRESENT_FIELD, "missing_staging_row:"),
        (MEDIA_HAS_FRAMES_FIELD, "missing_staging_row:"),
    ],
)
def test_video_requires_every_committed_column(dp, column, reason):
    """A missing column in a media-enabled partition is an error, never
    evidence that media capture was off."""
    record, _ = stage(
        dp, video_prompt([90, 18, 91, 18], [(Span(0, 4), torch.ones(4, 3, 2, 2))])
    )
    del dp._partitions["staging"].rows[record.staging_key][column]
    row = finalizer(dp).finalize_rollout("r0", receipt(record), reward=1.0)
    assert not row.valid and row.rejection_reason.startswith(reason), (
        row.rejection_reason
    )


def test_prepacked_image_is_captured_as_is():
    """vLLM 0.35 hands over dynamic-resolution images already patch-packed."""
    from nemo_rl.data import captured_media

    chw = torch.arange(3 * 16 * 24, dtype=torch.float32).reshape(3, 16, 24)
    expected = pack_images(chw.unsqueeze(0), torch.tensor([[16, 24]]), patch_size=8)

    def tensors(pixels):
        return captured_media._processed_omni_tensors(
            {"pixel_values_flat": pixels, "imgs_sizes": [16, 24]},
            "image",
            patch_size=8,
        )

    from_packed, packed_sizes = tensors(expected[0])
    torch.testing.assert_close(from_packed, expected, rtol=0, atol=0)
    assert packed_sizes.tolist() == [[16, 24]]
    with pytest.raises(MediaCaptureRejected, match="patch layout"):
        tensors(expected[0][:-1])
    with pytest.raises(MediaCaptureRejected, match="patch-packed"):
        tensors(chw)


@pytest.mark.vllm
def test_real_vllm_packed_image_layout_matches_pack_images():
    """vLLM's own image packing must match pack_images element for element.

    Capture stores vLLM's packed pixels as-is, and the trainer reads them in
    pack_images' layout, so a reordered patch axis would scramble every image.
    """
    from vllm.transformers_utils.processors.nano_nemotron_vl import (
        DynamicResolutionImageTiler,
    )

    images = [
        torch.arange(3 * 16 * 24, dtype=torch.float32).reshape(3, 16, 24),
        torch.rand(3, 8, 32),
    ]
    # The processor packs each request's images with this static method.
    packed = DynamicResolutionImageTiler.stack(images, 8)
    expected = torch.cat(
        [
            pack_images(
                image.unsqueeze(0), torch.tensor([list(image.shape[-2:])]), patch_size=8
            )
            for image in images
        ],
        dim=1,
    )
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)


def test_native_video_rejects_inconsistent_frame_count():
    prompt = video_prompt([18, 18], [(Span(0, 2), torch.ones(4, 3, 2, 2))])
    prompt["mm_kwargs"]["video"][0].get_data()["video_num_patches"] = torch.tensor(2)
    with pytest.raises(ValueError, match="frame count"):
        capture_processed_media(prompt, prev_len=0, image_token_id=18)


@pytest.mark.vllm
@pytest.mark.parametrize("temporal_patch_size", [1, 2])
def test_real_vllm_video_replacement_round_trips(dp, temporal_patch_size):
    # Both dependency markers select the combined vLLM + Gym lane.
    pytest.importorskip("vllm")
    from transformers import BatchFeature
    from vllm.model_executor.models.nano_nemotron_vl import (
        NanoNemotronVLMultiModalProcessor,
    )
    from vllm.multimodal.inputs import MultiModalKwargsItems, PlaceholderRange
    from vllm.transformers_utils.processors.nano_nemotron_vl import (
        NanoNemotronVLProcessor,
    )

    class Tokenizer:
        def __call__(self, texts, **kwargs):
            return {"input_ids": [[100 + ord(c) for c in text] for text in texts]}

    replacement = NanoNemotronVLProcessor.get_video_repl(
        tokens_per_frame=[2] * (4 // temporal_patch_size),
        frames_indices=[0, 3, 6, 9],
        frame_duration_ms=100,
        tokenizer=Tokenizer(),
        img_start_token_ids=[16],
        img_end_token_ids=[17],
        img_context_token_ids=[18],
        video_temporal_patch_size=temporal_patch_size,
    )
    tokens = replacement.full
    frames = torch.arange(48, dtype=torch.float32).reshape(4, 3, 2, 2)
    processor = object.__new__(NanoNemotronVLMultiModalProcessor)
    # As vLLM 0.35's processor emits them: one pixel tensor per video.
    hf_inputs = BatchFeature(
        data={
            "pixel_values_flat_video": [frames],
            "video_frame_sizes": torch.tensor([[2, 2]]),
            "video_num_patches": torch.tensor([4]),
            "frames_indices": torch.tensor([[0, 3, 6, 9]]),
            "frame_duration_ms": torch.tensor([100]),
        }
    )
    prompt = {
        "prompt_token_ids": tokens,
        "mm_placeholders": {"video": [PlaceholderRange(offset=0, length=len(tokens))]},
        "mm_kwargs": MultiModalKwargsItems.from_hf_inputs(
            hf_inputs, processor._get_video_fields_config(hf_inputs)
        ),
    }
    record, descriptor = stage(dp, prompt)
    assert len(descriptor.items[0].embedding_spans) == 4 // temporal_patch_size
    row = finalizer(dp).finalize_rollout("r0", receipt(record), reward=1.0)
    assert row.valid, row.rejection_reason
    assert row.token_ids[:-2] == tokens
    assert row.media["num_frames"].as_tensor().tolist() == [4]
    torch.testing.assert_close(
        row.media["pixel_values"].as_tensor(), packed(frames), rtol=0, atol=0
    )


@pytest.mark.parametrize("bad_count", [2.5, True, 2**32 + 4])
def test_video_geometry_is_never_silently_cast(bad_count):
    prompt = video_prompt([18, 18], [(Span(0, 2), torch.ones(4, 3, 2, 2))])
    prompt["mm_kwargs"]["video"][0].get_data()["video_num_patches"] = bad_count
    with pytest.raises(ValueError, match="geometry"):
        capture_processed_media(prompt, prev_len=0, image_token_id=18)


def test_video_publication_with_text_and_rejected_siblings(dp):
    frames = torch.ones(2, 3, 2, 2)
    video, _ = stage(dp, video_prompt([18, 90, 18], [(Span(0, 3), frames)]))
    text, _ = stage(dp, engine_prompt([10]), rollout_id="text")
    result = finalizer(dp).finalize_group(
        "g0",
        ["r0", "text", "bad"],
        [receipt(video), receipt(text, rollout_id="text"), None],
        [1.0, 0.0, 0.0],
        mask_sample=[False] * 3,
        fallback_weight_version=3,
        prompt_idx=0,
        canonical_sample_ids=["g0_g0", "g0_g1", "g0_g2"],
    )
    assert result.valid_row_count == 2
    assert result.metrics["finalize/media_row_rate"] == 0.5
    fields = dict(dp.get_samples(result.meta.sample_ids, "train", result.meta.fields))
    reassemble_packed_multimodal(fields, result.meta.tags)
    for name in ("pixel_values", "imgs_sizes", "num_frames"):
        assert fields[name].logical_segment_counts_by_row() == [1, 0, 0]
    assert fields["num_frames"].as_tensor().tolist() == [2]
    assert dp.list_sample_ids("staging") == []


@pytest.fixture
def retained_call(dp):
    root, _ = stage(
        dp,
        engine_prompt([10, 18, 18, 11], [(Span(1, 2), torch.ones(3, 2, 3))]),
        routes=True,
    )
    client = RecordingClient(dp)
    source = TQTokenSource(client, staging_partition="staging", capture_media=True)
    worker = SimpleNamespace(
        _capture_media=True,
        _hash_captured_media=False,
        _capture_image_token_id=18,
        _capture_patch_size=1,
        _capture_media_family="omni",
        _capture_spatial_merge_size=None,
        _capture_cast_pixel_dtype=None,
        _staging_source=source,
        _chain_prefix=ChainPrefixCache(source),
    )
    prefix = [10, 18, 18, 11, 31, 2]
    admission = CaptureAdmission(
        capture_key="r0",
        model_call_id="c2",
        parent_call_id="c1",
        prev_len=len(prefix),
        mode="token_in",
        parent_chain_hash=root.chain_hash,
        required_prefix_token_ids=prefix,
    )
    prompt = engine_prompt(prefix + [50], [(Span(1, 2), torch.ones(3, 2, 3))])
    return worker, admission, prompt, client


@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize(
    "corruption", ["metadata", "missing", "digest", "length", "dtype"]
)
def test_worker_rejects_corrupt_media_metadata_before_capture(
    dp, retained_call, monkeypatch, inline, corruption
):
    worker, admission, prompt, client = retained_call
    if not inline:
        admission = admission.model_copy(update={"staging_chain": ["r0/c1"]})
    row = dp._partitions["staging"].rows["r0/c1"]
    if corruption == "metadata":
        metadata = json.loads(bytes(row[ROUTED_EXTRAS_METADATA_FIELD].tolist()))
        metadata[MEDIA_SPANS_FIELD][0]["placeholder_length"] += 1
        row[ROUTED_EXTRAS_METADATA_FIELD] = torch.tensor(
            list(json.dumps(metadata).encode()), dtype=torch.uint8
        )
    elif corruption == "missing":
        del row[MEDIA_METADATA_DIGEST_FIELD]
    elif corruption == "digest":
        row[MEDIA_METADATA_DIGEST_FIELD][0] ^= 1
    elif corruption == "length":
        row[MEDIA_METADATA_DIGEST_FIELD] = row[MEDIA_METADATA_DIGEST_FIELD][:-1]
    else:
        row[MEDIA_METADATA_DIGEST_FIELD] = row[MEDIA_METADATA_DIGEST_FIELD].float()
    capture = Mock(side_effect=AssertionError("corrupt metadata reached pixel capture"))
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_worker_async.capture_processed_media",
        capture,
    )
    with pytest.raises(MediaCaptureRejected, match="Invalid retained media metadata"):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker, prompt, admission=admission
        )
    capture.assert_not_called()
    assert all(
        not (set(read) & {*MEDIA_TENSOR_COLUMNS.values(), "routed_experts"})
        for read in client.gets
    )


def test_valid_media_metadata_checksum_needs_no_pixels_or_routes(retained_call):
    worker, admission, prompt, client = retained_call
    result = VllmAsyncGenerationWorkerImpl._capture_request_media(
        worker, prompt, admission=admission
    )
    assert result.items == () and result.tensors is None
    assert all(MEDIA_METADATA_DIGEST_FIELD in read for read in client.gets)
    assert all(
        not (set(read) & {*MEDIA_TENSOR_COLUMNS.values(), "routed_experts"})
        for read in client.gets
    )


def test_worker_rejects_media_when_capture_disabled(retained_call):
    worker, admission, prompt, _ = retained_call
    worker._capture_media = False
    with pytest.raises(MediaCaptureRejected, match="requires media capture setup"):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker, prompt, admission=admission
        )


def test_worker_bounds_cyclic_inline_chain_lookup(retained_call):
    worker, admission, prompt, _ = retained_call
    source = Mock()
    # The third lookup fails the test if the cycle guard ever stops working.
    source.fetch_for_finalization.side_effect = [
        [SimpleNamespace(snapshot=SimpleNamespace(parent_call_id="c0"))],
        [SimpleNamespace(snapshot=SimpleNamespace(parent_call_id="c1"))],
        AssertionError("unbounded parent traversal"),
    ]
    worker._staging_source = source
    with pytest.raises(MediaCaptureRejected, match="Cycle"):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker, prompt, admission=admission
        )
    assert source.fetch_for_finalization.call_count == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("capture_key", "other"),
        ("parent_call_id", "other"),
        ("prev_len", 1),
        ("chain_hash", "invalid"),
    ],
)
def test_worker_rejects_invalid_retained_call_chain(retained_call, field, value):
    worker, admission, prompt, _ = retained_call
    [call] = worker._staging_source.fetch_for_finalization(["r0/c1"])
    call = replace(call, snapshot=call.snapshot.model_copy(update={field: value}))
    worker._staging_source = SimpleNamespace(
        fetch_for_finalization=lambda *a, **k: [call]
    )
    admission = admission.model_copy(update={"staging_chain": ["r0/c1"]})
    with pytest.raises(MediaCaptureRejected, match="Invalid retained media call chain"):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker, prompt, admission=admission
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("parent_call_id", "other"),
        ("prev_len", 7),
        ("parent_chain_hash", "invalid"),
    ],
)
def test_worker_rejects_chain_that_disagrees_with_admission(
    retained_call, field, value
):
    worker, admission, prompt, _ = retained_call
    admission = admission.model_copy(update={"staging_chain": ["r0/c1"], field: value})
    with pytest.raises(MediaCaptureRejected, match="does not match capture admission"):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker, prompt, admission=admission
        )


def test_worker_rejects_missing_retained_media_spans(retained_call):
    worker, admission, prompt, _ = retained_call
    [call] = worker._staging_source.fetch_for_finalization(["r0/c1"])
    worker._staging_source = SimpleNamespace(
        fetch_for_finalization=lambda *a, **k: [replace(call, extras={})]
    )
    with pytest.raises(MediaCaptureRejected, match="media spans are missing"):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker, prompt, admission=admission
        )


@pytest.fixture
def real_image_processor():
    """Real vLLM processor/cache with tiny local config; no model weights needed."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PretrainedConfig, PreTrainedTokenizerFast
    from vllm.config import MultiModalConfig
    from vllm.model_executor.models.nano_nemotron_vl import (
        NanoNemotronVLDummyInputsBuilder,
        NanoNemotronVLMultiModalProcessor,
        NanoNemotronVLProcessingInfo,
    )
    from vllm.multimodal.cache import MultiModalProcessorOnlyCache
    from vllm.multimodal.processing import InputProcessingContext

    backend = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "t": 1, "<img>": 16, "</img>": 17, "<image>": 18},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=["<img>", "</img>", "<image>"],
    )
    hf_config = PretrainedConfig(
        force_image_size=128,
        patch_size=8,
        downsample_ratio=0.5,
        use_thumbnail=False,
        norm_mean=[0.5] * 3,
        norm_std=[0.5] * 3,
        vision_config=SimpleNamespace(
            args={"min_num_patches": 4, "max_num_patches": 0}
        ),
        dtype=torch.float32,
    )

    def make(max_model_len, cached):
        mm_kwargs = {"limit_per_prompt": {"image": 2}, "mm_processor_cache_gb": 0.01}
        if "mm_device_do_normalize" in inspect.signature(MultiModalConfig).parameters:
            # vLLM >= 0.29 defaults to normalizing on the device and injects
            # do_normalize/do_rescale into every processor constructor; the
            # Omni processor does not take them, and real engines turn this
            # off for it. This bare config never goes through that logic.
            mm_kwargs["mm_device_do_normalize"] = False
        mm_config = MultiModalConfig(**mm_kwargs)
        config = SimpleNamespace(
            model="local-nano-nemotron-processor",
            hf_config=hf_config,
            dtype=torch.float32,
            max_model_len=max_model_len,
            encoder_config=None,
            multimodal_config=mm_config,
            get_multimodal_config=lambda: mm_config,
        )
        info = NanoNemotronVLProcessingInfo(InputProcessingContext(config, tokenizer))
        # vLLM takes the processor cache per call, not at construction.
        processor = NanoNemotronVLMultiModalProcessor(
            info, NanoNemotronVLDummyInputsBuilder(info)
        )
        return processor, MultiModalProcessorOnlyCache(config) if cached else None

    return make


@pytest.mark.vllm
@pytest.mark.parametrize("budget", ["ample", "tight"])
@pytest.mark.parametrize("continuation", ["text", "image"])
@pytest.mark.parametrize("cache_state", ["disabled", "warm", "restart"])
def test_real_vllm_retained_image_budget_and_cache(
    real_image_processor, budget, continuation, cache_state
):
    import numpy as np
    from PIL import Image

    # Nonuniform pixels catch unexpected changes even when geometry is stable.
    a = Image.fromarray(np.arange(128 * 128 * 3, dtype=np.uint8).reshape(128, 128, 3))
    b = Image.fromarray(np.full((128, 128, 3), 47, dtype=np.uint8))
    max_len = 256 if budget == "ample" else 80
    cached = cache_state != "disabled"
    processor, cache = real_image_processor(max_len, cached)
    first = processor(
        "<image>", processor.info.parse_mm_data({"image": [a]}), cache=cache
    )
    retained = capture_processed_media(first, prev_len=0, patch_size=8)
    if cache_state == "restart":
        processor, cache = real_image_processor(max_len, cached)
    images = [a, b] if continuation == "image" else [a]
    text = "<image>" * len(images) + " t" * 32
    second = processor(
        text, processor.info.parse_mm_data({"image": images}), cache=cache
    )
    first_pixels = first["mm_kwargs"]["image"][0].get_data()["pixel_values_flat"]
    second_pixels = second["mm_kwargs"]["image"][0].get_data()["pixel_values_flat"]

    # vLLM (>= 0.29) runs the HF processor on dummy text, so the request's own
    # text never changes image geometry; only the images of one request share
    # the token budget. A warm processor-only cache reuses A as staged.
    changed = budget == "tight" and continuation == "image" and cache_state != "warm"
    if changed:
        assert first_pixels.shape != second_pixels.shape
        with pytest.raises(MediaCaptureRejected) as error:
            capture_processed_media(
                second,
                prev_len=len(first["prompt_token_ids"]),
                retained=retained.items,
                patch_size=8,
            )
        assert error.value.code == "retained_media_changed"
    else:
        torch.testing.assert_close(first_pixels, second_pixels, rtol=0, atol=0)
        captured = capture_processed_media(
            second,
            prev_len=len(first["prompt_token_ids"]),
            retained=retained.items,
            patch_size=8,
        )
        assert len(captured.items) == (continuation == "image")


@pytest.mark.asyncio
async def test_retained_media_rejection_precedes_inference_and_survives_gym(
    retained_call, monkeypatch
):
    from unittest.mock import AsyncMock, MagicMock

    from aiohttp import ClientResponseError
    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient
    from nemo_gym.server_utils import SimpleServer

    from nemo_rl.environments.nemo_gym import GymTransportError, _typed_gym_failure
    from tests.unit.models.generation.test_vllm_chat_template_wiring import (
        _BUILT,
        _FakeApp,
        _install_fake_vllm,
        _OnlineRenderer,
    )

    state, admission, prompt, _ = retained_call
    # Keep the tokens identical and change only the retained image geometry.
    changed = engine_prompt(
        prompt["prompt_token_ids"], [(Span(1, 2), torch.ones(3, 3, 2))]
    )
    _install_fake_vllm(monkeypatch)
    worker = object.__new__(VllmAsyncGenerationWorkerImpl)
    worker._init_token_capture_state()
    worker.__dict__.update(state.__dict__)
    worker.cfg = dict(
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        val_temperature=0.0,
        val_top_p=1.0,
        val_top_k=None,
        vllm_cfg={},
    )
    worker.token_capture = MagicMock(adapter=VLLMCaptureAdapter())
    worker._http_engine_client = MagicMock()
    worker.llm_async_engine_args = MagicMock()
    worker.llm_async_engine_args.create_model_config.return_value = SimpleNamespace(
        served_model_name="test",
        model="test",
        try_get_generation_config=lambda: {},
    )
    app = _FakeApp()
    worker._setup_vllm_openai_api_server(app)
    renderer = _BUILT["renderer"][0]
    renderer.renderer = SimpleNamespace(
        tokenizer=SimpleNamespace(decode=str, eos_token_id=2)
    )
    renderer.model_config = SimpleNamespace(max_model_len=4096)
    inference = AsyncMock()

    async def create_chat_completion(request, raw_request):
        await renderer.preprocess_chat(request, [], None, "string", {})
        await inference()

    _BUILT["chat"][0].create_chat_completion = create_chat_completion
    handler = dict(app.routes)["/v1/chat/completions"]

    def chat_request(ng_capture, **fields):
        """A chat request with the sampling settings the server accepts."""
        request = SimpleNamespace(
            top_k=-1,
            min_p=None,
            repetition_penalty=None,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            logit_bias=None,
            top_p=1.0,
            temperature=1.0,
            ng_capture=ng_capture,
            required_prefix_token_ids=None,
            **fields,
        )
        request.model_copy = lambda **kwargs: request
        return request

    request = chat_request(admission.model_dump())
    # The corresponding template prefix has no suffix user text.
    calls = 0

    async def preprocess(self, **kwargs):
        nonlocal calls
        assert kwargs["skip_mm_cache"] is True
        calls += 1
        return [], [
            changed
            if calls == 1
            else engine_prompt(admission.required_prefix_token_ids)
        ]

    monkeypatch.setattr(_OnlineRenderer, "preprocess_chat", preprocess, raising=False)
    response = await handler(request, MagicMock())
    assert response.status_code == 400
    assert json.loads(response.body)["error"]["code"] == "retained_media_changed"
    inference.assert_not_awaited()
    worker.token_capture.begin_call.assert_not_called()
    worker.token_capture.complete_call_from_response.assert_not_called()
    assert len(worker._capture_registry) == 0

    # Exercise Gym's actual middleware, which wraps upstream 400s as 500s.
    upstream = ClientResponseError(
        request_info=SimpleNamespace(real_url="http://worker/v1/chat/completions"),
        history=(),
        status=400,
        message="Bad Request",
    )
    upstream.response_content = response.body.decode()
    gym_app = FastAPI()
    server = SimpleNamespace(get_session_middleware_key=lambda: "test-gym")
    SimpleServer.setup_exception_middleware(server, gym_app)

    @gym_app.get("/run")
    async def run():
        raise upstream

    async with AsyncClient(
        transport=ASGITransport(app=gym_app), base_url="http://gym"
    ) as client:
        gym_response = await client.get("/run")
    assert gym_response.status_code == 500
    assert "retained_media_changed" in gym_response.text
    failure = _typed_gym_failure(
        ClientResponseError(
            request_info=SimpleNamespace(real_url="http://gym/run"),
            history=(),
            status=gym_response.status_code,
            message=gym_response.text,
        )
    )
    assert isinstance(failure, GymTransportError)
    assert "retained_media_changed" in str(failure)

    # A restored call reprocesses its image and checks it against the digests
    # its cut saved, before begin_call and inference: other pixels now are
    # rejected instead of resuming a prefix sampled on the old ones.
    worker.token_capture.reset_mock()
    inference.reset_mock()
    worker._hash_captured_media = True
    cut_tokens = [10, 18, 18, 11]
    staged_pixels = torch.ones(3, 2, 3)
    staged = capture_processed_media(
        engine_prompt(cut_tokens, [(Span(1, 2), staged_pixels)]), prev_len=0
    )
    cut = SimpleNamespace(
        token_ids_delta=[*cut_tokens, 31],
        token_mask_delta=[0.0] * len(cut_tokens) + [1.0],
        prev_len=0,
        extras={
            MEDIA_SPANS_FIELD: [item.to_dict() for item in staged.items],
            MEDIA_TENSOR_DIGESTS_FIELD: media_tensor_digests(staged.tensors),
        },
    )
    restored_capture = {
        **CaptureAdmission(
            capture_key="r1", model_call_id="c9", prev_len=0, mode="text"
        ).model_dump(),
        "generation_cut": {
            "source_capture_key": "r1",
            "source_model_call_id": "c9",
            "staging_keys": ["active/checkpoint-1/r1/c9/0"],
            "prefix_token_count": 1,
            "prefix_digest": "0" * 64,
            "effective_output_limit": 8,
        },
    }
    restored_request = chat_request(
        restored_capture, max_tokens=8, max_completion_tokens=None, min_tokens=None
    )

    # resolve_restore's verified prefix.
    async def resolve_restore(admission, prefix_token_ids):
        return admission, _ResolvedGenerationCut(snapshot=cut)

    monkeypatch.setattr(worker._prefix_recovery, "resolve_restore", resolve_restore)
    monkeypatch.setattr(
        renderer, "model_config", SimpleNamespace(max_model_len=64), raising=False
    )
    renders = 0

    async def reprocess_other_pixels(self, **kwargs):
        nonlocal renders
        renders += 1
        # The request's own render, then its template prefix (none: no turn
        # precedes the call).
        if renders == 1:
            return [], [engine_prompt(cut_tokens, [(Span(1, 2), staged_pixels + 1)])]
        return [], [engine_prompt([])]

    monkeypatch.setattr(
        _OnlineRenderer, "preprocess_chat", reprocess_other_pixels, raising=False
    )
    response = await handler(restored_request, MagicMock())
    assert response.status_code == 400
    error = json.loads(response.body)["error"]
    assert error["code"] == "retained_media_changed"
    assert "changed tensors: ['imgs']" in error["message"]
    inference.assert_not_awaited()
    worker.token_capture.begin_call.assert_not_called()

    # A recovery request whose original URL/path/blob has disappeared fails
    # while vLLM renders its engine-native prompt: before any TQ read and
    # before begin_call. Prefix rows hold only tensor digests, so there are no
    # staged pixels it could resume from instead.
    worker.token_capture.reset_mock()
    inference.reset_mock()
    worker._staging_source = MagicMock(spec=TQTokenSource)
    worker._chain_prefix = MagicMock(spec=ChainPrefixCache)
    recovery_capture = {
        **admission.model_dump(),
        "generation_cut": {
            "source_capture_key": admission.capture_key,
            "source_model_call_id": admission.model_call_id,
            "staging_keys": ["active/checkpoint-1/r0/c2/0"],
            "prefix_token_count": 1,
            "prefix_digest": "0" * 64,
            "effective_output_limit": 8,
        },
    }
    missing_request = chat_request(recovery_capture)

    async def missing_media(self, **kwargs):
        raise FileNotFoundError("original media disappeared")

    monkeypatch.setattr(
        _OnlineRenderer, "preprocess_chat", missing_media, raising=False
    )
    with pytest.raises(FileNotFoundError, match="original media disappeared"):
        await handler(missing_request, MagicMock())
    assert worker._capture_admission(missing_request).generation_cut is not None
    assert worker._staging_source.method_calls == []
    assert worker._chain_prefix.method_calls == []
    inference.assert_not_awaited()
    worker.token_capture.begin_call.assert_not_called()
    worker.token_capture.complete_call_from_response.assert_not_called()
    assert len(worker._capture_registry) == 0


@pytest.mark.parametrize("routes", [False, True])
def test_rl_owned_multimodal_rows_reuse_foundation_media_and_cleanup(dp, routes):
    from nemo_rl.experience.rollout_reassembler import (
        ActionOutputFlags,
        RolloutSelection,
    )

    a = torch.ones(3, 2, 3)
    b = torch.ones(3, 3, 2) * 2
    first, first_media = stage(
        dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), a)]), routes=routes
    )
    # Continuing call reuses A and stores only newly introduced B.
    second, _ = stage(
        dp,
        engine_prompt(
            [10, 18, 18, 11, 31, 2, 12, 18, 18], [(Span(1, 2), a), (Span(7, 2), b)]
        ),
        parent=first,
        retained=first_media.items,
        call_id="c2",
        routes=routes,
    )
    # A policy rewrite retains A, whose newly processed geometry is now different.
    rewritten, _ = stage(
        dp,
        engine_prompt([10, 18, 18, 18], [(Span(1, 3), torch.ones(3, 4, 2))]),
        call_id="c3",
        routes=routes,
        # A generated image-token vocabulary id is prose, not another anchor.
        generation_token_ids=(18, 2),
    )
    selection = RolloutSelection(
        tuple(record.response_id for record in (first, second, rewritten)),
        (ActionOutputFlags(False, False),) * 3,
    )
    result = finalizer(dp, router_replay_enabled=routes).finalize_group(
        "g",
        ["r0"],
        [receipt(first, second, rewritten)],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=3,
        prompt_idx=0,
        canonical_sample_ids=["g_g0"],
        logical_selections=[selection],
    )
    assert result.valid_row_count == 2 and result.meta.sample_ids == [
        "g_g0_s0",
        "g_g0_s1",
    ]
    fields = dict(dp.get_samples(result.meta.sample_ids, "train", result.meta.fields))
    reassemble_packed_multimodal(fields, result.meta.tags)
    assert fields["pixel_values"].logical_segment_counts_by_row() == [1, 1]
    assert fields["sample_mask"].tolist() == [1.0, 1.0]
    media_mask = fields["media_token_validity_mask"]
    assert media_mask[0].nonzero().flatten().tolist() == [1, 2, 7, 8]
    assert media_mask[1].nonzero().flatten().tolist() == [1, 2, 3]
    assert not media_mask[1, 4]  # generated token id 18 stays ordinary text
    # The train pump now pads the assembled step, borrowing its last real row.
    padded, pads = asyncio.run(
        pad_forest_step_rows(dp, DataPlaneCheckpointBarrier(), result.meta, 4)
    )
    assert padded.size == 4 and pads is not None
    for pad_id in pads.sample_ids:
        copied = dp.get_samples(
            [pad_id], "train", ["sample_mask", "media_token_validity_mask"]
        )
        assert copied["sample_mask"].item() == 0
        torch.testing.assert_close(
            copied["media_token_validity_mask"][0], media_mask[1]
        )
    assert (
        fields["token_mask"][0].tolist()
        == [0.0] * 4 + [1.0] * 2 + [0.0] * 3 + [1.0] * 2
    )
    assert fields["token_mask"][1].tolist() == [0.0] * 4 + [1.0] * 2
    assert fields["imgs_sizes"].as_tensor().tolist()[:3] == [
        [2, 3],
        [3, 2],
        [4, 2],
    ]
    pixels = fields["pixel_values"].as_tensor()
    torch.testing.assert_close(pixels[:6], packed(a), rtol=0, atol=0)
    torch.testing.assert_close(pixels[6:12], packed(b), rtol=0, atol=0)
    if routes:
        assert "routed_experts" in fields
    assert dp.list_sample_ids("staging") == []


@pytest.mark.parametrize("routes", [False, True])
def test_shared_image_ancestry_keeps_pixels_and_routes_but_owns_loss_once(dp, routes):
    from nemo_rl.experience.rollout_reassembler import (
        ActionOutputFlags,
        RolloutSelection,
    )

    image_a = torch.ones(3, 2, 3)
    image_b = torch.ones(3, 3, 2) * 2
    root, media = stage(
        dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), image_a)]), routes=routes
    )
    left, _ = stage(
        dp,
        engine_prompt(
            [10, 18, 18, 11, 31, 2, 12, 18, 18],
            [(Span(1, 2), image_a), (Span(7, 2), image_b)],
        ),
        parent=root,
        retained=media.items,
        call_id="left",
        routes=routes,
    )
    right, _ = stage(
        dp,
        engine_prompt([10, 18, 18, 11, 31, 2, 13], [(Span(1, 2), image_a)]),
        parent=root,
        retained=media.items,
        call_id="right",
        routes=routes,
    )
    assembler = finalizer(dp, router_replay_enabled=routes)
    reference = [
        assembler.finalize_rollout(
            "r0", receipt(root, leaf), reward=1.0, forest_training=True
        )
        for leaf in (left, right)
    ]
    result = assembler.finalize_group(
        "g",
        ["r0"],
        [receipt(root, left, right)],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=3,
        prompt_idx=0,
        canonical_sample_ids=["g_g0"],
        logical_selections=[
            RolloutSelection(
                tuple(record.response_id for record in (root, left, right)),
                (ActionOutputFlags(False, False),) * 3,
            )
        ],
    )
    assert result.valid_row_count == 2
    fields = dict(dp.get_samples(result.meta.sample_ids, "train", result.meta.fields))
    for index, expected in enumerate(reference):
        assert fields["input_ids"][index].tolist() == expected.token_ids
        torch.testing.assert_close(
            fields["generation_logprobs"][index], torch.tensor(expected.logprobs)
        )
        if routes:
            torch.testing.assert_close(
                fields["routed_experts"][index], expected.routed_experts
            )
    assert (
        fields["token_mask"][0].tolist()
        == [0.0] * 4 + [1.0] * 2 + [0.0] * 3 + [1.0] * 2
    )
    assert fields["token_mask"][1].tolist() == [0.0] * 7 + [1.0] * 2
    assert sum(tag["num_assistant_messages"] for tag in result.meta.tags) == 3
    reassemble_packed_multimodal(fields, result.meta.tags)
    assert fields["imgs_sizes"].as_tensor().tolist() == [[2, 3], [3, 2], [2, 3]]
    torch.testing.assert_close(
        fields["pixel_values"].as_tensor(),
        torch.cat([packed(image_a), packed(image_b), packed(image_a)]),
        rtol=0,
        atol=0,
    )
    assert dp.list_sample_ids("staging") == []


def test_non_gym_adapter_selects_calls_without_defining_segments(dp):
    """An independent harness exposes actions/reward, not Gym CC result types.

    Shared capture wire records still come from the foundation staging package.
    This exercises the adapter/finalizer contract, not another HTTP integration.
    """
    from nemo_rl.experience.rollout_reassembler import (
        ActionOutputFlags,
        RolloutSelection,
    )

    first, _ = stage(dp, engine_prompt([10, 11]), call_id="first")
    discarded, _ = stage(dp, engine_prompt([12, 13]), call_id="discarded")
    compacted, _ = stage(dp, engine_prompt([14]), call_id="compacted")
    # A toy harness's native result; the RL adapter translates only selection.
    episode = {"actions": [first.response_id, compacted.response_id], "score": 0.75}
    selection = RolloutSelection(
        tuple(episode["actions"]), (ActionOutputFlags(False, False),) * 2
    )
    result = finalizer(dp).finalize_group(
        "g",
        ["r0"],
        [receipt(first, discarded, compacted)],
        [episode["score"]],
        mask_sample=[False],
        fallback_weight_version=3,
        prompt_idx=0,
        canonical_sample_ids=["g_g0"],
        logical_selections=[selection],
    )
    assert result.valid_row_count == 2
    assert result.meta.sample_ids == ["g_g0_s0", "g_g0_s1"]
    fields = dp.get_samples(result.meta.sample_ids, "train", result.meta.fields)
    assert fields["input_ids"][0].tolist() == [10, 11, 31, 2]
    assert fields["input_ids"][1].tolist() == [14, 31, 2]
    assert fields["token_mask"][0].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert fields["token_mask"][1].tolist() == [0.0, 1.0, 1.0]
    assert dp.list_sample_ids("staging") == []


@pytest.mark.parametrize("routes", [False, True])
@pytest.mark.parametrize("damage", ["geometry", "presence", "extras"])
def test_forest_authenticates_media_layout_even_without_route_replay(
    dp, routes, damage
):
    from nemo_rl.data_plane.tq_token_sink import ROUTED_EXTRAS_METADATA_FIELD

    root, _ = stage(
        dp,
        engine_prompt([10, 18, 18, 11], [(Span(1, 2), torch.ones(3, 2, 3))]),
        routes=routes,
    )
    stored = dp._partitions["staging"].rows[root.staging_key]
    if damage == "geometry":
        stored[MEDIA_IMGS_SIZES_FIELD] = torch.tensor([[3, 2]], dtype=torch.int32)
    elif damage == "presence":
        stored[MEDIA_PRESENT_FIELD] = torch.tensor(False)
    else:
        stored[ROUTED_EXTRAS_METADATA_FIELD] = torch.tensor(
            list(b"{}"), dtype=torch.uint8
        )
    # Routes may be captured even when learner replay is disabled.
    row = finalizer(dp).finalize_rollout(
        "r0", receipt(root), reward=1, forest_training=True
    )
    assert not row.valid, damage
    assert row.rejection_reason.startswith(
        ("invalid_media_evidence:", "invalid_media_columns:", "invalid_staging_row:")
    )
    assert row.media is None
    assert dp.list_sample_ids("staging") == [root.staging_key]


@pytest.mark.parametrize(
    "damage", ["missing", "output_span", "overlap", "token", "frames"]
)
def test_forest_rejects_invalid_committed_media_occurrences(dp, monkeypatch, damage):
    extract = VLLMCaptureAdapter.extract_extras

    def corrupt(self, payload):
        extras = extract(self, payload)
        item = extras[MEDIA_SPANS_FIELD][0]
        if damage == "missing":
            del extras[MEDIA_SPANS_FIELD]
        elif damage == "output_span":
            item["placeholder_offset"] = 4
            item["embedding_spans"] = [[4, 2]]
        elif damage == "overlap":
            extras[MEDIA_SPANS_FIELD].append(dict(item))
        elif damage == "token":
            item["token_id"] = 19
        else:
            item["modality"] = "video"
        return extras

    monkeypatch.setattr(VLLMCaptureAdapter, "extract_extras", corrupt)
    root, _ = stage(
        dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), torch.ones(3, 2, 3))])
    )
    row = finalizer(dp).finalize_rollout(
        "r0", receipt(root), reward=1, forest_training=True
    )
    assert not row.valid
    assert row.rejection_reason.startswith("invalid_media_evidence:")


@pytest.mark.parametrize("reseal_metadata", [False, True])
def test_worker_rejects_uncommitted_retained_offsets_before_splice(dp, reseal_metadata):
    import hashlib

    from nemo_rl.data_plane.tq_token_sink import ROUTED_EXTRAS_METADATA_FIELD

    root, _ = stage(
        dp, engine_prompt([10, 18, 18, 11], [(Span(1, 2), torch.ones(3, 2, 3))])
    )
    stored = dp._partitions["staging"].rows[root.staging_key]
    stored[ROUTED_EXTRAS_METADATA_FIELD] = torch.tensor(list(b"{}"), dtype=torch.uint8)
    if reseal_metadata:
        # Pass the transport checksum to exercise the independent capture
        # commitment; otherwise verify that the earlier checksum guard rejects.
        stored[MEDIA_METADATA_DIGEST_FIELD] = torch.tensor(
            list(hashlib.sha256(b"{}").digest()), dtype=torch.uint8
        )
    worker = SimpleNamespace(
        _capture_media=True,
        _capture_image_token_id=18,
        _capture_patch_size=1,
        _capture_media_family="omni",
        _capture_spatial_merge_size=None,
        _capture_cast_pixel_dtype=None,
        _staging_source=TQTokenSource(
            dp, staging_partition="staging", capture_media=True
        ),
    )
    admission = CaptureAdmission(
        capture_key="r0",
        model_call_id="c2",
        mode="token_in",
        parent_call_id=root.model_call_id,
        prev_len=root.cum_len,
        parent_chain_hash=root.chain_hash,
        staging_chain=[root.staging_key],
    )
    expected = "extras commitment" if reseal_metadata else "metadata checksum mismatch"
    with pytest.raises(ValueError, match=expected):
        VllmAsyncGenerationWorkerImpl._capture_request_media(
            worker,
            engine_prompt(
                [10, 18, 18, 11, 31, 2, 50], [(Span(1, 2), torch.ones(3, 2, 3))]
            ),
            admission=admission,
            verify_retained_media=True,
        )


@pytest.mark.parametrize("damage", ["geometry", "presence", "extras"])
def test_bad_media_masks_all_segments_of_owner_and_keeps_healthy_sibling(dp, damage):
    from nemo_rl.data_plane.tq_token_sink import ROUTED_EXTRAS_METADATA_FIELD
    from nemo_rl.experience.rollout_reassembler import (
        ActionOutputFlags,
        RolloutSelection,
    )

    def root(scope, call_id):
        return stage(
            dp,
            engine_prompt([10, 18, 18, 11], [(Span(1, 2), torch.ones(3, 2, 3))]),
            rollout_id=scope,
            call_id=call_id,
        )[0]

    first, rewritten, healthy = (
        root("r0", "c1"),
        root("r0", "c2"),
        root("r1", "healthy"),
    )
    stored = dp._partitions["staging"].rows[rewritten.staging_key]
    if damage == "geometry":
        stored[MEDIA_IMGS_SIZES_FIELD] = torch.tensor([[3, 2]], dtype=torch.int32)
    elif damage == "presence":
        stored[MEDIA_PRESENT_FIELD] = torch.tensor(False)
    else:
        stored[ROUTED_EXTRAS_METADATA_FIELD] = torch.tensor(
            list(b"{}"), dtype=torch.uint8
        )
    result = finalizer(dp).finalize_group(
        "g",
        ["r0", "r1"],
        [receipt(first, rewritten), receipt(healthy, rollout_id="r1")],
        [1.0, 2.0],
        mask_sample=[False, False],
        fallback_weight_version=3,
        prompt_idx=0,
        canonical_sample_ids=["g_g0", "g_g1"],
        logical_selections=[
            RolloutSelection(
                tuple(record.response_id for record in records),
                (ActionOutputFlags(False, False),) * len(records),
            )
            for records in ((first, rewritten), (healthy,))
        ],
    )
    assert result.valid_row_count == 1
    assert result.meta.sample_ids == ["g_g0_s0", "g_g0_s1", "g_g1_s0"]
    fields = dp.get_samples(result.meta.sample_ids, "train", result.meta.fields)
    assert fields["sample_mask"].tolist() == [0, 0, 1]
    # Failed rows borrow the healthy input; the encoder still needs its image anchors.
    assert [
        row.nonzero().flatten().tolist()
        for row in fields["media_token_validity_mask"].unbind()
    ] == [[1, 2], [1, 2], [1, 2]]
    assert [int(mask.sum()) for mask in fields["token_mask"].unbind()] == [0, 0, 2]
    assert result.canonical_output_tokens == 2
    assert not dp.list_sample_ids("staging")


def test_forest_rejects_shape_valid_video_frame_partition_change(dp):
    root, _ = stage(
        dp,
        video_prompt(
            [18, 18, 18, 18],
            [
                (Span(0, 4), torch.ones(4, 3, 2, 2)),
            ],
        ),
    )
    stored = dp._partitions["staging"].rows[root.staging_key]
    stored[MEDIA_NUM_FRAMES_FIELD] = torch.tensor([2, 2], dtype=torch.int32)
    row = finalizer(dp).finalize_rollout(
        "r0", receipt(root), reward=1, forest_training=True
    )
    assert not row.valid
    assert "frame counts disagree" in row.rejection_reason


def test_media_column_spec_feature_dim_matches_pack_images_width() -> None:
    """One packed patch row is ``3*P*P`` wide, the width ``pack_images`` emits."""
    spec = MediaColumnSpec(pixel_dtype=torch.bfloat16, patch_size=2)
    pixels = torch.zeros(3, 4, 4)
    packed = pack_images(pixels.unsqueeze(0), torch.tensor([[4, 4]]), patch_size=2)
    assert spec.pixel_feature_dim == packed.shape[-1] == 12


@pytest.mark.parametrize(
    ("pixel_dtype", "patch_size", "error"),
    [
        ("bfloat16", 2, TypeError),
        (torch.bfloat16, 0, ValueError),
        (torch.bfloat16, 2.0, ValueError),
    ],
)
def test_media_column_spec_rejects_malformed_geometry(
    pixel_dtype, patch_size, error
) -> None:
    with pytest.raises(error):
        MediaColumnSpec(pixel_dtype=pixel_dtype, patch_size=patch_size)


def test_text_only_forest_keeps_pinned_media_columns(dp):
    from nemo_rl.experience.rollout_reassembler import (
        ActionOutputFlags,
        RolloutSelection,
    )

    # An image token ID generated as text must not become a media position.
    record, _ = stage(dp, engine_prompt([10, 11], []), generation_token_ids=(18, 2))
    result = finalizer(dp).finalize_group(
        "g",
        ["r0"],
        [receipt(record)],
        [1.0],
        mask_sample=[False],
        fallback_weight_version=3,
        prompt_idx=0,
        canonical_sample_ids=["g_g0"],
        logical_selections=[
            RolloutSelection((record.response_id,), (ActionOutputFlags(False, False),))
        ],
    )
    assert result.valid_row_count == 1
    assert result.meta.sample_ids == ["g_g0_s0"]
    fields = dict(dp.get_samples(result.meta.sample_ids, "train", result.meta.fields))
    mask = fields["media_token_validity_mask"]
    assert mask.shape == fields["input_ids"].shape
    assert mask.dtype == torch.bool
    assert not mask.any()
    # The in-memory plane stacks equal-length empty wire rows into a rectangle.
    # The shape tags still preserve every row's zero-patch geometry for TQ.
    for field, shape in (
        ("pixel_values", [0, 3]),
        ("imgs_sizes", [0, 2]),
        ("num_frames", [0]),
    ):
        assert fields[field].shape == (1, 0)
        assert all(
            tag[row_shapes_key(field)]["shapes"] == [shape] for tag in result.meta.tags
        )
    assert fields["pixel_values"].dtype == torch.float32
    assert fields["sample_mask"].tolist() == [1.0]
    assert dp.list_sample_ids("staging") == []
