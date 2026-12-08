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
"""TransferQueue implementations of NeMo-Gym's token staging protocols.

``TQStagingStore`` is NeMo RL's single keyed-row transport for token custody.
Both vLLM and MInf write canonical Gym call deltas through ``TQTokenSink``.
This module is the only hot-path file that knows tokens live in TQ; Gym sees
opaque staging keys.

Each staged row carries three jagged columns (``token_ids_delta``,
``token_mask_delta``, ``generation_logprobs_delta``), the complete receipt
identity/lineage metadata, and all digest inputs so it round-trips to a
normally validated ``StagedCallBaseSnapshot``. On media-enabled partitions the
same ``put`` also carries the processed media the engine ran on (see
``MEDIA_STAGING_FIELDS``), so ``staged`` coordinates acknowledge tokens and
pixels together. Masks/logprobs are float32 on
the wire, matching ``compute_staging_digest``'s float32-bit-pattern scheme, so
digest recomputation over fetched values is byte-exact. Route payloads never
ride inside snapshots: the source returns them as separate ``RouteFragment``
values keyed by staging key, digest-verified by the plan executor at point of
use. With ``policy.generation.top_logprobs`` the worker adds two more jagged
columns to the same staging put through the opaque attachment mapping: the
sampler's top-k ids and log-probs of the call's generated tokens. They are not
digest-covered; the finalizer checks their shape against the generated length.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import ray
import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    # Deferred: nemo_gym is an optional extra absent in non-gym runs; runtime
    # uses import locally so this module (and the finalizer actor importing
    # it) stays importable without it.
    from nemo_gym.token_id_capture.staging.records import (
        StagedCallBaseSnapshot,
        StagedCallRecord,
        StageResult,
    )

from nemo_rl.data_plane.codec import stack_or_nest
from nemo_rl.data_plane.generation_cut_rows import (
    GenerationCutRow,
    StagedGenerationCut,
    stage_generation_cut_rows,
)
from nemo_rl.data_plane.prefix_writer_actor import PrefixWriterPool
from nemo_rl.data_plane.schema import (
    CAPTURE_CODE_TO_MODE,
    CAPTURE_MODE_TO_CODE,
    GENERATION_CUT_STAGING_PREFIX,
    PER_TOKEN_STAGING_FIELDS,
    ROUTE_ENCODING_ENVELOPE,
    ROUTE_ENCODING_LIST,
    ROUTE_ENCODING_NONE,
    ROUTE_ENCODING_TENSOR,
    ROUTED_EXPERTS_ENCODING_FIELD,
    ROUTED_EXPERTS_FIELD,
    ROUTED_EXTRAS_METADATA_FIELD,
    ROUTED_LEN_FIELD,
    SAMPLER_TOPK_FIELDS,
    SAMPLER_TOPK_LOGPROBS_FIELD,
    SAMPLER_TOPK_TOKEN_IDS_FIELD,
)
from nemo_rl.experience.route_assembly import RouteFragment, boundary_route_rows

# These names come from nemo_gym.token_id_capture.staging.records.StagedCallRecord,
# transformed by stage() below. Adding a field means editing both this list and
# stage(); a mismatch is caught by test_tq_sink_source_passes_conformance's
# round-trip equality check -- but only for required StagedCallRecord fields. An
# optional field Gym adds that this sink never stages will default identically
# on both sides and pass that check silently.
# Media the engine's vision encoder consumed, staged in the *same* put as the
# token columns (``TQTokenSink.stage`` with attachments). Every row of a
# media-enabled staging partition carries two bool flags, a metadata checksum,
# and three tensor columns. Tensors keep their native shape and dtype on the
# wire (TQ adds its row dimension): ``media_imgs`` is ``[total_patches, 3*P*P]``
# per row in the engine's float dtype, ``media_imgs_sizes`` ``[N, 2]`` int32,
# ``media_num_frames`` ``[N_videos]`` int32. Rows without media (text calls,
# continuations with no new media) and stills without frame counts write a
# one-element sentinel in that column's own dtype (see ``_media_sentinels``);
# ``media_present`` /
# ``media_has_frames`` say which columns carry real data, so the finalizer
# never batch-reads a sentinel beside a real tensor (one nested column needs
# one dtype). Text-only partitions register none of these columns.
MEDIA_PRESENT_FIELD = "media_present"
MEDIA_HAS_FRAMES_FIELD = "media_has_frames"
MEDIA_IMGS_FIELD = "media_imgs"
MEDIA_IMGS_SIZES_FIELD = "media_imgs_sizes"
MEDIA_NUM_FRAMES_FIELD = "media_num_frames"
MEDIA_METADATA_DIGEST_FIELD = "media_metadata_digest"
MEDIA_TENSOR_COLUMNS: dict[str, str] = {
    "imgs": MEDIA_IMGS_FIELD,
    "imgs_sizes": MEDIA_IMGS_SIZES_FIELD,
    "num_frames": MEDIA_NUM_FRAMES_FIELD,
}
MEDIA_FLAG_FIELDS = [MEDIA_PRESENT_FIELD, MEDIA_HAS_FRAMES_FIELD]
MEDIA_METADATA_FIELDS = [*MEDIA_FLAG_FIELDS, MEDIA_METADATA_DIGEST_FIELD]
MEDIA_STAGING_FIELDS = [*MEDIA_METADATA_FIELDS, *MEDIA_TENSOR_COLUMNS.values()]
_MEDIA_REQUIRED = ("imgs", "imgs_sizes")
_MEDIA_PIXEL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MEDIA_INDEX_DTYPES = (torch.int32, torch.int64)

STAGING_FIELDS = [
    *PER_TOKEN_STAGING_FIELDS,
    "schema_version",
    "digest_version",
    "extras_digest_version",
    "capture_key_utf8",
    "model_call_id_utf8",
    "parent_call_id_utf8",
    "parent_call_id_present",
    "capture_mode",
    "prev_len",
    "delta_len",
    "cum_len",
    "weight_version",
    "digest_bytes",
    "extras_digest_bytes",
    "chain_hash_bytes",
    "chain_hash_present",
    "cumulative_hash_bytes",
    "cumulative_hash_present",
    ROUTED_EXTRAS_METADATA_FIELD,
    ROUTED_EXPERTS_ENCODING_FIELD,
    ROUTED_LEN_FIELD,
]


def generation_cut_staging_key(
    checkpoint_id: str,
    rollout_id: str,
    model_call_id: str,
    *,
    chunk_sequence: int,
) -> str:
    """Return an immutable key for one checkpointed generation chunk."""
    if not checkpoint_id or not rollout_id or not model_call_id:
        raise ValueError("generation-cut key components must be non-empty")
    if chunk_sequence < 0:
        raise ValueError("generation-cut chunk sequence must be non-negative")
    return (
        f"{GENERATION_CUT_STAGING_PREFIX}{checkpoint_id}/{rollout_id}/"
        f"{model_call_id}/{chunk_sequence}"
    )


def _staging_key_matches_snapshot(key: str, snapshot: StagedCallBaseSnapshot) -> bool:
    """Match a physical TQ key to the row's logical call identity."""
    if key == snapshot.staging_key:
        return True
    if not key.startswith(GENERATION_CUT_STAGING_PREFIX):
        return False
    checkpoint_and_identity = key.removeprefix(GENERATION_CUT_STAGING_PREFIX)
    checkpoint_id, checkpoint_separator, identity_and_sequence = (
        checkpoint_and_identity.partition("/")
    )
    logical_key, sequence_separator, chunk_sequence = identity_and_sequence.rpartition(
        "/"
    )
    return bool(
        checkpoint_id
        and checkpoint_separator
        and sequence_separator
        and chunk_sequence.isdecimal()
        and logical_key == snapshot.staging_key
    )


class MediaMetadataIntegrityError(ValueError):
    """Stored media metadata does not match its framework-owned checksum."""


def _bytes_tensor(value: bytes) -> torch.Tensor:
    """Encode non-empty bytes as one jagged TQ row."""
    if not value:
        raise ValueError("staging byte fields must be non-empty")
    # Own writable storage without expanding bytes into a Python list.
    return torch.from_numpy(np.frombuffer(bytearray(value), dtype=np.uint8)).unsqueeze(
        0
    )


def _optional_digest_fields(value: str | None) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        _bytes_tensor(bytes.fromhex(value) if value is not None else bytes(32)),
        torch.tensor([value is not None], dtype=torch.bool),
    )


@dataclass(frozen=True)
class StagedMediaTensors:
    """One staged call's validated media bundle, in the engine's native shapes.

    ``imgs`` is ``[1, total_patches, 3*P*P]`` packed patches, ``imgs_sizes``
    ``[N, 2]`` per-frame ``[height, width]``, ``num_frames`` ``[N_videos]``
    frame counts partitioning ``imgs_sizes`` (``None`` for still images).
    """

    imgs: torch.Tensor
    imgs_sizes: torch.Tensor
    num_frames: torch.Tensor | None

    @property
    def patch_size(self) -> int:
        return int(math.isqrt(int(self.imgs.shape[-1]) // 3))

    @property
    def item_sizes(self) -> MediaItemSizes:
        """The ``(height, width)`` rows of each media item, see ``media_item_sizes``."""
        return media_item_sizes(self.imgs_sizes, self.num_frames)


# One entry per media item; each item is its ``(height, width)`` rows (one for
# a still image, one per frame for a video).
MediaItemSizes = tuple[tuple[tuple[int, int], ...], ...]


def media_item_sizes(
    imgs_sizes: torch.Tensor, num_frames: torch.Tensor | None
) -> MediaItemSizes:
    """Group ``imgs_sizes`` rows into media items.

    The one definition of an item boundary: a video is one item spanning its
    ``num_frames`` rows of ``imgs_sizes``, a still image one item of one row.
    The sink's prefix reader (``media_count`` / ``media_sizes``) and the
    Megatron stager's media slicing both use it, so the count the preparer
    carries forward and the slice point the stager cuts at cannot disagree.

    Raises:
        ValueError: ``num_frames`` does not tile the ``imgs_sizes`` rows.
    """
    sizes = [(int(h), int(w)) for h, w in imgs_sizes.reshape(-1, 2).tolist()]
    if num_frames is None:
        return tuple((size,) for size in sizes)
    frames = [int(f) for f in num_frames.reshape(-1).tolist()]
    if any(f <= 0 for f in frames) or sum(frames) != len(sizes):
        raise ValueError(
            f"num_frames {frames} does not tile the {len(sizes)} imgs_sizes rows"
        )
    items, start = [], 0
    for count in frames:
        items.append(tuple(sizes[start : start + count]))
        start += count
    return tuple(items)


def _media_sentinels(pixel_dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Placeholders for absent media, one per tensor column, in that column's dtype.

    TQ rows cannot be empty, and TQ keeps one dtype per field across all live
    rows: a later put with a different dtype is logged by the controller and
    silently loses its shape metadata, which the KV (Mooncake) backend needs
    to reconstruct the row. So a sentinel must never introduce a second dtype
    into a column; each keeps its real column's dtype and rank.
    """
    return {
        "imgs": torch.zeros((1, 1), dtype=pixel_dtype),
        "imgs_sizes": torch.zeros((1, 2), dtype=torch.int32),
        "num_frames": torch.zeros((1,), dtype=torch.int32),
    }


def validate_media_tensors(
    attachments: Mapping[str, Any] | None,
) -> StagedMediaTensors | None:
    """Check a media bundle against the Omni capture contract.

    Shared by the sink (before any write) and the source (after every read),
    so malformed geometry is rejected at both ends instead of surfacing as a
    reshape error in the learner. ``None`` (no attachments) returns ``None``;
    anything else must be a mapping with ``imgs`` and ``imgs_sizes`` and an
    optional ``num_frames``. Raises ``TypeError`` / ``ValueError``; supported
    dtypes are preserved, never cast.
    """
    if attachments is None:
        return None
    if not isinstance(attachments, Mapping):
        raise TypeError(
            f"media attachments must be a mapping, got {type(attachments).__name__}"
        )
    if not attachments:
        raise ValueError("media attachments must not be empty")
    unknown = sorted(set(attachments) - set(MEDIA_TENSOR_COLUMNS))
    if unknown:
        raise ValueError(f"unsupported media attachments: {unknown}")
    for name in _MEDIA_REQUIRED:
        if attachments.get(name) is None:
            raise ValueError(f"media attachments require {name!r}")
    for name, value in attachments.items():
        if value is None and name not in _MEDIA_REQUIRED:
            continue
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"media attachment {name!r} must be a torch.Tensor, got "
                f"{type(value).__name__}"
            )

    imgs: torch.Tensor = attachments["imgs"]
    if imgs.dtype not in _MEDIA_PIXEL_DTYPES:
        raise ValueError(
            f"media imgs must be float16/bfloat16/float32, got {imgs.dtype}"
        )
    if imgs.ndim != 3 or imgs.shape[0] != 1 or imgs.shape[1] == 0:
        raise ValueError(
            "media imgs must be [1, total_patches, 3*P*P] with total_patches > 0, "
            f"got shape {tuple(imgs.shape)}"
        )
    feature = int(imgs.shape[2])
    if feature <= 0 or feature % 3:
        raise ValueError(f"media imgs feature dim {feature} is not 3*P*P")
    patch_size = math.isqrt(feature // 3)
    if patch_size <= 0 or 3 * patch_size * patch_size != feature:
        raise ValueError(f"media imgs feature dim {feature} is not a square RGB patch")

    sizes: torch.Tensor = attachments["imgs_sizes"]
    if sizes.dtype not in _MEDIA_INDEX_DTYPES:
        raise ValueError(f"media imgs_sizes must be int32/int64, got {sizes.dtype}")
    if sizes.ndim != 2 or sizes.shape[1] != 2 or sizes.shape[0] == 0:
        raise ValueError(
            f"media imgs_sizes must be [N, 2] with N > 0, got shape {tuple(sizes.shape)}"
        )
    _check_int32_positive(sizes, "imgs_sizes")
    sizes64 = sizes.to(torch.int64)
    if bool((sizes64 % patch_size).any()):
        raise ValueError(
            f"media imgs_sizes must be divisible by the patch size {patch_size}"
        )
    total_patches = int((sizes64[:, 0] * sizes64[:, 1]).sum().item()) // (
        patch_size * patch_size
    )
    if total_patches != int(imgs.shape[1]):
        raise ValueError(
            f"media imgs_sizes describe {total_patches} patches but imgs holds "
            f"{int(imgs.shape[1])}"
        )

    num_frames = attachments.get("num_frames")
    if num_frames is not None:
        if num_frames.dtype not in _MEDIA_INDEX_DTYPES:
            raise ValueError(
                f"media num_frames must be int32/int64, got {num_frames.dtype}"
            )
        if num_frames.ndim != 1 or num_frames.numel() == 0:
            raise ValueError(
                f"media num_frames must be a nonempty 1-D tensor, got shape "
                f"{tuple(num_frames.shape)}"
            )
        _check_int32_positive(num_frames, "num_frames")
        if int(num_frames.to(torch.int64).sum().item()) != int(sizes.shape[0]):
            raise ValueError(
                f"media num_frames sum {int(num_frames.sum().item())} does not "
                f"partition the {int(sizes.shape[0])} imgs_sizes rows"
            )
    return StagedMediaTensors(imgs=imgs, imgs_sizes=sizes, num_frames=num_frames)


def _check_int32_positive(tensor: torch.Tensor, name: str) -> None:
    if bool((tensor <= 0).any()) or bool((tensor > torch.iinfo(torch.int32).max).any()):
        raise ValueError(f"media {name} values must be positive and fit in int32")


@dataclass(frozen=True)
class FetchedStagedCall:
    """One explicitly identified small-column finalization fetch result.

    ``fragment`` is populated only when the fetch requested route payloads
    (direct mode); deferred finalization leaves route bytes in TQ and carries
    only ``routed_len`` transport metadata. ``sampler_topk`` is the call's staged
    sampler top-k ``(ids, logprobs)``, each ``[generated_len, k]``, only when
    the fetch requested it.
    """

    staging_key: str
    snapshot: StagedCallBaseSnapshot
    routed_len: int
    fragment: RouteFragment | None = None
    # Decoded extras JSON (minus the columns the sink popped out), None when
    # the call staged no extras. Carries vLLM's ``media_spans`` for VLM calls.
    extras: dict[str, Any] | None = None
    # Media presence flags read with the base columns (always False on a
    # text-only partition). ``fetch_media`` reads the tensors for rows whose
    # ``media_present`` is True; ``media_has_frames`` selects the video shape.
    media_present: bool = False
    media_has_frames: bool = False
    sampler_topk: tuple[torch.Tensor, torch.Tensor] | None = None


def _call_dp(dp_client: Any, method_name: str, **kwargs: Any) -> Any:
    """Call a DataPlaneClient method on a local client or a Ray actor handle."""
    method = getattr(dp_client, method_name)
    remote = getattr(method, "remote", None)
    if remote is not None:
        return ray.get(remote(**kwargs))
    return method(**kwargs)


class TQStagingStore:
    """Shared keyed-row transport for all token-capture TQ codecs."""

    def __init__(self, dp_client: Any, *, staging_partition: str) -> None:
        self._dp_client = dp_client
        self._staging_partition = staging_partition

    def put(
        self,
        key: str,
        field_dict: dict[str, torch.Tensor],
        *,
        tags: dict[str, Any] | None = None,
    ) -> None:
        _call_dp(
            self._dp_client,
            "put_samples",
            sample_ids=[key],
            partition_id=self._staging_partition,
            fields=TensorDict(field_dict, batch_size=[1]),
            tags=[tags or {}],
        )

    def put_many(
        self,
        keys: Sequence[str],
        fields: TensorDict,
        *,
        tags: Sequence[dict[str, Any]],
    ) -> None:
        """Publish one compatible batch of keyed rows in a single TQ call."""
        row_count = int(fields.batch_size[0]) if fields.batch_size else 0
        if len(keys) != len(tags) or row_count != len(keys):
            raise ValueError("batch keys, fields, and tags must have equal lengths")
        _call_dp(
            self._dp_client,
            "put_samples",
            sample_ids=list(keys),
            partition_id=self._staging_partition,
            fields=fields,
            tags=list(tags),
        )

    def get(self, keys: list[str], *, select_fields: list[str]) -> TensorDict:
        return _call_dp(
            self._dp_client,
            "get_samples",
            sample_ids=list(keys),
            partition_id=self._staging_partition,
            select_fields=list(select_fields),
        )

    def clear(self, keys: list[str]) -> None:
        if not keys:
            return
        _call_dp(
            self._dp_client,
            "clear_samples",
            sample_ids=list(keys),
            partition_id=self._staging_partition,
        )


class TQTokenSink:
    """Gym ``StagingSink`` over ``DataPlaneClient.put_samples``.

    ``stage`` is synchronous and returns only after TQ acknowledged the
    write, so the capture layer's fail-closed ordering (bytes durable before
    the model call is acked) holds by construction. Failures are reported in
    the ``StageResult``; the finalizer turns a poisoned rollout into a
    placeholder row (see ``RolloutReassembler.finalize_group``).

    ``stage`` is thread-safe per the ``StagingSink`` contract: it holds no
    per-call mutable state, so the capture host may run writes for unrelated
    calls concurrently.

    ``capture_media`` mirrors the staging partition's schema: a media-enabled
    partition registers ``MEDIA_STAGING_FIELDS`` and every row written here
    carries them (flags False + sentinels for text calls); a text-only
    partition rejects media attachments. Route attachments are supported on
    both kinds of partition.
    """

    def __init__(
        self,
        dp_client: Any,
        *,
        staging_partition: str,
        capture_media: bool = False,
        media_pixel_dtype: torch.dtype | None = None,
    ) -> None:
        self._store = TQStagingStore(dp_client, staging_partition=staging_partition)
        self._prefix_writer: PrefixWriterPool | None = None
        self._capture_media = capture_media
        # Pixel dtype every media row of this partition must carry (the engine
        # model dtype). Fixes the ``media_imgs`` column dtype so text-call
        # sentinels and real rows agree; see ``_media_sentinels``.
        self._media_pixel_dtype = media_pixel_dtype

    def set_prefix_writer(self, writer: PrefixWriterPool) -> None:
        """Build and write generation-cut rows in the prefix writer actors.

        Install once, before accepting cuts. Each actor gets its own sink with
        this one's partition and media settings. Terminal writes, restore
        reads, and cleanup keep this sink's client.
        """
        if self._prefix_writer is not None:
            raise RuntimeError("A prefix writer is already installed")
        writer.configure_generation_cut_sink(
            staging_partition=self._store._staging_partition,
            capture_media=self._capture_media,
            media_pixel_dtype=self._media_pixel_dtype,
        )
        self._prefix_writer = writer

    @property
    def media_pixel_dtype(self) -> torch.dtype | None:
        """The pixel dtype this partition's media column is pinned to (``None`` for text)."""
        return self._media_pixel_dtype

    def stage(
        self,
        record: StagedCallRecord,
        *,
        attachments: Mapping[str, Any] | None = None,
    ) -> StageResult:
        """Write tokens, routes, media and sampler attachments in one ``put``.

        Success is returned only after the combined write was acknowledged,
        so ``staged`` coordinates vouch for tokens and pixels together. TQ has
        no transactional rollback: if the write raises, the attempted key is
        discarded best-effort before the failure is reported (see
        ``_discard_failed_writes``).
        """
        # Deferred: nemo_gym is an optional extra absent in non-gym runs.
        from nemo_gym.token_id_capture.staging.records import StageResult

        key = record.staging_key
        write_started = False
        try:
            field_dict, tags = self._encode_record(record, attachments=attachments)
            write_started = True
            self._store.put(key, field_dict, tags=tags)
        except Exception as error:  # noqa: BLE001 — any failure must poison, not crash serving
            # The reason string is dropped downstream (_failed_coords carries
            # only the disposition) — this log line is the only place the
            # actual stage failure is visible.
            logging.getLogger(__name__).warning(
                "TQTokenSink.stage failed for %s: %s: %s",
                key,
                type(error).__name__,
                error,
            )
            if write_started:
                self._discard_failed_writes([key])
            return StageResult(
                ok=False, staging_key=key, error=f"{type(error).__name__}: {error}"
            )
        return StageResult(ok=True, staging_key=key)

    def _encode_record(
        self,
        record: StagedCallRecord,
        *,
        attachments: Mapping[str, Any] | None = None,
        generation_cut_chunk: bool = False,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        """Encode one capture row and its tags without publishing it.

        A generation-cut chunk carries exactly one route row per token and no
        boundary row: only the resume path reads it back, and the resumed
        call's canonical row supplies the boundary route the reassembler uses.
        """
        remaining = dict(attachments) if attachments is not None else None
        if remaining is not None and ROUTED_EXPERTS_FIELD in remaining:
            remaining.pop(ROUTED_EXPERTS_FIELD)
            remaining = remaining or None
        sampler_columns: dict[str, torch.Tensor] = {}
        if remaining is not None and any(
            key in remaining for key in SAMPLER_TOPK_FIELDS
        ):
            if not all(key in remaining for key in SAMPLER_TOPK_FIELDS):
                raise ValueError(
                    "sampler top-k attachments require both IDs and logprobs"
                )
            ids = remaining.pop(SAMPLER_TOPK_TOKEN_IDS_FIELD)
            logprobs = remaining.pop(SAMPLER_TOPK_LOGPROBS_FIELD)
            if (
                not isinstance(ids, torch.Tensor)
                or not isinstance(logprobs, torch.Tensor)
                or ids.ndim != 2
                or ids.shape != logprobs.shape
                or ids.dtype != torch.int32
                or logprobs.dtype != torch.float32
                or ids.device.type != "cpu"
                or logprobs.device.type != "cpu"
            ):
                raise ValueError(
                    "sampler top-k attachments require matching CPU [T, K] int32 IDs and float32 logprobs"
                )
            sampler_columns = {
                SAMPLER_TOPK_TOKEN_IDS_FIELD: ids.unsqueeze(0),
                SAMPLER_TOPK_LOGPROBS_FIELD: logprobs.unsqueeze(0),
            }
            remaining = remaining or None
        if remaining is not None and not self._capture_media:
            raise ValueError(
                "media attachments require a media-enabled staging partition"
            )
        media = validate_media_tensors(remaining)
        media_columns: dict[str, torch.Tensor] | None = None
        if self._capture_media:
            if self._media_pixel_dtype is None:
                raise ValueError("media-enabled staging requires media_pixel_dtype")
            if media is not None and media.imgs.dtype != self._media_pixel_dtype:
                raise ValueError(
                    f"media imgs dtype {media.imgs.dtype} does not match the "
                    f"staging column dtype {self._media_pixel_dtype}"
                )
            media_columns = _media_columns(
                media, _media_sentinels(self._media_pixel_dtype)
            )
        field_dict = {
            "token_ids_delta": torch.from_numpy(
                np.array([record.token_ids_delta], dtype=np.int64)
            ),
            "token_mask_delta": torch.from_numpy(
                np.array([record.token_mask_delta], dtype=np.float32)
            ),
            "generation_logprobs_delta": torch.from_numpy(
                np.array([record.generation_log_probs_delta], dtype=np.float32)
            ),
            "schema_version": torch.tensor([record.schema_version], dtype=torch.int64),
            "digest_version": torch.tensor([record.digest_version], dtype=torch.int64),
            "extras_digest_version": torch.tensor(
                [record.extras_digest_version], dtype=torch.int64
            ),
            "capture_key_utf8": _bytes_tensor(record.capture_key.encode("utf-8")),
            "model_call_id_utf8": _bytes_tensor(record.model_call_id.encode("utf-8")),
            "parent_call_id_utf8": _bytes_tensor(
                (record.parent_call_id or "\0").encode("utf-8")
            ),
            "parent_call_id_present": torch.tensor(
                [record.parent_call_id is not None], dtype=torch.bool
            ),
            "capture_mode": torch.tensor(
                [CAPTURE_MODE_TO_CODE[record.mode]], dtype=torch.int64
            ),
            "prev_len": torch.tensor([record.prev_len], dtype=torch.int64),
            "delta_len": torch.tensor([record.delta_len], dtype=torch.int64),
            "cum_len": torch.tensor([record.cum_len], dtype=torch.int64),
            "weight_version": torch.tensor([record.weight_version], dtype=torch.int64),
            "digest_bytes": _bytes_tensor(bytes.fromhex(record.digest)),
            "extras_digest_bytes": _bytes_tensor(bytes.fromhex(record.extras_digest)),
        }
        chain_hash, chain_hash_present = _optional_digest_fields(record.chain_hash)
        cumulative_hash, cumulative_hash_present = _optional_digest_fields(
            record.cumulative_hash
        )
        field_dict.update(
            {
                "chain_hash_bytes": chain_hash,
                "chain_hash_present": chain_hash_present,
                "cumulative_hash_bytes": cumulative_hash,
                "cumulative_hash_present": cumulative_hash_present,
            }
        )
        extras_metadata = dict(record.extras) if record.extras is not None else None
        routed = (
            extras_metadata.pop("routed_experts", None)
            if extras_metadata is not None
            else None
        )
        metadata_json = json.dumps(
            extras_metadata,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        field_dict[ROUTED_EXTRAS_METADATA_FIELD] = _bytes_tensor(metadata_json)
        if self._capture_media:
            # Detect metadata corruption without loading route or pixel tensors.
            # This checksum is independent of Gym's combined extras commitment.
            field_dict[MEDIA_METADATA_DIGEST_FIELD] = _bytes_tensor(
                hashlib.sha256(metadata_json).digest()
            )
        routed_len = 0
        routed_encoding = ROUTE_ENCODING_NONE
        router_attachment = (attachments or {}).get(ROUTED_EXPERTS_FIELD)
        if (
            attachments is not None
            and ROUTED_EXPERTS_FIELD in attachments
            and not isinstance(router_attachment, torch.Tensor)
        ):
            raise ValueError("routed_experts attachment must be a tensor")
        if router_attachment is not None and not isinstance(routed, dict):
            raise ValueError("routed_experts attachment requires its capture metadata")
        if routed is not None:
            delta_len = len(record.token_ids_delta)
            if isinstance(routed, dict):
                if not isinstance(router_attachment, torch.Tensor):
                    raise ValueError(
                        "routed_experts metadata requires a tensor attachment"
                    )
                experts = router_attachment
                routed_encoding = ROUTE_ENCODING_TENSOR
            elif isinstance(routed, str):
                from nemo_rl.utils.routed_experts_codec import (
                    decode_routed_experts,
                )

                dtype_name = routed.split(":", 3)[1]
                dtype = {
                    "int8": torch.int8,
                    "int16": torch.int16,
                    "int32": torch.int32,
                }.get(dtype_name)
                if dtype is None:
                    raise ValueError(f"unsupported routed_experts dtype {dtype_name!r}")
                experts = decode_routed_experts(routed, dtype)
                routed_encoding = ROUTE_ENCODING_ENVELOPE
            else:
                experts = torch.tensor(routed, dtype=torch.int16)
                routed_encoding = ROUTE_ENCODING_LIST
            expected_len = delta_len + (
                0 if generation_cut_chunk else boundary_route_rows(record.prev_len)
            )
            if experts.dim() != 3 or experts.shape[0] != expected_len:
                raise ValueError(
                    "routed_experts must already be delta-aligned: "
                    f"got shape {tuple(experts.shape)} for "
                    f"prev_len={record.prev_len}, delta_len={delta_len} "
                    f"(expected {expected_len} rows)"
                )
            field_dict[ROUTED_EXPERTS_FIELD] = experts.unsqueeze(0)
            routed_len = int(experts.shape[0])
        field_dict[ROUTED_EXPERTS_ENCODING_FIELD] = torch.tensor(
            [routed_encoding], dtype=torch.int64
        )
        field_dict[ROUTED_LEN_FIELD] = torch.tensor([routed_len], dtype=torch.int64)
        if media_columns is not None:
            field_dict.update(media_columns)
        field_dict.update(sampler_columns)
        tags = {
            "capture_key": record.capture_key,
            "model_call_id": record.model_call_id,
            "parent_call_id": record.parent_call_id,
            "prev_len": record.prev_len,
            "delta_len": record.delta_len,
            "cum_len": record.cum_len,
            "weight_version": record.weight_version,
            "digest": record.digest,
            "schema_version": record.schema_version,
        }
        return field_dict, tags

    def stage_generation_cut_rows(
        self, rows: Sequence[GenerationCutRow], *, checkpoint_id: str
    ) -> list[StagedGenerationCut]:
        """Build and write one batch of generation-cut rows, in the writer actors if any.

        Raises:
            PrefixWriterDiedError: a writer actor is gone.
            Exception: the batch failed. Either way this sink has discarded
                whatever the batch may have written.
        """
        if self._prefix_writer is None:
            return stage_generation_cut_rows(self, rows, checkpoint_id=checkpoint_id)
        try:
            return self._prefix_writer.stage_generation_cut_rows(
                rows, checkpoint_id=checkpoint_id
            )
        except Exception:
            # Other writers' shares may have landed, and a dead writer cannot
            # discard its own partial write; this client clears them all.
            self._discard_failed_writes(
                [
                    generation_cut_staging_key(
                        checkpoint_id,
                        row.call.admission.capture_key,
                        row.call.admission.model_call_id,
                        chunk_sequence=row.chunk_sequence,
                    )
                    for row in rows
                ]
            )
            raise

    def stage_generation_prefix_batch(
        self,
        records: Sequence[StagedCallRecord],
        *,
        checkpoint_id: str,
        chunk_sequences: Sequence[int],
        attachments: Sequence[Mapping[str, Any] | None] | None = None,
    ) -> list[str]:
        """Publish generation-cut chunks; return their keys in order.

        Rows must share column names, dtypes and trailing dims (one worker's
        cut does) and go in one put; mismatched rows raise before writing and
        the caller writes each row alone. A failed put discards
        every key of the batch, then raises.
        """
        if not records:
            return []
        if attachments is None:
            attachments = [None] * len(records)
        keys = [
            generation_cut_staging_key(
                checkpoint_id,
                record.capture_key,
                record.model_call_id,
                chunk_sequence=sequence,
            )
            for record, sequence in zip(records, chunk_sequences, strict=True)
        ]
        encoded = self._encode_prefix_batch(records, attachments)
        try:
            for indices, fields, tags in encoded:
                self._store.put_many(
                    [keys[index] for index in indices], fields, tags=tags
                )
        except Exception:
            self._discard_failed_writes(keys)
            raise
        return keys

    def _encode_prefix_batch(
        self,
        records: Sequence[StagedCallRecord],
        attachments: Sequence[Mapping[str, Any] | None],
    ) -> list[tuple[list[int], TensorDict, list[dict[str, Any]]]]:
        """Encode each row, then stack the rows into one batch."""
        rows = [
            self._encode_record(
                record, attachments=row_attachments, generation_cut_chunk=True
            )
            for record, row_attachments in zip(records, attachments, strict=True)
        ]
        # The TensorDict takes row 0's column names, and stack_or_nest promotes
        # mismatched dtypes and nests mismatched trailing dims without raising.
        layouts = {
            tuple(
                (name, fields[name].dtype, tuple(fields[name].shape[2:]))
                for name in sorted(fields)
            )
            for fields, _ in rows
        }
        if len(layouts) > 1:
            raise ValueError("generation-prefix batch rows have different layouts")
        return [
            (
                list(range(len(rows))),
                TensorDict(
                    {
                        name: stack_or_nest([row[name][0] for row, _ in rows])
                        for name in rows[0][0]
                    },
                    batch_size=[len(rows)],
                ),
                [tags for _, tags in rows],
            )
        ]

    def _discard_failed_writes(self, keys: Sequence[str]) -> None:
        """Reclaim whatever a failed combined write may have left behind.

        TQ writes a row field by field and only then publishes readiness, so
        a raise mid-write can leave partial field keys with no logical row.
        Gym's ``capture_failed`` coordinates carry no staging key, so the
        finalizer never learns about this key; the sink is the only owner
        able to clean it. The discard is idempotent (clearing an unknown key
        is a no-op). If it fails too the storage state is uncertain and is
        logged at ERROR for the operator; the call is still reported failed.
        """
        try:
            self._store.clear(list(keys))
        except Exception as error:  # noqa: BLE001 — cleanup must not mask the stage failure
            logging.getLogger(__name__).error(
                "TQTokenSink could not discard %d failed writes: %s: %s; "
                "the staging partition may retain orphaned field keys",
                len(keys),
                type(error).__name__,
                error,
            )

    def clear(self, staging_keys: list[str]) -> None:
        """Drop staged rows (finalizer / eviction cleanup)."""
        self._store.clear(staging_keys)


@dataclass(frozen=True)
class StagedPrefix:
    """One resolved ``staging_chain``: its tokens plus how much media it staged.

    ``expanded`` is the concatenated ``token_ids_delta`` chain: what the engine
    prompt must start with, what the Megatron preparer splices in, and what
    Gym's capture core verifies. ``media_count`` is how many media items
    (images, or videos) the chain's rows staged, so the next call can stage
    only the media new to it and the engine expands only the media after it.
    ``media_sizes`` gives each of those items' ``(height, width)`` rows (one for
    a still, one per frame for a video) so the next call can check that the
    engine saw the retained media at the staged geometry, not just as many
    items.
    """

    expanded: list[int]
    media_count: int = 0
    media_sizes: MediaItemSizes = ()

    def __add__(self, other: "StagedPrefix") -> "StagedPrefix":
        return StagedPrefix(
            expanded=self.expanded + other.expanded,
            media_count=self.media_count + other.media_count,
            media_sizes=self.media_sizes + other.media_sizes,
        )


@dataclass(frozen=True)
class ChainPrefixCacheStats:
    """Lifetime counters; a hit means any cached ancestor, including partial hits.

    History rows are fetched rows before the newest key. For normal follow-up
    calls these are the earlier turns re-read on a miss. Read counters and time
    include successful source reads only; hit/miss counters include attempts.
    """

    max_entries: int
    entries: int
    hits: int
    misses: int
    full_hits: int
    read_calls: int
    rows_fetched: int
    history_rows_fetched: int
    evictions: int
    read_seconds: float


class ChainPrefixCache:
    """Worker-local cache of resolved ``staging_chain`` prefixes."""

    def __init__(
        self, source: TQTokenSource | None = None, *, max_entries: int = 256
    ) -> None:
        if max_entries < 1:
            raise ValueError("prefix cache max_entries must be positive")
        self._max_entries = max_entries
        self._hits = 0
        self._misses = 0
        self._full_hits = 0
        self._read_calls = 0
        self._rows_fetched = 0
        self._history_rows_fetched = 0
        self._evictions = 0
        self._read_seconds = 0.0
        self._source: TQTokenSource | None = source
        self._cache: dict[str, StagedPrefix] = {}
        self._lock = threading.Lock()

    def stats(self) -> ChainPrefixCacheStats:
        """Take a consistent snapshot without exposing tokens or staging keys."""
        with self._lock:
            return ChainPrefixCacheStats(
                max_entries=self._max_entries,
                entries=len(self._cache),
                hits=self._hits,
                misses=self._misses,
                full_hits=self._full_hits,
                read_calls=self._read_calls,
                rows_fetched=self._rows_fetched,
                history_rows_fetched=self._history_rows_fetched,
                evictions=self._evictions,
                read_seconds=self._read_seconds,
            )

    def install(self, source: TQTokenSource) -> None:
        """Attach (or replace) the ``TQTokenSource`` and drop cached chains."""
        with self._lock:
            self._source = source
            self._cache.clear()

    def fetch(self, staging_chain: list[str]) -> list[int]:
        """Assemble the flat (expanded) prefix token ids from staging_chain.

        The vLLM worker's path. It goes through ``fetch_chains`` so both entry
        points fill the one cache with the same entry: the media count is never
        cached as 0 for a chain that staged media.
        """
        return self.fetch_chains(staging_chain).expanded

    def fetch_chains(self, staging_chain: list[str]) -> StagedPrefix:
        """Assemble the prefix and its media count from staging_chain.

        Resolves through a bounded worker-local FIFO cache.
        """
        cache = self._cache
        with self._lock:
            source = self._source
            cached = StagedPrefix(expanded=[])
            miss_start = 0
            for i, key in enumerate(staging_chain):
                if key in cache:
                    cached = cache[key]
                    miss_start = i + 1
            miss_keys = staging_chain[miss_start:]
            if staging_chain:
                if miss_start:
                    self._hits += 1
                else:
                    self._misses += 1
                if not miss_keys:
                    self._full_hits += 1
        if not miss_keys:
            return StagedPrefix(
                list(cached.expanded), cached.media_count, cached.media_sizes
            )
        if source is None:
            raise RuntimeError(
                "staging source not initialized; call setup_token_capture() first"
            )
        # TQ read stays outside the lock so concurrent fetches overlap.
        started = time.perf_counter()
        fetched = source.fetch_prefix_chains(miss_keys)
        read_seconds = time.perf_counter() - started
        result = cached + fetched
        last_key = staging_chain[-1]
        with self._lock:
            self._read_calls += 1
            self._rows_fetched += len(miss_keys)
            self._history_rows_fetched += len(miss_keys) - 1
            self._read_seconds += read_seconds
            cache[last_key] = result
            if len(cache) > self._max_entries:
                del cache[next(iter(cache))]
                self._evictions += 1
        return StagedPrefix(
            list(result.expanded), result.media_count, result.media_sizes
        )


def resolve_admission_prefix(
    admission: Any, chain_prefix: ChainPrefixCache
) -> list[int]:
    """Resolve a ``CaptureAdmission`` to the flat prefix the engine prompt starts with."""
    return resolve_admission_prefix_chains(admission, chain_prefix).expanded


def resolve_admission_prefix_chains(
    admission: Any, chain_prefix: ChainPrefixCache
) -> StagedPrefix:
    """Resolve a ``CaptureAdmission`` to its prefix and staged media count.

    An inline ``required_prefix_token_ids`` prefix carries no media: Gym only
    inlines prefixes for text chains.
    """
    if admission.mode == "text":
        return StagedPrefix(expanded=[])
    if admission.staging_chain:
        return chain_prefix.fetch_chains(list(admission.staging_chain))
    return StagedPrefix(expanded=list(admission.required_prefix_token_ids))


def _media_columns(
    media: StagedMediaTensors | None, sentinels: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Encode one row's media columns for a media-enabled partition.

    Tensors are written with TQ's row dimension prepended and otherwise native:
    ``imgs`` drops its own leading 1 so the row is ``[total_patches, F]`` and
    the patch dim is the row's leading (ragged) dim, exactly like
    ``token_ids_delta`` / ``routed_experts``, which is what a batched nested
    read requires. ``fetch_media`` restores ``[1, total_patches, F]``. Integer
    geometry is written as int32 (validated to fit) so each column has one
    dtype across real rows and ``sentinels``.
    """
    present = media is not None
    has_frames = present and media.num_frames is not None
    columns: dict[str, torch.Tensor] = {
        MEDIA_PRESENT_FIELD: torch.tensor([present], dtype=torch.bool),
        MEDIA_HAS_FRAMES_FIELD: torch.tensor([has_frames], dtype=torch.bool),
    }
    tensors: dict[str, torch.Tensor | None] = (
        {"imgs": None, "imgs_sizes": None, "num_frames": None}
        if media is None
        else {
            "imgs": media.imgs.reshape(media.imgs.shape[1], media.imgs.shape[2]),
            "imgs_sizes": media.imgs_sizes.to(torch.int32),
            "num_frames": None
            if media.num_frames is None
            else media.num_frames.to(torch.int32),
        }
    )
    for name, column in MEDIA_TENSOR_COLUMNS.items():
        tensor = tensors[name]
        if tensor is None:
            # Only absent media or optional frame counts use sentinels; a
            # missing required tensor was rejected by validate_media_tensors.
            columns[column] = sentinels[name].unsqueeze(0)
        else:
            columns[column] = tensor.detach().cpu().contiguous().unsqueeze(0)
    return columns


class TQTokenSource:
    """Gym ``StagingSource`` over ``DataPlaneClient.get_samples``.

    All requested rows are fetched in a single batched ``get_samples`` call
    (TQ returns jagged delta columns as nested tensors; ``_from_wire``
    preserves the raggedness), in the order requested. A missing or
    unreadable row raises ``KeyError`` per the protocol — the finalizer maps
    that to a placeholder, never a silent skip. TQ's field-readiness check
    is all-or-nothing across a batch, so the extras fallback is batch-level:
    extras-free runs land in the base schema exactly like the old per-key
    probe, but a batch with *mixed* extras presence degrades every row to
    the base schema (worker feature-gating makes presence uniform per run).
    """

    def __init__(
        self, dp_client: Any, *, staging_partition: str, capture_media: bool = False
    ) -> None:
        self._store = TQStagingStore(dp_client, staging_partition=staging_partition)
        self._staging_partition = staging_partition
        # Must match the sink's ``capture_media`` for the same partition.
        self._capture_media = capture_media

    def fetch(self, staging_keys: list[str]) -> list[StagedCallBaseSnapshot]:
        """Gym ``StagingSource`` conformance: base snapshots only, in order."""
        return [item.snapshot for item in self.fetch_for_finalization(staging_keys)]

    def fetch_prefix_chains(self, staging_keys: list[str]) -> StagedPrefix:
        """Bulk-fetch the ordered delta chain and describe the media it staged.

        ``media_count`` and ``media_sizes`` are read off the small media
        columns (never the pixels) and are only computed when this source was built with
        ``capture_media=True``; otherwise it is 0 regardless of what the rows
        staged. The Megatron preparer's ``media_prev_count`` therefore depends
        on the source's ``capture_media`` matching the sink's -- both are set
        from setup's ``capture_media`` in ``megatron_worker.setup_token_capture``.
        """
        if not staging_keys:
            return StagedPrefix(expanded=[])
        if len(set(staging_keys)) != len(staging_keys):
            raise KeyError("prefix fetch: staging_keys contains duplicates")
        select_fields = ["token_ids_delta"]
        if self._capture_media:
            # Small media columns only: enough to count and size items, never pixels.
            select_fields += [
                MEDIA_PRESENT_FIELD,
                MEDIA_HAS_FRAMES_FIELD,
                MEDIA_IMGS_SIZES_FIELD,
                MEDIA_NUM_FRAMES_FIELD,
            ]
        try:
            rows = self._store.get(list(staging_keys), select_fields=select_fields)
        except Exception as error:  # noqa: BLE001 — protocol maps any miss to KeyError
            raise KeyError(
                f"prefix fetch: staged rows for {len(staging_keys)} keys could "
                f"not be fetched from {self._staging_partition!r}: {error}"
            ) from error
        n_rows = int(rows.batch_size[0]) if rows.batch_size else 0
        if n_rows != len(staging_keys):
            raise KeyError(
                f"prefix fetch incomplete: requested {len(staging_keys)} keys, got {n_rows}"
            )
        expanded: list[int] = []
        media_sizes: list[tuple[tuple[int, int], ...]] = []
        for index in range(n_rows):
            row = _select_row(rows, index)
            expanded.extend(int(t) for t in row["token_ids_delta"].squeeze(0).tolist())
            if self._capture_media:
                media_sizes.extend(_row_media_item_sizes(row))
        return StagedPrefix(
            expanded=expanded,
            media_count=len(media_sizes),
            media_sizes=tuple(media_sizes),
        )

    def fetch_media(self, items: list[FetchedStagedCall]) -> list[StagedMediaTensors]:
        """One batched read of the media tensor columns for rows known to carry media.

        ``items`` come from ``fetch_for_finalization`` (their flags were read
        with the base columns) and must all have ``media_present=True`` and
        the same ``media_has_frames``: a sentinel ``num_frames`` row is all
        zeros and would fail validation beside real frame counts.
        Results are returned in request order. A transport miss raises
        ``KeyError``; malformed columns raise ``TypeError`` / ``ValueError``.
        """
        if not self._capture_media:
            raise ValueError("media reads require a media-enabled staging source")
        if not items:
            return []
        if any(not item.media_present for item in items):
            raise ValueError("fetch_media only accepts rows with media_present=True")
        if len({item.media_has_frames for item in items}) != 1:
            raise ValueError("fetch_media requires uniform media_has_frames")
        has_frames = items[0].media_has_frames
        keys = [item.staging_key for item in items]
        if len(set(keys)) != len(keys):
            raise KeyError("media fetch: staging keys contain duplicates")
        columns = list(MEDIA_TENSOR_COLUMNS.values())
        try:
            rows = self._store.get(keys, select_fields=columns)
        except Exception as error:  # noqa: BLE001 — protocol maps misses to KeyError
            raise KeyError(
                f"media columns for {len(keys)} keys could not be fetched from "
                f"{self._staging_partition!r}: {error}"
            ) from error
        n_rows = int(rows.batch_size[0]) if len(rows.batch_size) else 0
        if n_rows != len(keys):
            raise KeyError(
                f"media rows missing: requested {len(keys)}, got {n_rows} from "
                f"{self._staging_partition!r}"
            )
        parts: list[StagedMediaTensors] = []
        for index in range(n_rows):
            row = _select_row(rows, index)

            def column(name: str) -> torch.Tensor:
                value = row[MEDIA_TENSOR_COLUMNS[name]]
                if value.ndim < 2 or value.shape[0] != 1:
                    raise ValueError(
                        f"invalid media column shape {tuple(value.shape)} for {name!r}"
                    )
                return value[0]  # remove exactly TQ's row dimension

            imgs = column("imgs")
            if imgs.ndim != 2:
                raise ValueError(
                    f"media imgs column must be [total_patches, F], got {tuple(imgs.shape)}"
                )
            media = validate_media_tensors(
                {
                    "imgs": imgs.unsqueeze(0),
                    "imgs_sizes": column("imgs_sizes"),
                    "num_frames": column("num_frames") if has_frames else None,
                }
            )
            if media is None:  # a mapping never validates to None; typing guard
                raise ValueError("media columns decoded to no media bundle")
            parts.append(media)
        return parts

    def fetch_for_finalization(
        self,
        staging_keys: list[str],
        *,
        include_route_fragments: bool = False,
        include_sampler_topk: bool = False,
    ) -> list[FetchedStagedCall]:
        """Fetch digest-covered base columns, plus route payloads when requested.

        Deferred mode (the default) never selects ``routed_experts`` — route
        bytes stay in TQ for the policy worker. Direct mode passes
        ``include_route_fragments=True`` to pull the payloads in the same
        batched read and receives them as ``RouteFragment`` values beside the
        base snapshots, never inside them. ``include_sampler_topk`` adds the sampler
        top-k columns (``policy.generation.top_logprobs``); a row without them
        fails the fetch like a missing row.
        """
        if not staging_keys:
            return []
        if len(set(staging_keys)) != len(staging_keys):
            raise KeyError("finalization staging request contains duplicate keys")
        # Read 1 of (at most) 2: the media presence flags ride with the base
        # columns so the finalizer can select tensor rows without a probe.
        select_fields = list(STAGING_FIELDS)
        if self._capture_media:
            select_fields += MEDIA_METADATA_FIELDS
        if include_sampler_topk:
            select_fields += list(SAMPLER_TOPK_FIELDS)
        try:
            if include_route_fragments:
                # Route payloads are optional per run (feature-gated at the
                # worker); fall back to the base schema so extras-free rows
                # keep fetching.
                try:
                    rows = self._store.get(
                        staging_keys,
                        select_fields=select_fields + [ROUTED_EXPERTS_FIELD],
                    )
                except Exception:  # noqa: BLE001 — field-not-present probe
                    rows = self._store.get(staging_keys, select_fields=select_fields)
            else:
                rows = self._store.get(staging_keys, select_fields=select_fields)
        except Exception as error:  # noqa: BLE001 — protocol maps misses to KeyError
            raise KeyError(
                f"staged rows for {len(staging_keys)} keys could not be "
                f"fetched from {self._staging_partition!r}: {error}"
            ) from error
        # TQ's kv path only errors when *zero* keys resolve; a partial miss
        # returns fewer rows with no error. Guard explicitly so a lost row
        # rejects the rollout as missing_staging_row instead of surfacing
        # later as a misleading digest mismatch from misaligned zipping.
        n_rows = int(rows.batch_size[0]) if len(rows.batch_size) else 0
        if n_rows != len(staging_keys):
            raise KeyError(
                f"staged rows missing: requested {len(staging_keys)} keys "
                f"from {self._staging_partition!r}, got {n_rows} rows"
            )
        # Row order mirrors the requested key order; digest recomputation at
        # snapshot validation is the byte-exact backstop if that ever breaks.
        fetched: list[FetchedStagedCall] = []
        for index, key in enumerate(staging_keys):
            row = _select_row(rows, index)
            snapshot = _row_to_base_snapshot(row)
            if not _staging_key_matches_snapshot(key, snapshot):
                raise KeyError(
                    f"staged row identity mismatch: requested {key!r}, got {snapshot.staging_key!r}"
                )
            media_present = media_has_frames = False
            if self._capture_media:
                media_present = _row_scalar_bool(row, MEDIA_PRESENT_FIELD)
                media_has_frames = _row_scalar_bool(row, MEDIA_HAS_FRAMES_FIELD)
                if media_has_frames and not media_present:
                    raise ValueError(
                        f"frame counts require media_present=True for {key!r}"
                    )
            fetched.append(
                FetchedStagedCall(
                    staging_key=key,
                    snapshot=snapshot,
                    routed_len=_row_scalar_int(row, ROUTED_LEN_FIELD),
                    fragment=(
                        _row_to_route_fragment(row) if include_route_fragments else None
                    ),
                    extras=_row_extras(row, verify_media=self._capture_media),
                    media_present=media_present,
                    media_has_frames=media_has_frames,
                    sampler_topk=(
                        (
                            row[SAMPLER_TOPK_TOKEN_IDS_FIELD][0],
                            row[SAMPLER_TOPK_LOGPROBS_FIELD][0],
                        )
                        if include_sampler_topk
                        else None
                    ),
                )
            )
        return fetched


def _select_row(rows: TensorDict, index: int) -> dict[str, torch.Tensor]:
    """Slice one row out of a batched fetch, restoring single-row shapes.

    ``_row_to_base_snapshot`` predates batching and expects each field with a
    leading batch dim of 1 (the shape a single-key ``get_samples`` returns),
    so re-add it after indexing. Indexing a nested tensor yields that row's
    dense component, which is exactly the jagged-row payload.
    """
    row: dict[str, torch.Tensor] = {}
    for field in rows.keys():
        value = rows.get(field)
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"staging field {field!r} must be a tensor, got {type(value).__name__}"
            )
        row[str(field)] = value[index].unsqueeze(0)
    return row


def _row_leaf(row: Any, name: str) -> torch.Tensor:
    value = row[name]
    tensor = value[0] if value.dim() > 1 or value.numel() > 1 else value
    return tensor.reshape(-1)


def _row_text(row: Any, name: str) -> str:
    return bytes(int(value) for value in _row_leaf(row, name).tolist()).decode("utf-8")


def _row_to_base_snapshot(row: Any) -> StagedCallBaseSnapshot:
    """Rebuild one normally validated base snapshot; route bytes never enter it."""
    # Deferred: nemo_gym is an optional extra absent in non-gym runs.
    from nemo_gym.token_id_capture.staging.records import StagedCallBaseSnapshot

    def _digest(name: str) -> str:
        value = bytes(int(item) for item in _row_leaf(row, name).tolist())
        if len(value) != 32:
            raise ValueError(f"{name} must contain exactly 32 bytes")
        return value.hex()

    def _optional_digest(name: str, present_name: str) -> str | None:
        return _digest(name) if bool(_row_leaf(row, present_name)[0].item()) else None

    parent_call_id = (
        _row_text(row, "parent_call_id_utf8")
        if bool(_row_leaf(row, "parent_call_id_present")[0].item())
        else None
    )
    mode_code = int(_row_leaf(row, "capture_mode")[0].item())
    try:
        mode = CAPTURE_CODE_TO_MODE[mode_code]
    except KeyError as error:
        raise ValueError(f"unknown capture_mode code {mode_code}") from error
    routed_encoding = int(_row_leaf(row, ROUTED_EXPERTS_ENCODING_FIELD)[0].item())
    if routed_encoding not in (
        ROUTE_ENCODING_NONE,
        ROUTE_ENCODING_ENVELOPE,
        ROUTE_ENCODING_LIST,
        ROUTE_ENCODING_TENSOR,
    ):
        raise ValueError(f"unknown routed_experts_encoding {routed_encoding}")

    return StagedCallBaseSnapshot(
        schema_version=int(_row_leaf(row, "schema_version")[0].item()),
        digest_version=int(_row_leaf(row, "digest_version")[0].item()),
        extras_digest_version=int(_row_leaf(row, "extras_digest_version")[0].item()),
        capture_key=_row_text(row, "capture_key_utf8"),
        model_call_id=_row_text(row, "model_call_id_utf8"),
        parent_call_id=parent_call_id,
        mode=mode,
        prev_len=int(_row_leaf(row, "prev_len")[0].item()),
        delta_len=int(_row_leaf(row, "delta_len")[0].item()),
        cum_len=int(_row_leaf(row, "cum_len")[0].item()),
        weight_version=int(_row_leaf(row, "weight_version")[0].item()),
        digest=_digest("digest_bytes"),
        token_ids_delta=[int(t) for t in _row_leaf(row, "token_ids_delta").tolist()],
        token_mask_delta=[
            float(m) for m in _row_leaf(row, "token_mask_delta").tolist()
        ],
        generation_log_probs_delta=[
            float(p) for p in _row_leaf(row, "generation_logprobs_delta").tolist()
        ],
        extras_digest=_digest("extras_digest_bytes"),
        chain_hash=_optional_digest("chain_hash_bytes", "chain_hash_present"),
        cumulative_hash=_optional_digest(
            "cumulative_hash_bytes", "cumulative_hash_present"
        ),
    )


def _row_extras(row: Any, *, verify_media: bool) -> dict[str, Any] | None:
    """Verify media-partition metadata before exposing the decoded extras."""
    metadata_json = bytes(_row_leaf(row, ROUTED_EXTRAS_METADATA_FIELD).tolist())
    if verify_media:
        try:
            checksum = _row_leaf(row, MEDIA_METADATA_DIGEST_FIELD)
        except KeyError as error:
            raise MediaMetadataIntegrityError(
                "Missing media metadata checksum"
            ) from error
        if (
            checksum.dtype != torch.uint8
            or checksum.numel() != 32
            or bytes(checksum.tolist()) != hashlib.sha256(metadata_json).digest()
        ):
            raise MediaMetadataIntegrityError("Media metadata checksum mismatch")
    decoded = json.loads(metadata_json)
    if decoded is None:
        return None
    if not isinstance(decoded, dict):
        raise ValueError("staged extras metadata must be a JSON object or null")
    return decoded


def _row_to_route_fragment(row: Any) -> RouteFragment | None:
    """Extract one staged route payload beside (never inside) the snapshot."""
    routed_encoding = int(_row_leaf(row, ROUTED_EXPERTS_ENCODING_FIELD)[0].item())
    if routed_encoding == ROUTE_ENCODING_NONE:
        return None
    try:
        routed = row[ROUTED_EXPERTS_FIELD]
    except KeyError as error:
        raise KeyError(
            "staged row metadata names routed_experts but its field is absent"
        ) from error
    experts = routed[0] if routed.dim() > 3 or routed.shape[0] == 1 else routed
    return RouteFragment(
        routes=experts,
        encoding=routed_encoding,
        extras_metadata_json=_row_text(row, ROUTED_EXTRAS_METADATA_FIELD).encode(
            "utf-8"
        ),
    )


def _row_scalar_int(row: Any, field_name: str) -> int:
    """Read one required scalar from a single-row TQ result."""
    value = row[field_name]
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"staging field {field_name!r} must be a tensor, got {type(value).__name__}"
        )
    integer_dtypes = {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }
    if value.dtype not in integer_dtypes:
        raise TypeError(
            f"staging field {field_name!r} must use an integer dtype, got {value.dtype}"
        )
    tensor = value[0] if value.dim() > 1 or value.numel() > 1 else value
    flattened = tensor.reshape(-1)
    if flattened.numel() != 1:
        raise ValueError(
            f"staging field {field_name!r} must contain one scalar, got "
            f"shape {tuple(value.shape)}"
        )
    return int(flattened[0].item())


def _row_scalar_bool(row: Any, field_name: str) -> bool:
    """Read one required bool flag from a single-row TQ result."""
    value = row[field_name]
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"staging field {field_name!r} must be a tensor, got {type(value).__name__}"
        )
    if value.dtype is not torch.bool:
        raise TypeError(
            f"staging field {field_name!r} must use torch.bool, got {value.dtype}"
        )
    flattened = value.reshape(-1)
    if flattened.numel() != 1:
        raise ValueError(
            f"staging field {field_name!r} must contain one flag, got "
            f"shape {tuple(value.shape)}"
        )
    return bool(flattened[0].item())


def _row_media_item_sizes(row: Any) -> MediaItemSizes:
    """The ``(height, width)`` rows of each item one media-enabled row staged.

    Item boundaries come from ``media_item_sizes``, shared with the Megatron
    stager's slicing.

    Raises:
        ValueError: ``num_frames`` does not tile the ``imgs_sizes`` rows.
    """
    if not _row_scalar_bool(row, MEDIA_PRESENT_FIELD):
        return ()
    return media_item_sizes(
        row[MEDIA_IMGS_SIZES_FIELD],
        row[MEDIA_NUM_FRAMES_FIELD]
        if _row_scalar_bool(row, MEDIA_HAS_FRAMES_FIELD)
        else None,
    )
