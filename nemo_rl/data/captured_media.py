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
"""vLLM media extraction and placeholder remapping for shared token capture.

Pixels use the same packed ``imgs`` bundle as Megatron inference. Only the
small ``media_spans`` extras are vLLM-specific: they restore placeholder
positions when expanded-token history is spliced into a rendered prompt.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import torch

from nemo_rl.experience.route_assembly import verify_route_fragment_integrity

if TYPE_CHECKING:
    from nemo_rl.data_plane.tq_token_sink import FetchedStagedCall, StagedMediaTensors
    from nemo_rl.models.generation.openai_server_utils import PrefixSplice

# HF processor class name -> media capture family. The driver picks the family
# from the run's processor and passes it to the serving workers, which only
# confirm that the engine built the matching processor. This answers a different
# question from multimodal_utils.uses_image_placeholder (does the processor
# expand image placeholders in __call__), so the two lists are kept apart.
#   "omni":    Nemotron VL / Omni (vLLM's dynamic-resolution tiler)
#   "pixtral": Mistral3 (vLLM's Mistral3 / Pixtral processor)
_MEDIA_CAPTURE_FAMILY_BY_PROCESSOR: dict[str, str] = {
    "NemotronNanoVLV2Processor": "omni",
    "NemotronH_Nano_Omni_Reasoning_V3Processor": "omni",
    "NemotronH_Omni_Reasoning_V3Processor": "omni",
    "NemotronH_Super_Omni_Reasoning_V3Processor": "omni",
    "PixtralProcessor": "pixtral",
}
MEDIA_CAPTURE_FAMILIES = frozenset(_MEDIA_CAPTURE_FAMILY_BY_PROCESSOR.values())


def media_capture_family(processor: Any) -> str | None:
    """Return the media capture family for a run's HF processor.

    Args:
        processor: The run's HF processor.

    Returns:
        ``"omni"`` or ``"pixtral"``, or ``None`` when token capture cannot stage
        this processor's media.
    """
    return _MEDIA_CAPTURE_FAMILY_BY_PROCESSOR.get(type(processor).__name__)


class MediaCaptureRejected(ValueError):
    """A captured call's media cannot be staged; the request is rejected before inference.

    ``code`` is a stable, machine-readable reason surfaced in the HTTP 400
    body and the worker log. ``retained_media_changed`` marks a retained
    image or video whose geometry, placeholder tokens, or processed pixels differ from the
    staged occurrence (e.g. vLLM re-tiled it under a tighter token budget);
    every other capture-time validation failure uses ``media_capture_rejected``.
    """

    def __init__(self, message: str, *, code: str = "media_capture_rejected") -> None:
        super().__init__(message)
        self.code = code


def _token_digest(tokens: list[int]) -> str:
    return hashlib.sha256(
        json.dumps(tokens, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class CapturedMediaItem:
    """One new placeholder occurrence in the expanded token sequence."""

    modality: Literal["image", "video"]
    placeholder_offset: int
    placeholder_length: int
    placeholder_digest: str
    token_id: int
    embedding_spans: tuple[tuple[int, int], ...]
    imgs_sizes: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if (
            self.modality not in ("image", "video")
            or type(self.placeholder_offset) is not int
            or self.placeholder_offset < 0
            or type(self.placeholder_length) is not int
            or self.placeholder_length <= 0
            or type(self.token_id) is not int
            or self.token_id < 0
            or len(self.placeholder_digest) != 64
            or not self.embedding_spans
            or not self.imgs_sizes
            or any(
                len(size) != 2 or any(type(v) is not int or v <= 0 for v in size)
                for size in self.imgs_sizes
            )
        ):
            raise MediaCaptureRejected("Malformed media placeholder metadata")
        previous_end = self.placeholder_offset
        for start, length in self.embedding_spans:
            if (
                type(start) is not int
                or type(length) is not int
                or start < previous_end
                or length <= 0
                or start + length > self.end
            ):
                raise MediaCaptureRejected("Invalid media embedding span")
            previous_end = start + length

    @property
    def end(self) -> int:
        return self.placeholder_offset + self.placeholder_length

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["embedding_spans"] = [list(span) for span in self.embedding_spans]
        value["imgs_sizes"] = [list(size) for size in self.imgs_sizes]
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CapturedMediaItem:
        fields = dict(value)
        fields["embedding_spans"] = tuple(
            tuple(span) for span in fields["embedding_spans"]
        )
        fields["imgs_sizes"] = tuple(tuple(size) for size in fields["imgs_sizes"])
        return cls(**fields)

    def verify_tokens(self, tokens: list[int], *, origin: int) -> None:
        start, end = self.placeholder_offset - origin, self.end - origin
        if (
            start < 0
            or end > len(tokens)
            or _token_digest(tokens[start:end]) != self.placeholder_digest
        ):
            raise MediaCaptureRejected(
                "Media placeholder does not match the exact carried prompt"
            )
        for offset, length in self.embedding_spans:
            if any(
                t != self.token_id
                for t in tokens[offset - origin : offset - origin + length]
            ):
                raise MediaCaptureRejected(
                    "Media embeddings do not match the exact carried prompt"
                )


@dataclass(frozen=True)
class CapturedMedia:
    """New placeholder metadata and owned tensors for the common staging sink.

    ``tensor_digests`` fingerprints ``tensors`` (see ``media_tensor_digests``)
    when generation-prefix cuts are on. A media bundle restored from a prefix
    row carries the staged digests and no tensors.
    """

    items: tuple[CapturedMediaItem, ...]
    tensors: dict[str, torch.Tensor] | None
    tensor_digests: dict[str, dict[str, Any]] | None = None


# Generation-prefix extras key for the call's tensor digests. Prefix rows store
# these instead of the pixels: a restore reprocesses the media anyway and only
# has to prove it produced the bytes the interrupted call staged.
MEDIA_TENSOR_DIGESTS_FIELD = "media_tensor_digests"


def media_tensor_digests(
    tensors: Mapping[str, torch.Tensor] | None,
) -> dict[str, dict[str, Any]]:
    """Fingerprint each media tensor by its dtype, shape, and raw bytes."""
    digests: dict[str, dict[str, Any]] = {}
    for name, value in sorted((tensors or {}).items()):
        tensor = value.detach().cpu().contiguous()
        raw = tensor.reshape(-1).view(torch.uint8).numpy()
        digests[name] = {
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return digests


def verify_restored_media(captured: CapturedMedia, restored: CapturedMedia) -> None:
    """Require reprocessed media to match what an interrupted call staged.

    Args:
        captured: The media just reprocessed from the resumed request.
        restored: The items and tensor digests read from the call's first
            generation-prefix row.

    Raises:
        MediaCaptureRejected: ``retained_media_changed`` when the items or
            any tensor's dtype, shape, or bytes differ.
    """
    current = captured.tensor_digests or {}
    staged = restored.tensor_digests or {}
    if captured.items != restored.items or current != staged:
        # Name what differs, so a rejection can be triaged from the log.
        changed = sorted(
            name
            for name in current.keys() | staged.keys()
            if current.get(name) != staged.get(name)
        )
        raise MediaCaptureRejected(
            "Restored generation media differs from reprocessed input "
            f"(items equal: {captured.items == restored.items}; "
            f"changed tensors: {changed})",
            code="retained_media_changed",
        )


def verified_media_items(call: FetchedStagedCall) -> tuple[CapturedMediaItem, ...]:
    """Authenticate a vLLM call's new occurrences before using their layout.

    Token/lineage verification stays with the shared capture verifier. Extras
    have a separate commitment, including routes when present, which their
    media consumer must check even when route replay is disabled.
    """
    # Gym is optional outside captured-rollout paths.
    from nemo_gym.token_id_capture.adapters.vllm import MEDIA_SPANS_FIELD
    from nemo_gym.token_id_capture.staging.digest import compute_extras_digest

    snapshot = call.snapshot
    if call.routed_len:
        integrity = (
            call.fragment is not None
            and verify_route_fragment_integrity(
                call.fragment,
                extras_digest_version=snapshot.extras_digest_version,
                expected_extras_digest=snapshot.extras_digest,
            )
            and json.loads(call.fragment.extras_metadata_json) == call.extras
        )
    else:
        integrity = compute_extras_digest(call.extras) == snapshot.extras_digest
    if not integrity:
        raise MediaCaptureRejected("Media extras commitment mismatch")
    spans = (call.extras or {}).get(MEDIA_SPANS_FIELD)
    if not isinstance(spans, list) or any(
        not isinstance(value, dict) for value in spans
    ):
        raise MediaCaptureRejected("Missing or malformed captured media spans")
    items = tuple(CapturedMediaItem.from_dict(value) for value in spans)
    if bool(items) != call.media_present:
        raise MediaCaptureRejected("Media presence disagrees with captured occurrences")
    modalities = {item.modality for item in items}
    if len(modalities) > 1 or call.media_has_frames != (modalities == {"video"}):
        raise MediaCaptureRejected(
            "Media frame flags disagree with captured occurrences"
        )
    carry_len = next(
        (i for i, mask in enumerate(snapshot.token_mask_delta) if mask == 1.0),
        snapshot.delta_len,
    )
    prompt_tokens = snapshot.token_ids_delta[:carry_len]
    previous_end = snapshot.prev_len
    for item in items:
        if (
            item.placeholder_offset < previous_end
            or item.end > snapshot.prev_len + carry_len
        ):
            raise MediaCaptureRejected("Media span lies outside the new carried prompt")
        if item.modality == "image" and len(item.imgs_sizes) != 1:
            raise MediaCaptureRejected(
                "Image occurrence must have exactly one geometry"
            )
        item.verify_tokens(prompt_tokens, origin=snapshot.prev_len)
        previous_end = item.end
    return items


def verify_media_geometry(
    items: tuple[CapturedMediaItem, ...], media: StagedMediaTensors
) -> None:
    """Bind the validated tensor bundle to authenticated occurrence geometry."""
    sizes = [list(size) for item in items for size in item.imgs_sizes]
    if media.imgs_sizes.tolist() != sizes:
        raise MediaCaptureRejected(
            "Media tensor geometry disagrees with captured occurrences"
        )
    expected_frames = [
        len(item.imgs_sizes) for item in items if item.modality == "video"
    ]
    actual_frames = media.num_frames.tolist() if media.num_frames is not None else []
    if actual_frames != expected_frames:
        raise MediaCaptureRejected(
            "Media frame counts disagree with captured occurrences"
        )


@dataclass(frozen=True)
class MediaColumnSpec:
    """The geometry of the pixel column a media-capture run publishes.

    Reported by the serving worker that pins the staging column (it alone
    knows the vision encoder's weight dtype and the model patch size) and
    handed to the reassembler, which needs it to mint zero-row media for a
    group in which no rollout carried media: those rows must land in the
    trainer partition with the same dtype and patch width as media rows, or
    TransferQueue sees a second dtype on the field.
    """

    pixel_dtype: torch.dtype
    patch_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.pixel_dtype, torch.dtype):
            raise TypeError(
                f"pixel_dtype must be a torch.dtype, got {type(self.pixel_dtype).__name__}"
            )
        if type(self.patch_size) is not int or self.patch_size <= 0:
            raise ValueError(
                f"patch_size must be a positive int, got {self.patch_size!r}"
            )

    @property
    def pixel_feature_dim(self) -> int:
        """Width of one packed patch row: ``3 * P * P`` (see ``pack_images``)."""
        return 3 * self.patch_size**2


def _geometry_tensor(value: Any) -> torch.Tensor:
    tensor = torch.as_tensor(value)
    if (
        tensor.dtype not in (torch.int32, torch.int64)
        or bool((tensor <= 0).any())
        or bool((tensor > torch.iinfo(torch.int32).max).any())
    ):
        raise MediaCaptureRejected("Omni media geometry requires positive int32 values")
    return tensor.to(dtype=torch.int32)


def pack_images(
    pixels: torch.Tensor, sizes: torch.Tensor, *, patch_size: int
) -> torch.Tensor:
    """Losslessly match Bridge Omni's dynamic-image patch layout.

    This only rearranges processed pixels, preserving dtype and values. Frames
    remain in order and their temporal grouping travels separately in num_frames.

    Mirrors ``NemotronOmniModel._patchify_dynamic_images`` in Megatron-Bridge
    (the vLLM worker env has no Bridge);
    ``test_captured_media_pack_images_matches_bridge_patchify`` (mcore lane)
    guards the two against drift.
    """
    if (
        patch_size <= 0
        or pixels.ndim != 4
        or pixels.shape[1] != 3
        or pixels.shape[0] != sizes.shape[0]
    ):
        raise MediaCaptureRejected(
            "Omni capture requires [frames, 3, height, width] pixels"
        )
    patches = []
    for image, (height, width) in zip(pixels, sizes.tolist(), strict=True):
        if (
            height > image.shape[-2]
            or width > image.shape[-1]
            or height % patch_size
            or width % patch_size
        ):
            raise MediaCaptureRejected("Image geometry does not match the patch layout")
        patch = image[:, :height, :width].reshape(
            3, height // patch_size, patch_size, width // patch_size, patch_size
        )
        patches.append(patch.permute(1, 3, 0, 2, 4).reshape(-1, 3 * patch_size**2))
    return torch.cat(patches, dim=0).unsqueeze(0)


def _processed_omni_tensors(
    data: dict[str, Any], modality: str, *, patch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if data.get("num_tiles") is not None:
        raise MediaCaptureRejected("Omni capture does not support static num_tiles")
    if modality == "video":
        pixels = data.get("pixel_values_flat_video")
        if not isinstance(pixels, torch.Tensor) or pixels.ndim != 4:
            raise MediaCaptureRejected("Video capture requires processed frame pixels")
        count = _geometry_tensor(data["video_num_patches"]).reshape(-1)
        if count.shape != (1,) or int(count[0]) != pixels.shape[0]:
            raise MediaCaptureRejected(
                "Video frame count disagrees with processed pixels"
            )
        sizes = torch.tensor(
            [list(pixels.shape[-2:])] * pixels.shape[0], dtype=torch.int32
        )
    else:
        pixels = data.get("pixel_values_flat")
        if not isinstance(pixels, torch.Tensor) or pixels.ndim not in (2, 3):
            raise MediaCaptureRejected("Image capture requires processed CHW pixels")
        sizes = _geometry_tensor(data["imgs_sizes"])
        if pixels.ndim == 2:
            # vLLM 0.35 hands over the image already in pack_images' layout:
            # [(height / patch) * (width / patch), 3 * patch * patch].
            if tuple(sizes.shape) != (2,) or any(
                side % patch_size for side in sizes.tolist()
            ):
                raise MediaCaptureRejected(
                    "Image geometry does not match the patch layout"
                )
            height, width = sizes.tolist()
            expected = (
                (height // patch_size) * (width // patch_size),
                3 * patch_size**2,
            )
            if tuple(pixels.shape) != expected:
                raise MediaCaptureRejected(
                    "Image geometry does not match the patch layout"
                )
            if pixels.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise MediaCaptureRejected("Unsupported processed pixel dtype")
            return pixels.unsqueeze(0), sizes.unsqueeze(0)
        if tuple(sizes.shape) != (2,) or sizes.tolist() != list(pixels.shape[-2:]):
            raise MediaCaptureRejected("Image capture requires exact CHW/HW geometry")
        pixels, sizes = pixels.unsqueeze(0), sizes.unsqueeze(0)
    if pixels.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise MediaCaptureRejected("Unsupported processed pixel dtype")
    return pack_images(pixels, sizes, patch_size=patch_size), sizes


def _processed_pixtral_tensors(
    data: dict[str, Any],
    modality: str,
    *,
    patch_size: int,
    pixel_dtype: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack one Pixtral image (vLLM's Mistral3 processor) in Omni's patch layout.

    vLLM's Mistral3 processor keeps one ``pixel_values`` tensor per image,
    already cropped to the image's processed size, so the geometry is the
    tensor's own ``[H, W]``. The processor emits float32 and the engine casts
    to the model dtype inside the vision tower, so the pixels are cast to
    ``pixel_dtype`` (the staging column's pinned dtype) here instead of being
    staged in a second dtype. The packed layout is the one
    ``nemo_rl.data.multimodal_utils._patchify_segments`` produces.
    """
    if modality != "image":
        raise MediaCaptureRejected("Pixtral token capture supports images only")
    pixels = data.get("pixel_values")
    if not isinstance(pixels, torch.Tensor) or pixels.ndim != 3 or pixels.shape[0] != 3:
        raise MediaCaptureRejected(
            "Pixtral image capture requires processed [3, H, W] pixels"
        )
    if pixels.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise MediaCaptureRejected("Unsupported processed pixel dtype")
    if pixel_dtype is not None and pixels.dtype != pixel_dtype:
        pixels = pixels.to(pixel_dtype)
    sizes = torch.tensor([list(pixels.shape[-2:])], dtype=torch.int32)
    return pack_images(pixels.unsqueeze(0), sizes, patch_size=patch_size), sizes


def capture_processed_media(
    engine_prompt: dict[str, Any],
    *,
    prev_len: int,
    retained: tuple[CapturedMediaItem, ...] = (),
    splice: PrefixSplice | None = None,
    image_token_id: int | None = None,
    patch_size: int | None = None,
    retained_tensors: tuple[StagedMediaTensors, ...] | None = None,
    media_family: str = "omni",
    cast_pixel_dtype: torch.dtype | None = None,
    spatial_merge_size: int | None = None,
) -> CapturedMedia:
    """Validate retained media and capture only newly appended occurrences.

    Framework-owned continuations also compare processed tensors with their
    staged predecessors before reusing them in a shared training segment.

    ``media_family`` is ``"omni"`` (Nemotron Omni dynamic tiler) or
    ``"pixtral"`` (vLLM's Mistral3 / Pixtral processor). Pixtral images are
    rows of image tokens, each row ended by a break token and the last by an
    end token, so an image has one embedding run per row;
    ``spatial_merge_size`` lets the embedding count be checked against the
    image geometry. ``cast_pixel_dtype`` (Pixtral only) is the staging
    column's pinned pixel dtype.
    """
    if media_family not in MEDIA_CAPTURE_FAMILIES:
        raise MediaCaptureRejected(f"Unsupported media family {media_family!r}")
    tokens = engine_prompt["prompt_token_ids"]
    placeholders = engine_prompt.get("mm_placeholders") or {}
    kwargs = engine_prompt.get("mm_kwargs") or {}
    if (set(placeholders) | set(kwargs)) - {"image", "video"}:
        raise MediaCaptureRejected(
            "Omni token capture supports images and native video only"
        )
    occurrences: list[tuple[int, Literal["image", "video"], Any, Any]] = []
    modalities: tuple[Literal["image"], Literal["video"]] = ("image", "video")
    for modality in modalities:
        spans, items = placeholders.get(modality, []), kwargs.get(modality, [])
        if len(spans) != len(items):
            raise MediaCaptureRejected(
                "Media placeholders and processor occurrences disagree"
            )
        occurrences.extend(
            (span.offset, modality, span, item)
            for span, item in zip(spans, items, strict=True)
        )
    occurrences.sort(key=lambda occurrence: occurrence[0])
    if len({modality for _, modality, _, _ in occurrences}) > 1:
        raise MediaCaptureRejected(
            "Shared media capture currently requires image-only or video-only conversations"
        )
    if occurrences and (patch_size is None or patch_size <= 0):
        raise MediaCaptureRejected("Media capture requires the model patch size")
    added, seen, packed, sizes_parts, frame_counts = [], [], [], [], []
    corrected = {name: [] for name in placeholders}
    previous_end = 0
    pixel_dtype = None
    for _, occurrence_modality, span, item in occurrences:
        modality: Literal["image", "video"] = occurrence_modality
        if item is None:
            raise MediaCaptureRejected(
                "Media capture requires processor data, not cache references"
            )
        if (
            type(span.offset) is not int
            or type(span.length) is not int
            or span.offset < previous_end
            or span.length <= 0
            or span.offset + span.length > len(tokens)
        ):
            raise MediaCaptureRejected("Invalid media placeholder range")
        previous_end = span.offset + span.length
        data = item.get_data()
        assert patch_size is not None
        if media_family == "pixtral":
            patches, sizes = _processed_pixtral_tensors(
                data, modality, patch_size=patch_size, pixel_dtype=cast_pixel_dtype
            )
        else:
            patches, sizes = _processed_omni_tensors(
                data, modality, patch_size=patch_size
            )
        if pixel_dtype is not None and pixel_dtype != patches.dtype:
            raise MediaCaptureRejected("Media tensor dtypes changed within a call")
        pixel_dtype = patches.dtype
        packed.append(patches)
        sizes_parts.append(sizes)
        frame_counts.append(sizes.shape[0])
        local_tokens = tokens[span.offset : previous_end]
        if modality == "video":
            if image_token_id is None:
                raise MediaCaptureRejected(
                    "Native video capture requires the image-context token ID"
                )
            token_id = image_token_id
            positions = [i for i, token in enumerate(local_tokens) if token == token_id]
        else:
            positions = list(range(span.length))
            if span.is_embed is not None:
                if span.is_embed.dtype != torch.bool or tuple(span.is_embed.shape) != (
                    span.length,
                ):
                    raise MediaCaptureRejected("Invalid image embedding mask")
                positions = span.is_embed.nonzero().flatten().tolist()
            if media_family == "pixtral":
                if image_token_id is None:
                    raise MediaCaptureRejected(
                        "Pixtral image capture requires the image token ID"
                    )
                if span.is_embed is None:
                    positions = [
                        i
                        for i, token in enumerate(local_tokens)
                        if token == image_token_id
                    ]
                if not positions or local_tokens[positions[0]] != image_token_id:
                    raise MediaCaptureRejected("Invalid media embedding tokens")
                if spatial_merge_size is not None:
                    height, width = (int(v) for v in sizes.reshape(-1, 2)[0].tolist())
                    cell = patch_size * spatial_merge_size
                    if (
                        height % cell
                        or width % cell
                        or len(positions) != (height // cell) * (width // cell)
                    ):
                        raise MediaCaptureRejected(
                            "Image embedding count disagrees with the image geometry"
                        )
            elif not positions or positions != list(
                range(positions[0], positions[-1] + 1)
            ):
                raise MediaCaptureRejected(
                    "Image capture requires contiguous image embedding positions"
                )
            token_id = local_tokens[positions[0]]
            if data.get("num_tokens_per_image") is not None and int(
                data["num_tokens_per_image"]
            ) != len(positions):
                raise MediaCaptureRejected("Image embedding count changed")
        if not positions or any(local_tokens[i] != token_id for i in positions):
            raise MediaCaptureRejected("Invalid media embedding tokens")
        offset = span.offset
        if splice is not None:
            if span.offset + span.length <= splice.template_cut_start:
                if len(seen) >= len(retained):
                    raise MediaCaptureRejected(
                        "Rendered prefix has an unexpected media occurrence"
                    )
                offset = retained[len(seen)].placeholder_offset
            elif span.offset >= splice.template_cut_start:
                offset = splice.model_cut_end + span.offset - splice.template_cut_start
            else:
                raise MediaCaptureRejected(
                    "Media placeholder crosses the token splice boundary"
                )
        runs = []
        for position in positions:
            if runs and runs[-1][0] + runs[-1][1] == offset + position:
                runs[-1] = (runs[-1][0], runs[-1][1] + 1)
            else:
                runs.append((offset + position, 1))
        captured = CapturedMediaItem(
            modality,
            offset,
            span.length,
            _token_digest(local_tokens),
            token_id,
            tuple(runs),
            tuple(tuple(size) for size in sizes.tolist()),
        )
        captured.verify_tokens(
            splice.token_ids if splice is not None else tokens, origin=0
        )
        if offset < prev_len < captured.end:
            raise MediaCaptureRejected(
                "Media placeholder crosses the captured prefix boundary"
            )
        if captured.end <= prev_len:
            if len(seen) >= len(retained) or captured != retained[len(seen)]:
                raise MediaCaptureRejected(
                    "Retained media geometry or tokens changed",
                    code="retained_media_changed",
                )
            seen.append(captured)
        else:
            added.append(captured)
        corrected[modality].append(replace(span, offset=offset))
    if tuple(seen) != retained:
        raise MediaCaptureRejected("Rendered prefix dropped captured media")
    tensors = None
    if packed:
        if retained_tensors is not None:
            assert patch_size is not None
            full = {
                "imgs": torch.cat(packed, dim=1),
                "imgs_sizes": torch.cat(sizes_parts, dim=0),
            }
            if occurrences[0][1] == "video":
                full["num_frames"] = torch.tensor(frame_counts, dtype=torch.int32)
            # Existing TQ media bundles are ordered along the accepted chain.
            # Compare without concatenating another copy of historical pixels.
            offsets = {name: 0 for name in full}
            for part in retained_tensors:
                for name, current in full.items():
                    previous = getattr(part, name)
                    if previous is None:
                        raise MediaCaptureRejected(
                            "Retained media tensor fields changed"
                        )
                    axis = 1 if name == "imgs" else 0
                    length = previous.shape[axis]
                    start = offsets[name]
                    actual = current.narrow(axis, start, length).detach().cpu()
                    if actual.dtype != previous.dtype or not torch.equal(
                        actual, previous
                    ):
                        raise MediaCaptureRejected(
                            "Retained processed media changed",
                            code="retained_media_changed",
                        )
                    offsets[name] += length
            frame_count = sum(len(item.imgs_sizes) for item in retained)
            patch_count = sum(
                h * w // (patch_size * patch_size)
                for item in retained
                for h, w in item.imgs_sizes
            )
            if offsets["imgs_sizes"] != frame_count or offsets["imgs"] != patch_count:
                raise MediaCaptureRejected(
                    "Retained media tensors do not cover the captured prefix"
                )
            if "num_frames" in offsets and offsets["num_frames"] != len(retained):
                raise MediaCaptureRejected(
                    "Retained video tensors do not cover the captured prefix"
                )
        # Retained occurrences precede all new ones. Reuse the foundation's
        # per-occurrence slicing rather than infer boundaries from packed data.
        new = slice(len(retained), None)
        if packed[new]:
            delta = {
                "imgs": torch.cat(packed[new], dim=1),
                "imgs_sizes": torch.cat(sizes_parts[new], dim=0),
            }
            if occurrences[0][1] == "video":
                delta["num_frames"] = torch.tensor(frame_counts[new], dtype=torch.int32)
            tensors = {
                name: tensor.detach().cpu().clone() for name, tensor in delta.items()
            }
        engine_prompt["mm_placeholders"] = corrected
    return CapturedMedia(tuple(added), tensors)
