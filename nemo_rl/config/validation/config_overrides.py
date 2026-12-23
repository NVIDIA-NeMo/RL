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

from typing import Any, cast

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.models.generation.vllm.config import VllmConfig, resolve_vllm_video_config


def apply_vllm_video_overrides(
    config: dict[str, Any], *, entrypoint: EntryPoint
) -> None:
    """Share vLLM video sampling settings across the tokenizer, datasets and requests."""
    if entrypoint not in (EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER):
        return

    policy = config.get("policy")
    if not isinstance(policy, dict):
        return

    generation = policy.get("generation")
    if not isinstance(generation, dict) or generation.get("backend") != "vllm":
        return
    vllm = generation.get("vllm_cfg")
    if not isinstance(vllm, dict):
        return
    video = resolve_vllm_video_config(cast(VllmConfig, generation))
    if video is None:
        return

    # Keep the normalized settings serializable by OmegaConf and Ray.
    vllm["video"] = video.model_dump()

    tokenizer = policy.get("tokenizer")
    if isinstance(tokenizer, dict):
        tokenizer_video = tokenizer.setdefault("video", {})
        if isinstance(tokenizer_video, dict):
            tokenizer_video["num_frames"] = video.num_frames

    # TODO(rohitrango): Let ProcessorInterface materialize model-specific data keys.
    data = config.get("data")
    if isinstance(data, dict):
        if data.get("default") is None:
            data["default"] = {}
        data_default = data["default"]
        if isinstance(data_default, dict):
            data_default.update(
                num_frames=video.num_frames,
                video_sampling_style=video.sampling_style,
                video_temporal_patch_size=video.temporal_patch_size,
            )

    vllm_kwargs = generation.get("vllm_kwargs")
    if isinstance(vllm_kwargs, dict):
        limit = vllm_kwargs.get("limit_mm_per_prompt")
        if isinstance(limit, dict) and isinstance(limit.get("video"), dict):
            limit["video"]["num_frames"] = video.num_frames

        # VideoMediaIO otherwise uses its own 32-frame default.
        media_io = vllm_kwargs.setdefault("media_io_kwargs", {})
        if isinstance(media_io, dict):
            video_io = media_io.setdefault("video", {})
            if isinstance(video_io, dict):
                video_io["num_frames"] = video.num_frames


def apply_data_overrides(config: dict[str, Any]) -> None:
    """Fill missing train and validation dataset fields from data.default."""
    data = config.get("data")
    if not isinstance(data, dict) or data.get("backend") == "energon":
        return

    data_default = data.get("default")
    if not isinstance(data_default, dict):
        return

    for split in ("train", "validation"):
        datasets = data.get(split)
        for dataset in datasets if isinstance(datasets, list) else [datasets]:
            if not isinstance(dataset, dict):
                continue
            for key, value in data_default.items():
                dataset.setdefault(key, value)


def apply_config_overrides(config: dict[str, Any], *, entrypoint: EntryPoint) -> None:
    """Apply overrides in place so all checks see the same effective settings.

    Define a separate apply_<feature>_overrides function for each independent
    override and call it once here. Keep the conditions for applying the
    override inside that function.
    """
    apply_vllm_video_overrides(config, entrypoint=entrypoint)
    apply_data_overrides(config)
