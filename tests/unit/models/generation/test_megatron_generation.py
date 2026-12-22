# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import contextlib
import gc
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import ray
import torch

import nemo_rl.models.policy.lm_policy as lm_policy
from nemo_rl.algorithms.grpo import refit_policy_generation
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data.multimodal_utils import PackedTensor
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.generation.megatron import MegatronGeneration, megatron_generation
from nemo_rl.models.generation.megatron.config import (
    MediaPromptSpecOverrides,
    MultimodalPromptConfigOverrides,
    dedicated_inference_megatron_cfg,
    merged_inference_megatron_cfg,
    resolve_refit_execution_batch_bytes,
)
from nemo_rl.models.generation.megatron.megatron_worker import MegatronGenerationMixin
from nemo_rl.models.generation.megatron.utils import (
    build_prompt_and_multimodal_data,
    sample_vision_tensors,
)
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.draft_config import Eagle3DraftConfig
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.weight_sync.megatron_weight_synchronizer import (
    MegatronWeightSynchronizer,
)
from nemo_rl.weight_sync.membership import RefitMembership
from tests.unit.test_utils import SimpleLossFn

model_name = "Qwen/Qwen3-0.6B"


def _master_config_for_megatron_validation(
    policy_config: PolicyConfig, data: dict
) -> SimpleNamespace:
    return SimpleNamespace(
        policy=policy_config,
        data=data,
        async_rl=SimpleNamespace(
            recompute_kv_cache_after_weight_updates=False,
            generation_fleet_health=SimpleNamespace(enabled=False),
        ),
    )


@pytest.mark.mcore
def test_nemotron_video_style_does_not_materialize_megatron_prompt_contract() -> None:
    config = deepcopy(basic_megatron_test_config)
    mcore_config = config["generation"]["mcore_generation_config"]
    mcore_config["multimodal_prompt_config"] = {
        "video_spec": {"model_token": "<video>"}
    }
    master_config = _master_config_for_megatron_validation(
        config,
        {
            "default": {"video_sampling_style": "nemotron_vl"},
            "train": {"video_sampling_style": None},
            "validation": {"video_sampling_style": None},
        },
    )

    MegatronGeneration.validate_settings(master_config)

    assert mcore_config["multimodal_prompt_config"]["video_spec"] == {
        "model_token": "<video>",
    }


@pytest.mark.mcore
def test_nemotron_video_style_accepts_explicit_megatron_prompt_contract() -> None:
    config = deepcopy(basic_megatron_test_config)
    config["generation"]["mcore_generation_config"]["multimodal_prompt_config"] = {
        "video_spec": {"expansion_mode": "single"}
    }
    master_config = _master_config_for_megatron_validation(
        config, {"default": {"video_sampling_style": "nemotron_vl"}}
    )

    MegatronGeneration.validate_settings(master_config)

    assert config["generation"]["mcore_generation_config"]["multimodal_prompt_config"][
        "video_spec"
    ] == {"expansion_mode": "single"}


@pytest.mark.mcore
@pytest.mark.parametrize(
    ("overrides_cls", "mcore_cls_name"),
    [
        (MediaPromptSpecOverrides, "MediaPromptSpec"),
        (MultimodalPromptConfigOverrides, "MultimodalPromptConfig"),
    ],
)
def test_prompt_config_overrides_match_mcore_fields(
    overrides_cls: type, mcore_cls_name: str
) -> None:
    import dataclasses

    import megatron.core.inference.config as mcore_inference_config

    mcore_cls = getattr(mcore_inference_config, mcore_cls_name)
    assert set(overrides_cls.model_fields) == {
        field.name for field in dataclasses.fields(mcore_cls)
    }


@pytest.mark.mcore
def test_split_video_styles_do_not_override_explicit_inference_prompt_config() -> None:
    config = deepcopy(basic_megatron_test_config)
    mcore_config = config["generation"]["mcore_generation_config"]
    mcore_config["multimodal_prompt_config"] = {
        "video_spec": {"expansion_mode": "single"}
    }
    master_config = _master_config_for_megatron_validation(
        config,
        {
            "default": {},
            "train": {"video_sampling_style": "nemotron_vl"},
            "validation": {"video_sampling_style": "nemotron_vl"},
        },
    )

    MegatronGeneration.validate_settings(master_config)

    assert mcore_config["multimodal_prompt_config"]["video_spec"] == {
        "expansion_mode": "single"
    }


@pytest.mark.mcore
@pytest.mark.parametrize(
    ("pixels", "preprocess_mode", "expected_shape"),
    [
        (torch.ones(3, 32, 32), None, (1, 3, 32, 32)),
        (torch.ones(1, 4, 768), "patchify", (1, 4, 768)),
    ],
)
def test_sample_vision_tensors_preserves_patchified_shape(
    pixels: torch.Tensor,
    preprocess_mode: str | None,
    expected_shape: tuple[int, ...],
) -> None:
    data = {
        "pixel_values": PackedTensor(
            [pixels],
            dim_to_pack=0,
            preprocess_mode=preprocess_mode,
            preprocess_kwargs={"patch_dim": 16} if preprocess_mode else None,
        ),
        "imgs_sizes": PackedTensor([torch.tensor([32, 32])], dim_to_pack=0),
    }

    images, image_sizes, num_frames = sample_vision_tensors(data, 0)

    assert images.shape == expected_shape
    assert image_sizes.shape == (1, 2)
    assert num_frames is None


@pytest.mark.mcore
def test_mxfp8_skip_weight_load_defers_http_server_until_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP URLs must not force engine init before MXFP8 refit buffers exist."""
    config = deepcopy(basic_megatron_test_config)
    config["generation"]["colocated"]["enabled"] = False
    config["generation"]["mcore_generation_config"]["expose_http_server"] = True
    config["generation"]["mcore_generation_config"]["fp8_cfg"] = {"enabled": True}

    prepare_for_generation = MagicMock()
    monkeypatch.setattr(lm_policy, "Policy", MagicMock())
    monkeypatch.setattr(
        MegatronGeneration, "init_cluster_placement_groups", MagicMock()
    )
    monkeypatch.setattr(
        MegatronGeneration, "prepare_for_generation", prepare_for_generation
    )

    generation = MegatronGeneration(
        config=config,
        tokenizer=MagicMock(),
        cluster=MagicMock(),
        skip_weight_load=True,
    )

    prepare_for_generation.assert_not_called()
    assert generation.dp_openai_server_base_urls == []
    assert lm_policy.Policy.call_args.kwargs["is_refit_destination"] is True


@pytest.mark.mcore
def test_nccl_m2n_refit_backend_requires_non_colocated_generation() -> None:
    config = deepcopy(basic_megatron_test_config)
    config["generation"]["colocated"]["enabled"] = True
    config["generation"]["refit_transport"] = "mcore"
    config["generation"]["mcore_generation_config"]["refit_backend"] = "nccl_m2n"

    with pytest.raises(ValueError, match="only supported with non-colocated"):
        MegatronGeneration(
            config=config,
            tokenizer=MagicMock(),
            policy=MagicMock(),
        )


@pytest.mark.mcore
def test_null_refit_transport_selects_packed_collective() -> None:
    config = deepcopy(basic_megatron_test_config)
    config["generation"]["refit_transport"] = None
    config["generation"]["mcore_generation_config"]["refit_backend"] = None

    generation = MegatronGeneration(
        config=config,
        tokenizer=MagicMock(),
        policy=MagicMock(),
    )

    assert not generation.uses_native_refit


@pytest.mark.mcore
def test_native_refit_requires_explicit_backend() -> None:
    config = deepcopy(basic_megatron_test_config)
    config["generation"]["mcore_generation_config"]["refit_backend"] = None

    with pytest.raises(ValueError, match="got None"):
        MegatronGeneration(
            config=config,
            tokenizer=MagicMock(),
            policy=MagicMock(),
        )


@pytest.mark.mcore
@pytest.mark.parametrize("refit_transport", [None, "nccl_reshard"])
def test_non_native_refit_rejects_mcore_backend(refit_transport) -> None:
    config = deepcopy(basic_megatron_test_config)
    config["generation"]["refit_transport"] = refit_transport
    config["generation"]["mcore_generation_config"]["refit_backend"] = "nccl"

    with pytest.raises(ValueError, match="only read by the native MCore refit"):
        MegatronGeneration(
            config=config,
            tokenizer=MagicMock(),
            policy=MagicMock(),
        )


@pytest.mark.mcore
def test_inference_optimized_pins_generation_etp_to_one() -> None:
    """Generation-side TP>1 must stay usable for MoE.

    MCore's inference_optimized MoE layers reject a *resolved* ETP > 1, and an
    omitted ETP resolves to TP rather than 1. Pinning it here is what keeps
    TP>1 generation working.
    """
    config = deepcopy(basic_megatron_test_config)
    config["megatron_cfg"]["tensor_model_parallel_size"] = 2
    config["megatron_cfg"]["expert_tensor_parallel_size"] = 2
    config["generation"]["mcore_generation_config"]["transformer_impl"] = (
        "inference_optimized"
    )
    config["generation"]["mcore_generation_config"]["tensor_model_parallel_size"] = 2
    config["generation"]["mcore_generation_config"]["sequence_parallel"] = True
    config["generation"]["mcore_generation_config"].pop(
        "expert_tensor_parallel_size", None
    )

    merged = merged_inference_megatron_cfg(config)

    assert merged["expert_tensor_parallel_size"] == 1
    # TP>1 is preserved -- the pin narrows ETP only.
    assert merged["tensor_model_parallel_size"] == 2


@pytest.mark.mcore
def test_merged_inference_megatron_cfg_clears_freeze_params_regex() -> None:
    """Inference-only Megatron generation clears training freeze_params_regex."""
    config = deepcopy(basic_megatron_test_config)
    config["megatron_cfg"]["freeze_params_regex"] = r"\.indexer\."

    merged = merged_inference_megatron_cfg(config)

    assert merged["freeze_params_regex"] is None
    assert config["megatron_cfg"]["freeze_params_regex"] == r"\.indexer\."


@pytest.mark.mcore
def test_inference_optimized_rejects_explicit_generation_etp_above_one() -> None:
    config = deepcopy(basic_megatron_test_config)
    config["generation"]["mcore_generation_config"]["transformer_impl"] = (
        "inference_optimized"
    )
    config["generation"]["mcore_generation_config"]["sequence_parallel"] = True
    config["generation"]["mcore_generation_config"]["expert_tensor_parallel_size"] = 2

    with pytest.raises(ValueError, match="expert_tensor_parallel_size=1"):
        merged_inference_megatron_cfg(config)


@pytest.mark.mcore
@pytest.mark.parametrize("refit_transport", [None, "mcore"])
def test_megatron_generation_dispatches_refit_transport(refit_transport):
    generation = object.__new__(MegatronGeneration)
    generation.cfg = {
        "refit_transport": refit_transport,
        "mcore_generation_config": {
            "refit_backend": "gloo",
            "refit_execution_batch_bytes": 123,
        },
    }
    generation._policy = MagicMock()
    generation._owns_policy = False

    generation.init_collective("127.0.0.1", 1234, 4, train_world_size=2)
    generation.update_weights_from_collective()

    if refit_transport == "mcore":
        generation._policy.init_collective_mcore_generation.assert_called_once_with(
            "127.0.0.1",
            1234,
            4,
            rank_offset=2,
            refit_execution_batch_bytes=123,
            refit_backend="gloo",
        )
        generation._policy.swap_weights_via_reshard.assert_called_once_with(
            is_source=False
        )
        generation._policy.init_collective.assert_not_called()
    else:
        generation._policy.init_collective.assert_called_once_with(
            "127.0.0.1",
            1234,
            4,
            train_world_size=2,
            rank_offset=2,
        )
        generation._policy.worker_group.run_all_workers_single_data.assert_called_once_with(
            "update_weights_from_collective", refit_timeout_s=None
        )
        generation._policy.init_collective_mcore_generation.assert_not_called()


@pytest.mark.mcore
def test_megatron_generation_m2n_transport_uses_packed_collective_api() -> None:
    generation = object.__new__(MegatronGeneration)
    generation.cfg = {
        "refit_transport": "nccl_reshard",
        "mcore_generation_config": {
            "refit_backend": "nccl",
            "refit_execution_batch_bytes": 123,
        },
    }
    generation._policy = MagicMock()
    generation._owns_policy = False

    generation.init_collective("127.0.0.1", 1234, 4, train_world_size=2)

    assert not generation.uses_native_refit
    generation._policy.init_collective.assert_called_once_with(
        "127.0.0.1",
        1234,
        4,
        train_world_size=2,
        rank_offset=2,
    )
    generation._policy.init_collective_mcore_generation.assert_not_called()


@pytest.mark.mcore
def test_megatron_generation_uses_common_refit_worker_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workers = [MagicMock(), MagicMock()]
    generation = object.__new__(MegatronGeneration)
    generation._policy = SimpleNamespace(worker_group=SimpleNamespace(workers=workers))
    generation._owns_policy = False
    generation._refit_membership = None
    monkeypatch.setattr(megatron_generation.ray, "get", lambda refs: refs)
    refit_info = {"layer_names": [], "per_layer_params": {}}

    generation.prepare_nccl_reshard_refit_info([refit_info])
    assert generation.nccl_reshard_refit() == [
        worker.nccl_reshard_refit.remote.return_value for worker in workers
    ]

    for worker in workers:
        worker.prepare_nccl_reshard_refit_info.remote.assert_called_once_with(
            refit_info=refit_info
        )
        worker.nccl_reshard_refit.remote.assert_called_once_with(refit_timeout_s=None)


@pytest.mark.mcore
def test_megatron_generation_rebuild_dispatches_only_selected_ranks() -> None:
    workers = [MagicMock() for _ in range(3)]
    for idx, worker in enumerate(workers):
        worker.init_collective.remote.return_value = f"misc-{idx}"
        worker.init_nccl_reshard_comm_groups_generation.remote.return_value = (
            f"bulk-{idx}"
        )
        worker.nccl_reshard_refit.remote.return_value = f"refit-{idx}"

    generation = object.__new__(MegatronGeneration)
    generation._policy = SimpleNamespace(worker_group=SimpleNamespace(workers=workers))
    generation._owns_policy = False
    generation._refit_membership = None
    membership = RefitMembership(
        world_size=10,
        train_world_size=8,
        shard_prefixes={0: 0, 2: 1},
        workers_per_shard=1,
    )
    generation.set_refit_membership(membership)

    assert generation.rebuild_collective(membership, "10.0.0.1", 1234) == [
        "misc-0",
        "misc-2",
    ]
    workers[0].init_collective.remote.assert_called_once_with(
        ip="10.0.0.1",
        port=1234,
        world_size=10,
        train_world_size=8,
        rank_offset=8,
        nccl_peer="nemo",
    )
    workers[1].init_collective.remote.assert_not_called()
    workers[2].init_collective.remote.assert_called_once_with(
        ip="10.0.0.1",
        port=1234,
        world_size=10,
        train_world_size=8,
        rank_offset=7,
        nccl_peer="nemo",
    )

    assert generation.rebuild_nccl_reshard_comm_group(
        membership,
        pp_ips=["10.0.0.1"],
        pp_ports=[1235],
        pp_size=1,
        train_ranks_per_stage=8,
        sub_world_size=10,
    ) == ["bulk-0", "bulk-2"]
    workers[0].init_nccl_reshard_comm_groups_generation.remote.assert_called_once_with(
        pp_ips=["10.0.0.1"],
        pp_ports=[1235],
        pp_size=1,
        train_ranks_per_stage=8,
        sub_world_size=10,
        rank_prefix=0,
    )
    workers[1].init_nccl_reshard_comm_groups_generation.remote.assert_not_called()
    workers[2].init_nccl_reshard_comm_groups_generation.remote.assert_called_once_with(
        pp_ips=["10.0.0.1"],
        pp_ports=[1235],
        pp_size=1,
        train_ranks_per_stage=8,
        sub_world_size=10,
        rank_prefix=1,
    )

    assert generation.nccl_reshard_refit(refit_timeout_s=30.0) == [
        "refit-0",
        "refit-2",
    ]
    workers[0].nccl_reshard_refit.remote.assert_called_once_with(refit_timeout_s=30.0)
    workers[1].nccl_reshard_refit.remote.assert_not_called()
    workers[2].nccl_reshard_refit.remote.assert_called_once_with(refit_timeout_s=30.0)


@pytest.mark.mcore
def test_native_refit_batch_bytes_use_collective_default(monkeypatch) -> None:
    monkeypatch.setattr(
        "nemo_rl.models.generation.megatron.config.get_target_packed_tensor_size",
        lambda: 456,
    )

    assert resolve_refit_execution_batch_bytes(None) == 456
    assert resolve_refit_execution_batch_bytes(123) == 123
    with pytest.raises(ValueError, match="must be positive or null"):
        resolve_refit_execution_batch_bytes(0)


@pytest.mark.mcore
def test_bridge_refit_finalizes_import_before_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep the optional MCore/Transformer Engine worker import test-local.
    import nemo_rl.models.generation.megatron.megatron_worker as worker_module

    events = []
    worker = object.__new__(worker_module.MegatronGenerationRefitMixin)
    worker.model_update_group = object()
    worker._generation_refit_state_dict_info = {}
    worker._generation_refit_tasks = []
    worker._generation_refit_dependency_counts = {}
    worker._generation_refit_model_chunks = [torch.nn.Module()]
    worker.megatron_bridge = MagicMock()
    worker.megatron_bridge.finalize_hf_import.side_effect = lambda _model_chunks: (
        events.append("finalize")
    )
    worker._refresh_flashinfer_mxfp8_weights = MagicMock(
        side_effect=lambda: events.append("refresh")
    )

    monkeypatch.setattr(
        worker_module,
        "packed_broadcast_consumer",
        lambda **_kwargs: events.append("receive"),
    )
    monkeypatch.setattr(
        "nemo_rl.distributed.refit_watchdog.sync_stream_within",
        lambda *_args: events.append("sync"),
    )

    assert worker._update_destination_weights_from_collective()
    assert events == ["receive", "finalize", "refresh", "sync"]
    worker.megatron_bridge.finalize_hf_import.assert_called_once_with(
        worker._generation_refit_model_chunks
    )


@pytest.mark.mcore
def test_bridge_refit_converts_external_state_through_streaming_api() -> None:
    # Keep the optional MCore/Transformer Engine worker import test-local.
    import nemo_rl.models.generation.megatron.megatron_worker as worker_module

    worker = object.__new__(worker_module.MegatronGenerationRefitMixin)
    conversion_task = SimpleNamespace(
        param_name="megatron.weight", hf_param_names=("hf.weight",)
    )
    task = worker_module._MegatronRefitTask(
        conversion_task=conversion_task,
        destination=torch.empty(2),
        target_id=1,
    )
    converted_weight = torch.ones(2)
    worker._generation_refit_pending_weights = {}
    worker._generation_refit_pending_streams = {}
    worker._generation_refit_remaining_dependencies = {"hf.weight": 1}
    worker._generation_refit_tasks = [task]
    worker._generation_refit_task_index = 0
    worker._generation_refit_model_chunks = [torch.nn.Module()]
    worker.megatron_bridge = MagicMock()
    streamed_states = []

    def stream_weights(*_args, hf_state_dict, **_kwargs):
        streamed_states.append(dict(hf_state_dict))
        return iter([SimpleNamespace(weight=converted_weight)])

    worker.megatron_bridge.stream_weights_hf_to_megatron.side_effect = stream_weights
    worker._write_generation_refit_weight = MagicMock()
    source_weight = torch.zeros(2)

    worker._load_generation_refit_batch([("hf.weight", source_weight)])

    stream_call = worker.megatron_bridge.stream_weights_hf_to_megatron.call_args
    assert stream_call.args == (worker._generation_refit_model_chunks,)
    assert stream_call.kwargs["conversion_tasks"] == [conversion_task]
    assert streamed_states[0]["hf.weight"] is source_weight
    worker._write_generation_refit_weight.assert_called_once_with(
        task, converted_weight
    )
    assert worker._generation_refit_pending_weights == {}


@pytest.mark.parametrize(
    ("ignore_eos", "expected_termination_id"),
    # MCore replaces a None termination_id with the tokenizer's EOS; -1 disables it.
    [(False, 42), (True, -1)],
)
def test_sampling_params_can_ignore_eos(
    monkeypatch, ignore_eos, expected_termination_id
):
    worker = object.__new__(MegatronGenerationMixin)
    worker.cfg = {
        "generation": {
            "temperature": 1.0,
            "top_k": None,
            "top_p": 1.0,
            "max_new_tokens": 8,
            "ignore_eos": ignore_eos,
        }
    }
    worker.megatron_tokenizer = SimpleNamespace(eod=42)
    monkeypatch.setattr(
        "nemo_rl.models.generation.megatron.megatron_worker.SamplingParams",
        lambda **kwargs: kwargs,
    )

    params = worker._build_sampling_params(greedy=False, stop_words=None)

    assert params["termination_id"] == expected_termination_id


@pytest.mark.mcore
def test_multimodal_preprocessing_requires_policy_processor():
    class _ImageWrapper:
        supports_image = True

    worker = object.__new__(MegatronGenerationMixin)
    worker._get_megatron_inference_wrapper_cls = lambda: _ImageWrapper

    with pytest.raises(ValueError, match="requires the policy processor"):
        worker._build_image_preprocessing_config({})


@pytest.mark.mcore
def test_multimodal_preprocessing_forwards_vision_model_type():
    class _ImageWrapper:
        supports_image = True

    worker = object.__new__(MegatronGenerationMixin)
    worker._get_megatron_inference_wrapper_cls = lambda: _ImageWrapper
    worker.processor = SimpleNamespace(
        image_processor=SimpleNamespace(
            patch_size=14,
            min_num_patches=1,
            max_num_patches=32,
            norm_mean=[0.1, 0.2, 0.3],
            norm_std=[0.4, 0.5, 0.6],
        )
    )

    config = worker._build_image_preprocessing_config(
        {
            "vision_model_type": "qwen-vl",
            "image_dynamic_resolution_model_length": 16384,
            "image_dynamic_resolution_rounding_mode": "round_plus_half",
            "image_dynamic_resolution_resize_mode": "torch_bicubic_antialias",
        }
    )

    assert config.vision_model_type == "qwen-vl"
    assert config.dynamic_resolution_model_length == 16384
    assert config.dynamic_resolution_rounding_mode == "round_plus_half"
    assert config.dynamic_resolution_resize_mode == "torch_bicubic_antialias"


@pytest.mark.mcore
def test_direct_megatron_media_request_preserves_preexpanded_prompt():
    def fake_sample_vision_tensors(data, index):
        return torch.ones(1, 2, 4), torch.tensor([[2, 2]]), None

    data = {
        "input_ids": torch.tensor([[10, 99, 99, 20, 0]]),
        "input_lengths": torch.tensor([4]),
    }

    prompt, multi_modal_data = build_prompt_and_multimodal_data(
        data,
        0,
        sample_tensors=fake_sample_vision_tensors,
        supports_modality=lambda modality: modality == "image",
    )

    assert prompt == [10, 99, 99, 20]
    assert multi_modal_data["media_tokens_preexpanded"] is True
    assert "image" in multi_modal_data


@pytest.mark.mcore
def test_text_only_request_does_not_resolve_multimodal_capabilities():
    data = {
        "input_ids": torch.tensor([[10, 20, 0]]),
        "input_lengths": torch.tensor([2]),
    }

    prompt, multi_modal_data = build_prompt_and_multimodal_data(
        data,
        0,
        supports_modality=lambda modality: pytest.fail(
            f"unexpected capability lookup for {modality}"
        ),
    )

    assert prompt == [10, 20]
    assert multi_modal_data is None


@pytest.mark.mcore
def test_direct_megatron_video_request_marks_preexpanded_prompt():
    def fake_sample_vision_tensors(data, index):
        return (
            torch.ones(1, 4, 4),
            torch.tensor([[2, 2], [2, 2], [2, 2], [2, 2]]),
            torch.tensor([4]),
        )

    data = {
        "input_ids": torch.tensor([[10, 99, 99, 20]]),
        "input_lengths": torch.tensor([4]),
    }

    prompt, multi_modal_data = build_prompt_and_multimodal_data(
        data,
        0,
        sample_tensors=fake_sample_vision_tensors,
        supports_modality=lambda modality: modality == "video",
    )

    assert prompt == [10, 99, 99, 20]
    assert multi_modal_data["media_tokens_preexpanded"] is True
    assert "video" in multi_modal_data


@pytest.mark.mcore
@pytest.mark.parametrize(
    ("modality", "num_frames"),
    [("image", torch.tensor([1])), ("video", torch.tensor([4]))],
)
def test_direct_megatron_multimodal_generate_round_trip(
    monkeypatch, modality, num_frames
):
    """Exercise RL request construction and response packing around a mocked MCore LLM."""

    class _MultimodalWrapper:
        supports_text = True
        supports_image = True
        supports_video = True
        supports_audio = False

    worker = object.__new__(MegatronGenerationMixin)
    worker.cfg = {
        "generation": {
            "temperature": 1.0,
            "top_k": None,
            "top_p": 1.0,
            "max_new_tokens": 2,
            "stop_strings": None,
            "mcore_generation_config": {},
        }
    }
    worker.tokenizer = SimpleNamespace(pad_token_id=0)
    worker.megatron_tokenizer = SimpleNamespace(eod=2)
    worker._inference_loop = object()
    worker._get_megatron_inference_wrapper_cls = lambda: _MultimodalWrapper

    frame_count = int(num_frames.sum())
    pixels = torch.arange(frame_count * 12, dtype=torch.float32).reshape(
        frame_count, 3, 2, 2
    )
    sizes = torch.tensor([[2, 2]] * frame_count)
    data = BatchedDataDict(
        {
            "input_ids": torch.tensor([[10, 99, 99, 20]]),
            "input_lengths": torch.tensor([4]),
            "pixel_values": PackedTensor([pixels], dim_to_pack=0),
            "imgs_sizes": PackedTensor([sizes], dim_to_pack=0),
            "num_frames": PackedTensor([num_frames], dim_to_pack=0),
        }
    )

    captured = {}
    mocked_call = object()

    def mock_generate(prompts, multi_modal_data, sampling_params):
        captured.update(
            prompts=prompts,
            multi_modal_data=multi_modal_data,
            sampling_params=sampling_params,
        )
        return mocked_call

    replies = [
        SimpleNamespace(
            prompt_tokens=torch.tensor([10, 99, 99, 20]),
            generated_tokens=[71, 72],
            generated_log_probs=[-0.25, -0.5],
        )
    ]
    worker._generate_with_persistent_engine = mock_generate

    class _CompletedFuture:
        def result(self):
            return replies

    def mock_run_coroutine_threadsafe(call, loop):
        assert call is mocked_call
        assert loop is worker._inference_loop
        return _CompletedFuture()

    monkeypatch.setattr(
        "nemo_rl.models.generation.megatron.megatron_worker.asyncio.run_coroutine_threadsafe",
        mock_run_coroutine_threadsafe,
    )

    output = worker.generate(data=data)

    assert captured["prompts"] == [[10, 99, 99, 20]]
    media = captured["multi_modal_data"][0]
    assert media["media_tokens_preexpanded"] is True
    assert set(media) == {modality, "media_tokens_preexpanded"}
    assert torch.equal(media[modality]["imgs"], pixels)
    assert torch.equal(media[modality]["imgs_sizes"], sizes)
    if modality == "video":
        assert torch.equal(media["video"]["num_frames"], num_frames.to(torch.int32))
    else:
        assert "num_frames" not in media["image"]
    assert captured["sampling_params"][0].return_prompt_tokens is True

    assert output["output_ids"][0].tolist() == [10, 99, 99, 20, 71, 72]
    assert output["logprobs"][0].tolist() == [0.0, 0.0, 0.0, 0.0, -0.25, -0.5]
    assert output["generation_lengths"].tolist() == [2]
    assert output["unpadded_sequence_lengths"].tolist() == [6]


basic_megatron_test_config: PolicyConfig = {
    "model_name": model_name,
    "tokenizer": {"name": model_name},
    "generation_batch_size": 2,
    "train_global_batch_size": 4,
    "train_micro_batch_size": 2,
    "learning_rate": 5e-6,
    "logprob_batch_size": 2,
    # The dynamic inference engine requires fp16/bf16
    "precision": "bfloat16",
    "offload_optimizer_for_logprob": False,
    "offload_policy_before_refit": False,
    "offload_optimizer_for_refit": True,
    "automodel_cfg": {"enabled": False},
    "dynamic_batching": {"enabled": False},
    "sequence_packing": {"enabled": False},
    "make_sequence_length_divisible_by": 1,
    "megatron_cfg": {
        "enabled": True,
        "empty_unused_memory_level": 0,
        "activation_checkpointing": False,
        "converter_type": "Qwen2ForCausalLM",  # Qwen2 converter is compatible with Qwen3
        "tensor_model_parallel_size": 1,
        "expert_tensor_parallel_size": 1,
        "expert_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "num_layers_in_first_pipeline_stage": None,
        "num_layers_in_last_pipeline_stage": None,
        "context_parallel_size": 1,
        "pipeline_dtype": "bfloat16",
        "sequence_parallel": False,
        "freeze_moe_router": True,
        "moe_router_dtype": "fp64",
        "moe_router_load_balancing_type": "none",
        "moe_router_bias_update_rate": 0.0,
        "moe_permute_fusion": False,
        "moe_enable_deepep": False,
        "moe_token_dispatcher_type": "alltoall",
        "moe_shared_expert_overlap": False,
        "apply_rope_fusion": True,
        "bias_activation_fusion": True,
        "moe_per_layer_logging": False,
        "gradient_accumulation_fusion": False,
        "use_fused_weighted_squared_relu": False,
        "train_iters": 100,
        "optimizer": {
            "optimizer": "adam",
            "lr": 5.0e-6,
            "min_lr": 5.0e-7,
            "weight_decay": 0.01,
            "bf16": True,
            "fp16": False,
            "params_dtype": "float32",
            "adam_beta1": 0.9,
            "adam_beta2": 0.999,
            "adam_eps": 1e-8,
            "use_distributed_optimizer": True,
            "use_precision_aware_optimizer": True,
            "clip_grad": 1.0,
            "optimizer_cpu_offload": False,
            "optimizer_offload_fraction": 0.0,
            "overlap_cpu_optimizer_d2h_h2d": False,
        },
        "scheduler": {
            "start_weight_decay": 0.01,
            "end_weight_decay": 0.01,
            "weight_decay_incr_style": "constant",
            "lr_decay_style": "constant",
            "lr_decay_iters": None,
            "lr_warmup_iters": 50,
            "lr_warmup_init": 5.0e-7,
        },
        "distributed_data_parallel_config": {
            "grad_reduce_in_fp32": False,
            "overlap_grad_reduce": True,
            "overlap_param_gather": False,
            "data_parallel_sharding_strategy": "optim_grads_params",
        },
    },
    "draft": Eagle3DraftConfig(enabled=False),
    "optimizer": None,
    "scheduler": None,
    "max_grad_norm": 1.0,
    "generation": {
        "backend": "megatron",
        "refit_transport": "mcore",
        "model_name": model_name,
        "max_new_tokens": 16,  # Small number of tokens for testing
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "stop_token_ids": None,
        "stop_strings": None,
        "colocated": {
            "enabled": False,
            "resources": {"gpus_per_node": None, "num_nodes": None},
        },
        "mcore_generation_config": {
            "max_model_len": 1024,
            "cuda_graph_impl": "local",
            "inference_cuda_graph_scope": "block",
            "buffer_size_gb": 10,
            "num_cuda_graphs": 4,
            "block_size_tokens": 256,
            "use_cuda_graphs_for_non_decode_steps": True,
            "enable_chunked_prefill": True,
            "enable_prefix_caching": False,
            "max_tokens": 16384,
            "kv_cache_management_mode": "persist",
            "materialize_only_last_token_logits": True,
            "num_speculative_tokens": 0,
            "logprobs_mode": "processed_logprobs",
            "refit_backend": "gloo",  # not nvshmem: its NVLS multicast init is unavailable in CI
            "refit_execution_batch_bytes": None,
            "parsers": [],
            "expose_http_server": False,
        },
    },
}


@pytest.fixture(scope="function")
def cluster():
    """A 1-node, 2-GPU virtual cluster (enough for tp/pp up to 2)."""
    virtual_cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[2],
        use_gpus=True,
        max_colocated_worker_groups=2,
        num_gpus_per_node=2,
        name="megatron-generation-test-cluster",
    )
    yield virtual_cluster
    virtual_cluster.shutdown()


@pytest.fixture(scope="function")
def policy_cluster_separate():
    """A dedicated 1-GPU cluster for the training policy in the non-colocated test."""
    virtual_cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[1],
        use_gpus=True,
        max_colocated_worker_groups=1,
        num_gpus_per_node=1,
        name="megatron-generation-test-policy-cluster",
    )
    yield virtual_cluster
    try:
        virtual_cluster.shutdown()
    except Exception as e:
        print(f"Error during policy_cluster_separate shutdown: {e}")


@pytest.fixture(scope="function")
def tokenizer():
    """Initialize tokenizer for the test model."""
    return get_tokenizer({"name": model_name})


@pytest.fixture(scope="function")
def test_input_data(tokenizer):
    """Create test input data for inference."""
    test_prompts = [
        "Hello, my name is",
        "The capital of France is",
    ]
    encodings = tokenizer(
        test_prompts,
        padding="max_length",
        max_length=20,
        truncation=True,
        return_tensors="pt",
        padding_side="right",
    )
    input_lengths = encodings["attention_mask"].sum(dim=1).to(torch.int32)
    return BatchedDataDict(
        {
            "input_ids": encodings["input_ids"],
            "input_lengths": input_lengths,
        }
    )


def _assert_valid_generation_output(outputs, input_data, require_generation=True):
    """Assert the GenerationOutputSpec contract produced by the Megatron worker."""
    required_keys = [
        "output_ids",
        "logprobs",
        "generation_lengths",
        "unpadded_sequence_lengths",
    ]
    for key in required_keys:
        assert key in outputs, f"{key} not found in generation output"

    batch_size = len(input_data["input_ids"])
    assert all(outputs[key].shape[0] == batch_size for key in required_keys), (
        "Wrong batch size in generation output"
    )
    # output_ids and logprobs are packed on the same padded width.
    assert outputs["output_ids"].shape == outputs["logprobs"].shape

    if require_generation:
        assert (outputs["generation_lengths"] > 0).all(), (
            "Some samples generated nothing"
        )

    # length identity: total (unpadded) == prompt length + generated length.
    expected_unpadded = input_data["input_lengths"].cpu().to(torch.int64) + outputs[
        "generation_lengths"
    ].cpu().to(torch.int64)
    assert torch.equal(
        outputs["unpadded_sequence_lengths"].cpu().to(torch.int64), expected_unpadded
    ), "unpadded_sequence_lengths != input_lengths + generation_lengths"

    # logprob offset: position 0 is always the 0.0 placeholder.
    assert torch.allclose(
        outputs["logprobs"][:, 0],
        torch.zeros(batch_size, dtype=outputs["logprobs"].dtype),
    ), "logprobs[:, 0] should be the 0.0 placeholder"


async def _generate_async(mg, tokenizer, test_input_data, greedy=False):
    """Drive ``generate_async`` over single-sample microbatches and reassemble in order."""
    collected = []
    for single_item_input in test_input_data.make_microbatch_iterator(
        microbatch_size=1
    ):
        async for original_idx, single_item_output in mg.generate_async(
            single_item_input, greedy=greedy
        ):
            # The mcore coordinator only accepts requests on DP rank 0.
            assert single_item_output["gen_leader_worker_idx"] == [0]
            collected.append((original_idx, single_item_output))

    collected.sort(key=lambda x: x[0])
    outputs = [item for _, item in collected]
    pad_token_id = mg.cfg.get("_pad_token_id", tokenizer.pad_token_id)
    return BatchedDataDict.from_batches(
        outputs,
        pad_value_dict={"output_ids": pad_token_id, "logprobs": 0.0},
    )


@pytest.mark.mcore
@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    "tensor_parallel_size,pipeline_parallel_size,top_p,top_k,logprobs_mode",
    [
        (1, 1, 1.0, None, "processed_logprobs"),
        (2, 1, 1.0, None, "processed_logprobs"),
        (1, 2, 1.0, None, "processed_logprobs"),
        (1, 1, 0.9, 8000, "processed_logprobs"),
        (1, 1, 1.0, 1, "processed_logprobs"),
        (1, 1, 1.0, 1, "raw_logprobs"),
    ],
)
def test_megatron_policy_generation(
    cluster,
    test_input_data,
    tokenizer,
    tensor_parallel_size,
    pipeline_parallel_size,
    top_p,
    top_k,
    logprobs_mode,
):
    """Standalone Megatron generation across tp/pp and sampling params."""
    if cluster.num_gpus_per_node < tensor_parallel_size * pipeline_parallel_size:
        pytest.skip(
            f"Need {tensor_parallel_size * pipeline_parallel_size} GPUs for "
            f"tp={tensor_parallel_size} pp={pipeline_parallel_size}"
        )

    if pipeline_parallel_size > 1:
        pytest.xfail(
            "FIXME(@cspades/@tdene): MCore async-scheduled generation segfaults with PP>1 "
            "in dynamic_context.calculate_log_probs_tensors when slicing log_probs."
        )

    config = deepcopy(basic_megatron_test_config)
    config["megatron_cfg"]["tensor_model_parallel_size"] = tensor_parallel_size
    config["megatron_cfg"]["pipeline_model_parallel_size"] = pipeline_parallel_size
    config["generation"]["top_p"] = top_p
    config["generation"]["top_k"] = top_k
    config["generation"]["mcore_generation_config"]["logprobs_mode"] = logprobs_mode
    # config-level stop string, unioned with the per-sample stop strings below.
    config["generation"]["stop_strings"] = ["</s>"]

    mg = None
    try:
        mg = MegatronGeneration(config=config, tokenizer=tokenizer, cluster=cluster)

        # greedy decoding: full output contract + non-empty text
        outputs = mg.generate(test_input_data, greedy=True)
        _assert_valid_generation_output(outputs, test_input_data)
        generated_texts = tokenizer.batch_decode(
            outputs["output_ids"], skip_special_tokens=True
        )
        assert all(len(t) > 0 for t in generated_texts), "Some greedy texts are empty"

        # sampling (non-greedy) path still produces a valid contract
        sampled = mg.generate(test_input_data, greedy=False)
        _assert_valid_generation_output(sampled, test_input_data)
        if top_k == 1:
            for i in range(len(test_input_data["input_ids"])):
                start = test_input_data["input_lengths"][i].item()
                end = start + sampled["generation_lengths"][i].item()
                gen_logprobs = sampled["logprobs"][i, start:end]
                assert (gen_logprobs <= 0).all()
                if logprobs_mode == "processed_logprobs":
                    # Processed logprobs are exactly 0.0 where the argmax is
                    # unique; bf16 max-ties renormalize to log(1/n).
                    assert (gen_logprobs == 0.0).float().mean() >= 0.5, (
                        "expected mostly-exact-0 processed logprobs under "
                        f"top_k=1, got {gen_logprobs}"
                    )
                else:
                    # Raw model probabilities are computed before top-k=1 and
                    # therefore retain nonzero uncertainty.
                    assert (gen_logprobs < 0.0).float().mean() >= 0.5, (
                        "expected mostly-negative raw logprobs under top_k=1, "
                        f"got {gen_logprobs}"
                    )

        # per-sample stop strings are merged with the config stop string (may stop early,
        # so don't require a generated token)
        data_with_stops = BatchedDataDict(
            {
                "input_ids": test_input_data["input_ids"],
                "input_lengths": test_input_data["input_lengths"],
                "stop_strings": [["."], ["."]],
            }
        )
        stopped = mg.generate(data_with_stops, greedy=True)
        _assert_valid_generation_output(
            stopped, test_input_data, require_generation=False
        )

        # lifecycle: leave generation mode, re-enter, and generate again
        assert mg.finish_generation() is True
        assert mg.prepare_for_generation() is True
        reentered = mg.generate(test_input_data, greedy=True)
        _assert_valid_generation_output(reentered, test_input_data)
    finally:
        if mg is not None:
            mg.shutdown()
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.mcore
@pytest.mark.asyncio
@pytest.mark.timeout(900)
async def test_megatron_policy_generation_async(cluster, test_input_data, tokenizer):
    """Standalone Megatron async generation."""
    config = deepcopy(basic_megatron_test_config)
    mg = None
    try:
        mg = MegatronGeneration(config=config, tokenizer=tokenizer, cluster=cluster)
        outputs = await _generate_async(mg, tokenizer, test_input_data, greedy=True)
        _assert_valid_generation_output(outputs, test_input_data)
        generated_texts = tokenizer.batch_decode(
            outputs["output_ids"], skip_special_tokens=True
        )
        assert all(len(t) > 0 for t in generated_texts), "Some async texts are empty"
    finally:
        if mg is not None:
            mg.shutdown()
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.mcore
@pytest.mark.timeout(900)
@pytest.mark.parametrize(
    "train_impl, gen_impl",
    [
        ("transformer_engine", "transformer_engine"),
        ("transformer_engine", "inference_optimized"),
        ("inference_optimized", "inference_optimized"),
    ],
)
def test_megatron_generation_colocated(
    cluster, test_input_data, tokenizer, train_impl, gen_impl
):
    """Colocated Megatron generation: wrap an existing training policy without owning it."""
    config = deepcopy(basic_megatron_test_config)
    config["generation"]["colocated"]["enabled"] = True
    # Eager engine startup (expose_http_server) flips MLM's process-wide
    # InferenceMode on at construction; the legs that train before any
    # generate/suspend cycle must construct engine-less.
    expose_http_server = (
        train_impl == "transformer_engine" and gen_impl == "transformer_engine"
    )
    config["generation"]["mcore_generation_config"]["expose_http_server"] = (
        expose_http_server
    )
    # Matched impls => reshardless colocated (shared model; the
    # inference_optimized pair trains through the TE parent path); differing
    # impls => the worker builds a dedicated resharded inference model on
    # the shared GPUs.
    config["megatron_cfg"]["transformer_impl"] = train_impl
    config["generation"]["mcore_generation_config"]["transformer_impl"] = gen_impl
    if train_impl == "inference_optimized":
        # The parity block's sleep/wake cycle would tear down and recapture
        # CUDA graphs mid-test; keep them off here.
        config["generation"]["mcore_generation_config"]["cuda_graph_impl"] = "none"
        # The parity block's 2-sample batch shards to 1 sample per DP rank
        # (DP=2 on the 2-GPU cluster); the logprob microbatch must divide it.
        config["logprob_batch_size"] = 1

    # construction guard: exactly one of `cluster` / `policy` is required
    with pytest.raises(AssertionError):
        MegatronGeneration(config=config, tokenizer=tokenizer)
    with pytest.raises(AssertionError):
        MegatronGeneration(
            config=config, tokenizer=tokenizer, cluster=cluster, policy=object()
        )

    policy = None
    try:
        policy = Policy(cluster=cluster, config=config, tokenizer=tokenizer)
        megatron_cfg_before = deepcopy(config["megatron_cfg"])

        mg = MegatronGeneration(policy=policy, config=config, tokenizer=tokenizer)
        # colocated wrapper reuses the training policy and must not own it
        assert mg._owns_policy is False
        # the colocated path must NOT merge mcore_generation_config into megatron_cfg
        assert "max_tokens" not in config["megatron_cfg"]
        assert config["megatron_cfg"] == megatron_cfg_before

        # The selector: matched impls => reshardless (no dedicated model).
        assert (dedicated_inference_megatron_cfg(config) is None) == (
            train_impl == gen_impl
        )

        if expose_http_server:
            # setup() hands dp_openai_server_base_urls to NeMo Gym right after
            # construction, so the colocated constructor must have collected them.
            assert mg.dp_openai_server_base_urls, "no OpenAI server URLs collected"
            assert all(url.startswith("http") for url in mg.dp_openai_server_base_urls)

        if gen_impl == "inference_optimized":
            # Both inference_optimized legs take a train step (finite loss)
            # before the engine ever starts; the reshard leg then generates
            # on the dedicated model built at first wake, the matched-impl
            # leg directly on the shared training model.
            torch.manual_seed(42)
            train_data = BatchedDataDict(
                {
                    "input_ids": torch.randint(0, 32000, (4, 64)),
                    "input_lengths": torch.full((4,), 64, dtype=torch.int32),
                    "attention_mask": torch.ones(4, 64),
                    "labels": torch.randint(0, 32000, (4, 64)),
                    "sample_mask": torch.ones(4),
                }
            )
            policy.prepare_for_training()
            loss = policy.train(train_data, SimpleLossFn())["loss"]
            assert not torch.isnan(loss).any() and not torch.isinf(loss).any(), (
                f"pre-generation train step produced bad loss: {loss}"
            )
            policy.finish_training()

        # re-entering generation mode must be a no-op on the running engine
        mg.prepare_for_generation()
        outputs = mg.generate(test_input_data, greedy=True)
        _assert_valid_generation_output(outputs, test_input_data)

        # CUDA-graph capture proof: count the number of actually-created graphs.
        # The inference_optimized train leg pins cuda_graph_impl="none" above,
        # so it must stay at zero captures; the other legs must really capture.
        graphs_enabled = (
            config["generation"]["mcore_generation_config"]["cuda_graph_impl"] != "none"
        )
        capture_counts = ray.get(
            mg._policy.worker_group.run_all_workers_single_data(
                "get_inference_cuda_graph_capture_count"
            )
        )
        if graphs_enabled:
            assert all(count > 0 for count in capture_counts), capture_counts
        else:
            assert all(count == 0 for count in capture_counts), capture_counts

        if train_impl == "inference_optimized":
            # 3490-review follow-up: bound token mult-prob error on the
            # matched-impl leg — generation and recomputed policy logprobs
            # run the same inference kernels on the same shared weights.
            # Greedy must be off: processed logprobs are ~0 under top_k=1.
            sampled = mg.generate(test_input_data, greedy=False)
            fprop_data = BatchedDataDict(
                {
                    "input_ids": sampled["output_ids"],
                    "input_lengths": sampled["unpadded_sequence_lengths"],
                }
            )
            # Production ordering: the engine stands down before any training-path forward.
            mg.finish_generation(release_gpu=True)
            policy.prepare_for_lp_inference()
            lp_logprobs = policy.get_logprobs(fprop_data)["logprobs"]
            gen_mask = torch.zeros_like(sampled["logprobs"], dtype=torch.bool)
            for i, (start, end) in enumerate(
                zip(
                    test_input_data["input_lengths"],
                    sampled["unpadded_sequence_lengths"],
                )
            ):
                gen_mask[i, start:end] = True
            abs_diff = (sampled["logprobs"] - lp_logprobs).abs().masked_select(gen_mask)
            avg_prob_mult_error = torch.exp(abs_diff).mean()
            assert avg_prob_mult_error <= 1.05, (
                f"matched-impl inference_optimized: generation logprobs "
                f"diverge from policy logprobs (avg prob mult error "
                f"{avg_prob_mult_error:.4f})"
            )
            # Wake the engine again for the post-shutdown generation check.
            mg.prepare_for_generation()

        # ownership guard: shutdown is a no-op, so the wrapped policy keeps generating
        assert mg.shutdown() is True
        after_shutdown = mg.generate(test_input_data, greedy=True)
        _assert_valid_generation_output(after_shutdown, test_input_data)

        # Capture-once: a full sleep/wake cycle re-attaches the same managers and replays
        # the same graphs; a growing count means managers were rebuilt and the old graphs leaked.
        mg.finish_generation()
        mg.prepare_for_generation()
        after_cycle = mg.generate(test_input_data, greedy=True)
        _assert_valid_generation_output(after_cycle, test_input_data)
        recapture_counts = ray.get(
            mg._policy.worker_group.run_all_workers_single_data(
                "get_inference_cuda_graph_capture_count"
            )
        )
        assert recapture_counts == capture_counts, (capture_counts, recapture_counts)
    finally:
        if policy is not None:
            policy.shutdown()
        gc.collect()
        torch.cuda.empty_cache()


@contextlib.contextmanager
def _captured_megatron_http_server(cluster, tokenizer, *, tito_interface: bool):
    """Serve Megatron inference over HTTP with token capture staging to TQ.

    Yields:
        A function that posts a JSON body to a route and returns the reply, and
        the source that reads staged calls.
    """
    import requests

    from nemo_rl.data_plane import build_data_plane_client
    from nemo_rl.data_plane.tq_token_sink import STAGING_FIELDS, TQTokenSource

    config = deepcopy(basic_megatron_test_config)
    config["generation"]["colocated"]["enabled"] = True
    generation_config = config["generation"]["mcore_generation_config"]
    generation_config["expose_http_server"] = True
    generation_config["tito_interface"] = tito_interface
    config["megatron_cfg"]["transformer_impl"] = "transformer_engine"
    generation_config["transformer_impl"] = "transformer_engine"
    dp_cfg = {
        "enabled": True,
        "impl": "transfer_queue",
        "backend": "simple",
        "claim_meta_poll_interval_s": 0.5,
        "simple": {"storage_capacity": 1024, "num_storage_units": 1},
    }
    staging_partition = "tito_staging"
    policy = None
    dp_client = None
    try:
        policy = Policy(cluster=cluster, config=config, tokenizer=tokenizer)
        generation = MegatronGeneration(
            policy=policy, config=config, tokenizer=tokenizer
        )
        dp_client = build_data_plane_client(dp_cfg)
        dp_client.register_partition(
            partition_id=staging_partition,
            fields=list(STAGING_FIELDS),
            num_samples=16,
            consumer_tasks=["finalize"],
        )
        generation.setup_token_capture(
            dp_cfg,
            staging_partition,
            prefix_write_max_rows=32,
            prefix_write_max_tokens=65536,
            prefix_writers=1,
            prefix_read_max_rows=32,
        )
        # Capture stamps each call with the policy epoch it was admitted under.
        generation.set_rollout_weight_version(0)
        base_url = generation.dp_openai_server_base_urls[0]

        def post(route: str, body: dict) -> dict:
            response = requests.post(
                f"{base_url}/{route}",
                json={
                    "max_tokens": 8,
                    "temperature": config["generation"]["temperature"],
                    "top_p": config["generation"]["top_p"],
                    "logprobs": 0,
                    **body,
                },
                timeout=300,
            )
            assert response.status_code == 200, response.text
            return response.json()

        yield post, TQTokenSource(dp_client, staging_partition=staging_partition)
    finally:
        if dp_client is not None:
            dp_client.close()
        if policy is not None:
            policy.shutdown()
        gc.collect()
        torch.cuda.empty_cache()


def _staged_call(source, reply: dict):
    """Return the commit coordinates of a captured reply and its staged record."""
    coords = reply["ng_commit_coords"]
    assert coords["disposition"] == "staged"
    (record,) = source.fetch([coords["staging_key"]])
    return coords, record


_TITO_APPENDED_TURN = (
    "<|im_end|>\n<|im_start|>user\nnow count to 10<|im_end|>\n<|im_start|>assistant\n"
)


@pytest.mark.mcore
@pytest.mark.timeout(900)
def test_megatron_http_server_token_in_token_out_continuation(cluster, tokenizer):
    """The inference server continues a captured parent from appended tokens only."""
    pytest.importorskip("nemo_gym.token_id_capture.staging")
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    with _captured_megatron_http_server(cluster, tokenizer, tito_interface=False) as (
        post,
        source,
    ):
        prompt = tokenizer.encode(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": "count to 5"}],
                add_generation_prompt=True,
                tokenize=False,
            ),
            add_special_tokens=False,
        )
        root = post(
            "completions",
            {
                "prompt": prompt,
                "offload_params": {
                    "ng_capture": CaptureAdmission(
                        capture_key="tito-rollout", model_call_id="first", mode="text"
                    ).model_dump(mode="json")
                },
            },
        )
        # Capture stages the tokens and drops them from the reply.
        root_coords, root_record = _staged_call(source, root)
        parent = root_record.token_ids_delta
        assert parent[: len(prompt)] == prompt
        assert len(parent) > len(prompt)

        appended = tokenizer.encode(_TITO_APPENDED_TURN, add_special_tokens=False)
        continuation = post(
            "completions",
            {
                "prompt": appended,
                "offload_params": {
                    "ng_capture": CaptureAdmission(
                        capture_key="tito-rollout",
                        model_call_id="second",
                        mode="token_in",
                        parent_call_id="first",
                        prev_len=len(parent),
                        parent_chain_hash=root_coords["chain_hash"],
                        staging_chain=[root_coords["staging_key"]],
                    ).model_dump(mode="json"),
                    "ng_tito_append": True,
                },
            },
        )

        # Staging verifies the engine prompt against the parent, so the staged
        # delta is exactly what the engine consumed after it.
        _, record = _staged_call(source, continuation)
        assert record.prev_len == len(parent)
        assert record.token_ids_delta[: len(appended)] == appended
        assert len(record.token_ids_delta) > len(appended)


@pytest.mark.mcore
@pytest.mark.timeout(900)
@pytest.mark.parametrize("tito_interface", [False, True], ids=["splice", "bridge"])
def test_megatron_http_server_chat_continuation_keeps_parent_tokens(
    cluster, tokenizer, tito_interface
):
    """The splice and the bridge feed the engine the same tokens after a parent."""
    pytest.importorskip("nemo_gym.token_id_capture.staging")
    from nemo_gym.token_id_capture.staging.records import CaptureAdmission

    with _captured_megatron_http_server(
        cluster, tokenizer, tito_interface=tito_interface
    ) as (post, source):
        history = [{"role": "user", "content": "count to 5"}]
        root = post(
            "chat/completions",
            {
                "messages": history,
                # The chat route takes a flag where completions take a count.
                "logprobs": True,
                "offload_params": {
                    "ng_capture": CaptureAdmission(
                        capture_key="tito-chat", model_call_id="first", mode="text"
                    ).model_dump(mode="json")
                },
            },
        )
        root_coords, root_record = _staged_call(source, root)
        parent = root_record.token_ids_delta

        history += [
            {
                "role": "assistant",
                "content": root["choices"][0]["message"]["content"] or "",
            },
            {"role": "user", "content": "now count to 10"},
        ]
        continuation = post(
            "chat/completions",
            {
                "messages": history,
                # The chat route takes a flag where completions take a count.
                "logprobs": True,
                "offload_params": {
                    "ng_capture": CaptureAdmission(
                        capture_key="tito-chat",
                        model_call_id="second",
                        mode="token_in",
                        parent_call_id="first",
                        prev_len=len(parent),
                        parent_chain_hash=root_coords["chain_hash"],
                        staging_chain=[root_coords["staging_key"]],
                    ).model_dump(mode="json")
                },
            },
        )

        _, record = _staged_call(source, continuation)
        assert record.prev_len == len(parent)
        # The eight-token reply may or may not have closed its turn.
        appended = tokenizer.encode(_TITO_APPENDED_TURN, add_special_tokens=False)
        if parent[-1] == appended[0]:
            appended = appended[1:]
        assert record.token_ids_delta[: len(appended)] == appended


@pytest.mark.mcore
@pytest.mark.timeout(900)
@pytest.mark.parametrize("skip_weight_load", [False, True])
def test_megatron_generation_non_colocated_refit(
    policy_cluster_separate,
    test_input_data,
    tokenizer,
    skip_weight_load,
):
    """Non-colocated Megatron generation.

    With skip_weight_load, inference-engine initialization is deferred until
    refit delivers the final weight objects. This is required for CUDA graphs
    to capture persistent refit-buffer addresses.
    """
    generation_cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[1],
        use_gpus=True,
        max_colocated_worker_groups=1,
        num_gpus_per_node=1,
        name="megatron-generation-test-generation-cluster",
    )
    if (
        policy_cluster_separate.num_gpus_per_node < 1
        or generation_cluster.num_gpus_per_node < 1
    ):
        pytest.skip("Need at least two GPUs across separate clusters")

    config = deepcopy(basic_megatron_test_config)

    policy = None
    mg = None
    try:
        policy = Policy(
            cluster=policy_cluster_separate, config=config, tokenizer=tokenizer
        )

        # construction guard: skip_weight_load requires a dedicated inference
        # policy; wrapping an existing (colocated) policy must be rejected.
        with pytest.raises(AssertionError):
            MegatronGeneration(
                config=config,
                tokenizer=tokenizer,
                policy=policy,
                skip_weight_load=True,
            )

        mg = MegatronGeneration(
            config=config,
            tokenizer=tokenizer,
            cluster=generation_cluster,
            skip_weight_load=skip_weight_load,
        )
        assert mg._policy_config is not config
        assert mg._policy_config["generation"] is not config["generation"]
        assert (
            mg._policy_config["generation"]["mcore_generation_config"]
            is not config["generation"]["mcore_generation_config"]
        )

        # Wire the refit collective the way grpo.setup does: through the
        # weight synchronizer, which refit_policy_generation dispatches to.
        mg.weight_synchronizer = MegatronWeightSynchronizer(
            policy,
            mg,
            colocated=False,
            train_cluster=policy_cluster_separate,
            inference_cluster=generation_cluster,
        )
        mg.weight_synchronizer.init_communicator()

        # refit the inference engine from the training weights, then generate
        refit_policy_generation(policy, mg, False)
        # Greedy needs to be false because processed logprobs doesn't handle it well.
        outputs = mg.generate(test_input_data, greedy=False)
        _assert_valid_generation_output(outputs, test_input_data)
        generated_texts = tokenizer.batch_decode(
            outputs["output_ids"], skip_special_tokens=True
        )
        assert all(len(t) > 0 for t in generated_texts), "Some texts are empty"

        # Training-policy logprobs must match generation-policy logprobs.
        # A broken refit would fail this test.
        fprop_data = BatchedDataDict(
            {
                "input_ids": outputs["output_ids"],
                "input_lengths": outputs["unpadded_sequence_lengths"],
            }
        )
        policy.prepare_for_lp_inference()
        train_logprobs = policy.get_logprobs(fprop_data)["logprobs"]
        gen_mask = torch.zeros_like(outputs["logprobs"], dtype=torch.bool)
        for i, (start, end) in enumerate(
            zip(test_input_data["input_lengths"], outputs["unpadded_sequence_lengths"])
        ):
            gen_mask[i, start:end] = True
        abs_diff = (outputs["logprobs"] - train_logprobs).abs().masked_select(gen_mask)
        avg_prob_mult_error = torch.exp(abs_diff).mean()
        assert avg_prob_mult_error <= 1.05, (
            f"generation logprobs diverge from training-policy logprobs "
            f"(avg prob mult error {avg_prob_mult_error:.4f}); inference weights "
            f"do not match training weights after refit"
        )
    finally:
        if mg is not None:
            mg.shutdown()
        if policy is not None:
            policy.shutdown()
        try:
            generation_cluster.shutdown()
        except Exception as e:
            print(f"Error during generation_cluster shutdown: {e}")
        gc.collect()
        torch.cuda.empty_cache()


class _CapturingPortHolder:
    """Stand-in for the RemoteHeldPortReservation actor.

    Records the scheduling strategies it is pinned to, in creation order, and
    returns one (ip, port) per holder instead of binding real sockets on real
    placement groups. Ports repeat across nodes on purpose: only the (node, port)
    pair has to be unique, which is what the real holders bind.
    """

    scheduling_strategies: list = []
    _next_index = 0

    @classmethod
    def reset(cls):
        cls.scheduling_strategies = []
        cls._next_index = 0

    @classmethod
    def options(cls, *, scheduling_strategy):
        cls.scheduling_strategies.append(scheduling_strategy)
        return cls

    @classmethod
    def remote(cls):
        index = cls._next_index
        cls._next_index += 1
        address = (f"10.0.0.{index}", 4321)
        return SimpleNamespace(address=SimpleNamespace(remote=lambda: address))


def _bundles_via_worker_group(sorted_bundle_indices, group_size, placement_groups):
    """The (pg index, bundle) each RANK actually lands on, reconstructed from the live code.

    Mirrors lm_policy.py's tied_groups for a unified PG and RayWorkerGroup's
    default per-node tuples otherwise, then RayWorkerGroup's single-placement-
    group collapse -- the two branches reserve_http_server_addresses must agree
    with.

    Deliberately a hand-copy rather than a call into the code under test (or a
    shared helper): sharing the implementation would make the assertion a
    tautology. The cost is that this copy is frozen -- if the worker-group
    placement rule ever changes, update it by hand; grpo.py's runtime
    served-vs-reserved URL check is the net for that direction.
    """
    if sorted_bundle_indices is not None:
        # lm_policy.py: tied_groups = [(i // group_size, [b]) for i, b in ...]
        tied_groups = [
            (i // group_size, [bundle_idx])
            for i, bundle_idx in enumerate(sorted_bundle_indices)
        ]
    else:
        # RayWorkerGroup.__init__: bundle_indices_list.append((i, [bundle_idx]))
        tied_groups = [
            (pg_idx, [bundle_idx])
            for pg_idx, pg in enumerate(placement_groups)
            for bundle_idx in range(pg.bundle_count)
        ]
    # RayWorkerGroup collapses the group index when there is only one PG.
    if len(placement_groups) == 1:
        return [(0, bundles[0]) for _, bundles in tied_groups]
    return [(pg_idx, bundles[0]) for pg_idx, bundles in tied_groups]


@pytest.fixture
def patched_holder(monkeypatch):
    monkeypatch.setattr(
        megatron_generation, "RemoteHeldPortReservation", _CapturingPortHolder
    )
    # ray.get here only unwraps the holder's (ip, port); no real Ray involved.
    monkeypatch.setattr(megatron_generation.ray, "get", lambda ref: ref)
    _CapturingPortHolder.reset()
    return _CapturingPortHolder


@pytest.mark.mcore
@pytest.mark.parametrize(
    "sorted_bundle_indices, model_parallel_size",
    [
        # Unified cross-node PG: topology sort can make rank 0 a bundle other
        # than 0, so a naive "bundle 0" prediction would bind the wrong node.
        ([3, 1, 0, 2], 1),
        ([3, 1, 0, 2], 2),
        # Per-node PGs: no sorted indices, ranks walk each PG's bundles in turn.
        (None, 1),
        (None, 2),
    ],
)
def test_reserve_http_server_addresses_pins_every_frontend_bundle(
    patched_holder, sorted_bundle_indices, model_parallel_size
):
    """Each reserved address must sit on the bundle its frontend rank will occupy.

    reserve_http_server_addresses publishes the OpenAI server URLs to NeMo Gym
    *before* any worker exists, pinning one port holder to the (placement_group,
    bundle) it predicts each frontend rank will occupy. That prediction is a
    second, hand-written copy of the placement lm_policy.py / RayWorkerGroup
    actually perform: if the two ever disagree a holder binds the wrong node,
    the pre-published URL is unreachable, and the served-vs-reserved check fails
    loud at runtime. Pins the prediction to a hand-reconstruction of that
    placement so the two copies cannot silently drift. This stays in the MCore
    lane because the placement prediction mirrors MCore's inference frontend
    topology.

    Reserving one address per frontend is the point: Gym spreads sessions over
    the URLs it is handed, so a single reservation would pin every session to
    one frontend however many the engine goes on to start.
    """
    if sorted_bundle_indices is not None:
        placement_groups = [SimpleNamespace(bundle_count=4)]
    else:
        placement_groups = [
            SimpleNamespace(bundle_count=2),
            SimpleNamespace(bundle_count=2),
        ]
    cluster = SimpleNamespace(
        num_gpus_per_node=2,
        _sorted_bundle_indices=sorted_bundle_indices,
        get_placement_groups=lambda: placement_groups,
        world_size=lambda: 4,
    )
    config = {
        "megatron_cfg": {
            "tensor_model_parallel_size": model_parallel_size,
            "pipeline_model_parallel_size": 1,
            "expert_model_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "context_parallel_size": 1,
        },
        "generation": {
            "colocated": {"enabled": True},
            "mcore_generation_config": {
                # This is an override block, not a complete Megatron config.
                "expose_http_server": True,
            },
        },
    }

    urls, rank_to_port, holders = MegatronGeneration.reserve_http_server_addresses(
        cluster, config
    )

    expected_ranks = list(range(0, 4, model_parallel_size))
    expected_placement = _bundles_via_worker_group(
        sorted_bundle_indices, cluster.num_gpus_per_node, placement_groups
    )
    assert list(rank_to_port) == expected_ranks
    assert len(urls) == len(holders) == len(expected_ranks)

    # Each holder -- and thus each pre-published URL's node -- must sit on the
    # exact (placement_group, bundle) its frontend rank will occupy.
    for strategy, rank in zip(patched_holder.scheduling_strategies, expected_ranks):
        pg_index, bundle_index = expected_placement[rank]
        assert strategy.placement_group is placement_groups[pg_index]
        assert strategy.placement_group_bundle_index == bundle_index

    assert urls == [f"http://10.0.0.{i}:4321/v1" for i in range(len(expected_ranks))]
    assert all(port == 4321 for port in rank_to_port.values())


@pytest.mark.mcore
def test_frontend_ranks_uses_dedicated_colocated_inference_layout():
    """A colocated reshard reserves frontends for its serving layout, not training TP."""
    cluster = SimpleNamespace(world_size=lambda: 2)
    config = {
        "megatron_cfg": {
            "tensor_model_parallel_size": 2,
            "pipeline_model_parallel_size": 1,
            "expert_model_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "context_parallel_size": 1,
            "transformer_impl": "transformer_engine",
            "sequence_parallel": False,
        },
        "generation": {
            "colocated": {"enabled": True},
            "mcore_generation_config": {
                "tensor_model_parallel_size": 1,
                "transformer_impl": "inference_optimized",
                "sequence_parallel": True,
            },
        },
    }

    assert MegatronGeneration.frontend_ranks(cluster, config) == [0, 1]


def _mp_coordinator_ranks(tp: int, pp: int, world_size: int) -> list[int]:
    """Ranks satisfying MCore's `is_mp_coordinator`, by explicit decomposition.

    Per-rank rather than a stride: sharing frontend_ranks' formula would make
    the assertion a tautology. CP and DP cancel, so they take no parameter.
    """
    ranks_per_pp_stage = world_size // pp
    return [
        rank
        for rank in range(world_size)
        if rank % tp == 0 and rank // ranks_per_pp_stage == 0
    ]


@pytest.mark.mcore
@pytest.mark.parametrize(
    "tp, cp, pp, world_size",
    [
        (1, 1, 1, 8),
        (2, 1, 1, 8),
        (4, 1, 1, 16),
        (2, 2, 1, 8),
        # PP > 1: a TP*PP stride picks 0 and 4 here instead of 0 and 2.
        (2, 1, 2, 8),
        (2, 2, 2, 16),
        (4, 1, 2, 16),
    ],
)
def test_frontend_ranks_matches_is_mp_coordinator(tp, cp, pp, world_size):
    """frontend_ranks is a driver-side copy of the engine's own predicate.

    Reservation runs before any worker exists, so the set must be predicted.
    `is_mp_coordinator` needs a real engine, so without this the copy only
    drifts loudly on a multi-node nightly.
    """
    cluster = SimpleNamespace(world_size=lambda: world_size)
    config = {
        "megatron_cfg": {
            "tensor_model_parallel_size": tp,
            "pipeline_model_parallel_size": pp,
            "expert_model_parallel_size": 1,
            "expert_tensor_parallel_size": 1,
            "context_parallel_size": cp,
        },
        "generation": {
            "colocated": {"enabled": True},
            "mcore_generation_config": {"expose_http_server": True},
        },
    }

    assert MegatronGeneration.frontend_ranks(cluster, config) == _mp_coordinator_ranks(
        tp, pp, world_size
    )


@pytest.mark.mcore
def test_finish_generation_clears_router_replay_record_state(monkeypatch):
    """A colocated hand-off must leave no MInf record state on the routers.

    MInf puts every registered router in RECORD and attaches its fixed-size
    route buffer. Without a dedicated inference model these are the training
    model's routers, and a following forward that does not replay (the
    reference-policy pass) would record into that buffer and overflow it.
    """
    from megatron.core.transformer.moe.router_replay import (
        RouterReplay,
        RouterReplayAction,
    )

    from nemo_rl.models.generation.megatron import megatron_worker as worker_module

    RouterReplay.clear_global_router_replay_instances()
    try:
        replay = RouterReplay()
        replay.set_router_replay_action(RouterReplayAction.RECORD)
        replay.set_static_buffer(torch.zeros(16, 2, dtype=torch.long))
        assert replay.router_replay_action is RouterReplayAction.RECORD
        assert replay.static_buffer is not None

        worker = object.__new__(MegatronGenerationMixin)
        worker.rank = 0
        worker.cfg = {
            "generation": {
                "mcore_generation_config": {
                    "cuda_graph_impl": "none",
                    "async_sched_mode": "legacy",
                }
            }
        }
        worker.is_generation_colocated = True
        worker._router_replay_enabled = True
        # The engine was already put to sleep by an earlier call: the clear
        # must not hide behind the sleep path.
        worker._inference_engine_initialized = True
        worker._inference_engine_asleep = True
        worker.inference_model = None
        worker._sleep = lambda: pytest.fail("engine was already asleep")
        worker._inference_model_and_media_parts = lambda: (
            torch.nn.Module(),
            None,
        )
        monkeypatch.setattr(worker_module, "log_gpu_memory", lambda tag: None)

        worker.finish_generation()

        assert replay.router_replay_action is None
        assert replay.static_buffer is None
        # The router list itself is left alone: MInf reads it on every step.
        assert RouterReplay.global_router_replay_instances == [replay]
    finally:
        RouterReplay.clear_global_router_replay_instances()
