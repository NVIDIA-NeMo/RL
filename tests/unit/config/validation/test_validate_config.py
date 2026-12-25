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
import ast
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from pydantic import BaseModel, ValidationError

from nemo_rl.config import EntryPoint, validate_config, validation
from nemo_rl.config.validation import config_overrides
from nemo_rl.config.validation.incompatible_checks.generation import check_generation
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.unsupported_checks.generation import (
    check_generation as check_generation_support,
)
from nemo_rl.config.validation.unsupported_checks.other import check_other
from tests.unit.models.generation.config_validation import (
    GenerationTestConfig,
    single_controller_config,
)

REPO_ROOT = Path(__file__).resolve().parents[4]

# The entrypoints under test are every file under ENTRYPOINTS_DIRS that imports
# MasterConfig, plus ENTRYPOINTS_EXTRA_FILES.
ENTRYPOINTS_DIRS = ["examples", "research"]
ENTRYPOINTS_EXTRA_FILES = [
    REPO_ROOT / "tools" / "refit_verifier.py",
    # The SingleController launchers under examples/ resolve their config here.
    REPO_ROOT / "nemo_rl/algorithms/single_controller_utils/entrypoint_utils.py",
]


def _entrypoints() -> list[Path]:
    """Every module under ENTRYPOINTS_DIRS that imports MasterConfig, plus the extras."""
    found = []
    for directory in ENTRYPOINTS_DIRS:
        for path in sorted((REPO_ROOT / directory).rglob("*.py")):
            if "tests" in path.parts:
                continue
            # Importing it, not defining it
            if any(
                alias.name == "MasterConfig"
                for node in ast.walk(ast.parse(path.read_text()))
                if isinstance(node, ast.ImportFrom)
                for alias in node.names
            ):
                found.append(path)
    assert found, "No entrypoints found"
    return found + ENTRYPOINTS_EXTRA_FILES


@pytest.mark.parametrize(
    "entrypoint", _entrypoints(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_every_entrypoint_validates_config(entrypoint):
    tree = ast.parse(entrypoint.read_text())
    path = entrypoint.relative_to(REPO_ROOT)
    calls = {
        ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)
    }
    assert "validate_config" in calls, f"{path} must call validate_config"
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            assert ast.unparse(node.value.func).split(".")[-1] != "validate_config", (
                f"{path} must use the model returned by validate_config"
            )
    for name in calls:
        assert name not in {"MasterConfig", "MasterConfig.model_validate"}, (
            f"{path} must not call {name} directly"
        )
        assert name.split(".")[-1] not in {
            "check_outdated_config",
            "check_incompatible_config",
            "check_unsupported_feature",
            "apply_config_overrides",
        }, f"{path} must not call {name} directly"


def test_validation_order(monkeypatch):
    stages = Mock()
    monkeypatch.setattr(validation, "apply_config_overrides", stages.overrides)
    monkeypatch.setattr(validation, "check_outdated_config", stages.outdated)
    monkeypatch.setattr(validation, "check_incompatible_config", stages.incompatible)
    monkeypatch.setattr(validation, "check_unsupported_feature", stages.unsupported)

    class Config(BaseModel):
        steps: int

        def model_post_init(self, context):
            stages.schema(self.steps)

    raw = {"steps": "3"}
    entrypoint = EntryPoint.GRPO
    model = validate_config(raw, entrypoint=entrypoint, config_type=Config)
    assert stages.mock_calls == [
        call.overrides(raw, entrypoint=entrypoint),
        call.outdated(raw),
        call.schema(3),
        call.incompatible(model, entrypoint=entrypoint),
        call.unsupported(model, entrypoint=entrypoint),
    ]


def test_eval_skips_training_dataset_migration(monkeypatch):
    class Config(BaseModel):
        data: dict[str, str]

    check_incompatible = Mock()
    check_unsupported = Mock()
    monkeypatch.setattr(validation, "check_incompatible_config", check_incompatible)
    monkeypatch.setattr(validation, "check_unsupported_feature", check_unsupported)
    raw = {"data": {"dataset_name": "eval"}}
    model = validate_config(raw, entrypoint=EntryPoint.EVAL, config_type=Config)
    assert model == Config(data=raw["data"])
    check_incompatible.assert_called_once_with(model, entrypoint=EntryPoint.EVAL)
    check_unsupported.assert_called_once_with(model, entrypoint=EntryPoint.EVAL)

    with pytest.raises(ValueError, match="data has no train section"):
        validate_config(raw, entrypoint=EntryPoint.GRPO, config_type=Config)


def test_non_string_key_raises_validation_error():
    class Config(BaseModel, extra="forbid"):
        steps: int

    with pytest.raises(ValidationError, match="invalid_key"):
        validate_config(
            {"steps": 3, 1: "invalid"}, entrypoint=EntryPoint.EVAL, config_type=Config
        )


def test_dataset_overrides_fill_only_missing_fields():
    data = {
        "default": {"dataset_name": "sft", "prompt_file": "default.txt", "seed": 42},
        "train": [{"prompt_file": None}, {"dataset_name": "custom", "seed": 0}],
        "validation": {},
    }
    validation.apply_config_overrides({"data": data}, entrypoint=EntryPoint.SFT)

    assert data["train"] == [
        {"dataset_name": "sft", "prompt_file": None, "seed": 42},
        {"dataset_name": "custom", "prompt_file": "default.txt", "seed": 0},
    ]
    assert data["validation"] == data["default"]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("apply_nemo_gym_overrides", "apply_vllm_overrides"),
        ("apply_nemo_gym_overrides", "apply_trtllm_overrides"),
        ("apply_nemo_gym_overrides", "apply_megatron_generation_overrides"),
        ("apply_vllm_overrides", "apply_lora_refit_overrides"),
        ("apply_vllm_overrides", "apply_data_overrides"),
        ("apply_vllm_overrides", "apply_nemo_gym_actor_overrides"),
    ],
)
def test_override_dependencies(monkeypatch, first, second):
    stages = Mock()
    monkeypatch.setattr(config_overrides, first, stages.first)
    monkeypatch.setattr(config_overrides, second, stages.second)

    validation.apply_config_overrides({}, entrypoint=EntryPoint.GRPO)

    assert [name for name, _, _ in stages.mock_calls] == ["first", "second"]


@pytest.mark.parametrize("entrypoint", [EntryPoint.GRPO, EntryPoint.SINGLE_CONTROLLER])
def test_video_overrides_share_sampling_settings(entrypoint):
    video = {
        "num_frames": 64,
        "sampling_style": "nemotron_vl",
        "temporal_patch_size": 2,
    }
    kwargs = {"limit_mm_per_prompt": {"video": {"count": 1, "num_frames": 8}}}
    generation = {
        "backend": "vllm",
        "vllm_cfg": {"video": video},
        "vllm_kwargs": kwargs,
    }
    policy = {"generation": generation, "tokenizer": {}}
    data = {
        "default": {"num_frames": 8},
        "train": {},
        "validation": [{"num_frames": 16}],
    }
    validation.apply_config_overrides(
        {"policy": policy, "data": data}, entrypoint=entrypoint
    )

    assert policy["tokenizer"]["video"]["num_frames"] == 64
    assert kwargs["limit_mm_per_prompt"]["video"] == {"count": 1, "num_frames": 64}
    assert kwargs["media_io_kwargs"]["video"]["num_frames"] == 64
    assert data["train"] == {
        "num_frames": 64,
        "video_sampling_style": "nemotron_vl",
        "video_temporal_patch_size": 2,
    }
    assert data["validation"][0]["num_frames"] == 16


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (None, "vllm_kwargs is required"),
        ({}, "limit_mm_per_prompt must configure video"),
        ({"limit_mm_per_prompt": {}}, "limit_mm_per_prompt.video must be a mapping"),
        (
            {"limit_mm_per_prompt": {"video": {}}, "media_io_kwargs": None},
            "media_io_kwargs must be a mapping",
        ),
        (
            {"limit_mm_per_prompt": {"video": {}}, "media_io_kwargs": {"video": 1}},
            "media_io_kwargs.video must be a mapping",
        ),
    ],
)
def test_vllm_video_requires_request_mappings(kwargs, message):
    class Config(BaseModel):
        policy: dict

    video = {
        "num_frames": 64,
        "sampling_style": "nemotron_vl",
        "temporal_patch_size": 2,
    }
    generation = {
        "backend": "vllm",
        "vllm_cfg": {"video": video},
        "vllm_kwargs": kwargs,
    }
    raw = {"policy": {"generation": generation, "tokenizer": {}}}
    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)
    with pytest.raises(ValueError, match=message):
        check_generation(Config(policy=raw["policy"]), entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize(
    "backend, dynamo",
    [
        ("vllm", False),
        ("vllm", True),
        ("megatron", False),
        ("megatron", True),
        ("trtllm", False),
    ],
)
def test_gym_overrides_enable_only_the_selected_backend(
    backend: str, dynamo: bool
) -> None:
    generation = {
        "backend": backend,
        "dynamo": dynamo,
        "vllm_cfg": {"async_engine": False, "expose_http_server": False},
        "mcore_generation_config": {"expose_http_server": False},
        "trtllm_cfg": {"async_engine": False, "expose_http_server": False},
    }
    config = {
        "policy": {"generation": generation},
        "env": {"should_use_nemo_gym": True},
    }

    validation.apply_config_overrides(config, entrypoint=EntryPoint.GRPO)

    vllm = generation["vllm_cfg"]
    assert vllm["async_engine"] is (backend == "vllm")
    assert vllm["expose_http_server"] is (backend == "vllm")
    mcore_generation = generation["mcore_generation_config"]
    assert mcore_generation["expose_http_server"] is (
        backend == "megatron" and not dynamo
    )
    trtllm = generation["trtllm_cfg"]
    assert trtllm["async_engine"] is (backend == "trtllm")
    assert trtllm["expose_http_server"] is (backend == "trtllm")


@pytest.mark.parametrize(
    "entrypoint", [EntryPoint.GRPO, EntryPoint.EVAL, EntryPoint.SINGLE_CONTROLLER]
)
def test_dynamo_enables_async_vllm_without_exposing_http(entrypoint):
    vllm = {"async_engine": False, "expose_http_server": False}
    generation = {"backend": "vllm", "dynamo": True, "vllm_cfg": vllm}
    if entrypoint == EntryPoint.EVAL:
        config = {"generation": generation}
    else:
        config = {"policy": {"generation": generation}}

    validation.apply_config_overrides(config, entrypoint=entrypoint)

    assert vllm["async_engine"] is True
    assert vllm["expose_http_server"] is False
    assert vllm["skip_tokenizer_init"] is (entrypoint != EntryPoint.EVAL)
    if entrypoint == EntryPoint.SINGLE_CONTROLLER:
        check_generation(
            single_controller_config(config["policy"]), entrypoint=entrypoint
        )


@pytest.mark.parametrize(
    "stop_strings, settings, expected",
    [
        (None, {}, True),
        ([], {}, False),
        (["stop"], {}, False),
        (None, {"expose_http_server": True}, False),
        (None, {"skip_tokenizer_init": False}, False),
        (["stop"], {"skip_tokenizer_init": True}, True),
    ],
)
def test_vllm_tokenizer_overrides(stop_strings, settings, expected):
    generation = {"backend": "vllm", "stop_strings": stop_strings, "vllm_cfg": settings}
    validation.apply_config_overrides(
        {"policy": {"generation": generation}}, entrypoint=EntryPoint.GRPO
    )
    assert settings["skip_tokenizer_init"] is expected


@pytest.mark.parametrize("expose_http_server", [None, False, True])
@pytest.mark.parametrize("skip_tokenizer_init", [None, False, True])
def test_dynamo_gym_requires_tokenizer(expose_http_server, skip_tokenizer_init):
    vllm = {}
    if expose_http_server is not None:
        vllm["expose_http_server"] = expose_http_server
    if skip_tokenizer_init is not None:
        vllm["skip_tokenizer_init"] = skip_tokenizer_init
    generation = {
        "backend": "vllm",
        "dynamo": True,
        "stop_strings": None,
        "colocated": {"enabled": False},
        "vllm_cfg": vllm,
    }
    raw = {"policy": {"generation": generation}, "env": {"should_use_nemo_gym": True}}

    validation.apply_config_overrides(raw, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    assert vllm["expose_http_server"] is True
    assert vllm["skip_tokenizer_init"] is bool(skip_tokenizer_init)

    config = single_controller_config(raw["policy"])
    config.env = raw["env"]
    if skip_tokenizer_init:
        with pytest.raises(ValueError, match="skip_tokenizer_init=false"):
            check_generation(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)
    else:
        check_generation(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize("dynamo", [False, True])
@pytest.mark.parametrize(
    "vllm_kwargs",
    [
        None,
        {},
        {"scheduling_policy": None},
        {"scheduling_policy": "priority", "seed": 3},
    ],
)
def test_vllm_turn_priority_overrides(dynamo, vllm_kwargs):
    generation = {
        "backend": "vllm",
        "dynamo": dynamo,
        "vllm_cfg": {"prioritize_later_turns": True},
    }
    if vllm_kwargs is not None:
        generation["vllm_kwargs"] = vllm_kwargs.copy()
    raw = {"policy": {"generation": generation}, "env": {"should_use_nemo_gym": True}}

    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)

    assert generation["vllm_kwargs"] == {
        **(vllm_kwargs or {}),
        "scheduling_policy": "priority",
    }
    assert raw["env"]["nemo_gym"]["turn_priority"] is True
    config = GenerationTestConfig(policy=raw["policy"], env=raw["env"])
    check_generation(config, entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize(
    "method, num_tokens, error",
    [
        ("eagle3", 1, "policy.draft.enabled=true"),
        ("mtp", 1, "MTP draft weights"),
        ("deepseek_mtp", 1, "MTP draft weights"),
        ("mtp", 0, None),
    ],
)
def test_vllm_reload_refit_weight_sources(method, num_tokens, error):
    generation = {
        "backend": "vllm",
        "vllm_cfg": {"refit_with_reload_api": True},
        "vllm_kwargs": {
            "speculative_config": {
                "method": method,
                "num_speculative_tokens": num_tokens,
            }
        },
    }
    policy = {
        "generation": generation,
        "megatron_cfg": {"enabled": True, "mtp_num_layers": 1},
    }
    if method == "eagle3":
        policy["draft"] = {"enabled": True}
        policy["megatron_cfg"]["mtp_num_layers"] = 0

    entrypoint = EntryPoint.SINGLE_CONTROLLER
    validation.apply_config_overrides({"policy": policy}, entrypoint=entrypoint)

    assert generation["_draft_weights_from_refit"] is (method == "eagle3")
    assert generation["_mtp_weights_from_refit"] is (method != "eagle3")
    assert generation["_draft_full_refit"] is False
    config = GenerationTestConfig(policy=policy)
    if error:
        with pytest.raises(ValueError, match=error):
            check_cross_section(config, entrypoint=entrypoint)
    else:
        check_cross_section(config, entrypoint=entrypoint)


@pytest.mark.parametrize("draft_enabled", [False, True])
def test_vllm_automodel_full_draft_refit(draft_enabled):
    generation = {"backend": "vllm", "vllm_cfg": {}}
    policy = {
        "generation": generation,
        "automodel_cfg": {"enabled": True},
        "draft": {"enabled": draft_enabled},
    }

    validation.apply_config_overrides({"policy": policy}, entrypoint=EntryPoint.GRPO)

    assert generation["_draft_weights_from_refit"] is draft_enabled
    assert generation["_draft_full_refit"] is draft_enabled
    assert generation["_mtp_weights_from_refit"] is False


@pytest.mark.parametrize(
    "entrypoint",
    [
        EntryPoint.GRPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
        EntryPoint.PPO,
    ],
)
def test_gym_actor_stop_settings(entrypoint):
    generation = {
        "backend": "vllm",
        "vllm_cfg": {},
        "stop_strings": ["stop"],
        "stop_token_ids": [1],
    }
    raw = {"policy": {"generation": generation}, "env": {"should_use_nemo_gym": True}}
    validation.apply_config_overrides(raw, entrypoint=entrypoint)

    if entrypoint == EntryPoint.PPO:
        assert generation["stop_strings"] == ["stop"]
        assert generation["stop_token_ids"] == [1]
    else:
        assert generation["stop_strings"] is None
        assert generation["stop_token_ids"] is None


@pytest.mark.parametrize("explicit", [False, True])
def test_gym_actor_uses_resolved_vlm_tokenizer(explicit):
    gym = {"tokenizer_config": {"name": "custom"}} if explicit else {}
    policy = {
        "is_vlm": True,
        "tokenizer": {},
        "generation": {
            "backend": "vllm",
            "vllm_cfg": {
                "video": {
                    "num_frames": 64,
                    "sampling_style": "nemotron_vl",
                    "temporal_patch_size": 2,
                }
            },
            "vllm_kwargs": {"limit_mm_per_prompt": {"video": {}}},
        },
    }
    raw = {"policy": policy, "env": {"should_use_nemo_gym": True, "nemo_gym": gym}}
    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)

    if explicit:
        assert gym["tokenizer_config"] == {"name": "custom"}
    else:
        assert gym["tokenizer_config"] == {"video": {"num_frames": 64}}
        assert gym["tokenizer_config"] is not policy["tokenizer"]


def test_gym_rejects_unsupported_backend():
    config = GenerationTestConfig(
        policy={"generation": {"backend": "unsupported"}},
        env={"should_use_nemo_gym": True},
    )
    with pytest.raises(ValueError, match="unsupported generation.*NeMo Gym"):
        check_generation_support(config, entrypoint=EntryPoint.GRPO)


class GymDataConfig(BaseModel):
    data: dict
    env: dict = {"should_use_nemo_gym": True}
    token_capture: dict | None = None


@pytest.mark.parametrize("capture_enabled", [False, True])
@pytest.mark.parametrize("tile_cap", [0, 4])
@pytest.mark.parametrize(
    "section,as_list",
    [
        ("default", False),
        ("train", False),
        ("train", True),
        ("validation", False),
        ("validation", True),
    ],
)
def test_gym_rejects_image_tile_cap_before_worker_setup(
    section: str, as_list: bool, tile_cap: int, capture_enabled: bool
) -> None:
    dataset = {"image_max_num_tiles": tile_cap}
    config = GymDataConfig(
        data={section: [{}, dataset] if as_list else dataset},
        token_capture={"enabled": capture_enabled},
    )
    with pytest.raises(ValueError, match="image_max_num_tiles is not supported"):
        check_other(config, entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize("tile_option", [{}, {"image_max_num_tiles": None}])
def test_gym_allows_unset_image_tile_cap(tile_option: dict) -> None:
    config = GymDataConfig(
        data={"default": tile_option, "train": [tile_option], "validation": None},
    )
    check_other(config, entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize(
    ("entrypoint", "transport", "explicit", "expected"),
    [
        (EntryPoint.GRPO, "nixl", None, "dummy"),
        (EntryPoint.GRPO, None, "auto", "auto"),
        (EntryPoint.GRPO, "vllm_s3_sparse", "dummy", "auto"),
        (EntryPoint.GRPO, "vllm_zmq_sparse", "dummy", "auto"),
        (EntryPoint.EVAL, None, None, "auto"),
    ],
)
def test_vllm_load_format(entrypoint, transport, explicit, expected):
    vllm = {"load_format": explicit} if explicit else {}
    generation = {"backend": "vllm", "vllm_cfg": vllm, "refit_transport": transport}
    raw = {"generation": generation}
    if entrypoint != EntryPoint.EVAL:
        raw = {"policy": raw}

    validation.apply_config_overrides(raw, entrypoint=entrypoint)

    assert vllm["load_format"] == expected


@pytest.mark.parametrize(
    ("method", "draft_refit", "num_tokens", "expected"),
    [
        ("eagle3", False, 1, "auto"),
        ("eagle3", False, 0, "dummy"),
        ("eagle3", True, 1, "dummy"),
        # MTP can load just the draft layer from disk after refit supplies the base model.
        ("deepseek_mtp", False, 1, "dummy"),
        ("mtp", False, 1, "dummy"),
    ],
)
def test_vllm_speculative_load_format(method, draft_refit, num_tokens, expected):
    generation = {
        "backend": "vllm",
        "vllm_cfg": {},
        "vllm_kwargs": {
            "speculative_config": {
                "method": method,
                "num_speculative_tokens": num_tokens,
            }
        },
    }
    raw = {"policy": {"generation": generation, "draft": {"enabled": draft_refit}}}

    if expected == "auto":
        with pytest.warns(UserWarning, match="Speculative decoding is enabled"):
            validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)
    else:
        validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)
    assert generation["vllm_cfg"]["load_format"] == expected
    assert generation["_draft_weights_from_refit"] is draft_refit


def test_megatron_overrides_preserve_requested_layout_for_validation():
    megatron = {
        "enabled": True,
        "context_parallel_size": 4,
        "activation_checkpointing": True,
        "freeze_params_regex": "layers",
        "model_overrides": {"training": True},
    }
    mcore_generation_overrides = {
        "transformer_impl": "inference_optimized",
        "context_parallel_size": 2,
        "expert_tensor_parallel_size": 2,
        "model_overrides": {"inference": True},
    }
    generation = {
        "backend": "megatron",
        "mcore_generation_config": mcore_generation_overrides,
    }
    raw = {
        "policy": {"megatron_cfg": megatron, "generation": generation},
        "env": {"should_use_nemo_gym": True},
    }

    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)

    mcore_generation = generation["mcore_generation_config"]
    assert mcore_generation["expose_http_server"] is True
    assert mcore_generation["activation_checkpointing"] is False
    assert mcore_generation["context_parallel_size"] == 2
    assert mcore_generation["expert_tensor_parallel_size"] == 2
    assert mcore_generation["freeze_params_regex"] is None
    assert mcore_generation["model_overrides"] == {"inference": True}
    assert megatron["context_parallel_size"] == 4
    assert megatron["model_overrides"] == {"training": True}

    config = GenerationTestConfig(**raw)
    with pytest.raises(ValueError, match="context_parallel_size=1"):
        check_generation_support(config, entrypoint=EntryPoint.GRPO)
    mcore_generation["context_parallel_size"] = 1
    with pytest.raises(ValueError, match="expert_tensor_parallel_size=1"):
        check_generation_support(
            GenerationTestConfig(**raw), entrypoint=EntryPoint.GRPO
        )


@pytest.mark.parametrize(
    ("megatron", "megatron_generation", "message"),
    [
        (
            {},
            {"model_overrides": {"tensor_model_parallel_size": 2}},
            "model_overrides.tensor_model_parallel_size conflicts",
        ),
        (
            {"fp4_cfg": {"enabled": True, "fp4": "e2m1"}},
            {"fp8_cfg": {"enabled": True}},
            "fp8_cfg and fp4_cfg cannot both be enabled",
        ),
        (
            {},
            {"fp4_cfg": {"enabled": True}},
            "Set policy.generation.mcore_generation_config.fp4_cfg.fp4",
        ),
    ],
)
def test_megatron_inference_conflicts_at_startup(
    megatron, megatron_generation, message
):
    raw = {
        "policy": {
            "megatron_cfg": {"enabled": True, **megatron},
            "generation": {
                "backend": "megatron",
                "mcore_generation_config": megatron_generation,
            },
        }
    }
    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)

    with pytest.raises(ValueError, match=message):
        check_generation(GenerationTestConfig(**raw), entrypoint=EntryPoint.GRPO)


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_megatron_engine_override_conflict_at_startup(role):
    generation = {
        "backend": "megatron",
        "dynamo": True,
        "mcore_generation_config": {
            "model_overrides": {"max_requests": 32},
            f"{role}_engine": {"max_requests": 64},
        },
    }
    raw = {"policy": {"megatron_cfg": {"enabled": True}, "generation": generation}}
    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)

    with pytest.raises(
        ValueError,
        match=(
            "model_overrides.max_requests conflicts with "
            f"policy.generation.mcore_generation_config.{role}_engine.max_requests"
        ),
    ):
        check_generation(GenerationTestConfig(**raw), entrypoint=EntryPoint.GRPO)


def test_megatron_generation_resolves_each_engine_once():
    megatron = {
        "enabled": True,
        "context_parallel_size": 4,
        "expert_tensor_parallel_size": 2,
        "tensor_model_parallel_size": 2,
    }
    generation = {
        "backend": "megatron",
        "dynamo": True,
        "mcore_generation_config": {
            "transformer_impl": "inference_optimized",
            "prefill_engine": {"tensor_model_parallel_size": 4},
            "decode_engine": {"max_requests": 16},
        },
    }
    raw = {"policy": {"megatron_cfg": megatron, "generation": generation}}
    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)

    megatron_generation = generation["mcore_generation_config"]
    assert megatron_generation["context_parallel_size"] == 1
    assert megatron_generation["expert_tensor_parallel_size"] == 1
    assert megatron_generation["tensor_model_parallel_size"] == 2
    assert megatron_generation["prefill_engine"]["tensor_model_parallel_size"] == 4
    assert megatron_generation["prefill_engine"]["expert_tensor_parallel_size"] == 1
    assert megatron_generation["decode_engine"]["tensor_model_parallel_size"] == 2
    assert megatron_generation["decode_engine"]["max_requests"] == 16
    assert "max_requests" not in megatron_generation["prefill_engine"]
    assert "prefill_engine" not in megatron_generation["decode_engine"]

    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)
    assert generation["mcore_generation_config"] == megatron_generation


@pytest.mark.parametrize(
    "entrypoint",
    [
        EntryPoint.GRPO,
        EntryPoint.DISTILLATION,
        EntryPoint.SINGLE_CONTROLLER,
        EntryPoint.DPO,
        EntryPoint.MPO,
        EntryPoint.RM,
        EntryPoint.SFT,
        EntryPoint.SFT_V2,
    ],
)
@pytest.mark.parametrize(
    "pretrained", [None, {"format": "megatron_bridge", "path": "/checkpoint"}]
)
def test_pretrained_checkpoint_precedence(entrypoint, pretrained):
    existing = {"format": "megatron_bridge", "path": "/policy-level"}
    policy = {"pretrained_checkpoint": existing}
    raw = {"policy": policy, "checkpointing": {"pretrained_checkpoint": pretrained}}
    validation.apply_config_overrides(raw, entrypoint=entrypoint)
    assert policy["pretrained_checkpoint"] == (
        pretrained if pretrained is not None else existing
    )


@pytest.mark.parametrize("initial_skip", [None, False, True])
@pytest.mark.parametrize("penalty", [0.0, 0.01])
def test_grpo_reference_logprobs_and_generation_metrics(initial_skip, penalty):
    grpo = {"debug_payload_metrics": True}
    if initial_skip is not None:
        grpo["skip_reference_policy_logprobs_calculation"] = initial_skip
    generation = {"backend": "vllm", "vllm_cfg": {}}
    raw = {
        "grpo": grpo,
        "loss_fn": {"reference_policy_kl_penalty": penalty},
        "policy": {"generation": generation},
    }
    validation.apply_config_overrides(raw, entrypoint=EntryPoint.GRPO)
    assert grpo.get("skip_reference_policy_logprobs_calculation") == (
        True if penalty == 0 else initial_skip
    )
    assert generation["_debug_payload_metrics"] is True


@pytest.mark.parametrize(
    "entrypoint", [EntryPoint.GRPO, EntryPoint.PPO, EntryPoint.SINGLE_CONTROLLER]
)
@pytest.mark.parametrize("explicit_path", [None, "/rollout"])
def test_sglang_uses_policy_model_unless_overridden(entrypoint, explicit_path):
    sglang = {} if explicit_path is None else {"model_path": explicit_path}
    generation = {"backend": "sglang", "sglang_cfg": sglang}
    raw = {"policy": {"model_name": "/policy", "generation": generation}}
    validation.apply_config_overrides(raw, entrypoint=entrypoint)
    assert generation["model_name"] == "/policy"
    assert sglang["model_path"] == (explicit_path or "/policy")
