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

import contextlib
import errno
import json
import os
from copy import deepcopy
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, call

import pytest

from nemo_rl.algorithms.rollout_checkpointing import manifest as snapshot_manifest
from nemo_rl.algorithms.rollout_checkpointing.manifest import (
    BOOTSTRAP_COMPATIBILITY_SCHEMA_VERSION,
    BOOTSTRAP_MANIFEST_FILENAME,
    ROLLOUT_SNAPSHOT_MANIFEST_FILENAME,
    ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
    BootstrapCompatibilityIdentity,
    RolloutSnapshotManifest,
    bootstrap_compatibility_identity,
    commit_snapshot,
    ensure_bootstrap_anchor,
    prepare_snapshot_paths,
    prune_bootstrap_snapshots,
    published_snapshot_dirs,
    resolve_latest_snapshot,
    validate_bootstrap_anchor,
)
from nemo_rl.algorithms.single_controller_utils.config import (
    AsyncRLConfig,
    MasterConfig,
    RolloutCheckpointConfig,
    RolloutRecoveryConfig,
    TokenCaptureConfig,
)
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.other import check_other
from nemo_rl.data import DataConfig
from nemo_rl.models.generation.vllm.config import VllmConfig, VllmSpecificArgs
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.draft_config import (
    Eagle3DraftConfig,
    MegatronDFlashDraftConfig,
    MegatronDSparkDraftConfig,
)
from nemo_rl.utils.checkpoint import CheckpointingConfig
from nemo_rl.utils.logger import LoggerConfig


def bootstrap_fingerprint(master_config: MasterConfig) -> str:
    """The digest that decides whether a bootstrap snapshot can be reused."""
    return bootstrap_compatibility_identity(master_config).fingerprint()


class _DumpedConfig:
    def __init__(self, dumped: dict[str, Any]):
        self._dumped = dumped

    def model_dump(self, *, mode: str) -> dict[str, Any]:
        assert mode == "json"
        return self._dumped


def _test_bootstrap_identity(label: str = "v1") -> BootstrapCompatibilityIdentity:
    return BootstrapCompatibilityIdentity(
        schema_version=BOOTSTRAP_COMPATIBILITY_SCHEMA_VERSION,
        excluded_paths=(),
        config={"test_identity": label},
    )


def _test_bootstrap_fingerprint(label: str = "v1") -> str:
    return _test_bootstrap_identity(label).fingerprint()


def _ensure_test_bootstrap_anchor(tmp_path: Path, label: str = "v1") -> Path:
    return ensure_bootstrap_anchor(
        tmp_path,
        identity=_test_bootstrap_identity(label),
    )


def _commit_snapshot(
    anchor,
    *,
    mutation_version: int,
    trainer_version: int = 0,
    fingerprint: str | None = None,
):
    if fingerprint is None:
        fingerprint = _test_bootstrap_fingerprint()
    tmp_path, final_path, _ = prepare_snapshot_paths(anchor)
    manifest = RolloutSnapshotManifest(
        schema_version=ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
        base_train_step=trainer_version,
        trainer_version=trainer_version,
        current_epoch=2,
        sampler_dispatch_index=trainer_version + 1,
        mutation_version=mutation_version,
        rolled_back_train_group_count=0,
        bootstrap_fingerprint=fingerprint,
    )
    (tmp_path / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).write_text(
        json.dumps(manifest.to_dict())
    )
    commit_snapshot(tmp_path, final_path, keep_latest_k=3)
    return final_path


def test_bootstrap_anchor_rejects_different_initial_state(tmp_path):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    assert _ensure_test_bootstrap_anchor(tmp_path) == anchor
    manifest = json.loads((anchor / BOOTSTRAP_MANIFEST_FILENAME).read_text())
    assert manifest["bootstrap_identity"] == _test_bootstrap_identity().to_dict()

    with pytest.raises(
        ValueError,
        match="Existing checkpoint state was not modified",
    ) as error:
        _ensure_test_bootstrap_anchor(tmp_path, "v2")

    assert "test_identity: 'v1' -> 'v2'" in str(error.value)
    assert "bootstrap_fingerprint" not in str(error.value)


def test_validate_bootstrap_anchor_is_read_only(tmp_path: Path) -> None:
    identity = _test_bootstrap_identity()
    anchor = ensure_bootstrap_anchor(tmp_path, identity=identity)
    snapshot = anchor / "rollout_snapshots" / "snapshot_000001"
    snapshot.mkdir(parents=True)
    payload = snapshot / "payload"
    payload.write_text("preserve me")

    before = {
        path.relative_to(anchor): path.read_bytes()
        for path in anchor.rglob("*")
        if path.is_file()
    }
    validate_bootstrap_anchor(anchor, identity=identity)
    after = {
        path.relative_to(anchor): path.read_bytes()
        for path in anchor.rglob("*")
        if path.is_file()
    }

    assert after == before


def test_bootstrap_anchor_mismatch_names_redacted_config_paths(tmp_path: Path) -> None:
    original = _DumpedConfig(
        {
            "policy": {"generation": {"temperature": 1.0}},
            "env": {"service": {"api_key": "secret-one"}},
            "custom_algo": {"service_token": "custom-secret-one"},
        }
    )
    changed = _DumpedConfig(
        {
            "policy": {"generation": {"temperature": 0.7}},
            "env": {"service": {"api_key": "secret-two"}},
            "custom_algo": {"service_token": "custom-secret-two"},
        }
    )
    anchor = ensure_bootstrap_anchor(
        tmp_path,
        identity=bootstrap_compatibility_identity(cast(Any, original)),
    )

    with pytest.raises(ValueError) as error:
        validate_bootstrap_anchor(
            anchor,
            identity=bootstrap_compatibility_identity(cast(Any, changed)),
        )

    message = str(error.value)
    assert "policy.generation.temperature: 1.0 -> 0.7" in message
    assert "secret-one" not in message
    assert "secret-two" not in message
    manifest = (anchor / BOOTSTRAP_MANIFEST_FILENAME).read_text()
    assert "secret-one" not in manifest
    assert "custom-secret-one" not in manifest


@pytest.mark.parametrize("enabled", [False, True])
def test_old_bootstrap_anchor_accepts_staleness_bucket_logging(
    tmp_path: Path, enabled: bool
) -> None:
    sampler = {"name": "windowed", "max_staleness_versions": 3}
    original = _DumpedConfig({"async_rl": {"sampler": sampler}})
    legacy = bootstrap_compatibility_identity(cast(Any, original))
    # The exclusion list is itself stored in every bootstrap anchor.
    assert "async_rl.log_staleness_buckets" not in legacy.excluded_paths
    anchor = ensure_bootstrap_anchor(tmp_path, identity=legacy)
    resumed = _DumpedConfig(
        {"async_rl": {"sampler": sampler, "log_staleness_buckets": enabled}}
    )
    validate_bootstrap_anchor(
        anchor, identity=bootstrap_compatibility_identity(cast(Any, resumed))
    )


@pytest.mark.parametrize("limit", [None, 120])
def test_old_bootstrap_anchor_accepts_validation_limit(
    tmp_path: Path, limit: int | None
) -> None:
    original = _DumpedConfig({"async_rl": {"max_inflight_prompts": 8}})
    legacy = bootstrap_compatibility_identity(cast(Any, original))
    # The exclusion list is itself stored in every bootstrap anchor.
    assert "async_rl.max_inflight_val_prompts" not in legacy.excluded_paths
    anchor = ensure_bootstrap_anchor(tmp_path, identity=legacy)
    resumed = _DumpedConfig(
        {"async_rl": {"max_inflight_prompts": 8, "max_inflight_val_prompts": limit}}
    )
    validate_bootstrap_anchor(
        anchor, identity=bootstrap_compatibility_identity(cast(Any, resumed))
    )


def test_bootstrap_fingerprint_ignores_default_operational_paths() -> None:
    base = {
        "env": {},
        "reward_penalties": {},
        "policy": {
            "model_name": "model-a",
            "optimizer": {"lr": 1.0e-6},
            "generation": {
                "backend": "vllm",
                "temperature": 1.0,
                "colocated": {"enabled": True, "resources": {"gpus": 8}},
                "port_range_low": 3000,
                "port_range_high": 4000,
            },
        },
        "data": {
            "train": [{"data_path": "/datasets/train.jsonl"}],
            "num_workers": 4,
        },
        "grpo": {"num_generations_per_prompt": 4},
        "token_capture": {
            "capture_dir": "/run/one/capture",
            "control_auth_token": "secret-one",
            "control_timeout_s": 60.0,
            "enabled": True,
            "forest": {"enabled": False},
            "num_reassembler_workers": 2,
            "on_capture_failure": "continue",
            "staging_partition": "rollout_staging",
        },
        "async_rl": {
            "sampler": {"name": "windowed", "max_staleness_versions": 1},
            "stall_watchdog": {"interval_s": 30},
        },
        "checkpointing": CheckpointingConfig.model_construct(
            checkpoint_dir="/run/one/checkpoints"
        ),
        "rollout_checkpointing": {"snapshot_attempt_interval_s": 120},
        "rollout_recovery": {
            "target_level": "prefix",
            "gym_prepare_timeout_s": 300.0,
            "prefix_write_max_rows": 256,
            "prefix_write_max_tokens": 4_194_304,
            "prefix_writers": 1,
            "prefix_read_max_rows": 256,
        },
        "cluster": {"num_nodes": 2},
        "logger": LoggerConfig(log_dir="/run/one"),
    }
    operationally_changed = {
        **base,
        "policy": {
            **base["policy"],
            "optimizer": {"lr": 5.0e-7},
            "generation": {
                **base["policy"]["generation"],
                "colocated": {"enabled": False, "resources": {"gpus": 16}},
                "port_range_low": 5000,
                "port_range_high": 6000,
            },
        },
        "data": {**base["data"], "num_workers": 16},
        "token_capture": {
            **base["token_capture"],
            "capture_dir": "/run/two/capture",
            "capture_dir_cleanup": False,
            "control_auth_token": "secret-two",
            "control_timeout_s": 15.0,
            "num_reassembler_workers": 8,
        },
        "async_rl": {
            **base["async_rl"],
            "stall_watchdog": {"interval_s": 5},
            "max_inflight_val_prompts": 120,
        },
        "checkpointing": CheckpointingConfig.model_construct(
            checkpoint_dir="/run/two/checkpoints"
        ),
        "rollout_checkpointing": {"snapshot_attempt_interval_s": 300},
        "rollout_recovery": {
            **base["rollout_recovery"],
            "gym_prepare_timeout_s": 900.0,
            "prefix_write_max_rows": 64,
            "prefix_write_max_tokens": 1_048_576,
            "prefix_writers": 4,
            "prefix_read_max_rows": 1,
        },
        "cluster": {"num_nodes": 8},
        "logger": LoggerConfig(log_dir="/run/two"),
    }

    fingerprint = bootstrap_fingerprint(cast(Any, _DumpedConfig(base)))
    assert fingerprint == bootstrap_fingerprint(
        cast(Any, _DumpedConfig(operationally_changed))
    )


@pytest.mark.parametrize("size", [None, 4096, 2048])
def test_bootstrap_preserves_eagle3_chunk_size_identity(size: int | None) -> None:
    draft = (
        Eagle3DraftConfig()
        if size is None
        else Eagle3DraftConfig(token_chunk_size=size)
    )
    config = MasterConfig.model_construct(policy={"draft": draft})
    legacy = config.model_dump(mode="json")
    if size is None:
        legacy["policy"]["draft"].pop("token_chunk_size", None)

    identity = bootstrap_compatibility_identity(config)
    assert identity == bootstrap_compatibility_identity(
        cast(Any, _DumpedConfig(legacy))
    )
    if size is not None:
        assert identity.config["policy"]["draft"]["token_chunk_size"] == size


@pytest.mark.parametrize(
    "draft",
    [
        MegatronDFlashDraftConfig(
            enabled=True,
            gamma=3,
            anchors_per_sample=1,
            mask_token_id=31,
            target_hidden_state_layer_ids=[1],
        ),
        MegatronDSparkDraftConfig(
            enabled=True,
            block_size=4,
            anchors_per_sample=1,
            mask_token_id=31,
            target_hidden_state_layer_ids=[1],
        ),
    ],
)
def test_bootstrap_ignores_only_operational_draft_probe(
    draft: MegatronDFlashDraftConfig | MegatronDSparkDraftConfig,
) -> None:
    def fingerprint(**changes: Any) -> str:
        config = MasterConfig.model_construct(
            policy={"draft": draft.model_copy(update=changes)}
        )
        return bootstrap_fingerprint(config)

    assert fingerprint() == fingerprint(update_probe_enabled=True)
    assert fingerprint() != fingerprint(loss_weight=0.9)


def test_bootstrap_fingerprint_includes_unknown_config_by_default() -> None:
    base = {"custom_algo": {"semantic_setting": "one"}}
    changed = {"custom_algo": {"semantic_setting": "two"}}

    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) != (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(changed)))
    )


def test_bootstrap_fingerprint_honors_extra_excluded_dotpaths() -> None:
    base = {
        "custom_algo": {
            "semantic_setting": "same",
            "runtime": {"endpoint": "host-one", "port": 1234},
        },
        "rollout_checkpointing": {
            "extra_fingerprint_excluded_paths": ["custom_algo.runtime"]
        },
    }
    runtime_changed = {
        **base,
        "custom_algo": {
            **base["custom_algo"],
            "runtime": {"endpoint": "host-two", "port": 5678},
        },
    }
    semantic_changed = {
        **base,
        "custom_algo": {
            **base["custom_algo"],
            "semantic_setting": "different",
        },
    }

    fingerprint = bootstrap_fingerprint(cast(Any, _DumpedConfig(base)))
    assert fingerprint == bootstrap_fingerprint(
        cast(Any, _DumpedConfig(runtime_changed))
    )
    assert fingerprint != bootstrap_fingerprint(
        cast(Any, _DumpedConfig(semantic_changed))
    )
    identity = bootstrap_compatibility_identity(cast(Any, _DumpedConfig(base)))
    assert identity.config["custom_algo"] == {"semantic_setting": "same"}
    assert "custom_algo.runtime" in identity.excluded_paths


def test_bootstrap_fingerprint_extra_excluded_dotpaths_support_lists() -> None:
    base = {
        "custom_algo": {
            "workers": [
                {"name": "one", "log_dir": "/run/one"},
                {"name": "two", "log_dir": "/run/two"},
            ]
        },
        "rollout_checkpointing": {
            "extra_fingerprint_excluded_paths": ["custom_algo.workers.*.log_dir"]
        },
    }
    changed = {
        **base,
        "custom_algo": {
            "workers": [
                {"name": "one", "log_dir": "/other/one"},
                {"name": "two", "log_dir": "/other/two"},
            ]
        },
    }

    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) == (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(changed)))
    )


@pytest.mark.parametrize(
    "path",
    ["", " custom.path", "custom.path ", ".x", "x.", "x..y", "*", "**"],
)
def test_rollout_checkpoint_config_rejects_invalid_extra_excluded_path(
    path: str,
) -> None:
    config = MasterConfig.model_construct(
        async_rl=AsyncRLConfig(),
        rollout_checkpointing=RolloutCheckpointConfig(
            extra_fingerprint_excluded_paths=[path]
        ),
    )
    with pytest.raises(ValueError, match="extra_fingerprint_excluded_paths"):
        check_other(config, entrypoint=EntryPoint.SINGLE_CONTROLLER)


def test_builtin_fingerprint_exclusions_reference_declared_config_fields() -> None:
    """Keep typed portions of the built-in denylist from silently going stale."""

    def _fields(schema: Any) -> set[str]:
        model_fields = getattr(schema, "model_fields", None)
        if model_fields is not None:
            return set(model_fields)
        return set(schema.__annotations__)

    schemas_by_prefix = {
        (): _fields(MasterConfig),
        ("async_rl",): _fields(AsyncRLConfig),
        ("data",): _fields(DataConfig),
        ("policy",): _fields(PolicyConfig),
        ("policy", "generation"): _fields(VllmConfig),
        ("policy", "generation", "vllm_cfg"): _fields(VllmSpecificArgs),
        ("rollout_checkpointing",): _fields(RolloutCheckpointConfig),
        ("rollout_recovery",): _fields(RolloutRecoveryConfig),
        ("token_capture",): _fields(TokenCaptureConfig),
    }
    for excluded_path in snapshot_manifest._BOOTSTRAP_FINGERPRINT_EXCLUDED_PATHS:
        segments = tuple(excluded_path.split("."))
        for prefix, fields in schemas_by_prefix.items():
            if segments[: len(prefix)] != prefix or len(segments) == len(prefix):
                continue
            next_segment = segments[len(prefix)]
            if not any(character in next_segment for character in "*?["):
                assert next_segment in fields, (
                    f"bootstrap fingerprint exclusion {excluded_path!r} refers to "
                    f"unknown config field {'.'.join((*prefix, next_segment))!r}"
                )


@pytest.mark.parametrize(
    ("section", "changed"),
    [
        ("policy", {"model_name": "model-b"}),
        ("data", {"train": [{"data_path": "/datasets/other.jsonl"}]}),
        ("grpo", {"num_generations_per_prompt": 8}),
        ("token_capture", {"mixed_weight_version_policy": "reject"}),
        ("token_capture", {"defer_routed_experts_to_policy": True}),
        ("token_capture", {"on_capture_failure": "abort"}),
        (
            "async_rl",
            {"sampler": {"name": "windowed", "max_staleness_versions": 2}},
        ),
        ("rollout_recovery", {"target_level": "prompt_group"}),
    ],
)
def test_bootstrap_fingerprint_rejects_rollout_semantic_changes(
    section: str,
    changed: dict[str, Any],
) -> None:
    base = {
        "env": {},
        "reward_penalties": {},
        "policy": {
            "model_name": "model-a",
            "tokenizer": {"name": "tokenizer-a"},
            "generation": {"backend": "vllm", "temperature": 1.0},
        },
        "data": {"train": [{"data_path": "/datasets/train.jsonl"}]},
        "grpo": {"num_generations_per_prompt": 4},
        "token_capture": {
            "enabled": True,
            "forest": {"enabled": False},
            "mixed_weight_version_policy": "allow",
        },
        "async_rl": {"sampler": {"name": "windowed", "max_staleness_versions": 1}},
        "rollout_recovery": {"target_level": "sibling"},
    }
    modified = {**base, section: {**base[section], **changed}}

    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) != (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(modified)))
    )


def test_bootstrap_fingerprint_rejects_generation_semantic_changes() -> None:
    base = {
        "policy": {
            "model_name": "model-a",
            "generation": {
                "backend": "vllm",
                "temperature": 1.0,
                "vllm_cfg": {"max_model_len": 4096},
            },
        }
    }
    sampling_changed = {
        **base,
        "policy": {
            **base["policy"],
            "generation": {
                **base["policy"]["generation"],
                "temperature": 0.5,
            },
        },
    }
    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) != (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(sampling_changed)))
    )

    blocked_tokens_changed = {
        **base,
        "policy": {
            **base["policy"],
            "generation": {
                **base["policy"]["generation"],
                "bad_words": ["forbidden"],
            },
        },
    }
    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) != (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(blocked_tokens_changed)))
    )

    context_changed = {
        **base,
        "policy": {
            **base["policy"],
            "generation": {
                **base["policy"]["generation"],
                "vllm_cfg": {"max_model_len": 8192},
            },
        },
    }
    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) != (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(context_changed)))
    )


def test_bootstrap_fingerprint_ignores_nested_gym_log_directory() -> None:
    base = {
        "policy": {"model": "model-a"},
        "env": {
            "should_use_nemo_gym": True,
            "nemo_gym": {
                "nemo_gym_log_dir": "/run/one/nemo_gym",
                "should_log_nemo_gym_responses": True,
                "policy_model": {"temperature": 1.0},
                "agent": {"concurrency": 16, "max_turns": 20},
            },
        },
    }
    runtime_changed = {
        **base,
        "env": {
            **base["env"],
            "nemo_gym": {
                **base["env"]["nemo_gym"],
                "nemo_gym_log_dir": "/run/two/nemo_gym",
                "should_log_nemo_gym_responses": False,
                "agent": {"concurrency": 64, "max_turns": 20},
            },
        },
    }
    semantic_changed = {
        **base,
        "env": {
            **base["env"],
            "nemo_gym": {
                **base["env"]["nemo_gym"],
                "policy_model": {"temperature": 0.5},
            },
        },
    }

    fingerprint = bootstrap_fingerprint(cast(Any, _DumpedConfig(base)))
    assert fingerprint == bootstrap_fingerprint(
        cast(Any, _DumpedConfig(runtime_changed))
    )
    assert fingerprint != bootstrap_fingerprint(
        cast(Any, _DumpedConfig(semantic_changed))
    )
    assert base["env"]["nemo_gym"]["nemo_gym_log_dir"] == "/run/one/nemo_gym"


def test_bootstrap_fingerprint_ignores_nemo_gym_service_routing() -> None:
    base = {
        "env": {
            "nemo_gym": {
                "genrm_model": {
                    "responses_api_models": {
                        "genrm_model": {
                            "base_url": "http://genrm-one/v1",
                            "model": "genrm-model-a",
                        }
                    }
                },
                "nl2bash_judge_model": {
                    "responses_api_models": {
                        "local_vllm_model": {
                            "base_url": "http://nl2bash-one/v1",
                            "model": "nl2bash-model-a",
                        }
                    }
                },
            }
        }
    }
    routing_changed = {
        "env": {
            "nemo_gym": {
                "genrm_model": {
                    "responses_api_models": {
                        "genrm_model": {
                            "base_url": "http://genrm-two/v1",
                            "model": "genrm-model-a",
                        }
                    }
                },
                "nl2bash_judge_model": {
                    "responses_api_models": {
                        "local_vllm_model": {
                            "base_url": "http://nl2bash-two/v1",
                            "model": "nl2bash-model-a",
                        }
                    }
                },
            }
        }
    }
    model_changed = {
        "env": {
            "nemo_gym": {
                **base["env"]["nemo_gym"],
                "genrm_model": {
                    "responses_api_models": {
                        "genrm_model": {
                            "base_url": "http://genrm-two/v1",
                            "model": "genrm-model-b",
                        }
                    }
                },
            }
        }
    }

    fingerprint = bootstrap_fingerprint(cast(Any, _DumpedConfig(base)))
    assert fingerprint == bootstrap_fingerprint(
        cast(Any, _DumpedConfig(routing_changed))
    )
    assert fingerprint != bootstrap_fingerprint(cast(Any, _DumpedConfig(model_changed)))
    identity = bootstrap_compatibility_identity(cast(Any, _DumpedConfig(base)))
    assert (
        "base_url"
        not in identity.config["env"]["nemo_gym"]["genrm_model"][
            "responses_api_models"
        ]["genrm_model"]
    )
    assert (
        "base_url"
        not in identity.config["env"]["nemo_gym"]["nl2bash_judge_model"][
            "responses_api_models"
        ]["local_vllm_model"]
    )


@pytest.mark.parametrize(
    "field",
    ["concurrency", "nemo_gym_log_dir", "num_processes", "verbose"],
)
def test_bootstrap_fingerprint_ignores_environment_runtime_fields(
    field: str,
) -> None:
    base = {
        "env": {
            "nemo_gym": {
                "service": {
                    "model": "model-a",
                    field: "runtime-one",
                }
            }
        }
    }
    runtime_changed = {
        "env": {
            "nemo_gym": {
                "service": {
                    "model": "model-a",
                    field: "runtime-two",
                }
            }
        }
    }

    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) == (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(runtime_changed)))
    )


@pytest.mark.parametrize(
    "field",
    ["hf_token", "judge_api_key", "policy_api_key", "wandb_api_key"],
)
def test_bootstrap_fingerprint_ignores_nested_environment_credentials(
    field: str,
) -> None:
    base = {
        "env": {
            "nemo_gym": {
                "service": {
                    "model": "model-a",
                    field: "credential-one",
                }
            }
        }
    }
    credential_changed = {
        "env": {
            "nemo_gym": {
                "service": {
                    "model": "model-a",
                    field: "credential-two",
                }
            }
        }
    }

    identity = bootstrap_compatibility_identity(cast(Any, _DumpedConfig(base)))
    assert field not in identity.config["env"]["nemo_gym"]["service"]
    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) == (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(credential_changed)))
    )


def test_bootstrap_fingerprint_keeps_environment_token_semantics() -> None:
    base = {
        "env": {
            "nemo_gym": {
                "service": {
                    "model": "model-a",
                    "max_tokens": 1024,
                    "tokenizer": "tokenizer-a",
                }
            }
        }
    }
    max_tokens_changed = {
        "env": {
            "nemo_gym": {
                "service": {
                    **base["env"]["nemo_gym"]["service"],
                    "max_tokens": 2048,
                }
            }
        }
    }

    identity = bootstrap_compatibility_identity(cast(Any, _DumpedConfig(base)))
    assert identity.config["env"]["nemo_gym"]["service"] == {
        "max_tokens": 1024,
        "model": "model-a",
        "tokenizer": "tokenizer-a",
    }
    assert bootstrap_fingerprint(cast(Any, _DumpedConfig(base))) != (
        bootstrap_fingerprint(cast(Any, _DumpedConfig(max_tokens_changed)))
    )


def test_prune_bootstrap_snapshots_requires_durable_trainer_checkpoint(tmp_path):
    snapshot_root = tmp_path / "bootstrap" / "rollout_snapshots"
    snapshot_root.mkdir(parents=True)
    (snapshot_root / "snapshot_000001").mkdir()
    durable_anchor = tmp_path / "step_1"

    with pytest.raises(FileNotFoundError, match="durable trainer checkpoint"):
        prune_bootstrap_snapshots(
            tmp_path,
            durable_trainer_checkpoint=durable_anchor,
        )

    assert snapshot_root.is_dir()
    durable_anchor.mkdir()
    assert prune_bootstrap_snapshots(
        tmp_path,
        durable_trainer_checkpoint=durable_anchor,
    )
    assert not snapshot_root.exists()


def test_resolver_selects_latest_compatible_committed_snapshot(tmp_path):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    first = _commit_snapshot(anchor, mutation_version=1)
    second = _commit_snapshot(anchor, mutation_version=2)

    resolved = resolve_latest_snapshot(
        anchor,
        expected_train_step=0,
        expected_trainer_version=0,
        expected_bootstrap_fingerprint=_test_bootstrap_fingerprint(),
    )

    assert resolved is not None
    assert resolved.path == second
    assert resolved.manifest.mutation_version == 2
    assert first.is_dir()


def test_resolver_falls_back_from_corrupt_newest_snapshot(tmp_path):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    first = _commit_snapshot(anchor, mutation_version=1)
    second = _commit_snapshot(anchor, mutation_version=2)
    (second / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).write_text("not-json")

    resolved = resolve_latest_snapshot(
        anchor,
        expected_train_step=0,
        expected_trainer_version=0,
        expected_bootstrap_fingerprint=_test_bootstrap_fingerprint(),
    )

    assert resolved is not None
    assert resolved.path == first


def test_resolver_ignores_unpublished_temporary_snapshot(tmp_path):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    published = _commit_snapshot(anchor, mutation_version=1)
    incomplete = anchor / "rollout_snapshots" / "tmp_snapshot_000002"
    incomplete.mkdir()
    (incomplete / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).write_text("{}")

    resolved = resolve_latest_snapshot(
        anchor,
        expected_train_step=0,
        expected_trainer_version=0,
        expected_bootstrap_fingerprint=_test_bootstrap_fingerprint(),
    )

    assert resolved is not None
    assert resolved.path == published


def test_published_snapshot_dirs_lists_only_what_a_restore_could_resolve(
    tmp_path: Path,
) -> None:
    """List every anchor's published snapshots, and no temporary, trash or staged one."""
    published = [
        tmp_path / "bootstrap" / "rollout_snapshots" / "snapshot_000001",
        tmp_path / "step_3" / "rollout_snapshots" / "snapshot_000002",
        tmp_path / "step_5" / "rollout_snapshots" / "snapshot_000001",
    ]
    unpublished = [
        tmp_path / "step_5" / "rollout_snapshots" / "tmp_snapshot_000002",
        tmp_path / "step_5" / "rollout_snapshots" / "trash_snapshot_000000",
        tmp_path / "tmp_rollout_snapshot_step_6",
    ]
    for path in published + unpublished:
        path.mkdir(parents=True)

    assert published_snapshot_dirs(tmp_path) == sorted(published)
    assert published_snapshot_dirs(tmp_path / "missing") == []


@pytest.mark.parametrize("unreadable", ["checkpoint_dir", "rollout_snapshots"])
def test_published_snapshot_dirs_raises_when_a_directory_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unreadable: str
) -> None:
    """A short list would release external state a published snapshot still needs."""
    snapshots = tmp_path / "step_1" / "rollout_snapshots"
    (snapshots / "snapshot_000001").mkdir(parents=True)
    failing = tmp_path if unreadable == "checkpoint_dir" else snapshots
    scandir = os.scandir

    def flaky_scandir(path):
        if Path(path) == failing:
            raise OSError(errno.EIO, os.strerror(errno.EIO), str(path))
        return scandir(path)

    monkeypatch.setattr(snapshot_manifest.os, "scandir", flaky_scandir)

    with pytest.raises(OSError, match=os.strerror(errno.EIO)):
        published_snapshot_dirs(tmp_path)


def test_published_snapshot_dirs_leaves_out_only_a_checkpoint_deleted_while_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checkpoint pruning deletes old step_N directories in the background."""
    kept = tmp_path / "step_1" / "rollout_snapshots" / "snapshot_000001"
    kept.mkdir(parents=True)
    (tmp_path / "step_2" / "rollout_snapshots" / "snapshot_000001").mkdir(parents=True)
    scandir = os.scandir

    class _Deleted:
        def __init__(self, entry: os.DirEntry) -> None:
            self.name, self.path = entry.name, entry.path

        def is_dir(self) -> bool:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), self.path)

    def scandir_deleting_step_2(path):
        with scandir(path) as entries:
            listed = [
                _Deleted(entry) if entry.name == "step_2" else entry
                for entry in entries
            ]
        return contextlib.nullcontext(listed)

    monkeypatch.setattr(snapshot_manifest.os, "scandir", scandir_deleting_step_2)

    assert published_snapshot_dirs(tmp_path) == [kept]


def test_resolver_fails_when_no_committed_snapshot_matches_anchor(tmp_path):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    _commit_snapshot(
        anchor,
        mutation_version=1,
        fingerprint=_test_bootstrap_fingerprint("different"),
    )

    with pytest.raises(
        ValueError,
        match=(
            "bootstrap lineage fingerprint does not match the selected trainer anchor"
        ),
    ):
        resolve_latest_snapshot(
            anchor,
            expected_train_step=0,
            expected_trainer_version=0,
            expected_bootstrap_fingerprint=_test_bootstrap_fingerprint(),
        )


def test_resolver_reports_trainer_lineage_mismatch(tmp_path):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    _commit_snapshot(
        anchor,
        mutation_version=1,
        trainer_version=4,
    )

    with pytest.raises(ValueError) as error:
        resolve_latest_snapshot(
            anchor,
            expected_train_step=1,
            expected_trainer_version=2,
            expected_bootstrap_fingerprint=_test_bootstrap_fingerprint(),
        )

    message = str(error.value)
    assert "step=4, version=4" in message
    assert "expected step=1, version=2" in message
    assert "fresh checkpointing.checkpoint_dir" in message


def test_commit_snapshot_flushes_payload_before_publication(tmp_path, monkeypatch):
    anchor = tmp_path / "step_1"
    anchor.mkdir()
    tmp_snapshot, final_snapshot, _ = prepare_snapshot_paths(anchor)
    (tmp_snapshot / "payload").write_text("payload")
    fsync_tree = Mock()
    fsync_directory = Mock()
    monkeypatch.setattr(snapshot_manifest, "_fsync_tree", fsync_tree)
    monkeypatch.setattr(snapshot_manifest, "_fsync_directory", fsync_directory)

    commit_snapshot(tmp_snapshot, final_snapshot, keep_latest_k=1)

    fsync_tree.assert_called_once_with(tmp_snapshot)
    assert fsync_directory.call_args_list == [call(anchor / "rollout_snapshots")]
    assert final_snapshot.is_dir()
    assert not tmp_snapshot.exists()


def test_commit_snapshot_prunes_oldest_committed_snapshot(tmp_path):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    first = _commit_snapshot(anchor, mutation_version=1)
    second = _commit_snapshot(anchor, mutation_version=2)
    third_tmp, third, _ = prepare_snapshot_paths(anchor)
    manifest = RolloutSnapshotManifest(
        schema_version=ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
        base_train_step=0,
        trainer_version=0,
        current_epoch=2,
        sampler_dispatch_index=2,
        mutation_version=3,
        rolled_back_train_group_count=0,
        bootstrap_fingerprint=_test_bootstrap_fingerprint(),
    )
    (third_tmp / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).write_text(
        json.dumps(manifest.to_dict())
    )

    commit_snapshot(third_tmp, third, keep_latest_k=2)

    assert not first.exists()
    assert second.is_dir()
    assert third.is_dir()


def test_commit_snapshot_removes_stale_snapshot_from_live_namespace_before_delete(
    tmp_path,
    monkeypatch,
):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    first = _commit_snapshot(anchor, mutation_version=1)
    _commit_snapshot(anchor, mutation_version=2)
    third_tmp, third, _ = prepare_snapshot_paths(anchor)
    manifest = RolloutSnapshotManifest(
        schema_version=ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
        base_train_step=0,
        trainer_version=0,
        current_epoch=2,
        sampler_dispatch_index=2,
        mutation_version=3,
        rolled_back_train_group_count=0,
        bootstrap_fingerprint=_test_bootstrap_fingerprint(),
    )
    (third_tmp / ROLLOUT_SNAPSHOT_MANIFEST_FILENAME).write_text(
        json.dumps(manifest.to_dict())
    )
    real_rmtree = snapshot_manifest.shutil.rmtree

    def fail_trash_delete(path: Path) -> None:
        path = Path(path)
        if path.name.startswith("trash_snapshot_"):
            raise OSError("simulated delete failure")
        real_rmtree(path)

    monkeypatch.setattr(snapshot_manifest.shutil, "rmtree", fail_trash_delete)

    with pytest.raises(OSError, match="simulated delete failure"):
        commit_snapshot(third_tmp, third, keep_latest_k=2)

    assert not first.exists()
    assert (first.parent / f"trash_{first.name}").is_dir()
    assert third.is_dir()
    resolved = resolve_latest_snapshot(
        anchor,
        expected_train_step=0,
        expected_trainer_version=0,
        expected_bootstrap_fingerprint=_test_bootstrap_fingerprint(),
    )
    assert resolved is not None
    assert resolved.path == third


def test_prepare_snapshot_paths_sweeps_interrupted_snapshot_garbage(tmp_path):
    anchor = _ensure_test_bootstrap_anchor(tmp_path)
    root = anchor / snapshot_manifest.ROLLOUT_SNAPSHOTS_DIRNAME
    stale_tmp = root / "tmp_snapshot_000001"
    stale_trash = root / "trash_snapshot_000002"
    stale_tmp.mkdir(parents=True)
    stale_trash.mkdir()
    (stale_tmp / "stale").write_text("stale")
    (stale_trash / "stale").write_text("stale")

    tmp_path, final_path, sequence = prepare_snapshot_paths(anchor)

    assert not (root / "trash_snapshot_000002").exists()
    assert tmp_path == root / "tmp_snapshot_000001"
    assert not (tmp_path / "stale").exists()
    assert final_path == root / "snapshot_000001"
    assert sequence == 1


def test_manifest_rejects_bool_for_integer_field():
    raw = {
        "schema_version": ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
        "base_train_step": 0,
        "trainer_version": 0,
        "current_epoch": 0,
        "sampler_dispatch_index": -1,
        "mutation_version": 0,
        "rolled_back_train_group_count": 0,
        "bootstrap_fingerprint": "fingerprint-v1",
    }
    raw["mutation_version"] = True

    with pytest.raises(ValueError, match="mutation_version.*integer"):
        RolloutSnapshotManifest.from_mapping(raw)


def test_manifest_rejects_dispatch_index_below_initial_state():
    raw = {
        "schema_version": ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
        "base_train_step": 0,
        "trainer_version": 0,
        "current_epoch": 0,
        "sampler_dispatch_index": -2,
        "mutation_version": 0,
        "rolled_back_train_group_count": 0,
        "bootstrap_fingerprint": "fingerprint-v1",
    }

    with pytest.raises(ValueError, match="sampler_dispatch_index.*at least -1"):
        RolloutSnapshotManifest.from_mapping(raw)


def test_capture_bootstrap_uses_semantic_reward_settings(tmp_path: Path) -> None:
    base = {
        "token_capture": {"enabled": True, "forest": {"enabled": False}},
        "reward_penalties": {
            "penalize_unwanted_tokens": True,
            "token_ids": {"unwanted": [42, 7, 42]},
        },
        "grpo": {
            "length_penalty": {
                "verbose": False,
                "default": {"group_total_length_penalty_coeff": 0.2},
            }
        },
        "env": {
            "nemo_gym": {"effort_levels": {"low_weight": 1, "low_string": "budget"}}
        },
    }
    identity = bootstrap_compatibility_identity(
        cast(Any, _DumpedConfig(deepcopy(base)))
    )
    anchor = ensure_bootstrap_anchor(tmp_path, identity=identity)
    equivalent = deepcopy(base)
    equivalent["reward_penalties"]["experiment_note"] = "retry"
    equivalent["reward_penalties"]["token_ids"] = {
        "unwanted": [7, 42],
        "note": "unused",
    }
    equivalent["env"]["nemo_gym"]["effort_levels"].update(
        low_ub=64000, low_penalty=1, note="unused"
    )
    # A verbose-only length-penalty change is a logging switch, not a reward rule.
    equivalent["grpo"]["length_penalty"]["verbose"] = True
    validate_bootstrap_anchor(
        anchor,
        identity=bootstrap_compatibility_identity(cast(Any, _DumpedConfig(equivalent))),
    )
    changed = deepcopy(base)
    changed["env"]["nemo_gym"]["effort_levels"]["low_weight"] = 2
    with pytest.raises(ValueError, match="low_weight"):
        validate_bootstrap_anchor(
            anchor,
            identity=bootstrap_compatibility_identity(
                cast(Any, _DumpedConfig(changed))
            ),
        )
    # A real length-penalty rule change must still reject the restart.
    changed_length = deepcopy(base)
    changed_length["grpo"]["length_penalty"]["default"][
        "group_total_length_penalty_coeff"
    ] = 0.3
    with pytest.raises(ValueError):
        validate_bootstrap_anchor(
            anchor,
            identity=bootstrap_compatibility_identity(
                cast(Any, _DumpedConfig(changed_length))
            ),
        )


def test_capture_bootstrap_normalizes_disabled_effort() -> None:
    base = {
        "token_capture": {"enabled": True, "forest": {"enabled": False}},
        "reward_penalties": {},
        "env": {},
    }
    changed = {
        **base,
        "env": {
            "nemo_gym": {"effort_levels": {"low_weight": 0, "low_string": "unused"}}
        },
    }
    assert bootstrap_fingerprint(
        cast(Any, _DumpedConfig(base))
    ) == bootstrap_fingerprint(cast(Any, _DumpedConfig(changed)))


@pytest.mark.parametrize("token_penalty", [False, True])
def test_capture_bootstrap_compares_forest_penalty_scope_only_with_token_penalty(
    token_penalty: bool,
) -> None:
    def fingerprint(scope: str) -> str:
        return bootstrap_fingerprint(
            cast(
                Any,
                _DumpedConfig(
                    {
                        "token_capture": {
                            "enabled": True,
                            "forest": {"enabled": True, "penalty_scope": scope},
                        },
                        "reward_penalties": {
                            "penalize_unwanted_tokens": token_penalty,
                            "token_ids": {"unwanted": [7]},
                        },
                        "env": {},
                    }
                ),
            )
        )

    assert (
        fingerprint("scored_segment") != fingerprint("all_segments")
    ) is token_penalty


@pytest.mark.parametrize("enabled", [False, True])
def test_old_forest_bootstrap_anchor_checks_rewritten_history(
    tmp_path: Path, enabled: bool
) -> None:
    original = {
        "token_capture": {
            "enabled": True,
            "forest": {"enabled": True, "penalty_scope": "scored_segment"},
        },
        "reward_penalties": {},
        "env": {},
    }
    anchor = ensure_bootstrap_anchor(
        tmp_path,
        identity=bootstrap_compatibility_identity(
            cast(Any, _DumpedConfig(deepcopy(original)))
        ),
    )
    manifest_path = anchor / BOOTSTRAP_MANIFEST_FILENAME
    saved = manifest_path.read_bytes()
    resumed = deepcopy(original)
    resumed["token_capture"]["forest"]["invalidate_rewritten_history"] = enabled
    identity = bootstrap_compatibility_identity(cast(Any, _DumpedConfig(resumed)))
    if enabled:
        with pytest.raises(ValueError, match="invalidate_rewritten_history"):
            validate_bootstrap_anchor(anchor, identity=identity)
    else:
        validate_bootstrap_anchor(anchor, identity=identity)
    assert manifest_path.read_bytes() == saved


@pytest.mark.parametrize("counter", [None, 0, 123])
def test_manifest_round_trips_optional_gym_counter(counter: int | None) -> None:
    manifest = RolloutSnapshotManifest(
        schema_version=ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
        base_train_step=0,
        trainer_version=0,
        current_epoch=0,
        sampler_dispatch_index=-1,
        mutation_version=0,
        rolled_back_train_group_count=0,
        bootstrap_fingerprint="fingerprint-v1",
        next_nemo_gym_task_index=counter,
    )
    raw = manifest.to_dict()
    assert RolloutSnapshotManifest.from_mapping(raw) == manifest
    raw.pop("next_nemo_gym_task_index")
    assert RolloutSnapshotManifest.from_mapping(raw).next_nemo_gym_task_index is None


@pytest.mark.parametrize("counter", [-1, True, 1.5, "1"])
def test_manifest_rejects_invalid_gym_counter(counter: object) -> None:
    raw = {
        "schema_version": ROLLOUT_SNAPSHOT_SCHEMA_VERSION,
        "base_train_step": 0,
        "trainer_version": 0,
        "current_epoch": 0,
        "sampler_dispatch_index": -1,
        "mutation_version": 0,
        "rolled_back_train_group_count": 0,
        "bootstrap_fingerprint": "fingerprint-v1",
        "next_nemo_gym_task_index": counter,
    }
    with pytest.raises(
        ValueError, match="next_nemo_gym_task_index.*non-negative integer"
    ):
        RolloutSnapshotManifest.from_mapping(raw)
