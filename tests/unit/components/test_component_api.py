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
"""Check the role APIs: what every backend must implement and what is optional."""

import subprocess
import sys
from typing import Any, Protocol

import pytest

from nemo_rl.components.api import (
    RAISE,
    ROLE_APIS,
    GeneratorAPI,
    GeneratorInfo,
    TrainerAPI,
    api_capabilities,
    api_operations,
    local_only,
    optional,
)

# These sets are the contract a new backend implements. Changing one changes
# what every backend of that role must provide.
GENERATOR_CORE = {
    "describe",
    "prepare_for_generation",
    "finish_generation",
    "invalidate_kv_cache",
    "shutdown",
}
GENERATOR_CAPABILITIES = {
    "token_capture": {"setup_token_capture", "set_rollout_weight_version"},
    "capture_progress": {"captured_call_progress"},
    "prefix_cuts": {"get_generation_prefix_counts"},
    "refit_pause": {"pause_generation_for_refit", "resume_generation_after_refit"},
    "step_metrics": {"snapshot_step_metrics", "get_step_metrics"},
    "logger_metrics": {"drain_latest_logger_metrics"},
    "fleet_health": {"shard_liveness_ref"},
    "collective_weights": {
        "get_collective_sender_spec",
        "prepare_refit_info",
        "join_weight_group",
        "receive_weights",
    },
}
TRAINER_CAPABILITIES = {
    "collective_weights": {
        "prepare_refit_info",
        "enable_refit_prequantize",
        "join_weight_group",
        "send_weights",
    },
    "memory_phases": {
        "prepare_for_training",
        "prepare_for_lp_inference",
        "finish_inference",
        "offload_to_cpu",
        "offload_before_refit",
        "offload_after_refit",
        "pause_train_step_with_offloading",
    },
    "fp8_kv_scales": {"calibrate_qkv_fp8_scales"},
}
# Shrinking this set is the remaining work before the trainer can run behind a
# network transport; growing it needs a reason in TrainerAPI.
TRAINER_LOCAL_ONLY = {
    "begin_train_step",
    "warmup_first_pass",
    "add_data_plane_snapshot_fn",
    "add_data_plane_snapshot_source",
    "get_data_plane_step_metrics",
    "read_from_dataplane",
    "calibrate_qkv_fp8_scales",
}


def _core(api: type) -> set[str]:
    return {name for name, op in api_operations(api).items() if op.capability is None}


def _local_only(api: type) -> set[str]:
    return {
        name for name, op in api_operations(api).items() if op.local_only is not None
    }


def test_generator_contract() -> None:
    assert _core(GeneratorAPI) == GENERATOR_CORE
    assert dict(api_capabilities(GeneratorAPI)) == GENERATOR_CAPABILITIES
    assert _local_only(GeneratorAPI) == {"shard_liveness_ref"}


def test_trainer_contract() -> None:
    assert dict(api_capabilities(TrainerAPI)) == TRAINER_CAPABILITIES
    assert {"describe", "shutdown"} <= _core(TrainerAPI)
    assert _local_only(TrainerAPI) == TRAINER_LOCAL_ONLY


def test_fallbacks_preserve_existing_controller_behavior() -> None:
    generator = api_operations(GeneratorAPI)
    assert generator["pause_generation_for_refit"].fallback is False
    assert generator["resume_generation_after_refit"].fallback is False
    assert generator["captured_call_progress"].fallback == []
    assert generator["get_step_metrics"].fallback == {}
    # Calls the controller makes only when a feature is configured must not
    # silently succeed on a backend without it.
    assert generator["setup_token_capture"].fallback is RAISE
    assert generator["get_generation_prefix_counts"].fallback is RAISE
    trainer = api_operations(TrainerAPI)
    assert trainer["offload_to_cpu"].fallback is None
    assert trainer["pause_train_step_with_offloading"].fallback is RAISE


def test_role_apis_exclude_private_members_and_self() -> None:
    assert set(ROLE_APIS) == {"trainer", "generator"}
    for api in ROLE_APIS.values():
        operations = api_operations(api)
        assert all(not name.startswith("_") for name in operations)
        for op in operations.values():
            assert "self" not in op.signature.parameters


def test_generator_info_reports_capabilities() -> None:
    info = GeneratorInfo(
        backend="vllm", model_name="m", capabilities=("token_capture",)
    )
    assert info.supports("token_capture")
    assert not info.supports("prefix_cuts")
    assert info.blocks_training is False


def test_bind_names_positional_arguments_and_keeps_defaults_remote() -> None:
    op = api_operations(TrainerAPI)["get_logprobs_from_meta"]
    assert op.bind(("meta",), {}) == {"meta": "meta"}
    assert op.bind(("meta", 4), {}) == {"meta": "meta", "micro_batch_size": 4}


def test_token_capture_options_are_declared() -> None:
    op = api_operations(GeneratorAPI)["setup_token_capture"]
    required = {
        "prefix_write_max_rows": 1,
        "prefix_write_max_tokens": 2,
        "prefix_writers": 3,
        "prefix_read_max_rows": 4,
    }
    inputs = op.bind(
        ({"backend": "simple"}, "staging"), {"top_logprobs": 2, **required}
    )
    assert inputs == {
        "dp_cfg": {"backend": "simple"},
        "staging_partition": "staging",
        "top_logprobs": 2,
        **required,
    }
    with pytest.raises(TypeError):
        op.bind(({}, "staging"), {"unknown_option": 1, **required})


def test_bind_rejects_arguments_the_api_does_not_declare() -> None:
    op = api_operations(GeneratorAPI)["pause_generation_for_refit"]
    with pytest.raises(TypeError):
        op.bind((True,), {})  # clear_cache is keyword-only
    with pytest.raises(TypeError):
        op.bind((), {"clear_cache": True, "unknown": 1})
    # Backend-specific phase options stay out of the role API.
    with pytest.raises(TypeError):
        api_operations(GeneratorAPI)["prepare_for_generation"].bind(
            (), {"tags": ["weights"]}
        )


def test_apis_reject_positional_varargs() -> None:
    class BadAPI(Protocol):
        def run(self, *args: Any) -> None: ...

    with pytest.raises(TypeError, match=r"\*args"):
        api_operations(BadAPI)


def test_markers_record_reason_capability_and_fallback() -> None:
    class ExampleAPI(Protocol):
        @local_only("takes a callable")
        def hook(self, fn: Any) -> None: ...
        @optional("stats", fallback={})
        def stats(self) -> dict[str, Any]: ...
        def ping(self) -> bool: ...

    operations = api_operations(ExampleAPI)
    assert operations["hook"].local_only == "takes a callable"
    assert operations["hook"].capability is None
    assert operations["stats"].capability == "stats"
    assert operations["stats"].fallback == {}
    assert operations["ping"].local_only is None
    assert dict(api_capabilities(ExampleAPI)) == {"stats": {"stats"}}


def test_component_modules_import_without_backend_frameworks() -> None:
    code = (
        "import sys\n"
        "import nemo_rl.components.api, nemo_rl.components.client, "
        "nemo_rl.components.registry, nemo_rl.components.wire, "
        "nemo_rl.components.http\n"
        "heavy = {'torch', 'ray', 'vllm', 'megatron', 'tensordict', 'transfer_queue'}\n"
        "loaded = heavy & {name.split('.')[0] for name in sys.modules}\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
