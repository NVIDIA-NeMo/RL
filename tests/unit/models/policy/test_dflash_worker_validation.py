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

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

# The worker module imports megatron.bridge, which only the mcore extra installs.
# Skip collection on other shards instead of failing it.
pytest.importorskip("megatron.bridge")

from nemo_rl.models.megatron.draft.training import (  # noqa: E402
    resolve_draft_speculator,
)
from nemo_rl.models.policy.draft_config import (  # noqa: E402
    LiLiCorrDraftConfig,
    MegatronDFlashDraftConfig,
    MegatronDSparkDraftConfig,
)
from nemo_rl.models.policy.workers.megatron_policy_worker import (  # noqa: E402
    MegatronPolicyWorkerImpl,
    _all_reduce_draft_normalization_counts,
    _validate_draft_training_setup,
)

pytestmark = pytest.mark.mcore


def test_optional_draft_config_does_not_start_update_probe() -> None:
    worker = object.__new__(MegatronPolicyWorkerImpl)
    worker.cfg = {}
    worker.draft_model = None

    assert worker._maybe_start_draft_update_probe() is None


def test_disabled_typed_dflash_config_has_no_refit_metadata() -> None:
    worker = object.__new__(MegatronPolicyWorkerImpl)
    worker.cfg = {
        "draft": MegatronDFlashDraftConfig(
            enabled=False,
            gamma=5,
            anchors_per_sample=2,
            mask_token_id=151669,
            target_hidden_state_layer_ids=[1, 9, 17, 25, 33],
        )
    }
    worker.draft_model = None

    assert tuple(worker._draft_weights_for_refit(metadata_only=True)) == ()


def _provider():
    provider = resolve_draft_speculator(
        MegatronDFlashDraftConfig(
            enabled=True,
            gamma=3,
            anchors_per_sample=1,
            mask_token_id=7,
            target_hidden_state_layer_ids=[1, 3],
        )
    )
    assert provider is not None
    return provider


def _dspark_provider():
    provider = resolve_draft_speculator(
        MegatronDSparkDraftConfig(
            enabled=True,
            block_size=3,
            anchors_per_sample=2,
            mask_token_id=7,
            target_hidden_state_layer_ids=[1, 3],
        )
    )
    assert provider is not None
    return provider


_BLOCK_DRAFT_PROVIDERS = pytest.mark.parametrize(
    ("make_provider", "display_method"),
    [(_provider, "DFlash"), (_dspark_provider, "DSpark")],
    ids=["dflash", "dspark"],
)


def _provider_with_capabilities(
    make_provider: Callable[[], Any] = _provider,
    *,
    context_parallel: bool = True,
    sequence_packing: bool = True,
    target_sequence_parallel: bool = True,
) -> Any:
    provider = make_provider()
    return SimpleNamespace(
        config=provider.config,
        capture_layer_ids=provider.capture_layer_ids,
        supports_context_parallel=context_parallel,
        supports_sequence_packing=sequence_packing,
        supports_target_sequence_parallel=target_sequence_parallel,
    )


def _model_cfg(**overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "tensor_model_parallel_size": 2,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
        "sequence_parallel": False,
        "virtual_pipeline_model_parallel_size": None,
        "num_layers": 4,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_dflash_setup_rejects_layout_and_target_mismatches_together() -> None:
    config = {
        "megatron_cfg": {"use_fused_linear_logprobs": True},
        "sequence_packing": {"enabled": True},
        "generation": {"vllm_kwargs": {"speculative_config": {"method": "eagle3"}}},
    }
    model_cfg = SimpleNamespace(
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        context_parallel_size=2,
        sequence_parallel=True,
        num_layers=3,
    )

    with pytest.raises(ValueError) as error:
        _validate_draft_training_setup(
            draft_provider=_provider(),
            config=config,
            model_cfg=model_cfg,
        )

    message = str(error.value)
    assert "pipeline_model_parallel_size must be 1" in message
    assert "use_fused_linear_logprobs must be disabled" in message
    assert "target_hidden_state_layer_ids exceed the target model: 3" in message
    assert "generation speculative method must be dflash" in message


def test_dflash_setup_allows_training_without_generation() -> None:
    _validate_draft_training_setup(
        draft_provider=_provider(),
        config={"sequence_packing": {"enabled": False}, "generation": None},
        model_cfg=SimpleNamespace(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            sequence_parallel=False,
            num_layers=4,
        ),
    )


@pytest.mark.parametrize("make_provider", [_provider, _dspark_provider])
@pytest.mark.parametrize("tensor_parallel_size", [1, 2, 4, 8])
def test_block_draft_setup_leaves_target_tp_to_drafter_build(
    make_provider,
    tensor_parallel_size: int,
) -> None:
    _validate_draft_training_setup(
        draft_provider=make_provider(),
        config={"sequence_packing": {"enabled": False}, "generation": None},
        model_cfg=SimpleNamespace(
            tensor_model_parallel_size=tensor_parallel_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            sequence_parallel=False,
            num_layers=4,
        ),
    )


def test_dflash_normalization_counts_move_to_nccl_device_before_reduce() -> None:
    counts = MagicMock()
    counts.device.type = "cpu"
    reduced_counts = MagicMock()
    counts.to.return_value = reduced_counts
    group = object()

    with (
        patch("torch.distributed.get_backend", return_value="nccl"),
        patch("torch.cuda.current_device", return_value=3),
        patch("torch.distributed.all_reduce") as all_reduce,
    ):
        result = _all_reduce_draft_normalization_counts(counts, group=group)

    counts.to.assert_called_once_with(device=3)
    all_reduce.assert_called_once_with(reduced_counts, group=group)
    assert result is reduced_counts


@pytest.mark.parametrize("context_parallel_size", [2, 4])
def test_dflash_setup_allows_packed_cp_with_target_sp(
    context_parallel_size: int,
) -> None:
    _validate_draft_training_setup(
        draft_provider=_provider(),
        config={"sequence_packing": {"enabled": True}, "generation": None},
        model_cfg=SimpleNamespace(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=1,
            context_parallel_size=context_parallel_size,
            sequence_parallel=True,
            virtual_pipeline_model_parallel_size=None,
            num_layers=4,
        ),
    )


def test_dflash_setup_requires_nemo_owned_packing_for_cp() -> None:
    with pytest.raises(ValueError, match="requires sequence_packing.enabled=true"):
        _validate_draft_training_setup(
            draft_provider=_provider(),
            config={"sequence_packing": {"enabled": False}, "generation": None},
            model_cfg=SimpleNamespace(
                tensor_model_parallel_size=2,
                pipeline_model_parallel_size=1,
                context_parallel_size=2,
                sequence_parallel=True,
                virtual_pipeline_model_parallel_size=None,
                num_layers=4,
            ),
        )


def test_dflash_setup_requires_packing_to_reconstruct_target_sp() -> None:
    with pytest.raises(ValueError, match="sequence_parallel requires sequence_packing"):
        _validate_draft_training_setup(
            draft_provider=_provider(),
            config={"sequence_packing": {"enabled": False}, "generation": None},
            model_cfg=SimpleNamespace(
                tensor_model_parallel_size=2,
                pipeline_model_parallel_size=1,
                context_parallel_size=1,
                sequence_parallel=True,
                virtual_pipeline_model_parallel_size=None,
                num_layers=4,
            ),
        )


def test_dflash_setup_rejects_vpp_and_generation_cp() -> None:
    config = {
        "sequence_packing": {"enabled": True},
        "generation": {
            "mcore_generation_config": {
                "pipeline_model_parallel_size": 1,
                "context_parallel_size": 2,
            }
        },
    }
    with pytest.raises(ValueError) as error:
        _validate_draft_training_setup(
            draft_provider=_provider(),
            config=config,
            model_cfg=SimpleNamespace(
                tensor_model_parallel_size=2,
                pipeline_model_parallel_size=1,
                context_parallel_size=2,
                sequence_parallel=True,
                virtual_pipeline_model_parallel_size=2,
                num_layers=4,
            ),
        )

    assert "virtual_pipeline_model_parallel_size must be 1" in str(error.value)
    assert "generation context_parallel_size must be 1" in str(error.value)


def test_dspark_setup_allows_packed_cp4_target_sp_and_matching_generation() -> None:
    _validate_draft_training_setup(
        draft_provider=_dspark_provider(),
        config={
            "sequence_packing": {"enabled": True},
            "generation": {"vllm_kwargs": {"speculative_config": {"method": "dspark"}}},
        },
        model_cfg=SimpleNamespace(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=1,
            context_parallel_size=4,
            sequence_parallel=True,
            virtual_pipeline_model_parallel_size=None,
            num_layers=4,
        ),
    )


def test_dspark_setup_rejects_mismatched_generation_method() -> None:
    with pytest.raises(
        ValueError, match="generation speculative method must be dspark"
    ):
        _validate_draft_training_setup(
            draft_provider=_dspark_provider(),
            config={
                "sequence_packing": {"enabled": True},
                "generation": {
                    "vllm_kwargs": {"speculative_config": {"method": "dflash"}}
                },
            },
            model_cfg=SimpleNamespace(
                tensor_model_parallel_size=2,
                pipeline_model_parallel_size=1,
                context_parallel_size=2,
                sequence_parallel=True,
                virtual_pipeline_model_parallel_size=None,
                num_layers=4,
            ),
        )


@_BLOCK_DRAFT_PROVIDERS
@pytest.mark.parametrize("context_parallel_size", [3, 8])
def test_block_draft_setup_rejects_context_parallel_size_outside_supported_set(
    make_provider: Callable[[], Any],
    display_method: str,
    context_parallel_size: int,
) -> None:
    with pytest.raises(ValueError) as error:
        _validate_draft_training_setup(
            draft_provider=make_provider(),
            config={"sequence_packing": {"enabled": True}, "generation": None},
            model_cfg=_model_cfg(context_parallel_size=context_parallel_size),
        )

    assert str(error.value) == (
        f"{display_method} co-training setup is unsupported: "
        "context_parallel_size must be one of 1, 2, or 4"
    )


@pytest.mark.parametrize(
    ("capabilities", "model_overrides", "expected"),
    [
        (
            {"context_parallel": False},
            {"context_parallel_size": 2},
            "provider does not support context parallel training",
        ),
        (
            {"sequence_packing": False},
            {},
            "provider does not support sequence packing",
        ),
        (
            {"target_sequence_parallel": False},
            {"sequence_parallel": True},
            "provider does not support target sequence parallelism",
        ),
    ],
    ids=["context_parallel", "sequence_packing", "target_sequence_parallel"],
)
@_BLOCK_DRAFT_PROVIDERS
def test_block_draft_setup_rejects_layout_the_provider_cannot_support(
    make_provider: Callable[[], Any],
    display_method: str,
    capabilities: dict[str, bool],
    model_overrides: dict[str, Any],
    expected: str,
) -> None:
    with pytest.raises(ValueError) as error:
        _validate_draft_training_setup(
            draft_provider=_provider_with_capabilities(make_provider, **capabilities),
            config={"sequence_packing": {"enabled": True}, "generation": None},
            model_cfg=_model_cfg(**model_overrides),
        )

    assert (
        str(error.value)
        == f"{display_method} co-training setup is unsupported: {expected}"
    )


@_BLOCK_DRAFT_PROVIDERS
def test_block_draft_setup_ignores_missing_capabilities_for_unused_features(
    make_provider: Callable[[], Any],
    display_method: str,
) -> None:
    _validate_draft_training_setup(
        draft_provider=_provider_with_capabilities(
            make_provider,
            context_parallel=False,
            sequence_packing=False,
            target_sequence_parallel=False,
        ),
        config={"sequence_packing": {"enabled": False}, "generation": None},
        model_cfg=_model_cfg(),
    )


@pytest.mark.parametrize(
    ("model_overrides", "mcore_generation_config", "expected"),
    [
        (
            {"context_parallel_size": 2},
            None,
            "generation context_parallel_size must be 1",
        ),
        (
            {"context_parallel_size": 4},
            None,
            "generation context_parallel_size must be 1",
        ),
        (
            {"pipeline_model_parallel_size": 2},
            None,
            "generation pipeline_model_parallel_size must be 1",
        ),
        (
            {"context_parallel_size": 2},
            {"pipeline_model_parallel_size": 1},
            "generation context_parallel_size must be 1",
        ),
    ],
    ids=["cp2", "cp4", "pp2", "cp2_with_only_pp_overridden"],
)
def test_megatron_generation_inherits_training_parallelism_when_not_overridden(
    model_overrides: dict[str, Any],
    mcore_generation_config: dict[str, int] | None,
    expected: str,
) -> None:
    generation: dict[str, Any] = {"backend": "megatron"}
    if mcore_generation_config is not None:
        generation["mcore_generation_config"] = mcore_generation_config

    with pytest.raises(ValueError) as error:
        _validate_draft_training_setup(
            draft_provider=_provider(),
            config={"sequence_packing": {"enabled": True}, "generation": generation},
            model_cfg=_model_cfg(**model_overrides),
        )

    assert expected in str(error.value)


@pytest.mark.parametrize(
    ("backend", "mcore_generation_config", "context_parallel_size"),
    [
        ("vllm", None, 2),
        ("vllm", None, 4),
        (
            "megatron",
            {"pipeline_model_parallel_size": 1, "context_parallel_size": 1},
            2,
        ),
        ("megatron", None, 1),
    ],
    ids=[
        "vllm_cp2",
        "vllm_cp4",
        "megatron_explicit_override_cp2",
        "megatron_cp1",
    ],
)
def test_block_draft_setup_allows_generation_that_does_not_inherit_training_cp(
    backend: str,
    mcore_generation_config: dict[str, int] | None,
    context_parallel_size: int,
) -> None:
    generation: dict[str, Any] = {"backend": backend}
    if mcore_generation_config is not None:
        generation["mcore_generation_config"] = mcore_generation_config

    _validate_draft_training_setup(
        draft_provider=_provider(),
        config={"sequence_packing": {"enabled": True}, "generation": generation},
        model_cfg=_model_cfg(context_parallel_size=context_parallel_size),
    )


def _lilicorr_provider(taps=(1, 5)):
    provider = resolve_draft_speculator(
        LiLiCorrDraftConfig(
            enabled=True,
            gamma=3,
            mask_token_id=7,
            target_hidden_state_layer_ids=list(taps) if taps else None,
        )
    )
    assert provider is not None
    return provider


def _lilicorr_model_cfg(context_parallel_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=context_parallel_size,
        sequence_parallel=False,
        virtual_pipeline_model_parallel_size=None,
        num_layers=8,
    )


def test_lilicorr_setup_rejects_cp_without_packing() -> None:
    with pytest.raises(ValueError, match="LiLiCorr co-training setup is unsupported"):
        _validate_draft_training_setup(
            draft_provider=_lilicorr_provider(),
            config={"sequence_packing": {"enabled": False}, "generation": None},
            model_cfg=_lilicorr_model_cfg(context_parallel_size=2),
        )


def test_lilicorr_setup_accepts_packed_cp1_served_as_dflash() -> None:
    _validate_draft_training_setup(
        draft_provider=_lilicorr_provider(),
        config={
            "sequence_packing": {"enabled": True},
            "generation": {"vllm_kwargs": {"speculative_config": {"method": "dflash"}}},
        },
        model_cfg=_lilicorr_model_cfg(context_parallel_size=1),
    )


def test_lilicorr_setup_without_taps_fails_with_capture_message() -> None:
    with pytest.raises(ValueError, match="pins no target layers"):
        _validate_draft_training_setup(
            draft_provider=_lilicorr_provider(taps=None),
            config={"sequence_packing": {"enabled": True}, "generation": None},
            model_cfg=_lilicorr_model_cfg(context_parallel_size=1),
        )


@pytest.mark.parametrize("taps", [[-1, 3], [2, 2]])
def test_lilicorr_config_rejects_invalid_tap_overrides(taps) -> None:
    with pytest.raises(ValueError, match="layer IDs must be"):
        LiLiCorrDraftConfig(enabled=True, target_hidden_state_layer_ids=taps)
