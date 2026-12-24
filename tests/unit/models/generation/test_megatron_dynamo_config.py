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

"""Megatron prefill/decode engines behind Dynamo: the config switch and widths."""

from types import SimpleNamespace

import pytest

from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.config_overrides import (
    apply_megatron_generation_overrides,
)
from nemo_rl.config.validation.incompatible_checks.generation import check_generation
from nemo_rl.models.generation import configure_generation_token_ids
from nemo_rl.models.generation.disagg_layout import plan_engines, resolve_disagg_layout
from nemo_rl.models.generation.dynamo.config import dynamo_enabled
from nemo_rl.models.generation.interfaces import GenerationInterface
from nemo_rl.models.generation.megatron import (
    MegatronGeneration,
    megatron_generation_cls,
)
from nemo_rl.models.generation.megatron.config import merged_inference_megatron_cfg
from nemo_rl.models.generation.megatron.dynamo_config import (
    engine_width,
    engine_widths,
    plan_megatron_engines,
    role_overrides,
)
from nemo_rl.models.generation.megatron.dynamo_generation import (
    MegatronDynamoGeneration,
)
from tests.unit.models.generation.config_validation import (
    GenerationTestConfig,
    check_single_controller_generation,
    single_controller_config,
)
from tests.unit.models.generation.config_validation import (
    check_generation as check_generation_settings,
)

pytestmark = pytest.mark.mcore

_DELETE = object()
MEGATRON_POLICY = {
    "model_name": "Qwen/Qwen3-0.6B",
    "megatron_cfg": {
        "enabled": True,
        "tensor_model_parallel_size": 2,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
        "expert_tensor_parallel_size": 1,
        "expert_model_parallel_size": 1,
    },
}


def _megatron_config(prefill_engine=None, decode_engine=None, **overrides) -> dict:
    """A ``backend: megatron`` generation config serving P/D engines behind Dynamo.

    ``prefill_engine`` / ``decode_engine`` go into ``mcore_generation_config``.
    """
    config = {
        "backend": "megatron",
        "dynamo": True,
        "model_name": "Qwen/Qwen3-0.6B",
        "dynamo_cfg": {},
        "refit_transport": None,
        "disaggregation": {
            "enabled": True,
            "num_prefill_engines": 1,
            "num_decode_engines": 2,
        },
        "mcore_generation_config": {
            "enable_prefix_caching": True,
            "kv_cache_management_mode": "persist",
            "expose_http_server": False,
        },
        "colocated": {"enabled": False},
    }
    for key, value in (
        ("prefill_engine", prefill_engine),
        ("decode_engine", decode_engine),
    ):
        if value is not None:
            config["mcore_generation_config"][key] = value
    config.update(overrides)
    return config


def _policy(generation: dict | None = None) -> dict:
    policy = {**MEGATRON_POLICY, "generation": generation or _megatron_config()}
    apply_megatron_generation_overrides({"policy": policy})
    return policy


def _set(*path, value):
    """Mutator that assigns (or deletes) one nested key of a config dict."""

    def mutate(config: dict) -> None:
        node = config
        for key in path[:-1]:
            node = node[key]
        if value is _DELETE:
            del node[path[-1]]
        else:
            node[path[-1]] = value

    return mutate


@pytest.mark.parametrize(
    ("generation_cfg", "expected"),
    [
        ({"backend": "megatron", "dynamo": True}, True),
        ({"backend": "megatron", "dynamo": False}, False),
        ({"backend": "megatron"}, False),
        ({}, False),
    ],
    ids=["on", "off", "absent", "empty"],
)
def test_dynamo_enabled_reads_the_flag(generation_cfg, expected) -> None:
    assert dynamo_enabled(generation_cfg) is expected


def test_role_overrides_are_empty_by_default() -> None:
    config = _megatron_config()
    assert role_overrides(config, "prefill") == {}
    assert role_overrides(config, "decode") == {}


def test_role_layouts_never_reach_megatron_cfg() -> None:
    policy = _policy(
        _megatron_config(
            prefill_engine={"tensor_model_parallel_size": 4},
            decode_engine={"tensor_model_parallel_size": 1},
        )
    )
    merged = merged_inference_megatron_cfg(policy)  # type: ignore[arg-type]
    assert "prefill_engine" not in merged and "decode_engine" not in merged
    assert merged["tensor_model_parallel_size"] == 2


@pytest.mark.parametrize("backend", ["sglang", "trtllm", "dynamo"])
def test_dynamo_switch_is_refused_for_backends_without_a_dynamo_path(backend) -> None:
    with pytest.raises(
        ValueError, match=f"Dynamo is not supported when using backend={backend}"
    ):
        check_generation_settings(
            {
                "backend": backend,
                "dynamo": True,
                "sglang_cfg": {"quantization": {"scheme": "bf16"}},
                "trtllm_cfg": {"async_engine": True},
            }
        )


def test_dynamo_switch_resolves_to_the_sibling_class() -> None:
    assert megatron_generation_cls(_megatron_config()) is MegatronDynamoGeneration
    assert issubclass(MegatronDynamoGeneration, GenerationInterface)
    assert not issubclass(MegatronDynamoGeneration, MegatronGeneration)
    plain = {**_megatron_config(), "dynamo": False}
    assert megatron_generation_cls(plain) is MegatronGeneration


def test_dynamo_switch_passes_generation_config_validation_for_megatron() -> None:
    """The shared ``dynamo`` switch also serves vLLM; its validation must not
    refuse the Megatron backend."""
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    generation = _megatron_config(stop_token_ids=None)
    check_generation_settings(generation, megatron_cfg=MEGATRON_POLICY["megatron_cfg"])
    config = configure_generation_token_ids(generation, tokenizer)
    assert config["stop_token_ids"] == [1]


def test_engines_take_their_width_from_the_policy_layout() -> None:
    policy = _policy()
    assert engine_widths(policy) == {"prefill": 2, "decode": 2}
    # The same mcore_generation_config overrides the engine workers are built with.
    policy["generation"]["mcore_generation_config"]["tensor_model_parallel_size"] = 4
    apply_megatron_generation_overrides({"policy": policy})
    widths = engine_widths(policy)
    assert widths == {"prefill": 4, "decode": 4}
    layout = resolve_disagg_layout(policy["generation"])
    roles, engine_gpus, replicas = plan_engines(
        24,
        layout=layout,
        aggregated_width=4,
        prefill_width=4,
        decode_width=4,
        backend_cfg_key="mcore_generation_config",
    )
    assert roles == ["prefill", "decode", "decode"] * 2
    assert engine_gpus == [4] * 6 and replicas == 2
    with pytest.raises(ValueError, match="replica width 12 GPUs"):
        plan_engines(
            16,
            layout=layout,
            aggregated_width=4,
            prefill_width=4,
            decode_width=4,
            backend_cfg_key="mcore_generation_config",
        )


@pytest.mark.parametrize(
    ("prefill", "decode", "expected_widths", "roles_for_gpus"),
    [
        # 1 prefill at TP 4 next to 2 decode at TP 2: an 8-GPU replica.
        ({"tensor_model_parallel_size": 4}, {}, {"prefill": 4, "decode": 2}, 16),
        # PP counts toward a role's width like TP does.
        ({}, {"pipeline_model_parallel_size": 2}, {"prefill": 2, "decode": 4}, 10),
        # Both sides may move away from the shared layout.
        (
            {"tensor_model_parallel_size": 1},
            {"tensor_model_parallel_size": 4, "pipeline_model_parallel_size": 2},
            {"prefill": 1, "decode": 8},
            17,
        ),
        # A role's EP counts toward its own width only.
        ({}, {"expert_model_parallel_size": 4}, {"prefill": 2, "decode": 4}, 10),
    ],
    ids=["prefill_tp4", "decode_pp2", "both", "decode_ep4"],
)
def test_prefill_and_decode_may_differ_in_layout(
    prefill, decode, expected_widths, roles_for_gpus
) -> None:
    """Each role's width is the shared layout with its own overrides applied."""
    generation = _megatron_config(prefill_engine=prefill, decode_engine=decode)
    assert role_overrides(generation, "prefill") == prefill
    assert role_overrides(generation, "decode") == decode
    policy = _policy(generation)
    widths = engine_widths(policy)
    assert widths == expected_widths
    replica = expected_widths["prefill"] + 2 * expected_widths["decode"]
    roles, _, _ = plan_engines(
        roles_for_gpus,
        layout=resolve_disagg_layout(generation),
        aggregated_width=1,
        prefill_width=widths["prefill"],
        decode_width=widths["decode"],
        backend_cfg_key="mcore_generation_config",
    )
    assert roles == ["prefill", "decode", "decode"] * (roles_for_gpus // replica)


def test_plan_megatron_engines_lists_each_engine_in_replica_order() -> None:
    """One (role, width) per engine: each replica's prefill engines, then its decode."""
    generation = _megatron_config(prefill_engine={"tensor_model_parallel_size": 4})
    policy = _policy(generation)
    # Replica: 1 prefill x 4 + 2 decode x 2 = 8 GPUs; 16 GPUs hold two.
    roles, widths = plan_megatron_engines(policy, 16)
    assert roles == ["prefill", "decode", "decode"] * 2
    assert widths == [4, 2, 2] * 2
    with pytest.raises(ValueError, match=r"replica width 8 GPUs .* 12 inference GPUs"):
        plan_megatron_engines(policy, 12)


def test_experts_wider_than_tp_size_every_engine_and_its_nvlink_span() -> None:
    """TP 1 / EP 2: every engine holds the 2-rank expert grid, so placement
    hands out 2 GPUs per engine and keeps each engine inside one NVLink domain."""
    generation = _megatron_config()
    generation["mcore_generation_config"].update(
        {"tensor_model_parallel_size": 1, "expert_model_parallel_size": 2}
    )
    policy = _policy(generation)
    # Replica: 1 prefill + 2 decode engines of 2 GPUs = 6 GPUs; 12 hold two.
    roles, widths = plan_megatron_engines(policy, 12)
    assert roles == ["prefill", "decode", "decode"] * 2
    assert widths == [2, 2, 2] * 2
    assert MegatronGeneration.nvlink_domain_span(policy) == 2  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"replica width 6 GPUs .* 8 inference GPUs"):
        plan_megatron_engines(policy, 8)


def test_each_role_builds_its_engines_with_its_own_expert_grid() -> None:
    """Shared TP 1 / EP 2; prefill overrides to EP 4 / ETP 2 and decode down to
    EP 1: each role's dedicated inference layout carries its own EP and ETP."""
    generation = _megatron_config(
        prefill_engine={
            "expert_model_parallel_size": 4,
            "expert_tensor_parallel_size": 2,
        },
        decode_engine={"expert_model_parallel_size": 1},
    )
    generation["mcore_generation_config"].update(
        {"tensor_model_parallel_size": 1, "expert_model_parallel_size": 2}
    )
    policy = _policy(generation)

    for role, ep, etp in (("prefill", 4, 2), ("decode", 1, 1)):
        layout = merged_inference_megatron_cfg(
            policy,  # type: ignore[arg-type]
            role=role,
        )
        assert layout["expert_model_parallel_size"] == ep
        assert layout["expert_tensor_parallel_size"] == etp
    # Replica: one 8-GPU prefill engine (ETP 2 x EP 4) + two 1-GPU decode engines.
    roles, widths = plan_megatron_engines(policy, 10)
    assert roles == ["prefill", "decode", "decode"]
    assert widths == [8, 1, 1]


def test_a_role_expert_tp_override_still_refuses_inference_optimized_etp() -> None:
    """inference_optimized MoE layers have no expert TP, per role as for the shared layout."""
    generation = _megatron_config(
        decode_engine={"expert_tensor_parallel_size": 2},
    )
    generation["mcore_generation_config"].update(
        {"transformer_impl": "inference_optimized", "sequence_parallel": True}
    )
    policy = _policy(generation)

    assert engine_width(policy, "prefill") == 2
    decode = generation["mcore_generation_config"]["decode_engine"]
    assert decode["expert_tensor_parallel_size"] == 2
    with pytest.raises(ValueError, match="expert_tensor_parallel_size=1"):
        check_generation_settings(generation, megatron_cfg=policy["megatron_cfg"])


@pytest.mark.parametrize(
    ("layout", "decode", "expected"),
    [
        pytest.param(
            {"tensor_model_parallel_size": 4, "expert_model_parallel_size": 2},
            {},
            {"prefill": 4, "decode": 4},
            id="tp4_holds_ep2",
        ),
        # Experts wider than TP: the engine grows to hold the expert grid and
        # runs attention data-parallel over the extra ranks.
        pytest.param(
            {"tensor_model_parallel_size": 1, "expert_model_parallel_size": 2},
            {},
            {"prefill": 2, "decode": 2},
            id="tp1_ep2",
        ),
        pytest.param(
            {"tensor_model_parallel_size": 2, "expert_model_parallel_size": 8},
            {},
            {"prefill": 8, "decode": 8},
            id="tp2_ep8",
        ),
        # Checked per role: a decode override that shrinks TP below the expert
        # grid keeps the decode engine as wide as its experts.
        pytest.param(
            {"tensor_model_parallel_size": 4, "expert_model_parallel_size": 2},
            {"tensor_model_parallel_size": 1},
            {"prefill": 4, "decode": 2},
            id="decode_override_narrower_than_experts",
        ),
        # Expert TP counts toward the expert grid too, and PP multiplies both grids.
        pytest.param(
            {
                "tensor_model_parallel_size": 2,
                "expert_model_parallel_size": 2,
                "expert_tensor_parallel_size": 2,
                "pipeline_model_parallel_size": 2,
            },
            {},
            {"prefill": 8, "decode": 8},
            id="etp_and_pp",
        ),
    ],
)
def test_engine_width_holds_the_dense_and_expert_grids(
    layout, decode, expected
) -> None:
    """An engine spans the wider of TP x PP x CP and ETP x EP x PP."""
    generation = _megatron_config(decode_engine=decode)
    generation["mcore_generation_config"].update(layout)
    policy = _policy(generation)

    assert engine_width(policy, "prefill") == expected["prefill"]
    assert engine_widths(policy) == expected


@pytest.mark.parametrize(
    ("layout", "decode", "match"),
    [
        # Width 3 is not divisible by TP 2, so MCore would refuse it at model build.
        pytest.param(
            {"tensor_model_parallel_size": 2, "expert_model_parallel_size": 3},
            {},
            r"prefill engines .*\(2\) .*\(3\) to divide the other",
            id="tp2_ep3",
        ),
        pytest.param(
            {"tensor_model_parallel_size": 4, "expert_model_parallel_size": 3},
            {},
            r"prefill engines .*\(4\) .*\(3\) to divide the other",
            id="tp4_ep3",
        ),
        # Checked per role: only the decode override breaks the nesting.
        pytest.param(
            {"tensor_model_parallel_size": 4, "expert_model_parallel_size": 2},
            {"expert_model_parallel_size": 3},
            r"decode engines .*mcore_generation_config\.decode_engine",
            id="decode_override_does_not_nest",
        ),
    ],
)
def test_dynamo_refuses_grids_that_do_not_nest(layout, decode, match) -> None:
    """Startup validation identifies the engine whose grids do not nest."""
    generation = _megatron_config(decode_engine=decode)
    generation["mcore_generation_config"].update(layout)
    policy = _policy(generation)

    with pytest.raises(ValueError, match=match):
        check_generation(
            single_controller_config(policy), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


@pytest.mark.parametrize(
    ("layout", "decode", "match"),
    [
        pytest.param(
            {"tensor_model_parallel_size": 1, "expert_tensor_parallel_size": 2},
            {},
            r"prefill engines .*expert_model_parallel_size=1",
            id="tp1_etp2_ep1",
        ),
        pytest.param(
            {"tensor_model_parallel_size": 1},
            {"expert_tensor_parallel_size": 2},
            r"decode engines .*expert_model_parallel_size=1",
            id="decode_override_etp2_ep1",
        ),
    ],
)
def test_dynamo_refuses_an_expert_grid_widened_by_etp_alone(
    layout, decode, match
) -> None:
    """MCore reserves the dummy-forward state slot only for EP > 1, so ETP alone cannot widen an engine."""
    generation = _megatron_config(decode_engine=decode)
    generation["mcore_generation_config"].update(layout)
    policy = _policy(generation)

    with pytest.raises(ValueError, match=match):
        check_generation(
            single_controller_config(policy), entrypoint=EntryPoint.SINGLE_CONTROLLER
        )


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        pytest.param(
            _set("disaggregation", "enabled", value=False),
            "requires policy.generation.disaggregation.enabled=true",
            id="needs_disaggregation",
        ),
        pytest.param(
            _set("disaggregation", "num_decode_engines", value=0),
            "at least one prefill and one decode",
            id="zero_decode",
        ),
        pytest.param(
            _set("disaggregation", "num_frontend_workers", value=2),
            "num_frontend_workers must be 1",
            id="one_frontend",
        ),
        pytest.param(
            _set("colocated", value={"enabled": True}),
            "colocated.enabled must be false",
            id="colocated",
        ),
        pytest.param(
            _set("refit_transport", value="nccl_reshard"),
            "refit_transport=nccl_reshard is not supported.*dynamo=true",
            id="refit_transport",
        ),
        pytest.param(
            _set("quant_cfg", value={"algorithm": "nvfp4"}),
            "quant_cfg is not supported",
            id="quantization",
        ),
        pytest.param(
            _set("mcore_generation_config", "enable_prefix_caching", value=False),
            "enable_prefix_caching",
            id="prefix_caching",
        ),
        pytest.param(
            _set(
                "mcore_generation_config", "kv_cache_management_mode", value="recompute"
            ),
            "persist",
            id="kv_cache_mode",
        ),
        pytest.param(
            _set("mcore_generation_config", "expose_http_server", value=True),
            "expose_http_server",
            id="http_server",
        ),
        pytest.param(
            _set("disaggregation", "num_prefill_engines", value=0),
            "at least one prefill and one decode",
            id="zero_prefill",
        ),
        pytest.param(
            _set("disaggregation", "frontend_tokenize", value=True),
            "frontend_tokenize false",
            id="frontend_tokenize",
        ),
        pytest.param(
            _set("real_quant", value=True),
            "real_quant is not supported",
            id="real_quant",
        ),
    ],
)
def test_validation_rejects_unsupported_shapes(mutate, match) -> None:
    config = _megatron_config()
    mutate(config)
    with pytest.raises(ValueError, match=match):
        check_single_controller_generation(single_controller_config(_policy(config)))


def test_validation_accepts_the_reference_shape_and_null_colocated() -> None:
    for generation in (_megatron_config(), _megatron_config(colocated=None)):
        check_generation(
            single_controller_config(_policy(generation)),
            entrypoint=EntryPoint.SINGLE_CONTROLLER,
        )


@pytest.mark.parametrize("refit_backend", ["nccl", "gloo"])
def test_native_mcore_refit_reaches_the_rollout_guard(refit_backend) -> None:
    # The aggregated Megatron engines' refit: each training rank sends its own
    # shards to the engine ranks that hold them.
    config = _megatron_config(refit_transport="mcore")
    config["mcore_generation_config"]["refit_backend"] = refit_backend
    with pytest.raises(ValueError, match="dynamo=true.*SingleController rollouts"):
        check_single_controller_generation(single_controller_config(_policy(config)))


@pytest.mark.parametrize(
    "refit_backend",
    [
        pytest.param(None, id="unset"),
        pytest.param(_DELETE, id="absent"),
        pytest.param("nccl_m2n", id="nccl_m2n"),
        pytest.param("nvshmem", id="nvshmem"),
    ],
)
def test_validation_rejects_native_refit_backends_the_engines_cannot_use(
    refit_backend,
) -> None:
    config = _megatron_config(refit_transport="mcore")
    # The base config carries no refit_backend; "absent" leaves it that way.
    if refit_backend is not _DELETE:
        config["mcore_generation_config"]["refit_backend"] = refit_backend
    if refit_backend is _DELETE or refit_backend is None:
        match = "refit_backend must be.*when refit_transport='mcore'"
    else:
        match = f"refit_backend={refit_backend} is not supported.*dynamo=true"
    with pytest.raises(ValueError, match=match):
        check_single_controller_generation(single_controller_config(_policy(config)))


@pytest.mark.parametrize(
    "role_layouts",
    [
        pytest.param({}, id="shared_layout"),
        pytest.param(
            {"prefill_engine": {"tensor_model_parallel_size": 4}},
            id="role_layouts",
        ),
    ],
)
def test_megatron_generation_refuses_the_switch_until_rollouts_are_served(
    role_layouts,
) -> None:
    generation = _megatron_config(**role_layouts)
    with pytest.raises(ValueError, match="dynamo=true.*SingleController rollouts"):
        check_single_controller_generation(
            single_controller_config(_policy(generation))
        )


def test_megatron_generation_names_an_unservable_shape_first() -> None:
    generation = _megatron_config()
    generation["disaggregation"]["enabled"] = False
    with pytest.raises(ValueError, match="disaggregation.enabled=true"):
        check_single_controller_generation(
            single_controller_config(_policy(generation))
        )


@pytest.mark.parametrize(
    "entrypoint",
    [EntryPoint.GRPO, EntryPoint.DISTILLATION, EntryPoint.SINGLE_CONTROLLER],
)
def test_megatron_generation_requires_megatron_trainer(entrypoint) -> None:
    config = single_controller_config(_policy())
    config.policy["megatron_cfg"] = {"enabled": False}
    with pytest.raises(ValueError, match="policy.megatron_cfg.enabled=true"):
        check_generation(config, entrypoint=entrypoint)


@pytest.mark.parametrize(
    "entrypoint",
    [EntryPoint.GRPO, EntryPoint.DISTILLATION, EntryPoint.SINGLE_CONTROLLER],
)
@pytest.mark.parametrize("dynamo", [True, False], ids=["dynamo_on", "dynamo_off"])
def test_megatron_generation_rejects_user_supplied_engine_role(
    entrypoint, dynamo
) -> None:
    """Only derived engine configs may specify a role."""
    generation = _megatron_config(dynamo=dynamo, _disaggregation_role="prefill")
    config = single_controller_config(_policy(generation))
    with pytest.raises(ValueError, match="set per engine by MegatronDynamoGeneration"):
        check_generation(config, entrypoint=entrypoint)


def test_megatron_generation_refuses_router_replay_behind_dynamo() -> None:
    """The KV handoff carries no routing-replay buffers, so the switch refuses router replay."""
    generation = _megatron_config()
    master_config = single_controller_config(_policy(generation))
    master_config.policy["router_replay"] = {"enabled": True}
    with pytest.raises(
        ValueError,
        match="router_replay.enabled.*policy.generation.dynamo=true",
    ):
        check_single_controller_generation(master_config)


def test_megatron_generation_refuses_quantization_behind_dynamo() -> None:
    generation = _megatron_config()
    master_config = single_controller_config(_policy(generation))
    master_config.policy["quant_cfg"] = {"algorithm": "fp8"}
    with pytest.raises(
        ValueError,
        match="policy.quant_cfg.*policy.generation.dynamo=true",
    ):
        check_single_controller_generation(master_config)


def test_megatron_generation_refuses_disaggregation_without_dynamo() -> None:
    """Only the Dynamo fleet reads the block; without it the run would serve
    plain aggregated engines."""
    generation = _megatron_config(dynamo=False)
    with pytest.raises(ValueError, match="requires policy.generation.dynamo=true"):
        check_single_controller_generation(
            single_controller_config(_policy(generation))
        )


@pytest.mark.parametrize("role_key", ["prefill_engine", "decode_engine"])
def test_megatron_generation_refuses_role_layouts_without_dynamo(role_key) -> None:
    """Only engines behind Dynamo read the per-role layouts; without it they
    would be dropped and the run would use the shared layout."""
    generation = _megatron_config(
        dynamo=False, **{role_key: {"tensor_model_parallel_size": 8}}
    )
    generation["disaggregation"]["enabled"] = False
    with pytest.raises(ValueError, match="ignored without it"):
        check_single_controller_generation(
            single_controller_config(_policy(generation))
        )


@pytest.mark.parametrize("entrypoint", [EntryPoint.GRPO, EntryPoint.DISTILLATION])
def test_legacy_megatron_disaggregation_requires_dynamo(entrypoint):
    generation = _megatron_config(dynamo=False)
    config = GenerationTestConfig(policy=_policy(generation))
    with pytest.raises(ValueError, match="requires policy.generation.dynamo=true"):
        check_generation(config, entrypoint=entrypoint)


@pytest.mark.parametrize("role_key", ["prefill_engine", "decode_engine"])
@pytest.mark.parametrize("entrypoint", [EntryPoint.GRPO, EntryPoint.DISTILLATION])
def test_legacy_entrypoints_refuse_role_layouts_without_dynamo(
    role_key, entrypoint
) -> None:
    """Legacy runs would silently drop per-role layouts without Dynamo."""
    generation = _megatron_config(
        dynamo=False, **{role_key: {"tensor_model_parallel_size": 8}}
    )
    generation["disaggregation"]["enabled"] = False
    with pytest.raises(ValueError, match="ignored without it"):
        check_generation(
            single_controller_config(_policy(generation)), entrypoint=entrypoint
        )


def test_dynamo_cfg_is_the_shared_dynamo_schema() -> None:
    """Megatron reads the same ``dynamo_cfg`` block as vLLM, Gym fields included."""
    generation = _megatron_config(
        dynamo_cfg={
            "request_timeout_s": 30.0,
            "frontend_args": {
                "session_affinity_ttl_secs": 600,
                "render_workers": 2,
            },
        }
    )
    check_generation(
        single_controller_config(_policy(generation)),
        entrypoint=EntryPoint.SINGLE_CONTROLLER,
    )

    generation = _megatron_config(dynamo_cfg={"bogus": 1})
    with pytest.raises(ValueError, match="extra_forbidden|Extra inputs"):
        check_generation(
            single_controller_config(_policy(generation)),
            entrypoint=EntryPoint.SINGLE_CONTROLLER,
        )


def test_nvlink_domain_span_is_the_widest_engine() -> None:
    """The router pairs prefill and decode engines across the whole fleet, so
    only one engine needs NVLink, not a whole replica."""
    policy = _policy(
        _megatron_config(
            prefill_engine={"tensor_model_parallel_size": 4},
            decode_engine={"tensor_model_parallel_size": 1},
        )
    )
    assert MegatronGeneration.nvlink_domain_span(policy) == 4  # type: ignore[arg-type]
    # Decode wider than prefill: the span must follow the wider role.
    wide_decode = _policy(
        _megatron_config(
            prefill_engine={"tensor_model_parallel_size": 1},
            decode_engine={"tensor_model_parallel_size": 4},
        )
    )
    assert MegatronGeneration.nvlink_domain_span(wide_decode) == 4  # type: ignore[arg-type]
