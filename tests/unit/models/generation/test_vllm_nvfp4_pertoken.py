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
"""vLLM-side quantizer tests for the NVFP4 per-token W4A4 rollout.

``nvfp4_pertoken.py`` imports vLLM at module scope (it is the vLLM-side
quantizer, a sibling of ``quantization/fp8.py``), so every test goes through
the ``nvfp4_module`` fixture rather than a bare top-of-file import — the same
pattern ``test_vllm_fp8_quantization.py`` uses — so the file still collects
cleanly outside the vllm extra.
"""

import contextlib
import types

import pytest
import torch
from pydantic import ValidationError

pytestmark = pytest.mark.vllm


@pytest.fixture()
def nvfp4_module():
    pytest.importorskip("vllm")
    from nemo_rl.models.generation.vllm.quantization import nvfp4_pertoken as M

    yield M


def _quantizer_with_layer_quantized(
    M, quantized: bool, expected_roles=None, *, is_gated=True
):
    """Build a quantizer around one gated or non-gated target inventory."""
    quantizer = M.NvFp4PerTokenQuantizer.__new__(M.NvFp4PerTokenQuantizer)
    quantizer._model = None
    owner = torch.nn.Module()
    projections = (
        (("w1", "gate_proj"), ("w2", "down_proj"), ("w3", "up_proj"))
        if is_gated
        else (("w1", "up_proj"), ("w2", "down_proj"))
    )
    specs = tuple(
        M.ExpertWeightSpec(
            checkpoint_suffix=f"experts.0.{projection}.weight",
            logical_key="experts.0.<projection>",
            role=role,
        )
        for role, projection in projections
    )
    if expected_roles is None:
        expected_roles = {("experts.0.<projection>", spec.role) for spec in specs}
    target = M.RoutedExpertTarget(
        module=owner,
        module_name="model.layers.0.mlp.experts",
        is_gated=is_gated,
        specs=specs,
        specs_by_suffix={spec.checkpoint_suffix: spec for spec in specs},
        expected_roles=frozenset(expected_roles),
    )
    quantizer._targets = {id(owner): target} if quantized else {}
    quantizer._all_target_suffixes = (
        {spec.checkpoint_suffix for spec in specs} if quantized else set()
    )
    quantizer._pending = {}
    quantizer._seen_roles = {}
    quantizer._quantized_events = 0
    quantizer._resolve_module = lambda name: owner if ".experts." in name else None
    return quantizer


def _fake_scaled_fp4_quant(monkeypatch, M, *, scale_shape_fn=None):
    """Stub vLLM's kernel so tests don't need real CUDA/FlashInfer.

    Records every ``(weight, global_scale)`` call and returns a
    deterministic packed/scale pair shaped like the real kernel's linear
    (non-swizzled) layout, unless ``scale_shape_fn`` overrides the scale shape.
    """
    calls = []

    def fake(weight, global_scale, is_sf_swizzled_layout, backend):
        assert is_sf_swizzled_layout is False
        assert backend == "none"
        calls.append((weight, global_scale))
        m, n = weight.shape
        shape = scale_shape_fn(m, n) if scale_shape_fn else (m, n // 16)
        packed = torch.zeros((m, n // 2), dtype=torch.uint8)
        scale = torch.zeros(shape, dtype=torch.float8_e4m3fn)
        return packed, scale

    monkeypatch.setattr(M.ops, "scaled_fp4_quant", fake)
    return calls


# ------------------------------------------------------------- quantizer


def test_pair_shares_one_global_scale(nvfp4_module, monkeypatch):
    """C2: gate and up must be quantized under one shared per-expert scale."""
    M = nvfp4_module
    calls = _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)

    gate = torch.randn(8, 32) * 3.0
    up = torch.randn(8, 32) * 5.0
    p = "model.layers.0.mlp.experts.0"
    out = dict(
        quantizer.process(
            [
                (f"{p}.gate_proj.weight", gate),
                (f"{p}.up_proj.weight", up),
            ]
        )
    )

    assert torch.equal(
        out[f"{p}.gate_proj.weight_scale_2"], out[f"{p}.up_proj.weight_scale_2"]
    )
    expected_amax = max(gate.abs().max(), up.abs().max())
    expected_scale_2 = (expected_amax / (6.0 * 448.0)).float()
    assert torch.allclose(out[f"{p}.gate_proj.weight_scale_2"], expected_scale_2)
    assert len(calls) == 2  # one scaled_fp4_quant call per projection


def test_pending_survives_batch_split(nvfp4_module, monkeypatch):
    """C1: a gate/up pair may arrive in two different IPC batches."""
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)
    p = "model.layers.0.mlp.experts.0"

    out1 = quantizer.process([(f"{p}.gate_proj.weight", torch.randn(8, 32))])
    assert out1 == []
    assert quantizer._pending

    out2 = dict(quantizer.process([(f"{p}.up_proj.weight", torch.randn(8, 32))]))
    assert f"{p}.gate_proj.weight" in out2
    assert f"{p}.up_proj.weight" in out2
    assert not quantizer._pending


def test_pending_clones_off_recycled_source_buffer(nvfp4_module, monkeypatch):
    """C1: the pending half must survive the sender recycling its IPC buffer."""
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)
    p = "model.layers.0.mlp.experts.0"

    gate = torch.ones(8, 32)
    quantizer.process([(f"{p}.gate_proj.weight", gate)])
    gate.fill_(999.0)  # simulate the sender overwriting the recycled buffer

    up = torch.ones(8, 32) * 2.0
    out = dict(quantizer.process([(f"{p}.up_proj.weight", up)]))

    expected_scale_2 = torch.tensor(2.0 / (6.0 * 448.0))
    assert torch.allclose(out[f"{p}.gate_proj.weight_scale_2"], expected_scale_2)


def test_finish_raises_on_unpaired_half(nvfp4_module, monkeypatch):
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)

    quantizer.process(
        [
            (
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                torch.randn(8, 32),
            )
        ]
    )
    with pytest.raises(RuntimeError, match=r"model\.layers\.0\.mlp\.experts.*0"):
        quantizer.finish()


def test_duplicate_projection_is_fatal(nvfp4_module, monkeypatch):
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)
    name = "model.layers.0.mlp.experts.0.down_proj.weight"

    quantizer.process([(name, torch.randn(8, 32))])
    with pytest.raises(RuntimeError, match="duplicate w2 checkpoint weight"):
        quantizer.process([(name, torch.randn(8, 32))])


def test_finish_raises_when_nothing_quantized(nvfp4_module):
    """A config/name mismatch must not silently degrade to an all-BF16 refit."""
    M = nvfp4_module
    quantizer = _quantizer_with_layer_quantized(M, True)
    with pytest.raises(RuntimeError, match="did not cover every selected"):
        quantizer.finish()


def test_finish_allows_pipeline_stage_with_no_local_nvfp4_targets(nvfp4_module, capsys):
    M = nvfp4_module
    quantizer = _quantizer_with_layer_quantized(M, False)

    quantizer.finish()

    assert "across 0 RoutedExperts containers" in capsys.readouterr().out


def test_finish_prints_liveness_line_on_success(nvfp4_module, monkeypatch, capsys):
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)

    quantizer.process(
        [
            ("model.layers.0.mlp.experts.0.gate_proj.weight", torch.randn(8, 32)),
            ("model.layers.0.mlp.experts.0.up_proj.weight", torch.randn(8, 32)),
            ("model.layers.0.mlp.experts.0.down_proj.weight", torch.randn(8, 32)),
        ]
    )
    quantizer.finish()

    # One W1/W3 shared-scale pair plus one independent W2 tensor.
    assert "[nvfp4_pertoken] refit: quantized 2" in capsys.readouterr().out


def test_nccl_reshard_requires_only_local_expert_projections(nvfp4_module, monkeypatch):
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)
    key, target = next(iter(quantizer._targets.items()))
    owner = target.module
    owner.moe_config = types.SimpleNamespace(is_act_and_mul=True)
    owner.ckpt_gate_proj_name = "gate_proj"
    owner.ckpt_down_proj_name = "down_proj"
    owner.ckpt_up_proj_name = "up_proj"
    owner.get_expert_mapping = lambda: [
        ("experts.", f"experts.{i}.{proj}_proj.", i, role)
        for i in (0, 1)
        for proj, role in (("gate", "w1"), ("down", "w2"), ("up", "w3"))
    ]
    quantizer._targets[key] = M._build_expert_target(target.module_name, owner)
    gate, up, down = [
        (f"{target.module_name}.1.{proj}_proj.weight", torch.randn(8, 32))
        for proj in ("gate", "up", "down")
    ]

    quantizer.reset(expected_experts_by_target={key: {1}})
    assert not quantizer.process([gate])
    out = dict(quantizer.process([up]))
    assert gate[0] in out and up[0] in out
    with pytest.raises(RuntimeError, match="experts.1.*w2"):
        quantizer.finish()
    assert down[0] in dict(quantizer.process([down]))
    quantizer.finish()

    quantizer.reset()
    quantizer.process([gate, up, down])
    with pytest.raises(RuntimeError, match="experts.0"):
        quantizer.finish()


def test_reset_clears_pending_after_failure_and_after_success(
    nvfp4_module, monkeypatch
):
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)
    p = "model.layers.0.mlp.experts.0"

    quantizer.process([(f"{p}.gate_proj.weight", torch.randn(8, 32))])
    assert quantizer._pending  # simulated failed refit, left a pending half
    quantizer.reset()
    assert not quantizer._pending

    quantizer.process(
        [
            (f"{p}.gate_proj.weight", torch.randn(8, 32)),
            (f"{p}.up_proj.weight", torch.randn(8, 32)),
        ]
    )
    assert not quantizer._pending  # pair already completed
    quantizer.reset()
    assert not quantizer._pending


def test_non_expert_names_pass_through(nvfp4_module):
    M = nvfp4_module
    quantizer = _quantizer_with_layer_quantized(M, True)
    name = "model.layers.0.self_attn.q_proj.weight"
    tensor = torch.randn(4, 4)
    out = quantizer.process([(name, tensor)])
    assert len(out) == 1
    assert out[0][0] == name
    assert torch.equal(out[0][1], tensor)


def test_ignored_expert_layer_passes_through_bf16(nvfp4_module):
    """additional_ignore layers keep their unquantized BF16 FusedMoE method."""
    M = nvfp4_module
    quantizer = _quantizer_with_layer_quantized(M, False)
    name = "model.layers.0.mlp.experts.0.gate_proj.weight"
    tensor = torch.randn(8, 32)
    out = quantizer.process([(name, tensor)])
    assert len(out) == 1
    assert out[0][0] == name
    assert torch.equal(out[0][1], tensor)


def test_quantized_boundary_layer_is_fatal(nvfp4_module):
    """Catch a boundary layer quantized despite semantic method selection.

    Verification uses the decoder-layer index even when the module path differs
    from the legacy ``mlp.experts`` spelling in the configuration patterns.
    """
    M = nvfp4_module
    with pytest.raises(RuntimeError, match="BF16 boundary did not match"):
        M.NvFp4PerTokenQuantizer._verify_boundary(
            ["*.layers.0.mlp.experts*", "*.layers.3.mlp.experts*"],
            {0: "model.layers.0.block_sparse_moe.experts"},
            {},
        )


def test_boundary_verification_is_pipeline_stage_local(nvfp4_module):
    """A stage that owns none of the boundary layers must still pass."""
    M = nvfp4_module
    M.NvFp4PerTokenQuantizer._verify_boundary(
        ["*.layers.0.mlp.experts*", "*.layers.47.mlp.experts*"],
        {20: "model.layers.20.mlp.experts", 21: "model.layers.21.mlp.experts"},
        {},
    )
    # And a stage that owns them excludes exactly those.
    M.NvFp4PerTokenQuantizer._verify_boundary(
        ["*.layers.0.mlp.experts*", "*.layers.47.mlp.experts*"],
        {1: "model.layers.1.mlp.experts"},
        {0: "model.layers.0.mlp.experts"},
    )


def test_boundary_verification_skips_a_stage_with_no_local_target(nvfp4_module):
    """A pipeline stage holding only BF16 boundary layers has nothing to check."""
    M = nvfp4_module
    M.NvFp4PerTokenQuantizer._verify_boundary(
        None, {}, {0: "model.layers.0.mlp.experts"}
    )


def test_unreadable_boundary_pattern_is_rejected(nvfp4_module):
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
        boundary_layer_indices,
    )

    # vLLM rewrites each `module_path*` entry into `module_path` plus
    # `module_path.*` before storing it (its workaround for vllm#28072), so the
    # runtime list holds forms this module never wrote. All must read back.
    assert boundary_layer_indices(
        [
            "*.layers.7.mlp.experts*",
            "*.layers.7.mlp.experts",
            "*.layers.7.mlp.experts.*",
        ]
    ) == {7}
    with pytest.raises(ValueError, match="cannot read a layer index"):
        boundary_layer_indices(["*.mlp.experts*"])


def test_module_path_without_a_layer_index_is_rejected(nvfp4_module):
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
        module_layer_index,
    )

    assert module_layer_index("model.layers.13.block_sparse_moe.experts") == 13
    with pytest.raises(ValueError, match="layers.<index>"):
        module_layer_index("model.experts")


def test_boundary_excluding_a_layer_it_should_not_is_fatal(nvfp4_module):
    M = nvfp4_module
    with pytest.raises(RuntimeError, match="expected NVFP4"):
        M.NvFp4PerTokenQuantizer._verify_boundary(
            ["*.layers.0.mlp.experts*"],
            {},
            {0: "model.layers.0.mlp.experts", 7: "model.layers.7.mlp.experts"},
        )


def test_passthrough_clones_off_recycled_source_buffer(nvfp4_module):
    """Cross-batch staleness guard: passthrough tensors must not be IPC-buffer views.

    vLLM's layerwise reload buffers every weight_loader call's arguments
    (including the tensor) and replays them at layer completion, which can
    land after the sender has recycled this batch's IPC buffer for a later
    one. A passthrough tensor handed through un-cloned would silently
    corrupt whatever layer it belongs to once replayed.
    """
    M = nvfp4_module
    quantizer = _quantizer_with_layer_quantized(M, True)
    name = "model.layers.0.self_attn.q_proj.weight"
    tensor = torch.ones(4, 4)
    out = quantizer.process([(name, tensor)])
    assert out[0][1].data_ptr() != tensor.data_ptr()
    tensor.fill_(999.0)  # simulate the sender overwriting the recycled buffer
    assert torch.equal(out[0][1], torch.ones(4, 4))
    assert not quantizer._pending


def test_emits_weight_and_scale_names_per_expert(nvfp4_module, monkeypatch):
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)
    p = "model.layers.0.mlp.experts.0"

    out = dict(
        quantizer.process(
            [
                (f"{p}.gate_proj.weight", torch.randn(8, 32)),
                (f"{p}.up_proj.weight", torch.randn(8, 32)),
                (f"{p}.down_proj.weight", torch.randn(32, 16)),
            ]
        )
    )

    for proj in ("gate_proj", "up_proj", "down_proj"):
        for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale"):
            assert f"{p}.{proj}.{suffix}" in out
        assert out[f"{p}.{proj}.input_scale"].item() == 1.0
    assert len(out) == 12


def test_rejects_swizzled_scale_shape(nvfp4_module, monkeypatch):
    """The default swizzled layout must be caught, not silently accepted.

    ``scaled_fp4_quant`` defaults to swizzled scales; the weight loader wants
    linear ``(m, n // 16)`` ones. For Qwen3-30B-A3B the two buffers happen to
    have identical shapes, so only a shape unlikely to collide (m not a
    multiple of 128) actually exercises this guard.
    """
    M = nvfp4_module
    _fake_scaled_fp4_quant(
        monkeypatch,
        M,
        scale_shape_fn=lambda m, n: (((m + 127) // 128) * 128, n // 16),
    )
    quantizer = _quantizer_with_layer_quantized(M, True)
    with pytest.raises(RuntimeError, match="linear"):
        quantizer.process(
            [
                (
                    "model.layers.0.mlp.experts.0.down_proj.weight",
                    torch.randn(100, 768),
                )
            ]
        )


@pytest.mark.parametrize("shape", [(2, 3, 32), (8, 30)])
def test_rejects_unsupported_expert_weight_shape(nvfp4_module, monkeypatch, shape):
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True)

    with pytest.raises(RuntimeError, match="block size 16"):
        quantizer.process(
            [
                (
                    "model.layers.0.mlp.experts.0.down_proj.weight",
                    torch.randn(*shape),
                )
            ]
        )


@pytest.mark.parametrize(
    ("projection_names", "checkpoint_names"),
    [
        (
            ("gate_proj", "down_proj", "up_proj"),
            ("gate_proj", "down_proj", "up_proj"),
        ),
        (("w1", "w2", "w3"), ("w1", "w2", "w3")),
    ],
    ids=["qwen-style", "w1-w2-w3-style"],
)
def test_vllm_mapping_classifies_projection_names_without_hardcoding(
    nvfp4_module, projection_names, checkpoint_names
):
    M = nvfp4_module

    class FakeRoutedExperts:
        moe_config = types.SimpleNamespace(is_act_and_mul=True)
        ckpt_gate_proj_name, ckpt_down_proj_name, ckpt_up_proj_name = projection_names

        def get_expert_mapping(self):
            gate, down, up = checkpoint_names
            return [
                ("experts.w13_", f"experts.0.{gate}.", 0, "w1"),
                ("experts.w2_", f"experts.0.{down}.", 0, "w2"),
                ("experts.w13_", f"experts.0.{up}.", 0, "w3"),
            ]

    target = M._build_expert_target("model.layers.0.mlp.experts", FakeRoutedExperts())
    assert {spec.role for spec in target.specs} == {"w1", "w2", "w3"}
    assert {spec.checkpoint_suffix for spec in target.specs} == {
        f"experts.0.{name}.weight" for name in checkpoint_names
    }
    assert len({spec.logical_key for spec in target.specs}) == 1
    assert set(target.specs_by_suffix) == {
        f"experts.0.{name}.weight" for name in checkpoint_names
    }


def test_vllm_mapping_rejects_incomplete_projection_group(nvfp4_module):
    M = nvfp4_module

    class FakeRoutedExperts:
        moe_config = types.SimpleNamespace(is_act_and_mul=True)
        ckpt_gate_proj_name = "w1"
        ckpt_down_proj_name = "w2"
        ckpt_up_proj_name = "w3"

        def get_expert_mapping(self):
            return [
                ("experts.w13_", "experts.0.w1.", 0, "w1"),
                ("experts.w2_", "experts.0.w2.", 0, "w2"),
            ]

    with pytest.raises(RuntimeError, match="incomplete vLLM expert mapping"):
        M._build_expert_target("model.layers.0.mlp.experts", FakeRoutedExperts())


# ------------------------------------------------------------- config


def test_rollout_config_defaults(nvfp4_module):
    M = nvfp4_module
    cfg = M.NvFp4PerTokenRolloutConfig()
    assert cfg.resolved_ignore() == []

    layer_ignore = "*.layers.0.mlp.experts*"
    cfg2 = M.NvFp4PerTokenRolloutConfig.model_validate(
        {"enabled": True, "additional_ignore": [layer_ignore]}
    )
    assert cfg2.resolved_ignore() == [*M.DEFAULT_NVFP4_PERTOKEN_IGNORE, layer_ignore]

    with pytest.raises(ValidationError, match="unknown_key"):
        M.NvFp4PerTokenRolloutConfig.model_validate({"enabled": True, "unknown_key": 1})
    with pytest.raises(ValidationError, match="ignore"):
        M.NvFp4PerTokenRolloutConfig.model_validate({"enabled": True, "ignore": []})


@pytest.mark.parametrize(
    "pattern",
    [
        "*.layers.0.mlp.experts.1*",
        "*.layers.0.mlp.experts.1.gate_proj*",
        "*.layers.0.mlp.experts.*.gate_proj*",
        "*self_attn*",
    ],
)
def test_rollout_config_rejects_partial_expert_ignore(nvfp4_module, pattern):
    M = nvfp4_module
    with pytest.raises(ValidationError, match="complete expert layers"):
        M.NvFp4PerTokenRolloutConfig.model_validate(
            {"enabled": True, "additional_ignore": [pattern]}
        )


def test_boundary_ignores_are_derived_and_supplied_patterns_require_parity(
    nvfp4_module,
):
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
        resolve_boundary_ignore_patterns,
    )

    expected = [
        "*.layers.0.mlp.experts*",
        "*.layers.1.mlp.experts*",
        "*.layers.44.mlp.experts*",
        "*.layers.45.mlp.experts*",
        "*.layers.46.mlp.experts*",
        "*.layers.47.mlp.experts*",
    ]
    assert (
        resolve_boundary_ignore_patterns(
            num_hidden_layers=48,
            first_last_layers_bf16=True,
            num_layers_at_start_in_bf16=2,
            num_layers_at_end_in_bf16=4,
            expected_additional_ignore=expected,
        )
        == expected
    )
    with pytest.raises(ValueError, match="does not match"):
        resolve_boundary_ignore_patterns(
            num_hidden_layers=48,
            first_last_layers_bf16=True,
            num_layers_at_start_in_bf16=2,
            num_layers_at_end_in_bf16=4,
            expected_additional_ignore=expected[:-1],
        )
    # An entry point that skipped driver-side normalization reaches the trainer
    # with an empty value; that must fail rather than silently quantize the
    # layers the trainer keeps in BF16.
    with pytest.raises(ValueError, match="did not run for this entry point"):
        resolve_boundary_ignore_patterns(
            num_hidden_layers=48,
            first_last_layers_bf16=True,
            num_layers_at_start_in_bf16=2,
            num_layers_at_end_in_bf16=4,
            expected_additional_ignore=[],
        )


def test_boundary_ignores_ignore_inactive_mcore_count_defaults(nvfp4_module):
    from nemo_rl.models.generation.vllm.quantization.nvfp4_pertoken_config import (
        resolve_boundary_ignore_patterns,
    )

    assert (
        resolve_boundary_ignore_patterns(
            num_hidden_layers=48,
            first_last_layers_bf16=False,
            num_layers_at_start_in_bf16=1,
            num_layers_at_end_in_bf16=1,
        )
        == []
    )
    with pytest.raises(ValueError, match="does not match"):
        resolve_boundary_ignore_patterns(
            num_hidden_layers=48,
            first_last_layers_bf16=False,
            num_layers_at_start_in_bf16=1,
            num_layers_at_end_in_bf16=1,
            expected_additional_ignore=["*.layers.0.mlp.experts*"],
        )


def test_modelopt_parser_keeps_fixed_w4a4_block16_contract(nvfp4_module):
    M = nvfp4_module
    ignore = ["*.layers.0.mlp.experts*"]
    parsed = M.NvFp4PerTokenConfig.from_config(
        M.build_nvfp4_pertoken_hf_quant_config(ignore)
    )

    assert parsed.quant_method == "NVFP4"
    assert parsed.group_size == 16
    assert parsed.exclude_modules == ignore


def test_quant_config_keeps_ordinary_linears_unquantized(nvfp4_module, monkeypatch):
    M = nvfp4_module

    class FakeLinear(torch.nn.Module):
        pass

    class FakeHead(torch.nn.Module):
        pass

    class FakeUnquantizedLinearMethod:
        pass

    monkeypatch.setattr(M, "LinearBase", FakeLinear)
    monkeypatch.setattr(M, "ParallelLMHead", FakeHead)
    monkeypatch.setattr(M, "UnquantizedLinearMethod", FakeUnquantizedLinearMethod)
    config = M.NvFp4PerTokenConfig.from_config(
        M.build_nvfp4_pertoken_hf_quant_config([])
    )

    assert isinstance(
        config.get_quant_method(FakeLinear(), "model.layers.0.mlp.dense"),
        FakeUnquantizedLinearMethod,
    )
    assert isinstance(
        config.get_quant_method(FakeHead(), "lm_head"),
        FakeUnquantizedLinearMethod,
    )


@pytest.mark.parametrize(
    "expert_path",
    [
        "model.layers.{layer}.mlp.experts",
        "backbone.layers.{layer}.mixer.experts",
        "model.layers.{layer}.block_sparse_moe.experts",
    ],
)
def test_quant_config_selects_only_supported_routed_experts(
    nvfp4_module, monkeypatch, expert_path: str
):
    M = nvfp4_module

    class FakeRoutedExperts(torch.nn.Module):
        def __init__(self, *, num_fused_shared_experts=0):
            super().__init__()
            self.moe_config = object()
            self.expert_map_manager = types.SimpleNamespace(
                num_fused_shared_experts=num_fused_shared_experts
            )

    class FakeSelectedMethod:
        def __init__(self, quant_config, moe_config):
            self.quant_config = quant_config
            self.moe_config = moe_config

    class FakeUnquantizedMethod:
        def __init__(self, moe_config):
            self.moe_config = moe_config

    monkeypatch.setattr(M, "RoutedExperts", FakeRoutedExperts)
    monkeypatch.setattr(M, "UnquantizedFusedMoEMethod", FakeUnquantizedMethod)
    config = M.NvFp4PerTokenConfig.from_config(
        M.build_nvfp4_pertoken_hf_quant_config(["*.layers.0.mlp.experts*"])
    )
    config.FusedMoEMethodCls = FakeSelectedMethod

    selected = config.get_quant_method(FakeRoutedExperts(), expert_path.format(layer=1))
    excluded = config.get_quant_method(FakeRoutedExperts(), expert_path.format(layer=0))

    assert isinstance(selected, FakeSelectedMethod)
    assert isinstance(excluded, FakeUnquantizedMethod)
    with pytest.raises(ValueError, match="fused shared experts"):
        config.get_quant_method(
            FakeRoutedExperts(num_fused_shared_experts=1),
            expert_path.format(layer=1),
        )


def test_shared_resolver_applies_full_mapper_and_packed_module_names(nvfp4_module):
    from nemo_rl.models.generation.vllm.quantization.utils import (
        resolve_module_from_param_name,
    )

    root = torch.nn.Module()
    root.backbone = torch.nn.Module()
    root.backbone.layers = torch.nn.ModuleList([torch.nn.Module()])
    root.backbone.layers[0].mlp = torch.nn.Module()
    expected = torch.nn.Module()
    root.backbone.layers[0].mlp.gate_up_proj = expected
    root.packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    root.hf_to_vllm_mapper = types.SimpleNamespace(
        orig_to_new_prefix={"model.language_model.": "backbone."},
        orig_to_new_substr={".blocks.": ".layers."},
    )

    resolution = resolve_module_from_param_name(
        root, "model.language_model.blocks.0.mlp.gate_proj.weight"
    )

    assert resolution is not None
    assert resolution.module is expected
    assert resolution.mapped_path == (
        "backbone",
        "layers",
        "0",
        "mlp",
        "gate_up_proj",
    )


def test_shared_resolver_fails_closed_for_dropped_or_missing_paths(nvfp4_module):
    from nemo_rl.models.generation.vllm.quantization.utils import (
        resolve_module_from_param_name,
    )

    root = torch.nn.Module()
    root.packed_modules_mapping = {}
    root.hf_to_vllm_mapper = types.SimpleNamespace(
        orig_to_new_prefix={"mtp.": None}, orig_to_new_substr={}
    )

    assert resolve_module_from_param_name(root, "mtp.layers.0.weight") is None
    assert resolve_module_from_param_name(root, "model.missing.weight") is None


# ------------------------------------------------------------- worker extension


def test_prequantized_extension_uses_native_ipc_reload(
    nvfp4_module, monkeypatch, capsys
):
    """IPC quantization feeds one checkpoint-format native vLLM reload."""
    M = nvfp4_module
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.policy.utils import IPCProtocol, calculate_aligned_size

    _fake_scaled_fp4_quant(monkeypatch, M)

    name = "model.layers.0.mlp.experts.0.down_proj.weight"
    source_weight = torch.randn(8, 32)
    source_buffer = source_weight.view(torch.uint8)
    used_bytes = calculate_aligned_size(source_weight.nbytes)
    call_order = []

    class FakeSocket:
        def __init__(self):
            self.payloads = iter(
                [
                    ("ipc-handle", [name], used_bytes),
                    IPCProtocol.COMPLETE,
                ]
            )
            self.sent = []

        def recv_pyobj(self):
            payload = next(self.payloads)
            call_order.append(
                "recv_complete" if payload == IPCProtocol.COMPLETE else "recv_data"
            )
            return payload

        def send(self, payload):
            self.sent.append(payload)
            call_order.append(f"ack_{len(self.sent)}")

    loaded = []
    reload_kwargs = []

    def reload_weights(**kwargs):
        reload_kwargs.append(kwargs)
        loaded.extend(kwargs["weights_iterator"])
        call_order.append("reload_done")

    monkeypatch.setattr(
        vllm_backend,
        "rebuild_cuda_tensor_from_ipc",
        lambda _handle, _device_index: source_buffer,
    )
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: None)
    monkeypatch.setattr(vllm_backend.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        vllm_backend.torch.accelerator,
        "synchronize",
        lambda: call_order.append("final_sync"),
    )

    extension = M.NvFp4PerTokenWorkerExtension.__new__(M.NvFp4PerTokenWorkerExtension)
    extension.device = torch.device("cuda:0")
    vllm_config = object()
    extension.model_runner = types.SimpleNamespace(
        model=object(), reload_weights=reload_weights, vllm_config=vllm_config
    )

    @contextlib.contextmanager
    def set_current_vllm_config(config):
        assert config is vllm_config
        call_order.append("config_enter")
        try:
            yield
        finally:
            call_order.append("config_exit")

    monkeypatch.setattr("vllm.config.set_current_vllm_config", set_current_vllm_config)
    extension.state_dict_info = {name: (source_weight.shape, source_weight.dtype)}
    extension.zmq_socket = FakeSocket()
    extension.maybe_init_zmq = lambda: None
    extension._synchronize_before_ipc_data_ack = lambda: call_order.append("data_sync")
    extension._quantizer = _quantizer_with_layer_quantized(
        M, True, expected_roles={("experts.0.<projection>", "w2")}
    )

    assert extension.update_weights_via_ipc_zmq() is True

    assert len(reload_kwargs) == 1
    assert reload_kwargs[0]["is_checkpoint_format"] is True
    assert [key for key, _ in loaded] == [
        f"{name_prefix}.{suffix}"
        for name_prefix in [name.removesuffix(".weight")]
        for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale")
    ]
    assert extension.zmq_socket.sent == [IPCProtocol.ACK.value.encode()] * 2
    assert call_order == [
        "config_enter",
        "recv_data",
        "data_sync",
        "ack_1",
        "recv_complete",
        "reload_done",
        "config_exit",
        "final_sync",
        "ack_2",
    ]
    assert extension._weight_update_errors_are_fatal()
    assert extension._quantizer is not None
    assert not extension._quantizer._pending
    printed = capsys.readouterr().out
    assert "[nvfp4_pertoken] refit: quantized 1 expert weight groups" in printed


def test_per_token_method_rebuilds_kernel_through_the_installed_vllm_signature(
    nvfp4_module, monkeypatch
):
    """The per-refit kernel rebuild must call vLLM's factory as vLLM 0.29 defines it.

    0.29 dropped the ``layer`` kwarg (the te_nvfp4_pertoken recipe died with
    ``TypeError: unexpected keyword argument 'layer'``). The rebuilt kernel keeps
    vLLM's own experts class so router replay uses in-kernel capture. Binding the
    recorded kwargs to the installed
    factory's signature turns the next upstream signature change into a unit
    failure instead of a GPU-job failure.
    """
    import inspect

    M = nvfp4_module
    from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
        TrtLlmNvFp4ExpertsMonolithic,
    )
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        NvFp4MoeBackend,
        make_nvfp4_moe_kernel,
    )

    # vLLM's ModelOptNvFp4FusedMoE.__init__ probes the GPU for a backend; stand in
    # for it with the attributes the per-token subclass reads.
    def fake_parent_init(self, quant_config, moe_config):
        self.moe = moe_config
        self.use_a16 = False
        self.nvfp4_backend = NvFp4MoeBackend.FLASHINFER_TRTLLM
        self.experts_cls = TrtLlmNvFp4ExpertsMonolithic

    monkeypatch.setattr(M.ModelOptNvFp4FusedMoE, "__init__", fake_parent_init)
    method = M.ModelOptNvFp4PerTokenFusedMoE(
        quant_config=None, moe_config=types.SimpleNamespace(is_act_and_mul=True)
    )
    # Router replay relies on the kernel's own routing_replay_out capture.
    assert method.experts_cls is TrtLlmNvFp4ExpertsMonolithic
    assert method.experts_cls.supports_routing_replay_capture(
        object.__new__(method.experts_cls)
    )

    signature = inspect.signature(make_nvfp4_moe_kernel)
    calls = []
    hook_calls = []

    def recording_make_kernel(**kwargs):
        signature.bind(**kwargs)  # TypeError on any kwarg the installed vLLM lacks
        calls.append(kwargs)
        return types.SimpleNamespace(
            fused_experts=types.SimpleNamespace(
                process_weights_after_loading=lambda layer: hook_calls.append(
                    ("process_weights_after_loading", layer)
                ),
                keep_constants=lambda layer: hook_calls.append(
                    ("keep_constants", layer)
                ),
            )
        )

    monkeypatch.setattr(M, "make_nvfp4_moe_kernel", recording_make_kernel)
    monkeypatch.setattr(
        M,
        "convert_to_nvfp4_moe_kernel_format",
        lambda **kw: tuple(
            kw[k]
            for k in (
                "w13",
                "w13_scale",
                "w13_scale_2",
                "a13_scale",
                "w2",
                "w2_scale",
                "w2_scale_2",
                "a2_scale",
            )
        ),
    )
    monkeypatch.setattr(
        M.ModelOptNvFp4PerTokenFusedMoE,
        "get_fused_moe_quant_config",
        lambda self, layer: "quant-config",
    )

    layer = torch.nn.Module()
    num_experts = 2
    for name, shape in {
        "w13_weight": (num_experts, 8, 4),
        "w13_weight_scale": (num_experts, 8, 1),
        "w13_weight_scale_2": (num_experts, 2),
        "w13_input_scale": (num_experts,),
        "w2_weight": (num_experts, 4, 4),
        "w2_weight_scale": (num_experts, 4, 1),
        "w2_weight_scale_2": (num_experts,),
        "w2_input_scale": (num_experts,),
    }.items():
        layer.register_parameter(
            name, torch.nn.Parameter(torch.zeros(shape), requires_grad=False)
        )
    layer._expert_routing_tables = lambda: ("routing-tables",)

    method.process_weights_after_loading(layer)

    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["experts_cls"] is method.experts_cls
    assert kwargs["per_token_activation"] is True
    # vLLM 0.35's ModelOptNvFp4FusedMoE runs keep_constants first.
    assert hook_calls == [
        ("keep_constants", layer),
        ("process_weights_after_loading", layer),
    ]
    assert kwargs["backend"] is NvFp4MoeBackend.FLASHINFER_TRTLLM
    assert kwargs["routing_tables"] == ("routing-tables",)
    assert kwargs["moe_quant_config"] == "quant-config"


@pytest.mark.parametrize("reverse_order", [False, True])
def test_non_gated_projections_quantize_independently(
    nvfp4_module, monkeypatch, reverse_order: bool
) -> None:
    M = nvfp4_module
    calls = _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True, is_gated=False)
    prefix = "backbone.layers.1.mixer.experts.0"
    weights = [
        ("up_proj", torch.full((16, 32), 2.0)),
        ("down_proj", torch.full((32, 16), 8.0)),
    ]
    if reverse_order:
        weights.reverse()
    # Each projection can arrive in its own IPC batch, in either order.
    for projection, weight in weights:
        emitted = dict(quantizer.process([(f"{prefix}.{projection}.weight", weight)]))
        assert not quantizer._pending
        assert set(emitted) == {
            f"{prefix}.{projection}.{suffix}"
            for suffix in ("weight", "weight_scale", "weight_scale_2", "input_scale")
        }
        torch.testing.assert_close(
            emitted[f"{prefix}.{projection}.weight_scale_2"],
            weight.abs().amax() / (448 * 6),
        )
    quantizer.finish()
    assert len(calls) == 2
    assert not torch.equal(calls[0][1], calls[1][1])
    # A new refit must not inherit the previous manifest or projection scales.
    quantizer.reset()
    for projection, weight in weights:
        emitted = dict(
            quantizer.process([(f"{prefix}.{projection}.weight", weight * 3)])
        )
        torch.testing.assert_close(
            emitted[f"{prefix}.{projection}.weight_scale_2"],
            weight.abs().amax() * 3 / (448 * 6),
        )
    quantizer.finish()
    assert quantizer._quantized_events == 2


@pytest.mark.parametrize("projection", ["up_proj", "down_proj"])
def test_non_gated_incomplete_and_duplicate_refit_fail(
    nvfp4_module, monkeypatch, projection: str
) -> None:
    M = nvfp4_module
    _fake_scaled_fp4_quant(monkeypatch, M)
    quantizer = _quantizer_with_layer_quantized(M, True, is_gated=False)
    item = (
        f"backbone.layers.1.mixer.experts.0.{projection}.weight",
        torch.ones(16, 32),
    )
    quantizer.process([item])
    with pytest.raises(RuntimeError, match="did not cover every selected"):
        quantizer.finish()
    with pytest.raises(RuntimeError, match="duplicate"):
        quantizer.process([item])


@pytest.mark.parametrize("extra_w3", [False, True])
def test_non_gated_mapping_uses_vllm_roles(nvfp4_module, extra_w3: bool) -> None:
    M = nvfp4_module

    class FakeRoutedExperts:
        moe_config = types.SimpleNamespace(is_act_and_mul=False)
        ckpt_gate_proj_name = "up_proj"
        ckpt_down_proj_name = "down_proj"
        ckpt_up_proj_name = None

        def get_expert_mapping(self):
            mapping = [
                ("experts.w13_", "experts.0.up_proj.", 0, "w1"),
                ("experts.w2_", "experts.0.down_proj.", 0, "w2"),
            ]
            if extra_w3:
                mapping.append(("experts.w13_", "experts.0.gate_proj.", 0, "w3"))
            return mapping

    if extra_w3:
        with pytest.raises(RuntimeError, match="unsupported expert shard"):
            M._build_expert_target(
                "backbone.layers.1.mixer.experts", FakeRoutedExperts()
            )
    else:
        target = M._build_expert_target(
            "backbone.layers.1.mixer.experts", FakeRoutedExperts()
        )
        assert not target.is_gated
        assert target.expected_roles == frozenset(
            {("experts.0.<projection>", "w1"), ("experts.0.<projection>", "w2")}
        )


@pytest.mark.parametrize("is_gated,alignment", [(True, 256), (False, 512)])
def test_finalize_uses_activation_specific_alignment(
    nvfp4_module, monkeypatch, is_gated: bool, alignment: int
) -> None:
    M = nvfp4_module
    layer = torch.nn.Module()
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        layer.register_parameter(
            name, torch.nn.Parameter(torch.ones(2, 16, 16), requires_grad=False)
        )
    for name in ("w13_weight_scale_2", "w13_input_scale"):
        layer.register_parameter(
            name,
            torch.nn.Parameter(
                torch.ones(2, 2 if is_gated else 1), requires_grad=False
            ),
        )
    for name in ("w2_weight_scale_2", "w2_input_scale"):
        layer.register_parameter(
            name, torch.nn.Parameter(torch.ones(2), requires_grad=False)
        )
    layer._expert_routing_tables = lambda: None
    captured = []

    def convert(**kwargs):
        captured.append(kwargs)
        assert kwargs["trtllm_hidden_alignment"] == alignment
        assert kwargs["is_act_and_mul"] == is_gated
        assert kwargs["w13_scale_2"].shape == (2,)
        return tuple(
            kwargs[key]
            for key in (
                "w13",
                "w13_scale",
                "w13_scale_2",
                "a13_scale",
                "w2",
                "w2_scale",
                "w2_scale_2",
                "a2_scale",
            )
        )

    def make_kernel(**kwargs):
        assert kwargs["per_token_activation"] is True
        return types.SimpleNamespace(
            fused_experts=types.SimpleNamespace(
                process_weights_after_loading=lambda layer: None,
                keep_constants=lambda layer: None,
            )
        )

    monkeypatch.setattr(M, "convert_to_nvfp4_moe_kernel_format", convert)
    monkeypatch.setattr(M, "make_nvfp4_moe_kernel", make_kernel)
    method = types.SimpleNamespace(
        moe=types.SimpleNamespace(is_act_and_mul=is_gated),
        nvfp4_backend=M.NvFp4MoeBackend.FLASHINFER_TRTLLM,
        experts_cls=object,
        get_fused_moe_quant_config=lambda layer: None,
    )
    M.ModelOptNvFp4PerTokenFusedMoE.process_weights_after_loading(method, layer)
    assert len(captured) == 1
    torch.testing.assert_close(layer.w13_input_scale, torch.ones(2))
    torch.testing.assert_close(layer.w2_input_scale, torch.ones(2))


def test_trace_registers_real_vllm_capturer_once(monkeypatch):
    """vLLM constructs the capturer with two named arguments during profiling."""
    from vllm.model_executor.layers.fused_moe import routed_experts_capturer as routed

    from nemo_rl.models.generation.vllm.quantization import trace_capture

    class Capturer(routed.RoutedExpertsCapturer):
        pass

    monkeypatch.setattr(routed, "RoutedExpertsCapturer", Capturer)
    monkeypatch.setenv("NRL_TRACE_LAYERS", "1")
    registered = []
    monkeypatch.setattr(
        trace_capture, "register_capturer", lambda c, cfg: registered.append((c, cfg))
    )
    cfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(model_type="qwen3_moe"),
            get_total_num_hidden_layers=lambda: 2,
            get_num_experts=lambda: 8,
            get_num_experts_per_tok=lambda: 2,
        ),
        parallel_config=types.SimpleNamespace(
            data_parallel_rank=0, tensor_parallel_size=1
        ),
    )
    trace_capture.register_vllm_plugin()
    trace_capture.register_vllm_plugin()
    capturer = Capturer(max_num_batched_tokens=4, vllm_config=cfg)
    assert capturer.device_buffer.shape == (4, 2, 2)
    assert registered == [(capturer, cfg)]
