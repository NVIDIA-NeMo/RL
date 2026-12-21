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

"""Refit helpers in nemo_rl_vllm_plugin.refit.

* ``modelopt_moe_amax_aliases`` adapts nested ModelOpt buffers to vLLM's MoE refit
  loader. Its lifecycle and installed-loader compatibility are checked here.
* the RADIO identity check and checkpoint-index prefetch decide whether a refit may
  fill omitted LayerScales.
* ``load_draft_weights_with_stable_kv_buffers`` keeps a DSpark/DFlash draft's context
  KV buffers in place across refits, and only on the vLLM it was checked on. vLLM
  0.35 refills them in place itself.
* ``finalize_radio_layerscale_loading`` fills the LayerScales a refit omitted.
"""

import json
from types import SimpleNamespace

import pytest
import torch
from nemo_rl_vllm_plugin import refit, versions


def test_draft_refit_preserves_captured_context_kv_storage(monkeypatch):
    monkeypatch.setattr(versions, "installed_vllm", lambda: "0.33.0")

    class Draft:
        def __init__(self):
            with torch.inference_mode():
                self.model = SimpleNamespace(
                    _fused_kv_weight=torch.zeros(2, 3),
                    _fused_kv_bias=None,
                    _k_norm_weights=torch.zeros(2, 3),
                )

        def load_weights(self, weights):
            self.model._fused_kv_weight = dict(weights)["kv"].clone()
            self.model._k_norm_weights = dict(weights)["norm"].clone()

    draft = Draft()
    captured_kv = draft.model._fused_kv_weight
    captured_norm = draft.model._k_norm_weights
    for refit_value in (1, 2):
        kv = torch.full_like(captured_kv, refit_value)
        norm = torch.full_like(captured_norm, refit_value + 2)
        refit.load_draft_weights_with_stable_kv_buffers(
            draft, [("kv", kv), ("norm", norm)]
        )
        assert draft.model._fused_kv_weight is captured_kv
        assert draft.model._k_norm_weights is captured_norm
        torch.testing.assert_close(captured_kv, kv)
        torch.testing.assert_close(captured_norm, norm)


def test_draft_refit_rejects_unsupported_vllm_version(monkeypatch):
    monkeypatch.setattr(versions, "installed_vllm", lambda: "0.34.0")

    def load_weights(weights):
        pytest.fail("Draft weights were loaded with an unsupported vLLM version")

    draft = SimpleNamespace(load_weights=load_weights)
    with pytest.raises(versions.UnsupportedVllmError, match=r"==0\.33\.0.*0\.34\.0"):
        refit.load_draft_weights_with_stable_kv_buffers(draft, [])


@pytest.mark.vllm
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_stable_refit_tracks_actual_vllm_producer(has_bias, quantized, require_vllm):
    require_vllm("==0.33.0")
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    attention = SimpleNamespace(
        q_size=4,
        qkv_proj=SimpleNamespace(
            weight=torch.zeros(12, 4),
            bias=torch.zeros(12) if has_bias else None,
            quant_method=object() if quantized else UnquantizedLinearMethod(),
        ),
        k_norm=torch.nn.LayerNorm(2),
    )
    backbone = SimpleNamespace(hidden_norm=torch.nn.LayerNorm(4))

    class Draft:
        model = backbone

        def load_weights(self, weights):
            value = dict(weights)["value"].item()
            attention.qkv_proj.weight.fill_(value)
            if has_bias:
                attention.qkv_proj.bias.fill_(value)
            with torch.no_grad():
                attention.k_norm.weight.fill_(value)
            DFlashQwen3Model._build_context_kv_buffers(backbone, [attention], has_bias)
            # Discover tensor outputs from the owner rather than copying names.
            self.produced = {
                name: tensor.clone()
                for name, tensor in vars(backbone).items()
                if isinstance(tensor, torch.Tensor)
            }

    draft = Draft()
    draft.load_weights([("value", torch.tensor(0))])
    captured = {
        name: tensor
        for name, tensor in vars(backbone).items()
        if isinstance(tensor, torch.Tensor)
    }
    assert captured
    for value in (1, 2):
        refit.load_draft_weights_with_stable_kv_buffers(
            draft, [("value", torch.tensor(value))]
        )
        assert draft.produced.keys() == captured.keys()
        for name, tensor in captured.items():
            actual = getattr(backbone, name)
            assert actual.data_ptr() == tensor.data_ptr(), name
            torch.testing.assert_close(actual, draft.produced[name])


@pytest.mark.vllm
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_installed_vllm_refills_draft_context_kv_buffers_in_place(
    has_bias, quantized, require_vllm
):
    """Why the draft refit change maps to None on vLLM 0.35: its own loader keeps the
    captured buffers and refills them in place."""
    require_vllm(">=0.35,<0.36")
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model

    assert versions.implementation(refit.DRAFT_STABLE_KV_BUFFERS) is None
    attention = SimpleNamespace(
        q_size=4,
        qkv_proj=SimpleNamespace(
            weight=torch.zeros(12, 4),
            bias=torch.zeros(12) if has_bias else None,
            quant_method=object() if quantized else UnquantizedLinearMethod(),
        ),
        k_norm=torch.nn.LayerNorm(2),
    )
    backbone = SimpleNamespace(hidden_norm=torch.nn.LayerNorm(4))

    def load_weights(value: int) -> dict[str, torch.Tensor]:
        attention.qkv_proj.weight.fill_(value)
        if has_bias:
            attention.qkv_proj.bias.fill_(value)
        with torch.no_grad():
            attention.k_norm.weight.fill_(value)
        DFlashQwen3Model._build_context_kv_buffers(backbone, [attention], has_bias)
        # Discover tensor outputs from the owner rather than copying names.
        return {
            name: tensor
            for name, tensor in vars(backbone).items()
            if isinstance(tensor, torch.Tensor)
        }

    # Keep the tensors alive so a freed buffer's address can't be reused.
    captured = load_weights(0)
    assert captured
    refilled = ["_k_norm_weights"]
    if not quantized:
        refilled.append("_fused_kv_weight")
        if has_bias:
            refilled.append("_fused_kv_bias")
    for value in (1, 2):
        produced = load_weights(value)
        assert produced.keys() == captured.keys()
        for name, tensor in produced.items():
            assert tensor.data_ptr() == captured[name].data_ptr(), name
        for name in refilled:
            assert produced[name] is captured[name], name
            torch.testing.assert_close(
                produced[name], torch.full_like(produced[name], value)
            )


@pytest.fixture
def modelopt_moe_model() -> torch.nn.Module:
    model = torch.nn.Module()
    model.experts = torch.nn.Module()
    for name in ("w13_input_quantizer", "w2_input_quantizer"):
        quantizer = torch.nn.Module()
        quantizer.register_buffer("_amax", torch.tensor(-1.0))
        model.experts.add_module(name, quantizer)
    model.in_proj = torch.nn.Linear(1, 1)
    model.in_proj.input_quantizer = torch.nn.Module()
    model.in_proj.input_quantizer.register_buffer("_amax", torch.tensor(-1.0))
    return model


def test_modelopt_moe_amax_aliases_preserve_buffer_identity_and_registration(
    modelopt_moe_model: torch.nn.Module,
) -> None:
    model = modelopt_moe_model
    buffers_before = list(model.named_buffers())
    parameters_before = list(model.named_parameters())
    state_before = {name: value.clone() for name, value in model.state_dict().items()}

    with refit.modelopt_moe_amax_aliases(model):
        for name in ("w13_input_quantizer", "w2_input_quantizer"):
            assert (
                getattr(model.experts, f"{name}._amax")
                is getattr(model.experts, name)._amax
            )
        assert list(model.named_buffers()) == buffers_before
        assert list(model.named_parameters()) == parameters_before
        torch.testing.assert_close(model.state_dict(), state_before)
        assert not hasattr(model.in_proj, "input_quantizer._amax")

    assert not hasattr(model.experts, "w13_input_quantizer._amax")
    assert not hasattr(model.experts, "w2_input_quantizer._amax")
    torch.testing.assert_close(model.state_dict(), state_before)


def test_modelopt_moe_amax_aliases_support_nested_and_repeated_use(
    modelopt_moe_model: torch.nn.Module,
) -> None:
    model = modelopt_moe_model
    for _ in range(2):
        with refit.modelopt_moe_amax_aliases(model):
            with refit.modelopt_moe_amax_aliases(model):
                assert getattr(model.experts, "w13_input_quantizer._amax") is (
                    model.experts.w13_input_quantizer._amax
                )
            assert hasattr(model.experts, "w13_input_quantizer._amax")
        assert not hasattr(model.experts, "w13_input_quantizer._amax")
        assert not hasattr(model.experts, "w2_input_quantizer._amax")


def test_modelopt_moe_amax_aliases_preserve_existing_attributes(
    modelopt_moe_model: torch.nn.Module,
) -> None:
    model = modelopt_moe_model
    existing = torch.tensor(123.0)
    setattr(model.experts, "w13_input_quantizer._amax", existing)
    with refit.modelopt_moe_amax_aliases(model):
        assert getattr(model.experts, "w13_input_quantizer._amax") is existing
        assert hasattr(model.experts, "w2_input_quantizer._amax")
    assert getattr(model.experts, "w13_input_quantizer._amax") is existing
    assert not hasattr(model.experts, "w2_input_quantizer._amax")


@pytest.mark.parametrize("during_setup", [False, True])
def test_modelopt_moe_amax_aliases_clean_up_on_error(
    modelopt_moe_model: torch.nn.Module,
    monkeypatch: pytest.MonkeyPatch,
    during_setup: bool,
) -> None:
    model = modelopt_moe_model

    def fail_buffer_scan(*, recurse: bool = True) -> None:
        # The first quantizer's alias must already exist when the second fails.
        assert hasattr(model.experts, "w13_input_quantizer._amax")
        raise RuntimeError("quantizer scan failed")

    if during_setup:
        monkeypatch.setattr(
            model.experts.w2_input_quantizer, "named_buffers", fail_buffer_scan
        )
    expected = "quantizer scan failed" if during_setup else "refit failed"
    with pytest.raises(RuntimeError, match=expected):
        with refit.modelopt_moe_amax_aliases(model):
            raise RuntimeError("refit failed")
    assert not hasattr(model.experts, "w13_input_quantizer._amax")
    assert not hasattr(model.experts, "w2_input_quantizer._amax")


@pytest.mark.vllm
def test_modelopt_moe_amax_aliases_satisfy_installed_vllm_loader(
    modelopt_moe_model: torch.nn.Module,
) -> None:
    # Keep the optional vLLM import inside the test selected by its marker.
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    class LoaderFixture(torch.nn.Module):
        """CPU state for the installed loader and its real expert mapping."""

        load_weights = RoutedExperts.load_weights
        get_expert_mapping = RoutedExperts.get_expert_mapping
        build_expert_params_mapping = staticmethod(
            RoutedExperts.build_expert_params_mapping
        )

        def __init__(self) -> None:
            super().__init__()
            self.layer_name = "model.layers.1.mixer.experts"
            self.moe_config = SimpleNamespace(
                hidden_dim_unpadded=1,
                num_experts=2,
                num_logical_experts=2,
                is_act_and_mul=False,
            )
            self.expert_map_manager = SimpleNamespace(num_fused_shared_experts=0)
            # vLLM >= 0.34 reads this before resolving the parameter name.
            self.shared_expert_online_loader = None
            self.ckpt_gate_proj_name = "up_proj"
            self.ckpt_down_proj_name = "down_proj"
            self.ckpt_up_proj_name = ""
            self.lora_base_layer_prefix = ""

    def load_amax(
        param: torch.Tensor, loaded_weight: torch.Tensor, **kwargs: object
    ) -> bool:
        param.copy_(torch.maximum(param, loaded_weight))
        return True

    model = modelopt_moe_model
    experts = LoaderFixture()
    for name, quantizer in model.experts.named_children():
        experts.add_module(name, quantizer)
        quantizer._amax.weight_loader = load_amax
    model.experts = experts
    weights = [
        (f"{expert}.{projection}.input_quantizer._amax", torch.tensor(value))
        for expert, projection, value in (
            (0, "up_proj", 2.0),
            (1, "up_proj", 6.0),
            (0, "down_proj", 1.0),
            (1, "down_proj", 0.25),
        )
    ]

    with pytest.raises(AttributeError, match=r"w13_input_quantizer\._amax"):
        list(experts.load_weights(weights))
    with refit.modelopt_moe_amax_aliases(model):
        loaded = list(experts.load_weights(weights))
        assert loaded == [
            "w13_input_quantizer._amax",
            "w13_input_quantizer._amax",
            "w2_input_quantizer._amax",
            "w2_input_quantizer._amax",
        ]
    torch.testing.assert_close(experts.w13_input_quantizer._amax, torch.tensor(6.0))
    torch.testing.assert_close(experts.w2_input_quantizer._amax, torch.tensor(1.0))
    assert not hasattr(experts, "w13_input_quantizer._amax")
    assert not hasattr(experts, "w2_input_quantizer._amax")


def test_radio_identity_requires_the_local_checkpoint_index(tmp_path):
    (tmp_path / "model.safetensors").touch()
    config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        hf_config=SimpleNamespace(vision_config=SimpleNamespace(model_type="")),
    )
    assert not refit._radio_has_identity_checkpoint(_IDENTITY_RADIO, config)


_IDENTITY_RADIO = SimpleNamespace(model_type="radio", layerscale_value=1.0)
_REVISION = "a" * 40  # any immutable 40-hex commit


def _write_index(path, *vision_keys):
    weight_map = {key: "model.safetensors" for key in vision_keys}
    path.write_text(json.dumps({"weight_map": weight_map}))


@pytest.mark.parametrize(
    "radio_config, ls_key, expected",
    [
        (_IDENTITY_RADIO, None, True),
        (_IDENTITY_RADIO, "vision_model.radio_model.model.blocks.0.ls1", False),
        (SimpleNamespace(model_type="radio", layerscale_value=0.5), None, False),
        (SimpleNamespace(model_type=""), None, False),
    ],
)
def test_radio_identity_uses_the_constructed_radio_config(
    tmp_path, radio_config, ls_key, expected
):
    keys = ["vision_model.radio_model.model.blocks.0.attn.qkv.weight"]
    if ls_key is not None:
        keys.append(ls_key)
    _write_index(tmp_path / "model.safetensors.index.json", *keys)
    # The published checkpoint's remote-code config: empty model_type, no layerscale_value.
    model_config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        hf_config=SimpleNamespace(vision_config=SimpleNamespace(model_type="")),
    )
    assert refit._radio_has_identity_checkpoint(radio_config, model_config) is expected


def test_radio_index_prefetch_fills_an_empty_generation_cache(tmp_path, monkeypatch):
    import huggingface_hub

    cache: dict[tuple[str, str, str], str] = {}
    source = tmp_path / "remote-index.json"
    _write_index(source, "vision_model.radio_model.model.blocks.0.attn.qkv.weight")

    def fake_download(repo_id, filename, *, revision):
        cache[(repo_id, filename, revision)] = str(source)
        return str(source)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda repo_id, filename, *, revision: cache.get((repo_id, filename, revision)),
    )
    model_config = SimpleNamespace(
        model="nvidia/radio-model",
        revision=None,
        hf_config=SimpleNamespace(
            _commit_hash=_REVISION, vision_config=SimpleNamespace(model_type="")
        ),
    )
    model = SimpleNamespace(vision_model=SimpleNamespace(config=_IDENTITY_RADIO))

    assert refit.uses_identity_radio(model)
    assert not refit._radio_has_identity_checkpoint(_IDENTITY_RADIO, model_config)
    refit.prefetch_radio_checkpoint_index(model_config)
    assert refit._radio_has_identity_checkpoint(_IDENTITY_RADIO, model_config)


@pytest.mark.parametrize("failure", ["offline", "proxy", "bug"])
def test_radio_index_prefetch_warns_only_for_unavailable_metadata(
    monkeypatch, caplog, failure
):
    import httpx
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    error = {
        "offline": LocalEntryNotFoundError("offline"),
        "proxy": httpx.ProxyError("proxy refused"),
        "bug": TypeError("bad call"),
    }[failure]

    def fake_download(repo_id, filename, *, revision):
        raise error

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    model_config = SimpleNamespace(
        model="nvidia/radio-model",
        revision=None,
        hf_config=SimpleNamespace(_commit_hash=_REVISION),
    )

    if failure == "bug":
        with pytest.raises(TypeError, match="bad call"):
            refit.prefetch_radio_checkpoint_index(model_config)
    else:
        refit.prefetch_radio_checkpoint_index(model_config)
        assert "RADIO refits that omit LayerScales will fail" in caplog.text


@pytest.mark.vllm
def test_refit_finish_fills_vllms_radio_layerscale(monkeypatch, require_vllm):
    """A refit that omits LayerScales fills vLLM's own RadioLayerScale params.

    If vLLM renames the LayerScale parameter again, the finish step skips every
    layer with no error; building the real class catches that here.
    """
    require_vllm(">=0.35,<0.36")
    from vllm.model_executor.model_loader.reload import layerwise
    from vllm.model_executor.models.radio import RadioLayerScale

    scale = RadioLayerScale(SimpleNamespace(layerscale_value=0.5, hidden_size=4))
    scale.lambda1.weight_loader = lambda param, weight: param.data.copy_(weight)
    radio = torch.nn.Module()
    radio.layer_scale1 = scale
    radio._nemo_rl_loaded_layerscale = set()
    monkeypatch.setattr(
        layerwise,
        "get_layerwise_info",
        lambda _layer: SimpleNamespace(
            kernel_tensors=[{"lambda1": torch.zeros(4)}], loaded_weights=[]
        ),
    )
    monkeypatch.setattr(refit, "_radio_has_identity_checkpoint", lambda *_: True)

    refit.finalize_radio_layerscale_loading(
        SimpleNamespace(vision_model=radio), model_config=None
    )

    torch.testing.assert_close(scale.lambda1.data, torch.ones(4))
    assert radio._nemo_rl_loaded_layerscale == {"layer_scale1.lambda1"}
