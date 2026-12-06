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

"""Guards for vLLM source patches and scoped runtime workarounds.

The two port patches ship their own suites. This module covers the other
source-sensitive compatibility patches:

* ``_patch_vllm_glm_decoder_sequence_parallel_moe`` restores the vLLM 0.24
  decoder boundary for GLM-5.1/5.2 while leaving MoE-local SP enabled.
* the ``VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`` merge replaced the old
  ``ADDITIONAL_ENV_VARS`` file patch and is what now carries
  ``RAY_ENABLE_UV_RUN_RUNTIME_ENV`` and every user ``extra_env_vars`` to the
  Ray workers. Being additive rather than clobbering is the whole point of the
  rewrite, and it is pure string handling, so it is cheap to pin.
* ``modelopt_moe_amax_aliases`` adapts nested ModelOpt buffers to vLLM's
  MoE refit loader. Its lifecycle and installed-loader compatibility are
  checked here, alongside the source patches.
* ``install_output_loop_yield`` patches AsyncLLM's output loops at runtime. Its
  yield and reader-budget behavior is checked against a stand-in client, and a
  canary fails if the pinned vLLM moves the calls it relies on.
"""

import ast
import asyncio
import gc
import inspect
import json
import logging
import os
import shutil
import sys
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo_rl.models.generation.score_centering import (
    extract_output_score_centering_samples,
    extract_score_centering_slice,
)
from nemo_rl.models.generation.vllm import patches
from nemo_rl.models.generation.vllm.packed_logprobs import PackedSelectedLogprobs
from nemo_rl.models.generation.vllm.utils import extract_generation_logprobs
from tests.unit.models.generation.vllm_patch_source_utils import (
    patch_snippets,
    write_unpatched_copy,
)

_RADIO_SOURCE = "model_executor/models/radio.py"
_RADIO_PATCH_FN = "_patch_vllm_radio_layerscale_loader"
_RADIO_MARKER = "and not ls_param.is_meta"
_GLM_DSA_SOURCE = "model_executor/models/deepseek_v2.py"
_GLM_DSA_PATCH_FN = "_patch_vllm_glm_decoder_sequence_parallel_moe"
_GLM_DSA_MARKER = 'getattr(config, "model_type", None) != "glm_moe_dsa"'
_MOE_SOURCE = "model_executor/layers/fused_moe/runner/moe_runner.py"
_MOE_PATCH_FN = "_patch_vllm_moe_routed_experts_capture"
_MOE_MARKER = "NeMo-RL patch (routed-experts capture for router replay)"
_CAPTURER_SOURCE = "model_executor/layers/fused_moe/routed_experts_capturer.py"
_CAPTURER_PATCH_FN = "_patch_vllm_routed_experts_capture_router_fallback"
_CAPTURER_MARKER = (
    "NeMo-RL patch (router fallback for monolithic routed-experts capture)"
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

    with patches.modelopt_moe_amax_aliases(model):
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
        with patches.modelopt_moe_amax_aliases(model):
            with patches.modelopt_moe_amax_aliases(model):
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
    with patches.modelopt_moe_amax_aliases(model):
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
        with patches.modelopt_moe_amax_aliases(model):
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
    with patches.modelopt_moe_amax_aliases(model):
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


@pytest.fixture
def patched_radio_source(tmp_path, monkeypatch):
    """The installed vLLM RADIO loader, unpatched then patched in tmp."""
    copied = write_unpatched_copy(_RADIO_SOURCE, _RADIO_PATCH_FN, tmp_path / "radio.py")
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(copied))
    patches._patch_vllm_radio_layerscale_loader(logging.getLogger(__name__))
    return copied


@pytest.fixture
def patched_glm_dsa_source(tmp_path, monkeypatch):
    """The installed GLM/DeepSeek model source, unpatched then patched in tmp."""
    copied = write_unpatched_copy(
        _GLM_DSA_SOURCE, _GLM_DSA_PATCH_FN, tmp_path / "deepseek_v2.py"
    )
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(copied))
    patches._patch_vllm_glm_decoder_sequence_parallel_moe(logging.getLogger(__name__))
    return copied


@pytest.fixture
def patched_moe_source(tmp_path, monkeypatch):
    """The installed monolithic MoE runner, unpatched then patched in tmp."""
    copied = write_unpatched_copy(
        _MOE_SOURCE, _MOE_PATCH_FN, tmp_path / "moe_runner.py"
    )
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(copied))
    assert patches._patch_vllm_moe_routed_experts_capture(
        logging.getLogger(__name__), required=True
    )
    return copied


@pytest.mark.vllm
def test_radio_layerscale_patch_anchor_still_matches_installed_vllm(
    patched_radio_source,
):
    """Pin the RADIO loader shape used by the source patch."""
    content = patched_radio_source.read_text()
    assert _RADIO_MARKER in content
    assert "Skip layer-scale entries that vLLM doesn't use" not in content
    ast.parse(content)


@pytest.mark.vllm
def test_radio_layerscale_patch_loads_explicit_and_initializes_folded_weights(
    patched_radio_source,
):
    content = patched_radio_source.read_text()
    assert 'vllm_key = f"model.encoder.layers.{layer_idx}.{suffix}"' in content
    assert 'ls_name.endswith((".ls1", ".ls2"))' in content
    assert "and not ls_param.is_meta" in content
    assert "loaded_params.add(ls_name)" in content


@pytest.mark.vllm
def test_radio_layerscale_patch_keeps_values_loaded_by_earlier_refit_batches(
    patched_radio_source,
):
    """Refit calls load_weights once per batch; a later batch must not reset LayerScale."""
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    tree = ast.parse(patched_radio_source.read_text())
    radio_model = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "RadioModel"
    )
    load_weights = next(
        node
        for node in radio_model.body
        if isinstance(node, ast.FunctionDef) and node.name == "load_weights"
    )
    namespace = {"default_weight_loader": default_weight_loader, "torch": torch}
    exec(
        compile(ast.Module(body=[load_weights], type_ignores=[]), "<radio>", "exec"),
        namespace,
    )

    class _Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ls1 = torch.nn.Parameter(torch.full((4,), float("nan")))
            self.ls2 = torch.nn.Parameter(torch.full((4,), float("nan")))

    class _Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Layer()])

    class _Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = _Encoder()

    class _Radio(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(initializer_factor=1.0)
            self.model = _Inner()

    model = _Radio()
    layer = model.model.encoder.layers[0]
    with torch.no_grad():
        namespace["load_weights"](
            model, [("radio_model.model.blocks.0.ls1", torch.full((4,), 0.1))]
        )
        assert torch.allclose(layer.ls1, torch.full((4,), 0.1))
        assert torch.allclose(layer.ls2, torch.ones(4))

        # A later batch carrying no vision weights (e.g. LLM-only) must not
        # reset the explicitly loaded ls1 back to initializer_factor.
        namespace["load_weights"](model, [])
    assert torch.allclose(layer.ls1, torch.full((4,), 0.1))
    assert torch.allclose(layer.ls2, torch.ones(4))


@pytest.mark.vllm
def test_radio_layerscale_patch_is_idempotent(patched_radio_source, monkeypatch):
    before = patched_radio_source.read_text()
    monkeypatch.setattr(
        patches, "_get_vllm_file", lambda _relative: str(patched_radio_source)
    )

    patches._patch_vllm_radio_layerscale_loader(logging.getLogger(__name__))

    assert patched_radio_source.read_text() == before


def test_radio_identity_requires_the_local_checkpoint_index(tmp_path):
    (tmp_path / "model.safetensors").touch()
    config = SimpleNamespace(
        model=str(tmp_path),
        revision=None,
        hf_config=SimpleNamespace(vision_config=SimpleNamespace(model_type="")),
    )
    assert not patches._radio_has_identity_checkpoint(_IDENTITY_RADIO, config)


_IDENTITY_RADIO = SimpleNamespace(model_type="radio", initializer_factor=1.0)
_REVISION = "a" * 40  # any immutable 40-hex commit


def _write_index(path, *vision_keys):
    weight_map = {key: "model.safetensors" for key in vision_keys}
    path.write_text(json.dumps({"weight_map": weight_map}))


@pytest.mark.parametrize(
    "radio_config, ls_key, expected",
    [
        (_IDENTITY_RADIO, None, True),
        (_IDENTITY_RADIO, "vision_model.radio_model.model.blocks.0.ls1", False),
        (SimpleNamespace(model_type="radio", initializer_factor=0.5), None, False),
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
    assert (
        patches._radio_has_identity_checkpoint(radio_config, model_config) is expected
    )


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

    assert patches.uses_identity_radio(model)
    assert not patches._radio_has_identity_checkpoint(_IDENTITY_RADIO, model_config)
    patches.prefetch_radio_checkpoint_index(model_config)
    assert patches._radio_has_identity_checkpoint(_IDENTITY_RADIO, model_config)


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
            patches.prefetch_radio_checkpoint_index(model_config)
    else:
        patches.prefetch_radio_checkpoint_index(model_config)
        assert "RADIO refits that omit LayerScales will fail" in caplog.text


@pytest.mark.vllm
def test_vision_loader_patches_upgrade_existing_outputs(
    patched_radio_source, tmp_path, monkeypatch
):
    import vllm

    previous, current = patch_snippets(_RADIO_PATCH_FN, "previous_snippet")
    patched_radio_source.write_text(
        patched_radio_source.read_text().replace(current, previous, 1)
    )
    patches._patch_vllm_radio_layerscale_loader(logging.getLogger(__name__))
    assert current in patched_radio_source.read_text()

    model_file = tmp_path / "nano_nemotron_vl.py"
    source = Path(vllm.__file__).parent / "model_executor/models/nano_nemotron_vl.py"
    model_file.write_text(source.read_text())
    monkeypatch.setattr(patches, "_get_vllm_file", lambda relative: str(model_file))
    patches._patch_vllm_radio_final_layernorm(logging.getLogger(__name__))
    previous, current = patch_snippets(
        "_patch_vllm_radio_final_layernorm", "previous_loader", "hook_loader"
    )
    model_file.write_text(model_file.read_text().replace(current, previous, 1))
    patches._patch_vllm_radio_final_layernorm(logging.getLogger(__name__))
    patches._patch_vllm_nano_vl_projector_loader(logging.getLogger(__name__))
    final = model_file.read_text()
    patches._patch_vllm_radio_final_layernorm(logging.getLogger(__name__))
    patches._patch_vllm_nano_vl_projector_loader(logging.getLogger(__name__))
    assert model_file.read_text() == final


def test_radio_layerscale_patch_raises_on_unknown_source(monkeypatch, tmp_path):
    radio_source = tmp_path / "radio.py"
    radio_source.write_text("class RadioModel:\n    pass\n")
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(radio_source))

    with pytest.raises(RuntimeError, match="load_weights tail anchor was not found"):
        patches._patch_vllm_radio_layerscale_loader(logging.getLogger(__name__))

    assert radio_source.read_text() == "class RadioModel:\n    pass\n"


@pytest.mark.vllm
def test_glm_decoder_sp_moe_patch_anchor_still_matches_installed_vllm(
    patched_glm_dsa_source,
):
    """Pin the vLLM 0.25.1 decoder-level SP-MoE source shape."""
    content = patched_glm_dsa_source.read_text()
    assert _GLM_DSA_MARKER in content
    ast.parse(content)


@pytest.mark.vllm
def test_moe_routed_experts_patch_anchor_still_matches_installed_vllm(
    patched_moe_source,
):
    content = patched_moe_source.read_text()
    assert _MOE_MARKER in content
    assert "self.router.select_experts(" in content
    assert 'getattr(self.router, "capture_fn", None)' in content
    ast.parse(content)


@pytest.mark.vllm
@pytest.mark.parametrize(
    "relative_source", ["compilation/decorators.py", "compilation/backends.py"]
)
def test_compile_cache_per_device_patch_anchor_still_matches_installed_vllm(
    tmp_path, monkeypatch, relative_source
):
    """If vLLM renames its per-rank cache folders, the patch must fail here, not in a job."""
    copied = write_unpatched_copy(
        relative_source, "_patch_vllm_compile_cache_per_device", tmp_path / "src.py"
    )
    # The patch visits both files; the second visit sees the copy already patched.
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(copied))
    patches._patch_vllm_compile_cache_per_device(logging.getLogger(__name__))
    content = copied.read_text()
    assert "_dev{torch.cuda.current_device()}" in content
    ast.parse(content)


def test_compile_cache_per_device_patch_edits_each_file_once(tmp_path, monkeypatch):
    # One stand-in per vLLM file, so dropping either path from the patch fails here.
    source = '"""vLLM stand-in."""\nimport torch\n\nfolder = f"rank_{rank}_{dp_rank}"\n'
    files = {}

    def stand_in(relative):
        if relative not in files:
            files[relative] = tmp_path / relative.replace("/", "_")
            files[relative].write_text(source)
        return str(files[relative])

    monkeypatch.setattr(patches, "_get_vllm_file", stand_in)
    patches._patch_vllm_compile_cache_per_device(logging.getLogger(__name__))
    assert sorted(files) == ["compilation/backends.py", "compilation/decorators.py"]
    patched = {rel: path.read_text() for rel, path in files.items()}
    for content in patched.values():
        assert 'f"rank_{rank}_{dp_rank}_dev{torch.cuda.current_device()}"' in content

    patches._patch_vllm_compile_cache_per_device(logging.getLogger(__name__))
    assert {rel: path.read_text() for rel, path in files.items()} == patched


@pytest.mark.parametrize(
    "source",
    [
        # vLLM renamed the folder
        '"""x"""\nimport torch\n\nfolder = f"rank_{rank}"\n',
        # no module-level torch import for the new f-string to use
        'folder = f"rank_{rank}_{dp_rank}"\n',
        # two matches: the patch cannot tell which one names the folder
        '"""x"""\nimport torch\n\na = f"rank_{rank}_{dp_rank}"\nb = f"rank_{rank}_{dp_rank}"\n',
    ],
)
def test_compile_cache_per_device_patch_fails_closed_when_vllm_changed(
    monkeypatch, tmp_path, source
):
    path = tmp_path / "decorators.py"
    path.write_text(source)
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(path))
    with pytest.raises(
        RuntimeError, match="per-device cache folder patch does not match"
    ):
        patches._patch_vllm_compile_cache_per_device(logging.getLogger(__name__))
    assert path.read_text() == source


@pytest.mark.vllm
def test_glm_decoder_sp_moe_patch_is_idempotent(patched_glm_dsa_source, monkeypatch):
    before = patched_glm_dsa_source.read_text()
    monkeypatch.setattr(
        patches, "_get_vllm_file", lambda _relative: str(patched_glm_dsa_source)
    )

    patches._patch_vllm_glm_decoder_sequence_parallel_moe(logging.getLogger(__name__))

    assert patched_glm_dsa_source.read_text() == before


def test_glm_decoder_sp_moe_patch_warns_on_unknown_source(
    monkeypatch, tmp_path, caplog
):
    model_source = tmp_path / "deepseek_v2.py"
    model_source.write_text("class DeepseekV2DecoderLayer:\n    pass\n")
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(model_source))

    with caplog.at_level(logging.WARNING):
        patches._patch_vllm_glm_decoder_sequence_parallel_moe(
            logging.getLogger(__name__)
        )

    assert model_source.read_text() == "class DeepseekV2DecoderLayer:\n    pass\n"
    assert "vLLM 0.25.1 source shape was not found" in caplog.text


@pytest.mark.vllm
def test_moe_routed_experts_patch_is_idempotent(patched_moe_source, monkeypatch):
    before = patched_moe_source.read_text()
    monkeypatch.setattr(
        patches, "_get_vllm_file", lambda _relative: str(patched_moe_source)
    )

    assert patches._patch_vllm_moe_routed_experts_capture(
        logging.getLogger(__name__), required=True
    )
    assert patched_moe_source.read_text() == before


def test_moe_routed_experts_patch_fails_closed_when_required(monkeypatch, tmp_path):
    moe_source = tmp_path / "moe_runner.py"
    moe_source.write_text("class MoERunner:\n    pass\n")
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(moe_source))

    with pytest.raises(RuntimeError, match="expected code snippet not found"):
        patches._patch_vllm_moe_routed_experts_capture(
            logging.getLogger(__name__), required=True
        )


@pytest.fixture
def patched_capturer_source(tmp_path, monkeypatch):
    """The installed routed-experts binder, unpatched then patched in tmp."""
    copied = write_unpatched_copy(
        _CAPTURER_SOURCE, _CAPTURER_PATCH_FN, tmp_path / "routed_experts_capturer.py"
    )
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(copied))
    assert patches._patch_vllm_routed_experts_capture_router_fallback(
        logging.getLogger(__name__), required=True
    )
    return copied


@pytest.mark.vllm
def test_capture_router_fallback_patch_anchor_still_matches_installed_vllm(
    patched_capturer_source,
):
    content = patched_capturer_source.read_text()
    assert _CAPTURER_MARKER in content
    # The patched monolithic block runs from the marker to the original raise.
    monolithic_branch = content.split(_CAPTURER_MARKER, 1)[1]
    monolithic_branch = monolithic_branch.split("not supported with monolithic", 1)[0]
    # In-kernel capture still wins when the kernel supports it ...
    assert "routing_sink = RoutedExpertsSink(" in monolithic_branch
    # ... and a kernel without it now falls back to the router instead of raising.
    assert "module.router.set_capture_fn(capture_fn)" in monolithic_branch
    assert monolithic_branch.index("RoutedExpertsSink(") < monolithic_branch.index(
        "module.router.set_capture_fn"
    )
    ast.parse(content)


@pytest.mark.vllm
def test_every_vllm_source_patch_applies_to_installed_vllm(
    monkeypatch, tmp_path, caplog
):
    """Run the worker's patch entry point on copies of the installed vLLM files.

    Most source patches only log a warning when their anchor is gone, so a vLLM
    bump can drop one without failing anything until a GPU job hits it. This
    turns every such warning into a test failure, with the optional
    routed-experts capture patches required, so a new vLLM pin is checked
    against every patch at once.
    """
    installed = patches._get_vllm_file
    copies: dict[str, str] = {}

    def copy_of_installed(relative_path: str) -> str:
        # Patch a copy, so the test never edits site-packages.
        if relative_path not in copies:
            copy = tmp_path / "vllm" / relative_path
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(installed(relative_path), copy)
            copies[relative_path] = str(copy)
        return copies[relative_path]

    monkeypatch.setattr(patches, "_get_vllm_file", copy_of_installed)
    # _apply_vllm_patches extends this env var; setenv restores it afterwards.
    monkeypatch.setenv(
        "VLLM_RAY_EXTRA_ENV_VARS_TO_COPY",
        os.environ.get("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", ""),
    )
    patch_logger = logging.getLogger("vllm_patch")
    patch_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger="vllm_patch"):
            patches._apply_vllm_patches(require_moe_routed_experts_capture=True)
    finally:
        patch_logger.removeHandler(caplog.handler)

    misses = sorted(
        {
            record.getMessage()
            for record in caplog.records
            if record.name == "vllm_patch" and record.levelno >= logging.WARNING
        }
    )
    assert not misses, "vLLM source patches did not apply:\n" + "\n".join(misses)
    assert copies, "no vLLM file was patched"
    for path in copies.values():
        with open(path) as f:
            ast.parse(f.read(), filename=path)


@pytest.mark.vllm
def test_capture_router_fallback_patch_is_idempotent(
    patched_capturer_source, monkeypatch
):
    before = patched_capturer_source.read_text()
    monkeypatch.setattr(
        patches, "_get_vllm_file", lambda _relative: str(patched_capturer_source)
    )

    assert patches._patch_vllm_routed_experts_capture_router_fallback(
        logging.getLogger(__name__), required=True
    )
    assert patched_capturer_source.read_text() == before


def test_capture_router_fallback_patch_fails_closed_when_required(
    monkeypatch, tmp_path
):
    source = tmp_path / "routed_experts_capturer.py"
    source.write_text("def bind_routed_experts_capturer(model, capturer):\n    pass\n")
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(source))

    with pytest.raises(RuntimeError, match="expected code snippet not found"):
        patches._patch_vllm_routed_experts_capture_router_fallback(
            logging.getLogger(__name__), required=True
        )
    assert source.read_text().startswith("def bind_routed_experts_capturer")


def test_capture_router_fallback_patch_binds_router_for_unsupported_kernel(
    monkeypatch, tmp_path
):
    """Execute the patched binder body against stand-ins for both kernel kinds."""

    old_snippet, _new_snippet = patch_snippets(_CAPTURER_PATCH_FN)
    source = tmp_path / "routed_experts_capturer.py"
    source.write_text(
        "def bind(module, quant_method, fused_experts, capture_fn, "
        "FusedMoEExpertsMonolithic, BaseRouter):\n"
        "    num_bound = 0\n"
        "    if True:\n"
        "        if quant_method.is_monolithic:\n"
        + old_snippet
        + "        return num_bound\n"
    )
    monkeypatch.setattr(patches, "_get_vllm_file", lambda _relative: str(source))
    assert patches._patch_vllm_routed_experts_capture_router_fallback(
        logging.getLogger(__name__), required=True
    )
    namespace: dict = {}
    exec(compile(source.read_text(), str(source), "exec"), namespace)

    class Monolithic:
        moe_config = object()

        def __init__(self, supports):
            self.supports = supports

        def supports_routing_replay_capture(self):
            return self.supports

    class Sink:
        def __init__(self, moe_config, fn):
            self.moe_config = moe_config
            self.capture_fn = fn

    namespace["RoutedExpertsSink"] = Sink

    class Router:
        def __init__(self):
            self.bound = None

        def set_capture_fn(self, fn):
            self.bound = fn

    capture_fn = object()
    quant_method = SimpleNamespace(is_monolithic=True)

    def new_module(router):
        return SimpleNamespace(
            router=router, routed_experts=SimpleNamespace(routing_sink=None)
        )

    kernel, router = Monolithic(True), Router()
    module = new_module(router)
    assert (
        namespace["bind"](module, quant_method, kernel, capture_fn, Monolithic, Router)
        == 1
    )
    sink = module.routed_experts.routing_sink
    assert sink.capture_fn is capture_fn and sink.moe_config is kernel.moe_config
    assert router.bound is None

    kernel, router = Monolithic(False), Router()
    module = new_module(router)
    assert (
        namespace["bind"](module, quant_method, kernel, capture_fn, Monolithic, Router)
        == 1
    )
    assert module.routed_experts.routing_sink is None and router.bound is capture_fn

    kernel = Monolithic(False)
    module = new_module(object())
    with pytest.raises(ValueError, match="not supported with monolithic"):
        namespace["bind"](module, quant_method, kernel, capture_fn, Monolithic, Router)


def _install_fake_vllm_modules(monkeypatch):
    vllm_module = types.ModuleType("vllm")
    logger_module = types.ModuleType("vllm.logger")
    logger_module.init_logger = lambda name: logging.getLogger(name)
    vllm_module.logger = logger_module
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)
    monkeypatch.setitem(sys.modules, "vllm.logger", logger_module)


def _stub_vllm_patches(monkeypatch, captured_extra_env_vars):
    monkeypatch.setattr(
        patches,
        "_forward_env_vars_to_ray_workers",
        lambda extra: captured_extra_env_vars.append(extra),
    )
    for patch_name in (
        "_patch_vllm_llama_eagle3_own_lm_head",
        "_patch_vllm_ray_executor_v2_tcpstore_port",
        "_patch_vllm_shm_broadcast_bind_retry",
        "_patch_vllm_radio_layerscale_loader",
        "_patch_vllm_radio_native_loader",
        "_patch_vllm_radio_final_layernorm",
        "_patch_vllm_nano_vl_projector_loader",
        "_patch_vllm_glm_decoder_sequence_parallel_moe",
    ):
        monkeypatch.setattr(patches, patch_name, lambda _logger: None)
    monkeypatch.setattr(
        patches,
        "_patch_vllm_moe_routed_experts_capture",
        lambda _logger, *, required=False: True,
    )
    monkeypatch.setattr(
        patches,
        "_patch_vllm_routed_experts_capture_router_fallback",
        lambda _logger, *, required=False: True,
    )


@pytest.mark.parametrize("require_capture", [False, True])
def test_apply_vllm_patches_threads_routed_experts_capture_requirement(
    monkeypatch, require_capture: bool
):
    _install_fake_vllm_modules(monkeypatch)
    captured_extra_env_vars = []
    capture_requirements = []
    _stub_vllm_patches(monkeypatch, captured_extra_env_vars)
    monkeypatch.setattr(
        patches,
        "_patch_vllm_moe_routed_experts_capture",
        lambda _logger, *, required: capture_requirements.append(required) or True,
    )
    fallback_requirements = []
    monkeypatch.setattr(
        patches,
        "_patch_vllm_routed_experts_capture_router_fallback",
        lambda _logger, *, required: fallback_requirements.append(required) or True,
    )

    patches._apply_vllm_patches(
        extra_env_vars=["USER_VAR"],
        require_moe_routed_experts_capture=require_capture,
    )

    assert capture_requirements == [require_capture]
    # The router fallback is required exactly when the capture patch is.
    assert fallback_requirements == [require_capture]
    assert captured_extra_env_vars == [["USER_VAR"]]


@pytest.mark.parametrize("require_capture", [False, True])
def test_vllm_worker_threads_routed_experts_capture_into_source_patches(
    monkeypatch,
    require_capture: bool,
):
    from nemo_rl.models.generation.vllm import vllm_worker

    patch_calls = []
    monkeypatch.setattr(
        vllm_worker,
        "_apply_vllm_patches",
        lambda *, extra_env_vars, require_moe_routed_experts_capture: (
            patch_calls.append(
                {
                    "extra_env_vars": extra_env_vars,
                    "require_moe_routed_experts_capture": require_moe_routed_experts_capture,
                }
            )
        ),
    )

    vllm_worker.BaseVllmGenerationWorker(
        {
            "model_name": "model",
            "vllm_kwargs": {"enable_return_routed_experts": require_capture},
            "vllm_cfg": {
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "expert_parallel_size": 1,
                "gpu_memory_utilization": 0.6,
                "precision": "bfloat16",
                "env_vars": {"USER_VAR": "value"},
            },
        },
        extra_env_vars=["EXPLICIT_VAR"],
    )

    assert patch_calls == [
        {
            "extra_env_vars": ["EXPLICIT_VAR"],
            "require_moe_routed_experts_capture": require_capture,
        }
    ]


@pytest.mark.parametrize(
    "existing,extra,expected",
    [
        (None, None, "RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        ("", ["MY_VAR"], "MY_VAR,RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        # A value the caller already set must survive, not be clobbered.
        ("PRESET", ["MY_VAR"], "MY_VAR,PRESET,RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        # Duplicates collapse and surrounding whitespace is stripped.
        (
            " PRESET , MY_VAR ",
            ["MY_VAR"],
            "MY_VAR,PRESET,RAY_ENABLE_UV_RUN_RUNTIME_ENV",
        ),
    ],
)
def test_ray_extra_env_vars_merge_is_additive(monkeypatch, existing, extra, expected):
    """vLLM 0.25 replaced the ADDITIONAL_ENV_VARS source patch with this hook.

    It must add to whatever the caller already set rather than overwrite it --
    otherwise user ``extra_env_vars`` silently stop reaching the Ray workers.
    """
    if existing is None:
        monkeypatch.delenv("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", raising=False)
    else:
        monkeypatch.setenv("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", existing)

    patches._forward_env_vars_to_ray_workers(extra)

    assert os.environ["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] == expected


# install_output_loop_yield


class _FakeAsyncMPClient:
    async def get_output_async(self):
        return "outputs"


class _FakeSocket:
    """Mimics zmq.asyncio's recv_multipart: returns a future, done if a message waits."""

    def __init__(self):
        self.message_waiting = True
        self.calls = 0

    def recv_multipart(self, *args, **kwargs):
        self.calls += 1
        future = asyncio.get_running_loop().create_future()
        if self.message_waiting:
            future.set_result(["frame"])
        else:
            asyncio.get_running_loop().call_soon(future.set_result, ["frame"])
        return future


@pytest.fixture
def fake_core_client(monkeypatch):
    """Stand-in for vllm.v1.engine.core_client with a fresh AsyncMPClient class."""
    client_cls = type("AsyncMPClient", (_FakeAsyncMPClient,), {})
    module = types.ModuleType("vllm.v1.engine.core_client")
    module.AsyncMPClient = client_cls
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.core_client", module)
    return client_cls


def _fake_llm():
    socket = _FakeSocket()
    llm = SimpleNamespace(
        engine_core=SimpleNamespace(resources=SimpleNamespace(output_socket=socket))
    )
    return llm, socket


def _count_sleeps(monkeypatch):
    sleeps = []
    real_sleep = patches.asyncio.sleep

    async def counting_sleep(delay):
        sleeps.append(delay)
        await real_sleep(delay)

    monkeypatch.setattr(patches.asyncio, "sleep", counting_sleep)
    return sleeps


@pytest.mark.asyncio
async def test_output_handler_yields_once_per_step(fake_core_client, monkeypatch):
    llm, _ = _fake_llm()
    patches.install_output_loop_yield(llm, reader_budget_s=0.02)
    sleeps = _count_sleeps(monkeypatch)

    assert await fake_core_client().get_output_async() == "outputs"
    assert sleeps == [0]


def test_class_patch_is_installed_once(fake_core_client):
    patches.install_output_loop_yield(_fake_llm()[0], reader_budget_s=0.02)
    patched = fake_core_client.get_output_async
    patches.install_output_loop_yield(_fake_llm()[0], reader_budget_s=0.02)

    assert fake_core_client.get_output_async is patched


@pytest.mark.asyncio
async def test_reader_yields_only_after_budget(fake_core_client, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(patches.time, "monotonic", lambda: now[0])
    llm, socket = _fake_llm()
    patches.install_output_loop_yield(llm, reader_budget_s=0.02)
    sleeps = _count_sleeps(monkeypatch)
    recv = llm.engine_core.resources.output_socket.recv_multipart

    # Messages already waiting: each receive returns a done future.
    now[0] += 0.01
    assert await recv() == ["frame"]
    assert sleeps == []  # 10 ms of continuous work, within the 20 ms budget

    now[0] += 0.015
    await recv()
    assert sleeps == [0]  # 25 ms since the budget started: yield and restart it

    now[0] += 0.01
    await recv()
    assert sleeps == [0]
    assert socket.calls == 3


@pytest.mark.asyncio
async def test_reader_budget_restarts_after_a_real_wait(fake_core_client, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(patches.time, "monotonic", lambda: now[0])
    llm, socket = _fake_llm()
    patches.install_output_loop_yield(llm, reader_budget_s=0.02)
    sleeps = _count_sleeps(monkeypatch)
    recv = llm.engine_core.resources.output_socket.recv_multipart

    # The socket is empty: the receive's future is pending, so the loop gets its turn.
    socket.message_waiting = False
    now[0] += 0.05
    assert await recv() == ["frame"]
    assert sleeps == []

    # The budget restarted when that message arrived, not when the reader started.
    socket.message_waiting = True
    now[0] += 0.01
    await recv()
    assert sleeps == []


def test_missing_vllm_internals_fail_loudly(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.engine.core_client",
        types.ModuleType("vllm.v1.engine.core_client"),
    )
    with pytest.raises(RuntimeError, match="output_loop_yield_budget_ms"):
        patches.install_output_loop_yield(_fake_llm()[0], reader_budget_s=0.02)


def test_missing_output_socket_fails_loudly(fake_core_client):
    with pytest.raises(RuntimeError, match="output_loop_yield_budget_ms"):
        patches.install_output_loop_yield(SimpleNamespace(), reader_budget_s=0.02)


def test_non_positive_budget_is_rejected(fake_core_client):
    with pytest.raises(ValueError, match="positive"):
        patches.install_output_loop_yield(_fake_llm()[0], reader_budget_s=0)


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_pinned_vllm_output_loops_match_the_patch() -> None:
    """Fail if the pinned vLLM moves the output-loop calls this patch relies on."""
    core_client = pytest.importorskip("vllm.v1.engine.core_client")
    async_llm = pytest.importorskip("vllm.v1.engine.async_llm")
    zmq = pytest.importorskip("zmq")
    zmq_asyncio = pytest.importorskip("zmq.asyncio")

    # output_handler awaits get_output_async once per engine step.
    assert inspect.iscoroutinefunction(core_client.AsyncMPClient.get_output_async)
    output_handler = inspect.getsource(async_llm.AsyncLLM._run_output_handler)
    assert "engine_core.get_output_async()" in output_handler, (
        "vLLM's output_handler no longer awaits get_output_async; "
        "the output_handler yield is dead"
    )

    # The socket reader looks recv_multipart up on the client's output socket on
    # every message, so the per-instance override takes effect.
    reader = inspect.getsource(core_client.AsyncMPClient._ensure_output_queue_task)
    assert "resources.output_socket" in reader
    assert "await output_socket.recv_multipart(" in reader, (
        "vLLM's output-socket reader no longer awaits output_socket.recv_multipart; "
        "the reader budget is dead"
    )

    # The reader budget tells a waited receive from a waiting message by future.done().
    context = zmq_asyncio.Context()
    socket = context.socket(zmq.PULL)
    try:
        future = socket.recv_multipart(copy=False)
        assert asyncio.isfuture(future)
        assert not future.done()
        future.cancel()
    finally:
        socket.close(linger=0)
        context.term()


@dataclass
class _PackedLogprob:
    logprob: float
    rank: int
    decoded_token: str | None


def _installed_vllm(monkeypatch: pytest.MonkeyPatch, version: str = "0.33.0") -> None:
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.patches.importlib.metadata.version",
        lambda name: version,
    )


@pytest.mark.parametrize(
    "eligible",
    ["yes", "topk", "uncaptured", "not_flat", "all_vocab", "prompt", "stream"],
)
def test_hook_only_changes_eligible_requests(
    monkeypatch: pytest.MonkeyPatch, eligible: str
) -> None:
    class FlatLogprobs(list):
        pass

    logprob_module = types.ModuleType("vllm.logprobs")
    logprob_module.FlatLogprobs = FlatLogprobs
    logprob_module.Logprob = _PackedLogprob
    params = types.ModuleType("vllm.sampling_params")
    params.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final")
    monkeypatch.setitem(sys.modules, "vllm.logprobs", logprob_module)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", params)
    _installed_vllm(monkeypatch)

    class Processor:
        def __init__(self) -> None:
            self.logprobs = [] if eligible == "not_flat" else FlatLogprobs()
            self.num_logprobs = {"topk": 1, "all_vocab": -1}.get(eligible, 0)
            self.num_prompt_logprobs = 1 if eligible == "prompt" else None
            self.cumulative_logprob = 0.0

        def _update_sample_logprobs(self, lists: object) -> None:
            raise AssertionError("Original updater must remain unused in this test")

    lp = Processor()
    original_update = lp._update_sample_logprobs
    state = SimpleNamespace(
        logprobs_processor=lp, output_kind="stream" if eligible == "stream" else "final"
    )
    marker = object()
    processor = SimpleNamespace(
        request_states={"call": state}, add_request=lambda request: marker
    )
    original_add = processor.add_request
    hook = patches.PackedCaptureLogprobs(
        processor,
        lambda: eligible != "uncaptured",
        history_factory=PackedSelectedLogprobs,
    )
    assert processor.add_request(SimpleNamespace(request_id="call")) is marker
    enabled = eligible in ("yes", "topk")
    assert isinstance(lp.logprobs, PackedSelectedLogprobs) is enabled
    assert (lp._update_sample_logprobs != original_update) is enabled
    if enabled:
        # Padded to the step's widest top-k; the sampled token is also the top-1.
        lp._update_sample_logprobs(
            (
                np.array([[7, 7, 4]]),
                np.array([[-0.125, -0.125, -2.0]]),
                np.array([2]),
                None,
            )
        )
        assert lp.logprobs.width == lp.num_logprobs + 1
        assert lp.logprobs.selected_values([7], start=0, stop=1, floor=-1000.0) == [
            -0.125
        ]
        assert lp.cumulative_logprob == -0.125
        # Native vLLM keeps the sampled token's key and the top-k entry's rank.
        rank = 1 if eligible == "topk" else 2
        assert list(lp.logprobs) == [{7: _PackedLogprob(-0.125, rank, None)}]
    hook.close()
    assert processor.add_request is original_add
    reference = weakref.ref(lp)
    del state, lp, original_update
    processor.request_states.clear()
    gc.collect()
    assert reference() is None


@pytest.mark.vllm
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
# A width of 3 is a step shared with a top-2 request: vLLM pads every row to it.
@pytest.mark.parametrize("width", [1, 3])
def test_packed_capture_matches_installed_vllm_selected_logprobs(
    dtype: object, width: int
) -> None:
    from vllm.logprobs import FlatLogprobs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.logprobs import LogprobsProcessor

    def new_processor() -> LogprobsProcessor:
        return LogprobsProcessor(
            tokenizer=None,
            logprobs=FlatLogprobs(),
            prompt_logprobs=None,
            cumulative_logprob=0.0,
            num_logprobs=0,
            num_prompt_logprobs=None,
        )

    native = new_processor()
    packed = new_processor()
    processor = SimpleNamespace(
        request_states={
            "call": SimpleNamespace(
                logprobs_processor=packed, output_kind=RequestOutputKind.FINAL_ONLY
            )
        },
        add_request=lambda request: None,
    )
    hook = patches.PackedCaptureLogprobs(
        processor, lambda: True, history_factory=PackedSelectedLogprobs
    )
    try:
        processor.add_request(SimpleNamespace(request_id="call"))
        assert isinstance(packed.logprobs, PackedSelectedLogprobs)
        for count in (1, 16, 0, 257):
            arrays = (
                np.arange(count * width, dtype=np.int64).reshape(count, width),
                np.linspace(-100.0, -0.001, count * width, dtype=dtype).reshape(
                    count, width
                ),
                np.arange(count, dtype=np.int64) + 1,
                None,
            )
            native._update_sample_logprobs(arrays)
            packed._update_sample_logprobs(arrays)
            assert packed.cumulative_logprob == native.cumulative_logprob
            assert list(packed.logprobs) == list(native.logprobs)
    finally:
        hook.close()


@pytest.mark.vllm
# A padding of 2 is a step shared with a request asking for 2 more candidates.
@pytest.mark.parametrize("padding", [0, 2])
def test_packed_topk_capture_matches_installed_vllm(padding: int) -> None:
    from vllm.logprobs import FlatLogprobs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.logprobs import LogprobsProcessor

    top_k = 3

    def new_processor() -> LogprobsProcessor:
        return LogprobsProcessor(
            tokenizer=None,
            logprobs=FlatLogprobs(),
            prompt_logprobs=None,
            cumulative_logprob=0.0,
            num_logprobs=top_k,
            num_prompt_logprobs=None,
        )

    native = new_processor()
    packed = new_processor()
    processor = SimpleNamespace(
        request_states={
            "call": SimpleNamespace(
                logprobs_processor=packed, output_kind=RequestOutputKind.FINAL_ONLY
            )
        },
        add_request=lambda request: None,
    )
    hook = patches.PackedCaptureLogprobs(
        processor, lambda: True, history_factory=PackedSelectedLogprobs
    )
    rng = np.random.default_rng(0)
    width = top_k + 1 + padding
    tokens: list[int] = []
    try:
        processor.add_request(SimpleNamespace(request_id="call"))
        for count in (1, 5, 0, 9):
            # Distinct candidates by falling logprob. Every other sampled token
            # is the top-1 candidate, which vLLM then reports twice.
            head_ids = np.array(
                [rng.choice(1000, size=width - 1, replace=False) for _ in range(count)],
                dtype=np.int64,
            ).reshape(count, width - 1)
            head_values = -np.sort(rng.uniform(1.5, 6.0, (count, width - 1)), axis=1)
            in_head = np.arange(count) % 2 == 0
            sampled_ids = np.where(in_head, head_ids[:, 0], 5000 + np.arange(count))
            sampled_values = np.where(in_head, head_values[:, 0], -7.0)
            arrays = (
                np.column_stack([sampled_ids, head_ids]),
                np.column_stack([sampled_values, head_values]).astype(np.float32),
                np.where(in_head, 1, top_k + 4),
                None,
            )
            native._update_sample_logprobs(arrays)
            packed._update_sample_logprobs(arrays)
            tokens.extend(int(token_id) for token_id in sampled_ids)
            assert packed.cumulative_logprob == native.cumulative_logprob
            assert list(packed.logprobs) == list(native.logprobs)
        assert extract_generation_logprobs(
            tokens, packed.logprobs, start=0
        ) == extract_generation_logprobs(tokens, native.logprobs, start=0)
        samples = {
            name: extract_output_score_centering_samples(
                SimpleNamespace(index=0, token_ids=tokens, logprobs=logprobs),
                num_candidates=top_k,
            )
            for name, logprobs in (
                ("native", native.logprobs),
                ("packed", packed.logprobs),
            )
        }
        assert torch.equal(samples["packed"][0], samples["native"][0])
        assert torch.equal(samples["packed"][1], samples["native"][1])
        # A prefix cut stages the candidates of the tokens after the last cut.
        cut = 6
        native_tail = extract_score_centering_slice(
            tokens[cut:], native.logprobs, start=cut, num_candidates=top_k
        )
        packed_tail = extract_score_centering_slice(
            tokens[cut:], packed.logprobs, start=cut, num_candidates=top_k
        )
        assert torch.equal(packed_tail[0], native_tail[0])
        assert torch.equal(packed_tail[1], native_tail[1])
        assert torch.equal(packed_tail[0], samples["packed"][0][cut:])
    finally:
        hook.close()


def test_packed_capture_close_preserves_later_installer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = types.ModuleType("vllm.logprobs")
    module.FlatLogprobs = list
    module.Logprob = _PackedLogprob
    params = types.ModuleType("vllm.sampling_params")
    params.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final")
    monkeypatch.setitem(sys.modules, "vllm.logprobs", module)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", params)
    _installed_vllm(monkeypatch)
    processor = SimpleNamespace(add_request=lambda request: None)
    hook = patches.PackedCaptureLogprobs(
        processor, lambda: False, history_factory=PackedSelectedLogprobs
    )
    later = lambda request: None
    processor.add_request = later
    hook.close()
    hook.close()
    assert processor.add_request is later


@pytest.mark.parametrize("version", ["0.32.1", "0.34.0"])
def test_packed_capture_refuses_an_unchecked_vllm(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    _installed_vllm(monkeypatch, version)
    original_add = lambda request: None
    processor = SimpleNamespace(add_request=original_add)
    with pytest.raises(RuntimeError, match=f"vLLM {version} is installed"):
        patches.PackedCaptureLogprobs(
            processor, lambda: True, history_factory=PackedSelectedLogprobs
        )
    assert processor.add_request is original_add
