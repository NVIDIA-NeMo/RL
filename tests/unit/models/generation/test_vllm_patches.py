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

"""Tests for the vLLM helpers that stay in nemo_rl/models/generation/vllm/patches.py.

NeMo RL's changes to vLLM's code live in its vLLM plugin and are tested in
tests/unit/nemo_rl_vllm_plugin/. This module covers the rest:

* the ``VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`` merge is what carries
  ``RAY_ENABLE_UV_RUN_RUNTIME_ENV`` and every user ``extra_env_vars`` to the
  Ray workers. It must add to what the caller set, not replace it, and it is
  plain string handling, so it is cheap to pin.
* ``modelopt_moe_amax_aliases`` adapts nested ModelOpt buffers to vLLM's
  MoE refit loader. Its lifecycle and installed-loader compatibility are
  checked here.
* the RADIO identity check and checkpoint-index prefetch decide whether a
  refit may fill omitted LayerScales.
* ``install_output_loop_yield`` patches AsyncLLM's output loops at runtime. Its
  yield and reader-budget behavior is checked against a stand-in client, and a
  canary fails if the pinned vLLM moves the calls it relies on.
"""

import asyncio
import inspect
import json
import os
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from nemo_rl.models.generation.vllm import patches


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


def test_vllm_worker_forwards_extra_env_vars_to_vllm_patches(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_worker

    patch_calls = []
    monkeypatch.setattr(
        vllm_worker,
        "_apply_vllm_patches",
        lambda *, extra_env_vars: patch_calls.append(extra_env_vars),
    )

    vllm_worker.BaseVllmGenerationWorker(
        {
            "model_name": "model",
            "vllm_kwargs": {},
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

    assert patch_calls == [["EXPLICIT_VAR"]]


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
