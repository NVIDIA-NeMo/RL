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

"""Native metadata/scale lifecycle tests, not attention-kernel parity evidence."""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch

from nemo_rl.modelopt.utils import modelopt_kv_cache_format


def _config(kv_format: str) -> dict[str, Any]:
    return {
        "quant_method": "modelopt",
        "quant_algo": None,
        "config_groups": {},
        "kv_cache_scheme": (
            {"type": "float", "num_bits": 8, "dynamic": False, "strategy": "tensor"}
            if kv_format == "FP8"
            else "NVFP4"
        ),
    }


@pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
def test_modelopt_kv_format_reads_canonical_metadata(kv_format: str) -> None:
    config = _config(kv_format)
    assert modelopt_kv_cache_format(config) == kv_format


def test_modelopt_fp8_metadata_does_not_require_an_unexported_strategy() -> None:
    assert (
        modelopt_kv_cache_format(
            {"kv_cache_scheme": {"type": "float", "num_bits": 8, "dynamic": False}}
        )
        == "FP8"
    )


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("kv_format", "dtype"), [("FP8", "fp8_e4m3"), ("NVFP4", "nvfp4")]
)
def test_policy_export_selects_native_kv_dtype(kv_format: str, dtype: str) -> None:
    # The metadata the policy exports, not a handwritten fixture.
    export = pytest.importorskip("modelopt.torch.export.quantized_weight_export")
    from vllm.utils.torch_utils import get_kv_cache_quant_algo_string

    config = export.build_hf_quantization_config(
        {"self_attn.q_proj.weight": None}, kv_cache_formats=[kv_format]
    )
    assert modelopt_kv_cache_format(config) == kv_format
    assert get_kv_cache_quant_algo_string(config) == dtype


@pytest.mark.parametrize(
    "scheme", ["FP8_K_NVFP4_V", {"num_bits": 4}, {"num_bits": 8, "dynamic": True}]
)
def test_modelopt_kv_format_rejects_unsupported_scheme(
    scheme: str | dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="symmetric per-tensor"):
        modelopt_kv_cache_format({"kv_cache_scheme": scheme})


@pytest.mark.parametrize("algo", ["MIXED_PRECISION", "FP8_K_NVFP4_V"])
def test_modelopt_kv_format_rejects_per_layer_metadata(algo: str) -> None:
    # The per-layer form carries no kv_cache_scheme, so it must not read as no KV.
    config = {
        "quant_method": "modelopt",
        "kv_cache_quant_algo": algo,
        "kv_cache_quantized_layers": {
            "model.layers.0.self_attn": {"quant_algo": "FP8"}
        },
    }
    with pytest.raises(NotImplementedError, match="per-layer KV-cache formats"):
        modelopt_kv_cache_format(config)


def _native_module() -> ModuleType:
    pytest.importorskip("vllm")
    from nemo_rl.modelopt.models.generation import vllm_quant_kv

    return vllm_quant_kv


@pytest.mark.vllm
@pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
def test_native_kv_only_config_has_no_weight_quantization(kv_format: str) -> None:
    module = _native_module()
    config = _config(kv_format)
    assert (
        module.ModelOptKVConfig.override_quantization_method(config, None)
        == "modelopt_kv"
    )
    native = module.ModelOptKVConfig.from_config(config)
    assert native.get_name() == "modelopt_kv"
    assert native.is_layer_excluded("model.layers.0.mlp.gate_proj")


@pytest.mark.vllm
def test_mixed_nvfp4_config_selects_native_kv_cache_method() -> None:
    module = _native_module()
    config = {
        **_config("NVFP4"),
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"self_attn.o_proj": {"quant_algo": "NVFP4"}},
    }
    native = module._MixedKVConfig.from_config(config)
    _, layer = _runner(module, "NVFP4")

    assert isinstance(
        native.get_quant_method(layer, "self_attn.attn"), module.ModelOptKVCacheMethod
    )


@pytest.mark.vllm
def test_native_kv_registry_uses_native_owner_names() -> None:
    from vllm.model_executor.layers.quantization import get_quantization_config

    from nemo_rl.modelopt.models.generation import vllm_quant_kv as module

    mixed = module._MixedKVConfig.from_config(
        {
            **_config("NVFP4"),
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {"self_attn.o_proj": {"quant_algo": "NVFP4"}},
        }
    )

    module.register_modelopt_kv_configs()

    for config in (module.ModelOptKVConfig(), mixed):
        assert get_quantization_config(config.get_name()) is type(config)


@pytest.mark.vllm
@pytest.mark.parametrize("transport", ["ipc", "collective", "nccl_reshard"])
@pytest.mark.parametrize("has_kv_metadata", [False, True])
def test_native_mxfp8_fp8_kv_refit_requires_modelopt_scale_lifecycle(
    monkeypatch: pytest.MonkeyPatch, transport: str, has_kv_metadata: bool
) -> None:
    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
        FlashInferCutedslMxfp8LinearKernel,
    )

    from nemo_rl.modelopt.models.generation.vllm_quant_backend import (
        VllmQuantInternalWorkerExtension,
    )

    linear = torch.nn.Linear(1, 1)
    linear.quant_method = SimpleNamespace(
        kernel=object.__new__(FlashInferCutedslMxfp8LinearKernel)
    )
    model = torch.nn.Module()
    model.add_module("linear", linear)
    extension = object.__new__(VllmQuantInternalWorkerExtension)
    extension.model_runner = SimpleNamespace(
        model=model,
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="fp8_e4m3")
        ),
    )
    extension.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            quantization_config=_config("FP8") if has_kv_metadata else None
        )
    )
    monkeypatch.setattr(extension, "_is_real_quant_model", lambda: True)

    assert extension._get_mxfp8_linear_reload_roots() == (linear,)
    if has_kv_metadata and transport in ("ipc", "collective"):
        extension._validate_native_layerwise_refit(transport)
    else:
        with pytest.raises(RuntimeError, match="FP8 KV cache"):
            extension._validate_native_layerwise_refit(transport)


def _runner(
    module: ModuleType, kv_format: str
) -> tuple[SimpleNamespace, torch.nn.Module]:
    from vllm.config import CUDAGraphMode
    from vllm.model_executor.layers.attention.attention import set_default_quant_scales

    # A native Attention instance without allocating a model/KV cache or choosing
    # a kernel. Its real BaseKVCacheMethod processes the loaded scale parameters.
    layer = object.__new__(module.Attention)
    torch.nn.Module.__init__(layer)
    set_default_quant_scales(layer, register_buffer=True)
    layer.kv_cache_dtype = kv_format.lower()
    layer.impl = SimpleNamespace(bmm1_scale=1.0, bmm2_scale=1.0)
    layer.quant_method = module.ModelOptKVCacheMethod(module.ModelOptKVConfig())
    model = torch.nn.Module()
    model.self_attn = torch.nn.Module()
    model.self_attn.add_module("attn", layer)
    runner = SimpleNamespace(
        model=model,
        vllm_config=SimpleNamespace(quant_config=module.ModelOptKVConfig()),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.FULL,
            pass_config=SimpleNamespace(fuse_attn_quant=False),
        ),
    )
    return runner, layer


@pytest.mark.vllm
@pytest.mark.parametrize("kv_format", ["FP8", "NVFP4"])
@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("v2_runner", [False, True])
def test_scale_change_refreshes_coefficients_and_explicitly_recaptures(
    monkeypatch: pytest.MonkeyPatch,
    kv_format: str,
    changed: bool,
    v2_runner: bool,
    fused: bool,
) -> None:
    module = _native_module()
    import vllm.config
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
    from vllm.compilation.cuda_graph import CUDAGraphWrapper

    runner, layer = _runner(module, kv_format)
    runner.compilation_config.pass_config.fuse_attn_quant = fused
    layer._o_scale_float = 0.75
    if v2_runner:
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager

        manager = SimpleNamespace(
            graphs={"old": object()}, _graphs_captured=True, breakable_cg_runner=None
        )
        manager.release_graphs = MethodType(
            ModelCudaGraphManager.release_graphs, manager
        )
        runner.cudagraph_manager = manager
    calls = []
    monkeypatch.setattr(
        CUDAGraphWrapper, "clear_all_graphs", lambda: calls.append("clear")
    )
    monkeypatch.setattr(
        BreakableCUDAGraphWrapper,
        "clear_all_graphs",
        lambda: calls.append("clear-breakable"),
    )
    monkeypatch.setattr(
        vllm.config, "set_current_vllm_config", lambda _cfg: nullcontext()
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: calls.append("sync"))
    runner.capture_model = lambda: calls.append("capture")
    pointers = [getattr(layer, f"_{axis}_scale").data_ptr() for axis in ("q", "k", "v")]
    with module.refit_kv_scales(
        runner, on_scales_changed=lambda: module.recapture_kv_graphs(runner)
    ):
        layer.quant_method.create_weights(layer)
        for axis, scale in zip(
            ("q", "k", "v"), (0.5, 0.25, 0.125) if changed else (1.0, 1.0, 1.0)
        ):
            getattr(layer, f"{axis}_scale").data.fill_(scale)
        layer.quant_method.process_weights_after_loading(layer)
    assert [
        getattr(layer, f"_{axis}_scale").data_ptr() for axis in ("q", "k", "v")
    ] == pointers
    invalidated = changed or fused
    assert calls == (
        ["sync", "clear", "clear-breakable", "capture"] if invalidated else []
    )
    assert layer._o_scale_float == (None if invalidated else 0.75)
    assert layer.impl.bmm1_scale == (None if invalidated else 1.0)
    assert layer.impl.bmm2_scale == (None if invalidated else 1.0)
    if v2_runner:
        assert bool(runner.cudagraph_manager.graphs) is not invalidated
        assert runner.cudagraph_manager._graphs_captured is not invalidated


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("missing-scale", "attn.q_scale"),
        ("cache-dtype", "KV-cache dtype"),
        ("mla", "MLA"),
    ],
)
def test_kv_refit_plan_is_rejected_at_setup(case: str, error: str) -> None:
    module = _native_module()
    runner, layer = _runner(module, "FP8")
    info = {f"self_attn.{axis}_scale": ((), torch.float32) for axis in ("q", "k", "v")}
    if case == "missing-scale":
        # Without it, vLLM's native default query scale would mask the gap.
        del info["self_attn.q_scale"]
    elif case == "cache-dtype":
        layer.kv_cache_dtype = "nvfp4"
    else:
        runner.model.add_module("mla", object.__new__(module.MLAAttention))
        torch.nn.Module.__init__(runner.model.mla)
    with pytest.raises((ValueError, NotImplementedError), match=error):
        module.validate_kv_refit_plan(runner, info, "FP8")


@pytest.mark.vllm
@pytest.mark.parametrize("scale", [0.0, float("inf"), float("nan")])
def test_refit_rejects_invalid_scale_before_recapture(scale: float) -> None:
    module = _native_module()
    runner, layer = _runner(module, "FP8")
    with pytest.raises(ValueError, match=r"self_attn\.attn\.k_scale"):
        with module.refit_kv_scales(
            runner, on_scales_changed=lambda: pytest.fail("invalid scale accepted")
        ):
            # In place, so the storage check passes and the value check runs.
            layer._k_scale.fill_(scale)


def _distributed_refit_worker(
    rank: int, world_size: int, init_file: str, case: str
) -> None:
    module = _native_module()

    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    original = module.get_world_group
    module.get_world_group = lambda: SimpleNamespace(
        device_group=torch.distributed.group.WORLD
    )
    try:
        runner, layer = _runner(module, "FP8")
        runner.device = torch.device("cpu")
        if rank == 0 and case == "pre":
            del layer._q_scale
        entered = False
        callbacks = []

        def refit() -> None:
            nonlocal entered
            with module.refit_kv_scales(
                runner, on_scales_changed=lambda: callbacks.append(True)
            ):
                entered = True
                if rank == 0 and case == "body":
                    raise RuntimeError("rank-local reload failure")
                if rank == 0 and case == "post":
                    layer._k_scale = torch.tensor(0.25)
                if rank == 0 and case == "changed":
                    layer._k_scale.fill_(0.25)

        if case == "changed":
            refit()
            assert callbacks == [
                True
            ]  # Both ranks recapture, even when only rank 0 changed.
        else:
            # Rank 1 must receive the remote failure, not a Gloo timeout.
            with pytest.raises(
                (AttributeError, RuntimeError, ValueError),
                match=None if rank == 0 else "another rollout rank",
            ):
                refit()
            assert not callbacks
            assert entered is (case != "pre")
    finally:
        module.get_world_group = original
        torch.distributed.destroy_process_group()


@pytest.mark.vllm
@pytest.mark.parametrize("case", ["pre", "body", "post", "changed"])
def test_distributed_errors_and_change_decisions_do_not_split_ranks(
    tmp_path: Path, case: str
) -> None:
    torch.multiprocessing.spawn(
        _distributed_refit_worker,
        args=(2, str(tmp_path / "kv-refit-init"), case),
        nprocs=2,
        join=True,
    )
