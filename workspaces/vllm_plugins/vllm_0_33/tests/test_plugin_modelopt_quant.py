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

"""ModelOpt quantized rollout changes in nemo_rl_vllm_plugin.modelopt_quant."""

import subprocess
import sys
import textwrap
import types

import pytest
import torch


@pytest.mark.vllm
def test_moe_fakequant_registers_on_routed_experts():
    """ModelOpt's registry gets one quant module for vLLM's RoutedExperts and keeps no
    factory-function keys, which would break every registry lookup. Runs in a fresh
    process, since the change edits ModelOpt's global registry."""
    pytest.importorskip("modelopt.torch.quantization")
    code = textwrap.dedent(
        """
        import inspect
        from modelopt.torch.quantization.nn import QuantModuleRegistry
        from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
        from nemo_rl_vllm_plugin import modelopt_quant

        modelopt_quant.register_moe_fakequant()
        modelopt_quant.register_moe_fakequant()  # a second call changes nothing
        keys = list(QuantModuleRegistry._registry)
        assert all(inspect.isclass(key) for key in keys), keys
        assert sum(key is RoutedExperts for key in keys) == 1
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr


@pytest.mark.vllm
@pytest.mark.parametrize(
    "backend",
    [
        "VLLM_CUTLASS",
        "FLASHINFER_TRTLLM",
        "FLASHINFER_CUTLASS",
        "FLASHINFER_CUTEDSL_BATCHED",
        "MARLIN",
    ],
)
def test_real_quant_moe_scales_use_native_reload_copyback(backend):
    # Optional native dependencies are installed only in the vLLM test environment.
    from nemo_rl_vllm_plugin import modelopt_quant
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
        NvFp4MoeBackend,
        make_nvfp4_moe_quant_config,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        get_layerwise_info,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.ones(2), requires_grad=False)
    method = object.__new__(ModelOptNvFp4FusedMoE)
    method.nvfp4_backend = NvFp4MoeBackend[backend]
    layer.quant_method = method

    def process_weights(target):
        target.weight = torch.nn.Parameter(target.weight.clone(), requires_grad=False)
        method.moe_quant_config = make_nvfp4_moe_quant_config(
            backend=method.nvfp4_backend,
            w13_scale=target.weight,
            w2_scale=target.weight,
            w13_scale_2=target.weight,
            w2_scale_2=target.weight,
            a13_scale=target.weight,
            a2_scale=target.weight * 2,
        )
        method.moe_kernel = object()

    method.process_weights_after_loading = process_weights
    # The real model loader records checkpoint metadata before cold processing.
    record_metadata_for_reloading(layer)
    process_weights(layer)
    modelopt_quant.preserve_moe_reload_scales(layer)
    config, kernel = method.moe_quant_config, method.moe_kernel
    if backend != "MARLIN":
        assert layer._nrl_a1_gscale is config.a1_gscale
        assert layer._nrl_a2_gscale is config.a2_gscale
    assert not get_layerwise_info(layer).restore_metadata[1]

    for value in (2.0, 3.0, 1.0):
        initialize_layerwise_reload(layer)
        assert not layer._buffers  # No derived scales are checkpoint load targets.
        assert get_layerwise_info(layer).load_numel_total == 2
        layer.weight.weight_loader(layer.weight, torch.full((2,), value))
        finalize_layerwise_reload(layer, None)
        assert method.moe_quant_config is config and method.moe_kernel is kernel
        if backend != "MARLIN":
            assert layer._nrl_a1_gscale is config.a1_gscale
            assert layer._nrl_a2_gscale is config.a2_gscale
            torch.testing.assert_close(config.a1_gscale, torch.full((2,), 1 / value))
            torch.testing.assert_close(
                config.a2_gscale, torch.full((2,), 1 / (value * 2))
            )
        assert config.w1_scale is layer.weight
        torch.testing.assert_close(layer.weight, torch.full((2,), value))


@pytest.mark.vllm
def test_real_quant_moe_rejects_unhandled_reload_backends() -> None:
    # Optional native dependencies are installed only in the vLLM test environment.
    from nemo_rl_vllm_plugin import modelopt_quant
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE

    supported = {
        NvFp4MoeBackend.VLLM_CUTLASS,
        NvFp4MoeBackend.FLASHINFER_TRTLLM,
        NvFp4MoeBackend.FLASHINFER_CUTLASS,
        NvFp4MoeBackend.FLASHINFER_CUTEDSL_BATCHED,
        NvFp4MoeBackend.MARLIN,
    }
    for backend in set(NvFp4MoeBackend) - supported:
        layer = torch.nn.Module()
        method = object.__new__(ModelOptNvFp4FusedMoE)
        method.nvfp4_backend = backend
        layer.quant_method = method
        with pytest.raises(ValueError, match=backend.name):
            modelopt_quant.preserve_moe_reload_scales(layer)


@pytest.mark.vllm
@pytest.mark.parametrize("backend", ["FLASHINFER_CUTLASS", "HPC"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_real_quant_fp8_moe_scales_survive_native_reload(
    backend: str, device: str
) -> None:
    # Optional native dependencies are installed only in the vLLM test environment.
    from nemo_rl_vllm_plugin import modelopt_quant
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        Fp8MoeBackend,
        make_fp8_moe_quant_config,
    )
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8MoEMethod
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        get_layerwise_info,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA graph scale-storage regression requires a GPU")

    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.ones(2, device=device), requires_grad=False)
    method = object.__new__(ModelOptFp8MoEMethod)
    method.fp8_backend = Fp8MoeBackend[backend]
    layer.quant_method = method

    def process_weights(target: torch.nn.Module) -> None:
        target.weight = torch.nn.Parameter(target.weight.clone(), requires_grad=False)
        method.moe_quant_config = make_fp8_moe_quant_config(
            fp8_backend=method.fp8_backend,
            w1_scale=target.weight,
            w2_scale=target.weight,
            a1_scale=target.weight,
            a2_scale=target.weight * 2,
            layer=target,
        )
        method.moe_kernel = object()

    method.process_weights_after_loading = process_weights
    with torch.device(device):
        record_metadata_for_reloading(layer)
    process_weights(layer)
    modelopt_quant.preserve_moe_reload_scales(layer)
    config, kernel = method.moe_quant_config, method.moe_kernel
    assert layer._nrl_a1_gscale is config.a1_gscale
    assert layer._nrl_a2_gscale is config.a2_gscale
    assert not get_layerwise_info(layer).restore_metadata[1]

    def consume_scales() -> torch.Tensor:
        return config.a1_gscale + config.a2_gscale + config.g1_alphas + config.g2_alphas

    if device == "cuda":
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = consume_scales()

    for value in (2.0, 3.0, 1.0):
        initialize_layerwise_reload(layer)
        assert not layer._buffers
        assert get_layerwise_info(layer).load_numel_total == 2
        layer.weight.weight_loader(layer.weight, torch.full((2,), value, device=device))
        finalize_layerwise_reload(layer, None)
        assert method.moe_quant_config is config and method.moe_kernel is kernel
        assert layer._nrl_a1_gscale is config.a1_gscale
        assert layer._nrl_a2_gscale is config.a2_gscale
        assert config.w1_scale is layer.weight
        assert config.g1_alphas is layer.g1_alphas
        assert config.g2_alphas is layer.g2_alphas
        torch.testing.assert_close(
            config.a1_gscale, torch.full((2,), 1 / value, device=device)
        )
        torch.testing.assert_close(
            config.a2_gscale, torch.full((2,), 1 / (2 * value), device=device)
        )
        eager = consume_scales()
        torch.testing.assert_close(
            eager,
            torch.full((2,), 1 / value + 1 / (2 * value) + 3 * value**2, device=device),
        )
        if device == "cuda":
            graph.replay()
            torch.testing.assert_close(captured, eager)


@pytest.mark.vllm
@pytest.mark.parametrize(
    "moe_quant_config",
    [None, types.SimpleNamespace(a1_gscale=None, a2_gscale=None)],
    ids=["no-config", "no-reciprocal-scales"],
)
def test_real_quant_fp8_moe_without_reciprocal_scales_keeps_native_processing(
    moe_quant_config,
) -> None:
    # Optional native dependencies are installed only in the vLLM test environment.
    from nemo_rl_vllm_plugin import modelopt_quant
    from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8MoEMethod

    layer = torch.nn.Module()
    method = object.__new__(ModelOptFp8MoEMethod)
    method.moe_quant_config = moe_quant_config
    method.process_weights_after_loading = object()
    layer.quant_method = method
    original_process = method.process_weights_after_loading

    modelopt_quant.preserve_moe_reload_scales(layer)

    assert method.process_weights_after_loading is original_process
    assert not layer._buffers
