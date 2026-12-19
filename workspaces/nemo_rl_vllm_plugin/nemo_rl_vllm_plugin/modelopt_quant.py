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

"""ModelOpt quantized rollout: the changes NeMo RL's ModelOpt vLLM workers make to vLLM.

NeMo RL's ``FakeQuantWorker`` and ``RealQuantWorker``
(``nemo_rl/modelopt/models/generation/vllm_quant_patch.py``) apply these to the model
they load, so neither runs in ``register()``:

- MoE fake quant: ModelOpt's vLLM plugin registers MoE fake quant on the pre-0.25
  ``FusedMoE`` class. On vLLM >= 0.25 the experts live on ``RoutedExperts``, so the
  fake-quant worker registers an adapted quant module there, and swaps the fused-MoE
  kernels in each module that binds them while that module runs.
- MoE reload scales: the real-quant worker keeps the derived MoE input scales in
  persistent buffers, so vLLM's native layerwise reload copies them back into the
  storage CUDA graphs captured.
- W4A16 input scales: vLLM registers input scales for W4A16 layers, but weight-only
  exports never send them. The real-quant worker leaves them out of native reload's
  per-layer count, so each layer is processed as soon as its weights arrive.

These are the only changes that import ModelOpt (``nvidia-modelopt``), and only
inside their functions, which only NeMo RL's ModelOpt workers call.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any

from nemo_rl_vllm_plugin.versions import Change, implementation

if TYPE_CHECKING:
    import torch


def register_moe_fakequant() -> None:
    """Let ModelOpt fake quant insert MoE quantizers on vLLM's ``RoutedExperts``.

    Call before ``mtq.quantize`` on the vLLM model.

    Raises:
        UnsupportedVllmError: The change has no range for the installed vLLM.
    """
    register = implementation(MOE_FAKEQUANT)
    if register is not None:
        register()


def preserve_moe_reload_scales(model: torch.nn.Module) -> None:
    """Keep ``model``'s derived MoE scales in the storage CUDA graphs captured.

    Call on the loaded vLLM model, before the first native layerwise reload.

    Raises:
        UnsupportedVllmError: The change has no range for the installed vLLM.
        ValueError: An NVFP4 MoE layer uses a backend this was not checked on.
    """
    preserve = implementation(MOE_RELOAD_SCALES)
    if preserve is not None:
        preserve(model)


def skip_unsent_w4a16_input_scales(model: torch.nn.Module) -> None:
    """Leave W4A16 input scales out of native reload's per-layer element count.

    Call on the loaded vLLM model, before the first native layerwise reload.

    Raises:
        UnsupportedVllmError: The change has no range for the installed vLLM.
    """
    skip = implementation(W4A16_INPUT_SCALES)
    if skip is not None:
        skip(model)


def _drop_nonclass_quant_registry_keys() -> None:
    """Drop non-class keys from ModelOpt's QuantModuleRegistry.

    vLLM >= 0.25 turned FusedMoE/SharedFusedMoE into factory functions, but
    ModelOpt's vLLM plugin still registers them as QuantModuleRegistry keys.
    Registry lookups run issubclass(<module type>, <key>) over all keys
    (modelopt/torch/opt/dynamic.py::_get_registered_nn_class) and raise
    TypeError on a function key. MoE fakequant is re-registered against the
    vLLM >= 0.25 module layout in _register_routed_experts_quant_module.
    """
    import inspect

    from modelopt.torch.quantization.nn import QuantModuleRegistry

    dropped = [key for key in QuantModuleRegistry._registry if not inspect.isclass(key)]
    if dropped:
        # Record what was purged. Today this is only vllm_FusedMoE, whose key
        # became a factory function in 0.25 and which is re-registered against
        # RoutedExperts below. If vLLM turns another layer class into a factory,
        # this loop would silently drop that quantization too -- e.g. a
        # RowParallelLinear factory would leave the fakequant model quantizing
        # MoE and nothing else, with no error anywhere.
        print(f"Dropping non-class QuantModuleRegistry keys: {dropped}")
    for key in dropped:
        QuantModuleRegistry.unregister(key)


def _register_routed_experts_quant_module() -> None:
    """Register ModelOpt MoE fakequant for vLLM >= 0.25's RoutedExperts layout.

    ModelOpt's vLLM plugin targets the pre-0.25 FusedMoE class, so with
    vLLM >= 0.25 no MoE quantizers are inserted at all and refit crashes on
    the incoming expert amax keys. The expert weights and kernels now live on
    the nested RoutedExperts module, so an adapted _QuantFusedMoEBase is
    registered there:

    - Quantizer buffers land at ``...experts.routed_experts.*_quantizer``,
      which is exactly the parameter path model ``load_weights`` derives from
      incoming per-expert ``experts.N.<proj>.input_quantizer._amax`` keys via
      the expert mapping, so refit amax loading works unchanged.
    - RoutedExperts owns ``w13_weight``/``w2_weight``, keeping the base
      class's ``B is self.w13_weight`` kernel-operand checks valid.
    - The fakequant kernel swap wraps ``forward_modular``/
      ``forward_monolithic`` (RoutedExperts.forward asserts it must not be
      called) instead of the base class's ``forward``.
    """
    from functools import partial

    from modelopt.torch.quantization.nn import QuantModuleRegistry
    from modelopt.torch.quantization.nn.modules.tensor_quantizer import (
        TensorQuantizer,
    )
    from modelopt.torch.quantization.plugins import vllm as modelopt_vllm
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    if any(key is RoutedExperts for key in QuantModuleRegistry._registry):
        return

    class _QuantVllmRoutedExperts(modelopt_vllm._QuantFusedMoEBase):
        def _setup(self):
            # Mirrors _QuantFusedMoEBase._setup, minus its assert that
            # quant_method is exactly the pre-0.25 UnquantizedFusedMoEMethod
            # class object.
            desc_input = modelopt_vllm.QuantLinearConvBase.default_quant_desc_input
            desc_weight = modelopt_vllm.QuantLinearConvBase.default_quant_desc_weight
            desc_output = modelopt_vllm.QuantLinearConvBase.default_quant_desc_output
            self.w13_input_quantizer = TensorQuantizer(desc_input)
            self.w2_input_quantizer = TensorQuantizer(desc_input)
            self.w13_weight_quantizer = TensorQuantizer(desc_weight)
            self.w2_weight_quantizer = TensorQuantizer(desc_weight)
            self.w13_output_quantizer = TensorQuantizer(desc_output)
            self.w2_output_quantizer = TensorQuantizer(desc_output)
            self.w13_output_quantizer.disable()
            self.w2_output_quantizer.disable()
            quant_method_name = type(self.quant_method).__name__
            assert "Unquantized" in quant_method_name, (
                "MoE fakequant requires unquantized vLLM experts, got "
                f"{quant_method_name}"
            )
            self.parallel_state = modelopt_vllm.create_parallel_state()

        @contextmanager
        def _fakequant_kernels(self):
            # Patch every module that binds the MoE GEMM kernels, not just
            # fused_moe.fused_moe (all ModelOpt's plugin covers): vLLM 0.25's
            # modular TritonExperts imports invoke_fused_moe_triton_kernel
            # into experts.triton_moe at import time, so without patching
            # that namespace the executing callsite keeps the original
            # kernel and fakequant silently never engages (input quantizers
            # collect no amax during calibration and refit KeyErrors on the
            # incoming amax buffers).
            import importlib

            # Not wrapped in try/except: swallowing an ImportError here would
            # recreate exactly the silent failure described above. `originals`
            # cannot catch it either, since it is non-empty as soon as
            # vllm_fused_moe_package contributes a name, which it always does.
            # If this module ever moves, failing loudly is the point.
            packages = [
                modelopt_vllm.vllm_fused_moe_package,
                importlib.import_module(
                    "vllm.model_executor.layers.fused_moe.experts.triton_moe"
                ),
            ]
            names = modelopt_vllm._FUSED_MOE_KERNEL_CANDIDATES
            originals: list[tuple[Any, str, Any]] = []
            for package in packages:
                for name in names:
                    kernel = getattr(package, name, None)
                    if kernel is None:
                        continue
                    originals.append((package, name, kernel))
            assert originals, "no fused-MoE kernels found to patch for fakequant"
            try:
                for package, name, kernel in originals:
                    setattr(
                        package,
                        name,
                        partial(
                            self.invoke_fused_moe_quantized,
                            original_kernel=kernel,
                        ),
                    )
                yield
            finally:
                for package, name, kernel in originals:
                    setattr(package, name, kernel)

        def forward_modular(self, *args, **kwargs):
            with self._fakequant_kernels():
                return super().forward_modular(*args, **kwargs)

        def forward_monolithic(self, *args, **kwargs):
            with self._fakequant_kernels():
                return super().forward_monolithic(*args, **kwargs)

    QuantModuleRegistry.register({RoutedExperts: "vllm_RoutedExperts"})(
        _QuantVllmRoutedExperts
    )


def _process_moe_reload(
    layer: torch.nn.Module,
    *,
    quant_method: Any,
    process_weights: Callable[[torch.nn.Module], None],
) -> None:
    # Import only in the real-quant worker; fake quant does not use native reload.
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

    reloading = get_layerwise_info(layer).kernel_tensors is not None
    previous_config = quant_method.moe_quant_config
    previous_kernel = quant_method.moe_kernel
    process_weights(layer)
    config = quant_method.moe_quant_config
    for name in ("a1_gscale", "a2_gscale"):
        current = getattr(config, name)
        if reloading:
            previous = getattr(previous_config, name)
            if current is None or previous is None:
                if current is not previous:
                    raise ValueError("MoE scale metadata changed during refit")
            elif (
                current.shape != previous.shape
                or current.dtype != previous.dtype
                or current.device != previous.device
            ):
                raise ValueError("MoE scale metadata changed during refit")
    _register_moe_reload_scales(layer, config)
    if reloading:
        # Keep the kernel bound to the scale storage native copy-back updates;
        # a rebuilt kernel would hold temporary postprocessing tensors.
        quant_method.moe_quant_config = previous_config
        quant_method.moe_kernel = previous_kernel


def _register_moe_reload_scales(layer: torch.nn.Module, config: Any) -> None:
    # Checkpoints lack these derived scales; persistent buffers make native
    # reload copy them back.
    for name in ("a1_gscale", "a2_gscale"):
        scale = getattr(config, name)
        if scale is not None:
            layer.register_buffer(f"_nrl_{name}", scale)


def _skip_unsent_w4a16_input_scales(model: torch.nn.Module) -> None:
    """Exclude W4A16 input scales from native reload's per-layer element count.

    vLLM registers these scales for W4A16 layers, but weight-only exports never
    send them. Counted, they keep every layer, and its buffered refit inputs,
    waiting until finalize.
    """
    # These vLLM types and reload internals are optional outside the real-quant worker.
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
        ModelOptNvFp4FusedMoE,
    )
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        # Weight-only linear specs; only W4A16 registers an input_scale.
        if isinstance(method, ModelOptLinearMethod) and method.spec.activation is None:
            names = ("input_scale",)
        elif isinstance(method, ModelOptNvFp4FusedMoE) and method.use_a16:
            names = ("w13_input_scale", "w2_input_scale")
        else:
            continue
        restore_params = get_layerwise_info(layer).restore_metadata[0]
        for name in names:
            if name in restore_params:
                restore_params[name].weight_loader_numel = 0


def _preserve_moe_reload_scales(model: torch.nn.Module) -> None:
    """Keep CUDA-graph scale storage stable across native ModelOpt MoE reloads."""
    # These backend types are optional outside vLLM's real-quant worker.
    from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptFp8MoEMethod,
        ModelOptNvFp4FusedMoE,
    )

    for layer in model.modules():
        method = getattr(layer, "quant_method", None)
        if isinstance(method, ModelOptNvFp4FusedMoE):
            if method.nvfp4_backend not in (
                NvFp4MoeBackend.VLLM_CUTLASS,
                NvFp4MoeBackend.FLASHINFER_TRTLLM,
                NvFp4MoeBackend.FLASHINFER_CUTLASS,
                NvFp4MoeBackend.FLASHINFER_CUTEDSL_BATCHED,
                NvFp4MoeBackend.MARLIN,
            ):
                raise ValueError(
                    "Graph-safe ModelOpt real-quant refit does not support NVFP4 MoE "
                    f"backend {method.nvfp4_backend.name}. Choose a supported MoE backend."
                )
        elif isinstance(method, ModelOptFp8MoEMethod):
            # Only FP8 backends whose config holds derived reciprocal scales need
            # this; others keep their native storage lifecycle unchanged.
            config = method.moe_quant_config
            if config is None or (
                config.a1_gscale is None and config.a2_gscale is None
            ):
                continue
        else:
            continue
        _register_moe_reload_scales(layer, method.moe_quant_config)
        method.process_weights_after_loading = partial(
            _process_moe_reload,
            quant_method=method,
            process_weights=method.process_weights_after_loading,
        )


def _register_moe_fakequant_v0_33() -> None:
    _drop_nonclass_quant_registry_keys()
    _register_routed_experts_quant_module()


# The vLLM 0.35 bump left NeMo RL's ModelOpt backend unchanged: same code on 0.35.
MOE_FAKEQUANT = Change(
    "ModelOpt MoE fake quant on RoutedExperts",
    by_vllm={
        ">=0.33,<0.34": _register_moe_fakequant_v0_33,
        ">=0.35,<0.36": _register_moe_fakequant_v0_33,
    },
    at_startup=False,
)
MOE_RELOAD_SCALES = Change(
    "ModelOpt MoE reload keeps scale storage",
    by_vllm={
        ">=0.33,<0.34": _preserve_moe_reload_scales,
        ">=0.35,<0.36": _preserve_moe_reload_scales,
    },
    at_startup=False,
)
# vLLM 0.33 and 0.35 both count unsent W4A16 input scales, through the same reload API.
W4A16_INPUT_SCALES = Change(
    "ModelOpt W4A16 reload skips unsent input scales",
    by_vllm={
        ">=0.33,<0.34": _skip_unsent_w4a16_input_scales,
        ">=0.35,<0.36": _skip_unsent_w4a16_input_scales,
    },
    at_startup=False,
)
CHANGES = (MOE_FAKEQUANT, MOE_RELOAD_SCALES, W4A16_INPUT_SCALES)
