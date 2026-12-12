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

"""The vLLM code that fp8 refit replaces, and the helpers it shares with NeMo RL.

``nemo_rl_vllm_plugin.fp8`` says which replacement applies when. This module imports
vLLM, torch and Triton at the top, so only those changes' code and NeMo RL's vLLM
workers import it.
"""

import weakref
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, cast

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.utils import replace_parameter
from vllm.triton_utils import tl, triton

from nemo_rl_vllm_plugin import fp8
from nemo_rl_vllm_plugin.mxfp8_utils import (
    assign_or_replace_parameter,
    flashinfer_mxfp8_moe_padding_plan,
    pad_flashinfer_scale_k,
    pad_tensor_dim,
    pad_w13_intermediate,
)

logger = init_logger(__name__)


def _is_flashinfer_mxfp8_linear_kernel(kernel: object, kernel_name: str) -> bool:
    if kernel is None:
        return False
    try:
        from vllm.model_executor.kernels.linear.mxfp8 import flashinfer
    except ImportError:
        return False

    kernel_type = getattr(flashinfer, kernel_name, None)
    return isinstance(kernel_type, type) and isinstance(kernel, kernel_type)


def uses_native_mxfp8_linear_refit(module: torch.nn.Module) -> bool:
    """Return whether the layer uses a native MXFP8 kernel requiring reload."""
    quant_method = getattr(module, "quant_method", None)
    kernel = getattr(quant_method, "kernel", None)
    if kernel is None:
        return False
    return any(
        _is_flashinfer_mxfp8_linear_kernel(kernel, kernel_name)
        for kernel_name in fp8.NATIVE_MXFP8_LINEAR_KERNELS.values()
    )


# Ref: https://github.com/vllm-project/vllm/blob/275de34170654274616082721348b7edd9741d32/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L1175
# Patches this method to not create new torch.nn.Parameter for layer weights
# to maintain weight loaders.
# BMM layouts are the exception because their post-processed tensor shape changes.
def maybe_post_process_fp8_weight_block(layer: torch.nn.Module):
    assert layer.weight_block_size is not None

    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        deepgemm_post_process_fp8_weight_block,
    )
    from vllm.utils.deep_gemm import (
        is_deep_gemm_e8m0_used,
        should_use_deepgemm_for_fp8_linear,
    )

    is_bmm = getattr(layer, "is_bmm", False)

    # On Blackwell or Hopper, if E8M0 for DeepGemm is used, we need to
    # requantize the weight and input to the specific scale
    # at the same time.
    should_use_deepgemm = should_use_deepgemm_for_fp8_linear(
        layer.orig_dtype, tuple(cast(torch.Tensor, layer.weight).shape)
    )
    if should_use_deepgemm:
        # vLLM 0.25 keeps the block scale under weight_scale_inv (see
        # Fp8BlockScaledMMLinearKernel/DeepGemm process_weights_after_loading).
        bmm_batch_size = getattr(layer, "bmm_batch_size", 0)
        dg_weight, dg_weight_scale = deepgemm_post_process_fp8_weight_block(
            wq=layer.weight.data,
            ws=layer.weight_scale_inv.data,
            quant_block_shape=tuple(cast(Sequence[int], layer.weight_block_size)),
            use_e8m0=is_deep_gemm_e8m0_used(),
            is_bmm=is_bmm,
            bmm_batch_size=bmm_batch_size,
        )
        if is_bmm:
            replace_parameter(layer, "weight", dg_weight)
            replace_parameter(layer, "weight_scale_inv", dg_weight_scale)
        else:
            for name, processed_weight in (
                ("weight", dg_weight),
                ("weight_scale_inv", dg_weight_scale),
            ):
                parameter = getattr(layer, name)
                if (
                    parameter.shape == processed_weight.shape
                    and parameter.dtype == processed_weight.dtype
                ):
                    parameter.data.copy_(processed_weight)
                else:
                    if name == "weight_scale_inv":
                        if not hasattr(layer, "_nrl_fp8_checkpoint_scale"):
                            layer._nrl_fp8_checkpoint_scale = torch.empty_like(
                                parameter.data
                            )
                        runtime_scale = getattr(layer, "_nrl_fp8_runtime_scale", None)
                        if (
                            runtime_scale is not None
                            and runtime_scale.shape == processed_weight.shape
                            and runtime_scale.dtype == processed_weight.dtype
                        ):
                            runtime_scale.copy_(processed_weight)
                            parameter.data = runtime_scale
                        else:
                            parameter.data = processed_weight.data
                        layer._nrl_fp8_runtime_scale = parameter.data
                    else:
                        parameter.data = processed_weight.data


def prepare_fp8_linear_refit(model: torch.nn.Module) -> None:
    for layer in model.modules():
        checkpoint_scale = getattr(layer, "_nrl_fp8_checkpoint_scale", None)
        if checkpoint_scale is not None:
            layer.weight_scale_inv.data = checkpoint_scale


def process_weights_after_loading(self, layer) -> None:
    """This function is used to process the weights after loading for a Linear layer.

    Compared to the original process_weights_after_loading in vllm, we avoid re-registering
    Parameter objects so their identity (and weight_loader attribute) survives for refit.

    Updated for vLLM 0.25, which moved the block-quant weight processing into the
    fp8_linear kernel classes (Fp8BlockScaledMMLinearKernel and subclasses) and keeps
    the block scale under the ``weight_scale_inv`` name (the forward path reads
    ``weight_scale_inv``, not ``weight_scale``).
    """
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        process_fp8_weight_block_strategy,
    )

    assert self.block_quant and self.quant_config.is_checkpoint_fp8_serialized
    assert self.quant_config.activation_scheme == "dynamic"

    weight, weight_scale = process_fp8_weight_block_strategy(
        layer.weight, layer.weight_scale_inv
    )
    # Preserve Parameter identity (and weight_loader) for refit, and prefer
    # in-place copies over .data rebinding once the processed layout is
    # stable: this runs on every refit, and rebinding every linear layer's
    # weight/scale to fresh allocations each step slowly fragments GPU
    # memory until CuMemAllocator wake_up OOMs (observed as
    # "CUDA Error: out of memory at csrc/cumem_allocator.cpp" ~75 steps
    # into fp8-rollouts runs). The first call may change shapes (layout
    # transforms), so fall back to rebinding then.
    if (
        layer.weight.data.shape == weight.shape
        and layer.weight.data.dtype == weight.dtype
    ):
        if layer.weight.data.data_ptr() != weight.data_ptr():
            layer.weight.data.copy_(weight)
    else:
        layer.weight.data = weight.data
    if (
        layer.weight_scale_inv.data.shape == weight_scale.shape
        and layer.weight_scale_inv.data.dtype == weight_scale.dtype
    ):
        if layer.weight_scale_inv.data.data_ptr() != weight_scale.data_ptr():
            layer.weight_scale_inv.data.copy_(weight_scale)
    else:
        layer.weight_scale_inv.data = weight_scale.data

    maybe_post_process_fp8_weight_block(layer)

    # vLLM's apply() forward pass accesses layer.input_scale when block_quant=True.
    # The original process_weights_after_loading sets input_scale = None for dynamic activation
    # with block quantization. We must do the same to avoid AttributeError.
    if not hasattr(layer, "input_scale"):
        layer.input_scale = None


def route_mxfp8_linear_post_load(
    vllm_process_weights_after_loading: Callable[[Any, Any], None],
) -> Callable[[Any, Any], None]:
    """Send MXFP8 linears to NeMo-RL's post-load and other formats to vLLM's.

    vLLM uses one ModelOptLinearMethod for every ModelOpt linear format, so the
    MXFP8 refit post-load cannot replace the method outright.
    """

    def process_weights_after_loading(self, layer) -> None:
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Static,
        )

        if self.spec.weight == kMxfp8Static:
            process_weights_after_loading_mxfp8_linear(self, layer)
        else:
            vllm_process_weights_after_loading(self, layer)

    return process_weights_after_loading


def process_weights_after_loading_mxfp8_linear(self, layer) -> None:
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        swizzle_mxfp8_scale,
    )
    from vllm.model_executor.parameter import ModelWeightParameter

    if layer.weight.ndim != 2:
        raise ValueError(
            f"MXFP8 linear layer weight must be 2D, but got {layer.weight.ndim}D"
        )

    backend = getattr(self, "backend", None)
    if backend is not None:
        try:
            from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
                Mxfp8LinearBackend,
            )
        except ImportError:
            if "FLASHINFER_CUTLASS" not in str(backend):
                raise AssertionError(
                    f"Unsupported MXFP8 linear backend for refit: {backend}"
                )
        else:
            assert backend == Mxfp8LinearBackend.FLASHINFER_CUTLASS
    else:
        kernel = getattr(self, "kernel", None)
        kernel_name = type(kernel).__name__ if kernel is not None else None
        # Under auto, CuTe-DSL is demoted to CUTLASS; TRTLLM requires explicit selection.
        if _is_flashinfer_mxfp8_linear_kernel(
            kernel, "FlashInferCutedslMxfp8LinearKernel"
        ):
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
            if vllm_config is None:
                # Defaulting to "auto" here would silently demote an explicit
                # flashinfer_cutedsl selection to CUTLASS.
                raise RuntimeError(
                    "process_weights_after_loading_mxfp8_linear requires "
                    "set_current_vllm_config to resolve kernel_config.linear_backend"
                )
            if vllm_config.kernel_config.linear_backend == "auto":
                from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
                    FlashInferCutlassMxfp8LinearKernel,
                )

                kernel = FlashInferCutlassMxfp8LinearKernel(kernel.config)
                self.kernel = kernel
                kernel_name = type(kernel).__name__
                logger.warning_once(
                    "NeMo-RL MXFP8 refit keeps FlashInfer CUTLASS as the default "
                    "linear backend. Set linear_backend=flashinfer_cutedsl to "
                    "select vLLM's CuTe-DSL kernel explicitly."
                )

        if uses_native_mxfp8_linear_refit(layer):
            runtime = getattr(layer, "_nrl_mxfp8_runtime_parameters", None)
            if runtime is not None:
                runtime_kernel, runtime_weight, runtime_scale = runtime
                if (
                    runtime_kernel is type(kernel)
                    and runtime_weight() is layer.weight
                    and runtime_scale() is layer.weight_scale
                ):
                    return

            kernel.process_weights_after_loading(layer)
            if runtime is None:
                layer._nrl_mxfp8_runtime_parameters = (
                    type(kernel),
                    weakref.ref(layer.weight),
                    weakref.ref(layer.weight_scale),
                )
            return

        if not _is_flashinfer_mxfp8_linear_kernel(
            kernel, "FlashInferCutlassMxfp8LinearKernel"
        ):
            raise AssertionError(
                f"Unsupported MXFP8 linear kernel for refit: {kernel_name}"
            )

    weight = layer.weight.data  # [N, K]
    N, K = weight.shape

    first_load = not hasattr(layer, "weight_scale_from_checkpoint")
    if first_load:
        layer.weight_scale_from_checkpoint = ModelWeightParameter(
            data=layer.weight_scale.data,
            input_dim=1,
            output_dim=0,
            weight_loader=layer.weight_scale.weight_loader,
        )
        layer.register_parameter(
            "weight_scale_from_checkpoint", layer.weight_scale_from_checkpoint
        )
        weight_scale = layer.weight_scale.data
    else:
        weight_scale = layer.weight_scale_from_checkpoint.data

    scale_k = K // 32
    weight_scale_2d = weight_scale[:N, :scale_k].contiguous()
    weight_scale_swizzled = swizzle_mxfp8_scale(weight_scale_2d, M=N, K=K)
    # The checkpoint parameter aliases the original storage on first load.
    # Install separate runtime storage before writing the swizzled scale.
    assign_or_replace_parameter(
        layer,
        "weight_scale",
        weight_scale_swizzled,
        force_replace=first_load,
    )


def create_weights_mxfp8_moe(
    self,
    layer: RoutedExperts,
    num_experts: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    params_dtype: torch.dtype,
    **extra_weight_attrs,
):
    """Create ModelOpt MXFP8 MoE weights without assigning read-only vLLM attrs.

    Keep vLLM's allocation behavior while preserving the checkpoint layout
    required by repeated refits.
    """
    # vLLM 0.25 moved FusedMoeWeightScaleSupported out of fused_moe.layer;
    # it is re-exported from the fused_moe package.
    from vllm.model_executor.layers.fused_moe import (
        FusedMoeWeightScaleSupported,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
        MXFP8_SCALE_DTYPE,
        MXFP8_VALUE_DTYPE,
    )
    from vllm.model_executor.parameter import ModelWeightParameter
    from vllm.model_executor.utils import set_weight_attrs

    assert layer.intermediate_size_per_partition == intermediate_size_per_partition
    assert layer.hidden_size == hidden_size
    layer.orig_dtype = params_dtype
    if hidden_size % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(
            f"MXFP8 MoE requires hidden_size divisible by {MXFP8_BLOCK_SIZE}, "
            f"got {hidden_size}."
        )
    if intermediate_size_per_partition % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(
            "MXFP8 MoE requires intermediate_size_per_partition divisible by "
            f"{MXFP8_BLOCK_SIZE}, got {intermediate_size_per_partition}."
        )

    layer.num_experts = num_experts
    weight_loader = extra_weight_attrs.get("weight_loader")
    w13_num_shards = 2 if self.moe.is_act_and_mul else 1

    w13_weight = ModelWeightParameter(
        data=torch.empty(
            num_experts,
            w13_num_shards * intermediate_size_per_partition,
            hidden_size,
            dtype=MXFP8_VALUE_DTYPE,
        ),
        input_dim=2,
        output_dim=1,
        weight_loader=weight_loader,
    )
    layer.register_parameter("w13_weight", w13_weight)

    w2_weight = ModelWeightParameter(
        data=torch.empty(
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            dtype=MXFP8_VALUE_DTYPE,
        ),
        input_dim=2,
        output_dim=1,
        weight_loader=weight_loader,
    )
    layer.register_parameter("w2_weight", w2_weight)

    w13_weight_scale = ModelWeightParameter(
        data=torch.empty(
            num_experts,
            w13_num_shards * intermediate_size_per_partition,
            hidden_size // MXFP8_BLOCK_SIZE,
            dtype=MXFP8_SCALE_DTYPE,
        ),
        input_dim=2,
        output_dim=1,
        weight_loader=weight_loader,
    )
    layer.register_parameter("w13_weight_scale", w13_weight_scale)

    w2_weight_scale = ModelWeightParameter(
        data=torch.empty(
            num_experts,
            hidden_size,
            intermediate_size_per_partition // MXFP8_BLOCK_SIZE,
            dtype=MXFP8_SCALE_DTYPE,
        ),
        input_dim=2,
        output_dim=1,
        weight_loader=weight_loader,
    )
    layer.register_parameter("w2_weight_scale", w2_weight_scale)

    set_weight_attrs(
        layer.w13_weight_scale,
        {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value},
    )
    set_weight_attrs(
        layer.w2_weight_scale,
        {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value},
    )


def process_weights_after_loading_moe(self, layer) -> None:
    """This function is used to process the weights after loading for a FusedMoE layer.

    Preserve parameter storage when the converted layout is compatible, and retain
    weight_loader when the backend requires a different shape or dtype.

    Updated for vLLM >= 0.25, which passes a RoutedExperts module as `layer` and
    sets up the MoE kernel via make_fp8_moe_kernel(routing_tables=...); 0.29
    dropped the kernel factory's `layer=` kwarg.
    """
    from vllm.model_executor.layers.quantization.fp8 import (
        convert_to_fp8_moe_kernel_format,
    )

    w13 = layer.w13_weight.data
    w2 = layer.w2_weight.data
    w13_scale = getattr(layer, f"w13_{self.weight_scale_name}").data
    w2_scale = getattr(layer, f"w2_{self.weight_scale_name}").data
    w13_input_scale = layer.w13_input_scale
    w2_input_scale = layer.w2_input_scale

    # Use vLLM's backend-specific weight conversion (handles deepgemm,
    # flashinfer, triton, etc. based on self.fp8_backend).
    w13, w2, w13_scale, w2_scale = convert_to_fp8_moe_kernel_format(
        fp8_backend=self.fp8_backend,
        layer=layer,
        w13=w13,
        w2=w2,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
        w13_input_scale=w13_input_scale,
        w2_input_scale=w2_input_scale,
    )

    converted_weights = (
        ("w13_weight", w13),
        ("w2_weight", w2),
        (f"w13_{self.weight_scale_name}", w13_scale),
        (f"w2_{self.weight_scale_name}", w2_scale),
    )
    is_deepseek_v4 = fp8.config().is_deepseek_v4
    if not is_deepseek_v4:
        for name, converted_weight in converted_weights:
            parameter = getattr(layer, name)
            if (
                parameter.shape != converted_weight.shape
                or parameter.dtype != converted_weight.dtype
            ):
                raise ValueError(
                    f"FP8 MoE refit does not support {name} layout changes with this model/backend"
                )
    for name, converted_weight in converted_weights:
        if is_deepseek_v4:
            replace_parameter(layer, name, converted_weight)
        else:
            getattr(layer, name).copy_(converted_weight)

    # Set up the MoE kernel on initial load only (same as upstream _setup_kernel
    # but without replace_parameter). Gate on is None, not hasattr, because
    # FusedMoEMethodBase.__init__ always sets moe_kernel=None. Also skips refit
    # calls (finalize_layerwise_reload) which lack set_current_vllm_config context.
    self.moe_quant_config = self.get_fused_moe_quant_config(layer)
    if self.moe_quant_config and self.moe_kernel is None:
        from vllm.model_executor.layers.quantization.fp8 import make_fp8_moe_kernel

        assert self.experts_cls is not None
        self.moe_kernel = make_fp8_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            fp8_backend=self.fp8_backend,
            experts_cls=self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )


def _mxfp8_moe_row_permutations(
    layer,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    is_gated: bool,
    epilogue_tile_m: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Composed row-index permutations for the batched TRTLLM MoE shuffle.

    shuffle_matrix_a / shuffle_matrix_sf_a and reorder_rows_for_gated_act_gemm
    are input-independent row permutations (and the sf row indices equal the
    weight row indices for the same row count), so composing the indices once
    reproduces the per-expert call sequence as a single gather per tensor.
    Cached on the layer as CPU tensors; device copies are made per call because
    tensors allocated while vLLM loads the model land in the sleep-mode weights
    pool, whose contents are discarded at sleep_level=2.
    """
    perm_w13 = getattr(layer, "_mxfp8_shuffle_perm_w13", None)
    perm_w2 = getattr(layer, "_mxfp8_shuffle_perm_w2", None)
    if perm_w13 is None or perm_w2 is None:
        from flashinfer.fused_moe.core import (
            get_reorder_rows_for_gated_act_gemm_row_indices,
        )
        from flashinfer.utils import get_shuffle_matrix_a_row_indices

        perm_w13 = get_shuffle_matrix_a_row_indices(w13_weight[0], epilogue_tile_m)
        if is_gated:
            reorder = get_reorder_rows_for_gated_act_gemm_row_indices(w13_weight[0])
            perm_w13 = reorder[perm_w13]
        perm_w2 = get_shuffle_matrix_a_row_indices(w2_weight[0], epilogue_tile_m)
        layer._mxfp8_shuffle_perm_w13 = perm_w13
        layer._mxfp8_shuffle_perm_w2 = perm_w2
    device = w13_weight.device
    return perm_w13.to(device), perm_w2.to(device)


def _shuffle_mxfp8_moe_batched(
    layer,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    is_gated: bool,
    epilogue_tile_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the TRTLLM row shuffles as one batched gather per stacked tensor.

    Bit-identical to the per-expert loop (`_shuffle_mxfp8_moe_per_expert`):
    the row gathers run as a single dim-1 index_select over the whole
    [E, M, K] tensor and the scale swizzle as one 3D block_scale_interleave,
    whose flat output equals the stacked per-expert 2D outputs. Gathers write
    into temporary buffers; callers copy_ into the persistent
    destinations (w13/w2 weights may alias their own gather source).
    """
    from flashinfer import block_scale_interleave
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_SCALE_DTYPE,
        MXFP8_VALUE_DTYPE,
    )

    perm_w13, perm_w2 = _mxfp8_moe_row_permutations(
        layer, w13_weight, w2_weight, is_gated, epilogue_tile_m
    )
    num_experts = w13_weight.shape[0]

    w13_u8 = w13_weight.view(torch.uint8)
    w2_u8 = w2_weight.view(torch.uint8)
    w13_shuffled = torch.index_select(w13_u8, 1, perm_w13)
    w2_shuffled = torch.index_select(w2_u8, 1, perm_w2)

    w13_sf_u8 = pad_flashinfer_scale_k(w13_scale.view(torch.uint8))
    w2_sf_u8 = pad_flashinfer_scale_k(w2_scale.view(torch.uint8))
    # Same constraint shuffle_matrix_sf_a asserts on the per-expert path.
    assert w13_sf_u8.shape[1] % 128 == 0 and w2_sf_u8.shape[1] % 128 == 0
    w13_sf_gathered = torch.index_select(w13_sf_u8, 1, perm_w13)
    w2_sf_gathered = torch.index_select(w2_sf_u8, 1, perm_w2)
    w13_scale_shuffled = (
        block_scale_interleave(w13_sf_gathered)
        .view(MXFP8_SCALE_DTYPE)
        .view(num_experts, -1)
    )
    w2_scale_shuffled = (
        block_scale_interleave(w2_sf_gathered)
        .view(MXFP8_SCALE_DTYPE)
        .view(num_experts, -1)
    )
    return (
        w13_shuffled.view(MXFP8_VALUE_DTYPE),
        w2_shuffled.view(MXFP8_VALUE_DTYPE),
        w13_scale_shuffled,
        w2_scale_shuffled,
    )


def _shuffle_mxfp8_moe_per_expert(
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    is_gated: bool,
    epilogue_tile_m: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-expert reference shuffle for batched-shuffle parity tests."""
    from flashinfer import (
        reorder_rows_for_gated_act_gemm,
        shuffle_matrix_a,
        shuffle_matrix_sf_a,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_SCALE_DTYPE,
        MXFP8_VALUE_DTYPE,
    )

    num_experts = w13_weight.shape[0]
    w13_rows = w13_weight.shape[1]
    w2_rows = w2_weight.shape[1]
    w13_weight_shuffled = []
    w2_weight_shuffled = []
    w13_scale_shuffled = []
    w2_scale_shuffled = []
    for i in range(num_experts):
        w13_i = w13_weight[i].reshape(w13_rows, -1)
        w13_sf_i = w13_scale[i].reshape(w13_rows, -1)
        if is_gated:
            # Reorder rows for gated activation layout expected by TRTLLM.
            w13_i = reorder_rows_for_gated_act_gemm(w13_i.clone())
            w13_sf_i = reorder_rows_for_gated_act_gemm(w13_sf_i.clone())

        w13_shuffled_i = shuffle_matrix_a(w13_i.view(torch.uint8), epilogue_tile_m)
        w2_shuffled_i = shuffle_matrix_a(
            w2_weight[i].view(torch.uint8), epilogue_tile_m
        )
        w13_weight_shuffled.append(w13_shuffled_i.contiguous().view(MXFP8_VALUE_DTYPE))
        w2_weight_shuffled.append(w2_shuffled_i.contiguous().view(MXFP8_VALUE_DTYPE))
        w13_sf_shuffled_i = shuffle_matrix_sf_a(
            pad_flashinfer_scale_k(w13_sf_i.view(torch.uint8).reshape(w13_rows, -1)),
            epilogue_tile_m,
        )
        w2_sf_shuffled_i = shuffle_matrix_sf_a(
            pad_flashinfer_scale_k(w2_scale[i].view(torch.uint8).reshape(w2_rows, -1)),
            epilogue_tile_m,
        )
        w13_scale_shuffled.append(
            w13_sf_shuffled_i.contiguous().view(MXFP8_SCALE_DTYPE)
        )
        w2_scale_shuffled.append(w2_sf_shuffled_i.contiguous().view(MXFP8_SCALE_DTYPE))

    return (
        torch.stack(w13_weight_shuffled).contiguous(),
        torch.stack(w2_weight_shuffled).contiguous(),
        torch.stack(w13_scale_shuffled).contiguous(),
        torch.stack(w2_scale_shuffled).contiguous(),
    )


def process_weights_after_loading_mxfp8_moe(self, layer) -> None:
    """Shuffle weights and scales into FlashInfer TRTLLM MXFP8 layout."""
    from vllm.model_executor.layers.fused_moe import FusedMoeWeightScaleSupported
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        swap_w13_to_w31,
    )
    from vllm.model_executor.parameter import ModelWeightParameter
    from vllm.model_executor.utils import set_weight_attrs

    if self.mxfp8_backend != Fp8MoeBackend.FLASHINFER_TRTLLM:
        raise NotImplementedError(
            "MXFP8 MoE refit layout conversion only supports FLASHINFER_TRTLLM; "
            f"got {self.mxfp8_backend}."
        )

    epilogue_tile_m = 128
    e8m0_unit_scale = 127
    is_gated = self.moe.is_act_and_mul
    first_load = not hasattr(layer, "w13_weight_scale_from_checkpoint")
    w13_weight = layer.w13_weight.data
    if first_load:
        w13_scale = layer.w13_weight_scale.data
    else:
        w13_scale = layer.w13_weight_scale_from_checkpoint.data
    w2_weight = layer.w2_weight.data
    if first_load:
        w2_scale = layer.w2_weight_scale.data
    else:
        w2_scale = layer.w2_weight_scale_from_checkpoint.data

    unpadded_hidden_size = w13_weight.shape[2]
    unpadded_intermediate_size = w2_weight.shape[2]
    padded_hidden_size, padded_intermediate_size = flashinfer_mxfp8_moe_padding_plan(
        unpadded_hidden_size, unpadded_intermediate_size
    )
    requires_padding = (
        padded_hidden_size != unpadded_hidden_size
        or padded_intermediate_size != unpadded_intermediate_size
    )
    if requires_padding and not self.experts_cls.is_monolithic():
        raise NotImplementedError(
            "Padded FlashInfer TRTLLM MXFP8 MoE requires a monolithic kernel."
        )

    if requires_padding:
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            MXFP8_BLOCK_SIZE,
        )

        w13_weight = pad_w13_intermediate(
            w13_weight,
            padded_intermediate_size,
            is_gated,
        )
        w13_weight = pad_tensor_dim(w13_weight, 2, padded_hidden_size)
        w2_weight = pad_tensor_dim(w2_weight, 1, padded_hidden_size)
        w2_weight = pad_tensor_dim(w2_weight, 2, padded_intermediate_size)
        w13_scale = pad_w13_intermediate(
            w13_scale,
            padded_intermediate_size,
            is_gated,
            e8m0_unit_scale,
        )
        w13_scale = pad_tensor_dim(
            w13_scale,
            2,
            padded_hidden_size // MXFP8_BLOCK_SIZE,
            e8m0_unit_scale,
        )
        w2_scale = pad_tensor_dim(w2_scale, 1, padded_hidden_size, e8m0_unit_scale)
        w2_scale = pad_tensor_dim(
            w2_scale,
            2,
            padded_intermediate_size // MXFP8_BLOCK_SIZE,
            e8m0_unit_scale,
        )

    if is_gated:
        # FI TRTLLM gated kernels use W31 ordering. Model checkpoints store
        # gated projection as W13, so convert once before shuffling.
        w13_weight = swap_w13_to_w31(w13_weight)
        w13_scale = swap_w13_to_w31(w13_scale)

    (
        w13_weight_shuffled,
        w2_weight_shuffled,
        w13_scale_shuffled,
        w2_scale_shuffled,
    ) = _shuffle_mxfp8_moe_batched(
        layer,
        w13_weight,
        w2_weight,
        w13_scale,
        w2_scale,
        is_gated,
        epilogue_tile_m,
    )

    if first_load:
        layer.w13_weight_scale_from_checkpoint = ModelWeightParameter(
            data=layer.w13_weight_scale.data,
            input_dim=2,
            output_dim=1,
            weight_loader=layer.w13_weight_scale.weight_loader,
        )
        layer.w2_weight_scale_from_checkpoint = ModelWeightParameter(
            data=layer.w2_weight_scale.data,
            input_dim=2,
            output_dim=1,
            weight_loader=layer.w2_weight_scale.weight_loader,
        )
        layer.register_parameter(
            "w13_weight_scale_from_checkpoint", layer.w13_weight_scale_from_checkpoint
        )
        layer.register_parameter(
            "w2_weight_scale_from_checkpoint", layer.w2_weight_scale_from_checkpoint
        )
        print(
            f"layer.w13_weight_scale_from_checkpoint shape: {layer.w13_weight_scale_from_checkpoint.data.shape}"
        )
        print(
            f"layer.w2_weight_scale_from_checkpoint shape: {layer.w2_weight_scale_from_checkpoint.data.shape}"
        )
        set_weight_attrs(
            layer.w13_weight_scale_from_checkpoint,
            {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value},
        )
        set_weight_attrs(
            layer.w2_weight_scale_from_checkpoint,
            {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value},
        )

    assign_or_replace_parameter(
        layer,
        "w13_weight_scale",
        w13_scale_shuffled,
        force_replace=first_load,
    )
    assign_or_replace_parameter(
        layer,
        "w2_weight_scale",
        w2_scale_shuffled,
        force_replace=first_load,
    )

    if requires_padding:
        assign_or_replace_parameter(
            layer,
            "w13_weight_for_apply",
            w13_weight_shuffled,
        )
        assign_or_replace_parameter(
            layer,
            "w2_weight_for_apply",
            w2_weight_shuffled,
        )
    else:
        assign_or_replace_parameter(layer, "w13_weight", w13_weight_shuffled)
        assign_or_replace_parameter(layer, "w2_weight", w2_weight_shuffled)

    if self.moe_kernel is None:
        from vllm.model_executor.layers.quantization.fp8 import make_fp8_moe_kernel

        kernel_moe_config = self.moe
        if requires_padding:
            # TRTLLM consumes the padded fields. The logical fields are kept so
            # the patched apply path can pad inputs and trim outputs.
            kernel_moe_config = replace(
                self.moe,
                hidden_dim=padded_hidden_size,
                hidden_dim_unpadded=unpadded_hidden_size,
                intermediate_size=(
                    padded_intermediate_size * self.moe.moe_parallel_config.tp_size
                ),
                intermediate_size_per_partition=padded_intermediate_size,
                intermediate_size_per_partition_unpadded=unpadded_intermediate_size,
            )
        self._mxfp8_kernel_moe_config = kernel_moe_config
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.moe_quant_config is not None
        assert self.experts_cls is not None
        self.moe_kernel = make_fp8_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=kernel_moe_config,
            fp8_backend=self.mxfp8_backend,
            experts_cls=self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )
    else:
        assert self.moe_quant_config is not None
        for kernel_scale, runtime_scale, scale_name in (
            (self.moe_quant_config.w1_scale, layer.w13_weight_scale, "w13"),
            (self.moe_quant_config.w2_scale, layer.w2_weight_scale, "w2"),
        ):
            if kernel_scale is runtime_scale:
                continue
            if kernel_scale.shape != runtime_scale.shape:
                raise RuntimeError(
                    f"MXFP8 MoE {scale_name} runtime scale shape changed from "
                    f"{tuple(kernel_scale.shape)} to {tuple(runtime_scale.shape)}"
                )
            # Keep the storage already captured by the kernel and CUDA Graph.
            kernel_scale.copy_(runtime_scale)


def apply_monolithic_mxfp8_moe(
    self,
    layer,
    x: torch.Tensor,
    router_logits: torch.Tensor,
    input_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply FlashInfer TRTLLM MXFP8 MoE using padded execution tensors."""
    import torch.nn.functional as F

    del input_ids
    assert self.is_monolithic
    assert self.moe_kernel is not None

    kernel_moe_config = getattr(self, "_mxfp8_kernel_moe_config", self.moe)
    unpadded_hidden_size = kernel_moe_config.hidden_dim_unpadded
    padded_hidden_size = kernel_moe_config.hidden_dim
    assert unpadded_hidden_size is not None
    if x.shape[-1] != unpadded_hidden_size:
        raise ValueError(
            f"Expected MXFP8 MoE hidden size {unpadded_hidden_size}, got {x.shape[-1]}."
        )
    x_for_moe = F.pad(x, (0, padded_hidden_size - unpadded_hidden_size))
    w13_weight = getattr(layer, "w13_weight_for_apply", None)
    if w13_weight is None:
        w13_weight = layer.w13_weight
    w2_weight = getattr(layer, "w2_weight_for_apply", None)
    if w2_weight is None:
        w2_weight = layer.w2_weight
    output = self.moe_kernel.apply_monolithic(
        x_for_moe,
        w13_weight,
        w2_weight,
        router_logits,
        activation=layer.activation,
        global_num_experts=layer.global_num_experts,
        expert_map=layer.expert_map,
        apply_router_weight_on_input=layer.apply_router_weight_on_input,
        num_expert_group=layer.num_expert_group,
        topk_group=layer.topk_group,
        e_score_correction_bias=layer.e_score_correction_bias,
        routed_scaling_factor=layer.routed_scaling_factor,
        routing_sink=layer.routing_sink,
    )
    return output[..., :unpadded_hidden_size].contiguous()


def process_weights_after_loading_kv(self, layer) -> None:
    """Modified version of BaseKVCacheMethod.process_weights_after_loading.

    Doesn't delete k_scale, v_scale, q_scale, and prob_scale parameters to allow
    for dynamic updates during refit.

    Ported to vLLM 0.28: the attention layer no longer carries
    ``calculate_kv_scales`` (dynamic per-token-head scales are a KV-cache dtype
    now, see ``kv_cache_uses_per_token_head_scales``), and the fp8 branch keys off
    ``is_quantized_kv_cache`` instead of ``!= "auto"``. Mirrors
    ``BaseKVCacheMethod.process_weights_after_loading`` in
    ``vllm/model_executor/layers/quantization/kv_cache.py`` minus the parameter
    deletion.
    """
    from vllm.platforms import current_platform
    from vllm.v1.kv_cache_interface import (
        is_quantized_kv_cache,
        kv_cache_uses_per_token_head_scales,
    )

    # Per-token-head quantized KV cache: scales are computed dynamically per
    # (token, head) in the kernel at cache-write time. Nothing to refit here.
    if kv_cache_uses_per_token_head_scales(layer.kv_cache_dtype):
        layer._k_scale.copy_(1.0)
        layer._v_scale.copy_(1.0)
        layer._k_scale_float = 1.0
        layer._v_scale_float = 1.0
        return

    # If the kv-cache is not quantized, we enforce the k/v_scale to be 1.0
    # regardless whether the kv-scale is available in the checkpoint.
    if is_quantized_kv_cache(layer.kv_cache_dtype):
        if layer.k_scale > 0.0 and layer.v_scale > 0.0:
            # We prefer to use separate k_scale and v_scale if present
            k_scale = layer.k_scale.to("cpu").tolist()
            v_scale = layer.v_scale.to("cpu").tolist()
            if current_platform.is_fp8_fnuz():
                k_scale *= 2
                v_scale *= 2
        elif layer.k_scale < 0.0 and layer.v_scale < 0.0:
            # If no scales were loaded (both scales are invalid negative
            # values), use the default value of 1.0
            k_scale = 1.0
            v_scale = 1.0
        else:
            # If we find a single kv_scale in the checkpoint, we remap
            # kv_scale to k_scale during weight loading, and duplicate
            # k_scale to v_scale here
            assert layer.k_scale > 0.0
            scale_to_duplicate = max(layer.k_scale, layer.v_scale)
            k_scale = scale_to_duplicate.to("cpu").tolist()
            v_scale = scale_to_duplicate.to("cpu").tolist()
            if current_platform.is_fp8_fnuz():
                k_scale *= 2
                v_scale *= 2

        if not isinstance(k_scale, float) or not isinstance(v_scale, float):
            raise ValueError("Only support per-tensor scaling factor for fp8 KV cache")

        if layer.q_scale < 0.0:
            layer._q_scale.copy_(k_scale)
            layer._q_scale_float = k_scale

        # These are used in the final Attention.forward()
        layer._k_scale.copy_(k_scale)
        layer._v_scale.copy_(v_scale)
        layer._k_scale_float = k_scale
        layer._v_scale_float = v_scale
        # vLLM 0.28 also keeps host copies for the AITER fused kernels; the
        # buffers exist on every platform, so keep them in sync on refit too.
        if hasattr(layer, "_k_scale_cpu"):
            layer._k_scale_cpu.fill_(k_scale)
            layer._v_scale_cpu.fill_(v_scale)

    if layer.q_scale > 0.0:
        q_scale = layer.q_scale
        if current_platform.is_fp8_fnuz():
            q_scale *= 2
    else:
        q_scale = 1.0
    if layer.prob_scale > 0.0:
        prob_scale = layer.prob_scale
        if current_platform.is_fp8_fnuz():
            prob_scale *= 2
    else:
        prob_scale = 1.0

    is_singleton_float = lambda x: (
        isinstance(x, float)
        or isinstance(x, torch.Tensor)
        and x.numel() == 1
        and x.is_floating_point()
    )
    if not is_singleton_float(q_scale) or not is_singleton_float(prob_scale):
        raise ValueError(
            "Only support per-tensor scaling factorfor fp8-quantized Q/prob"
        )

    # These are used in the final Attention.forward()
    layer._q_scale.copy_(q_scale)
    layer._q_scale_float = (
        q_scale.item() if isinstance(q_scale, torch.Tensor) else q_scale
    )

    layer._prob_scale.copy_(prob_scale)

    # IMPORTANT: We DON'T delete the parameters here to allow for dynamic updates
    # Original code deleted: layer.k_scale, layer.v_scale, layer.q_scale, layer.prob_scale


@triton.jit
def _per_token_group_quant_fp8(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    group_size,
    # Num columns of y
    y_num_columns,
    y_row_stride,
    # Avoid to divide zero
    eps,
    # Information for float8
    fp8_min,
    fp8_max,
    # Meta-parameters
    BLOCK: tl.constexpr,
):
    groups_per_row = y_num_columns // group_size

    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    row = g_id // groups_per_row
    row_g_id = g_id % groups_per_row

    y_ptr += (row * y_row_stride) + (row_g_id * group_size)
    y_q_ptr += g_id * group_size
    y_s_ptr += g_id

    cols = tl.arange(0, BLOCK)  # N <= BLOCK
    mask = cols < group_size

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # Quant
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)

    # pow2_scale
    inv_scale = fp8_max / _absmax
    exponent = tl.floor(tl.log2(inv_scale))
    # exponent is an integer
    exponent = tl.minimum(exponent, 126.0)

    # after rounding to exponent, round back to floating
    inv_scale_pow2 = tl.exp2(exponent)

    is_nan = inv_scale_pow2 != inv_scale_pow2
    is_inf = (inv_scale_pow2 == 1.0 / 0.0) | (inv_scale_pow2 == -1.0 / 0.0)

    # If the value is NaN or infinity, default it to 1.0,
    # otherwise keep its original value.
    inv_scale_pow2 = tl.where(is_nan | is_inf, 1.0, inv_scale_pow2)
    # finally uninverse
    y_s = 1.0 / inv_scale_pow2

    y_q = tl.clamp(y / y_s, fp8_min, fp8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


@triton.jit
def _per_token_group_quant_fp8_colmajor(
    # Pointers to inputs and output
    y_ptr,
    y_q_ptr,
    y_s_ptr,
    group_size,
    # Num columns of y
    y_num_columns,
    y_row_stride,
    # Stride from one column to the next of y_s
    y_s_col_stride,
    # Avoid to divide zero
    eps,
    # Information for float8
    fp8_min,
    fp8_max,
    # Meta-parameters
    BLOCK: tl.constexpr,
):
    groups_per_row = y_num_columns // group_size

    # Map the program id to the row of X and Y it should compute.
    g_id = tl.program_id(0)
    row = g_id // groups_per_row
    row_g_id = g_id % groups_per_row

    y_ptr += (row * y_row_stride) + (row_g_id * group_size)
    y_q_ptr += g_id * group_size

    # Convert g_id the flattened block coordinate to 2D so we can index
    # into the output y_scales matrix
    blocks_per_row = y_num_columns // group_size
    scale_col = g_id % blocks_per_row
    scale_row = g_id // blocks_per_row
    y_s_ptr += scale_col * y_s_col_stride + scale_row

    cols = tl.arange(0, BLOCK)  # group_size <= BLOCK
    mask = cols < group_size

    y = tl.load(y_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    _absmax = tl.maximum(tl.max(tl.abs(y)), eps)

    # Quant pow2_scale:
    inv_scale = fp8_max / _absmax
    # calculate the nearest pow2 integer
    exponent = tl.floor(tl.log2(inv_scale))
    exponent = tl.minimum(exponent, 126.0)
    # round inv_scale to the nearest pow2 with the exp we just calculated
    inv_scale_pow2 = tl.exp2(exponent)
    # If the value is NaN or infinity, default it to 1.0,
    # otherwise keep its original value.
    is_nan = inv_scale_pow2 != inv_scale_pow2
    is_inf = (inv_scale_pow2 == float("inf")) | (inv_scale_pow2 == float("-inf"))
    inv_scale_pow2 = tl.where(is_nan | is_inf, 1.0, inv_scale_pow2)
    # finally uninverse
    y_s = 1.0 / inv_scale_pow2

    y_q = tl.clamp(y / y_s, fp8_min, fp8_max).to(y_q_ptr.dtype.element_ty)

    tl.store(y_q_ptr + cols, y_q, mask=mask)
    tl.store(y_s_ptr, y_s)


def checked_per_token_group_quant_fp8(
    vllm_per_token_group_quant_fp8: Callable[..., tuple[torch.Tensor, torch.Tensor]],
) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    """VLLM's ``per_token_group_quant_fp8``, refusing to run without pow2 scales on.

    vLLM's function launches the kernels above, which ``use_pow2_activation_scales``
    swaps in, so a process without the pow2 config would quantize with them anyway.
    """

    def per_token_group_quant_fp8(
        *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = fp8.config()
        assert cfg is not None and cfg.use_activation_pow2_scale
        return vllm_per_token_group_quant_fp8(*args, **kwargs)

    return per_token_group_quant_fp8
