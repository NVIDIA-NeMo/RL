# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import os
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, get_args

import nemo_rl_vllm_plugin
import torch
from accelerate import init_empty_weights
from nemo_rl_vllm_plugin import envs
from nemo_rl_vllm_plugin import fp8 as fp8_plugin
from nemo_rl_vllm_plugin.actor import forward_env_vars_to_ray_workers
from nemo_rl_vllm_plugin.fp8 import FP8Config
from nemo_rl_vllm_plugin.fp8_refit import uses_native_mxfp8_linear_refit
from transformers import AutoConfig, AutoModel, DeepseekV3Config, PretrainedConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase

from nemo_rl.models.generation.vllm.config import resolve_vllm_kv_cache_dtype
from nemo_rl.models.generation.vllm.quantization.fp8_train_utils import (
    MXFP8_SCALE_SUFFIX,
    canonicalize_mxfp8_refit_output,
)
from nemo_rl.models.generation.vllm.quantization.utils import (
    resolve_module_from_param_name,
)
from nemo_rl.models.generation.vllm.utils import is_grouped_moe_expert_weight_name

logger = init_logger(__name__)

FP8_BLOCK_QUANT_KWARGS = {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "weight_block_size": [128, 128],
}

MXFP8_BLOCK_QUANT_KWARGS = {
    "quant_method": "modelopt",
    "quant_algo": "MXFP8",
}

DEFAULT_QUANTIZATION_IGNORED_LAYERS = ("lm_head",)
_MXFP8_CHECKPOINT_SCALE_SUFFIX = "_scale_from_checkpoint"


@dataclass()
class FP8State:
    # A cache of fp8 parameter names, we can check this cache to see if a
    # param name corresponds to a fp8 weight
    seen_params: set = field(default_factory=lambda: set())
    fp8_param_names: set = field(default_factory=lambda: set())
    # Full refit manifest names from prepare_refit_info. load_weights receives
    # transfer batches split by buffer size, so a weight and its
    # *_scale_from_checkpoint entry may arrive in different batches; presence
    # must be validated against the full manifest, not the current batch.
    refit_manifest_names: set | None = None


# Global FP8 state that holds runtime fp8 objects
fp8_state: FP8State = FP8State()


def serialize_fp8_config() -> dict[str, Any] | None:
    config = fp8_plugin.config()
    return None if config is None else asdict(config)


def install_fp8_config(config: dict[str, Any] | None) -> None:
    if config is None:
        return
    fp8_plugin.current = FP8Config(**config)


def set_refit_manifest_names(names: set[str] | None) -> None:
    fp8_state.refit_manifest_names = names


def _get_fp8_parameter_names(config: PretrainedConfig) -> list[str]:
    """Enumerate model parameters without loading pretrained weights."""
    try:
        with init_empty_weights():
            model = AutoModel.from_config(config, trust_remote_code=True)
    except KeyError as exc:
        if config.model_type != "deepseek_v3" or exc.args != ("type",):
            raise
        # Moonlight's remote _init_rope still expects rope_scaling["type"].
        # Fall back only for that incompatibility; working remote models keep
        # their original parameter names, including unfused expert weights.
        logger.warning(
            "Remote DeepSeek V3 model construction failed with %r; using the "
            "native model to enumerate FP8 parameter names.",
            exc,
        )
        native_config = DeepseekV3Config.from_dict(config.to_dict())
        with init_empty_weights():
            model = AutoModel.from_config(native_config, trust_remote_code=False)
    return [name for name, _ in model.named_parameters()]


def _install_in_vllm_processes(fp8_config: FP8Config) -> None:
    """Make every vLLM process this actor starts refit with ``fp8_config``.

    The plugin applies the fp8 refit changes in every vLLM process from
    ``NRL_VLLM_FP8_CONFIG``: EngineCore inherits the env var, and vLLM copies it to
    its Ray workers. vLLM may already have loaded its plugins in this process, which
    runs the engine itself when TP=1, so ``register()`` runs again here.
    """
    fp8_plugin.current = fp8_config
    os.environ[envs.FP8_CONFIG] = fp8_config.to_env()
    forward_env_vars_to_ray_workers([envs.FP8_CONFIG])
    nemo_rl_vllm_plugin.register()


def init_fp8(vllm_cfg, model_name, model_parallel_size):
    # Determine if we're using FP8 weights based on precision setting
    use_fp8_weights = vllm_cfg.get("precision") == "fp8"
    if vllm_cfg.get("is_mx") and not use_fp8_weights:
        raise ValueError("is_mx=True requires precision='fp8'")
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    kv_cache_dtype = resolve_vllm_kv_cache_dtype(vllm_cfg)
    if kv_cache_dtype == "fp8_per_token_head":
        # vLLM is an optional dependency outside generation workers.
        from vllm.config.cache import CacheDType

        if kv_cache_dtype not in get_args(CacheDType):
            raise ValueError(
                "fp8_per_token_head requires vLLM with fp8_per_token_head support"
            )

    # Validate configuration: kv_cache_dtype
    supported_kv_cache_dtypes = [
        "auto",
        "fp8",
        "fp8_e4m3",
        "fp8_ds_mla",
        "fp8_per_token_head",
    ]
    if kv_cache_dtype not in supported_kv_cache_dtypes:
        raise ValueError(
            f"kv_cache_dtype must be one of {supported_kv_cache_dtypes}, but got {kv_cache_dtype}"
        )

    # Sparse MLA canonicalizes every quantized cache to fp8_ds_mla inside the
    # worker. Reject spellings that would make the driver try to synchronize
    # per-tensor k/v scales that the realized DeepSeek V4 cache cannot consume.
    if (
        getattr(config, "model_type", None) == "deepseek_v4"
        and kv_cache_dtype.startswith("fp8")
        and kv_cache_dtype != "fp8_ds_mla"
    ):
        raise ValueError(
            "DeepSeek V4 requires kv_cache_dtype='fp8_ds_mla' when using an "
            f"FP8 KV cache, but got {kv_cache_dtype!r}."
        )

    # Validate configuration: kv_cache_dtype=fp8 requires precision=fp8
    if kv_cache_dtype.startswith("fp8") and not use_fp8_weights:
        raise ValueError(
            f"kv_cache_dtype='{kv_cache_dtype}' requires precision='fp8'. "
            "FP8 KV cache can only be used together with FP8 model weights."
        )

    if use_fp8_weights:
        is_mx = bool(vllm_cfg.get("is_mx"))
    else:
        is_mx = False
    quantization_ignore_patterns = vllm_cfg.get("quantization_ignore_patterns")
    if quantization_ignore_patterns is not None:
        if not is_mx:
            raise ValueError("quantization_ignore_patterns requires is_mx=True")
        if isinstance(quantization_ignore_patterns, (str, bytes)) or not isinstance(
            quantization_ignore_patterns, Sequence
        ):
            raise ValueError("quantization_ignore_patterns must be a list of strings")
        if any(
            not isinstance(pattern, str) or not pattern.strip()
            for pattern in quantization_ignore_patterns
        ):
            raise ValueError(
                "quantization_ignore_patterns must contain non-empty strings"
            )
        quantization_ignore_patterns = [
            pattern.strip() for pattern in quantization_ignore_patterns
        ]

    num_first_layers_in_bf16 = vllm_cfg.get("num_first_layers_in_bf16", 0)
    num_last_layers_in_bf16 = vllm_cfg.get("num_last_layers_in_bf16", 0)
    get_text_config = getattr(config, "get_text_config", None)
    text_config = (
        get_text_config()
        if callable(get_text_config)
        else getattr(config, "text_config", config)
    )
    num_hidden_layers = text_config.num_hidden_layers
    for field_name, value in (
        ("num_first_layers_in_bf16", num_first_layers_in_bf16),
        ("num_last_layers_in_bf16", num_last_layers_in_bf16),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{field_name} must be an integer")
        if not 0 <= value <= num_hidden_layers:
            raise ValueError(
                f"{field_name} must be between 0 and {num_hidden_layers}, got {value}"
            )

    fp8_config_kwargs = {
        "num_first_layers_in_bf16": num_first_layers_in_bf16,
        "num_last_layers_in_bf16": num_last_layers_in_bf16,
        "model_parallel_size": model_parallel_size,
        "kv_cache_dtype": kv_cache_dtype,
        "use_fp8_weights": use_fp8_weights,
        "is_deepseek_v4": getattr(config, "model_type", None) == "deepseek_v4",
        "refit_with_reload_api": bool(vllm_cfg.get("refit_with_reload_api")),
    }
    if is_mx:
        fp8_config_kwargs["is_mx"] = True
        fp8_config_kwargs["refit_prequantize"] = bool(vllm_cfg.get("refit_prequantize"))
        if vllm_cfg.get("pow2_weight_scaling_factors") is False:
            raise ValueError("only pow2 weight scaling factors are supported for MXFP8")
        if vllm_cfg.get("pow2_activation_scaling_factors") is False:
            raise ValueError(
                "only pow2 activation scaling factors are supported for MXFP8"
            )
    else:
        fp8_config_kwargs["is_mx"] = False
        fp8_config_kwargs["use_weight_pow2_scale"] = vllm_cfg.get(
            "pow2_weight_scaling_factors", False
        )
        if vllm_cfg.get("pow2_activation_scaling_factors"):
            raise ValueError(
                "pow2_activation_scaling_factors=True has no effect with vLLM's CUDA "
                "activation quantization; unset it"
            )
    fp8_config = FP8Config(**fp8_config_kwargs)

    # Keep existing DeepGEMM behavior unless a recipe explicitly opts into E8M0.
    if vllm_cfg.get("use_deep_gemm", False) and not is_mx:
        os.environ["VLLM_USE_DEEP_GEMM"] = "1"
        os.environ.setdefault("VLLM_USE_DEEP_GEMM_E8M0", "0")

    _install_in_vllm_processes(fp8_config)

    # create fp8 kwargs for vllm's LLM(...)
    if fp8_config.is_mx:
        fp8_block_quant_kwargs = dict(MXFP8_BLOCK_QUANT_KWARGS)
    else:
        fp8_block_quant_kwargs = dict(FP8_BLOCK_QUANT_KWARGS)
    if num_first_layers_in_bf16 > 0 or num_last_layers_in_bf16 > 0:
        param_names = _get_fp8_parameter_names(config)

        bf16_params = []
        if num_first_layers_in_bf16 > 0:
            layers = [l for l in range(num_first_layers_in_bf16)]
            bf16_params.extend(_get_params_in_layers(param_names, layers))

        if num_last_layers_in_bf16 > 0:
            layers = [
                l
                for l in range(
                    num_hidden_layers - num_last_layers_in_bf16,
                    num_hidden_layers,
                )
            ]
            bf16_params.extend(_get_params_in_layers(param_names, layers))

        fp8_block_quant_kwargs["ignored_layers"] = bf16_params
    quantization_ignored_layer_kws = vllm_cfg.get("quantization_ignored_layer_kws")
    if "quantization_ignored_layer_kws" in vllm_cfg:
        warnings.warn(
            "quantization_ignored_layer_kws is deprecated in NeMo RL 0.8; "
            "use quantization_ignore_patterns instead.",
            DeprecationWarning,
            stacklevel=2,
        )
    if quantization_ignored_layer_kws:
        param_names = [
            f"model.{name}".removesuffix(".weight").replace(
                "model.backbone.", "backbone."
            )
            for name in _get_fp8_parameter_names(config)
        ]
        ignored_layers = [
            n
            for n in param_names
            if any(p in n for p in quantization_ignored_layer_kws)
        ]
        if "ignored_layers" not in fp8_block_quant_kwargs:
            fp8_block_quant_kwargs["ignored_layers"] = ignored_layers
        else:
            fp8_block_quant_kwargs["ignored_layers"].extend(ignored_layers)
        print("ignored_layers", fp8_block_quant_kwargs["ignored_layers"])

    ignored_layers = fp8_block_quant_kwargs.setdefault("ignored_layers", [])
    ignored_layers.extend(DEFAULT_QUANTIZATION_IGNORED_LAYERS)
    fp8_block_quant_kwargs["ignored_layers"] = list(dict.fromkeys(ignored_layers))
    if quantization_ignore_patterns:
        fp8_block_quant_kwargs.setdefault("ignore", []).extend(
            quantization_ignore_patterns
        )

    if "ignored_layers" in fp8_block_quant_kwargs:
        fp8_block_quant_kwargs.setdefault("ignore", []).extend(
            fp8_block_quant_kwargs["ignored_layers"]
        )
    if "ignore" in fp8_block_quant_kwargs:
        fp8_block_quant_kwargs["ignore"] = list(
            dict.fromkeys(fp8_block_quant_kwargs["ignore"])
        )

    # Return FP8 kwargs (precision=fp8 is required at this point)
    vllm_kwargs = {
        "quantization": "fp8",
        "kv_cache_dtype": kv_cache_dtype,
        "hf_overrides": {"quantization_config": fp8_block_quant_kwargs},
    }
    return vllm_kwargs


def is_fp8_model(vllm_config):
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config

    try:
        from vllm.model_executor.layers.quantization.modelopt import (
            ModelOptMxFp8Config,
        )
    except ImportError:
        quant_config_types = (Fp8Config,)
    else:
        quant_config_types = (Fp8Config, ModelOptMxFp8Config)

    if hasattr(vllm_config, "quant_config") and isinstance(
        vllm_config.quant_config, quant_config_types
    ):
        if isinstance(vllm_config.quant_config, Fp8Config):
            assert vllm_config.quant_config.weight_block_size is not None, (
                "Only block scaling is currently supported in NeMo-RL!"
            )
        return True

    return False


def _get_params_in_layers(param_names, layers):
    layer_templates = []
    for i in layers:
        # Prefixes used by huggingface model transformer layers.
        # We'll use these to match against the parameter names to determine
        # which layer the parameter is in.
        layer_templates.extend(
            [
                f"transformer.h.{i}.",
                f"layers.{i}.",
                f"layer.{i}.",
            ]
        )
    prefixes = [p for p in layer_templates if any(p in n for n in param_names)]
    if len(prefixes) == 0:
        raise ValueError(f"Could not identify layers {layers} for model.")

    params = []
    for name in param_names:
        if (
            any(p in name for p in prefixes)
            and "bias" not in name
            and "layernorm" not in name
        ):
            # Convert the param name into vllm's module name
            # Vllm wraps the model with an extra 'model'
            params.append(
                f"model.{name}".removesuffix(".weight").replace(
                    "model.backbone.", "backbone."
                )
            )
    return params


def get_module_from_param_name(model, name: str):
    """Resolve the vLLM submodule owning an HF-named parameter.

    Walks ``name``'s dotted path through ``model``, remapping fused/renamed
    prefixes via ``packed_modules_mapping`` and ``hf_to_vllm_mapper``, and
    stopping early at a ``RoutedExperts`` (or its owning ``MoERunner``) since
    per-expert path components below that point do not exist as submodules.
    """
    resolution = resolve_module_from_param_name(model, name)
    if resolution is None:
        print(f"Warning: Could not find module for parameter '{name}'.")
        return None
    return resolution.module


def _grouped_expert_weight_name_from_scale(name: str) -> str | None:
    if not name.endswith(MXFP8_SCALE_SUFFIX):
        return None
    weight_name = name.removesuffix(MXFP8_SCALE_SUFFIX)
    return weight_name if is_grouped_moe_expert_weight_name(weight_name) else None


def _require_qwen35_grouped_moe_layout(model_runner: Any, key: str) -> None:
    model_config = getattr(model_runner.vllm_config, "model_config", None)
    architectures = getattr(model_config, "architectures", None) or []
    if not any(arch.startswith("Qwen3_5MoeFor") for arch in architectures):
        raise ValueError(
            f"Prequantized grouped MoE refit for {key!r} requires the validated "
            f"Qwen3.5-MoE gate-then-up layout; got {architectures}. "
            "Set vllm_cfg.refit_prequantize=false for this model."
        )


def _is_fp8_weight(name, model):
    if name not in fp8_state.seen_params:
        fp8_state.seen_params.add(name)
        # Filter out bias params
        if name.endswith("weight") or is_grouped_moe_expert_weight_name(name):
            module = get_module_from_param_name(model, name)
            # We currently only quantize linear layers
            if (
                isinstance(module, LinearBase)
                and module.weight.dtype == torch.float8_e4m3fn
                or (
                    isinstance(module, RoutedExperts)
                    and module.w13_weight.dtype == torch.float8_e4m3fn
                    and module.w2_weight.dtype == torch.float8_e4m3fn
                )
            ):
                fp8_state.fp8_param_names.add(name)
    return name in fp8_state.fp8_param_names


def _is_fp8_grouped_moe_expert(name: str, model: Any) -> bool:
    experts_module = get_module_from_param_name(model, name)
    return (
        isinstance(experts_module, RoutedExperts)
        and experts_module.w13_weight.dtype == torch.float8_e4m3fn
        and experts_module.w2_weight.dtype == torch.float8_e4m3fn
    )


def quantize_mxfp8_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a checkpoint-layout weight for MXFP8 weight loading and refit.

    FlashInfer represents all-zero blocks with E8M0 scale byte 0. Replace those
    scale entries with byte 1 because the TRTLLM kernel does not accept byte 0;
    the represented values remain zero because every quantized value in each
    affected block is zero.
    """
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    value, scale = mxfp8_e4m3_quantize(weight)
    value = value.reshape(weight.shape)
    return canonicalize_mxfp8_refit_output(weight.shape, value, scale)


def get_quantized_weight_iterator(
    weights: Iterable[tuple[str, torch.Tensor]],
    model_runner: Any,
    *,
    refit_with_reload_api: bool,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Convert trainer weights to the checkpoint tensors expected by vLLM."""
    model = model_runner.model
    config = fp8_plugin.config()

    for k, v in weights:
        if (
            config is not None
            and config.is_mx
            and k.endswith(_MXFP8_CHECKPOINT_SCALE_SUFFIX)
        ):
            weight_name = k.removesuffix(_MXFP8_CHECKPOINT_SCALE_SUFFIX)
            module = get_module_from_param_name(model, weight_name)
            if module is not None and uses_native_mxfp8_linear_refit(module):
                yield weight_name + "_scale", v
                continue

        grouped_weight_name = _grouped_expert_weight_name_from_scale(k)
        if grouped_weight_name is not None:
            if config.refit_prequantize and _is_fp8_weight(grouped_weight_name, model):
                _require_qwen35_grouped_moe_layout(model_runner, k)
                yield from _reroute_grouped_moe_expert_scale(k, v)
            else:
                yield k, v
            continue

        # Grouped MoE experts arrive as fused slabs without a ``.weight`` suffix.
        # Prequantized MXFP8 slabs stay fused; BF16 slabs are quantized into
        # per-expert entries so vLLM can load their scales.
        if is_grouped_moe_expert_weight_name(k):
            # Quantize only if vLLM built this layer's experts as FP8. Experts
            # covered by ``ignored_layers`` (num_{first,last}_layers_in_bf16 /
            # quantization_ignored_layer_kws) are built unquantized, with bf16
            # w13/w2 and no ``*_weight_scale_inv`` params, so the per-expert
            # FP8 + scale entries would have nowhere to load. Pass the grouped
            # bf16 slab through instead; vLLM's fused expert mapping loads it
            # directly, same as a bf16 refit.
            if _is_fp8_grouped_moe_expert(k, model):
                if v.dtype == torch.float8_e4m3fn:
                    # Trainer-side prequantized slab: already E4M3 with its
                    # scale streamed separately; pass through untouched.
                    if not config.refit_prequantize:
                        raise ValueError(
                            "MXFP8 E4M3 refit weights require refit_prequantize=true."
                        )
                    _require_qwen35_grouped_moe_layout(model_runner, k)
                    yield k, v
                    continue
                if config.is_mx:
                    yield from _expand_grouped_moe_expert_to_mxfp8(
                        k, v, refit_with_reload_api=refit_with_reload_api
                    )
                else:
                    yield from _expand_grouped_moe_expert_to_fp8(k, v)
            else:
                yield k, v
            continue
        if not _is_fp8_weight(k, model):
            yield k, v
            continue
        if v.dtype == torch.float8_e4m3fn:
            if config.is_mx and not config.refit_prequantize:
                raise ValueError(
                    "MXFP8 E4M3 refit weights require refit_prequantize=true; "
                    "other FP8 trainer scale layouts are not compatible."
                )
            # Transfer batches split by buffer size, so the matching scale may
            # arrive in an earlier or later batch; validate against the full
            # refit manifest rather than materializing this streaming iterator.
            scale_name = k + "_scale_from_checkpoint"
            manifest = fp8_state.refit_manifest_names
            if config.is_mx and (manifest is None or scale_name not in manifest):
                raise ValueError(
                    f"Prequantized MXFP8 weight {k!r} is missing {scale_name!r}."
                )
            # Prequantized MXFP8 sends the matching *_scale_from_checkpoint
            # entry separately. Non-MXFP8 blockwise FP8 sends *_scale_inv.
            yield k, v
            continue
        is_mx = config.is_mx
        # Cast the weight into fp8 and its scale factor
        if is_mx:
            param_lp, param_scale = quantize_mxfp8_weight(v)
        else:
            param_lp, param_scale = cast_tensor_to_fp8_blockwise(
                v.to(torch.float),
                weight_block_size=FP8_BLOCK_QUANT_KWARGS["weight_block_size"],
            )
        param_scale = torch.squeeze(param_scale, dim=-1)
        if is_mx:
            module = get_module_from_param_name(model, k)
            scale_suffix = (
                "_scale"
                if refit_with_reload_api or uses_native_mxfp8_linear_refit(module)
                else "_scale_from_checkpoint"
            )
            yield k, param_lp
            yield k + scale_suffix, param_scale
        else:
            yield k, param_lp
            yield k + "_scale_inv", param_scale


def load_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    model_runner: Any,
    *,
    model_load_weights: Callable[..., object] | None = None,
) -> None:
    """Quantize and load weights through the selected refit loading path."""
    quantized_weights = get_quantized_weight_iterator(
        weights, model_runner, refit_with_reload_api=False
    )
    if model_load_weights is not None:
        model_load_weights(quantized_weights)
        return

    model_runner.model.load_weights(weights=quantized_weights)


def cast_tensor_to_fp8_blockwise(
    data_hp,
    weight_block_size,
):
    assert len(data_hp.shape) == 2, "Only 2d input tensor is supported"

    block_size1 = weight_block_size[1]
    block_size0 = weight_block_size[0]
    shape_before_padding = data_hp.shape
    # pad data_hp to make its shape a multiple of weight_block_size with the last element of data_hp
    if data_hp.shape[1] % block_size1 != 0 or data_hp.shape[0] % block_size0 != 0:
        pad1 = (
            0
            if data_hp.shape[1] % block_size1 == 0
            else block_size1 - data_hp.shape[1] % block_size1
        )
        pad0 = (
            0
            if data_hp.shape[0] % block_size0 == 0
            else block_size0 - data_hp.shape[0] % block_size0
        )
        print(
            f"Padding data_hp from {data_hp.shape} to {(data_hp.shape[0] + pad0, data_hp.shape[1] + pad1)}"
        )
        data_hp = torch.nn.functional.pad(
            data_hp, (0, pad1, 0, pad0), mode="constant", value=data_hp[-1, -1]
        )

    # FP8
    max_dtype = torch.finfo(torch.float8_e4m3fn).max

    original_shape = data_hp.shape
    blk_m, blk_n = data_hp.shape[0] // block_size0, data_hp.shape[1] // block_size1

    assert block_size1 == block_size0
    data_hp = data_hp.reshape(blk_m, block_size0, blk_n, block_size1)

    # Permute to (BLK_M, BLK_N, BLOCK_SIZE_M, BLOCK_SIZE_N)
    data_hp = data_hp.permute(0, 2, 1, 3)
    # Flatten to (BLK_M, BLK_N, BLOCK_SIZE_M * BLOCK_SIZE_N)
    data_hp = data_hp.to(torch.float32).contiguous().flatten(start_dim=2)

    # Calculate max absolute value per block
    max_abs = torch.amax(torch.abs(data_hp), dim=-1, keepdim=True)
    # Calculate descale factor
    descale = max_abs / max_dtype

    if fp8_plugin.config().use_weight_pow2_scale:
        exponent = torch.ceil(torch.log2(descale))
        # Post process exponent to be in range of -127 to 127 and to be E8M0 biased
        exponent = torch.clamp(exponent, min=-127, max=127) + 127
        # Convert to uint8 container
        exponent = exponent.to(torch.uint8)
        # Calculate descale_fp to apply to data_hp
        scale_fp = torch.where(
            # If exponent is 0, descale_fp is 1.0 rather than 2^127
            exponent == 0,
            1.0,
            torch.exp2(127 - exponent.to(torch.float32)),
        )
        descale_fp = torch.reciprocal(scale_fp)
    else:
        scale_fp = max_dtype / max_abs
        scale_fp = torch.where(max_abs == 0, 1.0, scale_fp)
        # preserve the behavior for 0 amax case
        scale_fp = torch.where(max_abs == torch.inf, 1.0, scale_fp)

        descale_fp = torch.reciprocal(scale_fp)

    # Scale and saturate cast the data elements to max of target dtype
    data_lp = torch.clamp(data_hp * scale_fp, min=-1 * max_dtype, max=max_dtype)

    fp_data = data_lp.to(torch.float8_e4m3fn)

    # (BLK_M, BLK_N, BLOCK_SIZE_M * BLOCK_SIZE_N) to (M, N)
    fp_data = (
        fp_data.reshape(blk_m, blk_n, block_size0, block_size1)
        .permute(0, 2, 1, 3)
        .reshape(original_shape)
    )

    # remove the padding
    if data_hp.shape != shape_before_padding:
        fp_data = fp_data[: shape_before_padding[0], : shape_before_padding[1]]

    # Convert to target format, but still in original precision container
    return fp_data, descale_fp


def _quantize_grouped_experts_blockwise(grouped_moe_expert):
    """Block-FP8 quantize a grouped MoE expert slab expert-by-expert.

    Args:
        grouped_moe_expert: A bf16 grouped expert weight of shape
            ``[num_experts, out_features, in_features]`` (one unfused
            projection, e.g. all experts' ``gate_proj``).

    Returns:
        A tuple ``(weight_fp8, scale_inv)`` where ``weight_fp8`` matches
        ``grouped_moe_expert`` in shape with dtype ``float8_e4m3fn`` and ``scale_inv`` has
        shape ``[num_experts, out_features // block0, in_features // block1]``.
    """
    block0, block1 = FP8_BLOCK_QUANT_KWARGS["weight_block_size"]
    num_experts, out_features, in_features = grouped_moe_expert.shape
    assert out_features % block0 == 0 and in_features % block1 == 0, (
        f"Grouped expert shape {tuple(grouped_moe_expert.shape)} is not aligned to FP8 "
        f"block size {(block0, block1)}; per-expert block quantization would "
        "pad across expert boundaries."
    )

    # Quantize expert-by-expert rather than as one flat [E*out, in] tensor:
    # the fp32 upcast and cast-internal copies then peak at 1/num_experts the
    # size (4.75 GiB -> 2.25 GiB on the 35B-A3B gate_up slab), and this runs
    # during refit next to a live vLLM allocation. Bitwise-identical to the
    # flat path: the divisibility assert above means no 128-row block ever
    # straddles an expert boundary, so per-block amax (and hence scales) see
    # the same elements either way.
    weight_fp8 = torch.empty_like(grouped_moe_expert, dtype=torch.float8_e4m3fn)
    scale_inv = torch.empty(
        (num_experts, out_features // block0, in_features // block1),
        dtype=torch.float32,
        device=grouped_moe_expert.device,
    )
    for expert_id in range(num_experts):
        expert_fp8, expert_scale_inv = cast_tensor_to_fp8_blockwise(
            grouped_moe_expert[expert_id].to(torch.float),
            weight_block_size=FP8_BLOCK_QUANT_KWARGS["weight_block_size"],
        )
        weight_fp8[expert_id].copy_(expert_fp8)
        scale_inv[expert_id].copy_(torch.squeeze(expert_scale_inv, dim=-1))
    return weight_fp8, scale_inv


def _split_grouped_moe_shards(
    key: str, weight: torch.Tensor
) -> tuple[str, tuple[tuple[str, torch.Tensor], ...]]:
    """Split one grouped expert slab into vLLM projection shards."""
    base, proj = key.rsplit(".", 1)
    if proj == "gate_up_proj":
        intermediate = weight.shape[1] // 2
        shards = (
            ("gate_proj", weight[:, :intermediate, :]),
            ("up_proj", weight[:, intermediate:, :]),
        )
    elif proj == "down_proj":
        shards = (("down_proj", weight),)
    else:
        raise ValueError(f"Unsupported grouped MoE projection {proj!r} in {key!r}")
    return base, shards


def _expand_grouped_moe_expert_to_fp8(key, weight):
    """Expand a grouped Qwen3.5 MoE expert slab into per-expert FP8 weights.

    NeMo-RL's Megatron export streams the experts of ``Qwen3_5MoeFor*`` models
    as two grouped slabs per layer (``mlp.experts.gate_up_proj`` and
    ``mlp.experts.down_proj``). vLLM's grouped FusedMoE loader for these models
    maps only the fused weight and has no path to load a per-block
    ``weight_scale_inv``, so block-FP8 experts would silently run with an
    identity (scale=1) block scale. Re-emitting the experts in the per-expert
    layout that other FusedMoE checkpoints use
    (``experts.{id}.{gate_proj,up_proj,down_proj}``) routes through vLLM's
    standard expert mapping, which loads both the FP8 weight and its block scale
    correctly.

    Args:
        key: The grouped expert parameter name, ending in
            ``mlp.experts.gate_up_proj`` or ``mlp.experts.down_proj``.
        weight: The bf16 grouped expert tensor. ``gate_up_proj`` is
            ``[num_experts, 2 * intermediate, hidden]`` (gate then up along
            dim 1); ``down_proj`` is ``[num_experts, hidden, intermediate]``.

    Returns:
        A list of ``(name, tensor)`` pairs: for every expert, the FP8 weight and
        its ``_scale_inv`` for each unfused projection.
    """
    base, shards = _split_grouped_moe_shards(key, weight)

    entries = []
    # gate/up are dim-1 slices; feed the views directly — per-expert rows stay
    # consecutive because the export side hands over a contiguous slab, and a
    # .contiguous() here would materialize a 0.5 GiB copy at refit peak.
    for shard_name, grouped_moe_expert in shards:
        weight_fp8, scale_inv = _quantize_grouped_experts_blockwise(grouped_moe_expert)
        for expert_id in range(weight_fp8.shape[0]):
            name = f"{base}.{expert_id}.{shard_name}.weight"
            entries.append((name, weight_fp8[expert_id]))
            entries.append((name + "_scale_inv", scale_inv[expert_id]))
    return entries


def _reroute_grouped_moe_expert_scale(
    key: str, scale: torch.Tensor
) -> list[tuple[str, torch.Tensor]]:
    """Route suffixless grouped MXFP8 scales through vLLM's expert mapping.

    vLLM 0.25.1 treats every 3D expert tensor as a fused weight and applies
    weight-orientation heuristics that transpose the K-compressed W13 scale.
    Match the ModelOpt refit backend: emit W13 as per-expert 2D gate/up scales
    and keep W2 batched behind the expert-zero checkpoint route.
    """
    if scale.ndim != 3:
        raise ValueError(f"Grouped MXFP8 scale {key!r} must be 3D, got {scale.ndim}D.")

    weight_name = key.removesuffix(MXFP8_SCALE_SUFFIX)
    base, projection = weight_name.rsplit(".", 1)
    if projection == "down_proj":
        return [
            (
                f"{base}.0.down_proj.weight_scale_from_checkpoint",
                scale,
            )
        ]

    if scale.shape[1] % 2 != 0:
        raise ValueError(
            f"Grouped gate/up MXFP8 scale {key!r} must have an even projection "
            f"dimension, got {tuple(scale.shape)}."
        )
    gate_scale, up_scale = scale.chunk(2, dim=1)
    return [
        (
            f"{base}.{expert_id}.{shard_name}.weight_scale_from_checkpoint",
            expert_scale,
        )
        for shard_name, grouped_scale in (
            ("gate_proj", gate_scale),
            ("up_proj", up_scale),
        )
        for expert_id, expert_scale in enumerate(grouped_scale.unbind(0))
    ]


def _expand_grouped_moe_expert_to_mxfp8(
    key: str, weight: torch.Tensor, *, refit_with_reload_api: bool
) -> list[tuple[str, torch.Tensor]]:
    """Expand a grouped Qwen3.5 MoE slab into per-expert MXFP8 entries."""
    base, shards = _split_grouped_moe_shards(key, weight)

    entries = []
    scale_suffix = "_scale" if refit_with_reload_api else "_scale_from_checkpoint"
    for shard_name, grouped_moe_expert in shards:
        for expert_id, expert_weight in enumerate(grouped_moe_expert):
            value, scale = quantize_mxfp8_weight(expert_weight.contiguous())
            name = f"{base}.{expert_id}.{shard_name}.weight"
            entries.append((name, value))
            entries.append((name + scale_suffix, scale))
    return entries
