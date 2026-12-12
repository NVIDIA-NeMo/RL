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

"""fp8 refit (feature: ``NRL_VLLM_FP8_CONFIG``, the fp8 config as JSON).

NeMo RL refits fp8 vLLM models by loading new weights into the parameters vLLM built.
vLLM's post-load steps re-register those parameters, drop the KV-cache scales, and
shuffle MXFP8 MoE weights into a layout the next refit cannot load into. These changes
replace those steps with ones that keep each parameter (and its weight loader) in
place, so every refit loads into the same storage:

- fp8 block-quant linear and MoE post-load (``Fp8LinearMethod``, ``Fp8MoEMethod``).
- MXFP8: ModelOpt's linear post-load for MXFP8 layers, and the MXFP8 MoE weights,
  post-load and forward (``ModelOptMxFp8FusedMoE``).
- fp8 KV cache: the post-load keeps ``k_scale``/``v_scale`` so refit can update them.
- pow2 activation scales: vLLM's per-token-group fp8 quantization uses power-of-two
  scales (a research option; no recipe turns it on).

NeMo RL's ``init_fp8`` sets ``NRL_VLLM_FP8_CONFIG`` and forwards it to vLLM's Ray
workers, so ``register()`` applies the changes the config needs in every vLLM process.
The replacement code (``fp8_refit``) imports vLLM at the top, so it is imported only
when one of these changes is applied.
"""

import dataclasses
import json
import os
from collections.abc import Callable
from typing import Any

from nemo_rl_vllm_plugin import envs
from nemo_rl_vllm_plugin.patching import on_import, wrap
from nemo_rl_vllm_plugin.versions import Change

# KV-cache dtypes whose per-tensor k/v scales NeMo RL refits.
REFITTABLE_FP8_KV_CACHE_DTYPES = frozenset({"fp8", "fp8_e4m3"})

# vLLM linear kernel classes (by linear_backend) that hold their own MXFP8 layout, so
# refit reloads those layers through vLLM's reload API.
NATIVE_MXFP8_LINEAR_KERNELS = {
    "flashinfer_cutedsl": "FlashInferCutedslMxfp8LinearKernel",
    "flashinfer_trtllm": "FlashInferTrtllmMxfp8LinearKernel",
}

FP8 = "vllm.model_executor.layers.quantization.fp8"
MODELOPT = "vllm.model_executor.layers.quantization.modelopt"
KV_CACHE = "vllm.model_executor.layers.quantization.kv_cache"
FP8_UTILS = "vllm.model_executor.layers.quantization.utils.fp8_utils"


@dataclasses.dataclass(frozen=True)
class FP8Config:
    """How NeMo RL quantizes and refits an fp8 vLLM model (built by ``init_fp8``)."""

    use_weight_pow2_scale: bool = False
    use_activation_pow2_scale: bool = False
    num_first_layers_in_bf16: int = 0
    num_last_layers_in_bf16: int = 0
    model_parallel_size: int | None = None
    kv_cache_dtype: str = "auto"
    use_fp8_weights: bool = True  # Whether model weights are quantized to FP8
    is_mx: bool = False
    # Weights arrive from the trainer already MXFP8-quantized (E4M3 data plus
    # *_scale_from_checkpoint entries), so load_weights skips re-quantization.
    refit_prequantize: bool = False
    is_deepseek_v4: bool = False
    refit_with_reload_api: bool = False

    def to_env(self) -> str:
        """The value of ``NRL_VLLM_FP8_CONFIG`` that holds this config."""
        return json.dumps(dataclasses.asdict(self), sort_keys=True)


# The config NeMo RL installed in this process (init_fp8 in its actor, or
# prepare_refit_info in a vLLM worker). None until then.
current: FP8Config | None = None


def config() -> FP8Config | None:
    """This process's fp8 config: the one NeMo RL installed, else ``NRL_VLLM_FP8_CONFIG``.

    vLLM processes NeMo RL does not run code in (EngineCore, Ray workers) read it from
    the env var, which ``init_fp8`` sets. The first read keeps it in ``current``.
    """
    global current
    if current is None:
        value = os.environ.get(envs.FP8_CONFIG, "")
        if value:
            current = FP8Config(**json.loads(value))
    return current


def _weight_refit() -> bool:
    # vLLM's native reload_weights (refit_with_reload_api) runs the post-load steps
    # itself; the post-load replacements are only for NeMo RL's own weight loading.
    cfg = config()
    return cfg is not None and cfg.use_fp8_weights and not cfg.refit_with_reload_api


def _mxfp8_refit() -> bool:
    cfg = config()
    return _weight_refit() and cfg is not None and cfg.is_mx


def _kv_scale_refit() -> bool:
    cfg = config()
    return (
        _weight_refit()
        and cfg is not None
        and cfg.kv_cache_dtype in REFITTABLE_FP8_KV_CACHE_DTYPES
    )


def _pow2_activation_scales() -> bool:
    cfg = config()
    return cfg is not None and cfg.use_fp8_weights and cfg.use_activation_pow2_scale


def _built_on_first_call(
    build: Callable[[Callable[..., Any]], Callable[..., Any]],
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """A ``wrap`` builder whose wrapper calls ``build(original)`` on its first call.

    The hooks below run as soon as vLLM imports a module, often while vLLM is still
    importing its own packages. ``fp8_refit`` imports more of vLLM at the top, so
    importing it then can be a circular import; by the first call vLLM has loaded.
    """

    def make(original: Callable[..., Any]) -> Callable[..., Any]:
        built: Callable[..., Any] | None = None

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            nonlocal built
            if built is None:
                built = build(original)
            return built(*args, **kwargs)

        return wrapper

    return make


def _replaced_by(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """A ``wrap`` builder that replaces vLLM's function with ``fp8_refit.<name>``."""

    def build(original: Callable[..., Any]) -> Callable[..., Any]:
        from nemo_rl_vllm_plugin import fp8_refit

        return getattr(fp8_refit, name)

    return _built_on_first_call(build)


def _mxfp8_linear_router(original: Callable[..., Any]) -> Callable[..., Any]:
    from nemo_rl_vllm_plugin import fp8_refit

    return fp8_refit.route_mxfp8_linear_post_load(original)


_POW2_KERNELS = ("_per_token_group_quant_fp8", "_per_token_group_quant_fp8_colmajor")


def _pow2_quant(original: Callable[..., Any]) -> Callable[..., Any]:
    from vllm.model_executor.layers.quantization.utils import fp8_utils

    from nemo_rl_vllm_plugin import fp8_refit

    for name in _POW2_KERNELS:
        setattr(fp8_utils, name, getattr(fp8_refit, name))
    return fp8_refit.checked_per_token_group_quant_fp8(original)


def keep_fp8_parameters() -> None:
    """fp8 block-quant linear and MoE post-load keep each parameter for refit."""
    from vllm.model_executor.layers.quantization import fp8

    wrap(
        fp8.Fp8LinearMethod,
        "process_weights_after_loading",
        _replaced_by("process_weights_after_loading"),
    )
    wrap(
        fp8.Fp8MoEMethod,
        "process_weights_after_loading",
        _replaced_by("process_weights_after_loading_moe"),
    )


def keep_mxfp8_parameters() -> None:
    """MXFP8 linear post-load, and MXFP8 MoE weights, post-load and forward."""
    from vllm.model_executor.layers.quantization import modelopt

    # One ModelOptLinearMethod serves every ModelOpt linear format, so only its
    # MXFP8 layers take NeMo RL's post-load; the rest keep vLLM's.
    wrap(
        modelopt.ModelOptLinearMethod,
        "process_weights_after_loading",
        _built_on_first_call(_mxfp8_linear_router),
    )
    moe = modelopt.ModelOptMxFp8FusedMoE
    wrap(moe, "create_weights", _replaced_by("create_weights_mxfp8_moe"))
    wrap(
        moe,
        "process_weights_after_loading",
        _replaced_by("process_weights_after_loading_mxfp8_moe"),
    )
    wrap(moe, "apply_monolithic", _replaced_by("apply_monolithic_mxfp8_moe"))


def keep_kv_cache_scales() -> None:
    """The KV-cache post-load keeps ``k_scale``/``v_scale`` for refit."""
    from vllm.model_executor.layers.quantization import kv_cache

    wrap(
        kv_cache.BaseKVCacheMethod,
        "process_weights_after_loading",
        _replaced_by("process_weights_after_loading_kv"),
    )


def use_pow2_activation_scales() -> None:
    """VLLM's per-token-group fp8 quantization launches NeMo RL's pow2-scale kernels.

    vLLM's ``per_token_group_quant_fp8`` launches the two kernels by their module-level
    names, so those names are replaced with NeMo RL's kernels (Triton launches them as
    ``kernel[grid](...)``, so a Python wrapper would not do). Only that function
    launches them, so its first call swaps them in.
    """
    from vllm.model_executor.layers.quantization.utils import fp8_utils

    for name in _POW2_KERNELS:
        if not hasattr(fp8_utils, name):
            raise RuntimeError(
                f"nemo-rl-vllm-plugin replaces {FP8_UTILS}.{name}, which this vLLM "
                "does not have"
            )
    wrap(fp8_utils, "per_token_group_quant_fp8", _built_on_first_call(_pow2_quant))


CHANGES = (
    Change(
        "fp8 refit keeps linear and MoE parameters",
        by_vllm={">=0.33,<0.34": on_import(FP8, keep_fp8_parameters)},
        env=envs.FP8_CONFIG,
        when=_weight_refit,
    ),
    Change(
        "MXFP8 refit keeps linear and MoE parameters",
        by_vllm={">=0.33,<0.34": on_import(MODELOPT, keep_mxfp8_parameters)},
        env=envs.FP8_CONFIG,
        when=_mxfp8_refit,
    ),
    Change(
        "fp8 KV cache keeps k/v scales for refit",
        by_vllm={">=0.33,<0.34": on_import(KV_CACHE, keep_kv_cache_scales)},
        env=envs.FP8_CONFIG,
        when=_kv_scale_refit,
    ),
    Change(
        "fp8 activations use pow2 scales",
        by_vllm={">=0.33,<0.34": on_import(FP8_UTILS, use_pow2_activation_scales)},
        env=envs.FP8_CONFIG,
        when=_pow2_activation_scales,
    ),
)
