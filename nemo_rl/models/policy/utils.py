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

import gc
import importlib.util
import os
import re
import subprocess
import traceback
import warnings
from datetime import timedelta
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal, Optional, cast

import torch
import torch.distributed as dist
import zmq
from torch.multiprocessing.reductions import rebuild_cuda_tensor

from nemo_rl.distributed.worker_group_utils import get_nsight_config_if_pattern_matches
from nemo_rl.models.generation.vllm.config import (
    LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR,
    VllmSpecificArgs,
    vllm_fp32_lm_head_enabled,
)
from nemo_rl.utils.config import resolve_worker_cls
from nemo_rl.utils.cuda_ipc import normalize_cuda_ipc_handle

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from nemo_rl.models.policy import AutomodelConfig, PolicyConfig

# Environment for bitwise-reproducible policy workers. These are read when the
# worker creates its cuBLAS handles and selects Transformer Engine kernels, so
# they are set in the worker's runtime environment, before the process starts.
DETERMINISTIC_ENV_VARS = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "0",
}


def enable_deterministic_algorithms() -> None:
    """Switch torch to deterministic algorithms in this process.

    ``warn_only=True`` keeps ops without a deterministic implementation running
    (torch warns instead of raising), so enabling this never breaks a model.
    """
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class IPCProtocol(Enum):
    """IPC protocol constants for ZMQ weight streaming."""

    COMPLETE = "complete"
    ACK = "ack"


# TODO: Replace this hard-coded map with a generic plugin-registration
# hook on ``Policy`` (e.g. a ``worker_cls_overrides`` registry populated by
# ``nemo_rl.modelopt`` on import) so core has no knowledge of ModelOpt-specific
# worker classes.
POLICY_WORKER_OVERRIDES = {
    "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker": "nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker",
    "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker": "nemo_rl.modelopt.models.policy.workers.automodel_quant_policy_worker.AutomodelQuantPolicyWorker",
}

LoraRefitMode = Literal["native", "merged"]


def is_lora_enabled(policy_config: "PolicyConfig") -> bool:
    """Return whether either supported training backend has LoRA enabled."""
    automodel_config = policy_config.get("automodel_cfg") or {}
    automodel_lora = automodel_config.get("lora_cfg") or {}
    megatron_config = policy_config.get("megatron_cfg") or {}
    megatron_lora = megatron_config.get("peft") or {}
    return bool(
        (automodel_config.get("enabled") and automodel_lora.get("enabled"))
        or (megatron_config.get("enabled") and megatron_lora.get("enabled"))
    )


def is_shared_frozen_lora_param(item: object, lora_enabled: bool) -> bool:
    """Return whether LoRA shares a frozen base parameter between policy and reference."""
    return (
        lora_enabled and isinstance(item, torch.nn.Parameter) and not item.requires_grad
    )


def validate_lora_refit_policy_config(
    policy_config: "PolicyConfig",
) -> LoraRefitMode | None:
    """Validate backend-independent policy requirements for LoRA refit."""
    if not is_lora_enabled(policy_config):
        return None

    raw_generation_config = policy_config.get("generation")
    if raw_generation_config is None:
        return None
    generation_config = cast(dict[str, Any], raw_generation_config)

    if "lora_refit_mode" not in generation_config:
        raise KeyError(
            "LoRA training with rollout requires policy.generation.lora_refit_mode."
        )
    mode = generation_config["lora_refit_mode"]
    if mode not in ("native", "merged"):
        raise ValueError(
            "policy.generation.lora_refit_mode must be 'native' or 'merged'."
        )
    if mode == "merged":
        return cast(LoraRefitMode, mode)

    if generation_config["backend"] != "vllm":
        raise ValueError(
            "Native LoRA refit requires policy.generation.backend=vllm. "
            "Use lora_refit_mode=merged with other rollout backends."
        )

    automodel_config = policy_config.get("automodel_cfg") or {}
    automodel_lora = automodel_config.get("lora_cfg") or {}
    if not automodel_lora.get("enabled"):
        raise ValueError(
            "Native LoRA refit currently requires the Automodel LoRA policy. "
            "Set policy.generation.lora_refit_mode=merged for Megatron LoRA."
        )
    if automodel_lora.get("use_dora"):
        raise ValueError(
            "Native LoRA refit does not support use_dora=true because vLLM "
            "cannot apply the additional trainable magnitude vector."
        )
    if automodel_lora.get("moe_rank_scaling"):
        raise ValueError(
            "Native LoRA refit does not support moe_rank_scaling=true because "
            "vLLM currently accepts one adapter rank and scaling factor."
        )
    if policy_config["precision"] not in (
        "bfloat16",
        "bf16",
        "float16",
        "fp16",
    ):
        raise ValueError(
            "Native LoRA refit currently supports bfloat16 or float16 policy "
            f"precision, got {policy_config['precision']!r}."
        )
    return cast(LoraRefitMode, mode)


def configure_lora_refit(policy_config: "PolicyConfig") -> None:
    """Validate LoRA refit for every backend and configure native vLLM."""
    mode = validate_lora_refit_policy_config(policy_config)
    if mode != "native":
        return

    from nemo_rl.models.generation.vllm.lora_utils import (
        configure_vllm_lora_refit,
        validate_vllm_lora_refit,
    )

    validate_vllm_lora_refit(policy_config)
    configure_vllm_lora_refit(policy_config)


def validate_automodel_pipeline_config(
    config: "PolicyConfig",
    *,
    is_vlm: bool,
    model_config: "PretrainedConfig",
) -> None:
    """Reject unsupported PP settings on the driver before creating workers."""
    from nemo_rl.models.policy import AutomodelPipelineConfig
    from nemo_rl.models.policy.draft_config import draft_refit_enabled

    automodel_cfg = cast("AutomodelConfig", config["automodel_cfg"])
    pp_size = automodel_cfg["pipeline_parallel_size"]
    if pp_size < 1:
        raise ValueError(
            f"policy.automodel_cfg.pipeline_parallel_size must be >= 1, got {pp_size}."
        )
    if pp_size == 1:
        return

    if "pipeline" not in automodel_cfg:
        raise ValueError(
            "PP > 1 requires policy.automodel_cfg.pipeline.microbatches_per_step."
        )
    pipeline_cfg = AutomodelPipelineConfig.model_validate(automodel_cfg["pipeline"])
    if pipeline_cfg.microbatches_per_step < pp_size:
        raise ValueError(
            "policy.automodel_cfg.pipeline.microbatches_per_step="
            f"{pipeline_cfg.microbatches_per_step} must be >= "
            f"pipeline_parallel_size={pp_size}."
        )

    if "defer_fsdp_grad_sync" not in automodel_cfg:
        raise ValueError(
            "PP > 1 requires policy.automodel_cfg.defer_fsdp_grad_sync to be set "
            "explicitly (false is recommended)."
        )

    if (
        "logprob_batch_size" in config
        and config["logprob_batch_size"] != config["train_micro_batch_size"]
    ):
        raise ValueError(
            "PP > 1 requires policy.logprob_batch_size "
            f"({config['logprob_batch_size']}) to equal "
            f"policy.train_micro_batch_size ({config['train_micro_batch_size']})."
        )

    generation_cfg = config.get("generation")
    unsupported = {
        "sequence_packing.enabled": "sequence_packing" in config
        and config["sequence_packing"]["enabled"],
        "dynamic_batching.enabled": config["dynamic_batching"]["enabled"],
        "automodel_cfg.sequence_parallel": automodel_cfg["sequence_parallel"],
        "automodel_cfg.cpu_offload": automodel_cfg["cpu_offload"],
        "automodel_cfg.clear_cache_every_n_steps": automodel_cfg.get(
            "clear_cache_every_n_steps"
        ),
        "automodel_cfg.lora_cfg.enabled": "lora_cfg" in automodel_cfg
        and automodel_cfg["lora_cfg"]["enabled"],
        "draft.enabled": draft_refit_enabled(config.get("draft")),
        "router_replay.enabled": "router_replay" in config
        and config["router_replay"]["enabled"],
        "reward_model_cfg.enabled": "reward_model_cfg" in config
        and config["reward_model_cfg"]["enabled"],
        "quant_cfg": config.get("quant_cfg") is not None,
        "multimodal (VLM) models": is_vlm,
        "generation.colocated.enabled=false": generation_cfg is not None
        and not generation_cfg["colocated"]["enabled"],
        "generation.refit_transport": generation_cfg is not None
        and generation_cfg.get("refit_transport") is not None,
    }
    enabled_unsupported = [name for name, enabled in unsupported.items() if enabled]
    if enabled_unsupported:
        raise ValueError(f"PP > 1 does not support: {', '.join(enabled_unsupported)}.")

    text_config = getattr(model_config, "text_config", None) or model_config
    if getattr(text_config, "tie_word_embeddings", False):
        raise ValueError(
            f"PP > 1 does not support tied embeddings ({config['model_name']} "
            "sets tie_word_embeddings=true)."
        )
    # Read the MTP depth the way Automodel does: Qwen3.5 has no
    # num_nextn_predict_layers and falls back to mtp_num_hidden_layers.
    mtp_field = "num_nextn_predict_layers"
    if getattr(text_config, mtp_field, None) is None:
        mtp_field = "mtp_num_hidden_layers"
    if getattr(text_config, mtp_field, None):
        override = (
            f"text_config.{mtp_field}" if text_config is not model_config else mtp_field
        )
        raise ValueError(
            f"PP > 1 does not support MTP ({config['model_name']} sets "
            f"{mtp_field} > 0). Set policy.hf_config_overrides.{override}: 0."
        )


def resolve_policy_worker_cls(default_cls: str, config: "PolicyConfig") -> str:
    """Resolve the configured policy worker without importing ModelOpt."""
    return resolve_worker_cls(
        default_cls,
        config,
        quantized_cls=(
            POLICY_WORKER_OVERRIDES[default_cls]
            if config.get("quant_cfg") is not None
            else None
        ),
    )


def validate_fp32_lm_head_config(
    config: "PolicyConfig",
    *,
    megatron_enabled: bool,
    automodel_enabled: bool,
) -> None:
    """Reject fp32 LM-head settings that the selected backends cannot match."""
    megatron_cfg = config.get("megatron_cfg")
    megatron_fp32_value = (
        megatron_cfg.get("fp32_lm_head")
        if megatron_enabled and megatron_cfg is not None
        else None
    )
    if megatron_fp32_value not in (None, True, False):
        raise ValueError("policy.megatron_cfg.fp32_lm_head must be true or false.")
    megatron_fp32 = bool(megatron_fp32_value)

    if (
        megatron_fp32
        and megatron_cfg is not None
        and megatron_cfg.get("use_fused_linear_logprobs")
    ):
        raise ValueError(
            "policy.megatron_cfg.fp32_lm_head has no effect with "
            "use_fused_linear_logprobs=true (the fused linear+CE kernel bypasses "
            "output_layer). Disable one of them."
        )

    generation_config = config.get("generation")
    if generation_config is None:
        return

    generation_backend = generation_config["backend"]
    # Megatron generation's logit dtype depends on the built model, so it is
    # checked there by validate_megatron_generation_fp32_lm_head.
    if generation_backend != "vllm":
        return

    vllm_cfg = generation_config.get("vllm_cfg")
    if vllm_cfg is None:
        return
    vllm_cfg = cast(VllmSpecificArgs | dict[str, Any], vllm_cfg)

    env_vars = vllm_cfg.get("env_vars") or {}
    if LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR in env_vars:
        raise ValueError(
            f"{LEGACY_VLLM_FP32_LM_HEAD_ENV_VAR} is no longer read; configure "
            "the fp32 LM head with policy.generation.vllm_cfg.fp32_lm_head "
            "instead."
        )
    # vLLM's head_dtype is set only through vllm_cfg.fp32_lm_head, so the
    # trainer-match check below covers it.
    for name, overrides in (
        ("policy.hf_config_overrides", config.get("hf_config_overrides")),
        (
            "policy.generation.vllm_kwargs.hf_overrides",
            (generation_config.get("vllm_kwargs") or {}).get("hf_overrides"),
        ),
    ):
        if isinstance(overrides, dict) and "head_dtype" in overrides:
            raise ValueError(
                f"{name}.head_dtype is not supported; set "
                "policy.generation.vllm_cfg.fp32_lm_head instead."
            )

    vllm_fp32 = vllm_fp32_lm_head_enabled(vllm_cfg)
    if automodel_enabled and vllm_fp32:
        raise ValueError(
            "policy.generation.vllm_cfg.fp32_lm_head=true is only supported "
            "with the Megatron trainer because Automodel has no matching "
            "policy.automodel_cfg fp32 LM-head implementation."
        )
    if megatron_enabled and megatron_fp32 != vllm_fp32:
        raise ValueError(
            "fp32 LM head must be enabled on both Megatron training and vLLM "
            "generation or neither: "
            f"policy.megatron_cfg.fp32_lm_head={megatron_fp32_value!r} but "
            f"policy.generation.vllm_cfg.fp32_lm_head="
            f"{vllm_cfg.get('fp32_lm_head')!r}. "
            "A one-sided fp32 head increases the generation/training logprob "
            "mismatch instead of reducing it."
        )


def validate_megatron_generation_fp32_lm_head(
    config: "PolicyConfig", *, generation_emits_fp32_logits: bool
) -> None:
    """Reject Megatron generation and Megatron training logits in different dtypes.

    Megatron-LM generation emits fp32 logits whenever the built model's LM head can,
    which it reports as ``lm_head_can_emit_fp32`` (false in batch-invariant mode).
    Megatron training emits fp32 logits only with ``policy.megatron_cfg.fp32_lm_head``.

    Args:
        config: The policy config.
        generation_emits_fp32_logits: The generation model's ``lm_head_can_emit_fp32``.

    Raises:
        ValueError: When the two sides compute logits in different dtypes.
    """
    training_emits_fp32_logits = bool(config["megatron_cfg"].get("fp32_lm_head"))
    if training_emits_fp32_logits == generation_emits_fp32_logits:
        return
    generation_dtype = "fp32" if generation_emits_fp32_logits else "bf16"
    training_dtype = "fp32" if training_emits_fp32_logits else "bf16"
    raise ValueError(
        f"Megatron generation computes logits in {generation_dtype} but Megatron "
        f"training computes them in {training_dtype}. Set "
        f"policy.megatron_cfg.fp32_lm_head="
        f"{str(generation_emits_fp32_logits).lower()} so both match: a one-sided "
        "fp32 head increases the generation/training logprob mismatch."
    )


def is_vllm_v1_engine_enabled() -> bool:
    """Check if vLLM V1 engine is enabled.

    Returns:
        bool: True if V1 engine is enabled, False otherwise (defaults to True if not set)
    """
    return os.environ.get("NRL_VLLM_USE_V1", "1") == "1"


def get_gpu_info(model: torch.nn.Module) -> dict[str, Any]:
    """Return information about the GPU being used by this worker."""
    import torch

    # Get distributed training info
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    # Get device info from CUDA
    device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(device)
    device_count = torch.cuda.device_count()
    memory_allocated = torch.cuda.memory_allocated(device) / (1024**2)  # in MB
    memory_reserved = torch.cuda.memory_reserved(device) / (1024**2)  # in MB
    peak_memory = torch.cuda.max_memory_allocated() / (1024**2)  # in MB
    peak_reserved = torch.cuda.max_memory_reserved() / (1024**2)  # in MB

    # Try to get the real global device ID (not the local one)
    # In distributed training, each process only sees its assigned GPU as device 0
    local_device_id = device
    global_device_id = local_device_id

    if "CUDA_VISIBLE_DEVICES" in os.environ:
        cuda_visible_devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        if local_rank < len(cuda_visible_devices):
            global_device_id = int(cuda_visible_devices[local_rank])

    # Get a parameter from the model to verify CUDA device placement
    # This confirms tensors are actually on the appropriate device
    param_info = {}
    for module_name, module in model.named_modules():
        for param_name, param in module.named_parameters(recurse=False):
            if param is not None and param.requires_grad:
                full_name = f"{module_name}.{param_name}"
                param_info[full_name] = {
                    "device": str(param.device),
                    "shape": list(param.shape),
                    "dtype": str(param.dtype),
                }
                # Just grab one parameter for verification
                break
        if param_info:
            break

    return {
        "rank": rank,
        "world_size": world_size,
        "local_rank": local_rank,
        "local_device_id": local_device_id,
        "global_device_id": global_device_id,
        "device_count": device_count,
        "device_name": device_name,
        "memory_allocated_mb": memory_allocated,
        "memory_reserved_mb": memory_reserved,
        "peak_memory_allocated_mb": peak_memory,
        "peak_memory_reserved_mb": peak_reserved,
        "parameter_sample": param_info,
        "env_vars": {
            k: v
            for k, v in os.environ.items()
            if k.startswith("CUDA") or k in ["LOCAL_RANK", "RANK", "WORLD_SIZE"]
        },
    }


def configure_dynamo_cache() -> None:
    """Disable dynamo autotune_local_cache.

    Dynamo may fail at cached_autotune when there's already a cache with different order of node_bundles.
    Disable autotune_local_cache as a workaround.
    See https://github.com/pytorch/pytorch/issues/153791 for more details.
    """
    torch._inductor.config.autotune_local_cache = False


def make_empty_cache_best_effort_under_expandable_segments() -> None:
    """Skip torch.cuda.empty_cache() when expandable segments are on.

    With ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``,
    ``torch._C._cuda_emptyCache()`` can raise ``RuntimeError: std::get: wrong
    index for variant`` and leave the caching allocator corrupted (the process
    later dies of cudaErrorIllegalAddress), so catching the exception is not
    enough. empty_cache is memory hygiene, not a correctness requirement, and
    expandable segments already return freed blocks to the segment pool.

    Opt-in via ``NRL_BEST_EFFORT_EMPTY_CACHE=1``: patching a global torch API
    is intrusive. Without the flag this is a no-op.
    """
    if os.environ.get("NRL_BEST_EFFORT_EMPTY_CACHE", "0") != "1":
        return
    alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments:True" not in alloc_conf:
        return
    original_empty_cache = torch.cuda.empty_cache
    if getattr(original_empty_cache, "_nrl_best_effort", False):
        return

    def _best_effort_empty_cache() -> None:
        # Never call through: the failing flush corrupts the allocator even
        # when its exception is caught (see the docstring above).
        warnings.warn(
            "torch.cuda.empty_cache() skipped under expandable_segments "
            "(allocator-corrupting torch bug; see NRL empty_cache guard)",
            stacklevel=2,
        )

    _best_effort_empty_cache._nrl_best_effort = True  # type: ignore[attr-defined]
    torch.cuda.empty_cache = _best_effort_empty_cache


def get_runtime_env_for_policy_worker(policy_worker_name: str) -> dict[str, Any]:
    """Get runtime environment configuration for policy workers.

    Note: expandable_segments configuration is handled directly in the worker init methods
    to ensure proper GPU detection after CUDA initialization.
    """
    runtime_env = {
        **get_nsight_config_if_pattern_matches(policy_worker_name),
    }

    return runtime_env


def get_megatron_checkpoint_dir() -> str:
    """Gets the default megatron checkpoint directory for initial HF -> Mcore conversion.

    Megatron initial checkpoint should be saved to a path available on all nodes. The directory used will take this order of precendence:
    1. $NRL_MEGATRON_CHECKPOINT_DIR (if set)
    2. $HF_HOME/nemo_rl (if HF_HOME is set)
    3. ~/.cache/huggingface/nemo_rl

    HF_HOME is preferred since many users will also have that path mounted and it means one less directory
    to mount into your runtime environment.
    """
    nrl_checkpoint_dir = os.environ.get("NRL_MEGATRON_CHECKPOINT_DIR")
    if nrl_checkpoint_dir is not None and nrl_checkpoint_dir.strip():
        checkpoint_dir = nrl_checkpoint_dir
    else:
        hf_home = os.environ.get("HF_HOME")
        if hf_home is not None and hf_home.strip():
            checkpoint_dir = os.path.join(hf_home, "nemo_rl")
        else:
            checkpoint_dir = os.path.join(
                os.path.expanduser("~"), ".cache", "huggingface", "nemo_rl"
            )
    print(f"Using default megatron checkpoint dir: {checkpoint_dir}")
    return checkpoint_dir


def get_megatron_conversion_cache_tag() -> str:
    """Return the tag that keys HF -> Megatron conversions by the Megatron-Bridge build.

    Megatron-Bridge can rename checkpoint keys between commits, so a conversion written
    by one Bridge build may not load under another. The tag is ``<release>_<short
    commit>`` when Bridge is a git checkout with its own ``.git``, and ``<release>``
    alone otherwise (for example in a code snapshot or a site-packages install).
    """
    # Read package_info.py on its own: importing megatron.bridge pulls in
    # Megatron-core and every model bridge, which the driver environment lacks.
    spec = importlib.util.find_spec("megatron.bridge")
    if spec is None or not spec.submodule_search_locations:
        raise ModuleNotFoundError("No module named 'megatron.bridge'")
    bridge_dir = next(iter(spec.submodule_search_locations))
    info_spec = importlib.util.spec_from_file_location(
        "_megatron_bridge_package_info", os.path.join(bridge_dir, "package_info.py")
    )
    assert info_spec is not None and info_spec.loader is not None
    package_info = importlib.util.module_from_spec(info_spec)
    info_spec.loader.exec_module(package_info)
    # Bridge's __version__ appends the commit of whatever git repo holds its files,
    # which is NeMo-RL's in a code snapshot, so keep only the release here.
    tag = package_info.__version__.split("+", 1)[0]

    commit = _megatron_bridge_git_commit(bridge_dir)
    if commit:
        tag = f"{tag}_{commit}"
    return "mbridge_" + re.sub(r"[^A-Za-z0-9._-]", "_", tag)


def _megatron_bridge_git_commit(bridge_dir: str) -> Optional[str]:
    """Return Bridge's short commit, or None when Bridge has no ``.git`` of its own."""
    if int(os.getenv("NO_VCS_VERSION", "0")):
        return None
    # <repo>/src/megatron/bridge -> <repo>. Only Bridge's own .git counts: without it,
    # git walks up and returns the commit of an enclosing repo such as NeMo-RL.
    repo = Path(bridge_dir).resolve().parents[2]
    if not (repo / ".git").exists():
        return None
    try:
        # A checkout owned by another user (e.g. root over a user's tree) is
        # otherwise refused as "dubious ownership".
        result = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(repo)] + ["rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, OSError):
        return None
    # A fixed length: git's --short grows with the repo's object count, so the
    # same commit would get different tags in shallow and full clones.
    return result.stdout.strip()[:7] or None


def get_handle_from_tensor(tensor: torch.Tensor) -> tuple[Any]:
    """Get IPC handle from a tensor."""
    from torch.multiprocessing.reductions import reduce_tensor

    # skip serializing the function for better refit performance
    return reduce_tensor(tensor.detach())[1:]


def ensure_teacher_ipc_buffer(
    storage: Optional[torch.Tensor],
    handle: Optional[tuple[Any, ...]],
    num_microbatches: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, tuple[Any, ...]]:
    """Lazy-alloc / grow ``[N_mb, B, T, V]`` teacher-logits IPC storage.

    Returns the (possibly reallocated) ``(storage, handle)``. Reallocates and
    re-exports the IPC handle whenever any dim of the requested shape exceeds
    the current storage, or dtype/device changed; otherwise the existing
    storage and cached handle are returned unchanged.
    """
    needs_realloc = (
        storage is None
        or storage.shape[0] < num_microbatches
        or storage.shape[1] < batch_size
        or storage.shape[2] < seq_len
        or storage.shape[3] < vocab_size
        or storage.dtype != dtype
        or storage.device != device
    )
    if needs_realloc:
        storage = torch.empty(
            (num_microbatches, batch_size, seq_len, vocab_size),
            dtype=dtype,
            device=device,
        )
        handle = get_handle_from_tensor(storage)
    assert storage is not None and handle is not None
    return storage, handle


def aggregate_per_sample_handles(
    worker_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten teacher per-sample IPC handles into a global-batch-ordered list.

    Each worker returns ``{"dp_rank": int, "per_sample_handles": list}`` where
    the handle list is in local sample order; the several workers sharing a
    ``dp_rank`` are TP/CP replicas that each contribute one shard per sample.
    Concatenating samples in ``sorted(dp_rank)`` order reproduces the original
    global sample order (rank 0 holds the first ``gbs/dp`` samples, rank 1 the
    next, ...), so the result is a length-``gbs`` list independent of the
    teacher's DP degree. Element ``i`` is ``{"teacher_shards": [shard, ...]}``
    holding all TP×CP shards of global sample ``i``.
    """
    handles_by_dp_rank: dict[int, list[list[dict[str, Any]]]] = {}
    for worker_result in worker_results:
        dp_rank = worker_result["dp_rank"]
        handles_by_dp_rank.setdefault(dp_rank, []).append(
            worker_result["per_sample_handles"]
        )
    aggregated: list[dict[str, Any]] = []
    for dp_rank in sorted(handles_by_dp_rank.keys()):
        worker_handles_in_dp = handles_by_dp_rank[dp_rank]
        num_samples = len(worker_handles_in_dp[0])
        for worker_handles in worker_handles_in_dp:
            assert len(worker_handles) == num_samples, (
                f"dp={dp_rank}: per_sample_handles length mismatch "
                f"{[len(h) for h in worker_handles_in_dp]}"
            )
        for sample_idx in range(num_samples):
            aggregated.append(
                {
                    "teacher_shards": [
                        worker_handles[sample_idx]
                        for worker_handles in worker_handles_in_dp
                    ]
                }
            )
    return aggregated


def calculate_aligned_size(size_bytes: int, alignment: int = 512) -> int:
    """Calculate aligned size for memory alignment.

    Args:
        size_bytes(int): Size in bytes to align
        alignment(int): Alignment boundary in bytes (default 512)

    Returns:
        Aligned size in bytes(int).
    """
    return int(((size_bytes + alignment - 1) // alignment) * alignment)


def stream_weights_via_ipc_zmq_impl(
    params_generator,
    buffer_size_bytes: int,
    zmq_socket,
    rank: int,
    worker_name: str,
    *,
    drain_between_groups: bool = False,
) -> None:
    """Shared implementation for streaming weights via IPC ZMQ with improved memory management.

    Uses ping-pong double buffering to enable overlapping communication while reusing buffers
    to reduce memory allocation overhead and improve stability.

    Args:
        params_generator: Generator yielding (name, tensor) pairs. When
            ``drain_between_groups`` is true, yields groups of those pairs.
        buffer_size_bytes: total size of buffer in bytes for batching parameters
        zmq_socket: ZMQ socket for communication
        rank: Worker rank for logging
        worker_name: Name of the worker for logging
        drain_between_groups: Drain buffered tensors and acknowledgements before
            requesting the next parameter group. Used by real-quant grouped export.
    """
    # Divide total buffer size by 2 because we use two individual buffers (ping-pong) for overlapping communication.
    buffer_size_bytes = buffer_size_bytes // 2
    buffer_capacity = 0 if drain_between_groups else buffer_size_bytes

    def send_buffer_group_overlap(buffer, param_names, used_bytes, await_recv) -> bool:
        """Send a group of parameters and return new pending_recv state."""
        # Synchronize before getting IPC handle to ensure data is ready
        torch.cuda.current_stream().synchronize()
        cuda_ipc_handle = get_handle_from_tensor(buffer)

        if await_recv:
            zmq_socket.recv()

        # Payload tuple: (cuda_ipc_handle, param_names, used_bytes)
        payload = (cuda_ipc_handle, param_names, used_bytes)
        zmq_socket.send_pyobj(payload)
        return True  # pending_recv = True

    def allocate_buffer(device):
        """Allocate a new aligned buffer with proper memory alignment."""
        aligned_size = calculate_aligned_size(buffer_capacity)
        return torch.empty(
            aligned_size,
            device=device,
            dtype=torch.uint8,
            requires_grad=False,
        )

    def pack_tensor(buffer, tensor, used_bytes) -> int:
        """Pack tensor into buffer and return new used_bytes."""
        tensor_bytes = tensor.nbytes
        # reshape(-1) (not view(-1)): the params iterator may yield
        # non-contiguous tensors and view would raise on incompatible stride.
        buffer[used_bytes : used_bytes + tensor_bytes].data.copy_(
            tensor.data.reshape(-1).view(dtype=torch.uint8), non_blocking=True
        )
        return used_bytes + calculate_aligned_size(tensor_bytes)

    # Initialize ping-pong double buffering
    buffer_a: torch.Tensor | None = None
    buffer_b: torch.Tensor | None = None
    current_buffer: torch.Tensor | None = None

    def release_staging_buffers() -> None:
        """Release acyclic IPC buffers without scanning the worker object graph."""
        nonlocal buffer_a, buffer_b, current_buffer

        had_buffers = buffer_a is not None or buffer_b is not None
        current_buffer = None
        buffer_a = None
        buffer_b = None
        if had_buffers:
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()

    used_bytes = 0
    param_names = []
    await_recv = False
    count_of_groups = 0

    def send_current() -> None:
        """Send the tensors packed into the current buffer, if any."""
        nonlocal await_recv, count_of_groups, used_bytes, param_names
        if param_names:
            await_recv = send_buffer_group_overlap(
                current_buffer, param_names, used_bytes, await_recv
            )
            count_of_groups += 1
            used_bytes, param_names = 0, []

    def drain() -> None:
        """Send the remaining tensors and consume the pending acknowledgement."""
        nonlocal await_recv
        send_current()
        if await_recv:
            zmq_socket.recv()
            await_recv = False

    def pack_or_send(name, tensor) -> None:
        """Pack one tensor into the staging pair, or ship an oversized one alone."""
        nonlocal buffer_a, buffer_b, current_buffer, used_bytes, await_recv
        nonlocal count_of_groups
        aligned_size = calculate_aligned_size(tensor.nbytes)
        # Resolve the transfer device without allocating staging storage.
        # CPU exports still need CUDA storage for the IPC reducer.
        buffer_device = (
            current_buffer.device if current_buffer is not None else tensor.device
        )
        if buffer_device.type == "cpu" and torch.cuda.is_available():
            buffer_device = torch.device("cuda", torch.cuda.current_device())

        # A parameter larger than a single staging buffer cannot be packed
        # with ordinary parameters. Ship it on its own rather than failing
        # the refit. The staging buffers are sized from *free
        # memory* (NRL_REFIT_BUFFER_MEMORY_RATIO, default 0.3, halved again
        # for ping-pong) with no floor at the largest parameter, so a big
        # embedding can exceed one: DeepSeek-V3's model.embed_tokens.weight
        # is 1.73 GiB against a 1.65 GiB buffer.
        if aligned_size > buffer_size_bytes:
            send_current()

            # The regular staging pair is no longer needed for this
            # transfer. Wait for its last consumer before releasing it;
            # keeping both buffers alive can consume the only headroom
            # available for a multi-GiB expert parameter.
            if await_recv:
                zmq_socket.recv()
                await_recv = False
            release_staging_buffers()

            # The policy generators already yield contiguous tensors. A
            # uint8 view can therefore be exported through CUDA IPC
            # directly, avoiding a second allocation as large as the
            # parameter. Retain the copy fallback for other callers that
            # may yield a non-contiguous oversized tensor.
            direct_ipc_buffer = None
            oversized_buffer = None
            transfer_buffer = None
            try:
                # Only CUDA storage has a CUDA IPC reducer. A contiguous
                # CPU tensor (notably grouped-expert fallback output) must
                # still be copied to CUDA, but do so only after releasing
                # the regular ping-pong pair to recover enough headroom.
                if tensor.is_cuda and tensor.is_contiguous():
                    direct_ipc_buffer = tensor.reshape(-1).view(torch.uint8)
                    transfer_buffer = direct_ipc_buffer
                else:
                    oversized_buffer = torch.empty(
                        aligned_size,
                        device=buffer_device,
                        dtype=torch.uint8,
                        requires_grad=False,
                    )
                    pack_tensor(oversized_buffer, tensor, 0)
                    transfer_buffer = oversized_buffer

                await_recv = send_buffer_group_overlap(
                    transfer_buffer, [name], aligned_size, await_recv=False
                )
                count_of_groups += 1
                # The exported tensor or fallback buffer is not kept alive
                # across the next send, so consume its ACK before releasing
                # the last reference to its CUDA storage.
                zmq_socket.recv()
                await_recv = False
            finally:
                del transfer_buffer, direct_ipc_buffer, oversized_buffer
                torch.cuda.ipc_collect()
                torch.cuda.empty_cache()
            return

        # Oversized exports never use the regular pair. Allocate it only
        # when an ordinary parameter arrives, including after oversized ones.
        if buffer_a is None:
            buffer_a = allocate_buffer(buffer_device)
            buffer_b = allocate_buffer(buffer_device)
            current_buffer = buffer_a

        # Send the current buffer and switch to the other one when full.
        if used_bytes + aligned_size > buffer_capacity:
            send_current()
            current_buffer = buffer_b if current_buffer is buffer_a else buffer_a

        param_names.append(name)
        used_bytes = pack_tensor(current_buffer, tensor, used_bytes)

    try:
        if drain_between_groups:
            for group in params_generator:
                group = tuple(group)
                # Zero-sized tensors still need storage for a CUDA IPC handle.
                required_capacity = min(
                    buffer_size_bytes,
                    max(1, sum(calculate_aligned_size(t.nbytes) for _, t in group)),
                )
                if required_capacity > buffer_capacity:
                    # The previous group's ACKs have drained. Release the old
                    # pair before growing; retain capacity for reuse.
                    torch.cuda.current_stream().synchronize()
                    release_staging_buffers()
                    buffer_capacity = required_capacity
                for name, tensor in group:
                    pack_or_send(name, tensor)
                    del name, tensor
                del group
                # Drain before the producer's next-group sync so the two sides
                # never wait on opposite sides of it.
                drain()
        else:
            for name, tensor in params_generator:
                pack_or_send(name, tensor)
                # Drop this reference before requesting the next tensor so the
                # next export cannot overlap a large tensor already ACKed.
                del name, tensor

        drain()

        # The receiver synchronizes and drops every IPC view before ACKing a
        # group, so the final data ACK is the staging buffers' safe lifetime
        # boundary. Reclaim them before asking the receiver to run its final
        # post-load conversion, which can otherwise retain both large buffers
        # for the whole conversion and amplify a single-rank tail.
        torch.cuda.current_stream().synchronize()
        release_staging_buffers()
        zmq_socket.send_pyobj(IPCProtocol.COMPLETE)
        zmq_socket.recv()

        if rank == 0:
            print(
                f"{worker_name}: Packed {count_of_groups} groups of tensors", flush=True
            )

    except zmq.Again:
        timeout_ms = zmq_socket.getsockopt(zmq.RCVTIMEO)
        raise TimeoutError(
            f"{worker_name} (rank {rank}): ZMQ communication timeout after {timeout_ms}ms in policy worker side. "
            f"The generation worker may be dead or unresponsive. "
            f"This typically indicates the generation worker has crashed or is not responding to weight streaming."
        ) from None
    except zmq.ZMQError as e:
        raise RuntimeError(
            f"{worker_name} (rank {rank}): ZMQ error during weight streaming: {e} (errno: {e.errno}). "
            f"Error details: {e.strerror}. "
            f"This may indicate network issues or the peer process has terminated unexpectedly.\n"
            f"{traceback.format_exc()}"
        ) from e

    finally:
        # Tensor references are acyclic and deterministic; a full gc.collect()
        # scans the entire model object graph and can become a multi-second
        # rank straggler without releasing anything that refcounting cannot.
        release_staging_buffers()


# Positions in ``torch.multiprocessing.reductions.rebuild_cuda_tensor``'s
# argument tuple (unchanged since torch 1.x; see its signature).
_REBUILD_CUDA_TENSOR_ARG_DEVICE_INDEX = 6
_REBUILD_CUDA_TENSOR_ARG_STORAGE_HANDLE_INDEX = 7


def rebuild_cuda_tensor_from_ipc(
    cuda_ipc_handle: tuple, device_id: int
) -> torch.Tensor:
    """Rebuild a CUDA tensor from an IPC handle."""
    func = rebuild_cuda_tensor
    args = cuda_ipc_handle[0]
    list_args: list[Any] = list(args)
    list_args[_REBUILD_CUDA_TENSOR_ARG_DEVICE_INDEX] = device_id
    # The producer (training venv) may run a newer torch than this consumer;
    # see nemo_rl.utils.cuda_ipc for the version-byte compatibility rewrite.
    list_args[_REBUILD_CUDA_TENSOR_ARG_STORAGE_HANDLE_INDEX] = (
        normalize_cuda_ipc_handle(
            list_args[_REBUILD_CUDA_TENSOR_ARG_STORAGE_HANDLE_INDEX]
        )
    )
    return func(*list_args)


# ---------------------------------------------------------------------------
# SGLang weight-update plumbing (colocate IPC gather + disaggregate broadcast)
# ---------------------------------------------------------------------------
def _derive_engine_gpu_offsets(engine_gpu_counts: list[int]) -> list[int]:
    """Cumulative-sum offsets for a dense engine layout."""
    offsets: list[int] = []
    cursor = 0
    for c in engine_gpu_counts:
        offsets.append(cursor)
        cursor += c
    return offsets


def connect_colocate_topology(
    *,
    engine_gpu_counts: list[int],
    engine_gpu_offsets: Optional[list[int]] = None,
    worker_state: dict,
) -> None:
    """Generalized colocate rollout-engine connect for Automodel and Megatron.

    Builds a Gloo gather subgroup for each engine's GPU rank range and stashes
    rank-only routing state into ``worker_state``:

    - ``worker_state["_ipc_gather_group"]``: ``ProcessGroup`` covering this
      trainer rank's engine, or ``None`` if the rank is a placeholder /
      not covered by any engine.
    - ``worker_state["_ipc_gather_groups"]``: all subgroup handles created for
      this layout, retained so a rebuild can destroy every live group.
    - ``worker_state["_ipc_gather_src"]``: the source rank inside the gather
      group (the first GPU index of the covering engine), or ``None``.
    - ``worker_state["_ipc_engine_index"]``: index into the caller's engine
      list, or ``None``. The caller is responsible for resolving the actor
      handle / URL at call time so post-recover actor swaps are picked up.
    - ``worker_state["_ipc_layout_key"]``: cached topology signature so
      subsequent connects with the same layout are no-ops.

    All trainer ranks must enter this function collectively (each call to
    ``dist.new_group`` is collective). When the layout changes (e.g. a
    recovered engine resizes the topology) the cached subgroup is destroyed
    and rebuilt for the new layout.
    """
    if not engine_gpu_counts:
        raise ValueError("engine_gpu_counts must be non-empty")
    if engine_gpu_offsets is None:
        engine_gpu_offsets = _derive_engine_gpu_offsets(engine_gpu_counts)
    elif len(engine_gpu_offsets) != len(engine_gpu_counts):
        raise ValueError(
            "engine_gpu_offsets and engine_gpu_counts must have the same length, "
            f"got {len(engine_gpu_offsets)} vs {len(engine_gpu_counts)}"
        )

    layout_key = (tuple(engine_gpu_counts), tuple(engine_gpu_offsets))
    if worker_state.get("_ipc_layout_key") == layout_key:
        return

    old_groups = worker_state.get("_ipc_gather_groups")
    if old_groups is None:
        old_group = worker_state.get("_ipc_gather_group")
        old_groups = [old_group] if old_group is not None else []
    for old_group in old_groups:
        if not isinstance(old_group, dist.ProcessGroup):
            continue
        try:
            dist.destroy_process_group(old_group)
        except Exception:
            # Some torch builds raise when the group has no peers; safe to
            # ignore — the new group below replaces it.
            pass

    my_rank = dist.get_rank()
    new_group = None
    new_groups = []
    new_src: Optional[int] = None
    new_engine_idx: Optional[int] = None
    for i, (offset, count) in enumerate(
        zip(engine_gpu_offsets, engine_gpu_counts, strict=True)
    ):
        group_ranks = list(range(offset, offset + count))
        grp = dist.new_group(ranks=group_ranks, backend="gloo")
        new_groups.append(grp)
        if my_rank in group_ranks:
            new_group = grp
            new_src = offset
            new_engine_idx = i

    worker_state["_ipc_gather_group"] = new_group
    worker_state["_ipc_gather_groups"] = new_groups
    worker_state["_ipc_gather_src"] = new_src
    worker_state["_ipc_engine_index"] = new_engine_idx
    worker_state["_ipc_layout_key"] = layout_key
    worker_state.setdefault("weight_version", 0)


def _check_weight_sync_results(results: list) -> None:
    from collections.abc import Mapping

    for result in results:
        if isinstance(result, Mapping):
            success = result.get("success")
            error_msg = (
                result.get("error_message")
                or result.get("error")
                or result.get("message")
                or "unknown error"
            )
        elif hasattr(result, "success"):
            success = result.success
            error_msg = getattr(result, "error_message", "unknown error")
        else:
            continue

        if success is False:
            raise RuntimeError(
                f"SGLang weight sync failed on rollout engine: {error_msg}. "
                "Check SGLang version compatibility."
            )


def iter_named_tensor_buckets(
    params_generator: Iterable[tuple[str, torch.Tensor]],
    buffer_size_bytes: int,
) -> "Iterable[list[tuple[str, torch.Tensor]]]":
    """Group ``(name, tensor)`` pairs into buckets of at most ``buffer_size_bytes``.

    Waits on async DTensor redistributes (``.wait()``) before sizing, so the
    yielded tensors are always materialized and safe to serialize.
    """
    if buffer_size_bytes <= 0:
        raise ValueError(f"buffer_size_bytes must be positive, got {buffer_size_bytes}")

    bucket: list[tuple[str, torch.Tensor]] = []
    bucket_size = 0
    for name, tensor in params_generator:
        if hasattr(tensor, "wait"):
            tensor = tensor.wait()
        tensor_size = tensor.numel() * tensor.element_size()
        if bucket and bucket_size + tensor_size > buffer_size_bytes:
            yield bucket
            bucket = []
            bucket_size = 0
        bucket.append((name, tensor))
        bucket_size += tensor_size

    if bucket:
        yield bucket


def send_hf_buckets_via_ipc_actor_impl(
    *,
    bucket_iterator: Iterable[list[tuple[str, torch.Tensor]]],
    rollout_engines: list,
    worker_state: dict,
    weight_version: Optional[int] = None,
) -> None:
    """Send finalized HF tensor buckets to colocated SGLang engines via Ray IPC.

    Per bucket: group by dtype, serialize a ``FlattenedTensorBucket`` per
    dtype, ``dist.gather_object`` to the gather source rank, then on the
    source rank call ``ipc_engine.update_weights_from_tensor.remote(...)``
    once per dtype, **block on ``ray.get(refs)`` per chunk**, validate
    engine return values, synchronize all trainer ranks, then drop the
    trainer-side ``flattened_tensor`` references before moving on.

    The trainer-side topology (``_ipc_gather_group`` / ``_ipc_gather_src`` /
    ``_ipc_engine_index``) must already have been set up by
    :func:`connect_colocate_topology`. Placeholder ranks (no covering engine)
    return immediately — they must not call ``gather_object``. Non-source
    trainer ranks participate in the gather and completion broadcast; they
    don't issue Ray RPCs and don't ``ray.get``.

    Returns ``None``. Raises ``RuntimeError`` if any chunk fails on the
    engine side.
    """
    import ray

    from nemo_rl.models.generation.sglang.utils.train_utils import (
        FlattenedTensorBucket,
        MultiprocessingSerializer,
    )

    gather_group = worker_state.get("_ipc_gather_group")
    gather_src = worker_state.get("_ipc_gather_src")
    engine_idx = worker_state.get("_ipc_engine_index")

    if gather_group is None or gather_src is None or engine_idx is None:
        # Placeholder rank: skips the gather, but must still drain the iterator.
        # It lazily drives export_hf_weights, whose PP broadcast and TP gather
        # are collective over the whole trainer world.
        for _bucket in bucket_iterator:
            del _bucket
        return None

    if weight_version is None:
        worker_state["weight_version"] = worker_state.get("weight_version", 0) + 1
        weight_version = worker_state["weight_version"]

    ipc_engine = rollout_engines[engine_idx]
    my_rank = dist.get_rank()

    try:
        for bucket in bucket_iterator:
            if not bucket:
                continue

            # No async-collective ``.wait()`` here — Megatron's AutoBridge
            # yields plain ``torch.Tensor``, no DTensor wrapping.

            if getattr(FlattenedTensorBucket, "supports_multi_dtypes", False):
                by_dtype: dict = {"dtype": list(bucket)}
            else:
                by_dtype = {}
                for name, tensor in bucket:
                    by_dtype.setdefault(tensor.dtype, []).append((name, tensor))

            serialized: list[str] = []
            long_lived_tensors: list[dict] = []
            for _dtype, named_tensors in by_dtype.items():
                bkt = FlattenedTensorBucket(named_tensors=named_tensors)
                payload = {
                    "flattened_tensor": bkt.get_flattened_tensor(),
                    "metadata": bkt.get_metadata(),
                }
                long_lived_tensors.append(payload)
                serialized_payload = MultiprocessingSerializer.serialize(
                    payload, output_str=True
                )
                if not isinstance(serialized_payload, str):
                    raise TypeError("SGLang IPC serialization did not return text")
                serialized.append(serialized_payload)

            group_world = dist.get_world_size(gather_group)
            gathered = cast(
                Optional[list[Optional[list[str]]]],
                [None] * group_world if my_rank == gather_src else None,
            )
            dist.gather_object(
                serialized,
                object_gather_list=gathered,
                dst=gather_src,
                group=gather_group,
            )

            refs: list = []
            if my_rank == gather_src:
                if gathered is None or any(payload is None for payload in gathered):
                    raise RuntimeError("SGLang IPC gather returned incomplete payloads")
                gathered_payloads = cast(list[list[str]], gathered)
                num_dtypes = len(gathered_payloads[0])
                for i in range(num_dtypes):
                    refs.append(
                        ipc_engine.update_weights_from_tensor.remote(
                            serialized_named_tensors=[
                                payload[i] for payload in gathered_payloads
                            ],
                            load_format="flattened_bucket",
                            weight_version=str(weight_version),
                        )
                    )

            # The serialized IPC handles gathered on the source may point at
            # flattened tensors owned by non-source trainer ranks. Keep every
            # rank's tensors alive until the source finishes the engine RPCs.
            sync_error: Optional[str] = None
            source_exc: Optional[BaseException] = None
            if my_rank == gather_src:
                try:
                    results = ray.get(refs)
                    _check_weight_sync_results(results)
                except BaseException as exc:
                    source_exc = exc
                    sync_error = repr(exc)

            sync_state = [sync_error]
            dist.broadcast_object_list(sync_state, src=gather_src, group=gather_group)
            del long_lived_tensors, refs

            if source_exc is not None:
                raise source_exc
            if sync_state[0] is not None:
                raise RuntimeError(
                    f"SGLang IPC weight update failed on gather src rank "
                    f"{gather_src}: {sync_state[0]}"
                )
    finally:
        gc.collect()
        torch.cuda.empty_cache()

    return None


def init_process_group(
    backend: "str | dist.Backend | None" = None,
    init_method: Optional[str] = None,
    timeout: Optional[timedelta] = None,
    world_size: int = -1,
    rank: int = -1,
    store: "Optional[dist.Store]" = None,
    group_name: Optional[str] = None,
    pg_options: Any = None,
) -> "torch.distributed.ProcessGroup":
    """Create a side-by-side ``ProcessGroup`` without touching the default world.

    ``torch.distributed.init_process_group`` initializes the *default* world
    process group. Once the Megatron trainer has stood up its own world during
    Policy construction, calling it again to talk to SGLang either errors with
    "trying to initialize the default process group twice" or — depending on
    torch version — silently hangs in rendezvous against a peer that has
    already finished its own custom-group setup.

    Same approach as SGLang's ``sglang.srt.utils.common.init_custom_process_group``:
    replay the public API's wiring (rendezvous → ``PrefixStore`` →
    ``_new_process_group_helper``) but skip the "set as default PG" step, so
    multiple independent groups can coexist in the same process.

    Only one of ``init_method`` and ``store`` may be set; otherwise the
    rendezvous source is ambiguous.
    """
    from torch.distributed.distributed_c10d import (
        Backend,
        GroupName,
        PrefixStore,
        _get_default_group,
        _new_process_group_helper,
        _world,
        default_pg_timeout,
        rendezvous,
    )

    assert (store is None) or (init_method is None), (
        "Cannot specify both init_method and store."
    )

    if store is not None:
        assert world_size > 0, "world_size must be positive if using store"
        assert rank >= 0, "rank must be non-negative if using store"
    elif init_method is None:
        init_method = "env://"

    backend = Backend(backend) if backend else Backend("undefined")
    if timeout is None:
        timeout = default_pg_timeout

    if store is None:
        assert init_method is not None
        rendezvous_iterator = rendezvous(init_method, rank, world_size, timeout=timeout)
        store, rank, world_size = next(rendezvous_iterator)
        store.set_timeout(timeout)
        # PrefixStore so multiple co-tenant groups don't trample each other's keys.
        store = PrefixStore(group_name or "", store)

    group_name = GroupName(group_name or "")

    # ``pg_options`` was renamed to ``backend_options`` in PyTorch 2.6:
    #   https://github.com/pytorch/pytorch/commit/a0c7029a75628cd5fa8df83c0de0ea98ee7fd844
    # Use numeric tuple compare — string compare ``"2.10" >= "2.6"`` returns
    # False because ``"1"`` sorts before ``"6"`` lexicographically.
    _torch_mm = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    pg_options_kw = "backend_options" if _torch_mm >= (2, 6) else "pg_options"

    # Disable the ncclCommSplit path (see docstring). Safe to mutate here:
    # nothing else reads ``bound_device_id`` during group construction, and
    # refit setup does not create process groups from other threads.
    default_pg = _get_default_group() if dist.is_initialized() else None
    saved_bound_device_id = getattr(default_pg, "bound_device_id", None)
    if saved_bound_device_id is not None:
        default_pg.bound_device_id = None
    try:
        pg, _ = _new_process_group_helper(
            world_size,
            rank,
            [],
            backend,
            store,
            group_name=group_name,
            **{pg_options_kw: pg_options},
            timeout=timeout,
        )
    finally:
        if saved_bound_device_id is not None:
            default_pg.bound_device_id = saved_bound_device_id

    if not isinstance(pg, dist.ProcessGroup):
        raise RuntimeError("Torch returned an invalid custom process group")

    # Map identity ranks so collective ops can resolve member ranks for ``pg``.
    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}
    return pg


def connect_rollout_engines_from_distributed(
    *,
    group_name: str,
    rollout_engines: list,
    engine_gpu_counts: list[int],
) -> "torch.distributed.ProcessGroup":
    """Set up the SGLang NCCL weight-update group with trainer rank 0 as rank 0.

    Only trainer rank 0 broadcasts because the AutoBridge path restores
    full HF weights, not per-PP slices.

    The caller (a trainer) must invoke this only on rank 0; other ranks must
    not call it.
    """
    import ray

    from nemo_rl.distributed.virtual_cluster import _get_free_port_local

    master_address = ray._private.services.get_node_ip_address()
    master_port = _get_free_port_local()
    world_size = 1 + sum(engine_gpu_counts)

    refs = []
    rank_cursor = 1
    for engine, gpu_count in zip(rollout_engines, engine_gpu_counts, strict=True):
        refs.append(
            engine.init_weights_update_group.remote(
                master_address,
                master_port,
                rank_cursor,
                world_size,
                group_name,
                "nccl",
            )
        )
        rank_cursor += gpu_count

    group = init_process_group(
        backend="nccl",
        init_method=f"tcp://{master_address}:{master_port}",
        world_size=world_size,
        rank=0,
        group_name=group_name,
    )
    ray.get(refs)
    return group


def disconnect_rollout_engines_from_distributed(
    *,
    group_name: str,
    model_update_group: "torch.distributed.ProcessGroup",
    rollout_engines: list,
) -> None:
    """Tear down trainer-side and engine-side NCCL state for ``group_name``."""
    import ray
    from ray.exceptions import RayError

    refs = [
        engine.destroy_weights_update_group.remote(group_name)
        for engine in rollout_engines
    ]
    try:
        dist.destroy_process_group(model_update_group)
    except (RuntimeError, ValueError) as exc:
        warnings.warn(
            f"Failed to destroy the trainer side of SGLang weight-update group "
            f"{group_name!r}: {exc!r}",
            stacklevel=2,
        )
    try:
        ray.get(refs)
    except (RayError, RuntimeError) as exc:
        warnings.warn(
            f"Failed to destroy the engine side of SGLang weight-update group "
            f"{group_name!r}: {exc!r}",
            stacklevel=2,
        )


def broadcast_hf_buckets_via_distributed_impl(
    *,
    bucket_iterator: Iterable[list[tuple[str, torch.Tensor]]],
    rollout_engines: list,
    rollout_engine_lock,
    group_name: str,
    model_update_group: "torch.distributed.ProcessGroup",
    weight_version: int,
) -> None:
    """Broadcast finalized HF tensor buckets to SGLang via NCCL (rank 0 only).

    Per-bucket protocol: trainer rank 0 sends per-tensor metadata to every
    engine via Ray (``update_weights_from_distributed``), then issues one
    ``dist.broadcast`` per tensor over the NCCL group, then waits for the Ray
    refs to confirm engines finished loading the bucket.

    Trainer rank 0 acquires the rollout-engine lock for each bucket to serialize
    weight-update broadcasts. The generation side does not acquire it; pausing
    the health monitor keeps serving probes out of the refit phase.
    """
    import time as _time

    import ray

    for bucket in bucket_iterator:
        if not bucket:
            continue

        # No async-collective ``.wait()`` here — AutoBridge yields plain
        # ``torch.Tensor`` for the Megatron path (no DTensor wrapping).

        names = [name for name, _ in bucket]
        dtypes = [tensor.dtype for _, tensor in bucket]
        shapes = [tensor.shape for _, tensor in bucket]

        lock_timeout_s = 300
        lock_deadline = _time.monotonic() + lock_timeout_s
        while not ray.get(rollout_engine_lock.acquire.remote()):
            if _time.monotonic() >= lock_deadline:
                raise TimeoutError(
                    "Timed out after 300 seconds waiting for the SGLang "
                    "rollout-engine lock."
                )
            _time.sleep(0.1)
        try:
            refs = [
                engine.update_weights_from_distributed.remote(
                    names=names,
                    dtypes=dtypes,
                    shapes=shapes,
                    group_name=group_name,
                    weight_version=str(weight_version),
                )
                for engine in rollout_engines
            ]
            # broadcast needs contiguous buffers; AutoBridge yields views. Held
            # in a list because with async_op=True they must outlive wait().
            send_buffers = [
                tensor.data if tensor.data.is_contiguous() else tensor.data.contiguous()
                for _, tensor in bucket
            ]
            handles = [
                dist.broadcast(buffer, 0, group=model_update_group, async_op=True)
                for buffer in send_buffers
            ]
            for handle in handles:
                handle.wait()
            del send_buffers
            ray.get(refs)
        finally:
            ray.get(rollout_engine_lock.release.remote())
