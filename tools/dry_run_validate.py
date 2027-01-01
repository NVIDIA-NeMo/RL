#!/usr/bin/env -S uv run --no-project --python 3.13 --script -q
# /// script
# requires-python = ">=3.13"
# dependencies = ["omegaconf", "hydra-core", "pydantic", "pyyaml"]
# ///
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
"""CPU-only two-tier dry-run validator for NeMo-RL configs.

Tier 1: YAML + Hydra override expansion, SingleController compatibility checks,
        node/GPU cluster splitting, parallelism divisibility, batch alignment,
        Slurm allocation checks, and static external path checks.
Tier 2: Analytical per-GPU VRAM and KV-cache budget estimation from Hugging Face
        `config.json` (no weight loading), including CUDA context and margin.
        Capacity estimates are advisory and cannot fail a dry run.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import os
import subprocess
import sys
import types
import warnings
from collections.abc import Mapping, MutableSequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, cast

import yaml
from omegaconf import OmegaConf
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nemo_rl.utils.config import (  # noqa: E402
    load_config_with_inheritance,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
)

if TYPE_CHECKING:
    from nemo_rl.algorithms.grpo import MasterConfig as GrpoMaster
    from nemo_rl.algorithms.ppo import MasterConfig as PpoMaster
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.data import DataConfig
    from nemo_rl.environments.reward_model_environment import (
        RewardModelEnvironmentConfig,
    )
    from nemo_rl.models.generation.interfaces import GenerationConfig
    from nemo_rl.models.generation.trtllm.config import TrtllmConfig
    from nemo_rl.models.generation.vllm.config import VllmConfig
    from nemo_rl.models.policy import PolicyConfig

Severity = Literal["PASS", "INFO", "WARN", "FAIL"]
GIB = float(1024**3)

GPU_VRAM_PRESETS_GB: dict[str, float] = {
    "a100-40": 40.0,
    "a100": 80.0,
    "h100": 80.0,
    "h100-nvl": 94.0,
    "h200": 141.0,
    "b200": 180.0,
    "gb200": 186.0,
    "l40s": 48.0,
}

DTYPE_BYTES: dict[str, float] = {
    "float32": 4.0,
    "fp32": 4.0,
    "bfloat16": 2.0,
    "bf16": 2.0,
    "float16": 2.0,
    "fp16": 2.0,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "fp8_e5m2": 1.0,
    "e4m3": 1.0,
    "int8": 1.0,
    "nvfp4": 0.5,
    "fp4": 0.5,
    "int4": 0.5,
}


@dataclass
class CheckResult:
    """Record the severity, message and supporting data for one validation check."""

    tier: int
    category: str
    severity: Severity
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TopologySummary:
    """Describe the training and generation resources assigned to the recipe."""

    total_nodes: int
    gpus_per_node: int
    teacher_nodes: int
    value_nodes: int
    reward_model_nodes: int
    reward_model_gpus_per_node: int
    policy_nodes: int
    colocated: bool
    colocated_ppo_critic: bool
    train_nodes: int
    train_gpus_per_node: int
    train_total_gpus: int
    inference_nodes: int
    inference_gpus_per_node: int
    inference_total_gpus: int
    policy_backend: str
    policy_tp: int = 1
    policy_pp: int = 1
    policy_cp: int = 1
    policy_ep: int = 1
    policy_etp: int = 1
    policy_dp: Optional[int] = None
    generation_backend: str = "vllm"
    gen_tp: int = 1
    gen_pp: int = 1
    gen_ep: int = 1
    gen_num_engines: Optional[int] = None


@dataclass
class ModelArch:
    """Store model dimensions and parameter estimates used for memory calculations."""

    source: str
    model_type: str
    num_layers: int
    num_kv_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    tie_word_embeddings: bool
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    dense_params: int
    expert_params: int
    total_params: int
    active_params: int
    vision_params: int = 0
    has_vision_encoder: bool = False
    checkpoint_size_gib: Optional[float] = None


def _add(
    results: list[CheckResult],
    tier: int,
    category: str,
    severity: Severity,
    message: str,
    **details: Any,
) -> None:
    results.append(CheckResult(tier, category, severity, message, details))


def _dtype_bytes(dtype_str: Optional[str], default: float = 2.0) -> float:
    if not dtype_str:
        return default
    key = dtype_str.lower().replace("torch.", "")
    if key in DTYPE_BYTES:
        return DTYPE_BYTES[key]
    for token, size in (
        ("fp8", 1.0),
        ("e4m3", 1.0),
        ("e5m2", 1.0),
        ("fp4", 0.5),
        ("32", 4.0),
        ("16", 2.0),
    ):
        if token in key:
            return size
    return default


def _deep_get(d: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _is_ppo(cfg: dict[str, Any]) -> bool:
    return cfg.get("ppo") is not None


def _is_single_controller_config(cfg: dict[str, Any]) -> bool:
    # The entry point requires async_rl. Classic recipes also carry data_plane,
    # whose enabled flag is still an unparsed YAML value here.
    return "async_rl" in cfg


def _detect_local_gpu_vram_gb() -> Optional[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return round(float(out.splitlines()[0].strip()) / 1024.0, 1) if out else None
    except Exception:
        return None


def _non_colocated_teacher_nodes(
    cfg: dict[str, Any], gpus_per_node: int, results: list[CheckResult]
) -> int:
    """Mirror _non_colocated_teacher_node_count() from single_controller_utils/setup.py."""
    opd = cfg.get("on_policy_distillation")
    if isinstance(opd, dict) and opd.get("enabled", False):
        non_coloc = opd.get("non_colocated_teachers")
        if not isinstance(non_coloc, dict) or not non_coloc.get("enabled", False):
            return 0
        from nemo_rl.models.policy.teacher_worker_group import (
            create_teacher_configs_from_opd_config,
        )

        teachers = create_teacher_configs_from_opd_config(opd)
        for teacher in teachers:
            if teacher.gpus_per_node > gpus_per_node:
                _add(
                    results,
                    1,
                    "topology",
                    "FAIL",
                    f"OPD teacher {teacher.alias!r} requests {teacher.gpus_per_node} GPUs per node, but only {gpus_per_node} are available.",
                )
        return sum(teacher.num_nodes for teacher in teachers)

    return 0


def _dedicated_value_nodes(cfg: dict[str, Any]) -> int:
    if not _is_ppo(cfg):
        return 0
    val = cfg.get("value")
    if not isinstance(val, dict) or not val.get("dedicated"):
        return 0
    resources = val.get("resources")
    if isinstance(resources, BaseModel):
        return int(resources.model_dump()["num_nodes"] or 0)
    return int((resources or {}).get("num_nodes") or 0)


def _reward_model_reservation(
    cfg: dict[str, Any], num_nodes: int, gpus_per_node: int, results: list[CheckResult]
) -> Optional[tuple[int, int]]:
    """Return the nodes or per-node GPUs reserved for the reward model."""
    if _deep_get(cfg, "env", "should_use_nemo_gym", default=False):
        return 0, 0
    data_cfg = cfg.get("data") or {}
    from nemo_rl.config.utils import get_required_env_names

    env_names = get_required_env_names(cast("DataConfig", data_cfg))
    if "reward_model" not in env_names:
        return 0, 0

    rm_cfg = _deep_get(cfg, "env", "reward_model") or {}
    res = rm_cfg.get("resources") or {}
    rm_nodes = int(res.get("num_nodes", 0) or 0)
    rm_gpn = int(res.get("gpus_per_node", 0) or 0)
    if rm_nodes <= 0 or rm_gpn <= 0:
        _add(
            results,
            1,
            "topology",
            "FAIL",
            f"env.reward_model.resources requires positive num_nodes and gpus_per_node; got num_nodes={rm_nodes}, gpus_per_node={rm_gpn}.",
        )
        return None
    if rm_gpn > gpus_per_node:
        _add(
            results,
            1,
            "topology",
            "FAIL",
            f"env.reward_model.resources.gpus_per_node={rm_gpn} exceeds cluster.gpus_per_node={gpus_per_node}.",
        )
        return None
    if _is_single_controller_config(cfg):
        rm_auto = rm_cfg.get("automodel_cfg") or {}
        rm_mp = (
            int(rm_auto.get("tensor_parallel_size", 1) or 1)
            * int(rm_auto.get("context_parallel_size", 1) or 1)
            * int(rm_auto.get("pipeline_parallel_size", 1) or 1)
        )
        rm_dp = (rm_nodes * rm_gpn) // max(rm_mp, 1)
        if rm_dp > 1:
            _add(
                results,
                1,
                "topology",
                "FAIL",
                f"env.reward_model would run {rm_dp} DP copies ({rm_nodes * rm_gpn} GPUs / MP={rm_mp}); SingleController supports 1 DP copy.",
            )
            return None
    if num_nodes == 1:
        if rm_nodes != 1:
            _add(
                results,
                1,
                "topology",
                "FAIL",
                f"env.reward_model.resources.num_nodes={rm_nodes} exceeds cluster.num_nodes=1.",
            )
            return None
    from nemo_rl.config.utils import get_reward_model_reservation

    nodes, gpus = get_reward_model_reservation(
        cast("RewardModelEnvironmentConfig", rm_cfg), num_nodes
    )
    return int(nodes), int(gpus)


def _detect_policy_backend(policy: Mapping[str, Any]) -> str:
    if _deep_get(policy, "megatron_cfg", "enabled", default=False):
        return "megatron"
    if _deep_get(policy, "automodel_cfg", "enabled", default=False):
        return "automodel"
    return "unknown"


# --- Tier 1: Config expansion, compatibility, topology & alignment ---


def expand_config(
    config_path: str, overrides: list[str]
) -> tuple[Optional[dict[str, Any]], list[str], list[CheckResult]]:
    """Return the resolved recipe, its inheritance chain and validation results."""
    results: list[CheckResult] = []
    register_omegaconf_resolvers()

    resolved_path = Path(config_path)
    if not resolved_path.exists():
        _add(results, 1, "config_load", "FAIL", f"Config file not found: {config_path}")
        return None, [], results

    paths: list[Path] = []
    defaults_chain: list[str] = []
    try:
        cfg = load_config_with_inheritance(resolved_path, loaded_paths=paths)
        defaults_chain = [
            str(path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path)
            for path in dict.fromkeys(paths)
        ]
        if overrides:
            cfg = parse_hydra_overrides(cfg, overrides)
        resolved = OmegaConf.to_container(cfg, resolve=True)
        if not isinstance(resolved, dict):
            _add(results, 1, "config_load", "FAIL", "Resolved config is not a mapping.")
            return None, defaults_chain, results
        raw = cast(dict[str, Any], resolved)
    except Exception as exc:
        _add(results, 1, "config_load", "FAIL", f"Config expansion failed: {exc}")
        return None, defaults_chain, results

    _add(
        results,
        1,
        "config_load",
        "PASS",
        f"Expanded config from {config_path} ({len(overrides)} CLI override(s), "
        f"{len(defaults_chain) - 1} inherited parent(s))",
        defaults_chain=defaults_chain,
    )

    try:
        _ensure_dry_run_import_stubs()
        from nemo_rl.config.validation.outdated_checks import check_outdated_config

        check_outdated_config(raw)
        _add(results, 1, "outdated_keys", "PASS", "No outdated config keys found")
    except ImportError as exc:
        _add(
            results,
            1,
            "outdated_keys",
            "WARN",
            f"Skipped check_outdated_config ({exc}); outdated-key coverage is reduced",
        )
    except Exception as exc:
        _add(
            results, 1, "outdated_keys", "FAIL", f"Outdated config check failed: {exc}"
        )

    return raw, defaults_chain, results


_STUBS_INSTALLED = False
_OPTIONAL_RUNTIME_ROOTS = (
    "torch",
    "transformers",
    "ray",
    "numpy",
    "nemo",
    "datasets",
    "PIL",
    "requests",
    "multistorageclient",
    "tensordict",
    "pyarrow",
    "scipy",
    "einops",
    "accelerate",
    "huggingface_hub",
    "vllm",
    "sglang",
    "megatron",
    "tqdm",
    "rich",
    "wandb",
    "mlflow",
    "tensorboard",
    "swanlab",
    "aiohttp",
    "httpx",
    "fastapi",
    "uvicorn",
    "pydantic_settings",
    "psutil",
    "pynvml",
    "nvtx",
    "tensorrt_llm",
    "cloudpickle",
    "torchdata",
    "prometheus_client",
    "zmq",
    "openai",
    "anthropic",
    "tiktoken",
    "sentencepiece",
    "tokenizers",
    "regex",
    "matplotlib",
    "soundfile",
    "librosa",
    "cv2",
    "torchaudio",
    "torchvision",
    "av",
    "decord",
    "qwen_vl_utils",
    "absl",
    "sympy",
    "math_verify",
    "latex2sympy2_extended",
    "word2number",
    "fire",
    "pandas",
    "h5py",
    "lxml",
    "bs4",
    "nltk",
    "rouge_score",
    "sacrebleu",
)


class _AnyStubMeta(type):
    def __getattr__(cls, _name: str) -> Any:
        return _AnyStub

    def __getitem__(cls, _item: Any) -> Any:
        return _AnyStub

    def __or__(cls, _other: Any) -> Any:
        return _AnyStub

    def __ror__(cls, _other: Any) -> Any:
        return _AnyStub


class _AnyStub(metaclass=_AnyStubMeta):
    def __init__(self, *_a: Any, **_kw: Any) -> None:
        pass

    def __call__(self, *a: Any, **kw: Any) -> Any:
        return a[0] if (len(a) == 1 and callable(a[0]) and not kw) else self

    def __getattr__(self, _name: str) -> Any:
        return _AnyStub()

    def __getitem__(self, _item: Any) -> Any:
        return _AnyStub()

    def __iter__(self) -> Any:
        # Without this guard, Python calls __getitem__ with increasing indices forever.
        raise ImportError("Cannot inspect data from a stubbed runtime dependency")

    def __or__(self, _other: Any) -> Any:
        return _AnyStub

    def __ror__(self, _other: Any) -> Any:
        return _AnyStub


class _StubModule(types.ModuleType):
    __path__: MutableSequence[str] = []
    __version__ = "0.0.0"

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return _AnyStub


class _MissingRuntimeFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, roots: tuple[str, ...]) -> None:
        self.roots = {r for r in roots if importlib.util.find_spec(r) is None}

    def find_spec(self, fullname: str, _path: Any, _target: Any = None) -> Any:
        if fullname.split(".", 1)[0] in self.roots:
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec: Any) -> types.ModuleType:
        return _StubModule(spec.name)

    def exec_module(self, module: types.ModuleType) -> None:
        pass


def _ensure_dry_run_import_stubs() -> None:
    """Stub missing runtime-only deps so pure-Python config validators run on CPU-only envs."""
    global _STUBS_INSTALLED
    if _STUBS_INSTALLED:
        return
    _STUBS_INSTALLED = True

    @contextlib.contextmanager
    def _noop_cm(*_a: Any, **_kw: Any):
        yield None

    def _noop_fn(*_a: Any, **_kw: Any):
        return None

    try:
        import nemo.lens as _nl
    except Exception:
        _nl = None

    if _nl is not None:
        for attr, stub in (
            ("span_attributes", _noop_fn),
            ("safe_set_span_attributes", _noop_fn),
            ("managed_span", _noop_cm),
            ("span_cm", _noop_cm),
            ("is_span_group_enabled", lambda *_a, **_kw: False),
        ):
            if not hasattr(_nl, attr):
                setattr(_nl, attr, stub)

    finder = _MissingRuntimeFinder(_OPTIONAL_RUNTIME_ROOTS)
    if finder.roots:
        sys.meta_path.append(finder)


def _configure_preflight_generation(master: MasterConfig | GrpoMaster) -> None:
    """Apply the launcher defaults to the runtime copy before validating placement."""
    # Gym exposes the server only after vLLM resolves its tokenizer setting.
    generation = master.policy["generation"]
    if generation["backend"] == "vllm":
        from nemo_rl.models.generation import (
            configure_generation_backend,
            draft_full_refit_enabled,
        )
        from nemo_rl.models.policy.draft_config import draft_refit_enabled

        megatron = master.policy.get("megatron_cfg") or {}
        configure_generation_backend(
            generation,
            has_refit_draft_weights=draft_refit_enabled(master.policy.get("draft")),
            trains_mtp=bool(megatron.get("enabled") and megatron.get("mtp_num_layers")),
            draft_full_refit=draft_full_refit_enabled(
                cast(dict[str, Any], master.policy)
            ),
        )
    if master.env.get("should_use_nemo_gym"):
        from nemo_rl.environments.nemo_gym import setup_nemo_gym_config

        setup_nemo_gym_config(master, tokenizer=None)


def run_sc_compatibility_checks(
    cfg: dict[str, Any], results: list[CheckResult]
) -> MasterConfig | None:
    """Return the validated configuration for checks that depend on topology."""
    if not _is_single_controller_config(cfg):
        _add(
            results,
            1,
            "sc_validator",
            "INFO",
            "Non-SingleController (classic) recipe detected; skipping SingleController-only checks",
        )
        return None

    legacy_key = "ppo.async_ppo" if _is_ppo(cfg) else "grpo.async_grpo"
    legacy_val = _deep_get(cfg, *legacy_key.split("."))

    try:
        _ensure_dry_run_import_stubs()
        from nemo_rl.algorithms.single_controller_utils.config import (
            MasterConfig,
            validate_single_controller_config,
        )
        from nemo_rl.config import EntryPoint, validate_config

        # Keep production diagnostics out of JSON and YAML on stdout.
        with (
            contextlib.redirect_stdout(sys.stderr),
            warnings.catch_warnings(record=True) as notices,
        ):
            warnings.simplefilter("always", UserWarning)
            master = validate_config(
                copy.deepcopy(cfg),
                entrypoint=EntryPoint.SINGLE_CONTROLLER,
                config_type=MasterConfig,
            )
            from nemo_rl.models.generation.vllm.config import (
                materialize_vllm_video_config,
            )

            materialize_vllm_video_config(
                cast(dict[str, Any], master.policy),
                cast(dict[str, Any], master.data),
            )
            _configure_preflight_generation(master)
            validate_single_controller_config(master)
            if master.policy["generation"]["backend"] == "vllm":
                from nemo_rl.models.generation.vllm.vllm_generation import (
                    VllmGeneration,
                )

                VllmGeneration.validate_settings(master)
        for notice in notices:
            _add(results, 1, "sc_validator", "WARN", str(notice.message))
        _add(
            results,
            1,
            "sc_validator",
            "PASS",
            "Passed production validate_config() + validate_single_controller_config()",
        )
        return master
    except ImportError as exc:
        _add(
            results,
            1,
            "sc_validator",
            "WARN",
            f"Full validate_config() / validate_single_controller_config() skipped ({exc}); "
            "running lightweight SC compatibility checks with reduced coverage",
        )
    except Exception as exc:
        _add(
            results,
            1,
            "sc_validator",
            "FAIL",
            f"Production SingleController validation failed: {exc}",
        )
        return None

    if legacy_val is not None:
        _add(
            results,
            1,
            "sc_compat",
            "FAIL",
            f"SingleController requires `{legacy_key}: null`; use `async_rl.*` instead.",
        )
    if not _deep_get(cfg, "data_plane", "enabled", default=False):
        _add(
            results,
            1,
            "sc_compat",
            "FAIL",
            "SingleController requires `data_plane.enabled=true`.",
        )

    policy = cfg.get("policy") or {}
    enabled = [
        b
        for b in ("megatron_cfg", "automodel_cfg")
        if bool(_deep_get(policy, b, "enabled", default=False))
    ]
    if len(enabled) > 1:
        _add(
            results,
            1,
            "sc_compat",
            "FAIL",
            f"Multiple policy backends enabled simultaneously: {', '.join(f'policy.{b}.enabled' for b in enabled)}.",
        )
    elif not enabled:
        _add(
            results,
            1,
            "sc_compat",
            "FAIL",
            "No policy backend enabled (`policy.megatron_cfg.enabled` or `policy.automodel_cfg.enabled`).",
        )

    gen = policy.get("generation") or {}
    gen_backend = gen.get("backend", "vllm")
    if bool(
        _deep_get(gen, "colocated", "enabled", default=False)
    ) and gen_backend not in ("megatron", "vllm", "sglang"):
        _add(
            results,
            1,
            "sc_compat",
            "WARN",
            f"Unrecognized generation backend `{gen_backend}` with colocated=true.",
        )

    if (
        _deep_get(cfg, "env", "should_use_nemo_gym", default=False)
        and gen_backend == "vllm"
    ):
        if not _deep_get(gen, "vllm_cfg", "expose_http_server", default=False):
            _add(
                results,
                1,
                "sc_compat",
                "WARN",
                "`env.should_use_nemo_gym=true` typically requires `policy.generation.vllm_cfg.expose_http_server=true`.",
            )

    if not any(r.severity == "FAIL" for r in results):
        _add(
            results,
            1,
            "sc_compat",
            "PASS",
            "Passed lightweight SingleController compatibility checks",
        )
    return None


def _validated_classic_config(cfg: dict[str, Any]) -> GrpoMaster | PpoMaster:
    """Use the classic entry point to validate and normalize the training policy."""
    from nemo_rl.config import EntryPoint, validate_config

    if _is_ppo(cfg):
        from nemo_rl.algorithms.ppo import MasterConfig as PpoMaster

        return validate_config(cfg, entrypoint=EntryPoint.PPO, config_type=PpoMaster)
    from nemo_rl.algorithms.grpo import MasterConfig as GrpoMaster

    grpo = validate_config(
        copy.deepcopy(cfg), entrypoint=EntryPoint.GRPO, config_type=GrpoMaster
    )
    if grpo.env.get("should_use_nemo_gym"):
        _configure_preflight_generation(grpo)
    return grpo


def _check_policy_parallelism(
    policy: Mapping[str, Any],
    topo: TopologySummary,
    results: list[CheckResult],
    *,
    role: str = "policy",
) -> None:
    backend = topo.policy_backend
    if backend == "megatron":
        pcfg = policy.get("megatron_cfg") or {}
        if (policy.get("logprob_chunk_size") or 0) > 0 and not pcfg.get(
            "defer_fp32_logits"
        ):
            _add(
                results,
                1,
                "policy_parallel",
                "FAIL",
                f"Megatron logprob chunking requires {role}.megatron_cfg.defer_fp32_logits=true.",
            )
        if (
            pcfg.get("use_fused_linear_logprobs")
            and pcfg.get("context_parallel_size", 1) > 1
        ):
            _add(
                results,
                1,
                "policy_parallel",
                "FAIL",
                f"Megatron fused linear logprobs require {role}.megatron_cfg.context_parallel_size=1.",
            )
        if (
            pcfg.get("use_fused_linear_logprobs")
            and (pcfg.get("fused_linear_logprobs_chunk_size") or 0) <= 0
        ):
            _add(
                results,
                1,
                "policy_parallel",
                "FAIL",
                f"Set {role}.megatron_cfg.fused_linear_logprobs_chunk_size to a positive integer. "
                f"Got {pcfg.get('fused_linear_logprobs_chunk_size')!r}.",
            )
        tp = int(pcfg.get("tensor_model_parallel_size", 1))
        pp = int(pcfg.get("pipeline_model_parallel_size", 1))
        cp = int(pcfg.get("context_parallel_size", 1))
        ep = int(pcfg.get("expert_model_parallel_size", 1))
        etp_raw = pcfg.get("expert_tensor_parallel_size")
        etp = int(etp_raw) if etp_raw is not None else tp
        label = "Megatron"
    elif backend == "automodel":
        key = "automodel_cfg"
        pcfg = policy.get(key) or {}
        tp = int(pcfg.get("tensor_parallel_size", 1))
        pp = int(pcfg.get("pipeline_parallel_size", 1))
        cp = int(pcfg.get("context_parallel_size", 1))
        ep = int(pcfg.get("expert_parallel_size", 1))
        etp = 1
        label = backend
    else:
        return

    if any(size <= 0 for size in (tp, pp, cp, ep, etp)):
        _add(
            results,
            1,
            "policy_parallel",
            "FAIL",
            f"{role} parallel sizes must be positive.",
        )
        return
    topo.policy_tp, topo.policy_pp, topo.policy_cp = tp, pp, cp
    topo.policy_ep, topo.policy_etp = ep, etp

    mp = tp * pp * cp
    if topo.train_total_gpus % mp != 0:
        _add(
            results,
            1,
            "policy_parallel",
            "FAIL",
            f"{label} TP*PP*CP ({tp}*{pp}*{cp}={mp}) does not divide training GPUs ({topo.train_total_gpus}).",
        )
    else:
        topo.policy_dp = topo.train_total_gpus // mp
        if backend == "automodel":
            if topo.train_total_gpus == 1 and pcfg.get("cpu_offload"):
                _add(
                    results,
                    1,
                    "policy_parallel",
                    "FAIL",
                    "AutoModel CPU offload requires more than one training GPU. "
                    f"Set {role}.automodel_cfg.cpu_offload=false.",
                )
                return
            replicas = int(pcfg.get("dp_replicate_size", 1))
            if replicas != 1 and (
                replicas <= 0 or replicas >= topo.policy_dp or topo.policy_dp % replicas
            ):
                _add(
                    results,
                    1,
                    "policy_parallel",
                    "FAIL",
                    f"dp_replicate_size={replicas} must be 1 or a positive proper divisor of policy_dp={topo.policy_dp}.",
                )
                return
        etp_str = f", ETP={etp}" if backend == "megatron" else ""
        _add(
            results,
            1,
            "policy_parallel",
            "PASS",
            f"{label} parallelism valid: TP={tp}, PP={pp}, CP={cp}, EP={ep}{etp_str} "
            f"-> policy_dp={topo.policy_dp} across {topo.train_total_gpus} train GPUs",
        )

    if ep > 1 or (backend == "megatron" and etp > 1):
        if backend == "megatron" and topo.policy_dp is not None:
            emp = pp * ep * etp
            if topo.train_total_gpus % emp != 0:
                _add(
                    results,
                    1,
                    "policy_parallel",
                    "FAIL",
                    f"Megatron MoE PP*EP*ETP ({pp}*{ep}*{etp}={emp}) does not divide training GPUs ({topo.train_total_gpus}).",
                )
        elif backend == "automodel" and topo.train_total_gpus % (ep * pp):
            # Expert groups must fit inside each pipeline stage.
            _add(
                results,
                1,
                "policy_parallel",
                "FAIL",
                f"Automodel EP*PP={ep * pp} does not divide training GPUs ({topo.train_total_gpus}).",
            )

    if backend == "megatron" and tp > topo.train_gpus_per_node:
        _add(
            results,
            1,
            "policy_parallel",
            "WARN",
            f"Megatron TP={tp} exceeds train_gpus_per_node={topo.train_gpus_per_node} (cross-node TP).",
        )


def _check_gen_parallelism(
    gen: dict[str, Any], topo: TopologySummary, results: list[CheckResult]
) -> None:
    inf_gpus = topo.inference_total_gpus
    if topo.generation_backend == "vllm":
        vcfg = gen.get("vllm_cfg") or {}
        required = (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "expert_parallel_size",
            "gpu_memory_utilization",
            "max_model_len",
            "precision",
            "enforce_eager",
            "async_engine",
        )
        missing = [name for name in required if name not in vcfg]
        if missing:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"Missing policy.generation.vllm_cfg settings: {', '.join(missing)}.",
            )
            return
        utilization = vcfg.get("gpu_memory_utilization")
        if utilization is None or not 0 < float(utilization) <= 1:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"vLLM gpu_memory_utilization must be in (0, 1], got {utilization!r}.",
            )
            return
        cache_bytes = _deep_get(gen, "vllm_kwargs", "kv_cache_memory_bytes")
        if cache_bytes is not None and int(cache_bytes) <= 0:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                "kv_cache_memory_bytes must be positive.",
            )
            return
        if int(vcfg["max_model_len"]) <= 0:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                "vLLM max_model_len must be positive.",
            )
            return
        from pydantic import StrictInt, TypeAdapter

        degree = TypeAdapter(StrictInt)
        sizes = (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "expert_parallel_size",
        )
        for key in sizes:
            try:
                degree.validate_python(vcfg[key])
            except ValueError as exc:
                raise ValueError(
                    f"vllm_cfg.{key} must be an integer, got {vcfg[key]!r}. "
                    "Fractions and infinity are invalid."
                ) from exc
        vtp, vpp, vep = (vcfg[key] for key in sizes)
        if any(size <= 0 for size in (vtp, vpp, vep)):
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                "vLLM parallel sizes must be positive.",
            )
            return
        topo.gen_tp, topo.gen_pp, topo.gen_ep = vtp, vpp, vep
        vmp = vtp * vpp
        if inf_gpus % vmp != 0:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"vLLM TP*PP ({vtp}*{vpp}={vmp}) does not divide inference GPUs ({inf_gpus}).",
            )
        elif vmp <= topo.inference_gpus_per_node and topo.inference_gpus_per_node % vmp:
            # Only engines wider than one node use a unified placement group.
            raise ValueError(
                f"vLLM TP*PP={vmp} must divide the {topo.inference_gpus_per_node} inference GPUs per node."
            )
        elif vep > 1 and (vep % vtp or inf_gpus % (vep * vpp)):
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"vLLM EP={vep} must be a multiple of TP={vtp} and EP*PP must divide {inf_gpus} GPUs.",
            )
        else:
            topo.gen_num_engines = inf_gpus // vmp
            _add(
                results,
                1,
                "gen_parallel",
                "PASS",
                f"vLLM parallelism valid: TP={vtp}, PP={vpp}, EP={vep} "
                f"-> {topo.gen_num_engines} engine replica(s) across {inf_gpus} inference GPUs",
            )
        if vtp > topo.inference_gpus_per_node:
            _add(
                results,
                1,
                "gen_parallel",
                "WARN",
                f"vLLM TP={vtp} exceeds inference_gpus_per_node={topo.inference_gpus_per_node} (cross-node TP).",
            )
    elif topo.generation_backend == "trtllm":
        from nemo_rl.models.generation.disagg_layout import (
            plan_engines,
            resolve_disagg_layout,
        )
        from nemo_rl.models.generation.trtllm.config import (
            resolve_role_overrides,
            role_tensor_parallel_size,
        )

        resolved = resolve_role_overrides(cast("TrtllmConfig", gen))
        layout = resolve_disagg_layout(resolved)
        shared = resolved["trtllm_cfg"]
        if not shared.get("max_model_len"):
            raise ValueError("Set policy.generation.trtllm_cfg.max_model_len.")
        tp = int(shared["tensor_parallel_size"])
        if tp <= 0:
            raise ValueError("Set a positive TRT-LLM tensor_parallel_size.")
        roles, widths, replicas = plan_engines(
            inf_gpus,
            layout=layout,
            aggregated_width=tp,
            prefill_width=role_tensor_parallel_size(resolved, "prefill")
            if layout.enabled
            else tp,
            decode_width=role_tensor_parallel_size(resolved, "decode")
            if layout.enabled
            else tp,
            backend_cfg_key="trtllm_cfg",
        )
        per_node = topo.inference_gpus_per_node
        if max(widths) > per_node:
            if topo.colocated:
                raise ValueError(
                    "TRT-LLM cross-node engines require non-colocated generation."
                )
        else:
            # Node-local placement assigns engines in replica order.
            used = 0
            for width in widths:
                if used + width > per_node:
                    raise ValueError(
                        f"TRT-LLM engine widths {widths} cannot tile {per_node} GPUs per node."
                    )
                used = (used + width) % per_node
        topo.gen_tp = tp
        topo.gen_num_engines = len(roles)
        _add(
            results,
            1,
            "gen_parallel",
            "PASS",
            f"TRT-LLM uses {replicas} replicas with engine widths {widths}.",
        )
    elif topo.generation_backend == "sglang":
        scfg = gen.get("sglang_cfg") or {}
        server = scfg.get("sglang_server_config") or {}
        from nemo_rl.models.generation.sglang.config import SGLangServerConfig

        required = (
            "tp_size",
            "pp_size",
            "dp_size",
            "ep_size",
            "random_seed",
            "skip_server_warmup",
            "sglang_fault_tolerance_config",
        )
        missing = [key for key in required if scfg.get(key) is None]
        if "context_length" not in scfg:
            missing.append("context_length")
        for key in sorted(SGLangServerConfig.__required_keys__):
            if server.get(key) is None:
                missing.append(f"sglang_server_config.{key}")
        engine_size = server.get("num_gpus_per_engine")
        if missing or engine_size is None:
            if engine_size is None:
                missing.append("sglang_server_config.num_gpus_per_engine")
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"Missing policy.generation.sglang_cfg settings: {', '.join(missing)}.",
            )
            return
        from pydantic import PositiveInt, TypeAdapter

        # The launcher uses these values directly for list sizes and rank assignment.
        size = TypeAdapter(PositiveInt)
        for section, keys in (
            (scfg, ("tp_size", "pp_size", "dp_size", "ep_size")),
            (server, ("num_gpus", "num_gpus_per_engine")),
        ):
            for key in keys:
                try:
                    size.validate_python(section.get(key), strict=True)
                except ValueError as exc:
                    raise ValueError(
                        f"SGLang {key} must be a positive integer."
                    ) from exc
        stp, spp = scfg["tp_size"], scfg["pp_size"]
        gpus_per_engine = engine_size
        topo.gen_tp, topo.gen_pp, topo.gen_ep = stp, spp, scfg["ep_size"]
        # SGLang currently supports one pipeline stage with one GPU per TP rank.
        if spp != 1 or gpus_per_engine != stp:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"SGLang requires PP=1 and GPUs/engine ({gpus_per_engine}) equal to TP ({stp}), got PP={spp}.",
            )
            return
        if gpus_per_engine > inf_gpus:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"SGLang GPUs/engine ({gpus_per_engine}, tp_size={stp}) exceeds inference GPUs ({inf_gpus}).",
            )
            return
        server_gpus = server["num_gpus"]
        if server_gpus > inf_gpus or server_gpus % gpus_per_engine:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"SGLang needs a positive multiple of {gpus_per_engine} GPUs within {inf_gpus} available, got {server_gpus}.",
            )
            return
        # A cross-node SGLang engine uses every GPU allocated on each node.
        per_node = topo.inference_gpus_per_node
        if gpus_per_engine > per_node and gpus_per_engine % per_node:
            _add(
                results,
                1,
                "gen_parallel",
                "FAIL",
                f"SGLang GPUs/engine ({gpus_per_engine}) must be a multiple of "
                f"inference GPUs per node ({per_node}) when spanning nodes.",
            )
            return
        topo.gen_num_engines = server_gpus // gpus_per_engine
        _add(
            results,
            1,
            "gen_parallel",
            "PASS",
            f"SGLang parallelism valid: tp_size={stp}, gpus_per_engine={gpus_per_engine} -> {topo.gen_num_engines} engine replica(s)",
        )
        if stp > topo.inference_gpus_per_node:
            _add(
                results,
                1,
                "gen_parallel",
                "WARN",
                f"SGLang tp_size={stp} exceeds inference_gpus_per_node={topo.inference_gpus_per_node} (cross-node TP).",
            )


def _check_token_budgets(
    model: Mapping[str, Any],
    role: str,
    results: list[CheckResult],
    *,
    single_controller: bool,
    rollout_length: int,
    logprobs_required: bool,
    validated_automodel: bool = False,
) -> None:
    """Check the microbatch limits consumed by each active train or forward pass."""
    dynamic = _deep_get(model, "dynamic_batching", "enabled", default=False)
    if "sequence_packing" not in model:
        raise ValueError(
            f"Set {role}.sequence_packing.enabled=false to disable packing."
        )
    if not dynamic and not model["sequence_packing"]["enabled"]:
        return
    mode = "dynamic_batching" if dynamic else "sequence_packing"
    settings = model[mode]
    minimum = 1
    if not dynamic:
        # Even the shortest nonempty row occupies one padding multiple.
        if role == "policy":
            minimum = int(model["make_sequence_length_divisible_by"])
        else:
            backend = _detect_policy_backend(model)
            if backend == "megatron":
                layout = model["megatron_cfg"]
                tp = int(layout["tensor_model_parallel_size"])
            else:
                layout = model["automodel_cfg"]
                tp = int(layout["tensor_parallel_size"])
            cp = int(layout["context_parallel_size"])
            minimum = tp * (2 * cp if cp > 1 else 1)
        if minimum <= 0:
            raise ValueError(f"{role} packing alignment must be positive.")
    if dynamic:
        rounding = int(settings.get("sequence_length_round") or 0)
        if rounding <= 0:
            raise ValueError(
                f"{role}.{mode}.sequence_length_round must be positive, got {rounding}."
            )
        if not validated_automodel:
            length = rollout_length
            minimum = max(1, (length + rounding - 1) // rounding * rounding)
            if not single_controller:
                # Classic batching caps padding at the already aligned input width.
                alignment = int(model.get("make_sequence_length_divisible_by", 1))
                if alignment <= 0:
                    raise ValueError(
                        f"{role}.make_sequence_length_divisible_by must be positive."
                    )
                width = (length + alignment - 1) // alignment * alignment
                minimum = max(1, min(minimum, width))

    keys = ["train_mb_tokens"]
    if logprobs_required:
        keys.append("logprob_mb_tokens")
    for key in keys:
        budget = int(settings.get(key) or 0)
        if budget < minimum:
            _add(
                results,
                1,
                "dynamic_batching" if dynamic else "batch_alignment",
                "FAIL",
                f"{role}.{mode}.{key}={budget} must be at least {minimum} tokens.",
            )


def _check_batch_alignment(
    cfg: dict[str, Any],
    policy: dict[str, Any],
    topo: TopologySummary,
    results: list[CheckResult],
    *,
    validated_automodel: bool = False,
    logprobs_required: bool = True,
) -> None:
    if topo.policy_dp is None:
        return
    gbs = int(policy.get("train_global_batch_size", 0) or 0)
    mbs = int(policy.get("train_micro_batch_size", 1))
    if gbs <= 0:
        _add(
            results,
            1,
            "batch_alignment",
            "FAIL",
            f"Set policy.train_global_batch_size to a positive integer, got {gbs}.",
        )
        return
    if mbs <= 0:
        _add(
            results,
            1,
            "batch_alignment",
            "FAIL",
            "Training microbatch size must be positive.",
        )
        return
    _check_token_budgets(
        policy,
        "policy",
        results,
        single_controller=_is_single_controller_config(cfg),
        rollout_length=int(policy.get("max_total_sequence_length") or 0),
        logprobs_required=logprobs_required,
        validated_automodel=validated_automodel,
    )
    dyn_batch = bool(_deep_get(policy, "dynamic_batching", "enabled", default=False))
    algo = (cfg.get("ppo") if _is_ppo(cfg) else cfg.get("grpo")) or {}
    prompts = int(algo.get("num_prompts_per_step", 0) or 0)
    gens = int(algo.get("num_generations_per_prompt", 1))
    if min(prompts, gens) <= 0:
        raise ValueError(
            "num_prompts_per_step and num_generations_per_prompt must be positive."
        )
    step_samples = prompts * gens

    # Forest pads physical rows to the policy and critic execution multiple.
    if _deep_get(cfg, "token_capture", "forest", "enabled", default=False):
        if gbs % topo.policy_dp:
            _add(
                results,
                1,
                "batch_alignment",
                "FAIL",
                f"Batch size {gbs} must divide evenly across {topo.policy_dp} data ranks.",
            )
        return

    variable_batch = dyn_batch or bool(
        _deep_get(policy, "sequence_packing", "enabled", default=False)
    )
    denom = topo.policy_dp if variable_batch else (topo.policy_dp * mbs)
    if gbs % denom != 0:
        denom_name = (
            "policy_dp" if variable_batch else "policy_dp * train_micro_batch_size"
        )
        _add(
            results,
            1,
            "batch_alignment",
            "FAIL",
            f"train_global_batch_size={gbs} is not divisible by {denom_name} "
            f"({denom}, policy_dp={topo.policy_dp}, mbs={mbs}).",
        )
    else:
        grad_accum = gbs // (topo.policy_dp * mbs) if not variable_batch else None
        extra = (
            f", grad_accum={grad_accum}"
            if grad_accum
            else " (dynamic batching or sequence packing)"
        )
        _add(
            results,
            1,
            "batch_alignment",
            "PASS",
            f"Batch alignment valid: global_batch_size={gbs}, policy_dp={topo.policy_dp}, mbs={mbs}{extra}",
        )
    if step_samples % gbs:
        # Classic GRPO shards a whole rollout step into complete global batches.
        collecting = _deep_get(cfg, "env", "should_use_nemo_gym") and _deep_get(
            cfg, "env", "nemo_gym", "is_trajectory_collection"
        )
        epochs = algo.get("max_num_epochs")
        async_cfg = algo.get("async_grpo")
        classic_grpo = (
            not _is_single_controller_config(cfg)
            and not _is_ppo(cfg)
            and not collecting
            and (
                epochs is None
                or epochs > 0
                or (async_cfg is not None and async_cfg.enabled)
            )
        )
        _add(
            results,
            1,
            "batch_alignment",
            "FAIL" if classic_grpo else "WARN",
            f"Step rollout samples ({prompts}*{gens}={step_samples}) is not a multiple of train_global_batch_size={gbs}.",
        )


def check_topology_and_parallelism(
    cfg: dict[str, Any],
    slurm_nodes: Optional[int],
    slurm_gpus_per_node: Optional[int],
    dedicated_ray_head: bool,
    *,
    validated_automodel: bool = False,
    logprobs_required: bool = True,
) -> tuple[Optional[TopologySummary], list[CheckResult]]:
    """Return the cluster split and checks for allocation, parallelism and batches."""
    results: list[CheckResult] = []
    cluster = cfg.get("cluster") or {}
    num_nodes = int(cluster.get("num_nodes", 0) or 0)
    gpus_per_node = int(cluster.get("gpus_per_node", 0) or 0)
    if num_nodes <= 0 or gpus_per_node <= 0:
        _add(
            results,
            1,
            "topology",
            "FAIL",
            f"Invalid cluster size: num_nodes={num_nodes}, gpus_per_node={gpus_per_node}",
        )
        return None, results

    gym_gpu_nodes = 0
    if _deep_get(cfg, "env", "should_use_nemo_gym", default=False):
        gym_gpu_nodes = int(
            _deep_get(cfg, "env", "nemo_gym", "num_gpu_nodes", default=0) or 0
        )
    required_worker_nodes = num_nodes + gym_gpu_nodes

    if slurm_nodes is not None:
        avail_nodes = slurm_nodes - (1 if dedicated_ray_head else 0)
        if required_worker_nodes != avail_nodes:
            sev: Severity = "FAIL" if required_worker_nodes > avail_nodes else "WARN"
            head_note = " (with DEDICATED_RAY_HEAD=1)" if dedicated_ray_head else ""
            gym_note = f" + {gym_gpu_nodes} gym_gpu_nodes" if gym_gpu_nodes else ""
            _add(
                results,
                1,
                "slurm_alloc",
                sev,
                f"Config requests {required_worker_nodes} GPU worker node(s) (cluster.num_nodes={num_nodes}{gym_note}), "
                f"but allocation provides {avail_nodes} worker node(s) out of {slurm_nodes}{head_note}.",
            )
        else:
            suffix = " + 1 dedicated Ray head)" if dedicated_ray_head else ")"
            _add(
                results,
                1,
                "slurm_alloc",
                "PASS",
                f"Slurm allocation matches config ({avail_nodes} GPU worker node(s){suffix}",
            )

    if slurm_gpus_per_node is not None and gpus_per_node != slurm_gpus_per_node:
        sev = "FAIL" if gpus_per_node > slurm_gpus_per_node else "WARN"
        _add(
            results,
            1,
            "slurm_alloc",
            sev,
            f"Config requests cluster.gpus_per_node={gpus_per_node}, but target allocation has {slurm_gpus_per_node} GPU(s)/node.",
        )

    teacher_nodes = _non_colocated_teacher_nodes(cfg, gpus_per_node, results)
    value_nodes = _dedicated_value_nodes(cfg)
    rm_res = _reward_model_reservation(cfg, num_nodes, gpus_per_node, results)
    if rm_res is None:
        return None, results
    rm_nodes, rm_gpus_per_node = rm_res
    colocated_ppo_critic = _is_ppo(cfg) and value_nodes == 0
    policy_nodes = num_nodes - teacher_nodes - value_nodes - rm_nodes
    student_gpus_per_node = gpus_per_node - rm_gpus_per_node
    if policy_nodes <= 0:
        _add(
            results,
            1,
            "topology",
            "FAIL",
            f"cluster.num_nodes={num_nodes} leaves {policy_nodes} student node(s) after "
            f"teacher_nodes={teacher_nodes}, value_nodes={value_nodes}, reward_model_nodes={rm_nodes}.",
        )
        return None, results
    if student_gpus_per_node <= 0:
        _add(
            results,
            1,
            "topology",
            "FAIL",
            f"cluster.gpus_per_node={gpus_per_node} leaves no GPU for student after reserving "
            f"env.reward_model.resources.gpus_per_node={rm_gpus_per_node}.",
        )
        return None, results

    policy = cfg.get("policy") or {}
    gen = policy.get("generation") or {}
    colocated = bool(_deep_get(gen, "colocated", "enabled", default=False))
    gen_backend = str(gen.get("backend", "vllm"))

    if colocated:
        train_nodes = inference_nodes = policy_nodes
        train_gpus_per_node = inference_gpus_per_node = student_gpus_per_node
    else:
        inf_res = _deep_get(gen, "colocated", "resources") or {}
        inf_gpus = inf_res.get("gpus_per_node")
        if inf_gpus is None or int(inf_gpus) <= 0:
            _add(
                results,
                1,
                "topology",
                "FAIL",
                "Non-colocated generation requires policy.generation.colocated.resources.gpus_per_node > 0.",
            )
            return None, results
        inference_gpus_per_node = int(inf_gpus)
        if inference_gpus_per_node > student_gpus_per_node:
            _add(
                results,
                1,
                "topology",
                "FAIL",
                f"Inference gpus_per_node ({inference_gpus_per_node}) exceeds available student gpus_per_node ({student_gpus_per_node}).",
            )
            return None, results
        from nemo_rl.config.utils import get_inference_resources

        inference_nodes = int(get_inference_resources(cast("GenerationConfig", gen))[0])
        if not 1 <= inference_nodes <= policy_nodes:
            _add(
                results,
                1,
                "topology",
                "FAIL",
                f"Inference nodes must be between 1 and {policy_nodes}.",
            )
            return None, results
        if policy_nodes == 1:
            train_nodes = 1
            train_gpus_per_node = student_gpus_per_node - inference_gpus_per_node
            if train_gpus_per_node <= 0:
                _add(
                    results,
                    1,
                    "topology",
                    "FAIL",
                    f"Single-node split leaves {train_gpus_per_node} training GPUs ({student_gpus_per_node} - {inference_gpus_per_node}).",
                )
                return None, results
        else:
            if (
                teacher_nodes
                and not _is_single_controller_config(cfg)
                and inference_gpus_per_node != gpus_per_node
            ):
                raise ValueError(
                    "Classic GRPO with separate teachers needs full inference nodes. "
                    f"Set policy.generation.colocated.resources.gpus_per_node={gpus_per_node}."
                )
            train_nodes = policy_nodes - inference_nodes
            train_gpus_per_node = student_gpus_per_node
            if train_nodes <= 0:
                _add(
                    results,
                    1,
                    "topology",
                    "FAIL",
                    f"Non-colocated split leaves train_nodes={train_nodes} (policy_nodes={policy_nodes} - inference_nodes={inference_nodes}).",
                )
                return None, results

    topo = TopologySummary(
        total_nodes=num_nodes,
        gpus_per_node=gpus_per_node,
        teacher_nodes=teacher_nodes,
        value_nodes=value_nodes,
        reward_model_nodes=rm_nodes,
        reward_model_gpus_per_node=rm_gpus_per_node,
        policy_nodes=policy_nodes,
        colocated=colocated,
        colocated_ppo_critic=colocated_ppo_critic,
        train_nodes=train_nodes,
        train_gpus_per_node=train_gpus_per_node,
        train_total_gpus=train_nodes * train_gpus_per_node,
        inference_nodes=inference_nodes,
        inference_gpus_per_node=inference_gpus_per_node,
        inference_total_gpus=inference_nodes * inference_gpus_per_node,
        policy_backend=_detect_policy_backend(policy),
        generation_backend=gen_backend,
    )

    mode = "colocated" if colocated else "non-colocated"
    critic_note = " (with colocated PPO critic)" if colocated_ppo_critic else ""
    rm_note = (
        f", reward_model={rm_nodes}n"
        if rm_nodes
        else (f", reward_model={rm_gpus_per_node}g" if rm_gpus_per_node else "")
    )
    _add(
        results,
        1,
        "topology",
        "PASS",
        f"Cluster split ({mode}): train={train_nodes}n x {train_gpus_per_node}g ({topo.train_total_gpus} GPUs){critic_note}, "
        f"inference={inference_nodes}n x {inference_gpus_per_node}g ({topo.inference_total_gpus} GPUs)"
        + (f", value={value_nodes}n" if value_nodes else "")
        + (f", teacher={teacher_nodes}n" if teacher_nodes else "")
        + rm_note,
    )

    segment = cluster.get("segment_size")
    if _is_single_controller_config(cfg) and segment is not None:
        segment = int(segment)
        if segment <= 0:
            raise ValueError("cluster.segment_size must be positive.")
        for role, nodes in (("training", train_nodes), ("value", value_nodes)):
            if nodes % segment:
                _add(
                    results,
                    1,
                    "topology",
                    "WARN",
                    f"{nodes} {role} nodes cannot form complete groups of cluster.segment_size={segment} on a topology-aware cluster.",
                )
    _check_policy_parallelism(policy, topo, results)
    if gen_backend == "vllm":
        try:
            from nemo_rl.models.generation.vllm.config import merge_vllm_hf_overrides
        except ImportError as exc:
            _add(
                results,
                1,
                "gen_parallel",
                "WARN",
                f"Skipped vLLM override checks because a dependency is missing ({exc}).",
            )
        else:
            # Startup merges in place. Preserve the expanded recipe for the report.
            merge_vllm_hf_overrides(dict(gen.get("vllm_kwargs") or {}), policy)
    _check_gen_parallelism(gen, topo, results)
    if gen_backend == "megatron":
        from nemo_rl.models.generation.dynamo.config import dynamo_enabled
        from nemo_rl.models.generation.megatron.megatron_generation import (
            MegatronGeneration,
        )

        if not dynamo_enabled(gen):
            layout = MegatronGeneration.effective_megatron_cfg(
                cast("PolicyConfig", policy)
            )
            topo.gen_tp = layout["tensor_model_parallel_size"]
            topo.gen_pp = layout["pipeline_model_parallel_size"]
            topo.gen_ep = layout["expert_model_parallel_size"]
            width = topo.gen_tp * topo.gen_pp
            # Expert groups tile the same ranks independently of dense groups.
            etp = layout["expert_tensor_parallel_size"]
            expert_width = etp * topo.gen_ep * topo.gen_pp
            if expert_width <= 0 or topo.inference_total_gpus % expert_width:
                raise ValueError(
                    f"Megatron inference ETP*EP*PP={expert_width} must divide "
                    f"{topo.inference_total_gpus} GPUs."
                )
            if width <= 0 or topo.inference_total_gpus % width:
                _add(
                    results,
                    1,
                    "gen_parallel",
                    "FAIL",
                    f"Megatron inference TP*PP={width} must divide {topo.inference_total_gpus} GPUs.",
                )
            else:
                topo.gen_num_engines = topo.inference_total_gpus // width
    _check_batch_alignment(
        cfg,
        policy,
        topo,
        results,
        validated_automodel=validated_automodel,
        logprobs_required=logprobs_required,
    )
    return topo, results


def check_external_paths(cfg: dict[str, Any]) -> list[CheckResult]:
    """Check local dataset paths and the YAML files used by NeMo Gym."""
    results: list[CheckResult] = []
    if _deep_get(cfg, "env", "should_use_nemo_gym", default=False):
        from pydantic import TypeAdapter

        from nemo_rl.environments.nemo_gym_shards import parse_shard_plan

        gym = _deep_get(cfg, "env", "nemo_gym") or {}
        plan = parse_shard_plan(gym)
        if plan is None:
            paths = TypeAdapter(list[str]).validate_python(
                gym.get("config_paths") or []
            )
        else:
            paths = [p for shard in plan.shards for p in shard.config_paths]
        gym_root = REPO_ROOT / "3rdparty" / "Gym-workspace" / "Gym"
        # Gym searches user-supplied component roots before local files.
        extras = os.environ.get("NEMO_GYM_EXTRA_ROOTS", "").split(os.pathsep)
        roots = [Path(root) for root in extras if root] + [Path.cwd(), gym_root]
        missing, bad_yaml = [], []
        for p in paths:
            found = next((root / p for root in roots if (root / p).is_file()), None)
            if found is None:
                missing.append(p)
            else:
                try:
                    document = OmegaConf.to_container(
                        OmegaConf.load(found), resolve=False
                    )
                    if isinstance(document, dict) and document.get("config_paths"):
                        _add(
                            results,
                            1,
                            "nemo_gym_paths",
                            "WARN",
                            f"Nested Gym config paths in {p} were not checked.",
                        )
                except Exception as exc:
                    bad_yaml.append(f"{p}: {exc}")
        if missing:
            _add(
                results,
                1,
                "nemo_gym_paths",
                "WARN",
                f"NeMo-Gym config_paths not found locally (submodule may not be initialized): {missing}",
            )
        if bad_yaml:
            _add(
                results,
                1,
                "nemo_gym_paths",
                "FAIL",
                f"Invalid NeMo-Gym YAML file(s): {bad_yaml}",
            )
        if paths and not missing and not bad_yaml:
            _add(
                results,
                1,
                "nemo_gym_paths",
                "PASS",
                f"Validated {len(paths)} external NeMo-Gym YAML config(s) statically",
            )

    data = cfg.get("data") or {}
    defaults = data.get("default") or {}
    for split in ("train", "validation"):
        entries = data.get(split)
        for entry in entries if isinstance(entries, list) else [entries]:
            if not isinstance(entry, dict):
                continue
            name = entry.get("data_path", defaults.get("data_path"))
            if not isinstance(name, str) or not name or "://" in name:
                continue
            p = Path(name)
            # Bare dataset identifiers may refer to the Hub.
            if not (
                p.is_absolute()
                or name.startswith(("./", "../"))
                or p.suffix in {".json", ".jsonl", ".csv", ".parquet", ".arrow"}
            ):
                continue
            if not p.exists() and not (REPO_ROOT / p).exists():
                _add(
                    results,
                    1,
                    "data_paths",
                    "WARN",
                    f"Missing local {split} dataset: {name}",
                )
    return results


# --- Tier 2: Analytical VRAM & KV-cache estimator ---


def find_model_config_json(
    model_name: str, explicit_path: Optional[str] = None
) -> Optional[Path]:
    """Locate model metadata on disk without downloading a checkpoint."""
    if explicit_path:
        p = Path(explicit_path)
        p = p / "config.json" if p.is_dir() else p
        return p if p.exists() else None
    if not model_name:
        return None

    direct = Path(model_name)
    if direct.is_file():
        return direct
    if (direct / "config.json").exists():
        return direct / "config.json"

    cache_root = os.environ.get("NEMO_RL_MODEL_CACHE")
    if cache_root:
        for cand in (
            Path(cache_root) / model_name / "config.json",
            Path(cache_root) / Path(model_name).name / "config.json",
        ):
            if cand.exists():
                return cand

    hf_home = Path(
        os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    )
    hf_slug = "models--" + model_name.replace("/", "--")
    matches = sorted(
        glob.glob(str(hf_home / "hub" / hf_slug / "snapshots" / "*" / "config.json"))
    )
    return Path(matches[-1]) if matches else None


def parse_model_arch(config_json_path: Path) -> ModelArch:
    """Estimate parameter counts from a Hugging Face model configuration."""
    raw = json.loads(config_json_path.read_text(encoding="utf-8"))
    tcfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else raw

    model_type = str(tcfg.get("model_type") or raw.get("model_type") or "unknown")
    num_layers = int(tcfg["num_hidden_layers"])
    hidden = int(tcfg["hidden_size"])
    num_heads = int(tcfg["num_attention_heads"])
    num_kv_heads = int(tcfg.get("num_key_value_heads", num_heads))
    for key, dimension in (
        ("num_hidden_layers", num_layers),
        ("hidden_size", hidden),
        ("num_attention_heads", num_heads),
        ("num_key_value_heads", num_kv_heads),
    ):
        if dimension <= 0:
            raise ValueError(f"{key} must be positive, got {dimension}")
    head_dim = tcfg.get("head_dim")
    head_dim = hidden // num_heads if head_dim is None else int(head_dim)
    if head_dim <= 0:
        raise ValueError(f"head_dim must be positive, got {head_dim}")
    vocab = int(tcfg.get("vocab_size", 151936))
    if vocab <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab}")
    tie_embed = bool(
        tcfg.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))
    )

    layer_types = tcfg.get("layer_types")
    if isinstance(layer_types, list) and len(layer_types) == num_layers:
        num_kv_layers = (
            sum(
                1
                for lt in layer_types
                if "full" in str(lt).lower() or lt == "attention"
            )
            or num_layers
        )
    else:
        num_kv_layers = num_layers

    num_experts = int(
        tcfg.get("num_experts")
        or tcfg.get("num_local_experts")
        or tcfg.get("n_routed_experts")
        or 0
    )
    # Preserve explicit zeros so the dimension checks below can reject them.
    routing = tcfg.get("num_experts_per_tok")
    if routing is None:
        routing = tcfg.get("num_selected_experts")
    top_k = int(routing if routing is not None else int(num_experts > 0))
    inter = int(tcfg.get("intermediate_size", hidden * 4))
    moe_width = tcfg.get("moe_intermediate_size")
    moe_inter = int(inter if moe_width is None else moe_width)
    shared_inter = int(tcfg.get("shared_expert_intermediate_size", 0) or 0)

    if inter <= 0 or moe_inter <= 0 or shared_inter < 0:
        raise ValueError("Invalid intermediate size in model metadata")
    if num_experts < 0 or (num_experts and not 1 <= top_k <= num_experts):
        raise ValueError("Invalid expert count or routing width in model metadata")

    q_dim, kv_dim = num_heads * head_dim, num_kv_heads * head_dim
    attn_layer = hidden * (q_dim + 2 * kv_dim) + q_dim * hidden + 2 * hidden
    if num_experts > 0:
        shared_mlp = 3 * hidden * shared_inter if shared_inter > 0 else 0
        one_expert = 3 * hidden * moe_inter
        dense_layer = attn_layer + hidden * num_experts + shared_mlp
        expert_params = num_layers * num_experts * one_expert
        active_expert_params = num_layers * top_k * one_expert
    else:
        dense_layer = attn_layer + 3 * hidden * inter
        expert_params = active_expert_params = 0

    vision_cfg = raw.get("vision_config")
    has_vision = isinstance(vision_cfg, dict) and bool(vision_cfg)
    vision_params = 0
    if has_vision:
        for key in (
            "depth",
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "out_hidden_size",
        ):
            dimension = vision_cfg.get(key)
            if dimension is not None and int(dimension) <= 0:
                raise ValueError(
                    f"vision_config.{key} must be positive, got {dimension}"
                )
        vl = int(vision_cfg.get("depth") or vision_cfg.get("num_hidden_layers") or 0)
        vh = int(vision_cfg.get("hidden_size") or 0)
        vi = int(vision_cfg.get("intermediate_size") or (vh * 4))
        vo = int(vision_cfg.get("out_hidden_size") or hidden)
        if vl > 0 and vh > 0:
            vision_params = vl * (4 * vh * vh + 3 * vh * vi) + vh * vo

    ckpt_gib: Optional[float] = None
    idx_path = config_json_path.parent / "model.safetensors.index.json"
    if idx_path.exists():
        try:
            total_sz = (
                json.loads(idx_path.read_text(encoding="utf-8"))
                .get("metadata", {})
                .get("total_size")
            )
            if isinstance(total_sz, (int, float)) and total_sz > 0:
                ckpt_gib = round(float(total_sz) / GIB, 2)
        except Exception:
            pass

    embed_params = vocab * hidden * (1 if tie_embed else 2)
    dense_params = embed_params + num_layers * dense_layer + vision_params

    return ModelArch(
        source=str(config_json_path),
        model_type=model_type,
        num_layers=num_layers,
        num_kv_layers=num_kv_layers,
        hidden_size=hidden,
        intermediate_size=inter,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab,
        tie_word_embeddings=tie_embed,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_inter,
        shared_expert_intermediate_size=shared_inter,
        dense_params=dense_params,
        expert_params=expert_params,
        total_params=dense_params + expert_params,
        active_params=dense_params + active_expert_params,
        vision_params=vision_params,
        has_vision_encoder=has_vision,
        checkpoint_size_gib=ckpt_gib,
    )


@dataclass
class _TrainingMemory:
    weights: float
    grads: float
    optimizer: float
    activations: float
    logits: float

    @property
    def peak(self) -> float:
        return (
            self.weights + self.grads + self.optimizer + self.activations + self.logits
        )


def _uses_full_fp32_logits(policy: dict[str, Any]) -> bool:
    """Check whether the head or the loss materializes a full FP32 tensor."""
    if _deep_get(policy, "megatron_cfg", "fp32_lm_head"):
        return True
    generation = policy.get("generation")
    if not generation:
        return False
    from nemo_rl.algorithms.logits_sampling_utils import (
        TrainingSamplingParams,
        need_top_k_or_top_p_filtering,
        replays_sampler_support,
    )
    from nemo_rl.models.generation.interfaces import sampler_replay_enabled

    params = TrainingSamplingParams(
        top_k=generation.get("top_k"),
        top_p=generation.get("top_p", 1.0),
        sampler_replay=sampler_replay_enabled(generation),
    )
    # A single packed row can fill the budget. Ordinary filtering casts it
    # before chunking, while sampler replay casts only the active chunk.
    return need_top_k_or_top_p_filtering(params) and not replays_sampler_support(params)


def _training_memory(
    policy: dict[str, Any],
    topo: TopologySummary,
    arch: ModelArch,
    *,
    value_head: bool = False,
) -> _TrainingMemory:
    """Estimate GiB for one active training phase."""
    param_bytes = _dtype_bytes(str(policy.get("precision", "bfloat16")), default=2.0)

    tp, pp, cp = max(topo.policy_tp, 1), max(topo.policy_pp, 1), max(topo.policy_cp, 1)
    ep, etp, dp = (
        max(topo.policy_ep, 1),
        max(topo.policy_etp, 1),
        max(topo.policy_dp or 1, 1),
    )

    if topo.policy_backend == "megatron":
        mcfg = policy.get("megatron_cfg") or {}
        opt_cfg = mcfg.get("optimizer") or {}
        ddp_cfg = mcfg.get("distributed_data_parallel_config") or {}
        use_dist_opt = bool(opt_cfg.get("use_distributed_optimizer", True))
        grad_bytes = (
            4.0 if bool(ddp_cfg.get("grad_reduce_in_fp32", False)) else param_bytes
        )
        offload_frac = (
            float(opt_cfg.get("optimizer_offload_fraction", 0.0) or 0.0)
            if opt_cfg.get("optimizer_cpu_offload")
            else 0.0
        )
        opt_bpp = 12.0 * (1.0 - offload_frac)
        seq_parallel = bool(mcfg.get("sequence_parallel", False))
        act_ckpt = bool(mcfg.get("activation_checkpointing", False))
    else:
        use_dist_opt, grad_bytes, opt_bpp = True, param_bytes, 12.0
        acfg_key = "automodel_cfg"
        seq_parallel = bool(
            _deep_get(policy, acfg_key, "sequence_parallel", default=False)
        )
        act_ckpt = bool(
            _deep_get(policy, acfg_key, "activation_checkpointing", default=False)
        )

    dense_mp = arch.dense_params / (tp * pp)
    expert_mp = arch.expert_params / (etp * pp * ep) if arch.expert_params > 0 else 0.0
    edp = max(topo.train_total_gpus // max(pp * ep * etp, 1), 1)

    sharded = topo.policy_backend == "automodel"
    dense_shards = dp * cp
    if topo.policy_backend == "automodel":
        # Context ranks shard the dense state together. Each replica owns a copy.
        replicas = int(
            _deep_get(policy, "automodel_cfg", "dp_replicate_size", default=1)
        )
        dense_shards //= replicas
    weight_shards = dense_shards if topo.policy_backend == "automodel" else dp
    param_term = (
        (dense_mp / weight_shards + expert_mp / edp)
        if sharded
        else (dense_mp + expert_mp)
    )
    weights_gb = (param_term * param_bytes) / GIB
    grads_gb = (param_term * grad_bytes) / GIB
    opt_gb = (
        (
            (dense_mp / (dense_shards if use_dist_opt else 1))
            + (expert_mp / (edp if use_dist_opt else 1))
        )
        * opt_bpp
    ) / GIB

    mbs = int(policy.get("train_micro_batch_size", 1) or 1)
    max_seq = int(policy.get("max_total_sequence_length", 4096) or 4096)
    # One packed sequence can fill the entire training token budget.
    if _deep_get(policy, "sequence_packing", "enabled", default=False):
        s_eff = (
            int(
                _deep_get(
                    policy, "sequence_packing", "train_mb_tokens", default=max_seq * mbs
                )
            )
            / cp
        )
        b_eff = 1
        chunk_rows = 1
    elif _deep_get(policy, "dynamic_batching", "enabled", default=False):
        s_eff = (
            int(
                _deep_get(
                    policy, "dynamic_batching", "train_mb_tokens", default=max_seq
                )
            )
            / cp
        )
        b_eff = 1
        # Dynamic batches can project a chunk of every row at once.
        # Bound the row count by the local batch, then cap by the token budget.
        global_batch = int(policy.get("train_global_batch_size") or 0)
        chunk_rows = (
            math.ceil(global_batch / dp) if global_batch > 0 else math.ceil(s_eff)
        )
    else:
        s_eff, b_eff = max_seq / cp, mbs
        chunk_rows = mbs

    layers_per_stage = math.ceil(arch.num_layers / pp)
    if act_ckpt:
        act_per_layer = (
            2.0 * b_eff * s_eff * arch.hidden_size * (1.0 / tp if seq_parallel else 1.0)
        )
    else:
        moe_factor = 1.0 + (
            0.25 * max(arch.num_experts_per_tok - 1, 0) if arch.num_experts > 0 else 0.0
        )
        act_per_layer = (34.0 * b_eff * s_eff * arch.hidden_size * moe_factor) / (
            tp if seq_parallel else max(tp * 0.75, 1.0)
        )

    layer_act_gb = (layers_per_stage * act_per_layer * max(pp, 1)) / GIB
    if value_head:
        # The critic projects each token to a scalar instead of vocabulary logits.
        return _TrainingMemory(weights_gb, grads_gb, opt_gb, layer_act_gb, 0.0)

    megatron = topo.policy_backend == "megatron"
    fused_linear = megatron and bool(
        _deep_get(policy, "megatron_cfg", "use_fused_linear_logprobs")
    )
    chunk = (
        policy["megatron_cfg"]["fused_linear_logprobs_chunk_size"]
        if fused_linear
        else policy.get("logprob_chunk_size")
    )
    local_tokens = b_eff * s_eff
    projected_tokens = local_tokens
    if isinstance(chunk, int) and chunk > 0:
        projected_tokens = min(local_tokens, chunk_rows * chunk)
    # Keep the calibrated FP32 workspace estimate for the active chunk.
    logits_mult = 2.5 if megatron else 5.5
    vocab_per_rank = math.ceil(arch.vocab_size / tp)
    logits_gb = projected_tokens * vocab_per_rank * 4.0 * logits_mult / GIB
    if topo.policy_backend == "automodel":
        # AutoModel produces the local logits before loss chunking.
        output_dtype = _deep_get(
            policy, "automodel_cfg", "fsdp_output_dtype", default="float32"
        )
        logits_gb = max(
            logits_gb, local_tokens * vocab_per_rank * _dtype_bytes(output_dtype) / GIB
        )
    if megatron and not fused_linear:
        # The unfused projection materializes all local logits before the loss
        # slices them. The calibrated estimate can already include this storage.
        output_bytes = 4.0 if _uses_full_fp32_logits(policy) else param_bytes
        input_gb = local_tokens * vocab_per_rank * output_bytes / GIB
        logits_gb = max(logits_gb, input_gb)
    return _TrainingMemory(weights_gb, grads_gb, opt_gb, layer_act_gb, logits_gb)


def _critic_peak(
    cfg: dict[str, Any], topo: TopologySummary, arch: ModelArch, policy_grads: float
) -> float | None:
    value = cfg.get("value") or {}
    model = value.get("model_name")
    if not model or value.get("hf_config_overrides"):
        return None
    if model != cfg["policy"]["model_name"]:
        path = find_model_config_json(model)
        if path is None:
            return None
        arch = parse_model_arch(path)
    critic_topo = replace(
        topo, policy_backend=_detect_policy_backend(value), policy_dp=None
    )
    checks: list[CheckResult] = []
    _check_policy_parallelism(value, critic_topo, checks, role="value")
    if not critic_topo.policy_dp or any(check.severity == "FAIL" for check in checks):
        return None
    critic = _training_memory(value, critic_topo, arch, value_head=True)
    # Policy gradients can stay resident during value inference between streaming chunks.
    inference_peak = critic.weights + critic.activations + policy_grads
    return max(critic.peak, inference_peak)


def _unmodeled_policy_memory_savers(
    policy: dict[str, Any], backend: str, *, prefix: str = "policy"
) -> list[str]:
    """Return enabled policy memory-saving features not modeled by Tier 2."""
    savers: list[str] = []
    if backend == "megatron":
        mcfg = policy.get("megatron_cfg") or {}
        if _deep_get(mcfg, "peft", "enabled", default=False):
            savers.append(f"{prefix}.megatron_cfg.peft")
        if _deep_get(mcfg, "fp8_cfg", "enabled", default=False):
            savers.append(f"{prefix}.megatron_cfg.fp8_cfg")
        fp4 = mcfg.get("fp4_cfg")
        if isinstance(fp4, BaseModel):
            fp4 = fp4.model_dump()
        if fp4 and fp4.get("enabled"):
            savers.append(f"{prefix}.megatron_cfg.fp4_cfg")
        if mcfg.get("fine_grained_activation_offloading"):
            savers.append(f"{prefix}.megatron_cfg.fine_grained_activation_offloading")
        if _deep_get(
            mcfg,
            "distributed_data_parallel_config",
            "use_custom_fsdp",
            default=False,
        ):
            savers.append(
                f"{prefix}.megatron_cfg.distributed_data_parallel_config.use_custom_fsdp"
            )
    elif backend == "automodel":
        cfg_key = "automodel_cfg"
        bcfg = policy.get(cfg_key) or {}
        if _deep_get(bcfg, "lora_cfg", "enabled", default=False):
            savers.append(f"{prefix}.{cfg_key}.lora_cfg")
        if bcfg.get("cpu_offload"):
            savers.append(f"{prefix}.{cfg_key}.cpu_offload")
    if policy.get("quant_cfg"):
        savers.append(f"{prefix}.quant_cfg")
    return savers


def _training_verdict(
    peak_gb: float, capacity_gb: float, budget_gb: float
) -> tuple[Severity, str]:
    """Classify the estimated peak before rounding for display."""
    if peak_gb > capacity_gb:
        return "WARN", "High OOM risk. Estimated peak exceeds physical VRAM"
    if peak_gb >= budget_gb:
        return "WARN", "Estimated peak reaches the safety margin"
    return "PASS", "Estimated peak within usable VRAM budget"


def estimate_policy_vram(
    cfg: dict[str, Any],
    topo: TopologySummary,
    arch: ModelArch,
    gpu_vram_gb: float,
    cuda_context_gb: float,
    safety_margin: float,
) -> list[CheckResult]:
    """Estimate per-GPU training demand at the configured token budget."""
    results: list[CheckResult] = []
    policy = cfg.get("policy") or {}
    training = _training_memory(policy, topo, arch)
    weights_gb, grads_gb, opt_gb = training.weights, training.grads, training.optimizer
    layer_act_gb, logits_gb = training.activations, training.logits
    act_gb = layer_act_gb + logits_gb
    critic_gb = None
    if topo.colocated_ppo_critic:
        critic_gb = _critic_peak(cfg, topo, arch, grads_gb)
        if critic_gb is None:
            _add(
                results,
                2,
                "critic_vram",
                "WARN",
                "Colocated critic memory is unverified. Check the value model metadata and parallelism separately.",
            )
    total_ctx_gb = cuda_context_gb * (2.0 if topo.colocated_ppo_critic else 1.0)
    # The controller offloads one model before training the other.
    model_peak_gb = max(training.peak, critic_gb or 0.0)

    margin_gb = gpu_vram_gb * safety_margin
    budget_gb = gpu_vram_gb - margin_gb
    total_est_gb = model_peak_gb + total_ctx_gb
    headroom_gb = budget_gb - total_est_gb
    sev, verdict = _training_verdict(total_est_gb, gpu_vram_gb, budget_gb)
    unmodeled_savers: list[str] = []
    if training.peak + total_ctx_gb > gpu_vram_gb:
        unmodeled_savers.extend(
            _unmodeled_policy_memory_savers(policy, topo.policy_backend)
        )
    if critic_gb is not None and critic_gb + total_ctx_gb > gpu_vram_gb:
        value_cfg = cfg.get("value") or {}
        unmodeled_savers.extend(
            _unmodeled_policy_memory_savers(
                value_cfg, _detect_policy_backend(value_cfg), prefix="value"
            )
        )
    if unmodeled_savers:
        verdict += f" (unmodeled memory savings from {', '.join(unmodeled_savers)})"
    if sev == "PASS" and topo.colocated_ppo_critic and critic_gb is None:
        sev, verdict = "WARN", "Policy only, critic capacity unverified"

    critic_str = f", critic phase peak={critic_gb:.1f}" if critic_gb is not None else ""
    _add(
        results,
        2,
        "policy_vram",
        sev,
        f"Policy GPU VRAM ({topo.policy_backend}): {verdict} — "
        f"est={total_est_gb:.1f} GiB (weights={weights_gb:.1f}, grads={grads_gb:.1f}, "
        f"opt={opt_gb:.1f}, act={layer_act_gb:.1f}, logits={logits_gb:.1f}{critic_str}, cuda_ctx={total_ctx_gb:.1f}) "
        f"vs budget={budget_gb:.1f}/{gpu_vram_gb:.0f} GiB "
        f"(safety_margin={margin_gb:.1f} GiB, headroom={headroom_gb:+.1f} GiB)",
        weights_gb=round(weights_gb, 2),
        grads_gb=round(grads_gb, 2),
        optimizer_gb=round(opt_gb, 2),
        layer_activations_gb=round(layer_act_gb, 2),
        logits_ce_gb=round(logits_gb, 2),
        activations_gb=round(act_gb, 2),
        policy_phase_gb=round(training.peak, 2),
        colocated_critic_gb=round(critic_gb, 2) if critic_gb is not None else None,
        cuda_context_gb=round(total_ctx_gb, 2),
        safety_margin_gb=round(margin_gb, 2),
        total_estimated_gb=round(total_est_gb, 2),
        gpu_vram_gb=gpu_vram_gb,
        headroom_gb=round(headroom_gb, 2),
        unmodeled_memory_savers=unmodeled_savers or None,
    )
    return results


def estimate_rollout_vram(
    cfg: dict[str, Any],
    topo: TopologySummary,
    arch: ModelArch,
    gpu_vram_gb: float,
    cuda_context_gb: float,
    safety_margin: float,
) -> list[CheckResult]:
    """Estimate per-GPU vLLM rollout VRAM and cache concurrency."""
    results: list[CheckResult] = []
    policy = cfg.get("policy") or {}
    # The memory pool and graph overhead below are calibrated for vLLM only.
    if topo.generation_backend != "vllm":
        _add(
            results,
            2,
            "rollout_vram",
            "WARN",
            f"No rollout memory estimate for {topo.generation_backend}. Check its cache budget separately.",
        )
        return results
    vcfg = _deep_get(policy, "generation", "vllm_cfg") or {}

    v_prec = str(vcfg.get("precision") or policy.get("precision", "bfloat16"))
    kv_dtype = str(vcfg.get("kv_cache_dtype", "auto"))
    gpu_util = float(vcfg["gpu_memory_utilization"])
    max_model_len = int(vcfg["max_model_len"])
    enforce_eager = bool(vcfg.get("enforce_eager", False))

    weight_bytes = _dtype_bytes(v_prec, default=2.0)
    # FP8 weight quantization keeps the model dtype at BF16 for automatic KV storage.
    model_dtype = "bfloat16" if v_prec == "fp8" else v_prec
    kv_bytes = _dtype_bytes(model_dtype if kv_dtype == "auto" else kv_dtype)

    vtp, vpp, vep = max(topo.gen_tp, 1), max(topo.gen_pp, 1), max(topo.gen_ep, 1)
    dense_gpu = arch.dense_params / (vtp * vpp)
    expert_gpu = (
        arch.expert_params / (max(vep, vtp) * vpp) if arch.expert_params > 0 else 0.0
    )
    weights_gb = ((dense_gpu + expert_gpu) * weight_bytes) / GIB

    # Calibrated on GH200 vLLM profiler: ~1.0 GiB CUDA/cuBLAS + ~1.0 GiB peak act + ~0.5 GiB CUDA graphs.
    vllm_runtime_gb = 1.5 if enforce_eager else 2.5
    cuda_graph_gb = 0.0 if enforce_eager else 0.5

    unreserved_gb = gpu_vram_gb * (1.0 - gpu_util)
    if unreserved_gb < cuda_context_gb:
        _add(
            results,
            2,
            "rollout_vram",
            "WARN",
            f"vLLM gpu_memory_utilization={gpu_util:.2f} leaves only {unreserved_gb:.1f} GiB "
            f"outside vLLM pool (< cuda_context_gb={cuda_context_gb:.1f} GiB); risk of startup OOM.",
        )

    vllm_pool_gb = gpu_vram_gb * gpu_util
    margin_gb = gpu_vram_gb * safety_margin * 0.25
    kv_pool_gb = vllm_pool_gb - vllm_runtime_gb - margin_gb - weights_gb
    # vLLM uses an explicit cache size in place of profiling the remaining pool.
    pinned_bytes = _deep_get(
        policy, "generation", "vllm_kwargs", "kv_cache_memory_bytes"
    )
    if pinned_bytes is not None:
        kv_pool_gb = float(pinned_bytes) / GIB
    over_capacity = kv_pool_gb + weights_gb + vllm_runtime_gb > gpu_vram_gb

    kv_heads_gpu = max(arch.num_kv_heads / vtp, 1.0)
    kv_bytes_seq = (
        2.0
        * (arch.num_kv_layers / vpp)
        * kv_heads_gpu
        * arch.head_dim
        * kv_bytes
        * max_model_len
    )
    kv_mb_seq = kv_bytes_seq / (1024**2)

    max_full_seqs = (
        max(0, int((kv_pool_gb * GIB) // kv_bytes_seq)) if kv_bytes_seq > 0 else 0
    )
    if kv_pool_gb <= 0:
        sev, verdict = "WARN", "High OOM risk. No estimated space for KV cache"
    elif over_capacity:
        sev, verdict = (
            "WARN",
            "High OOM risk. Explicit KV cache plus estimated weights and runtime exceed GPU capacity",
        )
    elif max_full_seqs < 1:
        sev, verdict = (
            "WARN",
            f"High OOM risk. Estimated KV cache holds no full {max_model_len}-token sequence",
        )
    elif max_full_seqs < 4:
        sev, verdict = (
            "WARN",
            f"TIGHT KV-CACHE (only {max_full_seqs} full {max_model_len}-tok seq(s)/engine)",
        )
    else:
        sev, verdict = (
            "PASS",
            f"FITS (~{max_full_seqs} concurrent full {max_model_len}-tok seqs/engine)",
        )

    pool_source = (
        "explicit cache"
        if pinned_bytes is not None
        else f"pool={vllm_pool_gb:.1f} GiB @ util={gpu_util:.2f}"
    )
    _add(
        results,
        2,
        "rollout_vram",
        sev,
        f"Rollout GPU VRAM ({topo.generation_backend}): {verdict} — "
        f"weights={weights_gb:.1f} GiB, vllm_runtime={vllm_runtime_gb:.1f} GiB, "
        f"kv_pool={kv_pool_gb:.1f} GiB ({pool_source}), "
        f"kv/seq={kv_mb_seq:.1f} MiB ({arch.num_kv_layers}/{arch.num_layers} KV layers)",
        weights_gb=round(weights_gb, 2),
        vllm_runtime_gb=round(vllm_runtime_gb, 2),
        cuda_graph_gb=round(cuda_graph_gb, 2),
        vllm_pool_gb=round(vllm_pool_gb, 2),
        kv_pool_gb=round(kv_pool_gb, 2),
        kv_mb_per_full_seq=round(kv_mb_seq, 2),
        max_concurrent_full_seqs_per_engine=max_full_seqs,
        max_model_len=max_model_len,
    )
    return results


# --- CLI & reporting ---


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    """Separate validator options from Hydra overrides."""
    p = argparse.ArgumentParser(
        description="Two-tier CPU-only dry-run validator for NeMo-RL configs"
    )
    p.add_argument("--config", required=True, help="Path to YAML recipe config")
    p.add_argument(
        "--gpu-type",
        choices=sorted(GPU_VRAM_PRESETS_GB),
        default=None,
        help="Target GPU preset for Tier 2 VRAM estimation (auto-detects or defaults to h100)",
    )
    p.add_argument(
        "--gpu-vram-gb", type=float, default=None, help="Explicit per-GPU VRAM in GiB"
    )
    p.add_argument(
        "--cuda-context-gb",
        type=float,
        default=2.5,
        help="Reserved GiB/GPU for CUDA/NCCL context (default: 2.5)",
    )
    p.add_argument(
        "--safety-margin",
        type=float,
        default=0.10,
        help="Fractional VRAM headroom (default: 0.10)",
    )
    p.add_argument(
        "--model-config",
        type=str,
        default=None,
        help="Explicit path to HF config.json or model dir",
    )
    p.add_argument(
        "--slurm-nodes", type=int, default=None, help="Target Slurm/Ray node count"
    )
    p.add_argument(
        "--slurm-gpus-per-node",
        type=int,
        default=None,
        help="Target Slurm/Ray GPUs per node",
    )
    p.add_argument(
        "--dedicated-ray-head",
        action="store_true",
        help="Reserve 1 Slurm node as dedicated Ray head",
    )
    p.add_argument("--skip-tier2", action="store_true", help="Run Tier 1 checks only")
    p.add_argument(
        "--dump-config",
        type=str,
        default=None,
        help="Write expanded YAML to path (or '-' for stdout)",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Write expanded_config.yaml, report.json, report.txt",
    )
    p.add_argument(
        "--json", action="store_true", help="Output structured JSON report to stdout"
    )
    args, overrides = p.parse_known_args()
    if not 0 <= args.safety_margin < 1:
        p.error("--safety-margin must be a fraction in [0, 1)")
    if args.gpu_vram_gb is not None and not (
        math.isfinite(args.gpu_vram_gb) and args.gpu_vram_gb > 0
    ):
        p.error("--gpu-vram-gb must be finite and positive")
    if not math.isfinite(args.cuda_context_gb) or args.cuda_context_gb < 0:
        p.error("--cuda-context-gb must be finite and nonnegative")
    return args, overrides


def _resolve_gpu_vram(args: argparse.Namespace) -> tuple[float, str]:
    if args.gpu_vram_gb is not None:
        return args.gpu_vram_gb, "explicit --gpu-vram-gb"
    if args.gpu_type is not None:
        return GPU_VRAM_PRESETS_GB[args.gpu_type], f"preset:{args.gpu_type}"
    detected = _detect_local_gpu_vram_gb()
    if detected is not None:
        return detected, "auto:nvidia-smi"
    return GPU_VRAM_PRESETS_GB["h100"], "default:h100"


def _format_text_report(
    status: str,
    config_path: str,
    overrides: list[str],
    gpu_vram_gb: float,
    gpu_source: str,
    cuda_context_gb: float,
    safety_margin: float,
    all_results: list[CheckResult],
    fail_count: int,
    warn_count: int,
) -> str:
    lines = [f"=== NeMo-RL Dry-Run Validator [{status}] ===", f"Config: {config_path}"]
    if overrides:
        lines.append("Overrides: " + " ".join(overrides))
    lines.append(
        f"Target GPU: {gpu_vram_gb:.0f} GiB ({gpu_source}, "
        f"cuda_context={cuda_context_gb:.1f} GiB, safety_margin={safety_margin:.0%})\n"
    )
    for tier, label in (
        (1, "Tier 1: Config, Compatibility & Topology"),
        (2, "Tier 2: Analytical VRAM & KV-Cache"),
    ):
        items = [r for r in all_results if r.tier == tier]
        if not items:
            continue
        lines.append(f"--- {label} ---")
        lines.extend(f"[{r.severity:4s}] ({r.category}) {r.message}" for r in items)
        lines.append("")
    lines.append(f"Summary: {status} ({fail_count} fail, {warn_count} warn)")
    return "\n".join(lines)


def main() -> int:
    """Run the requested checks and return one if any check fails."""
    args, overrides = parse_args()
    gpu_vram_gb, gpu_source = _resolve_gpu_vram(args)

    cfg, defaults_chain, all_results = expand_config(args.config, overrides)

    def allocation_count(explicit: int | None, key: str, fallback: str) -> int | None:
        if explicit is not None:
            return explicit
        name = key if os.environ.get(key) else fallback
        raw = os.environ.get(name)
        if not raw:
            return None
        try:
            return int(raw)
        except ValueError:
            _add(
                results=all_results,
                tier=1,
                category="slurm_alloc",
                severity="FAIL",
                message=f"{name} must be an integer, got {raw!r}.",
            )
            return None

    slurm_nodes = allocation_count(
        args.slurm_nodes, "SLURM_JOB_NUM_NODES", "SLURM_NNODES"
    )
    slurm_gpus = allocation_count(
        args.slurm_gpus_per_node, "GPUS_PER_NODE", "SLURM_GPUS_ON_NODE"
    )
    # ray.sub defaults to eight GPUs per node independently of Slurm's count.
    if (
        args.slurm_gpus_per_node is None
        and not os.environ.get("GPUS_PER_NODE")
        and slurm_gpus is not None
        and slurm_gpus != 8
    ):
        _add(
            all_results,
            1,
            "slurm_alloc",
            "WARN",
            f"If launching with ray.sub, set GPUS_PER_NODE={slurm_gpus} explicitly.",
        )
    head_env = os.environ.get("DEDICATED_RAY_HEAD") or "0"
    dedicated_ray_head = args.dedicated_ray_head or head_env == "1"
    if head_env not in {"0", "1"}:
        _add(
            all_results,
            1,
            "slurm_alloc",
            "FAIL",
            f"DEDICATED_RAY_HEAD must be 0 or 1, got {head_env!r}.",
        )
    topo: Optional[TopologySummary] = None
    arch: Optional[ModelArch] = None

    if cfg is not None and not any(
        c.category == "outdated_keys" and c.severity == "FAIL" for c in all_results
    ):
        runtime_cfg = cfg
        try:
            master = run_sc_compatibility_checks(cfg, all_results)
            validated: MasterConfig | GrpoMaster | PpoMaster | None = master
            if master is not None:
                # Keep the expanded YAML intact while using the runtime's normalized flags.
                runtime_cfg = {**cfg, "policy": master.policy}
                if master.value is not None:
                    runtime_cfg["value"] = master.value
                if master.on_policy_distillation is not None:
                    from nemo_rl.algorithms.opd import _opd_cfg

                    runtime_cfg["on_policy_distillation"] = _opd_cfg(master)
            elif not _is_single_controller_config(cfg):
                if not _is_ppo(cfg) and cfg.get("grpo") is None:
                    raise ValueError("Expected a GRPO or PPO configuration.")
                with (
                    contextlib.redirect_stdout(sys.stderr),
                    warnings.catch_warnings(record=True) as notices,
                ):
                    warnings.simplefilter("always", UserWarning)
                    validated = _validated_classic_config(cfg)
                for notice in notices:
                    _add(
                        all_results, 1, "classic_validator", "WARN", str(notice.message)
                    )
                runtime_cfg = {**cfg, "policy": validated.policy}
                if not _is_ppo(cfg):
                    from nemo_rl.algorithms.opd import _opd_cfg

                    runtime_cfg["on_policy_distillation"] = _opd_cfg(validated)
            # Classic PPO always runs a separate pass. With incomplete validation,
            # the existing warning covers checks whose active passes are unknown.
            if validated is not None:
                from nemo_rl.config.utils import get_algo_config

                # The launcher uses the schema defaults even when YAML omits them.
                algo_key = "ppo" if _is_ppo(cfg) else "grpo"
                runtime_cfg[algo_key] = dict(get_algo_config(validated))
            logprobs_required = validated is not None
            if validated is not None and (master is not None or not _is_ppo(cfg)):
                from nemo_rl.config.utils import (
                    get_algo_config,
                    skip_policy_logprob,
                    skip_reference_logprob,
                )

                algo = get_algo_config(validated)
                # During critic warmup, PPO cannot filter in the policy loss.
                warmup = (
                    master is not None
                    and master.ppo is not None
                    and master.ppo.policy_training_start_step > 0
                    and master.loss_fn.seq_logprob_error_in_loss
                )
                logprobs_required = warmup or not (
                    skip_policy_logprob(validated.loss_fn, algo)
                    and skip_reference_logprob(validated.loss_fn, algo)
                )
                # FP8 KV calibration uses the forward token budget even when both
                # log-probability passes are skipped.
                from nemo_rl.config import EntryPoint
                from nemo_rl.config.constants import REFITTABLE_FP8_KV_CACHE_DTYPES
                from nemo_rl.config.utils import is_async_grpo_enabled

                generation = validated.policy["generation"]
                async_grpo = master is None and is_async_grpo_enabled(
                    validated, entrypoint=EntryPoint.GRPO
                )
                if (
                    not async_grpo
                    and generation["backend"] == "vllm"
                    and cast("VllmConfig", generation)["vllm_cfg"].get("kv_cache_dtype")
                    in REFITTABLE_FP8_KV_CACHE_DTYPES
                ):
                    logprobs_required = True
            topo_results: list[CheckResult] = []
            if not any(
                r.category == "sc_validator" and r.severity == "FAIL"
                for r in all_results
            ):
                topo, topo_results = check_topology_and_parallelism(
                    runtime_cfg,
                    slurm_nodes,
                    slurm_gpus,
                    dedicated_ray_head,
                    logprobs_required=logprobs_required,
                    validated_automodel=master is not None
                    and _detect_policy_backend(master.policy) == "automodel",
                )
            all_results.extend(topo_results)
            if validated is not None and topo is not None:
                # Classic GRPO and PPO set the bypass when forcing an on-policy ratio.
                bypass = bool(os.environ.get("NRL_IGNORE_TP_ACCURACY_CHECK"))
                if master is None:
                    bypass |= validated.loss_fn.force_on_policy_ratio
                policy = validated.policy
                if (
                    not bypass
                    and topo.policy_tp >= 4
                    and "logprob_batch_size" in policy
                    and policy["logprob_batch_size"] != policy["train_micro_batch_size"]
                ):
                    raise ValueError(
                        "At TP >= 4, match policy.logprob_batch_size to "
                        "policy.train_micro_batch_size."
                    )
            all_results.extend(check_external_paths(cfg))
            if master is None and validated is not None and _is_ppo(cfg) and topo:
                # Classic PPO always places the critic on the training cluster.
                value = cast("PpoMaster", validated).value
                critic = replace(
                    topo, policy_backend=_detect_policy_backend(value), policy_dp=None
                )
                value_checks: list[CheckResult] = []
                _check_policy_parallelism(value, critic, value_checks, role="value")
                for check in value_checks:
                    if check.severity == "FAIL":
                        _add(all_results, 1, "value_parallel", "FAIL", check.message)
                _check_token_budgets(
                    value,
                    "value",
                    all_results,
                    single_controller=False,
                    rollout_length=validated.policy["max_total_sequence_length"],
                    logprobs_required=True,
                )
            if master is not None and topo is not None and topo.policy_dp:
                value_dp = None
                if master.ppo is not None and master.value is not None:
                    # Dedicated critics use whole nodes. Other critics share the trainer.
                    value_gpus = (
                        topo.value_nodes * topo.gpus_per_node or topo.train_total_gpus
                    )
                    critic = replace(
                        topo,
                        policy_backend=_detect_policy_backend(master.value),
                        train_total_gpus=value_gpus,
                        policy_dp=None,
                    )
                    checks: list[CheckResult] = []
                    _check_policy_parallelism(
                        master.value, critic, checks, role="value"
                    )
                    for check in checks:
                        if check.severity == "FAIL":
                            _add(
                                all_results, 1, "value_parallel", "FAIL", check.message
                            )
                    # The critic consumes policy rollouts, extended by any privileged prefix.
                    critic_length = master.policy["max_total_sequence_length"]
                    privilege = master.value.get("privileged_value")
                    if privilege is not None and privilege.enabled is True:
                        from nemo_rl.algorithms.ppo_utils.privileged_value import (
                            privilege_budget_tokens,
                        )

                        critic_length += privilege_budget_tokens(privilege)
                    _check_token_budgets(
                        master.value,
                        "value",
                        all_results,
                        single_controller=True,
                        rollout_length=critic_length,
                        logprobs_required=True,
                    )
                    value_dp = critic.policy_dp
                from nemo_rl.algorithms.single_controller_utils.config import (
                    resolve_grpo_chunk_alignment,
                    validate_automodel_grpo_chunk_alignment,
                )
                from nemo_rl.config.utils import is_ppo_run

                if is_ppo_run(master):
                    from nemo_rl.algorithms.single_controller_utils.config import (
                        resolve_ppo_chunk_alignment,
                    )

                    if value_dp:
                        resolve_ppo_chunk_alignment(master, topo.policy_dp, value_dp)
                else:
                    try:
                        with warnings.catch_warnings(record=True) as notices:
                            warnings.simplefilter("always", UserWarning)
                            resolve_grpo_chunk_alignment(master, topo.policy_dp)
                            validate_automodel_grpo_chunk_alignment(
                                master, topo.policy_dp
                            )
                        for notice in notices:
                            _add(
                                all_results,
                                1,
                                "batch_alignment",
                                "WARN",
                                str(notice.message),
                            )
                    except ValueError as exc:
                        _add(all_results, 1, "batch_alignment", "FAIL", str(exc))
        except ImportError as exc:
            _add(
                all_results,
                1,
                "validation",
                "WARN",
                f"Validation incomplete due to a missing dependency ({exc}).",
            )
        except (
            TypeError,
            ValueError,
            AttributeError,
            KeyError,
            OverflowError,
        ) as exc:
            _add(
                all_results,
                1,
                "config_input",
                "FAIL",
                f"Invalid configuration value: {exc}",
            )

        if args.skip_tier2 and not any(
            check.severity == "FAIL" for check in all_results
        ):
            _add(
                all_results,
                2,
                "tier2_vram",
                "WARN",
                "Tier 2 VRAM estimation skipped (--skip-tier2); memory fit is unverified.",
            )
        elif (
            not args.skip_tier2
            and topo is not None
            and not any(check.severity == "FAIL" for check in all_results)
        ):
            model_name = str(_deep_get(cfg, "policy", "model_name", default="") or "")
            cfg_json = find_model_config_json(model_name, args.model_config)
            if cfg_json is None:
                message = (
                    f"No model configuration found at {args.model_config}. Check the file or directory."
                    if args.model_config
                    else f"No local model configuration for {model_name}. Pass --model-config to estimate VRAM."
                )
                _add(all_results, 2, "model_config", "WARN", message)
            else:
                try:
                    arch = parse_model_arch(cfg_json)
                    _add(
                        all_results,
                        2,
                        "model_config",
                        "INFO",
                        f"Parsed {arch.model_type} from {arch.source}: total={arch.total_params / 1e9:.2f}B params "
                        f"(active={arch.active_params / 1e9:.2f}B, layers={arch.num_layers}, "
                        f"kv_layers={arch.num_kv_layers}, hidden={arch.hidden_size}, experts={arch.num_experts}"
                        + (
                            f", vision={arch.vision_params / 1e9:.2f}B"
                            if arch.has_vision_encoder
                            else ""
                        )
                        + (
                            f", ckpt={arch.checkpoint_size_gib:.2f} GiB"
                            if arch.checkpoint_size_gib
                            else ""
                        )
                        + ")",
                    )
                    all_results.extend(
                        estimate_policy_vram(
                            runtime_cfg,
                            topo,
                            arch,
                            gpu_vram_gb,
                            args.cuda_context_gb,
                            args.safety_margin,
                        )
                    )
                    all_results.extend(
                        estimate_rollout_vram(
                            runtime_cfg,
                            topo,
                            arch,
                            gpu_vram_gb,
                            args.cuda_context_gb,
                            args.safety_margin,
                        )
                    )
                except ImportError as exc:
                    _add(
                        all_results,
                        2,
                        "tier2_vram",
                        "WARN",
                        f"Memory estimates incomplete due to a missing dependency ({exc}).",
                    )
                except Exception as exc:
                    _add(
                        all_results,
                        2,
                        "model_config",
                        "FAIL",
                        f"Failed to parse model config.json ({cfg_json}): {exc}",
                    )

    fail_count = sum(1 for r in all_results if r.severity == "FAIL")
    warn_count = sum(1 for r in all_results if r.severity == "WARN")
    status = "FAIL" if fail_count else ("WARN" if warn_count else "PASS")

    payload = {
        "status": status,
        "config": args.config,
        "defaults_chain": defaults_chain,
        "overrides": overrides,
        "gpu_vram_gb": gpu_vram_gb,
        "gpu_source": gpu_source,
        "cuda_context_gb": args.cuda_context_gb,
        "safety_margin": args.safety_margin,
        "slurm_nodes": slurm_nodes,
        "slurm_gpus_per_node": slurm_gpus,
        "dedicated_ray_head": dedicated_ray_head,
        "topology": asdict(topo) if topo else None,
        "model_arch": asdict(arch) if arch else None,
        "checks": [asdict(r) for r in all_results],
    }
    text_report = _format_text_report(
        status,
        args.config,
        overrides,
        gpu_vram_gb,
        gpu_source,
        args.cuda_context_gb,
        args.safety_margin,
        all_results,
        fail_count,
        warn_count,
    )
    expanded_yaml = (
        yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
        if cfg is not None
        else ""
    )

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        (out_dir / "report.txt").write_text(text_report + "\n", encoding="utf-8")
        if cfg is not None:
            (out_dir / "expanded_config.yaml").write_text(
                expanded_yaml, encoding="utf-8"
            )

    if args.dump_config and cfg is not None:
        if args.dump_config == "-":
            print(expanded_yaml, end="")
            return 1 if fail_count > 0 else 0
        Path(args.dump_config).write_text(expanded_yaml, encoding="utf-8")

    print(json.dumps(payload, indent=2) if args.json else text_report)
    return 1 if fail_count > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
