#!/bin/bash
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

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "$SCRIPT_DIR/runtime_env.sh"
cd "$OSWORLD_RL_ROOT"

require_file() {
  if [[ ! -f "$1" || ! -r "$1" ]]; then
    echo "Missing or unreadable file: $1" >&2
    exit 2
  fi
}

require_file "$CONFIG"
if [[ -n "${OSWORLD_EVAL_MODE:-}" ]]; then
  require_file examples/nemo_gym/run_grpo_nemo_gym.py
else
  # The driver validates the training recipe once all launch overrides are available.
  require_file examples/run_single_controller.py
fi
require_file nemo_rl/models/generation/vllm/reasoning_parsers/nano_v3_reasoning_parser.py
require_file "$OSWORLD_GYM_ROOT/resources_servers/osworld/app.py"
require_file "$OSWORLD_GYM_ROOT/responses_api_agents/osworld_agent/app.py"
installer="$OSWORLD_GYM_ROOT/responses_api_agents/osworld_agent/install_optional_runtime_deps.sh"
if [[ ! -x "$installer" ]]; then
  echo "Missing or non-executable installer: $installer" >&2
  exit 2
fi

case "$OSWORLD_COMPONENT_PYTHON" in
  /root/*|/opt/*) ;;
  *)
    echo "Refusing non-container component Python: $OSWORLD_COMPONENT_PYTHON" >&2
    exit 2
    ;;
esac

resolved_uv_python="$(uv python find "$python_version")"
for py in "$OSWORLD_COMPONENT_PYTHON" "$OSWORLD_DRIVER_PYTHON" "$resolved_uv_python"; do
  "$py" -c '
import platform
import sys
if platform.python_version() != sys.argv[1]:
    raise RuntimeError(f"{sys.executable}: expected Python {sys.argv[1]}, found {sys.version}")
' "$python_version"
done

"$OSWORLD_DRIVER_PYTHON" - "$OSWORLD_RL_ROOT" "$OSWORLD_GYM_ROOT" <<'PY'
import sys
import tomllib
from pathlib import Path

import nemo_gym
import nemo_rl
import ray
import transfer_queue
from packaging.requirements import Requirement

rl_root, gym_root = map(Path, sys.argv[1:])
for module, root in ((nemo_rl, rl_root), (nemo_gym, gym_root)):
    source = Path(module.__file__).resolve()
    if not source.is_relative_to(root):
        raise RuntimeError(f"{module.__name__} imported from unexpected path: {source}")

# The agent requires Gym's Ray extra and must join the driver's cluster.
rl = tomllib.loads((rl_root / "pyproject.toml").read_text())["project"]
gym = tomllib.loads((gym_root / "pyproject.toml").read_text())["project"]
for deps in (rl["dependencies"], gym["optional-dependencies"]["ray"]):
    req = next(r for r in map(Requirement, deps) if r.name == "ray")
    if ray.__version__ not in req.specifier:
        raise RuntimeError(f"Expected {req}, found Ray {ray.__version__}")

print(
    "osworld-v1-node-preflight-ok",
    Path(nemo_rl.__file__).resolve(),
    Path(nemo_gym.__file__).resolve(),
    Path(transfer_queue.__file__).resolve(),
)
PY

"$OSWORLD_DRIVER_PYTHON" - <<'PY'
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager

plugin_path = (
    "nemo_rl/models/generation/vllm/reasoning_parsers/"
    "nano_v3_reasoning_parser.py"
)
ReasoningParserManager.import_reasoning_parser(plugin_path)
ParserManager.get_reasoning_parser("nano_v3")
print("osworld-v1-reasoning-parser-preflight-ok", plugin_path)
PY

if [[ -n "${OSWORLD_EVAL_MODE:-}" ]]; then
  "$OSWORLD_DRIVER_PYTHON" - "$CONFIG" "${OVERRIDES[@]}" <<'PY'
import glob
import json
import math
import os
import sys
from collections.abc import Mapping
from pathlib import Path

from omegaconf import OmegaConf

from nemo_rl.algorithms.grpo import GRPOConfig, MasterConfig
from nemo_rl.algorithms.metric_utils import VALIDATION_ACCURACY_KEY, VALIDATION_PASS_K_KEY
from nemo_rl.config import EntryPoint, validate_config
from nemo_rl.experience.reward_penalties import effort_shaping_enabled
from nemo_rl.experience.rollouts import get_effort_config
from nemo_rl.utils.checkpoint_storage import make_storage
from nemo_rl.utils.config import load_config, parse_hydra_overrides, register_omegaconf_resolvers

register_omegaconf_resolvers()
config_path = sys.argv[1]
cfg = parse_hydra_overrides(load_config(config_path), sys.argv[2:])
resolved = OmegaConf.to_container(cfg, resolve=True)
config = validate_config(resolved, entrypoint=EntryPoint.GRPO, config_type=MasterConfig)
mode = os.environ["OSWORLD_EVAL_MODE"]
expected = {"sft": "never", "checkpoint": "required"}[mode]
# Older GRPO accepts extra keys but ignores resume_mode when loading weights.
if "resume_mode" not in GRPOConfig.model_fields:
    raise RuntimeError("OSWorld evaluation requires a checkout with grpo.resume_mode support")
if config.grpo.resume_mode != expected:
    raise ValueError(
        f"{mode} evaluation requires grpo.resume_mode={expected}, "
        f"got {config.grpo.resume_mode} in {config_path}"
    )

# The evaluator uses a training entrypoint. It must validate before the first
# update and stop even if every task scores zero. Async GRPO can continue
# training after a validation error.
if config.grpo.async_grpo.enabled:
    raise ValueError("Evaluation requires grpo.async_grpo.enabled=false")
if not config.grpo.val_at_start:
    raise ValueError("Evaluation requires grpo.val_at_start=true")
if mode == "checkpoint" and not config.grpo.val_at_resume:
    raise ValueError("Checkpoint evaluation requires grpo.val_at_resume=true")
# The GRPO validator already requires grouped validation for pass_k.
metrics = (VALIDATION_ACCURACY_KEY, VALIDATION_PASS_K_KEY)
metric = config.grpo.stop_at_validation_metric
if metric not in metrics:
    raise ValueError(
        f"Evaluation requires grpo.stop_at_validation_metric={' or '.join(metrics)}, "
        f"got {metric!r} in {config_path}"
    )
threshold = config.grpo.stop_at_validation_threshold
if threshold is None or not math.isfinite(threshold) or threshold > 0:
    raise ValueError(
        "Evaluation requires a finite grpo.stop_at_validation_threshold <= 0, "
        f"got {threshold!r} in {config_path}"
    )
gym = config.env["nemo_gym"]
if gym.get("is_trajectory_collection"):
    raise ValueError("Evaluation requires env.nemo_gym.is_trajectory_collection=false")
# An explicit recipe root wins over the prepared OSWorld component environments.
if "uv_venv_dir" in gym:
    configured = gym["uv_venv_dir"]
    prepared = os.environ["NEMO_GYM_VENV_DIR"]
    if (
        not isinstance(configured, str)
        or not Path(configured).is_absolute()
        or Path(configured).resolve() != Path(prepared).resolve()
    ):
        raise ValueError(
            f"env.nemo_gym.uv_venv_dir={configured!r} must be an absolute path matching "
            f"NEMO_GYM_VENV_DIR={prepared!r}. Omit the key and use OSWORLD_GYM_VENV_DIR."
        )
# An omitted mode inherits Gym's OSWORLD_REWARD_MODE. Either signed rewards
# or effort shaping can put accuracy below the initial stop threshold.
agent = gym["osworld_nano_omni_agent"]["responses_api_agents"]["osworld_agent"]
if agent.get("reward_mode") != "binary":
    raise ValueError("OSWorld evaluation requires explicit reward_mode=binary in the recipe")
if effort_shaping_enabled(get_effort_config(config.env)):
    raise ValueError("OSWorld evaluation requires disabling env.nemo_gym.effort_levels")

if config.data.get("use_multiple_dataloader"):
    raise ValueError(f"Evaluation requires data.use_multiple_dataloader=false in {config_path}")
shard = Path(os.environ["OSWORLD_GRPO_VAL_DATA"]).resolve()
validation = config.data.get("validation")
if isinstance(validation, list) and len(validation) == 1:
    validation = validation[0]
# As in the dataset loader, only missing keys inherit from data.default.
defaults = config.data.get("default") or {}
path = validation.get("data_path", defaults.get("data_path")) if isinstance(validation, Mapping) else None
if not path or glob.has_magic(path) or Path(path).resolve() != shard:
    raise ValueError(
        "Evaluation requires one literal data.validation.data_path "
        f"matching OSWORLD_GRPO_VAL_DATA={str(shard)!r}, got {path!r} in {config_path}"
    )

if mode == "checkpoint":
    root = config.checkpointing.checkpoint_dir
    requested = os.environ["OSWORLD_EVAL_CHECKPOINT_DIR"]
    if not root or Path(root).resolve() != Path(requested).resolve():
        raise ValueError(
            f"checkpointing.checkpoint_dir={root!r} does not match "
            f"OSWORLD_EVAL_CHECKPOINT_DIR={requested!r} in {config_path}"
        )
    # A dependency may publish the first step after submission. Check here
    # so a missing step fails before Ray starts.
    steps = make_storage(root).published_steps()
    if not steps:
        raise ValueError(
            f"No published step_N checkpoint under {root!r}. "
            "Set OSWORLD_EVAL_CHECKPOINT_DIR to the parent of the step directories."
        )
    latest = Path(steps[-1][1])
    weights = latest / "policy" / "weights"
    metadata = latest / "training_info.json"
    if not metadata.is_file() or not weights.is_dir() or not any(weights.iterdir()):
        raise ValueError(
            f"Incomplete checkpoint {latest}: expected training_info.json "
            "and nonempty policy/weights"
        )
    try:
        training_info = json.loads(metadata.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid {metadata}: {error}") from error
    if not isinstance(training_info, dict):
        raise ValueError(f"Expected a JSON object in {metadata}")
    cursor = latest / "train_dataloader.pt"
    if not cursor.is_file() or not cursor.stat().st_size:
        raise ValueError(f"Incomplete checkpoint: expected nonempty {cursor}")
print("osworld-v1-eval-config-ok", config_path)
PY
fi
