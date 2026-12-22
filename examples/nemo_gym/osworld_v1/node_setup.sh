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

test -f "nemo_rl/models/generation/vllm/reasoning_parsers/nano_v3_reasoning_parser.py"
test -f "$OSWORLD_GYM_ROOT/resources_servers/osworld/app.py"
test -f "$OSWORLD_GYM_ROOT/responses_api_agents/osworld_agent/app.py"
test -x "$OSWORLD_GYM_ROOT/responses_api_agents/osworld_agent/install_optional_runtime_deps.sh"

case "$OSWORLD_COMPONENT_PYTHON" in
  /root/*|/opt/*) ;;
  *)
    echo "Refusing non-container component Python: $OSWORLD_COMPONENT_PYTHON" >&2
    exit 2
    ;;
esac

"$OSWORLD_COMPONENT_PYTHON" -c \
  'import sys; assert sys.version_info[:3] == (3, 13, 14), sys.version'
resolved_uv_python="$(uv python find 3.13.14)"
"$resolved_uv_python" -c \
  'import sys; assert sys.version_info[:3] == (3, 13, 14), sys.version'

"$OSWORLD_DRIVER_PYTHON" - <<'PY'
from pathlib import Path

import nemo_gym
import nemo_rl
import ray
import transfer_queue

expected = (
    (nemo_rl, Path("/opt/nemo-rl")),
    (nemo_gym, Path("/opt/nemo-rl/3rdparty/Gym-workspace/Gym")),
)
for module, root in expected:
    source = Path(module.__file__).resolve()
    if not source.is_relative_to(root):
        raise RuntimeError(f"{module.__name__} imported from unexpected path: {source}")

ray_version = tuple(int(part) for part in ray.__version__.split(".")[:2])
if ray_version < (2, 58):
    raise RuntimeError(f"Expected Ray >=2.58, found {ray.__version__}")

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
  test -f examples/nemo_gym/run_grpo_nemo_gym.py
  case "$OSWORLD_EVAL_MODE" in
    sft)
      eval_config=examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_eval_sft.yaml
      ;;
    checkpoint)
      eval_config=examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_eval_checkpoint.yaml
      ;;
    *)
      echo "OSWORLD_EVAL_MODE must be sft or checkpoint" >&2
      exit 2
      ;;
  esac
  "$OSWORLD_DRIVER_PYTHON" - "${OSWORLD_EVAL_CONFIG:-$eval_config}" <<'PY'
import os
import sys

from omegaconf import OmegaConf

from nemo_rl.algorithms.grpo import MasterConfig
from nemo_rl.config import EntryPoint, validate_config
from nemo_rl.utils.checkpoint_storage import make_storage
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers
from nemo_rl.utils.path_utils import as_path

register_omegaconf_resolvers()
config_path = sys.argv[1]
resolved = OmegaConf.to_container(load_config(config_path), resolve=True)
if not isinstance(resolved, dict):
    raise TypeError("OSWorld evaluation recipe did not resolve to a mapping")
config = validate_config(resolved, entrypoint=EntryPoint.GRPO, config_type=MasterConfig)
if os.environ["OSWORLD_EVAL_MODE"] == "checkpoint":
    # A dependency may publish the first step after submission. Without one,
    # GRPO would evaluate the initial policy instead of resuming.
    root = config.checkpointing.checkpoint_dir
    steps = make_storage(root).published_steps() if root else []
    if not steps:
        raise ValueError(
            f"No published step_N checkpoint under {root!r}. "
            "Set OSWORLD_EVAL_CHECKPOINT_DIR to the parent of the step directories."
        )
    latest = as_path(steps[-1][1])
    weights = latest / "policy" / "weights"
    if (
        not (latest / "training_info.json").is_file()
        or not weights.is_dir()
        or not any(weights.iterdir())
    ):
        raise ValueError(
            f"Incomplete checkpoint {latest}: expected training_info.json "
            "and nonempty policy/weights"
        )
print("osworld-v1-eval-config-ok", config_path)
PY
else
  # The driver validates the resolved training config with all launch overrides.
  test -f examples/run_single_controller.py
  test -f examples/nemo_gym/osworld_nano_omni_30ba3b_opensandbox_checkpoint.yaml
fi
