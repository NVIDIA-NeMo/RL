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
"""GRPO whose policy update prefills each shared prompt once.

Registers the environment of the project's policy worker and runs the core GRPO
example with the same command line.
"""

import runpy
from pathlib import Path

from prompt_side_gradient.actor_environments import register_actor_environments

if __name__ == "__main__":
    register_actor_environments()
    nemo_rl_root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(nemo_rl_root / "examples" / "run_grpo.py"), run_name="__main__")
