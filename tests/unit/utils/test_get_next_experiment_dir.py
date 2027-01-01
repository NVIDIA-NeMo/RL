# Copyright (c) 2027, NVIDIA CORPORATION.  All rights reserved.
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

from nemo_rl.utils.logger import get_next_experiment_dir


def _next_ids(base, count=4):
    return [os.path.basename(get_next_experiment_dir(str(base))) for _ in range(count)]


def test_get_next_experiment_dir_increments(tmp_path):
    """A plain base dir gives a fresh exp_NNN folder for every run."""
    base = tmp_path / "logs"
    base.mkdir()

    assert _next_ids(base) == ["exp_001", "exp_002", "exp_003", "exp_004"]


def test_get_next_experiment_dir_ignores_experiment_like_parent(tmp_path):
    """An ``exp_N`` component in a parent dir is not an existing run."""
    base = tmp_path / "exp_5" / "logs"
    base.mkdir(parents=True)

    assert _next_ids(base) == ["exp_001", "exp_002", "exp_003", "exp_004"]


def test_get_next_experiment_dir_ignores_nested_experiment_like_parents(tmp_path):
    """Only the final path component counts, however deep the parents go."""
    base = tmp_path / "exp_5" / "exp_7" / "logs"
    base.mkdir(parents=True)

    assert _next_ids(base) == ["exp_001", "exp_002", "exp_003", "exp_004"]


def test_get_next_experiment_dir_escapes_glob_characters_in_base(tmp_path):
    """Glob metacharacters in the base dir are matched literally."""
    base = tmp_path / "run[1]" / "logs"
    base.mkdir(parents=True)

    assert _next_ids(base) == ["exp_001", "exp_002", "exp_003", "exp_004"]
