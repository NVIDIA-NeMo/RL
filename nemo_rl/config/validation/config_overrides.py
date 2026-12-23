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

from typing import Any

from nemo_rl.config.interfaces import EntryPoint


def apply_config_overrides(config: dict[str, Any], *, entrypoint: EntryPoint) -> None:
    """Apply overrides in place so all checks see the same effective settings.

    Define a separate apply_<feature>_overrides function for each independent
    override and call it once here. Keep the conditions for applying the
    override inside that function.
    """
    pass
