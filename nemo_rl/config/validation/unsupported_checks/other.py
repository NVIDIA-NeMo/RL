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

from pydantic import BaseModel


def _check_checkpointing(config: BaseModel) -> None:
    pass


def _check_data(config: BaseModel) -> None:
    pass


def _check_data_plane(config: BaseModel) -> None:
    pass


def _check_env(config: BaseModel) -> None:
    pass


def check_other(config: BaseModel) -> None:
    """Check feature support in other configuration sections.

    If the checks for a section grow too large, move them into a separate module.
    """
    # dispatch checks
    _check_checkpointing(config)
    _check_data(config)
    _check_data_plane(config)
    _check_env(config)
