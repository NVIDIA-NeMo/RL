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

from nemo_rl.config.validation.interfaces import EntryPoint
from nemo_rl.config.validation.unsupported_checks.utils import (
    raise_unsupported_feature,
)
from nemo_rl.config.validation.utils import get_data_config


def _check_checkpointing(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    if entrypoint != EntryPoint.SFT_V2:
        return

    # resolve config
    checkpointing = getattr(config, "checkpointing", None)
    metric_name = checkpointing.metric_name if checkpointing is not None else None

    # checkpointing.metric_name
    if metric_name is not None and metric_name.startswith("val:"):
        raise_unsupported_feature(
            feature=f"checkpointing.metric_name={metric_name!r}",
            condition="using SFT v2",
            suggestion="use 'train:<metric>' or null.",
        )


def _check_data(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    data = get_data_config(config)
    if data is None:
        return

    # resolve config
    data_backend = data.get("backend")
    data_validation = data.get("validation")

    # energon
    if entrypoint == EntryPoint.SFT and data_backend == "energon":
        raise_unsupported_feature(
            feature="energon",
            condition="using SFT v1",
            suggestion="use SFT v2.",
        )

    # data.validation
    if entrypoint == EntryPoint.SFT_V2 and data_validation is not None:
        raise_unsupported_feature(
            feature="validation data",
            condition="using SFT v2",
            suggestion="set data.validation=null.",
        )


def _check_data_plane(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    if entrypoint != EntryPoint.GRPO:
        return

    # resolve config
    data_plane = getattr(config, "data_plane", None)

    # data_plane
    if data_plane and data_plane.get("enabled"):
        raise_unsupported_feature(
            feature="data_plane.enabled=true",
            condition="using legacy GRPO",
            suggestion="use SingleController or set data_plane.enabled=false.",
        )


def _check_env(config: BaseModel) -> None:
    pass


def check_other(config: BaseModel, *, entrypoint: EntryPoint) -> None:
    """Check feature support in other configuration sections.

    If the checks for a section grow too large, move them into a separate module.
    """
    # dispatch checks
    _check_checkpointing(config, entrypoint=entrypoint)
    _check_data(config, entrypoint=entrypoint)
    _check_data_plane(config, entrypoint=entrypoint)
    _check_env(config)
