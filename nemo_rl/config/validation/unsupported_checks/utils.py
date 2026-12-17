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

from typing import NoReturn


def raise_unsupported_feature(
    *,
    feature: str,
    condition: str | None = None,
    suggestion: str | None = None,
    tracking_url: str | None = None,
) -> NoReturn:
    """Raise ValueError with the feature, context, workaround, and tracking link."""
    message = f"Currently, {feature} is not supported"
    if condition:
        message += f" when {condition}"
    parts = [f"{message}."]
    if suggestion:
        parts.append(f"Please {suggestion}")
    if tracking_url:
        parts.append(f"Tracking: {tracking_url}")
    else:
        parts.append(
            "Please file an issue at https://github.com/NVIDIA-NeMo/RL if needed."
        )
    raise ValueError(" ".join(parts))
