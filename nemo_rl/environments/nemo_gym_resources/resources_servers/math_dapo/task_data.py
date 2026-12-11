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
"""Task-data schema for the ``math_dapo`` NeMo-Gym resources server."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TaskData(BaseModel):
    """Input row fields consumed by ``math_dapo`` verification."""

    model_config = ConfigDict(extra="allow")

    expected_answer: str = Field(
        description="Reference answer compared against the model's last `Answer: ...` line.",
        json_schema_extra={"consumed_by": ["verify"]},
    )
    question: Optional[str] = Field(
        default=None,
        description="Problem statement carried for provenance; not read by verify.",
        json_schema_extra={"consumed_by": ["provenance"]},
    )
