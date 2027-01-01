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

"""Startup checks for the template's plain Policy training path."""

from unittest.mock import patch

import pytest
import single_update

from nemo_rl.algorithms.grpo import MasterConfig


@pytest.mark.parametrize("stage", ["train", "logprob"])
def test_rejects_dispatch_limit_before_tokenizer_setup(stage: str) -> None:
    field = f"{stage}_max_physical_rows_per_dispatch"
    config = MasterConfig.model_construct(policy={"tokenizer": {}, field: 2})
    with patch.object(single_update, "get_tokenizer") as tokenizer:
        with pytest.raises(
            ValueError, match=rf"policy\.{field}.*plain Policy.*unset or null"
        ):
            single_update.main(config)
        tokenizer.assert_not_called()


@pytest.mark.parametrize(
    "limits",
    [
        {},
        {
            "train_max_physical_rows_per_dispatch": None,
            "logprob_max_physical_rows_per_dispatch": None,
        },
    ],
)
def test_allows_unbounded_dispatch(limits: dict[str, None]) -> None:
    config = MasterConfig.model_construct(policy={"tokenizer": {}, **limits})
    with patch.object(
        single_update, "get_tokenizer", side_effect=RuntimeError("stop before Ray")
    ):
        with pytest.raises(RuntimeError, match="stop before Ray"):
            single_update.main(config)
