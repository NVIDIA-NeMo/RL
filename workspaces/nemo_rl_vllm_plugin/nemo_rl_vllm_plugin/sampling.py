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

"""Fixes to vLLM's sampling parameters (always applied)."""

from typing import Any

from nemo_rl_vllm_plugin.patching import on_import, wrap
from nemo_rl_vllm_plugin.versions import Change

SAMPLING_PARAMS = "vllm.sampling_params"


def _wrap_update_from_generation_config(original: Any) -> Any:
    def update_from_generation_config(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._stop_token_ids_set = frozenset(self.stop_token_ids or ())

    return update_from_generation_config


def refresh_stop_set_from_generation_config() -> None:
    """Make EOS ids from generation_config.json stop generation.

    vLLM 0.35 freezes ``stop_token_ids`` into ``_stop_token_ids_set`` when it builds a
    ``SamplingParams``, and the scheduler checks only that set.
    ``update_from_generation_config`` adds the model's generation_config EOS ids
    afterwards without refreshing it. NeMo RL starts vLLM with ``skip_tokenizer_init``,
    so those ids are the only EOS vLLM knows: a model whose chat turn ends with one
    (Moonlight's ``<|im_end|>``) never stops. Remove once vLLM includes
    https://github.com/vllm-project/vllm/pull/69815.
    """
    from vllm.sampling_params import SamplingParams

    wrap(
        SamplingParams,
        "update_from_generation_config",
        _wrap_update_from_generation_config,
    )


CHANGES = (
    Change(
        "generation_config EOS ids join the stop set",
        by_vllm={
            # vLLM 0.33 checks stop_token_ids itself, so the added ids already stop.
            ">=0.33,<0.34": None,
            ">=0.35,<0.36": on_import(
                SAMPLING_PARAMS, refresh_stop_set_from_generation_config
            ),
        },
    ),
)
