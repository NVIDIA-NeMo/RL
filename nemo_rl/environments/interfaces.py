# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import abc
from typing import Generic, NamedTuple, TypeVar

from torch import Tensor

from nemo_rl.data.interfaces import LLMMessageLogType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict

# Type variable for environment-specific metadata
MetadataT = TypeVar("MetadataT")


class EnvironmentReturn(NamedTuple, Generic[MetadataT]):
    """Standard batched return type for environment step methods.

    **All elements are batched.**
    observations: New observation from the environment.
                  It's a (batched) 'message' type, which is a dict
                  with keys 'role' and 'content'.
    metadata: Updated metadata from the environment.
    next_stop_strings: The stop strings for the next turn.
                       If your environment is a game or similar,
                       you may want to return a list of stop strings
                       that are valid actions for the next turn or
                       similar. This field lets you control this per turn.
    rewards: the rewards for this turn.
    terminateds: whether the episode ended this turn.
    answers: the answers for this turn.
    """

    observations: list[dict[str, str]]
    metadata: list[MetadataT]
    next_stop_strings: list[list[str] | None] | list[None]
    rewards: (
        Tensor | dict[str, Tensor]
    )  ## Tensor[B] for single-reward, dict of {name: Tensor[B]} for multi-reward (e.g. GDPO)
    terminateds: Tensor
    answers: list[str | None] | None


class EnvironmentInterface(abc.ABC, Generic[MetadataT]):
    @abc.abstractmethod
    def step(
        self,
        message_log_batch: list[LLMMessageLogType],
        metadata: list[MetadataT],
    ) -> EnvironmentReturn[MetadataT]:
        """Runs a step in the environment. Allows for asynchrony with remote servers, but it's not required (this function is a ray remote).

        message_log_batch: batch of OpenAI-API-like message logs that represent interactions with the LLM.
                  Each element is a list[dict[str, Union[str, torch.Tensor]]].
                  For example, if this were a Math Environment, then the message log
                  would be
                  [
                    {"role": "user", "content": "problem"},
                    {"role": "assistant", "content": "response"},
                  ]
                  but if this were a code environment
                  with feedback, it would be:
                  [
                    {"role": "user", "content": "problem"},
                    {"role": "assistant", "content": "response"},
                    {"role": "user", "content": "code result"},
                    {"role": "assistant", "content": "model response"},
                  ]
        metadata:     batch of whatever the environment needs to keep track of. I.e.
                      math solutions, code unit tests, or agent states. Can be None if episode terminated.

        Returns:
        - EnvironmentReturn NamedTuple containing observations, metadata, next_stop_strings, rewards, and terminateds flags.
        """

    @abc.abstractmethod
    def global_post_process_and_metrics(
        self, batch: BatchedDataDict
    ) -> tuple[BatchedDataDict, dict]:
        """Post processing function after all rollouts are done for the batch and returns metrics."""

    def service_metrics(self) -> dict[str, float]:
        """Load, since the previous call, of a service this environment drives.

        Async GRPO logs the answer every step under ``environment/``, for example
        a judge model's idle time and queue depth, beside the training and
        generation metrics. It asks once before collection starts and, only if
        that answer is not empty, again every step, waiting for the answer: an
        environment actor that reports should serve this call on a thread its
        environment steps cannot hold, such as a Ray concurrency group of its own.
        An environment that drives no such service reports nothing.
        """
        return {}
