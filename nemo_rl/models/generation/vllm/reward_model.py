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

"""Continuous batching of scalar reward-model requests on dedicated GPUs."""

import logging
from itertools import cycle
from typing import TYPE_CHECKING
from uuid import uuid4

import ray
import torch

from nemo_rl.distributed.actor_environments import VLLM_REWARD_MODEL_ACTOR_FQN
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.named_sharding import NamedSharding
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.distributed.worker_groups import RayWorkerBuilder, RayWorkerGroup
from nemo_rl.models.generation.interfaces import GenerationDatumSpec
from nemo_rl.models.policy.interfaces import ScoreOutputSpec

if TYPE_CHECKING:
    from vllm.config import ModelConfig

LOGGER = logging.getLogger(__name__)


def _pooling_token_ids(
    token_ids: list[int],
    *,
    model_config: "ModelConfig",
    tokenizer_pad_token_id: int | None,
) -> list[int]:
    """Match the HF classifier's last non-padding position when PAD is also EOS."""
    pooler = model_config.pooler_config
    if pooler is None or pooler.get_seq_pooling_type() != "LAST":
        return token_ids

    # AutoModel fills a missing model PAD from the tokenizer. Zero is a valid ID.
    pad_id = getattr(model_config.hf_text_config, "pad_token_id", None)
    if pad_id is None:
        pad_id = tokenizer_pad_token_id

    end = len(token_ids)
    while end and token_ids[end - 1] == pad_id:
        end -= 1
    if not end:
        raise ValueError("Reward scoring requires at least one non-padding token.")
    return token_ids if end == len(token_ids) else token_ids[:end]


@ray.remote  # pragma: no cover
class VllmRewardModelWorker:
    """One independent pooling engine per GPU, shared by concurrent score calls."""

    async def initialize(
        self,
        *,
        model: str,
        precision: str,
        max_model_len: int,
        tokenizer_pad_token_id: int | None,
    ) -> None:
        """Start the pooling engine and verify that it returns one classification logit."""
        # Only the worker runs in the vLLM environment.
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        self.tokenizer_pad_token_id = tokenizer_pad_token_id
        self.engine = AsyncLLM.from_engine_args(
            AsyncEngineArgs(
                model=model,
                runner="pooling",
                dtype=precision,
                max_model_len=max_model_len,
                skip_tokenizer_init=True,
                enable_logging_iteration_details=LOGGER.isEnabledFor(logging.DEBUG),
            )
        )
        tasks = await self.engine.get_supported_tasks()
        labels = getattr(self.engine.model_config.hf_config, "num_labels", None)
        if "classify" not in tasks or labels != 1:
            raise ValueError(
                f"Reward model {model!r} must support classification with one scalar "
                f"label, got tasks={tasks!r}, num_labels={labels!r}."
            )

    async def score(self, token_ids: list[int]) -> float:
        """Return the raw classification logit for one tokenized conversation."""
        from vllm import PoolingParams
        from vllm.outputs import ScoringOutput

        token_ids = _pooling_token_ids(
            token_ids,
            model_config=self.engine.model_config,
            tokenizer_pad_token_id=self.tokenizer_pad_token_id,
        )
        # Bradley-Terry rewards are raw logits. The default activation would
        # change their scale and hence the relative advantages within a group.
        async for result in self.engine.encode(
            prompt={"prompt_token_ids": token_ids},
            pooling_params=PoolingParams(task="classify", use_activation=False),
            request_id=uuid4().hex,
        ):
            if result.finished:
                return ScoringOutput.from_base(result.outputs).score
        raise RuntimeError("vLLM finished without returning a reward score.")

    def shutdown(self) -> None:
        if hasattr(self, "engine"):
            self.engine.shutdown()


class VllmRewardModel:
    """Route unpadded examples to replicas without a collective or DP padding."""

    def __init__(
        self,
        cluster: RayVirtualCluster,
        *,
        model: str,
        precision: str,
        max_model_len: int,
        tokenizer_pad_token_id: int | None,
    ) -> None:
        self.worker_group = RayWorkerGroup(
            cluster=cluster,
            remote_worker_builder=RayWorkerBuilder(VLLM_REWARD_MODEL_ACTOR_FQN),
            sharding_annotations=NamedSharding(
                layout=list(range(cluster.world_size())), names=["data_parallel"]
            ),
            name_prefix="vllm_reward_model",
        )
        try:
            ray.get(
                self.worker_group.run_all_workers_single_data(
                    "initialize",
                    model=model,
                    precision=precision,
                    max_model_len=max_model_len,
                    tokenizer_pad_token_id=tokenizer_pad_token_id,
                )
            )
        except Exception:
            # A dead replica can abort graceful cleanup before the group kills its workers.
            try:
                self.shutdown()
            except Exception:
                LOGGER.exception("Reward worker cleanup failed after startup error")
                try:
                    self.worker_group.shutdown(force=True)
                except Exception:
                    LOGGER.exception("Failed to stop reward workers")
            raise
        self._replicas = cycle(self.worker_group.workers)

    def score(
        self, data: BatchedDataDict[GenerationDatumSpec]
    ) -> BatchedDataDict[ScoreOutputSpec]:
        """Score right-padded rows by length and return a float32 vector in input order."""
        # Submit the whole batch before waiting. ray.get preserves input order
        # even if requests on different replicas finish out of order.
        refs = [
            next(self._replicas).score.remote(row[:length].tolist())
            for row, length in zip(
                data["input_ids"], data["input_lengths"], strict=True
            )
        ]
        return BatchedDataDict(
            {"scores": torch.tensor(ray.get(refs), dtype=torch.float32)}
        )

    def shutdown(self) -> None:
        self.worker_group.shutdown(cleanup_method="shutdown")
