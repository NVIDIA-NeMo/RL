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


"""Persist prompt revisit state at the same cursor as rollout admissions."""

from __future__ import annotations

import random
from typing import Any

from torch.utils.data import SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.prompt_cache import PromptCache, PromptCacheConfig


class PromptCacheDataLoader(StatefulDataLoader):
    def __init__(
        self,
        *args: Any,
        cache_config: PromptCacheConfig | None,
        seed: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.prompt_cache = (
            PromptCache(cache_config, random.Random(seed)) if cache_config else None
        )
        self._pending_prompts: list[DatumSpec] = []

    @property
    def filters_admissions(self) -> bool:
        return self.prompt_cache is not None or bool(self._pending_prompts)

    def covers_all_future_draws(self, visited: int) -> bool:
        # A shuffled drop-last loader may have omitted the only eligible prompt.
        if isinstance(self.sampler, SequentialSampler) or visited == len(self.dataset):
            return True
        cache = self.prompt_cache
        return (
            cache is not None
            and len(cache.history) == len(self.dataset)
            and all(
                row.groups >= cache.config.min_observed_groups
                and cache.config.rerun_probability(row.pass_rate) == 0
                for row in cache.history.values()
            )
        )

    def eligible_batch(
        self, batch: BatchedDataDict, *, require_full: bool
    ) -> BatchedDataDict:
        cache = self.prompt_cache
        if cache is None and not self._pending_prompts:
            return batch
        selected = [
            i
            for i in range(batch.size)
            if cache is None
            or cache.should_generate((batch["task_name"][i], batch["idx"][i]))
        ]
        if len(selected) == batch.size and not self._pending_prompts:
            return batch
        if not require_full and not self._pending_prompts:
            return batch.select_indices(selected) if selected else BatchedDataDict()
        # Step-stamped samplers need complete admissions even when a raw loader
        # batch contains cache hits. Keep at most one batch across draws/epochs.
        self._pending_prompts.extend(
            {k: v[i] for k, v in batch.items()} for i in selected
        )
        if require_full and len(self._pending_prompts) < self.batch_size:
            return BatchedDataDict()
        count = self.batch_size if require_full else len(self._pending_prompts)
        if not count:
            return BatchedDataDict()
        prompts = self._pending_prompts[:count]
        del self._pending_prompts[:count]
        return self.collate_fn(prompts)

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict().copy()
        if self.prompt_cache is not None or self._pending_prompts:
            state["prompt_cache"] = {
                "history_state": self.prompt_cache.state_dict()
                if self.prompt_cache
                else None,
                "pending": [
                    (p.get("task_name"), p["idx"]) for p in self._pending_prompts
                ],
            }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        state = state_dict.copy()
        saved = state.pop("prompt_cache", None)
        super().load_state_dict(state)
        if self.prompt_cache is not None:
            self.prompt_cache.load_state_dict(saved["history_state"] if saved else None)
        self._pending_prompts = []
        if saved is not None:
            for task, index in saved["pending"]:
                prompt = self.dataset[index]
                if (prompt.get("task_name"), prompt["idx"]) != (task, index):
                    raise ValueError(
                        f"Dataset no longer contains cached admission {(task, index)!r}"
                    )
                self._pending_prompts.append(prompt)
