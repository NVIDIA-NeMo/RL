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

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from torch.utils.data import SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.experience.prompt_cache import PromptCache, PromptCacheConfig

if TYPE_CHECKING:
    from nemo_rl.data.interfaces import DatumSpec


class CyclingDataLoader:
    """Repeat a stateful dataloader until its consumer stops."""

    def __init__(self, dataloader: StatefulDataLoader) -> None:
        self.dataloader = dataloader

    def __iter__(self) -> Iterator[BatchedDataDict]:
        consecutive_empty_epochs = 0
        while True:
            produced_this_epoch = False
            for batch in self.dataloader:
                produced_this_epoch = True
                yield batch

            if produced_this_epoch:
                consecutive_empty_epochs = 0
            else:
                consecutive_empty_epochs += 1
                if consecutive_empty_epochs >= 2:
                    raise RuntimeError(
                        "Dataloader yielded no batches for two consecutive epochs"
                    )

    def state_dict(self) -> dict[str, Any]:
        return self.dataloader.state_dict()


class MultipleDataloaderWrapper:
    """Wrapper for multiple dataloaders.

    This wrapper is used to sample data from multiple dataloaders using a custom dataloader function.

    When a single dataloader is exhausted, the data iterator must be reset in the custom dataloader function (as demonstrated in `examples/custom_dataloader/custom_dataloader.py`).
    This design ensures that the MultipleDataloaderWrapper operates as an infinite iterator, where __next__() will not raise StopIteration and __len__() is not supported.
    """

    def __init__(
        self,
        expected_num_prompts: int,
        data_config: dict,
        dataloaders: dict[str, StatefulDataLoader],
    ):
        self.expected_num_prompts = expected_num_prompts
        self.data_config = data_config
        self.dataloaders = dataloaders

        # init data iterators
        self.data_iterators = {
            task_name: iter(dataloader) for task_name, dataloader in dataloaders.items()
        }

        # custom dataloader function to decide how to sample the data from the dataloaders
        self.custom_dataloader_func = self._load_custom_dataloader_func()
        # records to pass additional information to the custom dataloader function
        self.records = {}

    def _load_custom_dataloader_func(self):
        import sys
        from pathlib import Path

        from hydra.utils import get_method

        project_root_path = Path(__file__).absolute().parents[2]
        sys.path = [str(project_root_path)] + sys.path

        return get_method(self.data_config["custom_dataloader"])

    def __iter__(self):
        return self

    def __next__(self):
        # sample data from the dataloaders
        result, self.data_iterators = self.custom_dataloader_func(
            self.data_iterators, self.dataloaders, **self.records
        )

        # check if the number of prompts is expected
        assert len(result["message_log"]) == self.expected_num_prompts, (
            f"Expected {self.expected_num_prompts} prompts, but got {len(result['message_log'])}"
        )

        # reset records
        self.records = {}

        return result

    def set_records(self, records: dict):
        """Set the records for the custom dataloader.

        Records are used to pass additional information to the custom dataloader function to decide how to sample the data from the dataloaders.
        """
        self.records.update(records)


class PromptCacheDataLoader(StatefulDataLoader):
    """Checkpoint accepted prompts and visit history at the same dataset cursor."""

    def __init__(
        self,
        *args: Any,
        cache_config: PromptCacheConfig | None,
        seed: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.prompt_cache = PromptCache(cache_config, seed) if cache_config else None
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
        if not self.filters_admissions:
            return batch
        selected = [
            i
            for i in range(batch.size)
            if cache is None
            or cache.should_generate((batch["task_name"][i], batch["idx"][i]))
        ]
        if not self._pending_prompts:
            if len(selected) == batch.size:
                return batch
            if not require_full:
                return batch.select_indices(selected)
        # Step-stamped samplers need complete admissions even when a raw loader
        # batch contains cache hits. Keep at most one batch across draws/epochs.
        self._pending_prompts.extend(
            {k: v[i] for k, v in batch.items()} for i in selected
        )
        count = self.batch_size if require_full else len(self._pending_prompts)
        if len(self._pending_prompts) < count:
            return BatchedDataDict()
        prompts = self._pending_prompts[:count]
        del self._pending_prompts[:count]
        return self.collate_fn(prompts)

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict().copy()
        if self.filters_admissions:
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
