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

from collections.abc import Callable, Iterator
from copy import copy
from dataclasses import dataclass
from typing import Any

import torch
from datasets import Dataset
from torch.utils.data import ConcatDataset
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import RandomSampler

from nemo_rl.data.datasets.processed_dataset import AllTaskProcessedDataset
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


@dataclass(frozen=True)
class AsyncGRPODataloaderSpec:
    """Data and settings for creating an async GRPO loader in a Ray worker."""

    dataset: Any
    batch_size: int | None
    shuffle: bool
    drop_last: bool
    num_workers: int
    collate_fn: Callable
    checkpoint_path: str | None
    generator: torch.Generator | None = None
    sampler_generator_state: torch.Tensor | None = None

    @classmethod
    def from_dataloader(
        cls,
        dataloader: StatefulDataLoader,
        *,
        shuffle: bool,
        checkpoint_path: str | None,
    ) -> "AsyncGRPODataloaderSpec":
        """Detach Arrow cache files while leaving row processing lazy."""
        return cls(
            dataset=_detach_arrow_cache(dataloader.dataset),
            batch_size=dataloader.batch_size,
            shuffle=shuffle,
            drop_last=dataloader.drop_last,
            num_workers=dataloader.num_workers,
            collate_fn=dataloader.collate_fn,
            checkpoint_path=checkpoint_path,
            generator=dataloader.generator,
            sampler_generator_state=(
                dataloader.sampler.generator.get_state() if shuffle else None
            ),
        )

    def build(self) -> StatefulDataLoader:
        """Create the local loader without starting iteration."""
        sampler = None
        if self.sampler_generator_state is not None:
            generator = (
                self.generator if self.generator is not None else torch.Generator()
            )
            generator.set_state(self.sampler_generator_state)
            sampler = RandomSampler(self.dataset, generator=generator)
        return StatefulDataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle and sampler is None,
            sampler=sampler,
            drop_last=self.drop_last,
            num_workers=self.num_workers,
            collate_fn=self.collate_fn,
            generator=self.generator,
        )


def _detach_arrow_cache(dataset: Any) -> Any:
    if isinstance(dataset, AllTaskProcessedDataset):
        detached = _detach_arrow_cache(dataset.dataset)
        if detached is dataset.dataset:
            return dataset
        processed = copy(dataset)
        processed.dataset = detached
        return processed
    if isinstance(dataset, ConcatDataset):
        return ConcatDataset([_detach_arrow_cache(child) for child in dataset.datasets])
    if not isinstance(dataset, Dataset) or not dataset.cache_files:
        return dataset
    formatting = dataset.format
    in_memory = dataset.with_format("arrow").map(
        batched=True,
        keep_in_memory=True,
        load_from_cache_file=False,
        features=dataset.features,
        desc="Preparing async GRPO Arrow data",
    )
    return in_memory.with_format(
        type=formatting["type"],
        columns=formatting["columns"],
        output_all_columns=formatting["output_all_columns"],
        **formatting["format_kwargs"],
    )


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
