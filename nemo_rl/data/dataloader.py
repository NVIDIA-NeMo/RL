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

import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from hydra.utils import get_method
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.data import DataConfig
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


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
        data_config: DataConfig,
        dataloaders: dict[str, StatefulDataLoader],
        *,
        defer_iterator_creation: bool = False,
    ):
        self.expected_num_prompts = expected_num_prompts
        self.data_config = data_config
        self.dataloaders = dataloaders

        # The SingleController sends the wrapper to a Ray actor before iteration.
        self.data_iterators = (
            None if defer_iterator_creation else self._make_data_iterators()
        )

        # custom dataloader function to decide how to sample the data from the dataloaders
        self.custom_dataloader_func = self._load_custom_dataloader_func()
        # records to pass additional information to the custom dataloader function
        self.records = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # A worker may not have the driver's callback module on its import path.
        del state["custom_dataloader_func"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.custom_dataloader_func = self._load_custom_dataloader_func()

    def _load_custom_dataloader_func(self) -> Callable[..., Any]:
        project_root = str(Path(__file__).absolute().parents[2])
        if not sys.path or sys.path[0] != project_root:
            sys.path[:] = [
                project_root,
                *(path for path in sys.path if path != project_root),
            ]

        return get_method(self.data_config["custom_dataloader"])

    def _make_data_iterators(self) -> dict[str, Iterator]:
        return {task: iter(dataloader) for task, dataloader in self.dataloaders.items()}

    def __iter__(self):
        return self

    def __next__(self):
        if self.data_iterators is None:
            self.data_iterators = self._make_data_iterators()
        try:
            result, self.data_iterators = self.custom_dataloader_func(
                self.data_iterators, self.dataloaders, **self.records
            )
        except StopIteration as exc:
            raise RuntimeError(
                "custom_dataloader raised StopIteration; reset exhausted source "
                "iterators inside the callback."
            ) from exc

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
