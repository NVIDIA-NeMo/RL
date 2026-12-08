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

import pytest
import ray.cloudpickle
import torch
from datasets import Dataset, load_from_disk
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.data.dataloader import AsyncGRPODataloaderSpec, CyclingDataLoader
from nemo_rl.data.datasets.processed_dataset import AllTaskProcessedDataset


class _EpochListLoader:
    def __init__(self, sizes: list[int]) -> None:
        self.sizes = list(sizes)
        self.iter_count = 0

    def __iter__(self) -> Iterator[int]:
        size = self.sizes[min(self.iter_count, len(self.sizes) - 1)]
        self.iter_count += 1
        return iter(range(size))

    def state_dict(self) -> dict[str, int]:
        return {"iter_count": self.iter_count}


def test_cycling_dataloader_cycles_after_resume_boundary():
    dataloader = _EpochListLoader([0, 3])
    iterator = iter(CyclingDataLoader(dataloader))

    assert [next(iterator) for _ in range(3)] == [0, 1, 2]
    assert dataloader.iter_count == 2


def test_cycling_dataloader_cycles_multiple_epochs():
    dataloader = _EpochListLoader([2])
    iterator = iter(CyclingDataLoader(dataloader))

    assert [next(iterator) for _ in range(5)] == [0, 1, 0, 1, 0]
    assert dataloader.iter_count == 3


def test_cycling_dataloader_rejects_empty_dataset():
    dataloader = _EpochListLoader([0])

    with pytest.raises(RuntimeError, match="two consecutive epochs"):
        next(iter(CyclingDataLoader(dataloader)))
    assert dataloader.iter_count == 2


def test_cycling_dataloader_delegates_checkpoint_state():
    dataloader = _EpochListLoader([1])

    assert CyclingDataLoader(dataloader).state_dict() == {"iter_count": 0}


@pytest.mark.parametrize("processed", [False, True])
def test_async_grpo_dataloader_spec_detaches_arrow_files(tmp_path, processed):
    data_path = tmp_path / "dataset"
    Dataset.from_dict({"idx": [0, 1, 2, 3]}).save_to_disk(data_path)
    dataset = load_from_disk(data_path).select([3, 1, 2])
    dataset = dataset.with_format("numpy", dtype="int32")
    processed_rows = []

    def process_row(row, *args):
        processed_rows.append(row["idx"])
        return row

    if processed:
        dataset = AllTaskProcessedDataset(
            dataset,
            tokenizer=None,
            default_task_data_spec=None,
            task_data_processors=process_row,
        )
    dataloader = StatefulDataLoader(dataset, batch_size=2, drop_last=True)
    spec = AsyncGRPODataloaderSpec.from_dataloader(
        dataloader, shuffle=False, checkpoint_path=None
    )
    raw_dataset = spec.dataset.dataset if processed else spec.dataset
    assert raw_dataset.cache_files == []
    assert processed_rows == []
    live_payload = ray.cloudpickle.dumps(CyclingDataLoader(dataloader))
    spec_payload = ray.cloudpickle.dumps(spec)
    expected = next(iter(dataloader))["idx"]
    assert expected.tolist() == [3, 1]

    for entry in data_path.glob("*.arrow"):
        entry.unlink()

    with pytest.raises(FileNotFoundError):
        ray.cloudpickle.loads(live_payload)
    actor_loader = CyclingDataLoader(ray.cloudpickle.loads(spec_payload).build())
    batches = iter(actor_loader)
    torch.testing.assert_close(next(batches)["idx"], expected)
    torch.testing.assert_close(next(batches)["idx"], expected)


def test_async_grpo_dataloader_spec_preserves_initial_shuffle():
    source = StatefulDataLoader(list(range(16)), batch_size=2, shuffle=True)
    spec = AsyncGRPODataloaderSpec.from_dataloader(
        source, shuffle=True, checkpoint_path=None
    )
    restored = ray.cloudpickle.loads(ray.cloudpickle.dumps(spec)).build()

    torch.testing.assert_close(list(restored), list(source))
    torch.testing.assert_close(list(restored), list(source))
