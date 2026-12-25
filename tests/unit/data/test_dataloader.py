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
from pathlib import Path

import numpy as np
import pytest
import ray.cloudpickle
import soundfile as sf
import torch
from datasets import Audio, Dataset, load_from_disk
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.data.dataloader import AsyncGRPODataloaderSpec, CyclingDataLoader
from nemo_rl.data.datasets.processed_dataset import AllTaskProcessedDataset
from nemo_rl.data.datasets.response_datasets import audiomcq, avqa, daily_omni
from nemo_rl.data.datasets.response_datasets.oai_format_dataset import PreservingDataset
from nemo_rl.data.datasets.utils import merge_datasets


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


@pytest.mark.parametrize("layout", ["raw", "processed", "mixed"])
def test_async_grpo_dataloader_spec_detaches_arrow_files(tmp_path, layout):
    data_path = tmp_path / "dataset"
    Dataset.from_dict({"idx": [0, 1, 2, 3]}).save_to_disk(data_path)
    dataset = load_from_disk(data_path).select([3, 1, 2])
    dataset = dataset.with_format("numpy", dtype="int32")
    processed_rows = []

    def process_row(row, *args):
        processed_rows.append(row["idx"])
        return row

    if layout == "mixed":
        dataset = merge_datasets([dataset, PreservingDataset([{"idx": np.int32(4)}])])
    if layout != "raw":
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
    raw_dataset = spec.dataset.dataset if layout != "raw" else spec.dataset
    if layout == "mixed":
        raw_dataset = raw_dataset.datasets[0]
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
    if layout == "mixed":
        assert next(batches)["idx"].tolist() == [2, 4]
    torch.testing.assert_close(next(batches)["idx"], expected)


def test_async_grpo_dataloader_spec_detaches_empty_cached_child(tmp_path):
    data_path = tmp_path / "dataset"
    Dataset.from_dict({"idx": [0, 1]}).save_to_disk(data_path)
    empty_child = load_from_disk(data_path).select([])
    cache_paths = [Path(entry["filename"]) for entry in empty_child.cache_files]
    assert len(empty_child) == 0
    assert cache_paths

    dataset = merge_datasets([empty_child, PreservingDataset([{"idx": 4}, {"idx": 5}])])
    dataloader = StatefulDataLoader(dataset, batch_size=2)
    spec = AsyncGRPODataloaderSpec.from_dataloader(
        dataloader, shuffle=False, checkpoint_path=None
    )
    payload = ray.cloudpickle.dumps(spec)
    for cache_path in cache_paths:
        cache_path.unlink()

    restored = ray.cloudpickle.loads(payload)
    assert next(iter(restored.build()))["idx"].tolist() == [4, 5]


@pytest.mark.parametrize("task", ["audiomcq", "avqa", "daily-omni"])
def test_async_grpo_dataloader_spec_detaches_preprocessor_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, task: str
) -> None:
    wav = tmp_path / "clip_audio.wav"
    samples = np.zeros(160, dtype=np.float32)
    sf.write(wav, samples, 16000)
    data_path = tmp_path / "arrow"
    if task == "audiomcq":
        (tmp_path / audiomcq.AUDIOMCQ_MANIFEST).touch()
        dataset = Dataset.from_list(
            [
                {
                    "audio_path": wav.name,
                    "question": "What do you hear?",
                    "choices": ["Silence"],
                    "answer": "Silence",
                }
            ]
        )
        monkeypatch.setattr(audiomcq, "_resolve_snapshot_root", lambda: str(tmp_path))
        monkeypatch.setattr(audiomcq, "load_dataset", lambda *args, **kwargs: cached)
        wrapper_cls = audiomcq.AudioMCQDataset
    elif task == "avqa":
        dataset = Dataset.from_list(
            [
                {
                    "audio": {"path": None, "bytes": wav.read_bytes()},
                    "question": "What can you hear in the video?\nChoices:\nA. Silence",
                    "answer": "A. Silence",
                }
            ]
        ).cast_column("audio", Audio(decode=False))
        monkeypatch.setattr(avqa, "load_dataset", lambda *args, **kwargs: cached)
        wrapper_cls = avqa.AVQADataset
    else:
        (tmp_path / "qa.json").touch()
        video_dir = tmp_path / "Videos" / "clip"
        video_dir.mkdir(parents=True)
        wav.rename(video_dir / wav.name)
        dataset = Dataset.from_list(
            [
                {
                    "video_id": "clip",
                    "Question": "What do you hear?",
                    "Choice": ["A. Silence"],
                    "Answer": "A",
                }
            ]
        )
        monkeypatch.setattr(
            daily_omni, "get_huggingface_cache_path", lambda _: str(tmp_path)
        )
        monkeypatch.setattr(daily_omni, "load_dataset_from_path", lambda _: cached)
        monkeypatch.setattr(
            daily_omni, "load_audio_from_file", lambda path: sf.read(path)[0]
        )
        wrapper_cls = daily_omni.DailyOmniDataset

    dataset.save_to_disk(data_path)
    cached = load_from_disk(data_path)
    wrapper = wrapper_cls()
    assert wrapper.dataset.cache_files
    expected = wrapper.format_data(wrapper.dataset[0])

    def process_row(row, *args):
        return row

    processed = AllTaskProcessedDataset(
        wrapper.dataset,
        tokenizer=None,
        default_task_data_spec=None,
        task_data_processors=process_row,
        task_data_preprocessors={task: wrapper.preprocessor},
    )
    source = StatefulDataLoader(processed, batch_size=1, collate_fn=list)
    spec = AsyncGRPODataloaderSpec.from_dataloader(
        source, shuffle=False, checkpoint_path=None
    )
    payload = ray.cloudpickle.dumps(spec)
    for entry in data_path.glob("*.arrow"):
        entry.unlink()

    [row] = next(iter(ray.cloudpickle.loads(payload).build()))
    assert row["task_name"] == expected["task_name"] == task
    actual_message, actual_answer = row["messages"]
    expected_message, expected_answer = expected["messages"]
    assert actual_answer == expected_answer
    assert actual_message["role"] == expected_message["role"] == "user"
    for actual, expected_item in zip(
        actual_message["content"], expected_message["content"], strict=True
    ):
        if actual["type"] == "audio":
            np.testing.assert_array_equal(actual["audio"], expected_item["audio"])
        else:
            assert actual == expected_item


def test_async_grpo_dataloader_spec_preserves_initial_shuffle():
    source = StatefulDataLoader(list(range(16)), batch_size=2, shuffle=True)
    spec = AsyncGRPODataloaderSpec.from_dataloader(
        source, shuffle=True, checkpoint_path=None
    )
    restored = ray.cloudpickle.loads(ray.cloudpickle.dumps(spec)).build()

    torch.testing.assert_close(list(restored), list(source))
    torch.testing.assert_close(list(restored), list(source))
