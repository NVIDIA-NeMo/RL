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

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from textwrap import dedent

import pytest
from ray import cloudpickle
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.data.dataloader import MultipleDataloaderWrapper


@pytest.fixture(scope="function")
def dataloaders() -> dict[str, StatefulDataLoader]:
    dataset1 = [
        {"message_log": [{"role": "user", "content": str(x)}]} for x in range(2)
    ]
    dataset2 = [
        {"message_log": [{"role": "user", "content": str(x)}]} for x in range(2, 6)
    ]

    def collate_fn(data_batch: list[dict]) -> dict:
        return {
            "message_log": [datum["message_log"] for datum in data_batch],
        }

    dataloaders = {
        "dataloader1": StatefulDataLoader(
            dataset=dataset1, batch_size=2, shuffle=False, collate_fn=collate_fn
        ),
        "dataloader2": StatefulDataLoader(
            dataset=dataset2, batch_size=2, shuffle=False, collate_fn=collate_fn
        ),
    }

    yield dataloaders


def test_multiple_dataloader(dataloaders):
    wrapped_dataloader = MultipleDataloaderWrapper(
        expected_num_prompts=4,
        data_config={
            "custom_dataloader": "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
        },
        dataloaders=dataloaders,
    )

    iter_count = 0
    for data in wrapped_dataloader:
        content = sorted([message[0]["content"] for message in data["message_log"]])

        if iter_count == 0:
            assert content == ["0", "1", "2", "3"]
        elif iter_count == 1:
            assert content == ["0", "1", "4", "5"]

        iter_count += 1
        if iter_count == 2:
            break


def test_multiple_dataloader_unpickles_outside_repository(
    dataloaders: dict[str, StatefulDataLoader], tmp_path: Path
) -> None:
    wrapped = MultipleDataloaderWrapper(
        expected_num_prompts=2,
        data_config={
            "custom_dataloader": "examples.custom_dataloader.custom_dataloader.example_custom_dataloader_with_chosen_task"
        },
        dataloaders=dataloaders,
        defer_iterator_creation=True,
    )
    wrapped.set_records({"chosen_task": ["dataloader2"], "expected_num_prompts": 2})
    project_root = Path(__file__).absolute().parents[3]
    worker = dedent("""\
        import sys

        from ray import cloudpickle

        project_root = sys.argv[1]
        # Expose the checkout's package without making the examples importable.
        sys.path.insert(0, project_root)
        import nemo_rl.data.dataloader
        sys.path[:] = [entry for entry in sys.path if entry != project_root]
        assert not any(name == "examples" or name.startswith("examples.") for name in sys.modules)

        payload = sys.stdin.buffer.read()
        wrapped = cloudpickle.loads(payload)
        assert wrapped.data_iterators is None
        assert cloudpickle.loads(payload).data_iterators is None
        assert sys.path.count(project_root) == 1
        assert [message[0]["content"] for message in next(wrapped)["message_log"]] == ["2", "3"]
        """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", worker, str(project_root)],
        cwd=tmp_path,
        input=cloudpickle.dumps(wrapped),
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode()


def test_custom_callback_must_handle_source_exhaustion(
    dataloaders: dict[str, StatefulDataLoader], monkeypatch: pytest.MonkeyPatch
) -> None:
    def take_from_first_source(
        data_iterators: dict[str, Iterator],
        _dataloaders: dict[str, StatefulDataLoader],
    ) -> tuple[dict, dict[str, Iterator]]:
        return next(data_iterators["dataloader1"]), data_iterators

    wrapped = MultipleDataloaderWrapper(
        expected_num_prompts=2,
        data_config={
            "custom_dataloader": "examples.custom_dataloader.custom_dataloader.example_custom_dataloader"
        },
        dataloaders=dataloaders,
        defer_iterator_creation=True,
    )
    monkeypatch.setattr(wrapped, "custom_dataloader_func", take_from_first_source)
    assert len(next(wrapped)["message_log"]) == 2
    with pytest.raises(RuntimeError, match="custom_dataloader raised StopIteration"):
        next(wrapped)


def test_multiple_dataloader_with_records(dataloaders):
    wrapped_dataloader = MultipleDataloaderWrapper(
        expected_num_prompts=4,
        data_config={
            "custom_dataloader": "examples.custom_dataloader.custom_dataloader.example_custom_dataloader_with_chosen_task"
        },
        dataloaders=dataloaders,
    )
    # set the records to sample data from all dataloaders
    wrapped_dataloader.set_records(
        {
            "chosen_task": ["dataloader1", "dataloader2"],
            "expected_num_prompts": wrapped_dataloader.expected_num_prompts,
        }
    )

    iter_count = 0
    for data in wrapped_dataloader:
        content = sorted([message[0]["content"] for message in data["message_log"]])

        if iter_count == 0:
            assert content == ["0", "1", "2", "3"]
            # set the records to sample data from dataloader1
            wrapped_dataloader.set_records(
                {
                    "chosen_task": ["dataloader1"],
                    "expected_num_prompts": wrapped_dataloader.expected_num_prompts,
                }
            )
        elif iter_count == 1:
            assert content == ["0", "0", "1", "1"]
            # set the records to sample data from dataloader2
            wrapped_dataloader.set_records(
                {
                    "chosen_task": ["dataloader2"],
                    "expected_num_prompts": wrapped_dataloader.expected_num_prompts,
                }
            )
        elif iter_count == 2:
            assert content == ["2", "3", "4", "5"]

        iter_count += 1
        if iter_count == 3:
            break
