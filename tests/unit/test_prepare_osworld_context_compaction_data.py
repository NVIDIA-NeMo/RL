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

import copy
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from examples.nemo_gym import prepare_osworld_context_compaction_data as prepare
from nemo_rl.utils.config import load_config
from tests.unit.osworld_gym_contract import load_legacy_identity_contract


def _row(task_id: str = "task-1", **metadata):
    return {
        "responses_create_params": {
            "input": [{"role": "user", "content": "Complete the desktop task."}],
        },
        "verifier_metadata": {
            "id": task_id,
            "instruction": "Complete the desktop task.",
            **metadata,
        },
    }


@pytest.mark.parametrize(
    ("output_name", "recipe", "repeats"),
    [
        ("train-5x.jsonl", "checkpoint", 5),
        ("eval-361.jsonl", "eval_sft", 1),
    ],
)
def test_documented_preparation_preserves_recipe_output_budget(
    tmp_path, output_name, recipe, repeats
):
    root = Path(__file__).resolve().parents[2]
    examples = root / "examples/nemo_gym"
    readme = (examples / "osworld_v1/README.md").read_text()
    logical_lines = readme.replace("\\\n", "")
    commands = re.findall(
        r"^python examples/nemo_gym/prepare_osworld_context_compaction_data\.py .*$",
        logical_lines,
        flags=re.MULTILINE,
    )
    [command] = [line for line in commands if f"/{output_name}" in line]
    _, *args = shlex.split(command)
    args = [
        str(tmp_path / Path(arg).name)
        if arg.startswith("/shared/data/osworld/")
        else arg
        for arg in args
    ]
    (tmp_path / "test_nogdrive.jsonl").write_text(json.dumps(_row()) + "\n")
    subprocess.run([sys.executable, *args], cwd=root, check=True, timeout=30)

    config = load_config(
        examples / f"osworld_nano_omni_30ba3b_opensandbox_{recipe}.yaml"
    )
    rows = [
        json.loads(line) for line in (tmp_path / output_name).read_text().splitlines()
    ]
    assert len(rows) == repeats
    assert {row["responses_create_params"]["max_output_tokens"] for row in rows} == {
        config.policy.generation.max_new_tokens
    }


def test_prepare_rows_adds_single_controller_routing_and_keeps_only_stable_provenance():
    source = _row("task-7", proxy=False, possibility_of_env_change="low")
    source.update(
        {
            "_ng_rollout_id": "stale-runtime-owner",
            "_ng_group_id": "stale-runtime-group",
            "trajectory_identity": {"rollout_id": "stale-generic-rollout"},
            "context_compaction_contract_version": 2,
            "context_compaction_rollout_id": "stale-legacy-rollout",
            "context_compaction_group_id": "stale-legacy-group",
            "context_compaction_task_id": "task-7",
            "context_compaction_rollout_index": 0,
            "context_compaction_attempt_index": 0,
        }
    )
    original = copy.deepcopy(source)

    rows = prepare.prepare_osworld_rows(
        [source],
        num_repeats=2,
        agent_name="osworld_nano_omni_agent",
        max_output_tokens=2048,
        temperature=0.6,
        top_p=0.95,
    )

    assert source == original
    assert len(rows) == 2
    for repeat_index, row in enumerate(rows):
        assert row["osworld_dataset_provenance"] == {
            "task_id": "task-7",
            "repeat_index": repeat_index,
        }
        assert row["verifier_metadata"] == {
            "task_id": "task-7",
            "osworld_task": original["verifier_metadata"],
        }
        assert row["agent_ref"] == {
            "type": "responses_api_agents",
            "name": "osworld_nano_omni_agent",
        }
        assert row["responses_create_params"] == {
            "input": [
                {"role": "user", "content": "Complete the desktop task."},
            ],
            "max_output_tokens": 2048,
            "temperature": 0.6,
            "top_p": 0.95,
        }
        assert not any(key.startswith("_ng_") for key in row)
        assert not any(key.startswith("context_compaction_") for key in row)
        assert "trajectory_identity" not in row


@pytest.mark.nemo_gym
def test_preparation_strips_runtime_coordinates_from_both_owners():
    from nemo_gym.config import global_config as gym

    from nemo_rl.experience import interfaces as rl

    assert rl.NEMO_GYM_TASK_INDEX_KEY == gym.TASK_INDEX_KEY_NAME
    assert rl.NEMO_GYM_ROLLOUT_INDEX_KEY == gym.ROLLOUT_INDEX_KEY_NAME
    keys = {
        rl.NEMO_GYM_GROUP_ID_KEY,
        rl.NEMO_GYM_GROUP_ATTEMPT_KEY,
        gym.TASK_INDEX_KEY_NAME,
        gym.ROLLOUT_INDEX_KEY_NAME,
        gym.ATTEMPT_INDEX_KEY_NAME,
        gym.ROLLOUT_ID_KEY_NAME,
        gym.ENVIRONMENT_SERVER_STAMP_KEY_NAME,
        gym.MODEL_SAMPLING_KEY_NAME,
        gym.SKIP_TOKEN_CAPTURE_KEY_NAME,
    }
    rows = prepare.prepare_osworld_rows(
        [_row() | dict.fromkeys(keys, 7)],
        num_repeats=2,
        agent_name="osworld_nano_omni_agent",
        max_output_tokens=2048,
        temperature=0.6,
        top_p=1.0,
    )
    assert len(rows) == 2
    assert all(keys.isdisjoint(row) for row in rows)


def test_prepared_eval_rows_use_gym_derived_trajectory_identity() -> None:
    task_id = "task-1"
    resolve_identity, legacy_identity = load_legacy_identity_contract(task_id)
    assert legacy_identity.keys() <= prepare._LEGACY_TRACE_FIELDS

    [row] = prepare.prepare_osworld_rows(
        [_row(task_id) | legacy_identity],
        num_repeats=1,
        agent_name="osworld_nano_omni_agent",
        max_output_tokens=2048,
        temperature=0.6,
        top_p=0.95,
    )

    assert legacy_identity.keys().isdisjoint(row)
    identity = resolve_identity(
        request_extra=row,
        verifier_metadata=row["verifier_metadata"],
        model_name="policy",
    )
    assert identity["identity_source"] == "derived"
    assert identity["task_id"] == task_id


def test_prepare_rows_preserves_canonical_gym_metadata():
    source = _row("task-8")
    task = source["verifier_metadata"]
    source["verifier_metadata"] = {
        "task_id": "task-8",
        "domain": "writer",
        "osworld_task": task,
    }

    [prepared] = prepare.prepare_osworld_rows(
        [source],
        num_repeats=1,
        agent_name="osworld_nano_omni_agent",
        max_output_tokens=2048,
        temperature=0.6,
        top_p=0.95,
    )

    assert prepare.task_id(prepared) == "task-8"
    assert prepared["verifier_metadata"] == source["verifier_metadata"]


@pytest.mark.parametrize(
    ("wrapped", "field", "value"),
    [
        (False, "task_id", "different"),
        (True, "task_id", "different"),
        (True, "task_id", "   "),
        (True, "task_id", 7),
        (True, "id", "different"),
    ],
)
def test_read_jsonl_rejects_conflicting_task_ids(
    tmp_path: Path, wrapped: bool, field: str, value: object
) -> None:
    row = _row("task-8")
    if wrapped:
        row["verifier_metadata"]["osworld_task"] = {"id": "task-8"}
    row["verifier_metadata"][field] = value
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(
        ValueError, match=rf"tasks\.jsonl:1: .*verifier_metadata\.{field}="
    ):
        prepare.read_jsonl(path)


def test_read_jsonl_rejects_blank_task_id(tmp_path: Path) -> None:
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(_row("  ")) + "\n")
    with pytest.raises(
        ValueError, match=r"tasks\.jsonl:1: .*non-empty OSWorld task id"
    ):
        prepare.read_jsonl(path)


@pytest.mark.parametrize("invalid_task", [None, "task-8", []])
def test_explicit_invalid_task_does_not_fall_back_to_outer_id(
    tmp_path: Path, invalid_task: object
) -> None:
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(_row("task-8", osworld_task=invalid_task)) + "\n")
    with pytest.raises(
        ValueError, match=r"invalid\.jsonl:1: .*osworld_task is not an object"
    ):
        prepare.read_jsonl(path)


def test_read_jsonl_filters_in_source_order_and_rejects_missing_ids(tmp_path):
    input_path = tmp_path / "osworld.jsonl"
    input_path.write_text(
        "\n".join(json.dumps(_row(task_id)) for task_id in ("a", "b", "c")) + "\n",
        encoding="utf-8",
    )

    assert [
        prepare.task_id(row)
        for row in prepare.read_jsonl(
            input_path,
            selected_task_ids=["c", "a"],
        )
    ] == ["a", "c"]

    with pytest.raises(ValueError, match="Requested task IDs were not found: missing"):
        prepare.read_jsonl(input_path, selected_task_ids=["missing"])


def test_read_jsonl_rejects_duplicate_task_ids(tmp_path):
    input_path = tmp_path / "duplicates.jsonl"
    input_path.write_text(
        json.dumps(_row("same")) + "\n" + json.dumps(_row("same")) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate task ID same"):
        prepare.read_jsonl(input_path)
