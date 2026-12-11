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
import runpy
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from examples.nemo_gym import prepare_osworld_context_compaction_data as prepare
from examples.nemo_gym.prepare_osworld_stable_cc_split import (
    is_stable_eval_task,
    is_stable_train_task,
)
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
        ("train-5x.jsonl", "cc_molt_b8k8_checkpoint", 5),
        ("eval-361.jsonl", "inference_v1_parity", 1),
    ],
)
def test_documented_preparation_preserves_recipe_output_budget(
    tmp_path, output_name, recipe, repeats
):
    root = Path(__file__).resolve().parents[2]
    examples = root / "examples/nemo_gym"
    readme = (examples / "osworld_v2/README.md").read_text()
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
        examples / f"grpo_nemotron_omni_30ba3b_osworld_v2_{recipe}.yaml"
    )
    rows = [
        json.loads(line) for line in (tmp_path / output_name).read_text().splitlines()
    ]
    assert len(rows) == repeats
    assert {row["responses_create_params"]["max_output_tokens"] for row in rows} == {
        config.policy.generation.max_new_tokens
    }


def test_group_rollout_indices_key_matches_pinned_gym():
    from nemo_rl.experience.interfaces import NEMO_GYM_GROUP_ROLLOUT_INDICES_KEY

    assert NEMO_GYM_GROUP_ROLLOUT_INDICES_KEY == "_ng_group_rollout_indices"

    # When the pinned Gym submodule includes the fork-group owner (Gym #6458),
    # verify our driver constant still matches it.
    gym_root = Path(__file__).resolve().parents[2] / "3rdparty/Gym-workspace/Gym"
    owner = gym_root / "responses_api_agents/osworld_agent/fork_groups.py"
    if owner.is_file():
        gym_key = runpy.run_path(str(owner))["GROUP_ROLLOUT_INDICES_KEY"]
        assert NEMO_GYM_GROUP_ROLLOUT_INDICES_KEY == gym_key

    row = _row()
    row[NEMO_GYM_GROUP_ROLLOUT_INDICES_KEY] = [0, 1]
    [prepared] = prepare.prepare_osworld_rows(
        [row],
        num_repeats=1,
        agent_name="osworld_nano_omni_agent",
        max_output_tokens=2048,
        temperature=1.0,
        top_p=1.0,
    )
    assert NEMO_GYM_GROUP_ROLLOUT_INDICES_KEY not in prepared


def test_prepare_rows_adds_v2_routing_and_keeps_only_stable_provenance():
    source = _row("task-7", proxy=False, possibility_of_env_change="low")
    source.update(
        {
            "_ng_rollout_id": "stale-runtime-owner",
            "_ng_group_id": "stale-runtime-group",
            "_ng_group_rollout_indices": [0],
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


@pytest.mark.parametrize(
    ("metadata", "stable_train", "stable_eval"),
    [
        (
            {"proxy": False, "possibility_of_env_change": "low"},
            True,
            True,
        ),
        (
            {"proxy": True, "possibility_of_env_change": "low"},
            False,
            True,
        ),
        (
            {"proxy": False, "possibility_of_env_change": "high"},
            False,
            False,
        ),
    ],
)
def test_stable_split_filters(metadata, stable_train, stable_eval):
    row = _row(**metadata)

    assert is_stable_train_task(row) is stable_train
    assert is_stable_eval_task(row) is stable_eval
