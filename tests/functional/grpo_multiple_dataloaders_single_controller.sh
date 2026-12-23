#!/bin/bash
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

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
EXP_NAME=grpo_multiple_dataloaders_single_controller
EXP_DIR=$SCRIPT_DIR/$EXP_NAME
INPUT_DIR=tests/functional/$EXP_NAME/inputs

cd "$PROJECT_ROOT"
rm -rf -- "$EXP_DIR"
mkdir -p "$INPUT_DIR"

# Both sources have distinct prompts at the same sample indices; the extra
# rows leave room for prefetch without cycling either loader.
cat > "$INPUT_DIR/addition.jsonl" <<'EOF'
{"input":"What is 11 plus 12?", "output":"23"}
{"input":"What is 13 plus 15?", "output":"28"}
{"input":"What is 14 plus 20?", "output":"34"}
{"input":"What is 18 plus 19?", "output":"37"}
{"input":"What is 21 plus 22?", "output":"43"}
{"input":"What is 23 plus 24?", "output":"47"}
EOF
cat > "$INPUT_DIR/multiplication.jsonl" <<'EOF'
{"input":"What is 3 times 4?", "output":"12"}
{"input":"What is 5 times 6?", "output":"30"}
{"input":"What is 7 times 8?", "output":"56"}
{"input":"What is 9 times 10?", "output":"90"}
{"input":"What is 11 times 12?", "output":"132"}
{"input":"What is 13 times 14?", "output":"182"}
EOF

# Disable retention so post-run checks can read the step-1 timeout checkpoint too.
run_phase() {
    local phase=$1
    local checkpoint_dir=$2
    shift 2
    EXP_NAME="$EXP_NAME/$phase" RUN_CONVERGENCE_CHECKS=0 \
        bash "$SCRIPT_DIR/grpo_dp_single_controller.sh" \
        '~data.train' \
        "+data.train=[{dataset_name:ResponseDataset,data_path:$INPUT_DIR/addition.jsonl},{dataset_name:ResponseDataset,data_path:$INPUT_DIR/multiplication.jsonl}]" \
        data.shuffle=false data.num_workers=0 data.use_multiple_dataloader=true \
        ++data.num_prompts_per_dataloader=1 \
        ++data.custom_dataloader=examples.custom_dataloader.custom_dataloader.example_custom_dataloader \
        grpo.max_num_epochs=null grpo.use_dynamic_sampling=false \
        policy.generation.max_new_tokens=128 \
        ++policy.megatron_cfg.scheduler.override_opt_param_scheduler=true \
        rollout_checkpointing.trace=true \
        checkpointing.save.enabled=true checkpointing.save.save_period=2 \
        checkpointing.save.keep_top_k=null \
        checkpointing.save.save_data_plane=true checkpointing.load.load_replay_buffer=true \
        "checkpointing.checkpoint_dir=$checkpoint_dir" "$@"
    uv run --no-sync tests/json_dump_tb_logs.py "$EXP_DIR/$phase/logs" \
        --output_path "$EXP_DIR/$phase/metrics.json"
}

BASELINE_CKPTS=$EXP_DIR/baseline_ckpts
RESUME_CKPTS=$EXP_DIR/resume_ckpts
run_phase baseline "$BASELINE_CKPTS"
# Keep the same two-step LR schedule; the timeout saves and exits at step 1.
run_phase stopped "$RESUME_CKPTS" checkpointing.save.checkpoint_must_save_by=0:0:0:1
test -f "$RESUME_CKPTS/step_1/replay_buffer_metadata.pt"
test -f "$RESUME_CKPTS/step_1/rollout_recovery.pt"
test ! -e "$RESUME_CKPTS/step_2"
run_phase resumed "$RESUME_CKPTS"
grep -qF "Native TQ checkpoint restored and validated" "$EXP_DIR/resumed/run.log"
grep -qF "Native TQ replay inventory validated" "$EXP_DIR/resumed/run.log"

uv run --no-sync python - "$EXP_DIR" <<'PY'
import json
import math
import sys
from pathlib import Path

import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from nemo_rl.algorithms.rollout_checkpointing.trace import read_events

root = Path(sys.argv[1])
tasks = {"inputs-addition", "inputs-multiplication"}
events = {}
learning_rates = {}
for phase, steps in (("baseline", [1, 2]), ("stopped", [1]), ("resumed", [2])):
    metrics = json.loads((root / phase / "metrics.json").read_text())
    for name in ("lr", "loss", "grad_norm", "skipped_step"):
        values = metrics[f"train/{name}"]
        assert set(values) == {str(step) for step in steps}, (phase, name, values)
        assert all(map(math.isfinite, values.values())), (phase, name, values)
    assert not any(metrics["train/skipped_step"].values()), phase
    learning_rates[phase] = metrics["train/lr"]
    (trace,) = (root / phase / "logs").rglob("rollout_trace.jsonl")
    events[phase] = list(read_events(trace))
    trained_steps = [
        event["step"] for event in events[phase] if event["event"] == "step_trained"
    ]
    assert trained_steps == steps, (phase, trained_steps)

for phase, step in (("stopped", "1"), ("resumed", "2")):
    assert math.isclose(
        learning_rates[phase][step], learning_rates["baseline"][step]
    ), learning_rates
assert learning_rates["resumed"]["2"] > learning_rates["stopped"]["1"], learning_rates

(restore,) = (
    event for event in events["resumed"] if event["event"] == "restore_started"
)
assert Path(restore["path"]) == root / "resume_ckpts" / "step_1", restore

# A resumed step can train groups that were reserved by the previous process.
for trace_events in (events["baseline"], events["stopped"] + events["resumed"]):
    prompts = {
        event["group_id"]: (event["task_name"], int(event["prompt_id"]))
        for event in trace_events
        if event["event"] == "group_reserved"
    }
    for event in trace_events:
        if event["event"] == "step_trained":
            trained = [prompts[group] for group in event["group_ids"]]
            expected = {(task, event["step"] - 1) for task in tasks}
            assert sorted(trained) == sorted(expected), (event, trained)

checkpoints = (
    ("baseline", "baseline_ckpts", 2),
    ("stopped", "resume_ckpts", 1),
    ("resumed", "resume_ckpts", 2),
)
start = 0
for phase, checkpoint, step in checkpoints:
    directory = root / checkpoint / f"step_{step}"
    cursor_files = {path.name for path in directory.glob("train_dataloader*.pt")}
    expected_files = {f"train_dataloader_{task}.pt" for task in tasks}
    assert cursor_files == expected_files, (directory, cursor_files)
    positions = set()
    for task in sorted(tasks):
        reserved = [
            int(event["prompt_id"])
            for event in events[phase]
            if event["event"] == "group_reserved" and event["task_name"] == task
        ]
        reservation_end = start + len(reserved)
        assert reserved == list(range(start, reservation_end)), (phase, task, reserved)
        # Read the next index via StatefulDataLoader rather than its private state keys.
        loader = StatefulDataLoader(range(6), batch_size=1, drop_last=True)
        state = torch.load(directory / f"train_dataloader_{task}.pt", weights_only=True)
        loader.load_state_dict(state)
        position = next(iter(loader)).item()
        # Reservations can continue after the asynchronous checkpoint cut.
        assert max(step, start) <= position <= reservation_end, (phase, task, position)
        positions.add(position)
    (position,) = positions
    print(f"{checkpoint}/step_{step}: both source cursors at index {position}")
    if phase == "stopped":
        start = position

print("SingleController two-source checkpoint resume passed (2 steps vs. 1+1).")
PY
