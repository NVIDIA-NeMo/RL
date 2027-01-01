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

# Single-controller e2e for the training-data dump's curr_logprobs and
# seq_logprob_error: the policy workers write each row's training-forward
# outputs back during training, and
# after the optimizer step the dump adds them to the rows the advantage stage
# wrote before it.
# One update per batch keeps the training forward at the weights the
# prev_logprobs pass used, so a row joined to the wrong sample shows up as a
# large prev/curr difference.

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd)

set -eou pipefail

export EXP_NAME=${EXP_NAME:-$(basename $0 .sh)}
LOG_DIR=$SCRIPT_DIR/$EXP_NAME/logs

# The eight rows in each step cross a dispatch boundary in both passes.
bash "$SCRIPT_DIR/grpo_dp_single_controller.sh" \
    ++policy.train_max_physical_rows_per_dispatch=4 \
    ++policy.logprob_max_physical_rows_per_dispatch=4 \
    ++async_rl.log_full_train_data=true \
    ++async_rl.debug_writer.target=json \
    "$@"

if [[ "${RUN_CONVERGENCE_CHECKS:-1}" == "1" ]]; then
    # Extrema alone also pass if a step never reports its dispatch count.
    step_check='set(data["train/policy_train_dispatches"]) == {"1", "2"}'
    if [[ "$*" == *grpo.max_num_steps=* ]]; then
        step_check='set(data["train/policy_train_dispatches"]) == set(data["train/loss"])'
    fi
    uv run "$SCRIPT_DIR/../check_metrics.py" "$SCRIPT_DIR/$EXP_NAME/metrics.json" \
        "$step_check" \
        'min(data["train/policy_train_dispatches"]) == 2' \
        'max(data["train/policy_train_dispatches"]) == 2'
fi

uv run python - "$LOG_DIR" <<'EOF'
import glob
import json
import math
import sys

dumps = sorted(glob.glob(f"{sys.argv[1]}/**/train_data_step*.jsonl", recursive=True))
assert dumps, f"no training dump under {sys.argv[1]}"
for path in dumps:
    rows = [json.loads(line) for line in open(path)]
    max_abs, total, tokens, errors = 0.0, 0.0, 0, 0
    for row in rows:
        prev = row["prev_logprobs"][0]
        curr = row["curr_logprobs"][0]
        gen = row["generation_logprobs"][0]
        mask = row["token_loss_mask"][0]
        assert len(curr) == len(prev), (path, row["sample_id"])
        for p, c, m in zip(prev, curr, mask):
            if m:
                diff = abs(p - c)
                max_abs, total, tokens = max(max_abs, diff), total + diff, tokens + 1
        error = row["seq_logprob_error"]
        error = error[0] if isinstance(error, list) else error
        if error is not None:
            terms = [math.exp(abs(g - c)) for g, c, m in zip(gen, curr, mask) if m]
            assert terms, (path, row["sample_id"])
            expected = sum(terms) / len(terms)
            assert abs(error - expected) <= 1e-3 * expected, (path, row["sample_id"], error, expected)
            errors += 1
    assert tokens, f"{path} has no loss tokens"
    assert errors, f"{path} has no seq_logprob_error values"
    print(f"{path}: rows={len(rows)} tokens={tokens} seq_errors={errors} prev_vs_curr max_abs={max_abs:.3g} mean_abs={total / tokens:.3g}")
    assert max_abs < 0.05 and total / tokens < 1e-3, path
EOF
