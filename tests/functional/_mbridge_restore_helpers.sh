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

# Helpers shared by grpo_megatron_mbridge_restore*.sh. Source after setting
# SCRIPT_DIR and PROJECT_ROOT.

# Verify that both restored GRPO models (policy and reference) completed
# loading from expected_path and that no model loaded any other checkpoint.
assert_policy_and_ref_loaded_checkpoint() {
    local phase_log=$1
    local fmt=$2
    local expected_path=$3

    local unexpected_loads
    unexpected_loads=$(grep -F "successfully loaded checkpoint from " "$phase_log" \
        | grep -vF "successfully loaded checkpoint from ${expected_path} " || true)
    if [[ -n "$unexpected_loads" ]]; then
        echo "[ERROR] ${fmt}: unexpected checkpoint load in ${phase_log}:"
        echo "$unexpected_loads"
        exit 1
    fi

    local load_count
    load_count=$(grep -cF "successfully loaded checkpoint from ${expected_path} " "$phase_log" || true)
    if (( load_count != 2 )); then
        echo "[ERROR] ${fmt}: expected 2 completed loads (policy and reference) from ${expected_path}, got ${load_count} in ${phase_log}."
        exit 1
    fi
    echo "[INFO] ${fmt}: policy and reference loaded ${expected_path}"
}

# Import hf_model into builder_ckpt_root via Megatron-Bridge's ModelBuilder
# path and verify run_config.yaml carries a _builder_ entry.
import_mbridge_builder_checkpoint() {
    local hf_model=$1
    local builder_ckpt_root=$2
    local builder_iter="${builder_ckpt_root}/iter_0000000"
    local mcore_python

    if [[ "${NEMO_RL_PY_EXECUTABLES_SYSTEM:-0}" == "1" ]]; then
        mcore_python=(uv run --no-sync python)
    else
        # Match the creator: unset uses the default; empty means the current directory.
        local mcore_venv_root="${NEMO_RL_VENV_DIR-${PROJECT_ROOT}/venvs}"
        local mcore_python_bin="${mcore_venv_root:-.}/nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker/bin/python"
        if [[ ! -x "${mcore_python_bin}" ]]; then
            uv run --no-sync nemo_rl/utils/prefetch_venvs.py MegatronPolicyWorker
        fi
        mcore_python=("${mcore_python_bin}")
    fi

    "${mcore_python[@]}" "${SCRIPT_DIR}/_hf_to_mbridge_builder_helper.py" \
        --hf-model "$hf_model" \
        --output-dir "$builder_ckpt_root"

    if [[ ! -f "${builder_iter}/run_config.yaml" ]]; then
        echo "[ERROR] Builder-format bridge checkpoint not found at ${builder_iter}."
        exit 1
    fi
    if ! grep -q '_builder_:' "${builder_iter}/run_config.yaml"; then
        echo "[ERROR] ${builder_iter}/run_config.yaml is missing _builder_; expected builder-format checkpoint."
        exit 1
    fi
}
