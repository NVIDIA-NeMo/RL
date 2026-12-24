#!/bin/bash
set -euo pipefail

DATA_DIR="${1:-tests/test_suites/qwen/qwen3/ppo-qwen3-0.6b-1n8g-megatron-gym-single-controller-forest-privileged/data}"
mkdir -p "$DATA_DIR"
SOURCE=3rdparty/Gym-workspace/Gym/resources_servers/example_multi_step/data/example.jsonl
for split in train validation; do
    jq -cs --arg split "$split" '
        (if $split == "train" then .[:-1] else .[-1:] end)[] |
        if (.expected_synonym_values | type == "array" and length > 0) then
            .ground_truth = .expected_synonym_values |
            .agent_ref = {type: "responses_api_agents", name: "browsecomp_agent"}
        else error("missing expected synonym values") end
    ' "$SOURCE" > "$DATA_DIR/$split.jsonl"
    test -s "$DATA_DIR/$split.jsonl"
done
