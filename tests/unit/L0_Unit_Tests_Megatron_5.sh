# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#!/bin/bash
# Shard: All mcore-marked tests except policy worker tests
# Policy worker mcore tests run in L0_Unit_Tests_Megatron_Policy

source "$(dirname "${BASH_SOURCE[0]}")/run_unit_shard_common.sh"

# Fail, instead of skip, when Megatron-LM lacks shared-prefix support or a shared-prefix test lacks its GPUs.
export NRL_REQUIRE_SHARED_PREFIX_TESTS=1

uv run --extra mcore bash -x ./tests/run_unit.sh "unit/" "--ignore=unit/models/policy/" "${EXCLUDED_UNIT_TESTS[@]}" --shard-id=4 --num-shards=5 --cov=nemo_rl --cov-report=term-missing --cov-report=json --hf-gated --mcore-only
