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

"""Publish HF weights for an external Dynamo vLLM pool to refit."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import uuid4

from nemo_rl.models.generation.dynamo.external_workers import ExternalDynamoWorkers
from nemo_rl.weight_sync.interfaces import WeightSynchronizer

if TYPE_CHECKING:
    from nemo_rl.models.policy.lm_policy import Policy
    from nemo_rl.utils.timer import Timer


class ExternalDynamoWeightSynchronizer(WeightSynchronizer):
    """Export the current policy through Megatron Bridge and refit the paused pool."""

    def __init__(
        self, *, policy: Policy, workers: ExternalDynamoWorkers, checkpoint_dir: Path
    ) -> None:
        self._policy = policy
        self._workers = workers
        self._checkpoint_dir = checkpoint_dir
        self._is_stale = True

    @property
    def is_stale(self) -> bool:
        return self._is_stale

    def init_communicator(self) -> None:
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._workers.connect()

    def sync_weights(
        self, *, timer: Timer | None = None, kv_scales: dict[str, float] | None = None
    ) -> None:
        self._is_stale = True
        if kv_scales is not None:
            raise ValueError(
                "External Dynamo disk refit supports unquantized weights and KV cache"
            )
        version = f"nemo-{uuid4().hex}"
        published = self._checkpoint_dir / version
        with TemporaryDirectory(
            dir=self._checkpoint_dir, prefix=".nemo-export-"
        ) as staging:
            checkpoint = Path(staging) / "checkpoint"
            self._policy.run_all_workers_single_data(
                "export_hf_checkpoint", path=str(checkpoint)
            )
            if not (checkpoint / "config.json").is_file() or not any(
                checkpoint.glob("*.safetensors")
            ):
                raise RuntimeError(
                    "Megatron Bridge did not export a complete HF checkpoint"
                )
            checkpoint.rename(published)
        self._workers.load_checkpoint(str(published), version=version)
        self._is_stale = False

    def shutdown(self) -> None:
        pass
