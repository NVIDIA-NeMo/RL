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
"""A process outside the trainer's Ray cluster reaches its TQ through the handoff."""

import json
import os
import subprocess
import sys
import textwrap

import torch
from pydantic import TypeAdapter
from tensordict import TensorDict

from nemo_rl.components.wire import decode, encode
from nemo_rl.data_plane.adapters.transfer_queue import export_tq_connection
from nemo_rl.data_plane.interfaces import DataPlaneConfig

# The session ``tq_client`` fixture's backend (see conftest.py); the generator side
# attaches to that deployment instead of bootstrapping its own.
_CFG = {
    "enabled": True,
    "impl": "transfer_queue",
    "backend": "simple",
    "claim_meta_poll_interval_s": 0.5,
    "simple": {"storage_capacity": 1024, "num_storage_units": 1},
}

# Runs with no Ray at all: only the exported endpoints reach it. It restores the
# typed config the way start_token_capture does before a backend sees it.
_GENERATOR = textwrap.dedent(
    """
    import json, sys
    import ray
    import torch
    from pydantic import TypeAdapter
    from tensordict import TensorDict
    from nemo_rl.data_plane.adapters.transfer_queue import TQDataPlaneClient
    from nemo_rl.data_plane.interfaces import DataPlaneConfig

    sent = json.loads(sys.stdin.read())
    partition = sent.pop("_partition")
    cfg = TypeAdapter(DataPlaneConfig).validate_python(sent)
    client = TQDataPlaneClient(cfg, bootstrap=False)
    out = client.get_samples(
        sample_ids=["a", "b"], partition_id=partition, select_fields=["x"]
    )
    assert torch.equal(out["x"], torch.tensor([1, 2])), out["x"]
    client.put_samples(
        sample_ids=["c"],
        partition_id=partition,
        fields=TensorDict({"x": torch.tensor([7])}, batch_size=[1]),
    )
    assert not ray.is_initialized()
    print("GENERATOR_OK")
    """
)


def test_a_process_outside_the_ray_cluster_reads_and_writes_through_the_handoff(
    tq_client,
):
    partition = "tq_connection_handoff"
    tq_client.register_partition(
        partition_id=partition, fields=["x"], num_samples=3, consumer_tasks=["read"]
    )
    tq_client.put_samples(
        sample_ids=["a", "b"],
        partition_id=partition,
        fields=TensorDict({"x": torch.tensor([1, 2])}, batch_size=[2]),
    )
    # What setup sends a remote generator: the config's JSON form, then the wire.
    cfg = TypeAdapter(DataPlaneConfig).dump_python(
        {**_CFG, "connection": export_tq_connection()}, mode="json"
    )
    received = decode(json.loads(json.dumps(encode(cfg), allow_nan=False)))

    env = {k: v for k, v in os.environ.items() if not k.startswith("RAY_")}
    result = subprocess.run(
        [sys.executable, "-c", _GENERATOR],
        input=json.dumps({**received, "_partition": partition}),
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
    )
    try:
        assert "GENERATOR_OK" in result.stdout, (
            result.stdout[-3000:] + result.stderr[-5000:]
        )
        got = tq_client.get_samples(
            sample_ids=["c"], partition_id=partition, select_fields=["x"]
        )
        assert torch.equal(got["x"], torch.tensor([7]))
    finally:
        tq_client.clear_samples(sample_ids=None, partition_id=partition)
