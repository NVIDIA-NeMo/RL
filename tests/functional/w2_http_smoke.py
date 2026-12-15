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
"""Compare HTTP generation across two images/Ray heads with the local backend."""

import argparse
import importlib.util
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from w2_runtime_smoke import load_probe_config


def _write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def serve(args: argparse.Namespace) -> None:
    """Launch the real entrypoint, establish a local baseline, and await shutdown."""
    import ray
    import torch

    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.runtime.component import ComponentCommand
    from nemo_rl.runtime.service import RayComponentClient

    assert importlib.util.find_spec("megatron") is None
    config = load_probe_config(args.repo, args.model, args.local_dir)
    tokenizer = get_tokenizer(config.policy["tokenizer"])
    prompts = tokenizer(["The capital of France is", "One plus one equals"])[
        "input_ids"
    ]
    ready_file = args.local_dir / "ready.json"
    command = [
        sys.executable,
        str(args.repo / "examples/run_generation.py"),
        "--config",
        str(args.local_dir / "config.json"),
        "--num-nodes",
        "1",
        "--gpus-per-node",
        "1",
        "--ray-cpus",
        "8",
        "--ready-file",
        str(ready_file),
        "--http-host",
        "0.0.0.0",
        "--http-advertise-host",
        socket.gethostbyname(socket.gethostname()),
        "--http-port",
        "0",
        "--http-api-key-env",
        "W2_HTTP_API_KEY",
        "--run-id",
        args.run_id,
    ]
    started = time.monotonic()
    with (args.local_dir / "host.log").open("w") as log:
        process = subprocess.Popen(
            command, cwd=args.repo, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = started + 600
            while not ready_file.exists():
                assert process.poll() is None, (
                    f"Generation host exited {process.returncode}; see host.log"
                )
                assert time.monotonic() < deadline, "Startup exceeded 600s"
                time.sleep(0.25)
            descriptor = json.loads(ready_file.read_text())
            ray.init(
                address=descriptor["ray_address"], namespace=descriptor["namespace"]
            )
            client = RayComponentClient.connect(
                name=descriptor["name"], namespace=descriptor["namespace"]
            )
            width = max(map(len, prompts))
            ids = torch.full(
                (len(prompts), width),
                descriptor["generation"]["pad_token_id"],
                dtype=torch.long,
            )
            for index, prompt in enumerate(prompts):
                ids[index, : len(prompt)] = torch.tensor(prompt)
            batch = BatchedDataDict(
                {
                    "input_ids": ids,
                    "input_lengths": torch.tensor(
                        list(map(len, prompts)), dtype=torch.int32
                    ),
                }
            )
            client.call(ComponentCommand("prepare_for_generation", {}), timeout_s=60)
            output = client.call(
                ComponentCommand("generate", {"data": batch, "greedy": True}),
                timeout_s=120,
            )
            baseline = []
            for index, prompt in enumerate(prompts):
                start = len(prompt)
                end = start + int(output["generation_lengths"][index])
                baseline.append(
                    {
                        "token_ids": output["output_ids"][index, start:end].tolist(),
                        "logprobs": output["logprobs"][index, start:end].tolist(),
                        "truncated": bool(output["truncated"][index]),
                    }
                )
            ray.shutdown()
            _write(
                args.shared_dir / "endpoint.json",
                {"descriptor": descriptor, "prompts": prompts, "baseline": baseline},
            )
            process.wait(timeout=600)
            assert process.returncode == 0, f"Host exit code {process.returncode}"
            assert not ready_file.exists(), "Stale readiness file"
            _write(
                args.local_dir / "result.json",
                {
                    "passed": True,
                    "host_exit_code": 0,
                    "ready_seconds": time.monotonic() - started,
                    "descriptor": descriptor,
                    "baseline": baseline,
                },
            )
        finally:
            ray.shutdown()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    raise


def remote_probe(payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    """Issue only HTTP calls from a CPU actor in the policy image/Ray cluster."""
    import ray

    from nemo_rl.runtime.generation_client import HttpGenerationClient
    from nemo_rl.runtime.generation_protocol import G_RESPONSE_ADAPTER

    assert importlib.util.find_spec("vllm") is None
    descriptor = payload["descriptor"]
    prompts, baseline = payload["prompts"], payload["baseline"]
    with HttpGenerationClient(
        descriptor["http_endpoint"], timeout_s=120, api_key=api_key
    ) as client:
        info = client.bootstrap(
            expected_run_id=descriptor["run_id"],
            expected_model_name=descriptor["model_name"],
            expected_tokenizer_name=descriptor["generation"]["tokenizer_name"],
            expected_config_digest=descriptor["generation"]["config_digest"],
        )
        first = client.generate(prompts, greedy=True, request_id="fixed-weight-1")
        assert (
            client.generate(prompts, greedy=True, request_id="fixed-weight-1") == first
        )
        second = client.generate(prompts, greedy=True, request_id="fixed-weight-2")
        for response in (first, second):
            assert len(response.samples) == len(baseline)
            for actual, expected in zip(response.samples, baseline):
                assert actual.token_ids == expected["token_ids"]
                assert actual.truncated == expected["truncated"]
                assert len(actual.logprobs) == len(expected["logprobs"])
                assert all(math.isfinite(v) for v in actual.logprobs)
                assert all(
                    math.isclose(a, b, rel_tol=0, abs_tol=1e-6)
                    for a, b in zip(actual.logprobs, expected["logprobs"])
                )
        acknowledgement = client.shutdown(request_id="stop-host")
    return {
        "passed": True,
        "token_parity": True,
        "logprob_atol": 1e-6,
        "replay_parity": True,
        "independent_repeat_parity": True,
        "instance_id": info.instance_id,
        "shutdown_ack": acknowledgement.state,
        "caller_ray_node_id": ray.get_runtime_context().get_node_id(),
        "response": G_RESPONSE_ADAPTER.dump_python(first, mode="json"),
    }


def call(args: argparse.Namespace) -> None:
    """Start an independent CPU Ray head and run the remote HTTP caller."""
    import ray

    assert importlib.util.find_spec("vllm") is None
    endpoint = args.shared_dir / "endpoint.json"
    deadline = time.monotonic() + 750
    while not endpoint.exists():
        assert time.monotonic() < deadline, "Generation descriptor not published"
        time.sleep(0.5)
    payload = json.loads(endpoint.read_text())
    context = ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False)
    try:
        assert (
            context.address_info["gcs_address"] != payload["descriptor"]["ray_address"]
        )
        assert ray.cluster_resources().get("GPU", 0) == 0
        result = ray.get(
            ray.remote(num_cpus=1)(remote_probe).remote(
                payload, os.environ["W2_HTTP_API_KEY"]
            ),
            timeout=360,
        )
        assert result["caller_ray_node_id"] != payload["descriptor"]["ray_node_id"]
        result["caller_ray_address"] = context.address_info["gcs_address"]
        result["generation_ray_address"] = payload["descriptor"]["ray_address"]
        _write(args.local_dir / "result.json", result)
    finally:
        ray.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("server", "caller"), required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shared-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    args.local_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NEMO_RL_PY_EXECUTABLES_SYSTEM"] = "1"
    {"server": serve, "caller": call}[args.mode](args)


if __name__ == "__main__":
    main()
