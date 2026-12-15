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
"""Execute real backend operations through a standalone component entrypoint."""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from w2_runtime_smoke import exercise_generation, exercise_policy, load_probe_config


class PolicyProxy:
    def __init__(self, client: Any, command: Any) -> None:
        self.client, self.command = client, command

    def prepare_for_training(self) -> None:
        self.client.call(self.command("prepare_for_training", {}), timeout_s=120)

    def prepare_for_lp_inference(self) -> None:
        self.client.call(self.command("prepare_for_lp_inference", {}), timeout_s=120)

    def get_logprobs(self, data: Any) -> Any:
        return self.client.call(
            self.command("get_logprobs", {"data": data}), timeout_s=120
        )

    def train(self, data: Any, loss_fn: Any) -> Any:
        return self.client.call(
            self.command("train", {"data": data, "loss_fn": loss_fn}), timeout_s=120
        )


class GenerationProxy:
    def __init__(self, client: Any, command: Any) -> None:
        self.client, self.command = client, command

    def prepare_for_generation(self) -> None:
        self.client.call(self.command("prepare_for_generation", {}), timeout_s=120)

    def generate(self, data: Any, *, greedy: bool) -> Any:
        return self.client.call(
            self.command("generate", {"data": data, "greedy": greedy}), timeout_s=120
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--role", choices=("policy", "generation"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    repo = str(args.repo.resolve())
    sys.path.insert(0, repo)
    os.environ["PYTHONPATH"] = repo + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ["NEMO_RL_PY_EXECUTABLES_SYSTEM"] = "1"
    os.environ.setdefault("RAY_process_group_cleanup_enabled", "1")

    import ray

    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.runtime.component import ComponentCommand
    from nemo_rl.runtime.service import RayComponentClient

    opposite = "vllm" if args.role == "policy" else "megatron"
    assert importlib.util.find_spec(opposite) is None, opposite
    config = load_probe_config(args.repo, args.model, args.output_dir)
    tokenizer = get_tokenizer(config.policy["tokenizer"])
    ready_file = args.output_dir / "ready.json"
    command = [
        sys.executable,
        str(args.repo / f"examples/run_{args.role}.py"),
        "--config",
        str(args.output_dir / "config.json"),
        "--num-nodes",
        "1",
        "--gpus-per-node",
        "1",
        "--ray-cpus",
        "8",
        "--ready-file",
        str(ready_file),
    ]
    started = time.monotonic()
    with (args.output_dir / "host.log").open("w") as host_log:
        process = subprocess.Popen(
            command, cwd=args.repo, stdout=host_log, stderr=subprocess.STDOUT
        )
        try:
            deadline = started + 600
            while not ready_file.exists():
                assert process.poll() is None, (
                    f"Host exited: {process.returncode}; see host.log"
                )
                assert time.monotonic() < deadline, "Host startup exceeded 600s"
                time.sleep(0.25)
            descriptor = json.loads(ready_file.read_text())
            assert descriptor["role"] == args.role and descriptor["ready"]
            ready_seconds = time.monotonic() - started
            ray.init(
                address=descriptor["ray_address"], namespace=descriptor["namespace"]
            )
            assert ray.cluster_resources()["GPU"] == 1
            client = RayComponentClient.connect(
                name=descriptor["name"], namespace=descriptor["namespace"]
            )
            try:
                client.call(ComponentCommand("__dict__", {}), timeout_s=30)
            except ray.exceptions.RayTaskError as error:
                assert "Unsupported component operation" in str(error)
            else:
                raise AssertionError("Unregistered operation was accepted")
            if args.role == "policy":
                assert "generate" not in descriptor["operations"]
                result = exercise_policy(
                    PolicyProxy(client, ComponentCommand), tokenizer
                )
                client.call(ComponentCommand("shutdown", {}), timeout_s=60)
                stop_method = "local shutdown command"
            else:
                assert "train" not in descriptor["operations"]
                result = exercise_generation(
                    GenerationProxy(client, ComponentCommand), tokenizer
                )
                stop_method = "SIGTERM"
            ray.shutdown()
            if args.role == "generation":
                process.terminate()
            process.wait(timeout=90)
            assert process.returncode == 0, process.returncode
            assert not ready_file.exists(), "Stale readiness descriptor after shutdown"
            result.update(
                role=args.role,
                passed=True,
                ready_seconds=ready_seconds,
                stop_method=stop_method,
                host_exit_code=process.returncode,
                descriptor=descriptor,
            )
            (args.output_dir / "result.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(json.dumps({"event": "PASS", **result}), flush=True)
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


if __name__ == "__main__":
    main()
