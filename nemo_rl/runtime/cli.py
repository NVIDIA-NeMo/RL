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
"""Command-line lifecycle shared by the two standalone component hosts."""

import argparse
import json
import math
import os
import signal
import sys
import threading
from contextlib import ExitStack
from pathlib import Path
from types import FrameType

from nemo_rl.runtime.component import ComponentAllocation, ComponentCommand


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main(role: str) -> None:
    """Start one component, publish its local descriptor, and wait for shutdown."""
    parser = argparse.ArgumentParser(
        description=f"Host the standalone {role} component"
    )
    parser.add_argument(
        "--config", required=True, help="Shared SingleController recipe YAML"
    )
    parser.add_argument("--num-nodes", type=_positive_int, required=True)
    parser.add_argument("--gpus-per-node", type=_positive_int, required=True)
    parser.add_argument(
        "--name", default=role, help="Named actor within this Ray cluster"
    )
    parser.add_argument("--namespace", default="nemo_rl_components")
    parser.add_argument(
        "--ray-address",
        default="local",
        help="local starts an isolated head; otherwise use this component's existing Ray head",
    )
    parser.add_argument(
        "--ray-cpus",
        type=_positive_int,
        default=None,
        help="CPU count for a new local Ray head",
    )
    parser.add_argument(
        "--ready-file",
        type=Path,
        default=None,
        help="Write the local service descriptor while ready",
    )
    parser.add_argument(
        "--startup-only",
        action="store_true",
        help="Construct, publish readiness, then shut down",
    )
    parser.add_argument("--shutdown-timeout", type=float, default=60.0)
    args, overrides = parser.parse_known_args()
    if args.ray_cpus is not None and args.ray_address != "local":
        parser.error("--ray-cpus applies only with --ray-address=local")
    if not math.isfinite(args.shutdown_timeout) or args.shutdown_timeout <= 0:
        parser.error("--shutdown-timeout must be positive")

    if args.ready_file is not None and args.ready_file.exists():
        parser.error("--ready-file already exists; use a new deployment path")

    # Runtime initialization loads Ray and the selected backend only after CLI parsing.
    import ray

    from nemo_rl.data_plane.factory import maybe_configure_data_plane_env
    from nemo_rl.runtime.hosts import load_component_config
    from nemo_rl.runtime.service import ComponentActor, RayComponentClient
    from nemo_rl.utils.venvs import driver_env_for_workers

    config = load_component_config(args.config, overrides, role=role)
    if role == "policy":
        maybe_configure_data_plane_env(config.data_plane)
    stopped = threading.Event()

    def request_stop(signum: int, frame: FrameType | None) -> None:
        stopped.set()

    def wait_status(client: RayComponentClient) -> dict[str, object] | None:
        pending = client.submit(ComponentCommand("status", {}))
        while not stopped.is_set():
            completed, _ = ray.wait([pending], timeout=1.0)
            if completed:
                return ray.get(pending)
        return None

    with ExitStack() as cleanup:
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous = signal.signal(sig, request_stop)
            cleanup.callback(signal.signal, sig, previous)
        cleanup.callback(ray.shutdown)
        context = ray.init(
            address=args.ray_address,
            namespace=args.namespace,
            include_dashboard=False,
            runtime_env={
                "env_vars": driver_env_for_workers(),
                "worker_process_setup_hook": "nemo_rl.distributed.ray_worker_setup.ray_worker_process_setup",
            },
            **({"num_cpus": args.ray_cpus} if args.ray_cpus is not None else {}),
        )
        # Ray installs its own termination handler while initializing the driver.
        # Reclaim lifecycle signals before publishing or accepting component work.
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, request_stop)
        actor = ComponentActor.options(
            name=args.name,
            namespace=args.namespace,
            runtime_env={"py_executable": sys.executable},
        ).remote(role, config, ComponentAllocation(args.num_nodes, args.gpus_per_node))
        cleanup.callback(ray.kill, actor, no_restart=True)
        client = RayComponentClient(actor)
        ready = False

        def shutdown() -> None:
            if ready:
                client.call(
                    ComponentCommand("shutdown", {}), timeout_s=args.shutdown_timeout
                )

        cleanup.callback(shutdown)
        status = wait_status(client)
        if status is not None:
            ready = True
            descriptor = {
                "event": "component_ready",
                **status,
                "name": args.name,
                "namespace": args.namespace,
                "ray_address": context.address_info["gcs_address"],
            }
            if args.ready_file is not None:
                args.ready_file.parent.mkdir(parents=True, exist_ok=True)
                temporary = args.ready_file.with_name(
                    args.ready_file.name + f".{os.getpid()}.tmp"
                )
                try:
                    temporary.write_text(json.dumps(descriptor) + "\n")
                    temporary.replace(args.ready_file)
                finally:
                    temporary.unlink(missing_ok=True)
                cleanup.callback(args.ready_file.unlink, missing_ok=True)
            print(json.dumps(descriptor), flush=True)
            if not args.startup_only:
                while not stopped.wait(1.0):
                    status = wait_status(client)
                    if status is None or not status["ready"]:
                        break
    print(json.dumps({"event": "component_stopped", "role": role}), flush=True)
