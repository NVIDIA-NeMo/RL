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
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from nemo_rl.runtime.component import ComponentAllocation, ComponentCommand

if TYPE_CHECKING:
    from nemo_rl.models.generation.vllm.config import VllmConfig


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
    parser.add_argument("--single-controller", action="store_true")
    parser.add_argument("--generation-endpoint")
    parser.add_argument("--generation-run-id")
    parser.add_argument("--generation-api-key-env")
    parser.add_argument("--generation-timeout", type=float, default=600.0)
    parser.add_argument(
        "--http-port",
        type=int,
        default=None,
        help="Enable generation HTTP; 0 selects a free port",
    )
    parser.add_argument("--http-host", default="127.0.0.1")
    parser.add_argument("--http-advertise-host", default=None)
    parser.add_argument(
        "--http-api-key-env",
        default=None,
        help="Environment variable holding an optional bearer token",
    )
    parser.add_argument("--http-command-timeout", type=float, default=300.0)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Logical run identity required for HTTP bootstrap",
    )
    args, overrides = parser.parse_known_args()
    if args.ray_cpus is not None and args.ray_address != "local":
        parser.error("--ray-cpus applies only with --ray-address=local")
    if args.single_controller:
        if (
            role != "policy"
            or not args.generation_endpoint
            or not args.generation_run_id
        ):
            parser.error(
                "--single-controller requires policy role, --generation-endpoint and --generation-run-id"
            )
        if (
            args.http_port is not None
            or args.startup_only
            or args.ready_file is not None
        ):
            parser.error(
                "SingleController mode does not accept component HTTP, startup-only or ready-file options"
            )
        if not math.isfinite(args.generation_timeout) or args.generation_timeout <= 0:
            parser.error("--generation-timeout must be finite and positive")
        # The component-only commands do not import the training controller.
        from nemo_rl.algorithms.single_controller_utils.entrypoint_utils import (
            run_single_controller,
        )
        from nemo_rl.runtime.remote_generation import RemoteGenerationSettings

        run_single_controller(
            args.config,
            [
                *overrides,
                f"cluster.num_nodes={args.num_nodes}",
                f"cluster.gpus_per_node={args.gpus_per_node}",
            ],
            remote_generation_settings=RemoteGenerationSettings(
                endpoint=args.generation_endpoint,
                run_id=args.generation_run_id,
                timeout_s=args.generation_timeout,
                api_key_env=args.generation_api_key_env,
            ),
            ray_address=args.ray_address,
            ray_cpus=args.ray_cpus,
        )
        return
    if (
        args.generation_endpoint
        or args.generation_run_id
        or args.generation_api_key_env
    ):
        parser.error("Generation peer options require --single-controller")
    api_key = None
    if args.http_port is not None:
        if role != "generation":
            parser.error("HTTP currently supports the generation role")
        if not 0 <= args.http_port <= 65535:
            parser.error("--http-port must be between 0 and 65535")
        if not args.run_id:
            parser.error("--run-id is required with --http-port")
        if args.http_host == "0.0.0.0" and not args.http_advertise_host:
            parser.error("--http-advertise-host is required when binding 0.0.0.0")
        if (
            not math.isfinite(args.http_command_timeout)
            or args.http_command_timeout <= 0
        ):
            parser.error("--http-command-timeout must be finite and positive")
        if args.http_api_key_env is not None:
            api_key = os.environ.get(args.http_api_key_env)
            if not api_key:
                parser.error(
                    "--http-api-key-env must name a nonempty environment variable"
                )
    elif (
        args.run_id is not None
        or args.http_api_key_env is not None
        or args.http_advertise_host is not None
    ):
        parser.error("HTTP identity/authentication options require --http-port")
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
    if args.http_port is not None:
        vllm_kwargs = config.policy["generation"].get("vllm_kwargs")
        if config.policy.get("is_vlm") or (
            vllm_kwargs is not None and vllm_kwargs.get("enable_return_routed_experts")
        ):
            parser.error(
                "HTTP batch commands currently support text tokens without router replay"
            )
    stopped = threading.Event()

    def request_stop(signum: int, frame: FrameType | None) -> None:
        stopped.set()

    def wait_status(client: RayComponentClient) -> dict[str, Any] | None:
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
            if args.http_port is not None:
                # HTTP dependencies are loaded only when exposing a network service.
                from nemo_rl.runtime.generation_http import (
                    GenerationHTTPServer,
                    GenerationHTTPService,
                )
                from nemo_rl.runtime.generation_protocol import (
                    G_INFO_ADAPTER,
                    G_MAX_BATCH_SIZE,
                    G_PROTOCOL_VERSION,
                )

                info = G_INFO_ADAPTER.validate_python(
                    {
                        "protocol_version": G_PROTOCOL_VERSION,
                        "run_id": args.run_id,
                        "instance_id": str(uuid4()),
                        "model_name": status["model_name"],
                        "max_batch_size": G_MAX_BATCH_SIZE,
                        **status["generation"],
                    }
                )
                service = GenerationHTTPService(
                    info=info,
                    execute=lambda command: client.call(
                        command, timeout_s=args.http_command_timeout
                    ),
                    request_stop=stopped.set,
                    api_key=api_key,
                    batch_enabled=not cast("VllmConfig", config.policy["generation"])[
                        "vllm_cfg"
                    ]["async_engine"],
                )
                http_server = GenerationHTTPServer(
                    service, host=args.http_host, port=args.http_port
                )
                cleanup.callback(http_server.close)
                http_server.start()
                advertise = args.http_advertise_host or args.http_host
                descriptor.update(
                    http_endpoint=f"http://{advertise}:{http_server.port}",
                    protocol_version=G_PROTOCOL_VERSION,
                    run_id=info.run_id,
                    instance_id=info.instance_id,
                )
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
