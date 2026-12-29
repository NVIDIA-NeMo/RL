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
"""Run one component in its own Ray cluster and serve its role API over HTTP.

The host resolves the recipe exactly as the SingleController does, builds the
named backend through the registry on this deployment's GPUs, wraps it in the
same in-process client the controller would use, and serves that client. A
ready file records the endpoint once the component accepts calls.

Only the generator role can be served today: the trainer API still has
local-only operations (see ``TrainerAPI``).
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import signal
import threading
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SERVABLE_ROLES = ("generator",)

logger = logging.getLogger(__name__)


@dataclass
class BuiltComponent:
    """A component's in-process client, and whether its backend already stopped."""

    client: Any
    # Set once the role API's shutdown() ran, so cleanup does not repeat it.
    backend_stopped: threading.Event = field(default_factory=threading.Event)


def build_component(
    role: str,
    backend: str,
    config_path: str,
    overrides: list[str],
    *,
    num_nodes: int,
    gpus_per_node: int,
    resources: ExitStack,
) -> BuiltComponent:
    """Build a backend for ``role`` and return its in-process client.

    Cleanup (backend, placement groups) is registered on ``resources``.
    """
    if role not in SERVABLE_ROLES:
        raise ValueError(
            f"Role {role!r} cannot be served yet; servable: {SERVABLE_ROLES}"
        )
    # Same recipe resolution and generation config as the SingleController, so a
    # remote generator runs with exactly the settings a unified run would.
    from nemo_rl.algorithms.single_controller_utils.entrypoint_utils import (
        configure_generation,
        load_recipe,
    )
    from nemo_rl.algorithms.single_controller_utils.setup import (
        finish_generation_config,
        validate_generation_settings,
    )
    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.components.local import local_generator
    from nemo_rl.components.registry import load_backend
    from nemo_rl.distributed.virtual_cluster import (
        RayVirtualCluster,
        init_ray,
        prepare_segment_topology,
    )
    from nemo_rl.utils.config import register_omegaconf_resolvers

    # Recipes interpolate with NeMo-RL's resolvers (e.g. ${mul:...}).
    register_omegaconf_resolvers()
    config = load_recipe(
        config_path,
        [
            *overrides,
            f"cluster.num_nodes={num_nodes}",
            f"cluster.gpus_per_node={gpus_per_node}",
        ],
        simulator=None,
    )
    if config.policy.get("is_vlm"):
        raise ValueError("Serving a VLM generator is not supported yet")
    tokenizer = get_tokenizer(config.policy["tokenizer"])
    # The steps run_single_controller and setup_single_controller take, in their
    # order, before either builds an engine.
    configure_generation(config, tokenizer, simulator=None)
    if config.env.get("should_use_nemo_gym"):
        from nemo_rl.environments.nemo_gym import setup_nemo_gym_config

        setup_nemo_gym_config(config, tokenizer)
    finish_generation_config(config)
    validate_generation_settings(config)
    builder = load_backend(role, backend)

    init_ray()
    settings = config.cluster
    constraints, _, _ = prepare_segment_topology(
        settings.segment_size, num_nodes, role=role
    )
    cluster = RayVirtualCluster(
        name=f"{role}_component",
        bundle_ct_per_node_list=[gpus_per_node] * num_nodes,
        use_gpus=True,
        num_gpus_per_node=gpus_per_node,
        max_colocated_worker_groups=1,
        port_range_low=settings.master_port_range_low,
        port_range_high=settings.master_port_range_high,
        segment_size=settings.segment_size,
        node_resource_constraints=constraints,
    )
    resources.callback(cluster.shutdown)
    target = builder(config, cluster, tokenizer)
    built = BuiltComponent(local_generator(target, world_size=cluster.world_size()))
    resources.callback(
        lambda: None if built.backend_stopped.is_set() else target.shutdown()
    )
    return built


def _warn_if_unauthenticated(http_host: str, api_key: str | None) -> None:
    """Warn when the control API is reachable from the network without a key."""
    if api_key or http_host == "localhost":
        return
    try:
        if ipaddress.ip_address(http_host).is_loopback:
            return
    except ValueError:
        pass  # a host name other than localhost
    logger.warning(
        "Component API is binding %s without an API key; shutdown, pause and "
        "weight-group operations are reachable from the network.",
        http_host,
    )


def main(argv: list[str] | None = None) -> None:
    """Command line: build one component, serve it, and wait to be stopped."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--role", required=True, choices=SERVABLE_ROLES)
    parser.add_argument("--backend", required=True, help="registered backend name")
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-nodes", type=int, required=True)
    parser.add_argument("--gpus-per-node", type=int, required=True)
    parser.add_argument("--run-id", required=True, help="logical run this serves")
    parser.add_argument("--http-host", default="0.0.0.0")
    parser.add_argument("--http-port", type=int, default=0, help="0 picks a free port")
    parser.add_argument(
        "--advertise-host", help="host clients use; required when binding 0.0.0.0"
    )
    parser.add_argument(
        "--api-key-env", help="environment variable holding a bearer token"
    )
    parser.add_argument(
        "--ready-file", type=Path, help="written once calls are accepted"
    )
    args, overrides = parser.parse_known_args(argv)
    if args.http_host == "0.0.0.0" and not args.advertise_host:
        parser.error("--advertise-host is required when binding 0.0.0.0")
    api_key = os.environ[args.api_key_env] if args.api_key_env else None
    _warn_if_unauthenticated(args.http_host, api_key)

    from nemo_rl.components.http import ComponentServer, ComponentService

    stopped = threading.Event()
    phase = "building"

    def _stop(*_: Any) -> None:
        # The build takes minutes and never checks `stopped`: abort it, and let the
        # ExitStack release what it started. Only the first signal aborts, so a second
        # one cannot cut that cleanup short. Once serving, stop gracefully instead.
        nonlocal phase
        if phase == "building":
            phase = "aborting"
            raise KeyboardInterrupt
        stopped.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _stop)
    try:
        with ExitStack() as resources:
            built = build_component(
                args.role,
                args.backend,
                args.config,
                overrides,
                num_nodes=args.num_nodes,
                gpus_per_node=args.gpus_per_node,
                resources=resources,
            )
            service = ComponentService(
                built.client,
                role=args.role,
                run_id=args.run_id,
                api_key=api_key,
                request_stop=stopped.set,
            )
            # A shutdown() call stops the backend and, with it, this host.
            service.on_backend_shutdown = built.backend_stopped.set
            server = ComponentServer(service, host=args.http_host, port=args.http_port)
            # Registered last, so it runs first: stop serving before the backend goes.
            # Before start(), so a signal arriving during it still closes the server.
            resources.callback(server.close)
            server.start()
            phase = "serving"
            descriptor = {
                **service.identity,
                "endpoint": f"http://{args.advertise_host or args.http_host}:{server.port}",
            }
            if args.ready_file is not None:
                temporary = args.ready_file.with_name(args.ready_file.name + ".tmp")
                temporary.write_text(json.dumps(descriptor) + "\n")
                temporary.replace(args.ready_file)
                resources.callback(args.ready_file.unlink, missing_ok=True)
            print(json.dumps({"event": "component_ready", **descriptor}), flush=True)
            stopped.wait()
    except KeyboardInterrupt:
        if phase != "aborting":
            raise
        event = {"event": "component_stopped", "role": args.role, "served": False}
        print(json.dumps(event), flush=True)
        raise SystemExit(1) from None
    print(json.dumps({"event": "component_stopped", "role": args.role}), flush=True)


if __name__ == "__main__":
    main()
