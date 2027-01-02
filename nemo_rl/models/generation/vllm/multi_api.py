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

from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import logging
import multiprocessing
import os
import socket
import threading
import time
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Any

from nemo_rl.models.generation.fleet_health import GenerationShardUnavailableError

if TYPE_CHECKING:
    from nemo_rl.models.generation.vllm.config import VllmConfig

logger = logging.getLogger(__name__)


class HTTPAPIPoolUnavailableError(GenerationShardUnavailableError):
    """Raised when the multi-process HTTP API pool is no longer available."""


class MultiAPIServerPool:
    """Manage child HTTP frontends and their shared vLLM engine.

    The owning frontend stays in the worker process. The pool owns child
    processes and the shared engine manager; the caller owns its AsyncLLM client.
    """

    def __init__(self, owner: Any, count: int) -> None:
        """Initialize a pool whose frontend count includes the owning worker."""
        self.owner = owner
        self.count = count
        self.children: list[Any] = []
        self.connections: list[Connection] = []
        self.engine_manager: Any = None
        self.coordinator: Any = None
        self._zmq_listeners: Any = None
        self._command_lock = asyncio.Lock()
        self._failure: BaseException | None = None
        self._stopping: bool = False

    def _dead_child_message(self) -> str | None:
        """Return a diagnostic message for the first exited child frontend, if any."""
        for process in self.children:
            if not process.is_alive():
                return (
                    f"HTTP API process {process.name} (pid {process.pid}) exited "
                    f"with code {process.exitcode}"
                )
        return None

    def raise_if_unavailable(self) -> None:
        """Raise if the pool is stopping, already failed, or any child exited."""
        if self._stopping:
            raise HTTPAPIPoolUnavailableError("HTTP API pool is stopping")
        if self._failure is not None:
            if isinstance(self._failure, HTTPAPIPoolUnavailableError):
                raise self._failure
            raise HTTPAPIPoolUnavailableError(
                f"HTTP API pool failed: {self._failure}"
            ) from self._failure
        if dead_msg := self._dead_child_message():
            self._failure = HTTPAPIPoolUnavailableError(dead_msg)
            raise self._failure

    def create_engine(self, engine_args: Any, stat_loggers: list[Any]) -> Any:
        """Launch one shared engine and attach its frontend clients.

        Args:
            engine_args: vLLM arguments updated with the frontend count and rank.
            stat_loggers: Additional logger factories for the owning client.

        Returns:
            The owning frontend's AsyncLLM client attached to the shared engine.
        """
        # vLLM and Ray are optional outside generation workers.
        import ray
        from prometheus_client import values
        from vllm.v1.engine.admission_control import SharedAdmissionStats
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.engine.utils import bind_engine_zmq_listeners, launch_core_engines
        from vllm.v1.executor.abstract import Executor
        from vllm.v1.metrics import reader
        from vllm.v1.metrics.prometheus import (
            get_prometheus_registry,
            setup_multiprocess_prometheus,
        )

        engine_args._api_process_count = self.count
        engine_args._api_process_rank = -1
        config = engine_args.create_engine_config()
        parallel = config.parallel_config
        if parallel.data_parallel_size != 1 or parallel.data_parallel_backend == "ray":
            raise ValueError("HTTP API pooling currently requires local vLLM DP=1")
        setup_multiprocess_prometheus()
        # The owning Ray actor imported prometheus before selecting multi-process
        # serving. New collectors must use the same mmap backend as spawned clients.
        values.ValueClass = values.MultiProcessValue()
        reader.REGISTRY = get_prometheus_registry()
        executor = Executor.get_class(config)
        # Engine tensor queues and frontend processes must share the spawn
        # context. Never fork a Ray/CUDA worker's live threads.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        context = multiprocessing.get_context("spawn")
        namespace = ray.get_runtime_context().namespace
        parent_result: concurrent.futures.Future[Any] = concurrent.futures.Future()
        parent_thread: threading.Thread | None = None
        try:
            self._zmq_listeners = bind_engine_zmq_listeners(config, self.count)
            addresses = self._zmq_listeners.addresses
            if any(not address.startswith("ipc://") for address in addresses.inputs):
                raise ValueError(
                    "HTTP API pooling requires colocated IPC engine clients"
                )
            admission_counters = (
                context.RawArray("q", SharedAdmissionStats.num_counters(self.count))
                if config.scheduler_config.max_num_queued_reqs is not None
                else None
            )
            with launch_core_engines(
                config, executor, not engine_args.disable_log_stats, addresses
            ) as launch:
                self.engine_manager = launch.engine_manager
                self.coordinator = launch.coordinator
                for index in range(1, self.count):
                    parent, child = context.Pipe()
                    client_addresses = {
                        "input_address": addresses.inputs[index],
                        "output_address": addresses.outputs[index],
                        "input_listener": self._zmq_listeners.inputs[index].socket,
                        "output_listener": self._zmq_listeners.outputs[index].socket,
                        "tensor_queue": launch.tensor_queue,
                    }
                    if admission_counters is not None:
                        client_addresses["mp_admission_counters"] = admission_counters
                    process = context.Process(
                        target=self.run_api_process,
                        name=f"NRL-HTTP-{index}",
                        args=(
                            child,
                            self.owner.cfg,
                            engine_args,
                            config,
                            client_addresses,
                        ),
                        kwargs={
                            "count": self.count,
                            "index": index,
                            "listener": self.owner._reserved_socket,
                            "node_ip": self.owner._reserved_node_ip,
                            "namespace": namespace,
                            "routed_experts_dtype": self.owner.routed_experts_dtype,
                        },
                    )
                    process.start()
                    self._zmq_listeners.inputs[index].close()
                    self._zmq_listeners.outputs[index].close()
                    child.close()
                    self.children.append(process)
                    self.connections.append(parent)
                owner_addresses = {
                    "input_address": addresses.inputs[0],
                    "output_address": addresses.outputs[0],
                    "input_listener": self._zmq_listeners.inputs[0].socket,
                    "output_listener": self._zmq_listeners.outputs[0].socket,
                    "tensor_queue": launch.tensor_queue,
                }
                if admission_counters is not None:
                    owner_addresses["mp_admission_counters"] = admission_counters

                def make_owner_client() -> None:
                    try:
                        owner_config = copy.deepcopy(config)
                        owner_config.parallel_config._api_process_rank = 0
                        parent_result.set_result(
                            AsyncLLM(
                                vllm_config=owner_config,
                                executor_class=executor,
                                log_stats=not engine_args.disable_log_stats,
                                log_requests=engine_args.enable_log_requests,
                                stat_loggers=stat_loggers,
                                client_addresses=owner_addresses,
                                client_count=self.count,
                                client_index=0,
                            )
                        )
                    except BaseException as error:
                        parent_result.set_exception(error)

                # Clients adopt their listeners before the launch context performs
                # its engine handshake; constructors wait for that handshake.
                parent_thread = threading.Thread(target=make_owner_client, daemon=True)
                parent_thread.start()
                launch.watched_frontend_processes = self.children
            engine = parent_result.result(timeout=600)
            for index, (process, connection) in enumerate(
                zip(self.children, self.connections, strict=True), 1
            ):
                self.receive_reply(connection)
                print(
                    f"NRL HTTP frontend ready: owner_pid={os.getpid()} index={index} pid={process.pid}",
                    flush=True,
                )
            print(f"NRL HTTP API pool ready: {self.count} processes, one engine")
            return engine
        except BaseException as error:
            if self._failure is None:
                self._failure = error
            self.stop_children()
            self.close_engines()
            if parent_result.done() and parent_result.exception() is None:
                parent_result.result().shutdown()
            raise
        finally:
            if parent_thread is not None:
                parent_thread.join(timeout=1)

    async def command(self, name: str, *args: Any) -> list[Any]:
        """Serialize a control operation and wait for every child acknowledgement.

        Args:
            name: Control operation or query to broadcast to child frontends.
            *args: Operation-specific positional values sent to each child.

        Returns:
            Reply payloads in child frontend order.
        """
        async with self._command_lock:
            try:
                self.raise_if_unavailable()
                sent_connections: list[Connection] = []
                send_error: Exception | None = None
                for connection in self.connections:
                    try:
                        connection.send((name, args))
                    except Exception as error:
                        send_error = error
                        break
                    sent_connections.append(connection)
                replies: list[Any] = []
                if sent_connections:
                    replies = list(
                        await asyncio.gather(
                            *(
                                asyncio.to_thread(self.receive_reply, connection)
                                for connection in sent_connections
                            ),
                            return_exceptions=True,
                        )
                    )
                if send_error is not None:
                    raise send_error
                first_error: BaseException | None = None
                for reply in replies:
                    if isinstance(reply, asyncio.CancelledError):
                        raise reply
                    if isinstance(reply, BaseException) and first_error is None:
                        first_error = reply
                if first_error is not None:
                    raise first_error
                return replies
            except (asyncio.CancelledError, HTTPAPIPoolUnavailableError) as error:
                if self._failure is None:
                    self._failure = error
                raise
            except Exception as error:
                unavailable = HTTPAPIPoolUnavailableError(
                    self._dead_child_message() or f"HTTP API pool failed: {error}"
                )
                if self._failure is None:
                    self._failure = unavailable
                raise unavailable from error

    async def stop(self, timeout_s: float = 15.0) -> bool:
        """Request a graceful shutdown of child frontends if the pool is healthy and idle.

        Args:
            timeout_s: Maximum seconds to wait for each child acknowledgement.

        Returns:
            ``True`` if graceful stop was attempted, ``False`` if the pool is
            already failed or busy and callers should take forced teardown.
        """
        self._stopping = True
        if self._failure is not None or self._command_lock.locked():
            return False
        async with self._command_lock:
            if self._failure is not None:
                return False
            live_connections: list[Connection] = []
            for process, connection in zip(
                self.children, self.connections, strict=True
            ):
                if not process.is_alive():
                    continue
                try:
                    connection.send(("stop", ()))
                except (EOFError, OSError):
                    continue
                live_connections.append(connection)
            replies = await asyncio.gather(
                *(
                    asyncio.to_thread(self.receive_reply, connection, timeout_s)
                    for connection in live_connections
                ),
                return_exceptions=True,
            )
            for reply in replies:
                if isinstance(reply, asyncio.CancelledError):
                    raise reply
                if isinstance(reply, BaseException):
                    logger.warning(
                        "Ignoring error while stopping HTTP API process: %s",
                        reply,
                    )
            return True

    def stop_children(self) -> None:
        """Terminate and join child frontends, then close their control pipes."""
        try:
            for action in ("terminate", "kill"):
                signaled: list[Any] = []
                for process in self.children:
                    try:
                        if process.is_alive():
                            getattr(process, action)()
                            signaled.append(process)
                    except Exception as exc:
                        logger.warning(
                            "Failed to %s HTTP API process %s: %s",
                            action,
                            process,
                            exc,
                        )
                to_join = self.children if action == "terminate" else signaled
                deadline = time.monotonic() + 5.0
                for process in to_join:
                    try:
                        remaining = max(0.0, deadline - time.monotonic())
                        process.join(timeout=remaining)
                    except Exception as exc:
                        logger.warning(
                            "Failed to join HTTP API process %s: %s", process, exc
                        )
        finally:
            for connection in self.connections:
                try:
                    connection.close()
                except Exception as exc:
                    logger.warning(
                        "Failed to close HTTP API control connection: %s", exc
                    )
            self.children.clear()
            self.connections.clear()

    def close_engines(self) -> None:
        """Shut down the shared engines and clean up frontend IPC listeners."""
        for attr, method, description in (
            ("engine_manager", "shutdown", "shut down vLLM engine manager"),
            ("coordinator", "shutdown", "shut down vLLM coordinator"),
            ("_zmq_listeners", "cleanup", "clean up vLLM ZMQ listeners"),
        ):
            resource = getattr(self, attr)
            setattr(self, attr, None)
            if resource is not None:
                try:
                    getattr(resource, method)()
                except Exception as exc:
                    logger.warning("Failed to %s: %s", description, exc)

    @staticmethod
    def receive_reply(connection: Connection, timeout: float = 600) -> Any:
        """Read a child acknowledgement and raise on timeout or reported failure.

        Args:
            connection: Parent end of the frontend control pipe.
            timeout: Maximum seconds to wait for a reply.

        Returns:
            The payload from a successful acknowledgement.
        """
        if not connection.poll(timeout):
            raise TimeoutError("Timed out waiting for an HTTP API process")
        status, value = connection.recv()
        if status != "ok":
            raise RuntimeError(f"HTTP API process failed: {value}")
        return value

    @staticmethod
    def run_api_process(
        connection: Connection,
        generation_config: VllmConfig,
        engine_args: Any,
        engine_config: Any,
        client_addresses: dict[str, Any],
        *,
        count: int,
        index: int,
        listener: socket.socket,
        node_ip: str,
        namespace: str,
        routed_experts_dtype: Any,
    ) -> None:
        """Attach a child frontend to the shared engine and serve control operations.

        Args:
            connection: Child end of the frontend control pipe.
            generation_config: NeMo RL configuration used by the frontend.
            engine_args: vLLM arguments copied for this frontend's process rank.
            engine_config: vLLM configuration updated with this frontend's rank.
            client_addresses: Engine input/output addresses and optional tensor queue.
            count: Total frontend count, including the owning worker.
            index: This child frontend's client index.
            listener: Listening socket shared by all frontends.
            node_ip: Node address used in the advertised HTTP URL.
            namespace: Ray namespace used when token capture connects to the cluster.
            routed_experts_dtype: Dtype used to carry captured routed-expert IDs.
        """
        # Spawned frontends reuse the capture/renderer implementation without running
        # the GPU-owning worker constructor or creating a second engine.
        import ray
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.executor.abstract import Executor
        from vllm.v1.metrics.prometheus import shutdown_prometheus

        from nemo_rl.models.generation.vllm.config import resolve_vllm_video_config
        from nemo_rl.models.generation.vllm.vllm_worker_async import (
            VllmAsyncGenerationWorkerImpl,
            _apply_engine_start_settings,
            _AsyncLLMHTTPClient,
        )
        from nemo_rl.telemetry.setup import init_telemetry_worker, shutdown_telemetry

        host: Any = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
        host._init_frontend_state()
        host.cfg = generation_config
        host.routed_experts_dtype = routed_experts_dtype
        host.is_model_owner = True
        host._sparse_refit_receiver = None
        host._reserved_socket = listener
        host._reserved_port = listener.getsockname()[1]
        host._reserved_node_ip = node_ip
        host.llm_async_engine_args = copy.deepcopy(engine_args)
        host.llm_async_engine_args._api_process_rank = index
        engine = None
        engine_config.parallel_config._api_process_rank = index
        try:
            init_telemetry_worker()
            video_config = resolve_vllm_video_config(generation_config)
            if video_config is not None:
                # Spawned video frontends need their own process-local loader registration.
                from nemo_rl.models.generation.vllm.video_utils import (
                    register_torchcodec_vllm_video_loader,
                )

                register_torchcodec_vllm_video_loader(
                    sampling_style=video_config.sampling_style,
                    temporal_patch_size=video_config.temporal_patch_size,
                )
            engine = AsyncLLM(
                vllm_config=engine_config,
                executor_class=Executor.get_class(engine_config),
                log_stats=not engine_args.disable_log_stats,
                log_requests=engine_args.enable_log_requests,
                client_addresses=client_addresses,
                client_count=count,
                client_index=index,
            )
            _apply_engine_start_settings(engine, host.cfg["vllm_cfg"])
            host.llm = engine
            connection.send(("ok", None))

            async def serve() -> None:
                host._engine_loop = asyncio.get_running_loop()
                host._http_engine_client = _AsyncLLMHTTPClient(
                    host.llm,
                    host._engine_loop,
                    flat_logprobs=bool(host.cfg["vllm_cfg"].get("flat_logprobs")),
                )
                while True:
                    name, args = await asyncio.to_thread(connection.recv)
                    result = None
                    if name == "start":
                        host.server_thread, host.base_url, host.http_server = (
                            host._setup_vllm_server()
                        )
                        deadline = time.monotonic() + 60
                        while not host.http_server.started:
                            if (
                                not host.server_thread.is_alive()
                                or time.monotonic() > deadline
                            ):
                                raise RuntimeError("HTTP API server failed to start")
                            await asyncio.sleep(0.05)
                        result = host._peer_control_url
                    elif name == "peers":
                        host.set_generation_cut_peers(args[0])
                    elif name == "capture":
                        if not ray.is_initialized():
                            ray.init(
                                address="auto", namespace=namespace, log_to_driver=False
                            )
                        await host.setup_token_capture(args[0], args[1], **args[2])
                    elif name == "version":
                        await host.set_rollout_weight_version(args[0])
                    elif name == "progress":
                        result = await host.captured_call_progress()
                    elif name == "snapshot":
                        result = host.get_data_plane_snapshot()
                    elif name == "flush":
                        await host.flush_obsolete_generation_cut_rows_async(args[0])
                    elif name == "counts":
                        result = host.get_generation_prefix_counts()
                    elif name == "stop":
                        if host.http_server is not None:
                            host.http_server.should_exit = True
                            assert host.server_thread is not None
                            await asyncio.to_thread(host.server_thread.join, 30)
                        await asyncio.to_thread(shutdown_telemetry)
                        connection.send(("ok", None))
                        return
                    else:
                        raise ValueError(f"Unknown HTTP API command: {name}")
                    connection.send(("ok", result))

            asyncio.run(serve())
        except BaseException as error:
            try:
                connection.send(("error", repr(error)))
            finally:
                raise
        finally:
            shutdown_telemetry()
            if engine is not None:
                engine.shutdown()
            shutdown_prometheus()
            connection.close()
            listener.close()
            if ray.is_initialized():
                ray.shutdown()
