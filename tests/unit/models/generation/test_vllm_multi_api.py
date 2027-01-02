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

import asyncio
import importlib.util
import multiprocessing
import pickle
import sys
import threading
import unittest
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

# Import by path to avoid the vLLM package's GPU/Ray worker imports.
MODULE_PATH = (
    Path(__file__).resolve().parents[4] / "nemo_rl/models/generation/vllm/multi_api.py"
)
spec = importlib.util.spec_from_file_location("multi_api_test_target", MODULE_PATH)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class MultiAPITest(unittest.IsolatedAsyncioTestCase):
    def test_engine_listener_handoff_and_cleanup(self):
        for queue_limit, fail_start in [(None, False), (32, False), (32, True)]:
            with self.subTest(queue_limit=queue_limit, fail_start=fail_start):
                owner = SimpleNamespace(
                    cfg={},
                    _reserved_socket=Mock(),
                    _reserved_node_ip="localhost",
                    routed_experts_dtype="int32",
                )
                pool = module.MultiAPIServerPool(owner, 2)
                config = SimpleNamespace(
                    parallel_config=SimpleNamespace(
                        data_parallel_size=1, data_parallel_backend="mp"
                    ),
                    scheduler_config=SimpleNamespace(max_num_queued_reqs=queue_limit),
                )
                engine_args = SimpleNamespace(
                    create_engine_config=Mock(return_value=config),
                    disable_log_stats=False,
                    enable_log_requests=False,
                )
                listeners = Mock(
                    inputs=[Mock(), Mock()],
                    outputs=[Mock(), Mock()],
                    addresses=SimpleNamespace(
                        inputs=["ipc://input0", "ipc://input1"],
                        outputs=["ipc://output0", "ipc://output1"],
                    ),
                )
                launch = SimpleNamespace(
                    engine_manager=Mock(), coordinator=None, tensor_queue=object()
                )

                @contextmanager
                def launch_engines(cfg, executor, log_stats, addresses):
                    self.assertIs(cfg, config)
                    self.assertIs(addresses, listeners.addresses)
                    yield launch

                context = Mock()
                parent, child = Mock(), Mock()
                context.Pipe.return_value = parent, child
                parent.recv.return_value = ("ok", None)
                if fail_start:
                    context.Process.return_value.start.side_effect = OSError(
                        "spawn failed"
                    )
                make_engine = Mock(return_value=Mock())
                bind_listeners = Mock(return_value=listeners)
                modules = {
                    "ray": SimpleNamespace(
                        get_runtime_context=lambda: SimpleNamespace(namespace="test")
                    ),
                    "prometheus_client": SimpleNamespace(values=Mock()),
                    "vllm.v1.engine.admission_control": SimpleNamespace(
                        SharedAdmissionStats=SimpleNamespace(
                            num_counters=lambda count: count * 8
                        )
                    ),
                    "vllm.v1.engine.async_llm": SimpleNamespace(AsyncLLM=make_engine),
                    "vllm.v1.engine.utils": SimpleNamespace(
                        bind_engine_zmq_listeners=bind_listeners,
                        launch_core_engines=launch_engines,
                    ),
                    "vllm.v1.executor.abstract": SimpleNamespace(
                        Executor=SimpleNamespace(get_class=lambda cfg: object)
                    ),
                    "vllm.v1.metrics": SimpleNamespace(reader=SimpleNamespace()),
                    "vllm.v1.metrics.prometheus": SimpleNamespace(
                        get_prometheus_registry=Mock(),
                        setup_multiprocess_prometheus=Mock(),
                    ),
                }
                with (
                    patch.dict(sys.modules, modules),
                    patch.dict(module.os.environ),
                    patch.object(
                        module.multiprocessing, "get_context", return_value=context
                    ),
                ):
                    if fail_start:
                        with self.assertRaisesRegex(OSError, "spawn failed"):
                            pool.create_engine(engine_args, [])
                        listeners.cleanup.assert_called_once_with()
                        launch.engine_manager.shutdown.assert_called_once_with()
                        make_engine.assert_not_called()
                        pool.close_engines()
                        listeners.cleanup.assert_called_once_with()
                        continue
                    self.assertIs(
                        pool.create_engine(engine_args, []), make_engine.return_value
                    )
                bind_listeners.assert_called_once_with(config, 2)
                child_addresses = context.Process.call_args.kwargs["args"][4]
                owner_addresses = make_engine.call_args.kwargs["client_addresses"]
                for index, addresses in enumerate([owner_addresses, child_addresses]):
                    self.assertIs(
                        addresses["input_listener"], listeners.inputs[index].socket
                    )
                    self.assertIs(
                        addresses["output_listener"], listeners.outputs[index].socket
                    )
                    self.assertIs(addresses["tensor_queue"], launch.tensor_queue)
                listeners.inputs[1].close.assert_called_once_with()
                listeners.outputs[1].close.assert_called_once_with()
                listeners.inputs[0].close.assert_not_called()
                listeners.outputs[0].close.assert_not_called()
                if queue_limit is None:
                    context.RawArray.assert_not_called()
                    self.assertNotIn("mp_admission_counters", owner_addresses)
                    self.assertNotIn("mp_admission_counters", child_addresses)
                else:
                    context.RawArray.assert_called_once_with("q", 16)
                    self.assertIs(
                        owner_addresses["mp_admission_counters"],
                        context.RawArray.return_value,
                    )
                    self.assertIs(
                        child_addresses["mp_admission_counters"],
                        context.RawArray.return_value,
                    )
                self.assertEqual(launch.watched_frontend_processes, pool.children)
                listeners.cleanup.assert_not_called()
                make_engine.return_value.shutdown()
                pool.stop_children()
                pool.close_engines()
                pool.close_engines()
                listeners.cleanup.assert_called_once_with()
                launch.engine_manager.shutdown.assert_called_once_with()

    def test_spawn_target_does_not_capture_pool(self):
        pool = module.MultiAPIServerPool(threading.Lock(), 2)
        with patch.dict(sys.modules, {module.__name__: module}):
            pickle.loads(pickle.dumps(pool.run_api_process))

    async def test_spawned_host_preserves_frontend_settings(self):
        # Exercise child initialization without constructing a GPU worker.
        for dtype, video_config in [
            ("int16", None),
            (
                "int32",
                SimpleNamespace(sampling_style="nemotron_vl", temporal_patch_size=2),
            ),
        ]:
            hosts = []
            lifecycle = Mock()
            init_telemetry = Mock()
            shutdown_telemetry = Mock()
            lifecycle.attach_mock(init_telemetry, "init")
            lifecycle.attach_mock(shutdown_telemetry, "flush")

            class Host:
                def _init_frontend_state(self):
                    self.http_server = None
                    self.setup_token_capture = AsyncMock()
                    lifecycle.attach_mock(self.setup_token_capture, "capture")
                    self.set_rollout_weight_version = AsyncMock()
                    self.captured_call_progress = AsyncMock(
                        return_value={"weight_version": 10, "calls": [["child", 20]]}
                    )
                    self.get_data_plane_snapshot = Mock(return_value={"calls": 3})
                    self.set_generation_cut_peers = Mock()
                    self._setup_vllm_server = Mock(side_effect=self._start_server)
                    self.flush_obsolete_generation_cut_rows_async = AsyncMock()
                    self.get_generation_prefix_counts = Mock(
                        return_value={"restored_calls": 2}
                    )
                    hosts.append(self)

                def _start_server(self):
                    self._peer_control_url = "http://127.0.0.1:2"
                    return Mock(), "http://localhost:8100/v1", Mock(started=True)

            engine = Mock()
            register_video_loader = Mock()

            def make_engine(**kwargs):
                if video_config is not None:
                    register_video_loader.assert_called_once_with(
                        sampling_style="nemotron_vl", temporal_patch_size=2
                    )
                return engine

            connection = Mock()
            lifecycle.attach_mock(connection.send, "send")
            connection.recv.side_effect = [
                ("start", ()),
                ("peers", (["http://127.0.0.1:1", "http://127.0.0.1:2"],)),
                (
                    "capture",
                    (
                        {"impl": "transfer_queue"},
                        "stage",
                        {
                            "capture_media": True,
                            "top_logprobs": 4,
                            "generation_prefix_cuts_enabled": True,
                            "generation_cut_control_token": "control-token",
                            "generation_cut_control_timeout_s": 30.0,
                            "prefix_write_max_rows": 256,
                            "prefix_write_max_tokens": 4_194_304,
                            "prefix_writers": 1,
                            "prefix_read_max_rows": 1,
                        },
                    ),
                ),
                ("version", (10,)),
                ("progress", ()),
                ("snapshot", ()),
                ("flush", (3,)),
                ("counts", ()),
                ("stop", ()),
            ]
            listener = Mock()
            listener.getsockname.return_value = ("localhost", 8100)
            http_client = Mock()
            apply_engine_start_settings = Mock()
            modules = {
                "ray": SimpleNamespace(is_initialized=lambda: False, init=Mock()),
                "nemo_rl.models.generation.vllm.config": SimpleNamespace(
                    resolve_vllm_video_config=Mock(return_value=video_config)
                ),
                "nemo_rl.models.generation.vllm.video_utils": SimpleNamespace(
                    register_torchcodec_vllm_video_loader=register_video_loader
                ),
                "vllm.v1.engine.async_llm": SimpleNamespace(
                    AsyncLLM=Mock(side_effect=make_engine)
                ),
                "vllm.v1.executor.abstract": SimpleNamespace(
                    Executor=SimpleNamespace(get_class=lambda cfg: object)
                ),
                "vllm.v1.metrics.prometheus": SimpleNamespace(
                    shutdown_prometheus=Mock()
                ),
                "nemo_rl.models.generation.vllm.vllm_worker_async": SimpleNamespace(
                    VllmAsyncGenerationWorkerImpl=Host,
                    _AsyncLLMHTTPClient=http_client,
                    _apply_engine_start_settings=apply_engine_start_settings,
                ),
                "nemo_rl.telemetry.setup": SimpleNamespace(
                    init_telemetry_worker=init_telemetry,
                    shutdown_telemetry=shutdown_telemetry,
                ),
            }
            with patch.dict(sys.modules, modules):
                await asyncio.to_thread(
                    module.MultiAPIServerPool.run_api_process,
                    connection,
                    {
                        "vllm_cfg": {
                            "flat_logprobs": True,
                            "output_loop_yield_budget_ms": 20,
                        }
                    },
                    SimpleNamespace(disable_log_stats=False, enable_log_requests=False),
                    SimpleNamespace(parallel_config=SimpleNamespace()),
                    {},
                    count=8,
                    index=1,
                    listener=listener,
                    node_ip="localhost",
                    namespace="test",
                    routed_experts_dtype=dtype,
                )
            self.assertEqual(hosts[0].routed_experts_dtype, dtype)
            self.assertEqual(connection.send.call_args_list[0].args, (("ok", None),))
            if video_config is None:
                register_video_loader.assert_not_called()
            self.assertTrue(http_client.call_args.kwargs["flat_logprobs"])
            apply_engine_start_settings.assert_called_once_with(
                engine, hosts[0].cfg["vllm_cfg"]
            )
            hosts[0].set_generation_cut_peers.assert_called_once_with(
                ["http://127.0.0.1:1", "http://127.0.0.1:2"]
            )
            hosts[0].setup_token_capture.assert_awaited_once_with(
                {"impl": "transfer_queue"},
                "stage",
                capture_media=True,
                top_logprobs=4,
                generation_prefix_cuts_enabled=True,
                generation_cut_control_token="control-token",
                generation_cut_control_timeout_s=30.0,
                prefix_write_max_rows=256,
                prefix_write_max_tokens=4_194_304,
                prefix_writers=1,
                prefix_read_max_rows=1,
            )
            hosts[0].flush_obsolete_generation_cut_rows_async.assert_awaited_once_with(
                3
            )
            hosts[0].get_generation_prefix_counts.assert_called_once_with()
            hosts[0].set_rollout_weight_version.assert_awaited_once_with(10)
            hosts[0].captured_call_progress.assert_awaited_once_with()
            hosts[0].get_data_plane_snapshot.assert_called_once_with()
            init_telemetry.assert_called_once_with()
            self.assertLess(
                lifecycle.mock_calls.index(call.init()),
                lifecycle.mock_calls.index(
                    call.capture(
                        {"impl": "transfer_queue"},
                        "stage",
                        capture_media=True,
                        top_logprobs=4,
                        generation_prefix_cuts_enabled=True,
                        generation_cut_control_token="control-token",
                        generation_cut_control_timeout_s=30.0,
                        prefix_write_max_rows=256,
                        prefix_write_max_tokens=4_194_304,
                        prefix_writers=1,
                        prefix_read_max_rows=1,
                    )
                ),
            )
            self.assertEqual(
                lifecycle.mock_calls[-3:],
                [call.flush(), call.send(("ok", None)), call.flush()],
            )
            self.assertEqual(
                [call.args[0] for call in connection.send.call_args_list],
                [
                    ("ok", None),
                    ("ok", "http://127.0.0.1:2"),
                    ("ok", None),
                    ("ok", None),
                    ("ok", None),
                    ("ok", {"weight_version": 10, "calls": [["child", 20]]}),
                    ("ok", {"calls": 3}),
                    ("ok", None),
                    ("ok", {"restored_calls": 2}),
                    ("ok", None),
                ],
            )
            engine.shutdown.assert_called_once()
            listener.close.assert_called_once()

    def test_reply_error_and_timeout(self):
        parent, child = multiprocessing.Pipe()
        try:
            child.send(("error", "capture failed"))
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                module.MultiAPIServerPool.receive_reply(parent, 0.1)
            with self.assertRaises(TimeoutError):
                module.MultiAPIServerPool.receive_reply(parent, 0.01)
        finally:
            parent.close()
            child.close()

    async def test_fanout_capture_and_version_acknowledgements(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 8)
        peers = []
        for _ in range(7):
            parent, child = multiprocessing.Pipe()
            pool.connections.append(parent)
            pool.children.append(Mock(is_alive=Mock(return_value=True)))
            peers.append(child)
        try:
            for name, args in [
                ("capture", ({"impl": "transfer_queue"}, "stage", {"top_logprobs": 4})),
                ("version", (10,)),
            ]:
                task = asyncio.create_task(pool.command(name, *args))
                await asyncio.sleep(0.01)
                self.assertFalse(task.done())
                for peer in peers:
                    self.assertEqual(peer.recv(), (name, args))
                    peer.send(("ok", None))
                await task
        finally:
            for connection in pool.connections + peers:
                connection.close()

    async def test_queries_preserve_child_reply_order(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 3)
        peers = []
        for _ in range(2):
            parent, child = multiprocessing.Pipe()
            pool.connections.append(parent)
            pool.children.append(Mock(is_alive=Mock(return_value=True)))
            peers.append(child)
        try:
            for name, replies in [
                (
                    "progress",
                    [None, {"weight_version": 4, "calls": [["child", 30]]}],
                ),
                ("snapshot", [{"calls": 2}, {"calls": 3}]),
            ]:
                task = asyncio.create_task(pool.command(name))
                await asyncio.sleep(0.01)
                for peer in peers:
                    self.assertEqual(peer.recv(), (name, ()))
                for peer, reply in reversed(list(zip(peers, replies))):
                    peer.send(("ok", reply))
                self.assertEqual(await task, replies)
        finally:
            for connection in pool.connections + peers:
                connection.close()

    @staticmethod
    def _make_child(
        idx: int = 1,
        *,
        alive: bool = True,
        pid: int | None = None,
        exitcode: int | None = None,
    ) -> Mock:
        process = Mock(
            pid=1000 + idx if pid is None else pid,
            exitcode=exitcode if exitcode is not None else (None if alive else -9),
        )
        process.name = f"NRL-HTTP-{idx}"
        process.is_alive.return_value = alive
        return process

    def _make_pool(self, *, children=None, with_engines: bool = False):
        if children is None:
            children = [(self._make_child(1), Mock())]
        pool = module.MultiAPIServerPool(SimpleNamespace(), len(children) + 1)
        pool.children = [process for process, _ in children]
        pool.connections = [connection for _, connection in children]
        if with_engines:
            pool.engine_manager = Mock()
            pool.coordinator = Mock()
            pool._zmq_listeners = Mock()
        return pool

    @contextmanager
    def _make_blocking_pool(self, *, with_engines: bool = False):
        entered = threading.Event()
        release = threading.Event()

        def blocking_poll(_timeout):
            entered.set()
            release.wait(timeout=5)
            return True

        connection = Mock()
        connection.poll.side_effect = blocking_poll
        connection.recv.return_value = ("ok", None)
        pool = self._make_pool(
            children=[(self._make_child(1, pid=1234), connection)],
            with_engines=with_engines,
        )
        try:
            yield pool, entered, release
        finally:
            release.set()

    def _assert_pool_intact(self, pool, children, connections) -> None:
        self.assertIsNotNone(pool._failure)
        self.assertIsNotNone(pool.engine_manager)
        self.assertIsNotNone(pool.coordinator)
        self.assertIsNotNone(pool._zmq_listeners)
        pool.engine_manager.shutdown.assert_not_called()
        pool.coordinator.shutdown.assert_not_called()
        pool._zmq_listeners.cleanup.assert_not_called()
        for process in children:
            process.terminate.assert_not_called()
            process.kill.assert_not_called()
        for connection in connections:
            if isinstance(connection, Mock):
                connection.close.assert_not_called()
        self.assertEqual(pool.children, list(children))
        self.assertEqual(pool.connections, list(connections))

    async def test_child_error_latches_failure_without_teardown(self):
        parent, child = multiprocessing.Pipe()
        process = self._make_child(1)
        pool = self._make_pool(children=[(process, parent)], with_engines=True)
        child.send(("error", "initialization failed"))
        try:
            with self.assertRaisesRegex(
                module.HTTPAPIPoolUnavailableError, "initialization failed"
            ) as failure:
                await pool.command("capture", {}, "stage", {"top_logprobs": 4})
            self.assertEqual(child.recv()[0], "capture")
            self._assert_pool_intact(pool, [process], [parent])
            self.assertIsInstance(failure.exception.__cause__, RuntimeError)
            self.assertIs(pool._failure, failure.exception)
            for name, args in [
                ("version", (10,)),
                ("capture", ({}, "stage", {"top_logprobs": 4})),
            ]:
                with self.assertRaisesRegex(
                    module.HTTPAPIPoolUnavailableError, "initialization failed"
                ) as later:
                    await pool.command(name, *args)
                self.assertIs(later.exception, failure.exception)
                self.assertIs(later.exception.__cause__, failure.exception.__cause__)
            self.assertFalse(await pool.stop())
            self.assertTrue(pool._stopping)
            self.assertFalse(child.poll())
        finally:
            parent.close()
            child.close()

    async def test_command_send_failure_is_non_destructive(self):
        cases = [
            (
                "send_error_alive",
                [True, True],
                "send",
                BrokenPipeError("closed pipe"),
                "closed pipe",
            ),
            (
                "send_error_exited",
                [True, False],
                "send",
                BrokenPipeError("broken pipe"),
                r"NRL-HTTP-1.*pid 2345.*-9",
            ),
            (
                "recv_error_exited",
                [True, False],
                "recv",
                EOFError("closed pipe"),
                r"NRL-HTTP-1.*pid 2345.*-9",
            ),
        ]
        for label, alive_seq, phase, error, pattern in cases:
            with self.subTest(case=label):
                exited = not alive_seq[-1]
                process = self._make_child(1, pid=2345, exitcode=-9 if exited else None)
                process.is_alive.side_effect = alive_seq
                connection = Mock()
                if phase == "send":
                    connection.send.side_effect = error
                else:
                    connection.poll.return_value = True
                    connection.recv.side_effect = error
                pool = self._make_pool(
                    children=[(process, connection)], with_engines=True
                )

                with self.assertRaisesRegex(
                    module.HTTPAPIPoolUnavailableError, pattern
                ) as ctx:
                    await pool.command("version", 10)

                self.assertIs(ctx.exception.__cause__, error)
                self.assertIs(pool._failure, ctx.exception)
                self._assert_pool_intact(pool, [process], [connection])

    async def test_command_cancellation_latches_failure_without_teardown(self):
        with self._make_blocking_pool(with_engines=True) as (pool, entered, _release):
            process, connection = pool.children[0], pool.connections[0]
            task = asyncio.create_task(pool.command("version", 10))
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            task.cancel()
            with (
                warnings.catch_warnings(),
                self.assertRaises(asyncio.CancelledError) as cancelled,
            ):
                warnings.simplefilter("error", RuntimeWarning)
                await task

        self._assert_pool_intact(pool, [process], [connection])
        self.assertIs(pool._failure, cancelled.exception)

        # Subsequent commands must fail fast rather than reading stale replies.
        with self.assertRaises(module.HTTPAPIPoolUnavailableError) as later:
            await pool.command("version", 11)
        self.assertIs(later.exception.__cause__, cancelled.exception)
        connection.send.assert_called_once_with(("version", (10,)))

    async def test_cleanup_is_idempotent_and_allows_repeated_stop(self):
        pool = self._make_pool(children=[], with_engines=True)
        engine, coordinator, zmq_listeners = (
            pool.engine_manager,
            pool.coordinator,
            pool._zmq_listeners,
        )
        engine.shutdown.side_effect = RuntimeError("engine shutdown failed")
        coordinator.shutdown.side_effect = RuntimeError("coordinator shutdown failed")
        zmq_listeners.cleanup.side_effect = RuntimeError("zmq cleanup failed")

        pool.stop_children()
        pool.close_engines()
        self.assertIsNone(pool.engine_manager)
        self.assertIsNone(pool.coordinator)
        self.assertIsNone(pool._zmq_listeners)
        pool.stop_children()
        pool.close_engines()
        engine.shutdown.assert_called_once_with()
        coordinator.shutdown.assert_called_once_with()
        zmq_listeners.cleanup.assert_called_once_with()
        self.assertIsNone(pool._failure)
        self.assertTrue(await pool.stop())
        self.assertTrue(await pool.stop())

    async def test_command_checks_all_children_before_sending(self):
        live_process = self._make_child(1, pid=1234)
        dead_process = self._make_child(2, alive=False, pid=1235)
        live_conn, dead_conn = Mock(), Mock()
        pool = self._make_pool(
            children=[(live_process, live_conn), (dead_process, dead_conn)],
            with_engines=True,
        )

        with self.assertRaisesRegex(
            module.HTTPAPIPoolUnavailableError, r"NRL-HTTP-2.*pid 1235.*-9"
        ):
            await pool.command("version", 1)

        live_conn.send.assert_not_called()
        dead_conn.send.assert_not_called()
        self._assert_pool_intact(
            pool, [live_process, dead_process], [live_conn, dead_conn]
        )

    async def test_stop_tolerates_send_and_receive_errors(self):
        dead_conn = Mock()
        send_fail_conn = Mock()
        send_fail_conn.send.side_effect = BrokenPipeError("broken pipe")
        recv_fail_conn = Mock()
        recv_fail_conn.poll.return_value = True
        recv_fail_conn.recv.side_effect = EOFError("closed pipe")
        ok_conn = Mock()
        ok_conn.poll.return_value = True
        ok_conn.recv.return_value = ("ok", "stopped")
        pool = self._make_pool(
            children=[
                (self._make_child(1, alive=False), dead_conn),
                (self._make_child(2), send_fail_conn),
                (self._make_child(3), recv_fail_conn),
                (self._make_child(4), ok_conn),
            ]
        )

        self.assertTrue(await pool.stop())

        dead_conn.send.assert_not_called()
        for conn in (send_fail_conn, recv_fail_conn, ok_conn):
            conn.send.assert_called_once_with(("stop", ()))
        dead_conn.recv.assert_not_called()
        send_fail_conn.recv.assert_not_called()
        recv_fail_conn.recv.assert_called_once_with()
        ok_conn.recv.assert_called_once_with()
        self.assertIsNone(pool._failure)
        self.assertTrue(pool._stopping)

    async def test_stop_returns_false_immediately_when_command_holds_lock(self):
        with self._make_blocking_pool() as (pool, entered, _release):
            connection = pool.connections[0]
            command_task = asyncio.create_task(pool.command("version", 10))
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            self.assertTrue(pool._command_lock.locked())
            self.assertIsNone(pool._failure)

            # Must return False immediately without waiting on _command_lock.
            self.assertFalse(await asyncio.wait_for(pool.stop(), timeout=1.0))
            self.assertTrue(pool._stopping)
            self.assertFalse(command_task.done())
            connection.send.assert_called_once_with(("version", (10,)))

        await command_task

        with self.assertRaisesRegex(module.HTTPAPIPoolUnavailableError, "stopping"):
            await pool.command("version", 11)
        connection.send.assert_called_once_with(("version", (10,)))

    def test_stop_children_terminates_then_kills_all_before_kill_join(self):
        kill_phase: list[str] = []

        def make_stubborn(idx: int) -> Mock:
            killed = False
            child = self._make_child(idx)
            child.is_alive.side_effect = lambda: not killed

            def do_kill() -> None:
                nonlocal killed
                killed = True
                kill_phase.append("kill")

            child.kill.side_effect = do_kill
            child.join.side_effect = lambda timeout=None: (
                kill_phase.append("join") if killed else None
            )
            return child

        stubborn = [make_stubborn(1), make_stubborn(2)]
        dead = self._make_child(3, alive=False)
        connections = [Mock(), Mock(), Mock()]
        pool = self._make_pool(children=list(zip([*stubborn, dead], connections)))
        pool.stop_children()

        dead.terminate.assert_not_called()
        dead.kill.assert_not_called()
        for child in stubborn:
            child.terminate.assert_called_once_with()
            child.kill.assert_called_once_with()
        self.assertEqual(kill_phase, ["kill", "kill", "join", "join"])
        for conn in connections:
            conn.close.assert_called_once_with()
        self.assertEqual(pool.children, [])
        self.assertEqual(pool.connections, [])

    async def test_command_settles_sibling_replies_before_raising(self):
        orig_receive_reply = module.MultiAPIServerPool.receive_reply
        real_to_thread = asyncio.to_thread

        for case in ("recv_error", "partial_send_error"):
            with self.subTest(case=case):
                sibling_entered = threading.Event()
                child2_done = asyncio.Event()
                parent1, child1 = multiprocessing.Pipe()
                pipes_to_close = [parent1, child1]
                child2 = None
                if case == "recv_error":
                    parent2, child2 = multiprocessing.Pipe()
                    pipes_to_close.extend([parent2, child2])
                    child2.send(("error", "child 2 failed"))
                    expected_pattern = "child 2 failed"
                    expected_cause = RuntimeError
                else:
                    parent2 = Mock()
                    parent2.send.side_effect = BrokenPipeError("broken pipe")
                    expected_pattern = "broken pipe"
                    expected_cause = BrokenPipeError

                pool = self._make_pool(
                    children=[
                        (self._make_child(1, pid=1234), parent1),
                        (self._make_child(2, pid=1235), parent2),
                    ],
                    with_engines=True,
                )

                def tracked_receive_reply(connection, timeout=600):
                    if connection is parent1:
                        sibling_entered.set()
                    return orig_receive_reply(connection, timeout)

                async def tracked_to_thread(func, *args, **kwargs):
                    try:
                        return await real_to_thread(func, *args, **kwargs)
                    finally:
                        if args and args[0] is parent2:
                            child2_done.set()

                task = None
                try:
                    with (
                        patch.object(
                            pool, "receive_reply", side_effect=tracked_receive_reply
                        ),
                        patch.object(
                            module.asyncio, "to_thread", side_effect=tracked_to_thread
                        ),
                    ):
                        task = asyncio.create_task(pool.command("flush", 1))
                        self.assertTrue(await real_to_thread(sibling_entered.wait, 5))
                        if case == "recv_error":
                            await asyncio.wait_for(child2_done.wait(), timeout=5)
                            loop = asyncio.get_running_loop()
                            for _ in range(2):
                                turn = loop.create_future()
                                loop.call_soon(turn.set_result, None)
                                await turn
                            assert child2 is not None
                            self.assertEqual(child2.recv(), ("flush", (1,)))

                        self.assertEqual(child1.recv(), ("flush", (1,)))
                        self.assertFalse(task.done())
                        child1.send(("ok", None))

                        with self.assertRaisesRegex(
                            module.HTTPAPIPoolUnavailableError, expected_pattern
                        ) as failure:
                            await asyncio.wait_for(task, timeout=5)

                    self.assertIsInstance(failure.exception.__cause__, expected_cause)
                    self.assertIs(pool._failure, failure.exception)
                finally:
                    for pipe in pipes_to_close:
                        pipe.close()
                    if task is not None and not task.done():
                        task.cancel()
                        try:
                            await task
                        except BaseException:
                            pass

    async def test_raise_if_unavailable_latches_dead_child_for_stop(self):
        live_process = self._make_child(1, pid=1234)
        dead_process = self._make_child(2, alive=False, pid=1235)
        live_conn, dead_conn = Mock(), Mock()
        pool = self._make_pool(
            children=[(live_process, live_conn), (dead_process, dead_conn)],
            with_engines=True,
        )

        with self.assertRaisesRegex(
            module.HTTPAPIPoolUnavailableError, r"NRL-HTTP-2.*pid 1235.*-9"
        ) as failure:
            pool.raise_if_unavailable()

        self.assertIs(pool._failure, failure.exception)
        self.assertFalse(await pool.stop())
        self.assertTrue(pool._stopping)
        live_conn.send.assert_not_called()
        dead_conn.send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
