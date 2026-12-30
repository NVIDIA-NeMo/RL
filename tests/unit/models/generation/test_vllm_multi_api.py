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

    async def test_child_error_latches_failure_without_teardown(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 8)
        parent, child = multiprocessing.Pipe()
        process = Mock()
        process.is_alive.side_effect = [True, True, True, False]
        engine = Mock()
        pool.children = [process]
        pool.connections = [parent]
        pool.engine_manager = engine
        child.send(("error", "initialization failed"))
        try:
            with (
                patch.object(
                    pool, "stop_children", wraps=pool.stop_children
                ) as stop_children_spy,
                patch.object(
                    pool, "close_engines", wraps=pool.close_engines
                ) as close_engines_spy,
            ):
                with self.assertRaisesRegex(
                    module.HTTPAPIPoolUnavailableError, "initialization failed"
                ) as failure:
                    await pool.command("capture", {}, "stage", {"top_logprobs": 4})
                stop_children_spy.assert_not_called()
                close_engines_spy.assert_not_called()
            engine.shutdown.assert_not_called()
            process.terminate.assert_not_called()
            self.assertEqual(pool.children, [process])
            self.assertEqual(pool.connections, [parent])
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
            pool.stop_children()
            pool.close_engines()
            pool.stop_children()
            pool.close_engines()
            engine.shutdown.assert_called_once()
            process.terminate.assert_called_once()
            self.assertEqual(pool.children, [])
            self.assertEqual(pool.connections, [])
        finally:
            child.close()

    async def test_command_send_failure_is_non_destructive(self):
        for alive, send_error, cause_type, message in [
            (False, None, None, "exited"),
            (True, BrokenPipeError("closed pipe"), BrokenPipeError, "closed pipe"),
        ]:
            with self.subTest(alive=alive):
                pool = module.MultiAPIServerPool(SimpleNamespace(), 2)
                process = Mock(pid=2345, exitcode=None if alive else -9)
                process.name = "NRL-HTTP-1"
                process.is_alive.return_value = alive
                connection = Mock()
                connection.send.side_effect = send_error
                engine = Mock()
                coordinator = Mock()
                zmq_listeners = Mock()
                pool.children = [process]
                pool.connections = [connection]
                pool.engine_manager = engine
                pool.coordinator = coordinator
                pool._zmq_listeners = zmq_listeners

                with (
                    patch.object(
                        pool, "stop_children", wraps=pool.stop_children
                    ) as stop_children_spy,
                    patch.object(
                        pool, "close_engines", wraps=pool.close_engines
                    ) as close_engines_spy,
                    self.assertRaisesRegex(
                        module.HTTPAPIPoolUnavailableError, message
                    ) as ctx,
                ):
                    await pool.command("version", 10)
                if cause_type is None:
                    self.assertIsNone(ctx.exception.__cause__)
                else:
                    self.assertIsInstance(ctx.exception.__cause__, cause_type)

                stop_children_spy.assert_not_called()
                close_engines_spy.assert_not_called()
                engine.shutdown.assert_not_called()
                coordinator.shutdown.assert_not_called()
                zmq_listeners.cleanup.assert_not_called()
                connection.close.assert_not_called()
                process.terminate.assert_not_called()
                self.assertEqual(pool.children, [process])
                self.assertEqual(pool.connections, [connection])

    async def test_command_mid_send_and_recv_attributes_exited_child_pid(self):
        for phase, error in [
            ("send", BrokenPipeError("broken pipe")),
            ("recv", EOFError("closed pipe")),
        ]:
            with self.subTest(phase=phase):
                pool = module.MultiAPIServerPool(SimpleNamespace(), 2)
                process = Mock(pid=43210, exitcode=-9)
                process.name = "NRL-HTTP-1"
                # Alive before send, exited when diagnosing the transport error.
                process.is_alive.side_effect = [True, False]
                connection = Mock()
                if phase == "send":
                    connection.send.side_effect = error
                else:
                    connection.poll.return_value = True
                    connection.recv.side_effect = error
                pool.children = [process]
                pool.connections = [connection]

                with self.assertRaisesRegex(
                    module.HTTPAPIPoolUnavailableError,
                    r"NRL-HTTP-1.*pid 43210.*-9",
                ) as ctx:
                    await pool.command("version", 10)

                self.assertIs(ctx.exception.__cause__, error)
                self.assertIs(pool._failure, ctx.exception)

    async def test_command_cancellation_latches_failure_without_teardown(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 2)
        process = Mock(pid=1234, exitcode=None)
        process.name = "NRL-HTTP-1"
        process.is_alive.return_value = True
        entered = threading.Event()
        release = threading.Event()

        def blocking_poll(_timeout):
            entered.set()
            release.wait(timeout=5)
            return True

        connection = Mock()
        connection.poll.side_effect = blocking_poll
        connection.recv.return_value = ("ok", None)
        engine_manager = Mock()
        coordinator = Mock()
        zmq_listeners = Mock()
        pool.children = [process]
        pool.connections = [connection]
        pool.engine_manager = engine_manager
        pool.coordinator = coordinator
        pool._zmq_listeners = zmq_listeners

        try:
            with (
                patch.object(
                    pool, "stop_children", wraps=pool.stop_children
                ) as stop_children_spy,
                patch.object(
                    pool, "close_engines", wraps=pool.close_engines
                ) as close_engines_spy,
            ):
                task = asyncio.create_task(pool.command("version", 10))
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                task.cancel()
                with (
                    warnings.catch_warnings(),
                    self.assertRaises(asyncio.CancelledError) as cancelled,
                ):
                    warnings.simplefilter("error", RuntimeWarning)
                    await task

                stop_children_spy.assert_not_called()
                close_engines_spy.assert_not_called()
        finally:
            release.set()

        engine_manager.shutdown.assert_not_called()
        coordinator.shutdown.assert_not_called()
        zmq_listeners.cleanup.assert_not_called()
        process.terminate.assert_not_called()
        self.assertEqual(pool.children, [process])
        self.assertEqual(pool.connections, [connection])
        self.assertIs(pool._failure, cancelled.exception)

        # Subsequent commands must fail fast rather than reading stale replies.
        with self.assertRaises(module.HTTPAPIPoolUnavailableError) as later:
            await pool.command("version", 11)
        self.assertIs(later.exception.__cause__, cancelled.exception)
        connection.send.assert_called_once_with(("version", (10,)))

    async def test_cleanup_is_idempotent_and_allows_repeated_stop(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 2)
        pool.engine_manager = Mock()
        pool.coordinator = Mock()
        engine, coordinator = pool.engine_manager, pool.coordinator
        pool.stop_children()
        pool.close_engines()
        pool.stop_children()
        pool.close_engines()
        engine.shutdown.assert_called_once_with()
        coordinator.shutdown.assert_called_once_with()
        self.assertIsNone(pool._failure)
        self.assertTrue(await pool.stop())
        self.assertTrue(await pool.stop())

    def test_health_detects_an_exited_frontend(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 2)
        pool.children = [
            SimpleNamespace(
                name="NRL-HTTP-1",
                pid=1234,
                exitcode=-9,
                is_alive=lambda: False,
            )
        ]
        with self.assertRaisesRegex(
            module.HTTPAPIPoolUnavailableError, r"NRL-HTTP-1.*pid 1234.*-9"
        ):
            pool.raise_if_unavailable()

    async def test_stop_tolerates_exited_frontend_and_uses_default_timeout(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 3)
        dead_conn = Mock()
        live_conn = Mock()
        pool.children = [
            SimpleNamespace(
                name="NRL-HTTP-1", pid=1234, exitcode=-9, is_alive=lambda: False
            ),
            SimpleNamespace(
                name="NRL-HTTP-2", pid=1235, exitcode=None, is_alive=lambda: True
            ),
        ]
        pool.connections = [dead_conn, live_conn]
        with patch.object(
            pool, "receive_reply", return_value="stopped"
        ) as receive_reply_mock:
            self.assertTrue(await pool.stop())
        dead_conn.send.assert_not_called()
        live_conn.send.assert_called_once_with(("stop", ()))
        receive_reply_mock.assert_called_once_with(live_conn, 15.0)
        self.assertIsNone(pool._failure)
        self.assertTrue(pool._stopping)

    async def test_command_checks_all_children_before_sending(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 3)
        live_process = Mock(pid=1234, exitcode=None)
        live_process.name = "NRL-HTTP-1"
        live_process.is_alive.return_value = True
        dead_process = Mock(pid=1235, exitcode=-9)
        dead_process.name = "NRL-HTTP-2"
        dead_process.is_alive.return_value = False
        live_conn = Mock()
        dead_conn = Mock()
        pool.children = [live_process, dead_process]
        pool.connections = [live_conn, dead_conn]

        with self.assertRaisesRegex(
            module.HTTPAPIPoolUnavailableError, r"NRL-HTTP-2.*pid 1235.*-9"
        ):
            await pool.command("version", 1)

        live_conn.send.assert_not_called()
        dead_conn.send.assert_not_called()
        live_process.terminate.assert_not_called()
        self.assertEqual(pool.children, [live_process, dead_process])
        self.assertEqual(pool.connections, [live_conn, dead_conn])

    async def test_stop_tolerates_send_and_receive_errors(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 4)
        send_fail_conn = Mock()
        send_fail_conn.send.side_effect = BrokenPipeError("broken pipe")
        recv_fail_conn = Mock()
        recv_fail_conn.poll.return_value = True
        recv_fail_conn.recv.side_effect = EOFError("closed pipe")
        ok_conn = Mock()
        ok_conn.poll.return_value = True
        ok_conn.recv.return_value = ("ok", "stopped")
        pool.children = [
            SimpleNamespace(
                name=f"NRL-HTTP-{idx}",
                pid=1234 + idx,
                exitcode=None,
                is_alive=lambda: True,
            )
            for idx in range(1, 4)
        ]
        pool.connections = [send_fail_conn, recv_fail_conn, ok_conn]

        with self.assertLogs(module.__name__, level="WARNING") as logs:
            stopped = await pool.stop()

        self.assertTrue(stopped)
        self.assertTrue(any("closed pipe" in msg for msg in logs.output))
        send_fail_conn.send.assert_called_once_with(("stop", ()))
        recv_fail_conn.send.assert_called_once_with(("stop", ()))
        ok_conn.send.assert_called_once_with(("stop", ()))
        self.assertIsNone(pool._failure)

    async def test_stop_returns_false_immediately_when_command_holds_lock(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 2)
        process = Mock(pid=1234, exitcode=None)
        process.name = "NRL-HTTP-1"
        process.is_alive.return_value = True
        entered = threading.Event()
        release = threading.Event()

        def blocking_poll(_timeout):
            entered.set()
            release.wait(timeout=5)
            return True

        connection = Mock()
        connection.poll.side_effect = blocking_poll
        connection.recv.return_value = ("ok", None)
        pool.children = [process]
        pool.connections = [connection]

        command_task = asyncio.create_task(pool.command("version", 10))
        try:
            self.assertTrue(await asyncio.to_thread(entered.wait, 5))
            self.assertTrue(pool._command_lock.locked())
            self.assertIsNone(pool._failure)

            # Must return False immediately without waiting on _command_lock.
            self.assertFalse(await asyncio.wait_for(pool.stop(), timeout=1.0))
            self.assertTrue(pool._stopping)
            self.assertFalse(command_task.done())
            connection.send.assert_called_once_with(("version", (10,)))
        finally:
            release.set()

        await command_task

        with self.assertRaisesRegex(module.HTTPAPIPoolUnavailableError, "stopping"):
            await pool.command("version", 11)
        connection.send.assert_called_once_with(("version", (10,)))

    async def test_stop_returns_false_immediately_after_failure_latched(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 2)
        process = Mock(pid=1234, exitcode=None)
        process.name = "NRL-HTTP-1"
        process.is_alive.return_value = True
        connection = Mock()
        pool.children = [process]
        pool.connections = [connection]
        pool._failure = module.HTTPAPIPoolUnavailableError("already failed")

        self.assertFalse(await pool.stop())
        self.assertTrue(pool._stopping)
        connection.send.assert_not_called()

    async def test_worker_shutdown_skips_cleanup_rpc_when_pool_stop_returns_false(self):
        from nemo_rl.models.generation.vllm import vllm_worker_async

        worker = object.__new__(vllm_worker_async.VllmAsyncGenerationWorkerImpl)
        pool = module.MultiAPIServerPool(worker, 2)
        pool._failure = module.HTTPAPIPoolUnavailableError("quarantined")
        process = Mock(pid=1234, exitcode=None)
        process.is_alive.side_effect = [True, False]
        connection = Mock()
        engine_manager = Mock()
        pool.children = [process]
        pool.connections = [connection]
        pool.engine_manager = engine_manager

        llm = Mock()
        llm.collective_rpc = AsyncMock()
        llm.shutdown = Mock()

        worker._api_server_pool = pool
        worker.llm = llm
        worker.server_thread = None
        worker._sparse_refit_receiver = None

        with (
            patch.object(
                pool, "stop_children", wraps=pool.stop_children
            ) as stop_children_spy,
            patch.object(
                pool, "close_engines", wraps=pool.close_engines
            ) as close_engines_spy,
            patch.object(vllm_worker_async, "shutdown_telemetry"),
            patch.object(vllm_worker_async.torch.cuda, "empty_cache"),
        ):
            self.assertTrue(await worker.shutdown())

        llm.collective_rpc.assert_not_awaited()
        llm.shutdown.assert_called_once_with()
        stop_children_spy.assert_called()
        close_engines_spy.assert_called_once_with()
        engine_manager.shutdown.assert_called_once_with()
        connection.send.assert_not_called()
        connection.close.assert_called_once_with()
        self.assertIsNone(worker._api_server_pool)
        self.assertIsNone(worker.llm)

    def test_stop_children_terminates_then_kills_all_before_kill_join(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 4)
        events: list[tuple[str, int]] = []

        def make_stubborn_child(idx: int) -> Mock:
            killed = False
            child = Mock(pid=1000 + idx)
            child.name = f"NRL-HTTP-{idx}"
            child.is_alive.side_effect = lambda: not killed
            child.terminate.side_effect = lambda: events.append(("terminate", idx))

            def do_kill() -> None:
                nonlocal killed
                killed = True
                events.append(("kill", idx))

            def do_join(timeout: float | None = None) -> None:
                phase = "kill_join" if killed else "term_join"
                events.append((phase, idx))

            child.kill.side_effect = do_kill
            child.join.side_effect = do_join
            return child

        dead_child = Mock(pid=1003)
        dead_child.name = "NRL-HTTP-3"
        dead_child.is_alive.return_value = False

        children = [make_stubborn_child(1), make_stubborn_child(2), dead_child]
        connections = [Mock(), Mock(), Mock()]
        pool.children = list(children)
        pool.connections = list(connections)

        pool.stop_children()

        dead_child.terminate.assert_not_called()
        dead_child.kill.assert_not_called()
        self.assertEqual(
            events,
            [
                ("terminate", 1),
                ("terminate", 2),
                ("term_join", 1),
                ("term_join", 2),
                ("kill", 1),
                ("kill", 2),
                ("kill_join", 1),
                ("kill_join", 2),
            ],
        )
        for conn in connections:
            conn.close.assert_called_once_with()
        self.assertEqual(pool.children, [])
        self.assertEqual(pool.connections, [])

    def test_close_engines_continues_after_individual_shutdown_errors(self):
        pool = module.MultiAPIServerPool(SimpleNamespace(), 2)
        engine_manager = Mock()
        engine_manager.shutdown.side_effect = RuntimeError("engine shutdown failed")
        coordinator = Mock()
        coordinator.shutdown.side_effect = RuntimeError("coordinator shutdown failed")
        zmq_listeners = Mock()
        pool.engine_manager = engine_manager
        pool.coordinator = coordinator
        pool._zmq_listeners = zmq_listeners

        with self.assertLogs(module.__name__, level="WARNING") as logs:
            pool.close_engines()

        engine_manager.shutdown.assert_called_once_with()
        coordinator.shutdown.assert_called_once_with()
        zmq_listeners.cleanup.assert_called_once_with()
        self.assertIsNone(pool.engine_manager)
        self.assertIsNone(pool.coordinator)
        self.assertIsNone(pool._zmq_listeners)
        self.assertTrue(any("engine shutdown failed" in msg for msg in logs.output))
        self.assertTrue(
            any("coordinator shutdown failed" in msg for msg in logs.output)
        )


if __name__ == "__main__":
    unittest.main()
