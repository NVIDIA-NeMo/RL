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

"""A replacement engine joins the router only after its refit commits.

Real SGLang (one engine, TP=1), router, health monitor and disaggregated weight
synchronizer. The trainer is one NCCL rank on a second GPU, using the Megatron
worker's ``nemo_rl.models.policy.utils`` NCCL helpers. Its Qwen3-0.6B has the
final norm zeroed, so its greedy text differs from the checkpoint's.

A gate holds the trainer at the start of the refit's connect, after the
replacement booted on checkpoint weights and before generation is paused: the
window in which a routed request would get the wrong weights. With one engine,
a routed request either reaches the replacement or finds no worker, so the
router's answer shows whether it was admitted.
"""

import asyncio
import contextlib
import gc
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import ray
import requests
import torch
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration
from nemo_rl.utils.venvs import make_actor_runtime_env
from nemo_rl.weight_sync.sglang_weight_synchronizer import (
    SGLangDisaggregatedWeightSynchronizer,
)
from tests.unit.models.generation.sglang.fault_injection import (
    kill_server_process_tree,
)

from .helpers import MODEL_PATH

pytestmark = pytest.mark.sglang

PAD_TOKEN_ID = 151643
EOS_TOKEN_ID = 151645
CHECK_INTERVAL = 2
CHECK_TIMEOUT = 30
DETECT_TIMEOUT = 300
PROMPT = "The capital of France is"
SGLANG_WORKER = "nemo_rl.models.generation.sglang.sglang_worker.SGLangGenerationWorker"


def _cfg() -> dict:
    return {
        "backend": "sglang",
        "model_name": MODEL_PATH,
        "model_path": MODEL_PATH,
        "tokenizer": {"name": MODEL_PATH},
        "dtype": "bfloat16",
        "max_new_tokens": 8,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": None,
        "stop_token_ids": [EOS_TOKEN_ID],
        "stop_strings": None,
        "_pad_token_id": PAD_TOKEN_ID,
        "sglang_cfg": {
            "model_path": MODEL_PATH,
            "dtype": "bfloat16",
            "random_seed": 42,
            "context_length": 4096,
            "log_level": "info",
            "skip_server_warmup": True,
            "tp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "ep_size": 1,
            "disable_cuda_graph": True,
            "cuda_graph_backend_prefill": "disabled",
            "mem_fraction_static": 0.4,
            "quantization": {"scheme": "bf16"},
            "sglang_server_config": {
                "num_gpus": 1,
                "num_gpus_per_engine": 1,
                "needs_offload": False,
                "cpu_weight_backup": False,
                "sglang_server_concurrency": 64,
                "pause_generation_mode": "retract",
            },
            "sglang_router_config": {
                "sglang_router_ip": None,
                "sglang_router_port": None,
            },
            "sglang_fault_tolerance_config": {
                "use_fault_tolerance": True,
                "rollout_health_check_interval": CHECK_INTERVAL,
                "rollout_health_check_timeout": CHECK_TIMEOUT,
                "rollout_health_check_first_wait": 0,
                "rollout_max_restart_attempts": 4,
            },
        },
        "sglang_kwargs": {},
    }


@ray.remote(num_cpus=0, num_gpus=0)  # pragma: no cover
class _Gate:
    """Holds the trainer at one point of a refit until the test releases it."""

    def __init__(self):
        self._armed = False
        self._reached = asyncio.Event()
        self._released = asyncio.Event()

    def arm(self) -> None:
        self._armed = True
        self._reached.clear()
        self._released.clear()

    async def pass_through(self) -> None:
        if not self._armed:
            return
        self._armed = False
        self._reached.set()
        await self._released.wait()

    async def wait_reached(self) -> None:
        await self._reached.wait()

    def release(self) -> None:
        self._released.set()


@ray.remote(num_gpus=1)  # pragma: no cover
class _NcclTrainer:
    """Trainer rank 0 for the SGLang NCCL refit, holding Qwen3-0.6B in HF form."""

    def __init__(self, gate):
        from transformers import AutoModelForCausalLM

        self._gate = gate
        self._model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH, dtype=torch.bfloat16
        ).cuda()
        # Trainer weights that greedy decoding tells apart from the checkpoint.
        with torch.no_grad():
            self._model.model.norm.weight.zero_()
        self._group = None
        self._engines: list = []
        self._group_name = "nemo_rl_sglang"
        self._weight_version = 0

    def connect_sglang_rollout_engines_distributed(
        self, *, rollout_engines, engine_gpu_counts, group_name=None
    ) -> None:
        from nemo_rl.models.policy.utils import (
            connect_rollout_engines_from_distributed,
            disconnect_rollout_engines_from_distributed,
        )

        ray.get(self._gate.pass_through.remote())
        if self._group is not None:
            disconnect_rollout_engines_from_distributed(
                group_name=self._group_name,
                model_update_group=self._group,
                rollout_engines=self._engines,
            )
        self._group = connect_rollout_engines_from_distributed(
            group_name=self._group_name,
            rollout_engines=list(rollout_engines),
            engine_gpu_counts=list(engine_gpu_counts),
        )
        self._engines = list(rollout_engines)

    def update_weights_to_sglang_distributed(
        self,
        *,
        rollout_engines,
        rollout_engine_lock,
        buffer_size_bytes,
        target_precision,
        sglang_quantization_cfg,
    ) -> None:
        from nemo_rl.models.policy.utils import (
            broadcast_hf_buckets_via_distributed_impl,
        )

        self._weight_version += 1
        named = [(name, p.detach()) for name, p in self._model.named_parameters()]
        broadcast_hf_buckets_via_distributed_impl(
            bucket_iterator=iter([named]),
            rollout_engines=list(rollout_engines),
            rollout_engine_lock=rollout_engine_lock,
            group_name=self._group_name,
            model_update_group=self._group,
            weight_version=self._weight_version,
        )


class _Policy:
    """The policy methods the disaggregated synchronizer calls."""

    def __init__(self, trainer):
        self._trainer = trainer

    def connect_sglang_rollout_engines_distributed(self, **kwargs) -> None:
        ray.get(
            self._trainer.connect_sglang_rollout_engines_distributed.remote(**kwargs)
        )

    def update_weights_to_sglang_distributed(self, **kwargs) -> list:
        return [self._trainer.update_weights_to_sglang_distributed.remote(**kwargs)]

    def get_free_memory_bytes(self) -> int:
        return 8 << 30


def _router_urls(gen: SGLangGeneration) -> set[str]:
    response = requests.get(
        f"http://{gen.router_ip}:{gen.router_port}/workers", timeout=CHECK_TIMEOUT
    )
    response.raise_for_status()
    return {worker["url"] for worker in response.json()["workers"]}


def _post_greedy(url: str) -> requests.Response:
    return requests.post(
        f"{url}/generate",
        json={
            "text": PROMPT,
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 8},
        },
        timeout=120,
    )


def _greedy_text(url: str) -> str:
    response = _post_greedy(url)
    response.raise_for_status()
    return response.json()["text"]


def _router_url(gen: SGLangGeneration) -> str:
    return f"http://{gen.router_ip}:{gen.router_port}"


@pytest.fixture(scope="module")
def fleet():
    """A committed, monitored fleet: the first refit has run before any test.

    Also records what the router listed before that refit, and the greedy text
    of checkpoint and trainer weights.
    """
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    if ray.cluster_resources().get("GPU", 0) < 2:
        pytest.skip("needs 2 GPUs: 1 engine and 1 trainer")
    cluster = RayVirtualCluster(
        bundle_ct_per_node_list=[1],
        use_gpus=True,
        max_colocated_worker_groups=1,
        num_gpus_per_node=1,
        name="router-admission-test",
    )
    gen = SGLangGeneration(cluster, _cfg(), admission="after_refit")
    gate = _Gate.remote()
    runtime_env = make_actor_runtime_env(SGLANG_WORKER)
    runtime_env["env_vars"]["NCCL_CUMEM_ENABLE"] = "0"
    trainer = _NcclTrainer.options(runtime_env=runtime_env).remote(gate)
    gen.weight_synchronizer = SGLangDisaggregatedWeightSynchronizer(
        _Policy(trainer), gen
    )
    try:
        startup_urls = _router_urls(gen)
        checkpoint_text = _greedy_text(gen._engine_urls[0])
        # Admits the startup engine and resumes the health monitor.
        gen.weight_synchronizer.sync_weights()
        trainer_text = _greedy_text(gen._engine_urls[0])
        # Both tests tell the two weight sets apart by this text.
        assert trainer_text != checkpoint_text
        yield SimpleNamespace(
            gen=gen,
            gate=gate,
            startup_urls=startup_urls,
            checkpoint_text=checkpoint_text,
            trainer_text=trainer_text,
        )
    finally:
        try:
            gen.shutdown()
        except Exception:
            pass
        ray.kill(trainer)
        ray.kill(gate)
        try:
            cluster.shutdown()
        except Exception:
            pass
        gc.collect()


def _kill_the_engine(gen: SGLangGeneration) -> str:
    """SIGKILL the engine's server and wait for the monitor to retire and reap it."""
    victim_url = gen._engine_urls[0]
    strategy = PlacementGroupSchedulingStrategy(
        placement_group=gen.pg,
        placement_group_bundle_index=gen.pg_reordered_bundle_indices[0],
    )
    ray.get(
        kill_server_process_tree.options(scheduling_strategy=strategy).remote(
            [victim_url], wait_for_inflight=False, timeout=60
        ),
        timeout=120,
    )
    deadline = time.monotonic() + DETECT_TIMEOUT
    while gen.all_engines[0] is not None:
        assert time.monotonic() < deadline, "the monitor did not reap the dead engine"
        time.sleep(1)
    assert _router_urls(gen) == set()
    return victim_url


@contextlib.contextmanager
def _refit_held_at_connect(gen: SGLangGeneration, gate) -> Iterator[None]:
    """Hold a refit at the trainer's connect while the body runs, then finish it.

    A refit that fails before the gate raises its own error, not a gate timeout.
    """
    ray.get(gate.arm.remote())
    done: Future = Future()

    def refit() -> None:
        try:
            gen.weight_synchronizer.sync_weights()
        except Exception as exc:
            done.set_exception(exc)
        else:
            done.set_result(None)

    thread = threading.Thread(target=refit, daemon=True)
    thread.start()
    reached = gate.wait_reached.remote()
    deadline = time.monotonic() + DETECT_TIMEOUT
    try:
        while not ray.wait([reached], timeout=1)[0]:
            if done.done():
                done.result()
                raise AssertionError("the refit finished without reaching the gate")
            assert time.monotonic() < deadline, "the refit never reached the gate"
        yield
    finally:
        ray.get(gate.release.remote())
        thread.join(DETECT_TIMEOUT)
    done.result(timeout=0)


def test_replacement_joins_the_router_only_after_its_refit_commits(fleet) -> None:
    gen = fleet.gen
    # The startup engine waited for the first refit too.
    assert fleet.startup_urls == set()
    assert _router_urls(gen) == {gen._engine_urls[0]}

    victim_url = _kill_the_engine(gen)
    with _refit_held_at_connect(gen, fleet.gate):
        replacement_url = gen._engine_urls[0]
        assert gen.all_engines[0] is not None
        assert replacement_url != victim_url
        # Booted with checkpoint weights, and out of the router: a routed
        # request finds no worker instead of the checkpoint weights.
        assert _greedy_text(replacement_url) == fleet.checkpoint_text
        assert _router_urls(gen) == set()
        assert _post_greedy(_router_url(gen)).status_code == 503

    assert _router_urls(gen) == {replacement_url}
    assert _greedy_text(_router_url(gen)) == fleet.trainer_text


def test_early_admission_is_caught(fleet, monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: the checks above fail if a replacement is admitted at boot."""
    gen = fleet.gen
    monkeypatch.setattr(gen, "_admit_or_defer", gen._admit)

    _kill_the_engine(gen)
    with _refit_held_at_connect(gen, fleet.gate):
        replacement_url = gen._engine_urls[0]
        assert _router_urls(gen) == {replacement_url}
        assert _greedy_text(_router_url(gen)) == fleet.checkpoint_text

    assert _greedy_text(_router_url(gen)) == fleet.trainer_text
