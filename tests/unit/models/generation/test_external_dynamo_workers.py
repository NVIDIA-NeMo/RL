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
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any

import pytest
import torch
from pydantic import BaseModel

from nemo_rl.config.interfaces import EntryPoint
from nemo_rl.config.validation.unsupported_checks.generation import check_generation
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.generation.dynamo.config import DynamoCfg, ExternalDynamoConfig
from nemo_rl.models.generation.dynamo.external_workers import ExternalDynamoWorkers
from nemo_rl.models.generation.dynamo.vllm.external_generation import (
    ExternalDynamoGeneration,
)
from nemo_rl.weight_sync.factory import create_weight_synchronizer


@pytest.fixture
def deployment():
    state: dict[str, Any] = {
        "calls": [],
        "fail_worker": None,
        "workers": [1, 2],
        "versions": {},
    }

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, response):
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/v1/rl/workers":
                self.send_error(404)
                return
            self.send_json(
                {
                    "protocol_version": 1,
                    "namespace": "demo",
                    "workers": [
                        {
                            "namespace": "demo",
                            "component": f"worker{i}",
                            "endpoint": "rl",
                            "instance_id": i,
                            "model": "Qwen/Qwen3-0.6B",
                            "system_url": f"{state['url']}/worker{i}",
                            "routes": [
                                "pause_generation",
                                "update_weights_from_disk",
                                "get_weight_version",
                                "resume_generation",
                            ],
                        }
                        for i in state["workers"]
                    ],
                }
            )

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/completions":
                state["rollout"] = body
                self.send_json(
                    {
                        "model": body["model"],
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "logprobs": {"token_logprobs": [-0.5]},
                            }
                        ],
                        "nvext": {
                            "prompt_token_ids": body["prompt"],
                            "completion_token_ids": [17],
                            "worker_id": {
                                "decode_worker_id": state.get("rollout_worker", 1)
                            },
                        },
                    }
                )
                return
            worker, _, route = self.path.strip("/").split("/")
            state["calls"].append((worker, route, body))
            if route == "update_weights_from_disk":
                if worker == state["fail_worker"]:
                    self.send_json({"status": "error", "message": "load failed"})
                    return
                state["versions"][worker] = body["weight_version"]
            if route in {"update_weights_from_disk", "get_weight_version"}:
                version = state["versions"].get(worker)
                self.send_json(
                    {
                        "status": "ok",
                        "version": version,
                        "version_declared": version is not None,
                    }
                )
                return
            self.send_json({"status": "ok"})

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        state["url"] = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()


def _worker_pool(deployment):
    return ExternalDynamoWorkers(
        discovery_url=deployment["url"],
        namespace="demo",
        model="Qwen/Qwen3-0.6B",
        worker_count=2,
        timeout_s=5,
    )


def test_external_refit_verifies_every_worker_before_resuming(deployment):
    pool = _worker_pool(deployment)

    pool.connect()
    assert pool.active_version is None
    pool.pause()
    pool.load_checkpoint("/shared/step-1", version="step-1")

    assert pool.active_version is None
    assert [route for _, route, _ in deployment["calls"]] == [
        "pause_generation",
        "pause_generation",
        "update_weights_from_disk",
        "update_weights_from_disk",
        "get_weight_version",
        "get_weight_version",
    ]
    assert deployment["calls"][2][2] == {
        "model_path": "/shared/step-1",
        "weight_version": "step-1",
    }
    pool.resume()
    assert pool.active_version == "step-1"
    assert [route for _, route, _ in deployment["calls"][-2:]] == [
        "resume_generation",
        "resume_generation",
    ]


def test_external_refit_stays_paused_after_partial_update(deployment):
    pool = _worker_pool(deployment)
    pool.connect()
    pool.pause()
    deployment["fail_worker"] = "worker2"

    with pytest.raises(RuntimeError, match="load failed"):
        pool.load_checkpoint("/shared/step-1", version="step-1")
    with pytest.raises(RuntimeError, match="verified"):
        pool.resume()

    assert pool.active_version is None
    assert deployment["versions"] == {"worker1": "step-1"}
    assert all(route != "resume_generation" for _, route, _ in deployment["calls"])


def test_external_refit_rejects_a_replacement_worker(deployment):
    pool = _worker_pool(deployment)
    pool.connect()
    deployment["workers"] = [1, 3]

    with pytest.raises(RuntimeError, match="membership changed"):
        pool.pause()

    assert deployment["calls"] == []


def test_external_generation_uses_exported_weights_and_public_rollout_api(
    deployment, tmp_path
):
    class Policy:
        cfg = {"megatron_cfg": {"enabled": True}, "offload_policy_before_refit": False}

        def run_all_workers_single_data(self, method: str, *, path: str) -> None:
            assert method == "export_hf_checkpoint"
            output = Path(path)
            output.mkdir()
            (output / "config.json").write_text("{}")
            (output / "model.safetensors").write_bytes(b"weights")

    settings = ExternalDynamoConfig(
        frontend_url=deployment["url"],
        discovery_url=deployment["url"],
        namespace="demo",
        worker_count=2,
        checkpoint_dir=tmp_path,
    )
    generation = ExternalDynamoGeneration(
        {
            "backend": "vllm",
            "model_name": "Qwen/Qwen3-0.6B",
            "max_new_tokens": 8,
            "temperature": 0.7,
            "top_p": 1.0,
            "top_k": None,
            "val_temperature": 0.7,
            "val_top_p": 1.0,
            "val_top_k": None,
            "stop_strings": None,
            "stop_token_ids": None,
            "_pad_token_id": 0,
            "vllm_cfg": {
                "max_model_len": 16,
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "expert_parallel_size": 1,
                "gpu_memory_utilization": 0.7,
                "skip_tokenizer_init": False,
                "async_engine": True,
                "kv_cache_dtype": "auto",
            },
            "dynamo_cfg": DynamoCfg(external=settings),
        },
        external=settings,
    )
    sync = create_weight_synchronizer(
        policy=Policy(),
        generation=generation,
        generation_backend="vllm",
        colocated=False,
    )
    sync.init_communicator()
    data = BatchedDataDict(
        {"input_ids": torch.tensor([[11, 12, 0]]), "input_lengths": torch.tensor([2])}
    )
    with pytest.raises(RuntimeError, match="verified weight version"):
        generation.generate(data, False)

    assert generation.pause_generation_for_refit(clear_cache=True)
    sync.sync_weights()
    assert generation.resume_generation_after_refit()
    assert not sync.is_stale
    checkpoint = next(tmp_path.iterdir())
    assert (checkpoint / "model.safetensors").read_bytes() == b"weights"
    assert set(deployment["versions"].values()) == {checkpoint.name}

    async def generate():
        return [output async for _, output in generation.generate_async(data)]

    (output,) = asyncio.run(generate())
    assert output["output_ids"].tolist() == [[11, 12, 17]]
    assert output["logprobs"].tolist() == [[0.0, 0.0, -0.5]]
    assert output["generation_lengths"].tolist() == [1]
    assert output["unpadded_sequence_lengths"].tolist() == [3]
    assert output["truncated"].tolist() == [False]
    assert deployment["rollout"]["prompt"] == [11, 12]
    assert deployment["rollout"]["max_tokens"] == 8
    assert deployment["rollout"]["temperature"] == 0.7
    assert deployment["rollout"]["nvext"]["extra_fields"] == [
        "prompt_token_ids",
        "completion_token_ids",
        "worker_id",
    ]

    deployment["rollout_worker"] = 99
    with pytest.raises(RuntimeError, match="unverified Dynamo worker"):
        asyncio.run(generate())


def test_external_dynamo_rejects_legacy_grpo():
    class Config(BaseModel, extra="allow"):
        pass

    config = Config(
        policy={
            "generation": {
                "backend": "vllm",
                "dynamo": True,
                "dynamo_cfg": {"external": {}},
                "vllm_cfg": {"async_engine": True},
                "colocated": {"enabled": False},
            }
        }
    )

    with pytest.raises(NotImplementedError, match="external Dynamo"):
        check_generation(config, entrypoint=EntryPoint.GRPO)


def test_external_refit_rechecks_workers_after_export(deployment):
    pool = _worker_pool(deployment)
    pool.connect()
    pool.pause()
    deployment["workers"] = [1, 3]

    with pytest.raises(RuntimeError, match="membership changed"):
        pool.load_checkpoint("/shared/step-1", version="step-1")

    assert [route for _, route, _ in deployment["calls"]] == [
        "pause_generation",
        "pause_generation",
    ]
