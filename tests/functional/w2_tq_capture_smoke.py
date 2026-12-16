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
"""Exercise existing TQ capture/ACK contracts across policy and generation images."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from uuid import uuid4

from w2_runtime_smoke import load_probe_config, report


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def wait_json(path: Path, *, timeout_s: float = 600) -> Any:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        for role in ("server", "reader"):
            marker = path.parent / (role + ".exit-code")
            if marker.exists() and marker.read_text().strip() not in ("", "0"):
                raise RuntimeError(f"{role} failed; see its saved run.log")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"No coordination result at {path}")
        time.sleep(0.1)
    return json.loads(path.read_text())


class WriteFaultClient:
    """Inject ACK latency or an error after a real backend PUT."""

    def __init__(self, client: Any, *, fail: bool) -> None:
        self.client = client
        self.fail = fail
        self.entered = threading.Event()
        self.release = threading.Event()

    def put_samples(self, **kwargs: Any) -> Any:
        result = self.client.put_samples(**kwargs)
        self.entered.set()
        if self.fail:
            raise RuntimeError("injected error after real TQ PUT")
        if not self.release.wait(timeout=30):
            raise TimeoutError("test did not release the delayed ACK")
        return result

    def clear_samples(self, **kwargs: Any) -> Any:
        return self.client.clear_samples(**kwargs)


def cpu_checks(
    client: Any, partition: str, repo: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reuse Gym's golden fixtures against live TQ, including delayed/failed ACKs."""
    # Gym/Torch are provided by the selected image, not the launcher environment.
    import torch
    from nemo_gym.token_id_capture.staging.conformance import assert_golden_vectors

    from nemo_rl.data_plane.tq_token_sink import TQTokenSink, TQTokenSource

    sys.path.insert(0, str(repo / "tests/unit/data_plane"))
    from token_capture_test_fixtures import build_fixture_artifacts

    assert_golden_vectors()
    sink = TQTokenSink(client, staging_partition=partition)
    source = TQTokenSource(client, staging_partition=partition)
    expected: dict[str, Any] = {}
    fixture_count = 0
    for name in ("worked_example", "single_call", "mixed_weight_versions"):
        records, _, _ = build_fixture_artifacts(name, rollout_id=f"w2-{name}")
        for record in records:
            result = sink.stage(record)
            assert result.ok, result
            expected[record.staging_key] = record.model_dump(
                mode="json", exclude={"extras"}
            )
        assert [
            row.model_dump(mode="json")
            for row in source.fetch([r.staging_key for r in records])
        ] == [expected[r.staging_key] for r in records]
        fixture_count += 1
    records, _, _ = build_fixture_artifacts(
        "worked_example", rollout_id="w2-prefix-fixture"
    )
    prefix_keys = sink.stage_generation_prefix_batch(
        records, checkpoint_id="cpu-prefix", chunk_sequences=[0, 1]
    )
    for key, record, fetched in zip(
        prefix_keys, records, source.fetch(prefix_keys), strict=True
    ):
        expected[key] = record.model_dump(mode="json", exclude={"extras"})
        assert fetched.model_dump(mode="json") == expected[key]
    [delayed], _, _ = build_fixture_artifacts(
        "single_call", rollout_id="w2-delayed-ack"
    )
    delayed_client = WriteFaultClient(client, fail=False)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(
            TQTokenSink(delayed_client, staging_partition=partition).stage, delayed
        )
        try:
            assert delayed_client.entered.wait(timeout=30), "Real PUT did not complete"
            assert not pending.done(), "Capture returned before the PUT acknowledgement"
            assert source.fetch([delayed.staging_key])[0].digest == delayed.digest
        finally:
            delayed_client.release.set()
        assert pending.result(timeout=30).ok
    expected[delayed.staging_key] = delayed.model_dump(mode="json", exclude={"extras"})
    [failed], _, _ = build_fixture_artifacts("single_call", rollout_id="w2-failed-ack")
    failed_client = WriteFaultClient(client, fail=True)
    failure = TQTokenSink(failed_client, staging_partition=partition).stage(failed)
    assert not failure.ok and "injected error" in failure.error
    try:
        source.fetch([failed.staging_key])
    except KeyError:
        pass
    else:
        raise AssertionError("Failed staged row remained readable")
    raw = client.get_samples(
        partition_id=partition,
        sample_ids=[delayed.staging_key],
        select_fields=[
            "token_ids_delta",
            "token_mask_delta",
            "generation_logprobs_delta",
        ],
    )
    for key, dtype in (
        ("token_ids_delta", torch.int64),
        ("token_mask_delta", torch.float32),
        ("generation_logprobs_delta", torch.float32),
    ):
        assert raw[key].dtype == dtype and raw[key].shape[0] == 1
    return expected, {
        "golden_vectors": True,
        "fixture_groups": fixture_count,
        "prefix_batch": True,
        "delayed_ack": True,
        "failed_put_cleanup": True,
        "dtypes": True,
    }


def sample_output(snapshot: Any) -> tuple[list[int], list[float]]:
    positions = [i for i, mask in enumerate(snapshot.token_mask_delta) if mask == 1]
    return (
        [snapshot.token_ids_delta[i] for i in positions],
        [snapshot.generation_log_probs_delta[i] for i in positions],
    )


def server(args: argparse.Namespace) -> None:
    """Own the supported shared Ray/TQ deployment and real async vLLM engine."""
    # GPU/TQ libraries are loaded only in the corresponding image process.
    import httpx
    import ray
    from nemo_gym._checkpoint.generation_cut import (
        GenerationCutInventory,
        GenerationCutPrefix,
    )

    from nemo_rl.algorithms.utils import get_tokenizer
    from nemo_rl.data_plane import build_data_plane_client
    from nemo_rl.data_plane.schema import ROUTED_EXPERTS_FIELD
    from nemo_rl.data_plane.tq_token_sink import STAGING_FIELDS, TQTokenSource
    from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
    from nemo_rl.models.generation import configure_generation_config
    from nemo_rl.models.generation.vllm.generation_cut_route import GENERATION_CUT_ROUTE
    from nemo_rl.runtime.generation import build_generation
    from nemo_rl.utils.venvs import driver_env_for_workers

    assert importlib.util.find_spec("megatron") is None
    config = load_probe_config(args.repo, args.model, args.local_dir)
    cfg = config.policy["generation"]
    cfg["temperature"] = 0.0
    cfg["max_new_tokens"] = 1536
    cfg["vllm_cfg"].update(
        async_engine=True, expose_http_server=True, max_model_len=2048
    )
    cfg["vllm_cfg"]["http_server_serving_chat_kwargs"] = {
        "chat_template": "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}",
        "enable_auto_tools": False,
    }
    with ExitStack() as cleanup:
        context = ray.init(
            address="local",
            num_cpus=8,
            object_store_memory=256 * 1024 * 1024,
            _temp_dir=str(args.ray_temp_dir) if args.ray_temp_dir is not None else None,
            include_dashboard=False,
            runtime_env={
                "env_vars": driver_env_for_workers(),
                "worker_process_setup_hook": "nemo_rl.distributed.ray_worker_setup.ray_worker_process_setup",
            },
        )
        cleanup.callback(ray.shutdown)
        client = build_data_plane_client(config.data_plane)
        cleanup.callback(client.close)
        partition = "w2-capture"
        client.register_partition(
            partition_id=partition,
            fields=list(STAGING_FIELDS) + [ROUTED_EXPERTS_FIELD],
            num_samples=64,
            consumer_tasks=["finalize"],
        )
        expected, checks = cpu_checks(client, partition, args.repo)
        report("cpu_checks_passed", **checks)
        metadata = {
            "ray_address": context.address_info["gcs_address"],
            "partition": partition,
            "data_plane": config.model_dump(mode="json")["data_plane"],
            "server_interpreter": sys.executable,
            "server_packages": {
                name: importlib.metadata.version(name)
                for name in ("torch", "ray", "TransferQueue", "vllm")
            },
            "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        write_json(
            args.shared_dir / "cpu.json",
            {**metadata, "expected": expected, "checks": checks},
        )
        tokenizer = get_tokenizer(config.policy["tokenizer"])
        config.policy["generation"] = configure_generation_config(
            cfg, tokenizer, is_eval=True
        )
        cluster = RayVirtualCluster(
            name="w2_capture",
            bundle_ct_per_node_list=[1],
            use_gpus=True,
            num_gpus_per_node=1,
            max_colocated_worker_groups=1,
        )
        cleanup.callback(cluster.shutdown)
        generation, seconds = build_generation(cluster, config, tokenizer=tokenizer)
        report("generation_ready", construction_seconds=seconds)
        cleanup.callback(generation.shutdown)
        control_token = uuid4().hex
        generation.setup_token_capture(
            config.data_plane,
            partition,
            generation_prefix_cuts_enabled=True,
            generation_cut_control_token=control_token,
            generation_cut_control_timeout_s=60,
            prefix_write_max_rows=16,
            prefix_write_max_tokens=8192,
            prefix_writers=1,
            prefix_read_max_rows=16,
        )
        generation.set_rollout_weight_version(0)
        [base_url] = generation.client_base_urls
        assert base_url is not None
        source = TQTokenSource(client, staging_partition=partition)
        messages = [{"role": "user", "content": "The capital of France is"}]
        payload = {
            "model": str(args.model),
            "messages": messages,
            "max_tokens": 8,
            "temperature": 0.0,
            "top_p": cfg["top_p"],
            "logprobs": True,
            "return_tokens_as_token_ids": True,
        }
        with httpx.Client(timeout=180, trust_env=False) as http:

            def chat(body: dict[str, Any]) -> dict[str, Any]:
                response = http.post(base_url + "/chat/completions", json=body)
                response.raise_for_status()
                return response.json()

            reference = chat(payload)
            captured = chat(
                {
                    **payload,
                    "ng_capture": {
                        "capture_key": "w2-gpu-terminal",
                        "model_call_id": "terminal",
                        "mode": "text",
                    },
                }
            )
            coords = captured["ng_commit_coords"]
            assert coords["disposition"] == "staged", captured
            [terminal] = source.fetch([coords["staging_key"]])
            tokens, logprobs = sample_output(terminal)
            entries = reference["choices"][0]["logprobs"]["content"]
            reference_ids = [
                int(entry["token"].removeprefix("token_id:")) for entry in entries
            ]
            assert tokens == reference_ids and len(tokens) > 0
            assert all(
                math.isclose(a, b["logprob"], rel_tol=0, abs_tol=1e-5)
                for a, b in zip(logprobs, entries, strict=True)
            )
            assert terminal.weight_version == 0
            report("terminal_capture_passed", generated_tokens=len(tokens))
            expected[coords["staging_key"]] = terminal.model_dump(mode="json")
            long_body = {
                **payload,
                "max_tokens": 1536,
                "ignore_eos": True,
                "ng_capture": {
                    "capture_key": "w2-gpu-prefix",
                    "model_call_id": "prefix",
                    "mode": "text",
                },
            }
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(chat, long_body)
                deadline = time.monotonic() + 60
                while True:
                    progress = generation.captured_call_progress(timeout_s=10)
                    if any(
                        call[0] == "prefix" and call[1] >= 8
                        for entry in progress
                        for call in entry["calls"]
                    ):
                        break
                    assert not pending.done(), (
                        "Long generation completed before prefix cut"
                    )
                    assert time.monotonic() < deadline, "No generated capture progress"
                    time.sleep(0.01)
                assert generation.pause_generation_for_refit(
                    clear_cache=False, timeout_s=30
                )
                try:
                    inventory = GenerationCutInventory.build(
                        checkpoint_id="w2-gpu-cut",
                        server_name="policy_model",
                        active_prefixes=[
                            GenerationCutPrefix(
                                ticket_id="w2-prefix-ticket",
                                rollout_id="w2-gpu-prefix",
                                attempt=0,
                                model_call_id="prefix",
                                admitted_at=time.time(),
                            )
                        ],
                    )
                    response = http.post(
                        base_url.removesuffix("/v1") + GENERATION_CUT_ROUTE,
                        json=inventory.model_dump(mode="json"),
                        headers={"Authorization": "Bearer " + control_token},
                    )
                    response.raise_for_status()
                    receipt = response.json()
                    [prefix] = receipt["prefixes"]
                    assert (
                        prefix["disposition"] == "durable_prefix"
                        and prefix["cut_kind"] == "active_prefix"
                    ), receipt
                    prefix_keys = prefix["staging_keys"]
                    report("prefix_cut_received", receipt=receipt)
                    prefix_rows = source.fetch(prefix_keys)
                    assert (
                        sum(sum(row.token_mask_delta) for row in prefix_rows)
                        == prefix["prefix_token_count"]
                        > 0
                    )
                    for key, row in zip(prefix_keys, prefix_rows, strict=True):
                        expected[key] = row.model_dump(mode="json")
                    wait_json(args.shared_dir / "cpu-read.json")
                    write_json(
                        args.shared_dir / "prefix.json",
                        {**metadata, "expected": expected},
                    )
                    wait_json(args.shared_dir / "prefix-read.json")
                finally:
                    generation.resume_generation_after_refit(timeout_s=30)
                finished = pending.result(timeout=180)
            final_coords = finished["ng_commit_coords"]
            assert final_coords["disposition"] == "staged", finished
            [final] = source.fetch([final_coords["staging_key"]])
            prefix_ids = [
                token
                for row in prefix_rows
                for token, mask in zip(
                    row.token_ids_delta, row.token_mask_delta, strict=True
                )
                if mask == 1
            ]
            final_ids, final_logprobs = sample_output(final)
            assert prefix_ids == final_ids[: len(prefix_ids)]
            prefix_logprobs = [
                value for row in prefix_rows for value in sample_output(row)[1]
            ]
            assert all(
                math.isclose(a, b, rel_tol=0, abs_tol=1e-5)
                for a, b in zip(
                    prefix_logprobs, final_logprobs[: len(prefix_ids)], strict=True
                )
            )
            assert final.weight_version == 0
            assert all(row.weight_version == 0 for row in prefix_rows)
            assert all(math.isfinite(value) for value in final_logprobs)
            write_json(
                args.shared_dir / "terminal.json",
                {
                    **metadata,
                    "expected": {
                        final_coords["staging_key"]: final.model_dump(mode="json")
                    },
                },
            )
            wait_json(args.shared_dir / "terminal-read.json")
        write_json(
            args.local_dir / "result.json",
            {
                "passed": True,
                "cpu": checks,
                "gpu": {
                    "terminal_token_parity": True,
                    "terminal_logprob_atol": 1e-5,
                    "prefix_cut": receipt,
                    "prefix_terminal_consistency": True,
                    "terminal_generated_tokens": len(tokens),
                    "long_generated_tokens": len(final_ids),
                },
                "construction_seconds": seconds,
                "metadata": metadata,
            },
        )


def reader(args: argparse.Namespace) -> None:
    """Read staged data through training-side helpers in the actual policy image."""
    # These imports and serialization hooks belong to the training image.
    import ray
    import torch

    from nemo_rl.data_plane import build_data_plane_client
    from nemo_rl.data_plane.tq_token_sink import TQTokenSource

    assert importlib.util.find_spec("vllm") is None
    first = wait_json(args.shared_dir / "cpu.json", timeout_s=1200)
    ray.init(address=first["ray_address"])
    try:
        from nemo_rl.models.policy.workers import megatron_policy_worker  # noqa: F401

        client = build_data_plane_client(first["data_plane"], bootstrap=False)
        source = TQTokenSource(client, staging_partition=first["partition"])
        phases = []
        for phase in ("cpu", "prefix", "terminal"):
            data = (
                first
                if phase == "cpu"
                else wait_json(args.shared_dir / (phase + ".json"))
            )
            keys = list(data["expected"])
            fetched = source.fetch_for_finalization(keys)
            assert [item.staging_key for item in fetched] == keys
            assert [item.snapshot.model_dump(mode="json") for item in fetched] == list(
                data["expected"].values()
            )
            for key in keys:
                raw = client.get_samples(
                    partition_id=first["partition"],
                    sample_ids=[key],
                    select_fields=[
                        "token_ids_delta",
                        "token_mask_delta",
                        "generation_logprobs_delta",
                    ],
                )
                assert raw["token_ids_delta"].dtype == torch.int64
                assert (
                    raw["token_mask_delta"].dtype
                    == raw["generation_logprobs_delta"].dtype
                    == torch.float32
                )
            phases.append({"phase": phase, "rows": len(keys), "passed": True})
            report("policy_read_passed", **phases[-1])
            write_json(args.shared_dir / (phase + "-read.json"), phases[-1])
        write_json(
            args.local_dir / "result.json",
            {
                "passed": True,
                "phases": phases,
                "reader_interpreter": sys.executable,
                "reader_packages": {
                    name: importlib.metadata.version(name)
                    for name in ("torch", "ray", "TransferQueue")
                },
                "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "shared_ray_address": first["ray_address"],
                "megatron_worker_imported": True,
            },
        )
    finally:
        ray.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("server", "reader"), required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--shared-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--ray-temp-dir", type=Path)
    args = parser.parse_args()
    args.local_dir.mkdir(parents=True, exist_ok=True)
    {"server": server, "reader": reader}[args.role](args)


if __name__ == "__main__":
    main()
