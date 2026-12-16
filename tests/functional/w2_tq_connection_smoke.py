# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Use one policy-owned TQ from two image environments with independent Ray heads."""

import argparse
import importlib.util
import sys
from pathlib import Path

import ray
from pydantic import TypeAdapter
from w2_tq_capture_smoke import cpu_checks, wait_json, write_json

from nemo_rl.data_plane import build_data_plane_client
from nemo_rl.data_plane.adapters.transfer_queue import export_tq_connection
from nemo_rl.data_plane.interfaces import DataPlaneConfig, SimpleStorageConfig
from nemo_rl.data_plane.tq_token_sink import STAGING_FIELDS, TQTokenSink, TQTokenSource


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("reader", "server"), required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--shared-dir", type=Path, required=True)
    parser.add_argument("--local-dir", type=Path, required=True)
    args = parser.parse_args()
    args.local_dir.mkdir(parents=True, exist_ok=True)
    context = ray.init(
        address="local",
        num_cpus=4,
        object_store_memory=256 * 1024 * 1024,
        include_dashboard=False,
    )
    client = None
    try:
        partition = "w2-independent-rays"
        adapter = TypeAdapter(DataPlaneConfig)
        if args.role == "reader":
            assert importlib.util.find_spec("vllm") is None
            # Exercise the training image's real checkpoint/serialization imports.
            from nemo_rl.models.policy.workers import (
                megatron_policy_worker,  # noqa: F401
            )

            cfg = DataPlaneConfig(
                enabled=True,
                impl="transfer_queue",
                backend="simple",
                claim_meta_poll_interval_s=0.1,
                simple=SimpleStorageConfig(num_storage_units=1, storage_capacity=128),
            )
            client = build_data_plane_client(cfg)
            client.register_partition(
                partition_id=partition,
                fields=list(STAGING_FIELDS),
                num_samples=64,
                consumer_tasks=["finalize"],
            )
            attached = {**cfg, "connection": export_tq_connection()}
            write_json(
                args.shared_dir / "connection.json",
                {
                    "config": adapter.dump_python(attached, mode="json"),
                    "ray_address": context.address_info["gcs_address"],
                },
            )
            produced = wait_json(args.shared_dir / "produced.json")
            assert produced["ray_address"] != context.address_info["gcs_address"]
            source = TQTokenSource(client, staging_partition=partition)
            keys = list(produced["expected"])
            rows = source.fetch_for_finalization(keys)
            assert [row.snapshot.model_dump(mode="json") for row in rows] == list(
                produced["expected"].values()
            )
            sys.path.insert(0, str(args.repo / "tests/unit/data_plane"))
            from token_capture_test_fixtures import build_fixture_artifacts

            [reply], _, _ = build_fixture_artifacts(
                "single_call", rollout_id="w2-policy-reply"
            )
            assert TQTokenSink(client, staging_partition=partition).stage(reply).ok
            write_json(
                args.shared_dir / "reply.json",
                {
                    "key": reply.staging_key,
                    "expected": reply.model_dump(mode="json", exclude={"extras"}),
                },
            )
            wait_json(args.shared_dir / "client-closed.json")
            assert (
                source.fetch([keys[0]])[0].model_dump(mode="json")
                == produced["expected"][keys[0]]
            )
            result = {
                "passed": True,
                "fixture_rows": len(rows),
                "client_close_preserved_owner": True,
            }
        else:
            assert importlib.util.find_spec("megatron") is None
            descriptor = wait_json(args.shared_dir / "connection.json")
            try:
                ray.get_actor("TransferQueueController", namespace="transfer_queue")
            except ValueError:
                pass
            else:
                raise AssertionError(
                    "Generation unexpectedly has a local TQ controller"
                )
            cfg = adapter.validate_python(descriptor["config"])
            client = build_data_plane_client(cfg, bootstrap=False)
            expected, checks = cpu_checks(client, partition, args.repo)
            write_json(
                args.shared_dir / "produced.json",
                {
                    "expected": expected,
                    "checks": checks,
                    "ray_address": context.address_info["gcs_address"],
                },
            )
            reply = wait_json(args.shared_dir / "reply.json")
            [row] = TQTokenSource(client, staging_partition=partition).fetch(
                [reply["key"]]
            )
            assert row.model_dump(mode="json") == reply["expected"]
            client.close()
            client = None
            write_json(args.shared_dir / "client-closed.json", {"passed": True})
            result = {
                "passed": True,
                "cpu": checks,
                "policy_reply_read": True,
                "local_tq_controller": False,
            }
        result.update(role=args.role, ray_address=context.address_info["gcs_address"])
        write_json(args.local_dir / "result.json", result)
    finally:
        if client is not None:
            client.close()
        ray.shutdown()


if __name__ == "__main__":
    main()
