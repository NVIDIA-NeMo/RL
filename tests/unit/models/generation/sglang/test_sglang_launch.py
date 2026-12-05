# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Tests for the SGLangGeneration init chain — multi-worker orchestration,
router integration, and the Lock actor.

Instead of instantiating the full SGLangGeneration class (which needs
RayVirtualCluster), we test each component that __init__ wires together:
  • multiple SGLangGenerationWorker actors started in parallel
  • all workers admitted to, then retired from, the real router through
    RouterMembership
"""

import pytest
import ray
import requests

from nemo_rl.models.generation.sglang.router_membership import (
    RouterMembershipActor,
)

from .helpers import create_worker

pytestmark = pytest.mark.sglang


@pytest.fixture(scope="module")
def ray_cluster():
    """Initialise Ray once for this module's tests."""
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True)
    yield
    ray.shutdown()


@pytest.fixture(scope="module")
def router(ray_cluster):
    """Start a real sglang router that lives for the module."""
    from nemo_rl.models.generation.sglang.sglang_router import RouterActor

    actor = RouterActor.remote()
    ip, port = ray.get(actor.init.remote({}))
    yield {"actor": actor, "ip": ip, "port": port}
    try:
        ray.get(actor.stop.remote())
    except Exception:
        pass
    ray.kill(actor)


# ------------------------------------------------------------------
# Multi-worker orchestration
# ------------------------------------------------------------------
@pytest.fixture(scope="module")
def two_workers(ray_cluster, router):
    """Start two TP=1 workers on GPUs 0 and 1."""
    w0 = create_worker(router, base_gpu_id=0, tp_size=1, rank=0)
    w1 = create_worker(router, base_gpu_id=1, tp_size=1, rank=1)
    yield [w0, w1]
    for w in [w0, w1]:
        try:
            ray.get(w.shutdown.remote())
        except Exception:
            pass


def test_multiple_workers_init(two_workers):
    """Two workers start successfully on separate GPUs."""
    for w in two_workers:
        assert ray.get(w.health_generate.remote()) is True


def test_membership_admits_and_retires_workers(two_workers, router):
    """Workers appear in the router only once admitted, and leave on retirement."""
    worker_urls = [ray.get(w.get_base_url.remote()) for w in two_workers]
    workers_url = f"http://{router['ip']}:{router['port']}/workers"

    def registered_urls() -> set[str]:
        resp = requests.get(workers_url, timeout=10)
        assert resp.status_code == 200
        return {w["url"] for w in resp.json().get("workers", [])}

    assert registered_urls().isdisjoint(worker_urls)
    membership = RouterMembershipActor.remote(router["ip"], router["port"])
    try:
        ray.get(membership.admit.remote(worker_urls))
        assert set(worker_urls).issubset(registered_urls())
        assert set(ray.get(membership.receipts.remote())) == set(worker_urls)

        ray.get(membership.retire_all.remote())
        assert registered_urls().isdisjoint(worker_urls)
        assert ray.get(membership.receipts.remote()) == {}
    finally:
        ray.kill(membership)


def test_workers_have_distinct_urls(two_workers):
    """Each worker reports a unique base URL."""
    urls = [ray.get(w.get_base_url.remote()) for w in two_workers]
    assert len(set(urls)) == 2
    for url in urls:
        assert url.startswith("http://")
