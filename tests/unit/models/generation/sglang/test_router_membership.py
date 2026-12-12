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

"""RouterMembership against a fake of sglang-router 0.3.2's worker API.

No sglang extra, no Ray runtime and no GPU: HTTP calls go to an in-process
fake, so these run in the base (unmarked) unit-test shard.
"""

import pytest
import requests

from nemo_rl.models.generation.sglang import router_membership
from nemo_rl.models.generation.sglang.router_membership import (
    AdmissionUnknownError,
    RouterMembership,
    RouterMembershipError,
)

WORKERS = "http://router:30000/workers"
A = "http://10.0.0.1:3000"
B = "http://10.0.0.1:3002"
C = "http://10.0.0.2:3000"


class _Response:
    def __init__(self, status_code: int, body: object = None):
        self.status_code = status_code
        self._body = body
        self.text = repr(body)

    @property
    def ok(self) -> bool:
        return self.status_code < 400

    def json(self) -> object:
        return self._body

    def raise_for_status(self) -> None:
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class _Clock:
    """Virtual ``time`` for router_membership: ``sleep`` moves ``monotonic``."""

    def __init__(self):
        self.now = 0.0
        # Extra time every sleep takes, like a late wakeup.
        self.oversleep_s = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds + self.oversleep_s


class _FakeRouter:
    """The router's worker API, with jobs that finish after a number of reads.

    As in sglang-router 0.3.2, a POST reserves one id per URL and queues an add,
    a job's status shows while it runs and afterwards only if it failed, and a
    remove erases the URL's id. An add's worker turns healthy, then its job
    stays open ``add_tail_reads`` more reads, like the tokenizer step.
    ``max_jobs`` caps running jobs, each holding its slot through its tail; the
    rest wait in order as ``pending``. With a ``clock``, job lengths are clock
    seconds and each GET takes ``get_latency_s``. ``worker_errors`` are status
    codes the next ``GET /workers/{id}`` calls return, in order.
    """

    def __init__(self, *, add_reads: int = 2, remove_reads: int = 2):
        self.add_reads = add_reads
        self.add_tail_reads = 0
        self.remove_reads = remove_reads
        self.max_jobs: int | None = None
        self.clock: _Clock | None = None
        self.get_latency_s = 0.0
        self.worker_errors: list[int] = []
        self._last_advance = 0.0
        self.ids: dict[str, str] = {}
        self.registered: dict[str, str] = {}
        self.jobs: dict[str, dict] = {}
        self.delivered_posts: list[str] = []
        self.lose_request: set[str] = set()
        self.lose_reply: set[str] = set()
        self.lose_delete_reply: set[str] = set()
        self.fail_add: set[str] = set()
        self.fail_remove: set[str] = set()
        self.listing_down = False
        # GET /workers fails this many more times, and with a clock, while
        # clock.now is below listing_down_until.
        self.listing_failures = 0
        self.listing_down_until = 0.0
        # With a clock, the time each GET /workers started.
        self.listing_read_times: list[float] = []
        self.down = False
        self._next_id = 0

    def leave_entry(self, worker_url: str) -> None:
        """Register *worker_url* as an earlier server that was never retired."""
        self.registered[self._reserve_id(worker_url)] = worker_url

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(router_membership.requests, "post", self.post)
        monkeypatch.setattr(router_membership.requests, "get", self.get)
        monkeypatch.setattr(router_membership.requests, "delete", self.delete)

    def post(self, url: str, json: dict, timeout: float) -> _Response:
        assert url == WORKERS and timeout > 0
        if self.down:
            raise requests.ConnectionError("router down")
        worker_url = json["url"]
        if worker_url in self.lose_request:
            raise requests.ConnectionError("request lost")
        self.delivered_posts.append(worker_url)
        worker_id = self._reserve_id(worker_url)
        self.jobs[worker_url] = {"kind": "add", "reads": self.add_reads}
        if worker_url in self.lose_reply:
            raise requests.ReadTimeout("reply lost")
        return _Response(202, {"status": "accepted", "worker_id": worker_id})

    def delete(self, url: str, timeout: float) -> _Response:
        assert timeout > 0
        if self.down:
            raise requests.ConnectionError("router down")
        worker_id = url.rsplit("/", 1)[1]
        worker_url = self._url_of(worker_id)
        if worker_url is None:
            return _Response(404, {"error": "not found"})
        self.jobs[worker_url] = {"kind": "remove", "reads": self.remove_reads}
        if worker_url in self.lose_delete_reply:
            raise requests.ReadTimeout("reply lost")
        return _Response(202, {"status": "accepted", "worker_id": worker_id})

    def get(self, url: str, timeout: float) -> _Response:
        assert timeout > 0
        if self.down:
            raise requests.ConnectionError("router down")
        if self.clock is not None:
            self.clock.now += self.get_latency_s
        self._advance()
        if url == WORKERS:
            if self.clock is not None:
                self.listing_read_times.append(self.clock.now - self.get_latency_s)
            if self.listing_failures > 0:
                self.listing_failures -= 1
                raise requests.ConnectionError("router down")
            if self.listing_down or (
                self.clock is not None and self.clock.now < self.listing_down_until
            ):
                raise requests.ConnectionError("router down")
            listing = [{"id": i, "url": u} for i, u in self.registered.items()]
            return _Response(200, {"workers": listing})
        if self.worker_errors:
            return _Response(self.worker_errors.pop(0), {"error": "unavailable"})
        worker_id = url.rsplit("/", 1)[1]
        worker_url = self._url_of(worker_id)
        job = self.jobs.get(worker_url) if worker_url else None
        job_status = None
        if job is not None:
            running = job.get("running", True)
            job_status = {
                "status": job.get("status", "processing" if running else "pending")
            }
            if job_status["status"] == "failed" and job["kind"] == "add":
                job_status["message"] = (
                    f"Both HTTP and gRPC health checks failed for {worker_url}"
                )
            elif job_status["status"] == "failed":
                job_status["message"] = f"Worker {worker_url} not found"
        if worker_id in self.registered:
            return _Response(
                200,
                {
                    "id": worker_id,
                    "url": worker_url,
                    "is_healthy": True,
                    "job_status": job_status,
                },
            )
        if job_status is not None:
            return _Response(
                200,
                {
                    "id": worker_id,
                    "url": worker_url,
                    "worker_type": "unknown",
                    "is_healthy": False,
                    "job_status": job_status,
                },
            )
        return _Response(404, {"error": "not found"})

    def _reserve_id(self, worker_url: str) -> str:
        if worker_url not in self.ids:
            self.ids[worker_url] = f"w{self._next_id}"
            self._next_id += 1
        return self.ids[worker_url]

    def _url_of(self, worker_id: str) -> str | None:
        return next((u for u, i in self.ids.items() if i == worker_id), None)

    def _advance(self) -> None:
        elapsed = 1.0
        if self.clock is not None:
            elapsed = self.clock.now - self._last_advance
            self._last_advance = self.clock.now
        live = [job for job in self.jobs.values() if job.get("status") != "failed"]
        if self.max_jobs is not None:
            free = self.max_jobs - sum(job.get("running", False) for job in live)
            for job in live:
                if job.get("running"):
                    continue
                job["running"] = free > 0
                free -= job["running"]
        for worker_url, job in list(self.jobs.items()):
            if job.get("status") == "failed":
                continue
            if self.max_jobs is not None and not job.get("running", False):
                continue
            job["reads"] -= elapsed
            if job["reads"] > 0:
                continue
            if job["kind"] == "tail":
                del self.jobs[worker_url]
                continue
            failing = self.fail_add if job["kind"] == "add" else self.fail_remove
            if worker_url in failing:
                job["status"] = "failed"
                continue
            if job["kind"] == "add":
                self.registered[self.ids[worker_url]] = worker_url
                if self.add_tail_reads:
                    self.jobs[worker_url] = {
                        "kind": "tail",
                        "reads": self.add_tail_reads,
                        "running": True,
                    }
                    continue
            else:
                self.registered.pop(self.ids.pop(worker_url), None)
            del self.jobs[worker_url]


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> _FakeRouter:
    fake = _FakeRouter()
    fake.install(monkeypatch)
    return fake


def _membership(settle_timeout_s: float = 5.0, **kwargs) -> RouterMembership:
    kwargs.setdefault("poll_interval_s", 0.0)
    return RouterMembership(
        "router", 30000, settle_timeout_s=settle_timeout_s, **kwargs
    )


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch, router: _FakeRouter) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(router_membership, "time", fake)
    router.clock = fake
    return fake


def test_admit_waits_for_registration_and_keeps_a_receipt(router: _FakeRouter):
    router.add_reads = 4
    membership = _membership()

    membership.admit([A, B])

    assert set(router.registered.values()) == {A, B}
    assert membership.receipts() == {A: router.ids[A], B: router.ids[B]}
    assert router.delivered_posts == [A, B]


def test_a_url_is_posted_at_most_once(router: _FakeRouter):
    membership = _membership()
    membership.admit([A])

    with pytest.raises(RouterMembershipError, match="admitted at most once"):
        membership.admit([A])

    assert router.delivered_posts == [A]


def test_lost_request_is_unknown_and_never_reposted(router: _FakeRouter):
    router.lose_request.add(A)
    membership = _membership()

    with pytest.raises(AdmissionUnknownError, match="no reply"):
        membership.admit([A])
    with pytest.raises(RouterMembershipError, match="admitted at most once"):
        membership.admit([A])

    assert membership.unknown_admissions() == [A]
    assert router.delivered_posts == []
    # Nothing ever appears, so terminal cleanup cannot confirm absence and says so.
    with pytest.raises(RouterMembershipError, match="not listed"):
        membership.retire_all()
    assert router.registered == {}


def test_lost_reply_is_reconciled_from_the_listing(router: _FakeRouter):
    router.lose_reply.add(A)
    membership = _membership()

    with pytest.raises(AdmissionUnknownError, match="no reply"):
        membership.admit([A])
    # The add was delivered and the router registers the worker afterwards.
    router.get(WORKERS, timeout=1.0)
    router.get(WORKERS, timeout=1.0)
    assert list(router.registered.values()) == [A]
    assert membership.unknown_admissions() == [A]

    membership.retire_all()

    assert router.registered == {}
    assert membership.unknown_admissions() == []
    assert router.delivered_posts == [A]


def test_failed_add_job_is_a_definite_failure(router: _FakeRouter):
    router.fail_add.add(A)
    membership = _membership()

    with pytest.raises(
        RouterMembershipError, match=f"add job .* failed: Both HTTP .* for {A}"
    ) as excinfo:
        membership.admit([A])

    assert not isinstance(excinfo.value, AdmissionUnknownError)
    assert membership.receipts() == {}
    assert membership.unknown_admissions() == []


def test_a_healthy_worker_is_admitted_while_its_add_job_runs_on(
    router: _FakeRouter,
):
    router.add_tail_reads = 10**9
    membership = _membership(settle_timeout_s=0.5)

    membership.admit([A])

    assert membership.receipts() == {A: router.ids[A]}
    assert router.jobs[A]["kind"] == "tail"


def test_adds_queued_behind_a_full_router_get_their_own_settle_time(
    router: _FakeRouter, clock: _Clock
):
    """Eleven servers, ten router job slots, tokenizer steps that hang.

    Each add registers after 20 s and holds its slot 34 s more, so the eleventh
    starts at about 54 s and registers at about 74 s: past 30 s from its post,
    but not from its start, which the settle timeout counts from.
    """
    router.max_jobs = 10
    router.add_reads = 20
    router.add_tail_reads = 34
    urls = [f"http://10.0.0.1:{3000 + i}" for i in range(11)]
    membership = _membership(settle_timeout_s=30.0, poll_interval_s=1.0)

    membership.admit(urls)

    assert sorted(membership.receipts()) == sorted(urls)
    assert clock.now > 70.0


def test_a_slow_round_of_reads_does_not_give_up_on_a_moving_queue(
    router: _FakeRouter, clock: _Clock
):
    """Eighty servers, ten router job slots, 35 s jobs and 1 s reads.

    A round of reads takes about 80 s, past the queue timeout. An add read as
    queued early in a round may start before the round ends and be seen only
    in the next one; that is not a stalled queue.
    """
    router.max_jobs = 10
    router.add_reads = 1
    router.add_tail_reads = 34
    router.get_latency_s = 1.0
    urls = [f"http://10.0.0.1:{3000 + i}" for i in range(80)]
    membership = _membership(
        settle_timeout_s=30.0, queue_timeout_s=60.0, poll_interval_s=1.0
    )

    membership.admit(urls)

    assert sorted(membership.receipts()) == sorted(urls)
    assert membership.unknown_admissions() == []


def test_an_add_that_starts_after_its_read_in_a_round_still_counts(
    router: _FakeRouter, clock: _Clock
):
    """35 servers, 10 slots, 1 s reads; jobs register at 24 s and end at 56 s.

    The second round reads the next ten adds as queued just before they start
    at 56 s, and ends over 60 s after the last start seen. Only the third
    round sees them start, so the second must not give up on them.
    """
    router.max_jobs = 10
    router.add_reads = 24
    router.add_tail_reads = 32
    router.get_latency_s = 1.0
    urls = [f"http://10.0.0.1:{3000 + i}" for i in range(35)]
    membership = _membership(
        settle_timeout_s=30.0, queue_timeout_s=60.0, poll_interval_s=0.2
    )

    membership.admit(urls)

    assert sorted(membership.receipts()) == sorted(urls)


def test_a_queued_add_gives_up_when_no_add_starts(router: _FakeRouter, clock: _Clock):
    router.max_jobs = 1
    router.add_reads = 1
    router.add_tail_reads = 10**9
    membership = _membership(
        settle_timeout_s=30.0, queue_timeout_s=60.0, poll_interval_s=1.0
    )

    with pytest.raises(AdmissionUnknownError, match=f"{B} was still queued"):
        membership.admit([A, B])

    assert membership.receipts() == {A: router.ids[A]}
    assert membership.unknown_admissions() == [B]
    assert 60.0 <= clock.now < 70.0


@pytest.mark.parametrize("entry", [A, f"{A}@0"], ids=["url", "data-parallel rank"])
def test_a_url_registered_before_its_add_fails_and_is_left_alone(
    router: _FakeRouter, entry: str
):
    """An add this run did not make registered the URL first, e.g. an earlier run's.

    Nothing shows which run owns the entry, so it is neither adopted nor removed.
    """
    router.leave_entry(entry)
    membership = _membership()

    with pytest.raises(RouterMembershipError, match=f"{A} was already registered"):
        membership.admit([A, B])

    assert router.delivered_posts == [B]
    assert membership.receipts() == {B: router.ids[B]}
    assert membership.unknown_admissions() == []
    membership.retire_all()
    assert list(router.registered.values()) == [entry]


def test_admit_posts_nothing_when_the_router_cannot_be_listed(router: _FakeRouter):
    router.listing_down = True
    membership = _membership(settle_timeout_s=0.05)

    with pytest.raises(
        RouterMembershipError, match="Could not list .* before admitting: Connection"
    ):
        membership.admit([A])

    assert router.delivered_posts == []
    # Nothing was recorded, so the same URL can still be admitted.
    router.listing_down = False
    membership.admit([A])
    assert membership.receipts() == {A: router.ids[A]}


def test_admit_retries_a_listing_that_fails_then_reads(router: _FakeRouter):
    router.listing_failures = 2
    membership = _membership()

    membership.admit([A])

    assert router.delivered_posts == [A]
    assert membership.receipts() == {A: router.ids[A]}


@pytest.mark.parametrize("oversleep_s", [0.0, 0.16], ids=["on time", "late wakeup"])
def test_no_listing_retry_starts_after_the_settle_timeout(
    router: _FakeRouter, clock: _Clock, oversleep_s: float
):
    # The listing is back just after the 1.0 s timeout. On time, reads at 0, 0.3,
    # 0.6 and 0.9 fail; waking late, reads at 0, 0.46 and 0.92 fail.
    router.listing_down_until = 1.05
    clock.oversleep_s = oversleep_s
    membership = _membership(settle_timeout_s=1.0, poll_interval_s=0.3)

    with pytest.raises(RouterMembershipError, match="before admitting"):
        membership.admit([A])

    assert router.delivered_posts == []
    assert max(router.listing_read_times) < 1.0
    assert clock.now == pytest.approx(1.0 + oversleep_s)


def test_unsettled_add_is_unknown(router: _FakeRouter):
    router.add_reads = 10**9
    membership = _membership(settle_timeout_s=0.05)

    with pytest.raises(AdmissionUnknownError, match="not registered within"):
        membership.admit([A])

    assert membership.unknown_admissions() == [A]


def test_one_failure_does_not_hide_the_others(router: _FakeRouter):
    router.lose_request.add(B)
    router.fail_add.add(C)
    membership = _membership()

    with pytest.raises(AdmissionUnknownError) as excinfo:
        membership.admit([A, B, C])

    assert B in str(excinfo.value) and C in str(excinfo.value)
    assert membership.receipts() == {A: router.ids[A]}
    assert membership.unknown_admissions() == [B]


def test_retire_waits_until_the_router_no_longer_has_the_worker(router: _FakeRouter):
    membership = _membership()
    membership.admit([A, B])
    router.remove_reads = 4

    membership.retire(A)

    assert list(router.registered.values()) == [B]
    assert A not in router.ids
    assert membership.receipts() == {B: router.ids[B]}


def test_remove_with_a_lost_reply_is_settled_from_the_router(router: _FakeRouter):
    membership = _membership()
    membership.admit([A])
    router.lose_delete_reply.add(A)

    membership.retire(A)

    assert router.registered == {}
    assert membership.receipts() == {}


def test_an_error_reply_does_not_count_as_an_unreachable_router(router: _FakeRouter):
    """A lost DELETE reply, then one 503: the removal is still confirmed."""
    membership = _membership()
    membership.admit([A])
    router.lose_delete_reply.add(A)
    router.worker_errors = [503]

    membership.retire(A)

    assert router.registered == {}
    assert membership.receipts() == {}


def test_an_unconfirmed_removal_names_the_last_failed_read(router: _FakeRouter):
    membership = _membership(settle_timeout_s=0.05)
    membership.admit([A])
    router.remove_reads = 10**9
    router.worker_errors = [503] * 10**4

    with pytest.raises(
        RouterMembershipError, match=r"Last failed read: GET /workers/w0: HTTP 503"
    ):
        membership.retire(A)


def test_an_unconfirmed_removal_names_an_unreadable_listing(router: _FakeRouter):
    membership = _membership(settle_timeout_s=0.05)
    membership.admit([A])
    worker_id = router.ids[A]
    router.listing_down = True

    with pytest.raises(
        RouterMembershipError, match="Last failed read: GET /workers: ConnectionError"
    ):
        membership.retire(A)

    assert membership.receipts() == {A: worker_id}


def test_retry_confirms_a_removal_that_settled_late(router: _FakeRouter):
    membership = _membership(settle_timeout_s=0.05)
    membership.admit([A])
    router.remove_reads = 10**9

    with pytest.raises(RouterMembershipError, match="Could not confirm"):
        membership.retire(A)
    assert membership.receipts() == {A: router.ids[A]}
    # The router finishes the removal later; the retry gets 404 and confirms it.
    router.jobs[A]["reads"] = 1
    router.get(WORKERS, timeout=1.0)

    membership.retire(A)

    assert router.registered == {}
    assert membership.receipts() == {}


def test_a_listed_unknown_admission_is_kept_as_a_receipt(router: _FakeRouter):
    router.lose_reply.add(A)
    membership = _membership()
    with pytest.raises(AdmissionUnknownError):
        membership.admit([A])
    router.get(WORKERS, timeout=1.0)
    router.get(WORKERS, timeout=1.0)
    router.fail_remove.add(A)

    with pytest.raises(RouterMembershipError, match="remove job .* failed"):
        membership.retire(A)

    assert membership.receipts() == {A: router.ids[A]}
    assert membership.unknown_admissions() == []
    router.fail_remove.clear()
    membership.retire(A)
    assert router.registered == {}


def test_failed_remove_keeps_the_receipt(router: _FakeRouter):
    membership = _membership()
    membership.admit([A])
    router.fail_remove.add(A)

    with pytest.raises(RouterMembershipError, match="remove job .* failed"):
        membership.retire(A)

    assert membership.receipts() == {A: router.ids[A]}


def test_retire_fails_at_once_when_the_router_is_unreachable(
    router: _FakeRouter, clock: _Clock
):
    """Shutdown with a dead router must not wait out the timeout per engine."""
    membership = _membership(settle_timeout_s=30.0, poll_interval_s=1.0)
    membership.admit([A, B])
    admitted_at = clock.now
    router.down = True

    with pytest.raises(
        RouterMembershipError, match=f"{A} left the router: it is unreachable"
    ):
        membership.retire_all()

    assert clock.now == admitted_at
    assert membership.receipts() == {A: router.ids[A], B: router.ids[B]}


def test_retire_of_a_url_never_admitted_is_a_noop(router: _FakeRouter):
    _membership().retire(A)
    assert router.jobs == {}


def test_retire_all_attempts_every_receipt(router: _FakeRouter):
    membership = _membership()
    membership.admit([A, B])
    router.fail_remove.add(A)

    with pytest.raises(RouterMembershipError, match=A):
        membership.retire_all()

    assert list(router.registered.values()) == [A]
    assert membership.receipts() == {A: router.ids[A]}


def test_close_admission_refuses_admits_but_not_retirement(router: _FakeRouter):
    membership = _membership()
    membership.admit([A])
    membership.close_admission()

    with pytest.raises(RouterMembershipError, match="closed"):
        membership.admit([B])
    membership.retire_all()

    assert router.delivered_posts == [A]
    assert router.registered == {}


def test_listed_urls_returns_every_entry(router: _FakeRouter):
    router.leave_entry(C)
    membership = _membership()
    membership.admit([A])

    assert membership.listed_urls() == [A, C]


def test_listed_urls_fails_when_the_router_cannot_be_listed(router: _FakeRouter):
    router.listing_down = True

    with pytest.raises(RouterMembershipError, match="Could not list"):
        _membership().listed_urls()
