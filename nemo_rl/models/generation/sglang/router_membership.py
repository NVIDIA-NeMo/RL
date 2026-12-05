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

"""The only code that adds SGLang servers to the router or removes them.

sglang-router runs each add and remove as a queued job and replies 202 first.
Posting a URL twice queues a second add under the same worker id. A successful
job leaves no status behind, and a failed one shows in ``GET /workers/{id}`` only
for a while. So ``RouterMembership`` posts each URL at most once and checks every
outcome by reading the router back.
"""

import time

import ray
import requests

from nemo_rl.models.generation.sglang.utils.ip_port_utils import server_url

# Timeout for one HTTP call to the router.
ROUTER_REQUEST_TIMEOUT_S = 5.0
# Timeout for an add job, from when the router starts it, or a remove job, from
# the DELETE.
ROUTER_SETTLE_TIMEOUT_S = 30.0
# Timeout for queued adds while none of them starts. sglang-router 0.3.2 runs 10
# jobs at once by default, and an add can hold its slot about 30 s while its
# optional tokenizer step waits for the Hub.
ROUTER_QUEUE_TIMEOUT_S = 60.0
_POLL_INTERVAL_S = 0.2


class RouterMembershipError(RuntimeError):
    """The router refused or failed an add or a remove, or it did not settle."""


class AdmissionUnknownError(RouterMembershipError):
    """The router may or may not have admitted a server.

    The add request or its reply was lost or unreadable, or the add did not
    settle in time.
    The URL is not posted again; only a later ``GET /workers`` listing can show
    that it was admitted.
    """


class RouterMembership:
    """Admits SGLang servers to the router and retires them, keeping receipts.

    ``SGLangGeneration`` runs one as a Ray actor, so every router write has one
    owner, whichever process asks for it. A receipt maps a URL to its router
    worker id. Each engine incarnation has its own URL, so a URL is admitted at
    most once.

    Args:
        router_ip: Router host.
        router_port: Router port.
        request_timeout_s: Timeout for each HTTP call to the router.
        settle_timeout_s: Timeout for an add job, from when the router starts
            it, or a remove job, from the DELETE.
        queue_timeout_s: Timeout for queued adds while none of them starts.
        poll_interval_s: Delay between reads while waiting.
    """

    def __init__(
        self,
        router_ip: str,
        router_port: int,
        *,
        request_timeout_s: float = ROUTER_REQUEST_TIMEOUT_S,
        settle_timeout_s: float = ROUTER_SETTLE_TIMEOUT_S,
        queue_timeout_s: float = ROUTER_QUEUE_TIMEOUT_S,
        poll_interval_s: float = _POLL_INTERVAL_S,
    ):
        self._workers_url = f"http://{router_ip}:{router_port}/workers"
        self._request_timeout_s = request_timeout_s
        self._settle_timeout_s = settle_timeout_s
        self._queue_timeout_s = queue_timeout_s
        self._poll_interval_s = poll_interval_s
        # URL -> router worker id, for every confirmed admission not yet retired.
        self._receipts: dict[str, str] = {}
        # URLs whose admission outcome is unknown (see AdmissionUnknownError).
        self._unknown: set[str] = set()
        # Every URL an admit call posted or found listed, so none is posted twice.
        self._submitted: set[str] = set()
        self._admission_open = True

    def receipts(self) -> dict[str, str]:
        """Return the confirmed admissions that are not retired yet."""
        return dict(self._receipts)

    def unknown_admissions(self) -> list[str]:
        """Return the URLs whose admission outcome is unknown."""
        return sorted(self._unknown)

    def close_admission(self) -> None:
        """Refuse every later ``admit``. Retirement stays available."""
        self._admission_open = False

    def admit(self, urls: list[str]) -> None:
        """Add servers to the router and wait until each one is registered.

        Each unlisted URL is posted first, then each is settled on its own, so
        one failure neither hides another nor undoes a success. An add's
        ``settle_timeout_s`` starts when a read first shows its job started.
        Until then the add is queued. Queued adds are given up only when a
        round of reads that began ``queue_timeout_s`` after the last start seen
        finds no new start. A URL the router already lists, also as
        ``<url>@<rank>``, was added by someone else, likely an earlier run: it
        is not posted, it fails, and its entry is left alone.

        Raises:
            AdmissionUnknownError: An outcome is unknown for at least one URL.
            RouterMembershipError: Admission is closed, an earlier call posted a
                URL or found it listed, the router could not be listed, a URL
                was already listed, or the router refused or failed an add.
        """
        if not self._admission_open:
            raise RouterMembershipError(f"Admission is closed; refusing to add {urls}.")
        reused = [url for url in urls if url in self._submitted]
        if reused:
            raise RouterMembershipError(
                f"{reused} were already posted or found listed by an earlier admit; "
                "a serving URL is admitted at most once."
            )

        failed: list[str] = []
        unknown: list[str] = []
        waiting: dict[str, str] = {}
        listed = {
            server_url(entry): entry for entry in self._listing_before_admission()
        }
        for url in urls:
            self._submitted.add(url)
            if url in listed:
                as_entry = f" (as {listed[url]})" if listed[url] != url else ""
                failed.append(
                    f"{url} was already registered in the router{as_entry} by an add "
                    "this run did not make, so it may have served before this run "
                    "admitted it (likely an add an earlier run queued for the same "
                    "URL); it is left in the router"
                )
                continue
            try:
                waiting[url] = self._post(url)
            except AdmissionUnknownError as exc:
                self._unknown.add(url)
                unknown.append(str(exc))
            except RouterMembershipError as exc:
                failed.append(str(exc))

        started: dict[str, float] = {}
        last_read_error: dict[str, str] = {}
        last_start = time.monotonic()
        while waiting:
            round_start = time.monotonic()
            progressed = False
            for url, worker_id in list(waiting.items()):
                state, detail = self._worker_state(worker_id)
                now = time.monotonic()
                if state in ("unknown", "unreachable"):
                    last_read_error[url] = detail
                else:
                    last_read_error.pop(url, None)
                # Until a read shows its job started, the add stays on the
                # queue clock.
                if state in ("running", "registered", "failed") and url not in started:
                    started[url] = last_start = now
                    progressed = True
                if state == "registered":
                    self._receipts[url] = worker_id
                elif state == "failed":
                    failed.append(f"the router's add job for {url} failed: {detail}")
                elif url in started and now - started[url] >= self._settle_timeout_s:
                    self._unknown.add(url)
                    unknown.append(
                        f"{url} was not registered within {self._settle_timeout_s}s "
                        f"of its add job starting{_last_error(last_read_error, url)}"
                    )
                else:
                    continue
                del waiting[url]
            # From round_start, not now: a job can start after its read and
            # show only in the next round.
            queued = [url for url in waiting if url not in started]
            if (
                queued
                and not progressed
                and round_start - last_start >= self._queue_timeout_s
            ):
                for url in queued:
                    self._unknown.add(url)
                    unknown.append(
                        f"{url} was still queued in the router after no add started "
                        f"for {self._queue_timeout_s}s{_last_error(last_read_error, url)}"
                    )
                    del waiting[url]
            if waiting:
                time.sleep(self._poll_interval_s)

        if unknown:
            raise AdmissionUnknownError("; ".join(unknown + failed))
        if failed:
            raise RouterMembershipError("; ".join(failed))

    def retire(self, url: str) -> None:
        """Remove a server from the router and wait until it is gone.

        The receipt is kept until then, so a failed retirement can be retried.
        An unknown admission is first looked up in ``GET /workers`` and, if
        listed, becomes a receipt; a URL that was never admitted needs nothing.

        Raises:
            AdmissionUnknownError: The admission is unknown and the URL is not
                listed, so its absence cannot be confirmed.
            RouterMembershipError: The router could not be listed, or the remove
                failed or did not settle.
        """
        worker_id = self._receipts.get(url)
        if worker_id is None and url in self._unknown:
            listed, error = self._listed_ids()
            if listed is None:
                raise RouterMembershipError(
                    f"Could not list router workers to look up {url}: {error}"
                )
            worker_id = listed.get(url)
            if worker_id is None:
                raise AdmissionUnknownError(
                    f"{url} has an unknown admission and is not listed, so its "
                    "absence from the router cannot be confirmed."
                )
            self._receipts[url] = worker_id
            self._unknown.discard(url)
        if worker_id is None:
            return
        self._remove(url, worker_id)
        del self._receipts[url]

    def retire_all(self) -> None:
        """Retire every receipt and every unknown admission, then report failures.

        Raises:
            RouterMembershipError: At least one retirement failed; the rest were
                still attempted.
        """
        failures = []
        for url in sorted(set(self._receipts) | self._unknown):
            try:
                self.retire(url)
            except RouterMembershipError as exc:
                failures.append(str(exc))
        if failures:
            raise RouterMembershipError("; ".join(failures))

    def listed_urls(self) -> list[str]:
        """Return every URL the router lists, whoever added it.

        Raises:
            RouterMembershipError: The router could not be listed.
        """
        listed, error = self._listed_ids()
        if listed is None:
            raise RouterMembershipError(f"Could not list the router's workers: {error}")
        return sorted(listed)

    def _listing_before_admission(self) -> dict[str, str]:
        """Read ``GET /workers`` before posting, retrying until the settle timeout.

        Raises:
            RouterMembershipError: The router could not be listed in time.
        """
        deadline = time.monotonic() + self._settle_timeout_s
        while True:
            listed, error = self._listed_ids()
            if listed is not None:
                return listed
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(self._poll_interval_s, remaining))
            # Checked after waking too, so no read starts past the deadline.
            if time.monotonic() >= deadline:
                raise RouterMembershipError(
                    f"Could not list the router's workers before admitting: {error}"
                )

    def _remove(self, url: str, worker_id: str) -> None:
        """Delete one worker and wait until the router no longer has it.

        Gone means ``GET /workers/{id}`` answers 404 and ``GET /workers`` does
        not list the URL. The router queues a removal before replying, so a
        DELETE whose reply was lost is checked the same way. If the first read
        after it gets no reply either, the router is unreachable and this fails
        at once; an error reply keeps it waiting.

        Raises:
            RouterMembershipError: The router refused or failed the remove, was
                unreachable, or did not confirm it within the settle timeout.
        """
        lost_reply = ""
        try:
            response = requests.delete(
                f"{self._workers_url}/{worker_id}", timeout=self._request_timeout_s
            )
        except requests.RequestException as exc:
            lost_reply = f" The DELETE got no reply: {exc}"
        else:
            if not response.ok and response.status_code != 404:
                raise RouterMembershipError(
                    f"Router refused to remove {url}: HTTP {response.status_code} "
                    f"{response.text}"
                )

        deadline = time.monotonic() + self._settle_timeout_s
        first_read = True
        last_error = ""
        while True:
            state, detail = self._worker_state(worker_id)
            if lost_reply and first_read and state == "unreachable":
                raise RouterMembershipError(
                    f"Could not confirm that {url} left the router: it is "
                    f"unreachable ({detail}).{lost_reply}"
                )
            first_read = False
            last_error = (
                f"GET /workers/{worker_id}: {detail}"
                if state in ("unknown", "unreachable")
                else ""
            )
            listed, error = self._listed_ids() if state == "absent" else (None, "")
            if listed is not None and url not in listed:
                return
            if state == "absent" and listed is None:
                last_error = f"GET /workers: {error}"
            if state == "failed":
                raise RouterMembershipError(
                    f"The router's remove job for {url} failed: {detail}"
                )
            if time.monotonic() >= deadline:
                raise RouterMembershipError(
                    f"Could not confirm that {url} left the router within "
                    f"{self._settle_timeout_s}s of its removal."
                    + (f" Last failed read: {last_error}." if last_error else "")
                    + lost_reply
                )
            time.sleep(self._poll_interval_s)

    def _post(self, url: str) -> str:
        """Submit one add job and return the worker id the router reserved."""
        try:
            response = requests.post(
                self._workers_url,
                json={"url": url, "worker_type": "regular"},
                timeout=self._request_timeout_s,
            )
        except requests.RequestException as exc:
            raise AdmissionUnknownError(f"Adding {url} got no reply: {exc}") from exc
        if not response.ok:
            raise RouterMembershipError(
                f"Router refused to add {url}: HTTP {response.status_code} "
                f"{response.text}"
            )
        try:
            return str(response.json()["worker_id"])
        except (KeyError, TypeError, ValueError) as exc:
            # The router accepted the add, so a job may be running for it.
            raise AdmissionUnknownError(
                f"Adding {url} returned no worker id: {response.text}"
            ) from exc

    def _worker_state(self, worker_id: str) -> tuple[str, str]:
        """Return one worker's state and, for a failure, why.

        ``registered`` means the router routes to the worker: it is healthy or
        its add job finished. The job can run on after the worker is healthy,
        while its optional tokenizer step waits for the Hub. ``queued`` and
        ``running`` mean the job waits for or holds a router job slot,
        ``failed`` that it failed, and ``absent`` that the router has no such
        worker. ``unreachable`` (no reply) and ``unknown`` (an HTTP error other
        than 404, or an unreadable reply) are failed reads, with the reason as
        the second value.
        """
        try:
            response = requests.get(
                f"{self._workers_url}/{worker_id}", timeout=self._request_timeout_s
            )
        except requests.RequestException as exc:
            return "unreachable", str(exc)
        if response.status_code == 404:
            return "absent", ""
        if not response.ok:
            return "unknown", f"HTTP {response.status_code}"
        try:
            worker = response.json()
            job_status = worker.get("job_status")
        except (AttributeError, ValueError):
            return "unknown", f"unreadable reply: {response.text[:200]}"
        if job_status is not None and job_status.get("status") == "failed":
            return "failed", str(job_status.get("message") or "no reason given")
        if job_status is None or worker.get("is_healthy") is True:
            return "registered", ""
        if job_status.get("status") == "pending":
            return "queued", ""
        return "running", ""

    def _listed_ids(self) -> tuple[dict[str, str] | None, str]:
        """Map each URL in ``GET /workers`` to its worker id; None and why if unreadable."""
        try:
            response = requests.get(self._workers_url, timeout=self._request_timeout_s)
            response.raise_for_status()
            return {
                worker["url"]: str(worker["id"])
                for worker in response.json()["workers"]
            }, ""
        except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
            return None, f"{type(exc).__name__}: {exc}"


def _last_error(last_read_error: dict[str, str], url: str) -> str:
    """Name the last failed read of *url*, for an error message."""
    detail = last_read_error.get(url)
    return f" (last failed read: {detail})" if detail else ""


RouterMembershipActor = ray.remote(num_cpus=0, num_gpus=0)(RouterMembership)
