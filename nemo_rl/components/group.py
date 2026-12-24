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
"""Several generators behind one ``GeneratorAPI`` client.

``generator_group(members)`` returns a client whose transport sends every call
to each member generator, in parallel, and merges their answers, so the
controller and the weight synchronizers drive N generators exactly as they
drive one. The members serve the same model with the same recipe; they may run
in different jobs and use different parallel layouts.

Every member pauses and updates together (lockstep), so one weight version
covers all of them. A collective (NCCL) weight update uses one communicator for
the trainer and every member, each member's ranks after the previous members'. A call succeeds only if it succeeds on every member; the
first member error is raised, with a note naming the member.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from nemo_rl.components.api import GeneratorAPI, GeneratorInfo
from nemo_rl.components.client import ComponentClient

# GeneratorInfo fields merge_generator_infos combines across members. Every other
# field must agree, so a field added to GeneratorInfo is checked by default rather
# than silently taken from the first member.
_MERGED_FIELDS = frozenset({"capabilities", "openai_base_urls", "world_size"})
_SHARED_FIELDS = tuple(
    field.name
    for field in dataclasses.fields(GeneratorInfo)
    if field.name not in _MERGED_FIELDS
)


def merge_generator_infos(
    infos: Sequence[GeneratorInfo], labels: Sequence[str]
) -> GeneratorInfo:
    """One ``describe()`` for the group.

    Shared facts must agree; capabilities are those every member has; each
    member's OpenAI URLs are listed in member order; the weight-update world size
    is the members' total (None when any member does not report it).
    """
    first = infos[0]
    for name in _SHARED_FIELDS:
        values = {label: getattr(info, name) for label, info in zip(labels, infos)}
        if len({repr(value) for value in values.values()}) > 1:
            raise ValueError(f"Generators disagree on {name}: {values}")
    sizes = [info.world_size for info in infos]
    return dataclasses.replace(
        first,
        capabilities=tuple(
            capability
            for capability in first.capabilities
            if all(info.supports(capability) for info in infos)
        ),
        openai_base_urls=tuple(url for info in infos for url in info.openai_base_urls),
        world_size=None if None in sizes else sum(s for s in sizes if s is not None),
    )


def _all_true(results: list[Any]) -> bool:
    return all(bool(result) for result in results)


def _agreed(operation: str) -> Callable[[list[Any]], Any]:
    def merge(results: list[Any]) -> Any:
        if any(result != results[0] for result in results[1:]):
            raise ValueError(f"Generators returned different {operation} results")
        return results[0]

    return merge


def _summed_counts(results: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {}
    for counts in results:
        for name, value in counts.items():
            totals[name] = totals.get(name, 0) + value
    return totals


def _per_member(results: list[dict[str, Any]]) -> dict[str, Any]:
    # Rates and means do not add up across engines, so each member keeps its own.
    return {
        f"generator{index}/{name}": value
        for index, metrics in enumerate(results)
        for name, value in metrics.items()
    }


def _logger_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    # Per-worker series are keyed by the worker's index in its own member; shift
    # each member's indices past the previous members' so none collide.
    merged: dict[str, Any] = {}
    base = 0
    for index, metrics in enumerate(results):
        width = 0
        for name, value in metrics.items():
            if isinstance(value, dict) and all(isinstance(k, int) for k in value):
                series = merged.setdefault(name, {})
                for worker, samples in value.items():
                    series[base + worker] = samples
                    width = max(width, worker + 1)
            else:
                merged[f"generator{index}/{name}"] = value
        base += width
    return merged


_METRICS_MERGE: dict[str, Callable[[list[dict[str, Any]]], dict[str, Any]]] = {
    "step": _per_member,
    "logger": _logger_metrics,
    "prefix_counts": _summed_counts,
}


def _resume_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    progress = [item for result in results for item in result["progress"] or ()]
    errors = [result["progress_error"] for result in results]
    invalidated = [result["kv_cache_invalidated"] for result in results]
    return {
        "progress": progress
        if any(result["progress"] is not None for result in results)
        else None,
        "progress_error": "; ".join(e for e in errors if e is not None) or None,
        "resumed": all(result["resumed"] for result in results),
        # A member that paused natively cleared its cache at pause time.
        "kv_cache_invalidated": None
        if all(value is None for value in invalidated)
        else all(value is not False for value in invalidated),
    }


def _delta_receivers(results: list[dict[str, list[Any]]]) -> dict[str, list[Any]]:
    return {
        key: [address for result in results for address in result[key]]
        for key in ("receiver_urls", "relay_addresses")
    }


# How each operation's member results become the group's result. Every operation
# needs a rule here or in _SPECIAL_OPERATIONS, so a new one cannot fall to a default
# that would turn a dict or list result into a bool.
_MERGE: dict[str, Callable[[list[Any]], Any]] = {
    "finish_generation": _all_true,
    "prepare_delta_update": _all_true,
    "prepare_for_generation": _all_true,
    "receive_weights": _all_true,
    "shutdown": _all_true,
    "snapshot_metrics": lambda results: None,
    "stop_delta_receivers": lambda results: None,
    "start_token_capture": _agreed("start_token_capture"),
    "prepare_refit_info": _agreed("prepare_refit_info"),
    "start_delta_receivers": _delta_receivers,
}
# Operations GroupTransport.call merges itself.
_SPECIAL_OPERATIONS = frozenset(
    {
        "describe",
        "get_metrics",
        "pause_for_weight_update",
        "resume_after_weight_update",
        "join_weight_group",
    }
)


class GroupTransport:
    """Carry each ``GeneratorAPI`` call to every member client and merge results."""

    in_process = False

    def __init__(
        self,
        members: Sequence[ComponentClient[GeneratorAPI]],
        *,
        labels: Sequence[str] | None = None,
    ) -> None:
        """Wrap ``members``, at least two, each a ``GeneratorAPI`` client.

        Args:
            members: The member generators' clients, in a fixed order.
            labels: How errors name each member (e.g. its endpoint).
        """
        if len(members) < 2:
            raise ValueError("A generator group needs at least two members")
        self.members = list(members)
        self.labels = list(labels or (f"generator {i}" for i in range(len(members))))
        if len(self.labels) != len(self.members):
            raise ValueError("Give one label per member")
        # What each member answered to the last pause, so each resumes as it paused.
        self._paused: list[bool] | None = None
        self._calls: ThreadPoolExecutor | None = None
        self._fanout: ThreadPoolExecutor | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_calls"] = state["_fanout"] = None
        return state

    def call(self, operation: str, inputs: dict[str, Any]) -> Any:
        if operation == "describe":
            return merge_generator_infos(
                self._on_each(lambda _, member: member.info), self.labels
            )
        if operation == "get_metrics":
            merge = _METRICS_MERGE.get(inputs["kind"])
            if merge is None:
                raise ValueError(f"Unknown generation metrics kind {inputs['kind']!r}")
            return merge(self._call_each(operation, inputs))
        if operation == "pause_for_weight_update":
            paused = [bool(result) for result in self._call_each(operation, inputs)]
            self._paused = paused
            return all(paused)
        if operation == "resume_after_weight_update":
            paused, self._paused = self._paused, None
            each = [
                {**inputs, "paused": paused[i] if paused else inputs["paused"]}
                for i in range(len(self.members))
            ]
            return _resume_results(self._on_each_with(operation, each))
        if operation == "join_weight_group":
            # One communicator for all: each member's ranks follow the previous
            # members', so one broadcast from the trainer reaches every generator.
            sizes = [member.info.world_size for member in self.members]
            if None in sizes:
                raise ValueError(
                    "Every generator must report its weight-update world size"
                )
            offsets = [sum(sizes[:index]) for index in range(len(sizes))]
            each = [{**inputs, "rank_offset": offset} for offset in offsets]
            return _all_true(self._on_each_with(operation, each))
        if operation == "start_delta_receivers" and inputs["transport"] == "zmq":
            raise NotImplementedError(
                "A ZeroMQ delta weight update cannot span several generators yet; "
                "use vllm_s3_sparse"
            )
        return _MERGE[operation](self._call_each(operation, inputs))

    def submit(self, operation: str, inputs: dict[str, Any]) -> Future[Any]:
        if self._calls is None:
            self._calls = ThreadPoolExecutor(thread_name_prefix="generator-group")
        return self._calls.submit(self.call, operation, inputs)

    def close(self) -> None:
        for executor in (self._calls, self._fanout):
            if executor is not None:
                executor.shutdown(wait=False)
        self._calls = self._fanout = None
        for member in self.members:
            member.close()

    def _call_each(self, operation: str, inputs: dict[str, Any]) -> list[Any]:
        return self._on_each_with(operation, [inputs] * len(self.members))

    def _on_each_with(
        self, operation: str, inputs: Sequence[dict[str, Any]]
    ) -> list[Any]:
        return self._on_each(lambda i, member: member.call(operation, **inputs[i]))

    def _on_each(self, run: Callable[[int, ComponentClient[Any]], Any]) -> list[Any]:
        """Run ``run(index, member)`` on every member at once; raise the first error.

        Members run concurrently because some operations (a collective weight
        update) only return once every member has joined in.
        """
        if self._fanout is None:
            self._fanout = ThreadPoolExecutor(
                max_workers=4 * len(self.members), thread_name_prefix="generator-member"
            )
        futures = [
            self._fanout.submit(run, index, member)
            for index, member in enumerate(self.members)
        ]
        results, failure = [], None
        for label, future in zip(self.labels, futures):
            try:
                results.append(future.result())
            except BaseException as error:  # noqa: BLE001 - every member settles first
                if failure is None:
                    error.add_note(f"from {label}")
                    failure = error
        if failure is not None:
            raise failure
        return results


def generator_group(
    members: Sequence[ComponentClient[GeneratorAPI]],
    *,
    labels: Sequence[str] | None = None,
) -> ComponentClient[GeneratorAPI]:
    """One ``GeneratorAPI`` client for several generators (see module docstring)."""
    return ComponentClient(GeneratorAPI, GroupTransport(members, labels=labels))
