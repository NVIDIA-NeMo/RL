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

"""Instrumentation helpers that attach efficiency tags.

Algorithms should import ``managed_span`` / ``trace_fn`` from here (not raw
nemo-lens) so every leaf span gets ``rl.bucket`` when applicable.

Shared bucket tokens are ``productive`` | ``overhead`` | ``idle`` | ``wasted``.
Umbrella groups (``job``, ``step``, ``rollout``, …) are timed but not tagged;
open those through ``umbrella_span`` / ``umbrella_trace_fn`` with the group's
``U_`` alias, so the call site says which of the two it is.
"""

from __future__ import annotations

import functools
import inspect
import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    Final,
    Iterator,
    Mapping,
    Optional,
    TypeVar,
    cast,
)

from nemo.lens import (
    is_span_group_enabled,
    span_cm,
)
from nemo.lens import (
    managed_span as _managed_span,
)
from nemo.lens import (
    safe_set_span_attributes as _safe_set_span_attributes,
)
from nemo.lens import (
    span_attributes as _span_attributes,
)

# Which algorithm a run is: "grpo", "ppo", "dpo". Named here, not imported from
# lens's semconv, even though lens declares the same string: lens declares it
# and reads it nowhere, so importing it buys a dependency with no contract
# behind it, and RL is the only producer. Same rule as every other ``rl.*`` key
# in this module -- RL names the properties that are RL's.
RL_ALGORITHM = "rl.algorithm"

from nemo_rl.telemetry.span_groups import UMBRELLA_GROUP_VALUES, RLSpanGroup
from nemo_rl.telemetry.vocabulary import (
    INIT_TOTAL_CATEGORY,
    RUN_WINDOW_WALL_CLOCK_CATEGORIES,
)

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer

logger = logging.getLogger(__name__)

# OTel / OneLogger-shared attribute key (flat sinks encode this in the name).
RL_BUCKET_ATTR = "rl.bucket"

# Raw efficiency-category label, so consumers can group idle time by cause
# without parsing it back out of the span name.
RL_EFFICIENCY_CATEGORY_ATTR = "rl.efficiency.category"

# Training step the span belongs to, 1-based and counted across the whole run
# rather than reset per epoch. Set once per step by :func:`iteration_scope`, so
# a leaf does not have to be threaded the counter to be filterable by step.
RL_ITERATION_ATTR = "rl.iteration"

# Retry count for a wait that one span covers rather than one span per poll.
# Without it the coalesced span's duration is unreadable: the same ten seconds
# could be two thousand clean 5ms polls or two hundred polls whose selection
# work ran long, which are opposite diagnoses.
RL_IDLE_POLLS_ATTR = "rl.idle.polls"

__all__ = [
    "NO_SPAN",
    "managed_span",
    "umbrella_span",
    "streaming_umbrella_span",
    "trace_fn",
    "umbrella_trace_fn",
    "span_cm",
    "is_span_group_enabled",
    "safe_set_span_attributes",
    "RL_BUCKET_ATTR",
    "Bucket",
    "UMBRELLA_GROUPS",
    "EFFICIENCY_CATEGORY_BUCKET",
    "bucket_for_span_group",
    "bucket_for_efficiency_category",
    "current_trace_carrier",
    "remote_trace_context",
    "dispatch_with_trace_context",
    "trace_context_kwargs",
    "accepts_trace_context",
    "TRACE_CARRIER_KWARG",
    "bucket_scope",
    "iteration_scope",
    "per_prompt_scope",
    "in_per_prompt_scope",
    "efficiency_span",
    "start_efficiency_span",
    "startup_span",
    "setup_span",
    "evaluate_span",
    "checkpoint_finalize_span",
    "RL_ALGORITHM",
    "RL_EFFICIENCY_CATEGORY_ATTR",
    "RL_IDLE_POLLS_ATTR",
    "RL_ITERATION_ATTR",
]


def safe_set_span_attributes(span: Optional[Any], attributes: dict[str, Any]) -> None:
    """Like the lens helper, but a no-op when *span* is None.

    Every span helper in this module yields None for a disabled group, and lens's
    version dereferences the span, so the raw one turns "telemetry is off" into
    an ``AttributeError`` at the call site. Absorbing that here rather than
    asking each caller to guard: the guard is invisible when it is missing (the
    disabled path is the one nobody exercises locally) and the failure lands in
    production code that has nothing to do with telemetry.
    """
    if span is None:
        return
    _safe_set_span_attributes(span, attributes)


class Bucket(str, Enum):
    """Shared goodput buckets."""

    PRODUCTIVE = "productive"
    OVERHEAD = "overhead"
    IDLE = "idle"
    WASTED = "wasted"


# Span groups that are umbrellas / lifecycle only — no rl.bucket tag. Exactly
# the U_ aliases, so it is read off the class: a new alias missing from a
# hand-written set would be treated as a leaf and silently given a bucket.
# Why each is an umbrella is documented on the alias itself; the short version
# is that their spans nest or overlap, so summing them by rl.bucket would
# report a multiple of the wall clock they happened in.
UMBRELLA_GROUPS: frozenset[str] = UMBRELLA_GROUP_VALUES

# Default classification for RLSpanGroup members that are leaf work.
# logprob / advantage count as overhead (prep), not the productive policy
# gradient update itself.
#
# Every key is a group something here actually emits. A bucket for a group with
# no call site is unreachable by construction -- this map is consulted only by
# NeMo-RL's own managed_span wrapper -- so an entry added ahead of its emitter
# is dead code that pre-commits the goodput classification without review.
_DEFAULT_GROUP_BUCKET: Mapping[str, Bucket] = {
    RLSpanGroup.GENERATION: Bucket.PRODUCTIVE,
    RLSpanGroup.REWARD: Bucket.PRODUCTIVE,
    RLSpanGroup.POLICY_UPDATE: Bucket.PRODUCTIVE,
    RLSpanGroup.DATA_PROCESSING: Bucket.OVERHEAD,
    RLSpanGroup.DATA_PLANE: Bucket.OVERHEAD,
    RLSpanGroup.CHECKPOINT: Bucket.OVERHEAD,
    RLSpanGroup.LOGPROB: Bucket.OVERHEAD,
    RLSpanGroup.ADVANTAGE: Bucket.OVERHEAD,
}

# Async efficiency category labels → bucket. Not RLSpanGroup members.
#
# The keys mirror ``WALL_CLOCK_EFFICIENCY_CATEGORIES`` +
# ``THREAD_ACCUMULATED_EFFICIENCY_CATEGORIES`` in ``nemo_rl/algorithms/utils.py``;
# a test keeps the two lists from drifting apart.
#
# The two halves are NOT interchangeable as spans. The wall-clock half is
# driver-side and sequential, so :func:`efficiency_span` can emit it directly —
# ``idle/buffer_starvation`` / ``idle/refit_bubble`` do exactly that in
# ``nemo_rl/algorithms/grpo.py``.
#
# One wall-clock category stays Timer-only. ``idle/validation`` wraps
# ``validate()``, which is already accounted as ``overhead``: its
# ``rl.grpo.evaluate`` umbrella wraps the generate calls in
# :func:`bucket_scope`, so on the sync rollout path the ``rl.vllm.generate``
# spans inside it carry ``overhead``. A bucketed span over the same interval
# would be counted a second time by a rollup that sums durations by
# ``rl.bucket``, and as ``idle`` it would contradict the label its own children
# carry. (On the async path there are no such children — ``generate_async``
# carries no span today — but the window is the same one, so the same
# accounting applies.)
#
# ``init/total`` is a span too, but an unbucketed one — it runs before the
# per-step loop, concurrently with the generation fleet filling the buffer, so
# it fills no step-level gap and cannot be summed beside the work it waits on.
#
# The collector-side half cannot be summed against a driver-side denominator:
# it is timed in another process, concurrently with the driver's timeline, and
# the batch-worker categories accumulate across threads (thread-seconds), so
# they can exceed the wall time they happened in. Two of them are still worth
# seeing in a trace and are emitted as *unbucketed* spans — see
# :data:`UNBUCKETED_SPAN_CATEGORIES`. The other two stay ``Timer``-only,
# reported as ``efficiency/*`` scalars from
# ``async_utils/trajectory_collector.py``: ``idle/buffer_full_backoff`` is a
# precomputed duration spanning a retry loop with no block to wrap, and
# ``wasted/failed_trajectory`` covers the same window as the enclosing
# ``rl.grpo.generation`` span.
#
# Every category below is exported as the ``rl.efficiency.seconds`` metric (see
# ``nemo_rl/telemetry/metrics.py``); the per-entry notes say which are *also*
# spans, and why the rest are metric-only.
EFFICIENCY_CATEGORY_BUCKET: Mapping[str, Bucket] = {
    # Metric + span, but the span is unbucketed (trace-only) — see
    # UNBUCKETED_SPAN_CATEGORIES.
    INIT_TOTAL_CATEGORY: Bucket.OVERHEAD,
    "idle/buffer_starvation": Bucket.IDLE,  # metric + span rl.idle.buffer_starvation
    "idle/refit_bubble": Bucket.IDLE,  # metric + span rl.idle.refit_bubble
    "idle/validation": Bucket.IDLE,  # metric only — span double-counts generate
    "idle/buffer_full_backoff": Bucket.IDLE,  # metric only — thread-seconds
    # Metric + span, but the span is unbucketed (trace-only): timed on the
    # collector's loop thread, concurrently with the driver's timeline.
    "idle/generation_limit_pause": Bucket.IDLE,
    "idle/refit_event_wait": Bucket.IDLE,
    "wasted/failed_trajectory": Bucket.WASTED,  # metric only — thread-seconds
}


def bucket_for_span_group(group: str) -> Optional[Bucket]:
    """Return the goodput bucket for a span group, or None if umbrella / unknown.

    Unknown non-umbrella groups default to ``overhead`` so new leaves are not
    silently dropped from the denominator.
    """
    if group in UMBRELLA_GROUPS:
        return None
    if group in _DEFAULT_GROUP_BUCKET:
        return _DEFAULT_GROUP_BUCKET[group]
    return Bucket.OVERHEAD


def bucket_for_efficiency_category(category: str) -> Optional[Bucket]:
    """Return the bucket for an async efficiency category label, if known."""
    return EFFICIENCY_CATEGORY_BUCKET.get(category)


# The two waits on the collector's single collection-loop thread. Both consumers
# of this set follow from that one fact, so it is defined once:
#
# * As spans they are trace-only (no ``rl.bucket``). The phase is real and worth
#   seeing in a waterfall, but the collector's wall clock runs concurrently
#   with the driver's, so summing these against a driver-side denominator
#   overcounts. Leaving the attribute off means a bucket rollup skips them by
#   construction rather than by convention.
# * As metrics they are ``collector_wall_clock`` rather than ``thread_seconds``
#   (see ``nemo_rl/telemetry/metrics.py``): being single-threaded
#   ``Event.wait()`` calls, they cannot exceed the wall time they happened in,
#   unlike the batch-worker categories they otherwise sit beside.
COLLECTOR_LOOP_CATEGORIES: frozenset[str] = frozenset(
    {
        "idle/refit_event_wait",
        "idle/generation_limit_pause",
    }
)

# Categories emitted as spans but without ``rl.bucket``: worth seeing in a
# waterfall, not safe to add to a driver-side denominator.
#
# ``init/total`` is here for the same reason as the collector's waits, arrived
# at from the other side. It is the driver blocking until the replay buffer has
# a full batch, so on the driver's own clock it is honest idle time -- but the
# generation fleet is busy for that entire window, and its ``rl.grpo.generation``
# spans join this trace. Bucketing both would charge the same wall clock to two
# buckets at once. The ``init/total`` *metric* keeps its bucket: it is read as a
# single per-run number, not summed against sibling spans.
UNBUCKETED_SPAN_CATEGORIES: frozenset[str] = (
    COLLECTOR_LOOP_CATEGORIES | RUN_WINDOW_WALL_CLOCK_CATEGORIES
)


# Caller-supplied reclassification for spans opened further down the stack.
# The same function can be productive or not depending on why it was called —
# a generate() during validation advances no weights — and the span is opened by
# a decorator that cannot see its caller, so the intent has to travel with the
# execution context rather than the argument list.
_BUCKET_OVERRIDE: ContextVar[Optional[Bucket]] = ContextVar(
    "nemo_rl_bucket_override", default=None
)


@contextmanager
def bucket_scope(bucket: Bucket) -> Iterator[None]:
    """Reclassify every leaf span opened inside this block as *bucket*.

    For phases whose goodput meaning is set by the caller, not by the callee's
    span group. Validation is the motivating case: it generates through the same
    :data:`RLSpanGroup.GENERATION` path as training rollouts, but the tokens are
    scored and discarded, so counting them as ``productive`` overstates goodput.

    Applies to the group-derived bucket only. Umbrella groups stay unbucketed,
    a span that passes ``rl.bucket`` explicitly keeps it, and an
    :func:`efficiency_span` keeps its category's bucket — that one names the
    phase it measures, so a caller cannot make ``idle/refit_bubble``
    productive. So wrapping a region cannot start double-counting an interval
    that its children already account for.

    Propagates like any :class:`~contextvars.ContextVar`: to nested calls,
    and to coroutines started inside the block (``asyncio.run`` copies the
    current context), but not to raw threads or other processes.
    """
    token = _BUCKET_OVERRIDE.set(bucket)
    try:
        yield
    finally:
        _BUCKET_OVERRIDE.reset(token)


@contextmanager
def iteration_scope(iteration: int) -> Iterator[None]:
    """Stamp :data:`RL_ITERATION_ATTR` on every span opened inside this block.

    Wrap a training step once and its whole subtree -- leaves, checkpointing,
    rollout and generation spans -- becomes filterable by step. Threading the
    counter into each call site instead leaves the answer to "what else was
    happening in step 412" dependent on which sites remembered to pass it, and
    silently excludes every span added afterwards.

    A span that passes the attribute itself keeps its own value: lens starts the
    span before applying the caller's attributes, so those overwrite whatever
    the scope stamped on. ``evaluate_span`` relies on that, since validation
    also runs once before training and reports iteration 0 there.

    Only spans from the provider lens builds are stamped, which is every span
    NeMo-RL opens. Propagates like any :class:`~contextvars.ContextVar`: to
    nested calls and to coroutines started inside the block, but not to raw
    threads or other processes -- a worker's ``rl.policy.load_model`` is a root
    span in another process and is outside any step besides.
    """
    with _span_attributes({RL_ITERATION_ATTR: iteration}):
        yield


# Marks a region as per-prompt work, for spans opened below the caller.
#
# Needed because cardinality is a property of the call site, not of the
# operation. One ``MetricsDataPlaneClient`` per process serves both the rollout
# path, which puts once per prompt, and ``_advantage_stage``, which puts once
# per batch -- same client, same ``put`` op, counts three orders of magnitude
# apart. So neither the op name nor a constructor argument can tell them apart,
# and the intent has to travel with the execution context, as it does for
# :func:`bucket_scope`.
_PER_PROMPT_SCOPE: ContextVar[bool] = ContextVar(
    "nemo_rl_per_prompt_scope", default=False
)


@contextmanager
def per_prompt_scope() -> Iterator[None]:
    """Mark this block as per-prompt work.

    Spans opened inside it that consult :func:`in_per_prompt_scope` move to
    :data:`RLSpanGroup.PER_PROMPT`, so one group switch turns off every
    per-prompt span at once rather than each site needing its own flag.

    Propagates like any :class:`~contextvars.ContextVar`: to nested calls and
    to coroutines started inside the block, but not to raw threads or other
    processes. That suits the motivating case -- the rollout's put happens in
    the same asyncio task that entered the scope -- but a data-plane call
    handed to a thread pool would read as per-batch.
    """
    token = _PER_PROMPT_SCOPE.set(True)
    try:
        yield
    finally:
        _PER_PROMPT_SCOPE.reset(token)


def in_per_prompt_scope() -> bool:
    """Whether the caller is running inside :func:`per_prompt_scope`."""
    return _PER_PROMPT_SCOPE.get()


def goodput_span_attributes(group: str) -> dict[str, str]:
    """Attributes to merge into ``managed_span`` for *group*.

    Empty when the group is an umbrella (no ``rl.bucket``). An enclosing
    :func:`bucket_scope` replaces the group's default bucket.
    """
    bucket = bucket_for_span_group(group)
    if bucket is None:
        return {}
    override = _BUCKET_OVERRIDE.get()
    return {RL_BUCKET_ATTR: (override or bucket).value}


def current_trace_carrier() -> dict[str, str]:
    """W3C ``traceparent`` carrier for the active span, to hand to another process.

    Ray does not propagate OTel context, so a worker's spans start their own
    trace unless the parent is passed explicitly. Capture this on the driver
    inside the span that should be the root, hand it to the actor, and reopen it
    there with :func:`remote_trace_context`.

    Returns an empty dict when there is no active recording span — which is the
    case whenever the enclosing span's group is disabled — so the caller needs
    no telemetry-specific branch.
    """
    # Via lens rather than opentelemetry.propagate directly: lens owns the
    # carrier format on both ends of a Ray hop, so a change there cannot leave
    # the two halves of this file's round-trip disagreeing.
    from nemo.lens.contrib.ray import inject_ray_context

    return inject_ray_context()


@contextmanager
def remote_trace_context(carrier: Optional[Mapping[str, str]]) -> Iterator[None]:
    """Parent every span opened in this block to the span in *carrier*.

    A no-op for an empty carrier, so an uninstrumented or job-span-disabled run
    keeps emitting root spans instead of failing.

    Attach per thread, not once per process: OTel context is a
    :class:`~contextvars.ContextVar`, and ``threading.Thread`` does not inherit
    them — a fire-and-forget worker thread starts with an empty context.
    """
    with attached_context(remote_trace_parent(carrier)):
        yield


def remote_trace_parent(carrier: Optional[Mapping[str, str]]) -> Optional[Any]:
    """The OTel context *carrier* names, or None when there is nothing to attach."""
    if not carrier:
        return None
    from nemo.lens.contrib.ray import extract_ray_context

    return extract_ray_context(dict(carrier))


@contextmanager
def attached_context(context: Optional[Any]) -> Iterator[None]:
    """Attach *context* for the duration of the block; a no-op for None.

    Attach/detach come from opentelemetry because lens wraps the extraction but
    not the activation.
    """
    if context is None:
        yield
        return
    from opentelemetry import context as otel_ctx

    token = otel_ctx.attach(context)
    try:
        yield
    finally:
        otel_ctx.detach(token)


#: Reserved kwarg the dispatch/receive pair passes the carrier in. Same spelling
#: lens's ``ray_dispatch_with_context`` uses, so a call dispatched by either
#: helper is understood by a method decorated with either one.
TRACE_CARRIER_KWARG = "_otel_carrier"

_F = TypeVar("_F", bound=Callable[..., Any])


def trace_context_kwargs() -> dict[str, Any]:
    """Carrier kwarg for a Ray call, or ``{}`` when there is nothing to send.

    For dispatch that does not go through ``remote()`` directly -- notably
    ``RayWorkerGroup.run_all_workers_*``, which takes the method by name and
    forwards ``**kwargs`` -- spread this at the call site::

        self.worker_group.run_all_workers_single_data(
            "begin_train_step_presharded", loss_fn=loss_fn, **trace_context_kwargs()
        )

    Every argument goes by keyword: ``run_all_workers_single_data`` asserts it
    was given none positionally.

    Empty rather than a ``None`` carrier so a run with no recording span calls
    the method with exactly its original signature, which keeps an undecorated
    method working until it is wired.
    """
    carrier = current_trace_carrier()
    return {TRACE_CARRIER_KWARG: carrier} if carrier else {}


#: Methods already reported as not accepting the carrier, so the warning below
#: is one per method per process rather than one per dispatch.
_CARRIER_REFUSED: set[str] = set()


def dispatch_with_trace_context(
    remote_method: Any, /, *args: Any, **kwargs: Any
) -> Any:
    """``remote_method.remote(...)``, plus the caller's trace context.

    The receiving method should be wrapped in :func:`accepts_trace_context`.
    When it is not, Ray rejects the extra kwarg on the *caller* -- it validates
    against the callee's recorded signature before submitting the task -- and
    this retries without it, warning once. Losing the parent link degrades a
    trace; raising here would abort a rollout over an observability kwarg,
    which this module does not do anywhere else.
    ``test_every_context_accepting_method_is_dispatched_with_a_carrier`` is what
    actually keeps the two halves wired, at build time rather than at runtime.

    Equivalent to lens's ``ray_dispatch_with_context`` and uses the same kwarg,
    but skips the kwarg entirely when there is no recording span, so a run with
    the ``job`` group disabled calls the method with its original signature.

    Returns:
        Whatever ``.remote()`` returned: normally an ``ObjectRef``, or an
        ``ObjectRefGenerator`` when the handle was built with
        ``.options(num_returns="streaming")`` -- which is how both NeMo-Gym
        call sites use it.
    """
    carrier = trace_context_kwargs()
    if not carrier:
        return remote_method.remote(*args, **kwargs)
    try:
        return remote_method.remote(*args, **carrier, **kwargs)
    except TypeError as exc:
        if TRACE_CARRIER_KWARG not in str(exc):
            raise
        name = _dispatch_method_name(remote_method)
        if name not in _CARRIER_REFUSED:
            _CARRIER_REFUSED.add(name)
            logger.warning(
                "%s does not accept a trace carrier, so its spans will start "
                "their own trace; decorate it with @accepts_trace_context: %s",
                name,
                exc,
            )
        return remote_method.remote(*args, **kwargs)


def _dispatch_method_name(remote_method: Any) -> str:
    """Name of the method behind a dispatch handle, for the warning key.

    ``.options(...)`` hands back ``_ActorMethodOptionsWrapper`` (Ray 2.56.1),
    which keeps the real ``ActorMethod`` in ``_actor_method`` and carries no
    ``_method_name`` itself. A repr would do for a key, except it embeds a
    fresh address per call, so the warning would repeat on every dispatch --
    and both NeMo-Gym call sites go through ``.options``.
    """
    target = getattr(remote_method, "_actor_method", remote_method)
    return getattr(target, "_method_name", None) or type(remote_method).__name__


def _advertise_carrier(method: Any) -> None:
    """Declare the reserved kwarg on the signature Ray actually reads.

    Ray records an actor method's signature from ``inspect.unwrap(method)``
    (``_ActorClassMethodMetadata.create``) and validates every ``.remote()``
    call against it *on the caller*, before the task is submitted. A
    ``functools.wraps`` wrapper sets ``__wrapped__``, so unwrapping walks
    straight past our ``**kwargs`` to the original signature and the carrier
    comes back as ``TypeError: got an unexpected keyword argument``. Ray hits
    exactly this with its own ``_ray_trace_ctx`` and fixes it the same way, on
    the same object, for the same reason -- see ``ray/util/tracing``.

    A no-op when the unwrapped target already accepts ``**kwargs`` (everything
    stacked under ``wrap_with_nvtx_name``, whose wrapper does not use
    ``functools.wraps`` and so absorbs the carrier on its own) and when the
    parameter is already declared, so decorating twice cannot duplicate it.
    """
    target = inspect.unwrap(method)
    try:
        current = inspect.signature(target)
    except (TypeError, ValueError):
        # Not introspectable, so Ray cannot have recorded a strict signature
        # for it either. Nothing to advertise.
        return
    parameters = current.parameters
    if TRACE_CARRIER_KWARG in parameters or any(
        parameter.kind is parameter.VAR_KEYWORD for parameter in parameters.values()
    ):
        return
    target.__signature__ = current.replace(
        parameters=[
            *parameters.values(),
            inspect.Parameter(
                TRACE_CARRIER_KWARG, inspect.Parameter.KEYWORD_ONLY, default=None
            ),
        ]
    )


def accepts_trace_context(method: _F) -> _F:
    """Let a Ray method be parented to its caller's span.

    Strips the reserved carrier kwarg and runs the body with that context
    attached, so every span the method opens -- and every span opened by
    anything it calls, including an ``aiohttp`` request auto-instrumented by
    lens -- nests under the caller instead of starting a new trace.

    Unlike lens's ``traced_remote_call`` this dispatches on the wrapped
    callable's kind. That helper wraps everything in a ``def``, which returns a
    coroutine or async generator without awaiting it, so the context detaches
    before the body runs -- the async paths are precisely the ones that need
    this (``NemoGym.run_rollouts`` is a streaming generator). It also does not
    open a span of its own: the methods this decorates already open theirs, and
    a second automatic span per call would double the trace's depth.

    The return is cast back to the decorated method's own type: the wrappers
    take ``**kwargs``, so without it every method this decorates would widen to
    an untyped callable, and several of them live in files the ``pyrefly``
    whitelist expects to be fully typed.
    """
    _advertise_carrier(method)

    if inspect.isasyncgenfunction(method):

        @functools.wraps(method)
        async def agen_wrapper(*args: Any, **kwargs: Any) -> Any:
            # Attach the caller's context around each step only, never
            # across a yield.
            context = remote_trace_parent(kwargs.pop(TRACE_CARRIER_KWARG, None))
            inner = method(*args, **kwargs)
            try:
                while True:
                    with attached_context(context):
                        try:
                            item = await inner.__anext__()
                        except StopAsyncIteration:
                            return
                    yield item
            finally:
                # Driving __anext__ by hand loses what ``async for`` gave for
                # free, so closing this generator still closes the inner one.
                await inner.aclose()

        return cast(_F, agen_wrapper)

    if inspect.iscoroutinefunction(method):

        @functools.wraps(method)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            carrier = kwargs.pop(TRACE_CARRIER_KWARG, None)
            with remote_trace_context(carrier):
                return await method(*args, **kwargs)

        return cast(_F, async_wrapper)

    @functools.wraps(method)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        carrier = kwargs.pop(TRACE_CARRIER_KWARG, None)
        with remote_trace_context(carrier):
            return method(*args, **kwargs)

    return cast(_F, wrapper)


@contextmanager
def managed_span(
    group: str, name: str, tracer: Optional[Tracer] = None, **attributes: Any
) -> Iterator[Any]:
    """Like lens ``managed_span``, but injects ``rl.bucket`` for leaf groups.

    Callers may override by passing ``rl.bucket=...`` explicitly. Umbrella
    groups (job / step / rollout / …) receive no bucket attribute.
    """
    attrs = dict(attributes)
    if RL_BUCKET_ATTR not in attrs:
        attrs.update(goodput_span_attributes(group))
    with _managed_span(group, name, tracer=tracer, **attrs) as span:
        yield span


# Span names already reported, so a helper called every step warns once.
_LEAF_GROUP_AT_UMBRELLA_CALL: set[str] = set()


def _warn_leaf_group_at_umbrella_call(group: str, name: str) -> None:
    """Report ``umbrella_span`` being handed a leaf group, once per span name.

    A warning rather than an exception. The mistake is static, and a drift test
    rejects it at review time, which is both earlier and safer than a raise:
    umbrella spans open at very different points in a run — ``rl.<algo>.job`` at
    startup, ``rl.<algo>.evaluate`` not until the first validation — so raising
    would turn a mistyped group into a job that dies hours in. Nothing else in
    this package fails a run over telemetry either, and this check sits ahead of
    the group gate, so a raise here could kill a run that has tracing switched
    off entirely.

    ``stack_info`` because the useful thing is the offending call site, and
    there is no exception here whose traceback would point at it.
    """
    if name in _LEAF_GROUP_AT_UMBRELLA_CALL:
        return
    _LEAF_GROUP_AT_UMBRELLA_CALL.add(name)
    bucket = bucket_for_span_group(group)
    logger.warning(
        "umbrella_span opened %r with span group %r, which is a leaf carrying "
        "rl.bucket=%r; emitting it as a leaf span. Use managed_span for a leaf, "
        "or pass one of the umbrella groups (%s).",
        name,
        group,
        bucket.value if bucket else None,
        ", ".join(sorted(UMBRELLA_GROUPS)),
        stack_info=True,
    )


@contextmanager
def umbrella_span(
    group: str, name: str, tracer: Optional[Tracer] = None, **attributes: Any
) -> Iterator[Any]:
    """Span for an umbrella group: timed and nested, never bucketed.

    Behaves like :func:`managed_span` on an umbrella group — the distinction is
    at the call site, not in the output. Spell the group with its ``U_`` alias
    (``RLSpanGroup.U_ROLLOUT``) so a reader can tell without a lookup that this
    span is absent from a goodput rollup.

    Reach for it whenever a span can overlap another instance of itself:
    concurrent spans sum past the wall clock they happened in, so a bucket on
    them multiplies rather than measures. The work underneath is still counted,
    by the leaf spans nested inside.

    Handed a leaf group, this warns and emits the span as a leaf instead — see
    :func:`_warn_leaf_group_at_umbrella_call` for why that rather than raising.
    """
    if group not in UMBRELLA_GROUPS:
        _warn_leaf_group_at_umbrella_call(group, name)
        # Leaf semantics rather than no bucket at all: the call site is wrong,
        # but the phase does have a bucket, and silently dropping it would
        # understate the very rollup this helper exists to keep honest.
        with managed_span(group, name, tracer=tracer, **attributes) as span:
            yield span
    else:
        with _managed_span(group, name, tracer=tracer, **attributes) as span:
            yield span


@contextmanager
def streaming_umbrella_span(
    group: str, name: str, tracer: Optional[Tracer] = None, **attributes: Any
) -> Iterator[Callable[[], ContextManager[Any]]]:
    """An umbrella span over an async generator, made current one step at a time.

    :func:`umbrella_span` cannot wrap a generator's ``yield``: Ray abandons a
    cancelled streaming call without closing the generator, so a context still
    attached at the yield is detached later by the garbage collector, in a
    different context, and OTel logs ``Failed to detach context``.

    The span itself still spans the whole stream -- it is started here and
    ended when the block leaves. Only the *attachment* is per step, which is
    all that has to be, since nothing between two items belongs to this span.

    Yields:
        A callable returning a context manager to wrap each ``__anext__``. It
        is a no-op when the group is disabled, so the caller needs no branch.
    """
    if not is_span_group_enabled(group):
        yield _no_span_activation
        return
    if group not in UMBRELLA_GROUPS:
        _warn_leaf_group_at_umbrella_call(group, name)
        attributes = {**goodput_span_attributes(group), **attributes}

    from opentelemetry import trace as otel_trace

    span = (tracer or otel_trace.get_tracer(__name__)).start_span(name)
    if attributes:
        _safe_set_span_attributes(span, attributes)
    try:
        yield lambda: otel_trace.use_span(span, end_on_exit=False)
    finally:
        span.end()


#: The span a caller gets when its group is off. ``nullcontext`` holds no
#: state, so one instance is safe to enter concurrently from any number of
#: threads -- shared rather than built per call site.
NO_SPAN: Final[ContextManager[None]] = nullcontext(None)


def _no_span_activation() -> ContextManager[Any]:
    """Activation for a disabled group: nothing to attach, nothing to detach."""
    return nullcontext()


def _efficiency_span_name_and_attrs(
    category: str, attributes: Mapping[str, Any]
) -> tuple[str, dict[str, Any]]:
    """``(span name, attributes)`` for one efficiency category.

    Shared by the two ways to open one of these spans so the bucket rules —
    including which categories are deliberately unbucketed — cannot drift
    between them.
    """
    bucket = bucket_for_efficiency_category(category)
    if category in UNBUCKETED_SPAN_CATEGORIES:
        bucket = None
    attrs: dict[str, Any] = {RL_EFFICIENCY_CATEGORY_ATTR: category}
    if bucket is not None:
        attrs[RL_BUCKET_ATTR] = bucket.value
    attrs.update(attributes)
    return f"rl.{category.replace('/', '.')}", attrs


@contextmanager
def efficiency_span(
    category: str, tracer: Optional[Tracer] = None, **attributes: Any
) -> Iterator[Any]:
    """Span for one efficiency category, tagged with that category's bucket.

    ``category`` is the same label the ``Timer`` uses (``"idle/refit_bubble"``,
    …), which keeps the span and the ``efficiency/*`` metric describing the
    identical phase. The bucket comes from
    :data:`EFFICIENCY_CATEGORY_BUCKET`, so ``idle/*`` lands in ``idle`` rather
    than defaulting to ``overhead`` the way an unknown leaf group would.

    Categories in :data:`UNBUCKETED_SPAN_CATEGORIES` are emitted without a
    bucket — visible in a trace, invisible to a rollup. For the rest, two
    conditions have to hold at the call site. The phase must be measured on a
    single thread against wall time, since categories summed across concurrent
    threads are thread-seconds and would overcount (see
    :data:`EFFICIENCY_CATEGORY_BUCKET`). And the wrapped block must emit no
    bucketed child spans, because this span carries ``rl.bucket`` and a rollup
    that sums durations by bucket has no notion of nesting: a bucketed parent
    covering the same interval as its children is counted twice. Wrap a wait,
    not a phase that does instrumented work.
    """
    name, attrs = _efficiency_span_name_and_attrs(category, attributes)
    # The lens helper rather than the wrapper above: the bucket is decided here,
    # from the category, and the wrapper would fill in the EFFICIENCY group's
    # default (overhead) for the categories deliberately left unbucketed.
    with _managed_span(RLSpanGroup.EFFICIENCY, name, tracer=tracer, **attrs) as span:
        yield span


def start_efficiency_span(
    category: str, tracer: Optional[Tracer] = None, **attributes: Any
) -> Optional[Any]:
    """Start an efficiency span the caller ends by hand, or None if disabled.

    For a wait that is implemented as a poll loop, where the span has to outlive
    a single iteration. :func:`efficiency_span` cannot express that twice over:
    it is a context manager, so it cannot span iterations at all, and it
    attaches the span to the context, so anything started while it was open
    would nest underneath it. In an asyncio pump that is not hypothetical — a
    task created during the wait copies the context it was created in, so
    unrelated rollout work would reparent under an idle span. This starts the
    span *without* attaching it: it adopts no children, and it does not have to,
    since a wait has nothing to nest.

    The caller owns the whole lifecycle, which is the cost of the coalescing:

    - end it on the path that ends the wait, or the span runs to whenever the
      loop happens to stop;
    - end it on every other way out of the loop that lets the run continue --
      ``break``, or the loop condition going false mid-wait -- since an unended
      span stays open over whatever follows and is never exported. Exits that
      end the run can be left alone: dropping the span costs nothing there;
    - pass :data:`RL_IDLE_POLLS_ATTR` so the duration can be read against the
      number of retries it covers.

    Returns None when the efficiency group is off, which doubles as the
    telemetry-off no-op: the ``is not None`` guards the caller already needs for
    a hand-managed span are the same ones that skip the disabled path.

    Prefer :func:`efficiency_span` for anything that fits in a ``with``.
    """
    if not is_span_group_enabled(RLSpanGroup.EFFICIENCY):
        return None

    from opentelemetry import trace as _trace

    name, attrs = _efficiency_span_name_and_attrs(category, attributes)
    if tracer is None:
        tracer = _trace.get_tracer(__name__)
    # start_span, not start_as_current_span: see above on why this span must not
    # become current. No explicit parent, so it still nests under whatever is
    # current *here*, which is the enclosing step.
    span = tracer.start_span(name)
    safe_set_span_attributes(span, attrs)
    return span


@contextmanager
def startup_span(tracer: Optional[Tracer] = None, **attributes: Any) -> Iterator[Any]:
    """Umbrella over everything between process start and the first step.

    Open this in the entrypoint, around both ``init_ray()`` and the algorithm's
    ``setup()``. Those are separate top-level calls, so without something
    spanning them the startup phases arrive as unrelated root traces rather than
    one waterfall.
    """
    with _managed_span(
        RLSpanGroup.SETUP, "rl.startup", tracer=tracer, **attributes
    ) as span:
        yield span


@contextmanager
def setup_span(
    phase: str, tracer: Optional[Tracer] = None, **attributes: Any
) -> Iterator[Any]:
    """One startup phase, named ``rl.setup.<phase>``.

    Unbucketed and freely nestable — see :data:`UMBRELLA_GROUPS` for why the
    startup group carries no bucket at all.

    Use for a phase that does work (building workers, opening collectives). For
    a phase that only *waits*, prefer :func:`efficiency_span` with the matching
    ``init/*`` category, so the span and the ``efficiency/*`` scalar describe the
    same interval.
    """
    with _managed_span(
        RLSpanGroup.SETUP, f"rl.setup.{phase}", tracer=tracer, **attributes
    ) as span:
        yield span


@contextmanager
def evaluate_span(
    algorithm: str, tracer: Optional[Tracer] = None, **attributes: Any
) -> Iterator[Any]:
    """One validation pass, named ``rl.<algorithm>.evaluate``.

    Validation generates through the same path as training rollouts, but its
    tokens are scored and thrown away -- no weights advance -- so the enclosed
    generate spans are overhead rather than goodput. The bucket scope is part
    of the helper because every algorithm's validation has that property, and
    three of the six sites that predate it had already drifted without one.

    The scope only bites on the sync rollout path, which is where those spans
    exist; async validation goes through ``generate_async``, which carries no
    span yet. It is set regardless, so it applies as soon as that is
    instrumented.
    """
    with (
        _managed_span(
            RLSpanGroup.U_EVALUATE,
            f"rl.{algorithm}.evaluate",
            tracer=tracer,
            **attributes,
        ) as span,
        bucket_scope(Bucket.OVERHEAD),
    ):
        yield span


@contextmanager
def checkpoint_finalize_span(
    iteration: Optional[int],
    *,
    tracer: Optional[Tracer] = None,
    **attributes: Any,
) -> Iterator[Any]:
    """The asynchronous tail of a checkpoint, named ``rl.checkpoint.finalize``.

    Closes when the checkpoint is durable -- every rank's writer has flushed and
    ``tmp_step_N`` has been renamed to ``step_N`` -- which is the moment a
    checkpoint can actually be resumed from. ``rl.<algo>.checkpointing`` cannot
    answer that: it ends when the training loop is released, which with async
    save is after D2H staging only, with the bytes still in flight.

    *iteration* is passed rather than inherited, and that is the point of the
    helper. The work runs on a daemon thread spawned by ``begin_finalization``
    and routinely outlives the step that triggered it, so the enclosing
    :func:`iteration_scope` is both unreachable (a raw thread starts with an
    empty context) and wrong by the time the span closes (the loop has moved
    on). Stamping it explicitly keeps the span filed under the step whose
    weights it holds, not whichever step happened to be running at the rename.
    Set directly rather than left to the scope because lens applies the caller's
    attributes after the span starts, so an explicit value overwrites an
    inherited one.

    Unbucketed, like the collector's waits and for the same reason: it overlaps
    the next step's productive spans, so an ``overhead`` tag here would charge
    one stretch of wall clock to two buckets at once. Reached through
    ``_managed_span`` rather than :func:`managed_span` to get that -- the group
    stays ``checkpoint`` so one group switch still turns every checkpoint span
    on or off together.

    Carries no async-save flag. Whether the bytes were still in flight is not
    knowable from here: every caller hands ``begin_finalization`` a wait
    function regardless of the setting, because those functions no-op when
    async save is off. The real setting lives per backend (Megatron's
    ``mcore_state.cfg.checkpoint.async_save``, Automodel's ``is_async``), and
    threading it through twelve call sites to label a span costs more than the
    label is worth. Read the span's duration instead.

    Args:
        iteration: Step the checkpoint was triggered at, or None when it cannot
            be recovered from the directory name.
    """
    attrs: dict[str, Any] = dict(attributes)
    if iteration is not None:
        attrs[RL_ITERATION_ATTR] = iteration
    with _managed_span(
        RLSpanGroup.CHECKPOINT,
        "rl.checkpoint.finalize",
        tracer=tracer,
        **attrs,
    ) as span:
        yield span


def trace_fn(
    group: str, name: str, tracer: Optional[Tracer] = None
) -> Callable[[_F], _F]:
    """Decorator that wraps a function in a bucket-tagged ``managed_span``.

    An ``async def`` is wrapped so the span covers its whole await, not just
    the creation of its coroutine.
    """

    def decorator(func: _F) -> _F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with managed_span(group, name, tracer=tracer):
                    return await func(*args, **kwargs)

            return cast(_F, async_wrapper)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with managed_span(group, name, tracer=tracer):
                return func(*args, **kwargs)

        return cast(_F, wrapper)

    return decorator


def umbrella_trace_fn(
    group: str, name: str, tracer: Optional[Tracer] = None
) -> Callable[[_F], _F]:
    """Decorator form of :func:`umbrella_span`, for whole-function umbrellas.

    The ``rl.<algo>.job`` spans are all of this shape: one span over one call,
    covering everything the run does. An ``async def`` is wrapped so the span
    covers its whole await.
    """

    def decorator(func: _F) -> _F:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with umbrella_span(group, name, tracer=tracer):
                    return await func(*args, **kwargs)

            return cast(_F, async_wrapper)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with umbrella_span(group, name, tracer=tracer):
                return func(*args, **kwargs)

        return cast(_F, wrapper)

    return decorator
