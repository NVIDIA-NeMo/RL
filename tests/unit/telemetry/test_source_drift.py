# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Guards against declarations drifting from the call sites that use them.

The other suites in this directory compare one declaration to another, which
catches a constant updated in one place and not the other. These tests close the
remaining direction -- a *call site* naming something no declaration knows about
-- which is the direction that fails silently.

Source is parsed rather than imported: the algorithm modules pull in torch, and
none of this needs it (or a GPU, or nemo-lens).
"""

import ast
import re
from pathlib import Path

from tests.unit.telemetry.conftest import algorithms_utils_categories

_REPO = Path(__file__).resolve().parents[3]
_ALGORITHMS = _REPO / "nemo_rl" / "algorithms"
_ENVIRONMENT_CHECKPOINTING = _REPO / "nemo_rl" / "environments" / "checkpointing"

# Efficiency timers are driver-side only, but spans are not: rl.vllm.* is
# emitted from the generation worker, rl.policy.* / rl.value.* from the training
# workers, rl.setup.ray_init from the cluster bootstrap, and rl.startup from the
# launchers -- all belong in the doc tables.
_SPAN_EMITTING_DIRS = (
    _ALGORITHMS,
    _REPO / "nemo_rl" / "models" / "generation",
    _REPO / "nemo_rl" / "models" / "policy",
    _REPO / "nemo_rl" / "models" / "value",
    _REPO / "nemo_rl" / "distributed",
    # The Energon SFT worker lives here.
    _REPO / "nemo_rl" / "data",
    _REPO / "nemo_rl" / "data_plane",
    _REPO / "nemo_rl" / "environments",
    _REPO / "nemo_rl" / "utils",
    _REPO / "examples",
)

# Timer methods that take a category label as their first argument.
_TIMER_METHODS = frozenset({"time", "reduce", "record", "start", "stop"})

# Prefixes owned by the efficiency accounting in nemo_rl/algorithms/utils.py.
_EFFICIENCY_PREFIXES = ("idle/", "wasted/")


def _python_sources(root: Path) -> list[Path]:
    return sorted(root.rglob("*.py"))


def _string_arg(node: ast.Call, index: int = 0) -> str | None:
    """The *index*-th positional argument of *node*, if it is a string literal."""
    if len(node.args) <= index:
        return None
    arg = node.args[index]
    return (
        arg.value
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        else None
    )


def _target_name(node: ast.expr) -> str | None:
    """``self._rollout_span_name`` / ``NAME`` as a flat string, for the map below."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    return None


def _assigned_strings(tree: ast.AST) -> dict[str, set[str]]:
    """``{target: every string literal assigned to it}`` within one module.

    A span name held in a variable is invisible to a literal-only matcher, and
    the branch that picks the name is exactly where a guard is worth having:
    ``self._rollout_span_name`` is assigned ``rl.grpo.generation`` or
    ``rl.ppo.generation`` depending on the algorithm the collector was built
    for. All assignments are collected, so both branches are checked.
    """
    assigned: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Constant):
            continue
        if not isinstance(node.value.value, str):
            continue
        for target in node.targets:
            name = _target_name(target)
            if name:
                assigned.setdefault(name, set()).add(node.value.value)
    return assigned


def _span_name_candidates(
    node: ast.Call, index: int, assigned: dict[str, set[str]]
) -> set[str]:
    """Span names the *index*-th argument can carry, literal or via a variable."""
    if len(node.args) <= index:
        return set()
    literal = _string_arg(node, index)
    if literal is not None:
        return {literal}
    name = _target_name(node.args[index])
    return set(assigned.get(name, ())) if name else set()


# Span helpers whose first argument is a span group and whose second is the
# span name. The umbrella pair emits the same span as the leaf pair, minus the
# rl.bucket, so every guard here has to look at all four or it silently stops
# covering whichever spans were most recently moved between them.
_GROUP_TAKING_HELPERS = frozenset(
    {
        "managed_span",
        "trace_fn",
        "umbrella_span",
        "umbrella_trace_fn",
        "streaming_umbrella_span",
    }
)

# Which helper goes with which kind of group.
_UMBRELLA_HELPERS = frozenset(
    {"umbrella_span", "umbrella_trace_fn", "streaming_umbrella_span"}
)
_LEAF_HELPERS = frozenset({"managed_span", "trace_fn"})


# Driver-side spans opened once per concurrently-dispatched unit of rollout
# work, so many are open at the same time. Each must sit in an umbrella group:
# tagged with a bucket they would sum to a multiple of the wall clock they
# happened in. Kept as an explicit list because the property that makes them
# unsummable -- concurrency at the dispatch site -- is not visible in the span
# name, so nothing else would catch a group swapped back.
_CONCURRENT_ROLLOUT_SPANS = (
    # One asyncio task per prompt group, bounded by max_inflight_prompts.
    ("rl.sc.generate_and_push", _ALGORITHMS / "single_controller.py"),
    # One batch-worker thread per rollout batch. The collector holds the name
    # in an attribute, which is why the matcher below resolves variables; the
    # per-step span of the same name in grpo.py is sequential, not this one.
    ("rl.grpo.generation", _ALGORITHMS / "async_utils" / "trajectory_collector.py"),
    ("rl.ppo.generation", _ALGORITHMS / "async_utils" / "trajectory_collector.py"),
)


def _span_groups_by_name(source: Path) -> dict[str, set[str]]:
    """``{span name: {group attribute names it is opened with}}`` for one file."""
    tree = ast.parse(source.read_text())
    assigned = _assigned_strings(tree)
    groups: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
        if called not in _GROUP_TAKING_HELPERS or not node.args:
            continue
        group = node.args[0]
        if not isinstance(group, ast.Attribute):
            continue
        for name in _span_name_candidates(node, 1, assigned):
            groups.setdefault(name, set()).add(group.attr)
    return groups


def test_concurrently_dispatched_rollout_spans_stay_unbucketed():
    """A bucket on these overcounts productive time by the concurrency factor.

    ``rl.sc.generate_and_push`` shipped in ``GENERATION`` (bucket
    ``productive``) while up to ``max_inflight_prompts`` of them were open at
    once, so a rollup summing by ``rl.bucket`` could report a large multiple of
    the run's wall clock as productive. Productive generation is attributed by
    the ``rl.vllm.generate`` spans on the sync ``generate()`` path; the async
    path has no generation span yet.
    """
    from nemo_rl.telemetry.instrumentation import UMBRELLA_GROUPS
    from nemo_rl.telemetry.span_groups import RLSpanGroup

    umbrella_attrs = {
        attr
        for attr in dir(RLSpanGroup)
        if not attr.startswith("_") and getattr(RLSpanGroup, attr) in UMBRELLA_GROUPS
    }

    for name, source in _CONCURRENT_ROLLOUT_SPANS:
        found = _span_groups_by_name(source).get(name)
        assert found, f"{name} is no longer emitted from {source.name}"
        bucketed = found - umbrella_attrs
        assert not bucketed, (
            f"{name} is opened with non-umbrella group(s) {sorted(bucketed)}; "
            "these spans overlap, so a bucket on them sums past wall time"
        )


def test_umbrella_spans_are_spelled_as_umbrellas_at_the_call_site():
    """Whether a span carries ``rl.bucket`` should be readable where it is opened.

    ``managed_span(RLSpanGroup.ROLLOUT, ...)`` behaves correctly -- the group is
    an umbrella either way -- so nothing downstream can tell it apart from the
    intended spelling. The point of the convention is the neighbouring case it
    makes visible: ``GENERATION`` and ``U_ROLLOUT`` are both plausible for a
    generation span, and only one of them enters a goodput rollup. That choice
    is invisible when every group is spelled the same way, which is how
    ``rl.sc.generate_and_push`` shipped as ``productive`` while up to
    ``max_inflight_prompts`` of them ran at once.

    Enforced here rather than by raising, because the misspelling produces
    correct telemetry: a runtime error would take down a training run over
    something that only matters to a reader.
    """
    from nemo_rl.telemetry.instrumentation import UMBRELLA_GROUPS
    from nemo_rl.telemetry.span_groups import RLSpanGroup

    wrong_helper: dict[str, str] = {}
    wrong_alias: dict[str, str] = {}
    seen = 0
    for directory in _SPAN_EMITTING_DIRS:
        for source in _python_sources(directory):
            for node in ast.walk(ast.parse(source.read_text())):
                if not isinstance(node, ast.Call) or not node.args:
                    continue
                called = getattr(node.func, "attr", None) or getattr(
                    node.func, "id", None
                )
                group = node.args[0]
                if called not in _GROUP_TAKING_HELPERS or not isinstance(
                    group, ast.Attribute
                ):
                    continue
                value = getattr(RLSpanGroup, group.attr, None)
                if value is None:
                    continue
                seen += 1
                where = f"{source.relative_to(_REPO).as_posix()}:{node.lineno}"
                site = f"{called}(...{group.attr})"
                if value in UMBRELLA_GROUPS:
                    if called in _LEAF_HELPERS:
                        wrong_helper[where] = f"{site} -> use umbrella_*"
                    elif not group.attr.startswith("U_"):
                        wrong_alias[where] = f"{site} -> use U_{group.attr}"
                elif called in _UMBRELLA_HELPERS:
                    # Only warns at runtime, so this is the gate that stops it.
                    wrong_helper[where] = f"{site} is a leaf -> use managed_span"

    assert not wrong_helper, (
        f"span helper does not match the group kind: {wrong_helper}"
    )
    assert not wrong_alias, (
        f"umbrella group spelled without its U_ alias: {wrong_alias}"
    )
    assert seen, "found no span call sites -- has the matcher gone stale?"


def test_every_efficiency_timer_at_a_call_site_is_declared():
    """An undeclared idle/wasted timer is counted as *productive*, silently.

    ``print_efficiency_summary`` derives waste by iterating the declared lists,
    not by reading what the Timer recorded, and productive time is
    ``step_wall_time - waste``. So a category nothing declares does not go
    missing from the report -- it inverts, and efficiency reads higher than
    reality. Nothing warns, and ``bucket_for_efficiency_category`` returns None
    for it, leaving any matching span unbucketed too.
    """
    declared: set[str] = set().union(
        *algorithms_utils_categories(
            "WALL_CLOCK_EFFICIENCY_CATEGORIES",
            "THREAD_ACCUMULATED_EFFICIENCY_CATEGORIES",
        ).values()
    )

    used: dict[str, str] = {}
    for source in _python_sources(_ALGORITHMS):
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, ast.Call):
                continue
            called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if called not in _TIMER_METHODS | {"efficiency_span"}:
                continue
            label = _string_arg(node)
            if label and label.startswith(_EFFICIENCY_PREFIXES):
                used[label] = source.relative_to(_REPO).as_posix()

    undeclared = {
        label: where for label, where in used.items() if label not in declared
    }
    assert not undeclared, (
        "efficiency categories measured but not declared in "
        f"nemo_rl/algorithms/utils.py, so their time is charged to productive: "
        f"{undeclared}"
    )
    # Sanity: the walk found something, so a refactor that moves these calls
    # cannot quietly turn this test into a tautology.
    assert used, "found no idle/* or wasted/* timers -- has the matcher gone stale?"


def _emitted_span_names(
    called: str, node: ast.Call, assigned: dict[str, set[str]]
) -> set[str]:
    """The span names a call emits, empty if the call emits none.

    Several helpers build the name rather than taking it, so matching only on a
    literal argument would miss them entirely -- which is how ``rl.idle.*``
    stayed outside this guard until ``rl.setup.*`` arrived the same way.
    """
    if called in _GROUP_TAKING_HELPERS:
        # Span name is the second positional arg, after the span group.
        return _span_name_candidates(node, 1, assigned)
    if called == "startup_span":
        return {"rl.startup"}
    if called == "setup_span":
        phase = _string_arg(node)
        return {f"rl.setup.{phase}"} if phase else set()
    if called == "evaluate_span":
        algorithm = _string_arg(node)
        return {f"rl.{algorithm}.evaluate"} if algorithm else set()
    if called == "checkpoint_finalize_span":
        # Fixed name: CheckpointManager is shared across algorithms, so there
        # is no algorithm to interpolate.
        return {"rl.checkpoint.finalize"}
    if called == "efficiency_span":
        category = _string_arg(node)
        return {f"rl.{category.replace('/', '.')}"} if category else set()
    if called == "traced_worker_init":
        # Takes the name directly: the group is fixed at U_MODEL_INIT.
        name = _string_arg(node)
        return {name} if name else set()
    return set()


def _data_plane_span_names() -> dict[str, str]:
    """``{rl.data_plane.<op>: where}`` for every op the wrapper spans.

    The wrapper interpolates the op into the span name, so these names never
    appear as a literal anywhere and the docs guard below could not see them.
    The op *is* a literal at each ``self._run("<op>", ...)`` call site, so it is
    collected from there instead.
    """
    source = _REPO / "nemo_rl" / "data_plane" / "observability.py"
    where = source.relative_to(_REPO).as_posix()
    names: dict[str, str] = {}
    for node in ast.walk(ast.parse(source.read_text())):
        if not isinstance(node, ast.Call):
            continue
        if getattr(node.func, "attr", None) not in {"_run", "_run_async"}:
            continue
        op = _string_arg(node)
        if op:
            names[f"rl.data_plane.{op}"] = where
    return names


def _telemetry_module_span_names() -> dict[str, str]:
    """``{name: where}`` for spans the metrics tee emits itself.

    The tee builds spans from logged timings with the tracer directly, so no
    span helper call names them; the module-level ``RL_*_SPAN`` constants do.
    """
    source = _REPO / "nemo_rl" / "telemetry" / "metrics.py"
    where = source.relative_to(_REPO).as_posix()
    return {
        node.value.value: where
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and any(
            isinstance(target, ast.Name)
            and target.id.startswith("RL_")
            and target.id.endswith("_SPAN")
            for target in node.targets
        )
    }


def test_every_emitted_span_name_is_documented():
    """Direction is ``emitted <= documented``.

    The docs may describe a span in more places than one, but a name that is
    emitted and undocumented leaves someone filtering a Tempo/Jaeger query on a
    name that does not exist -- zero results, nothing to explain it. A typo at
    an emit site fails the same way, and produces a real span under the wrong
    name, since the goodput rollup keys on ``rl.bucket`` rather than the name.
    """
    documented = set(
        _span_names_in(
            (_REPO / "docs" / "observability" / "span-groups.md").read_text()
        )
    )

    emitted: dict[str, str] = dict(_data_plane_span_names())
    emitted.update(_telemetry_module_span_names())
    for directory in _SPAN_EMITTING_DIRS:
        for source in _python_sources(directory):
            tree = ast.parse(source.read_text())
            assigned = _assigned_strings(tree)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                called = getattr(node.func, "attr", None) or getattr(
                    node.func, "id", None
                )
                if not called:
                    continue
                for name in _emitted_span_names(called, node, assigned):
                    emitted[name] = source.relative_to(_REPO).as_posix()

    undocumented = {
        name: where for name, where in emitted.items() if name not in documented
    }
    assert not undocumented, (
        "spans emitted but absent from docs/observability/span-groups.md: "
        f"{undocumented}"
    )
    assert emitted, "found no span names -- has the matcher gone stale?"


def _emitted_detail_phases() -> dict[str, str]:
    """Literal phase names passed to ``checkpoint_phase`` / ``checkpoint_timed``."""
    phases: dict[str, str] = {}
    for source in sorted((_REPO / "nemo_rl").rglob("*.py")):
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, ast.Call):
                continue
            called = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
            if called not in {"checkpoint_phase", "checkpoint_timed"} or not node.args:
                continue
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                phases[arg.value] = f"{source.relative_to(_REPO)}:{node.lineno}"
    return phases


def _documented_detail_phases() -> set[str]:
    """Phases in span-groups.md's detail table, with ``a.b/c`` cells expanded."""
    text = (_REPO / "docs" / "observability" / "span-groups.md").read_text()
    section = text.split("### Checkpoint detail (opt-in)", 1)[1].split("\n## ", 1)[0]
    documented: set[str] = set()
    for cell in re.findall(r"^\| `([a-z_./]+)` \|", section, flags=re.MULTILINE):
        head, _, tail = cell.partition(".")
        documented |= {f"{head}.{leaf}" for leaf in tail.split("/")}
    return documented


def test_every_detail_phase_is_documented():
    """``rl.checkpoint.detail.<phase>`` is built at runtime, so the span-name check misses it."""
    emitted = _emitted_detail_phases()
    assert len(emitted) > 10, "matcher went stale"
    documented = _documented_detail_phases()
    undocumented = {
        phase: where for phase, where in emitted.items() if phase not in documented
    }
    assert not undocumented, (
        "rl.checkpoint.detail.<phase> spans missing from "
        f"docs/observability/span-groups.md: {undocumented}"
    )


def test_every_registered_group_has_an_emitter():
    """Direction is ``registered <= emitted`` -- the reverse of the docs guard.

    A group in ``ALL_GROUPS`` with no call site is worse than a missing one: it
    is listed in the preset table and accepted by ``span_groups``, so a user who
    selects it is told they asked for something and gets silence, with no way to
    tell that apart from a phase that simply did not run. Four groups sat in
    exactly that state -- ``reference_policy`` (in ``per_step``, so it was
    advertised) plus ``load_checkpoint``, ``forward_backward`` and
    ``optimizer``. Register the group in the same change that emits it.
    """
    from nemo_rl.telemetry.span_groups import RLSpanGroup

    # Helpers that fix their span group instead of taking it as an argument.
    fixed_group_helpers = {
        "startup_span": RLSpanGroup.SETUP,
        "setup_span": RLSpanGroup.SETUP,
        "evaluate_span": RLSpanGroup.U_EVALUATE,
        "checkpoint_finalize_span": RLSpanGroup.CHECKPOINT,
        "checkpoint_phase": RLSpanGroup.CHECKPOINT_DETAIL,
        "checkpoint_timed": RLSpanGroup.CHECKPOINT_DETAIL,
        "efficiency_span": RLSpanGroup.EFFICIENCY,
        "traced_worker_init": RLSpanGroup.MODEL_INIT,
    }

    emitted: set[str] = set()
    for directory in _SPAN_EMITTING_DIRS:
        for source in _python_sources(directory):
            for node in ast.walk(ast.parse(source.read_text())):
                if not isinstance(node, ast.Call):
                    continue
                called = getattr(node.func, "attr", None) or getattr(
                    node.func, "id", None
                )
                if called in fixed_group_helpers:
                    emitted.add(fixed_group_helpers[called])
                elif called in _GROUP_TAKING_HELPERS and node.args:
                    group = node.args[0]
                    if isinstance(group, ast.Attribute):
                        emitted.add(getattr(RLSpanGroup, group.attr, group.attr))

    assert emitted, "found no span groups -- has the matcher gone stale?"
    unemitted = RLSpanGroup.ALL_GROUPS - emitted
    assert not unemitted, (
        "registered as span groups but no call site emits them, so selecting "
        f"them yields nothing: {sorted(unemitted)}"
    )


def test_every_context_accepting_method_is_dispatched_with_a_carrier():
    """Both halves of the propagation pair have to be wired, and only one is visible.

    ``@accepts_trace_context`` on a worker method is inert on its own: the
    caller has to send the carrier too. A decorated method whose dispatch site
    forgets it looks fully wired at the definition -- which is where anyone
    checks -- and still emits root spans, exactly the bug this mechanism exists
    to fix. Three of the six presharded entrypoints were in that state when the
    guard was written.

    Both dispatch spellings count as sending: ``dispatch_with_trace_context``
    for a direct ``remote()`` call, and ``trace_context_kwargs()`` spread into
    a ``RayWorkerGroup.run_all_workers_*`` call, which names its method by
    string. A bare ``.remote()`` on a decorated method counts as *not* sending.
    """
    decorated = _context_accepting_methods()
    assert decorated, "found no decorated methods -- has the matcher gone stale?"
    indirect = _indirect_dispatchers()

    dispatched: set[str] = set()
    unwired: dict[str, str] = {}
    for directory in (_REPO / "nemo_rl", _REPO / "examples"):
        for source in _python_sources(directory):
            for node in ast.walk(ast.parse(source.read_text())):
                if not isinstance(node, ast.Call):
                    continue
                targets = _dispatch_targets(node, decorated, indirect)
                if not targets:
                    continue
                where = f"{source.relative_to(_REPO).as_posix()}:{node.lineno}"
                for target, sends_carrier in targets:
                    if sends_carrier:
                        dispatched.add(target)
                    else:
                        unwired[target] = where

    assert not unwired, (
        "methods decorated with @accepts_trace_context whose dispatch site does "
        f"not send one, so their spans still re-root: {unwired}"
    )
    assert decorated <= dispatched, (
        "methods decorated with @accepts_trace_context that no dispatch site "
        f"targets, so the decorator is dead weight: {sorted(decorated - dispatched)}"
    )


def test_every_carrier_sending_dispatch_targets_a_decorated_method():
    """Every method dispatched with a trace carrier is decorated to accept it."""
    decorated = _context_accepting_methods()
    methods = _worker_methods()
    helpers = _forwarding_helpers()

    dispatched: dict[str, str] = {}
    for directory in (_REPO / "nemo_rl", _REPO / "examples"):
        for source in _python_sources(directory):
            for node in ast.walk(ast.parse(source.read_text())):
                if not isinstance(node, ast.Call):
                    continue
                where = f"{source.relative_to(_REPO).as_posix()}:{node.lineno}"
                for name in _carrier_targets(node, helpers):
                    if name in methods:
                        dispatched[name] = where

    assert dispatched, "found no carrier-sending dispatches -- matcher gone stale?"
    undecorated = {
        name: where for name, where in dispatched.items() if name not in decorated
    }
    assert not undecorated, (
        "methods dispatched with a trace carrier but missing "
        f"@accepts_trace_context, so the call raises TypeError: {undecorated}"
    )


def _worker_methods() -> set[str]:
    """Names of every method defined on a class under nemo_rl/."""
    names: set[str] = set()
    for source in _python_sources(_REPO / "nemo_rl"):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ClassDef):
                names.update(
                    child.name
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                )
    return names


def _forwarding_helpers() -> dict[str, tuple[str, int]]:
    """Carrier-sending helpers, keyed to the parameter that names the dispatched method."""
    helpers: dict[str, tuple[str, int]] = {}
    for source in _python_sources(_REPO / "nemo_rl"):
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            parameters = [
                argument.arg
                for argument in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *node.args.kwonlyargs,
                )
            ]
            if parameters[:1] in (["self"], ["cls"]):
                parameters = parameters[1:]
            for inner in ast.walk(node):
                called = getattr(getattr(inner, "func", None), "attr", None)
                if not isinstance(inner, ast.Call) or not called:
                    continue
                if not called.startswith("run_all_workers_") or not _sends_carrier(
                    inner
                ):
                    continue
                named = inner.args[0] if inner.args else None
                for keyword in inner.keywords:
                    if keyword.arg == "method_name":
                        named = keyword.value
                if isinstance(named, ast.Name) and named.id in parameters:
                    helpers[node.name] = (named.id, parameters.index(named.id))
    return helpers


def _carrier_targets(node: ast.Call, helpers: dict[str, tuple[str, int]]) -> list[str]:
    """The method names *node* dispatches with a carrier, decorated or not."""
    called = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
    if called and called.startswith("run_all_workers_") and _sends_carrier(node):
        name = _string_arg(node) or _keyword_string(node, "method_name")
        return [name] if name else []
    if called in helpers:
        parameter, index = helpers[called]
        name = _keyword_string(node, parameter) or _string_arg(node, index)
        return [name] if name else []
    return []


def test_every_presharded_entrypoint_is_wired_for_context():
    """The guard above cannot see an entrypoint that is wired on *neither* side.

    It starts from the set of decorated methods, so a presharded entrypoint that
    is neither decorated nor dispatched with a carrier is not a finding -- it is
    invisible. That is the state the three split-API lifecycle calls
    (``begin`` / ``finish`` / ``abort``) shipped in while the microbatch call
    between them was wired, which split one logical train step across two
    traces: mcore's ``megatron.microbatch.*`` spans nested under the driver's
    step, while the ``megatron.grad_sync.*`` spans that ``finish`` reaches
    through ``finalize_model_grads`` re-rooted into a detached trace per rank
    per step.

    The presharded family is the right unit to require this of because every
    member is a worker entrypoint reached only by driver dispatch, so there is
    no case where one legitimately wants its own trace.
    """
    presharded = _presharded_entrypoints()
    assert presharded, "found no presharded entrypoints -- has the matcher gone stale?"
    indirect = _indirect_dispatchers()
    decorated = _context_accepting_methods()

    dispatched: dict[str, str] = {}
    uncarried: dict[str, str] = {}
    for source in _python_sources(_REPO / "nemo_rl"):
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, ast.Call):
                continue
            targets = _dispatch_targets(node, presharded, indirect)
            where = f"{source.relative_to(_REPO).as_posix()}:{node.lineno}"
            for target, sends_carrier in targets:
                dispatched[target] = where
                if not sends_carrier:
                    uncarried[target] = where

    assert not uncarried, (
        "presharded entrypoints dispatched without a trace carrier, so their "
        f"worker spans start a new trace: {uncarried}"
    )
    undecorated = {
        name: where for name, where in dispatched.items() if name not in decorated
    }
    assert not undecorated, (
        "presharded entrypoints missing @accepts_trace_context, so the carrier "
        f"their dispatch site sends is discarded: {undecorated}"
    )
    assert dispatched, "found no presharded dispatches -- has the matcher gone stale?"


def _presharded_entrypoints() -> set[str]:
    """Every ``*_presharded`` worker entrypoint defined under ``nemo_rl/``."""
    names: set[str] = set()
    for source in _python_sources(_REPO / "nemo_rl"):
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name.endswith("_presharded"):
                names.add(node.name)
    return names


def _context_accepting_methods() -> set[str]:
    """Every method under ``nemo_rl/`` carrying ``@accepts_trace_context``."""
    decorated: set[str] = set()
    for source in _python_sources(_REPO / "nemo_rl"):
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            names = {
                getattr(decorator, "id", None) or getattr(decorator, "attr", None)
                for decorator in node.decorator_list
            }
            if "accepts_trace_context" in names:
                decorated.add(node.name)
    return decorated


def _indirect_dispatchers() -> dict[str, bool]:
    """Helpers that dispatch a method named by one of their own arguments.

    ``TQPolicy._logprob_dispatch`` is the case: it takes ``worker_method`` and
    forwards it, so the ``run_all_workers_*`` call itself names nothing a static
    read can attribute. Recording whether the helper sends a carrier lets the
    guard resolve one level rather than exempting the methods routed through it
    -- an exemption would hide the helper dropping the carrier later, which is
    the failure this whole test is about.

    Maps helper name -> whether its dispatch sends a carrier.
    """
    dispatchers: dict[str, bool] = {}
    for source in _python_sources(_REPO / "nemo_rl"):
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for inner in ast.walk(node):
                if not isinstance(inner, ast.Call):
                    continue
                called = getattr(inner.func, "attr", None)
                if not called or not called.startswith("run_all_workers_"):
                    continue
                if _string_arg(inner) or _keyword_string(inner, "method_name"):
                    continue
                dispatchers[node.name] = _sends_carrier(inner)
    return dispatchers


def _dispatch_targets(
    node: ast.Call, decorated: set[str], indirect: dict[str, bool]
) -> list[tuple[str, bool]]:
    """The decorated methods *node* dispatches, each with whether it carries.

    Empty when *node* is not a dispatch at all.
    """
    called = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
    if called == "dispatch_with_trace_context":
        target = _decorated_attribute(node.args[0], decorated) if node.args else None
        return [(target, True)] if target else []
    if called == "remote":
        target = _decorated_attribute(node.func, decorated)
        return [(target, False)] if target else []
    if called and called.startswith("run_all_workers_"):
        name = _string_arg(node) or _keyword_string(node, "method_name")
        return [(name, _sends_carrier(node))] if name in decorated else []
    if called in indirect:
        # A helper that forwards the method name it is handed, in either
        # spelling: one taking only the name is naturally called positionally.
        constants = [*node.args, *(keyword.value for keyword in node.keywords)]
        named = {
            constant.value
            for constant in constants
            if isinstance(constant, ast.Constant) and constant.value in decorated
        }
        return [(name, indirect[called]) for name in sorted(named)]
    return []


def _decorated_attribute(node: ast.expr, decorated: set[str]) -> str | None:
    """The decorated method named anywhere in an attribute chain.

    Both ``actor.run_rollouts`` and ``actor.run_rollouts.options(...)`` resolve
    to ``run_rollouts``, so the guard does not care whether the call site
    reshapes the handle before dispatching it.
    """
    for inner in ast.walk(node):
        if isinstance(inner, ast.Attribute) and inner.attr in decorated:
            return inner.attr
    return None


def _sends_carrier(node: ast.Call) -> bool:
    """Whether *node* hands the callee a trace carrier."""
    called = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
    if called == "dispatch_with_trace_context":
        return True
    return any(
        getattr(inner.func, "id", None) == "trace_context_kwargs"
        for inner in ast.walk(node)
        if isinstance(inner, ast.Call)
    )


def _keyword_string(node: ast.Call, name: str) -> str | None:
    """The string literal passed as keyword *name*, if any."""
    for keyword in node.keywords:
        if keyword.arg == name and isinstance(keyword.value, ast.Constant):
            value = keyword.value.value
            return value if isinstance(value, str) else None
    return None


# The prefixes the Single-Controller logs completed rollout save/restore dicts
# under. The tee maps these key by key onto ``rl.checkpoint.*``.
_ROLLOUT_CHECKPOINT_PREFIXES = frozenset(
    {"timing/rollout_checkpoint", "timing/rollout_recovery"}
)
# Snapshot identity, not a measurement: deliberately never a value or a label.
_UNMAPPED_ROLLOUT_CHECKPOINT_KEYS = frozenset({"snapshot_sequence"})


def _leaf_name(node: ast.expr) -> str | None:
    """``x`` / ``self._x`` / ``args.x`` as ``x``, so aliases of one dict match."""
    if isinstance(node, ast.Name):
        return node.id.lstrip("_")
    if isinstance(node, ast.Attribute):
        return node.attr.lstrip("_")
    return None


def _dict_keys_assigned_to(tree: ast.AST, name: str) -> set[str]:
    """String keys that reach the dict held under *name* within *tree*.

    ``name = {...}`` (including a literal inside a conditional expression),
    ``name["key"] = ...``, ``name.update({...}, key=...)`` and ``name |= {...}``.
    """
    keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and _leaf_name(node.func.value) == name
        ):
            for arg in node.args:
                if isinstance(arg, ast.Dict):
                    keys |= {
                        key.value for key in arg.keys if isinstance(key, ast.Constant)
                    }
            keys |= {kw.arg for kw in node.keywords if kw.arg is not None}
            continue
        if (
            isinstance(node, ast.AugAssign)
            and isinstance(node.op, ast.BitOr)
            and _leaf_name(node.target) == name
            and isinstance(node.value, ast.Dict)
        ):
            keys |= {
                key.value for key in node.value.keys if isinstance(key, ast.Constant)
            }
            continue
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            if _leaf_name(target) == name:
                for literal in ast.walk(value):
                    if isinstance(literal, ast.Dict):
                        keys |= {
                            key.value
                            for key in literal.keys
                            if isinstance(key, ast.Constant)
                        }
            elif (
                isinstance(target, ast.Subscript)
                and _leaf_name(target.value) == name
                and isinstance(target.slice, ast.Constant)
            ):
                keys.add(target.slice.value)
    return keys


def _copied_dict_sources(function: ast.AST, name: str) -> set[str]:
    """Names whose dict *name* starts as a copy of: ``name = dict(source)``."""
    sources: set[str] = set()
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Assign)
            and any(_leaf_name(target) == name for target in node.targets)
            and isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", None) == "dict"
            and node.value.args
        ):
            source = _leaf_name(node.value.args[0])
            if source is not None:
                sources.add(source)
    return sources


def _logged_rollout_checkpoint_keys() -> set[str]:
    """Every key the controller logs under a rollout save/restore prefix.

    The restore dict is assembled across processes and files -- started in
    setup.py, carried to the controller on its actor args, then extended and
    totalled by the restorer in ``rollout_checkpointing`` -- so a key added at
    any of those sites is followed.
    """
    trees = [
        ast.parse(source.read_text())
        for source in (
            _ALGORITHMS / "single_controller.py",
            _ALGORITHMS / "single_controller_utils" / "setup.py",
            *sorted((_ALGORITHMS / "rollout_checkpointing").glob("*.py")),
        )
    ]
    keys: set[str] = set()
    for tree in trees:
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            for call in ast.walk(function):
                if not (
                    isinstance(call, ast.Call)
                    # The controller logs through _log_telemetry_metrics, and
                    # the rollout_checkpointing classes through _log_metrics.
                    and getattr(call.func, "attr", None)
                    in {"_log_telemetry_metrics", "_log_metrics"}
                    and _keyword_string(call, "prefix") in _ROLLOUT_CHECKPOINT_PREFIXES
                    and call.args
                ):
                    continue
                logged = call.args[0]
                if isinstance(logged, ast.Dict):
                    keys |= {
                        key.value
                        for key in logged.keys
                        if isinstance(key, ast.Constant)
                    }
                    continue
                name = _leaf_name(logged)
                assert name is not None, (
                    f"{function.name} logs a rollout checkpoint dict this test "
                    "cannot follow; log a named dict or a dict literal"
                )
                keys |= _dict_keys_assigned_to(function, name)
                for source in _copied_dict_sources(function, name):
                    for other in trees:
                        keys |= _dict_keys_assigned_to(other, source)
    # A rollout snapshot also logs its environment backend's own metrics, merged
    # in from EnvironmentSnapshot.metrics(), which each backend returns as a dict.
    for source in sorted(_ENVIRONMENT_CHECKPOINTING.glob("*.py")):
        for function in ast.walk(ast.parse(source.read_text())):
            if isinstance(function, ast.FunctionDef) and function.name == "metrics":
                for node in ast.walk(function):
                    if isinstance(node, ast.Return) and isinstance(
                        node.value, ast.Dict
                    ):
                        keys |= {
                            key.value
                            for key in node.value.keys
                            if isinstance(key, ast.Constant)
                        }
    return keys


def _mapped_rollout_checkpoint_keys() -> set[str]:
    """Logger keys the tee maps onto ``rl.checkpoint.*``."""
    tree = ast.parse((_REPO / "nemo_rl" / "telemetry" / "metrics.py").read_text())
    keys: set[str] = set()
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Dict)
            and any(
                _leaf_name(target)
                in ("CHECKPOINT_DURATION_PHASES", "CHECKPOINT_LEVELS")
                for target in node.targets
            )
        ):
            keys |= {
                key.value for key in node.value.keys if isinstance(key, ast.Constant)
            }
    return keys


def test_rollout_checkpoint_mapping_matches_logged_keys():
    """A rollout save/restore key the tee does not map never reaches Lens.

    The controller sums restore phases by suffix precisely so a new timer
    cannot be left out of ``total_load_seconds``; the tee's explicit mapping is
    the second inventory that can still miss it. W&B would show the new key,
    the restore total would include it, and Lens would never see it. The
    reverse direction catches a mapped key the controller no longer logs.
    """
    logged = _logged_rollout_checkpoint_keys()
    # Sanity: one key from each assembly site, or the comparisons are vacuous.
    assert {
        "total_save_seconds",  # save dict literal
        "snapshot_resolution_seconds",  # setup.py restore dict
        "tq_load_seconds",  # setup.py / actor-args restore dict extension
        "total_load_seconds",  # controller restore total
        "redispatch_schedule_seconds",  # redispatch dict literal
    } <= logged, f"key collector has gone stale; found only {sorted(logged)}"

    mapped = _mapped_rollout_checkpoint_keys()
    unmapped = logged - _UNMAPPED_ROLLOUT_CHECKPOINT_KEYS - mapped
    assert not unmapped, (
        "rollout checkpoint keys logged but not mapped to rl.checkpoint.* in "
        f"nemo_rl/telemetry/metrics.py: {sorted(unmapped)}"
    )
    stale = mapped - logged
    assert not stale, (
        "rl.checkpoint.* mapping names keys the controller no longer logs: "
        f"{sorted(stale)}"
    )


def _span_names_in(markdown: str) -> set[str]:
    """Every ``rl.*`` name in backticks, which is how the doc tables list them."""
    return set(re.findall(r"`(rl\.[a-z0-9_.]+)`", markdown))
