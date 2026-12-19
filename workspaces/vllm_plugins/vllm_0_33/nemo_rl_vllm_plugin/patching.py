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

"""Shared helpers for changing vLLM: wrap(), rewrite() and when_imported()."""

import ast
import contextlib
import functools
import importlib.abc
import inspect
import sys
import textwrap
import types
from collections.abc import Callable, Iterator, Sequence
from typing import Any

# Set on every function wrap() or rewrite() installs; holds the function it replaced.
ORIGINAL_ATTR = "__nemo_rl_vllm_plugin_original__"
# Set on every wrapper wrap() installs.
_WRAPPER_ATTR = "__nemo_rl_vllm_plugin_wrapper__"
# Set on every function rewrite() installs; holds its edited source.
_SOURCE_ATTR = "__nemo_rl_vllm_plugin_source__"
# Set on every function rewrite() installs; holds the edits it carries.
_EDITS_ATTR = "__nemo_rl_vllm_plugin_edits__"
# Appended to the file name of rewritten code, so a traceback shows it was rewritten.
_FILENAME_SUFFIX = " (rewritten by nemo-rl-vllm-plugin)"


def _lookup(owner: Any, name: str, change: str) -> Any:
    try:
        return getattr(owner, name)
    except AttributeError:
        raise RuntimeError(
            f"{owner!r} has no attribute {name!r}; vLLM changed. Update or delete the "
            f"nemo-rl-vllm-plugin change that {change} it."
        ) from None


def wrap(
    owner: Any,
    name: str,
    make_wrapper: Callable[[Callable[..., Any]], Callable[..., Any]],
) -> bool:
    """Replace ``owner.<name>`` with ``make_wrapper(original)``, once.

    The wrapper should call ``original`` so other plugins that wrap the same function
    keep working in any load order. A second call finds NeMo RL's wrapper already in
    place and does nothing.

    Args:
        owner: The class or module that holds the function.
        name: The attribute to replace.
        make_wrapper: Builds the wrapper from the original function.

    Returns:
        True if this call installed the wrapper, False if it was already installed.

    Raises:
        RuntimeError: ``owner`` has no attribute ``name``, so vLLM changed.
    """
    original = _lookup(owner, name, "wraps")
    if getattr(original, _WRAPPER_ATTR, False):
        return False
    wrapper = make_wrapper(original)
    functools.update_wrapper(wrapper, original, updated=())
    setattr(wrapper, _WRAPPER_ATTR, True)
    setattr(wrapper, ORIGINAL_ATTR, original)
    setattr(owner, name, wrapper)
    return True


def rewritten_source(function: Callable[..., Any]) -> str:
    """The source rewrite() edits: its own edited copy, else vLLM's original.

    Indented as in vLLM's file, so an edit's text can be copied from the file.
    """
    source = getattr(function, _SOURCE_ATTR, None)
    if source is None:
        source = inspect.getsource(inspect.unwrap(function))
    return source


def _apply_edits(source: str, edits: Sequence[tuple[str, str]], where: str) -> str:
    """Return ``source`` with every edit applied; each ``old`` must appear exactly once."""
    for old, new in edits:
        count = source.count(old)
        if count != 1:
            raise RuntimeError(
                f"The text to replace in {where} appears {count} times, not once; vLLM "
                f"changed. Update or delete the nemo-rl-vllm-plugin rewrite:\n{old}"
            )
        source = source.replace(old, new, 1)
    return source


def _compile_function(
    source: str, *, name: str, owner: Any, original: Callable[..., Any]
) -> Callable[..., Any]:
    """Compile an edited copy of ``original``'s source into a function like it.

    The def runs inside a class named like ``owner`` (when it is a class), so private
    names are mangled the same way, inside a function that declares the original's free
    variables, so the compiled code reads them from the original's closure cells.
    ``super()`` is one of those: it reads the ``__class__`` cell. Decorators in the
    source run again, in vLLM's module namespace.
    """
    raw = inspect.unwrap(original)
    code = raw.__code__
    freevars = code.co_freevars
    body = textwrap.dedent(source)
    # A method written in a class body; not a closure some function attached to a class.
    in_class_body = raw.__qualname__.split(".")[-2:-1] not in ([], ["<locals>"])
    if in_class_body:
        body = f"class {owner.__name__}:\n{textwrap.indent(body, '    ')}\n"
        result = f"{owner.__name__}.__dict__[{name!r}]"
    else:
        result = name
    outer = "def __nemo_rl_rewrite__():\n"
    outer += "".join(f"    {var} = None\n" for var in freevars)
    outer += textwrap.indent(body, "    ") + f"\n    return {result}\n"
    tree = ast.parse(outer)
    # Line numbers in a traceback point into vLLM's file.
    offset = code.co_firstlineno - 2 - len(freevars) - in_class_body
    ast.increment_lineno(tree, max(offset, 0))
    namespace: dict[str, Any] = {}
    exec(
        compile(tree, code.co_filename + _FILENAME_SUFFIX, "exec"),
        raw.__globals__,
        namespace,
    )
    compiled = namespace["__nemo_rl_rewrite__"]()
    if not freevars:
        return compiled
    if compiled is not inspect.unwrap(compiled):
        raise RuntimeError(
            f"rewrite() cannot rebuild the closure of a decorated function ({name}); "
            "rewrite an enclosing function instead."
        )
    cells = dict(zip(freevars, original.__closure__ or ()))
    new_code = compiled.__code__
    missing = set(new_code.co_freevars) - set(cells)
    if missing:
        raise RuntimeError(
            f"The rewrite of {name} reads names {missing} it cannot reach."
        )
    function = types.FunctionType(
        new_code,
        compiled.__globals__,
        compiled.__name__,
        compiled.__defaults__,
        tuple(cells[var] for var in new_code.co_freevars),
    )
    function.__kwdefaults__ = compiled.__kwdefaults__
    function.__qualname__ = original.__qualname__
    function.__doc__ = original.__doc__
    return function


def rewrite(owner: Any, name: str, edits: Sequence[tuple[str, str]]) -> bool:
    """Replace ``owner.<name>`` with a copy of its source with ``edits`` applied.

    For a change inside a function that a wrapper cannot reach. Each ``(old, new)``
    edit replaces text that must appear exactly once. Nothing on disk changes, and it
    works whatever was imported first: the live function on ``owner`` is replaced.
    Several rewrites of one function stack: each starts from the previous one's source.
    The function remembers the edits it carries, so a second call is a no-op.

    Args:
        owner: The class or module that holds the function.
        name: The attribute to replace.
        edits: ``(old, new)`` text pairs, applied in order.

    Returns:
        True if this call changed the function, False if every edit was already applied.

    Raises:
        RuntimeError: The function is gone, or an ``old`` text does not appear exactly
            once, so vLLM changed.
    """
    current = _lookup(owner, name, "rewrites")
    if not hasattr(current, _SOURCE_ATTR) and inspect.unwrap(
        current
    ).__code__.co_filename.endswith(_FILENAME_SUFFIX):
        # A closure made by a function rewrite() already edited: it has the edits.
        return False
    applied = getattr(current, _EDITS_ATTR, ())
    pending = [edit for edit in edits if edit not in applied]
    if not pending:
        return False
    where = f"{getattr(owner, '__qualname__', owner.__name__)}.{name}"
    source = _apply_edits(rewritten_source(current), pending, where)
    original = getattr(current, ORIGINAL_ATTR, current)
    function = _compile_function(source, name=name, owner=owner, original=current)
    setattr(function, _SOURCE_ATTR, source)
    setattr(function, _EDITS_ATTR, (*applied, *pending))
    setattr(function, ORIGINAL_ATTR, original)
    setattr(owner, name, function)
    return True


class _PostImportHooks(importlib.abc.MetaPathFinder):
    """Runs callbacks right after a module's code has run, during its first import."""

    def __init__(self) -> None:
        self.callbacks: dict[str, list[Callable[[], None]]] = {}

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        callbacks = self.callbacks.pop(fullname, None)
        if callbacks is None:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        exec_module = spec.loader.exec_module

        def exec_then_apply(module: types.ModuleType) -> None:
            exec_module(module)
            for callback in callbacks:
                callback()

        spec.loader.exec_module = exec_then_apply
        return spec


_HOOKS = _PostImportHooks()
_import_now = False


@contextlib.contextmanager
def import_now() -> Iterator[None]:
    """Inside this block, ``when_imported()`` imports its module and applies at once.

    The check uses it so that each change runs, and fails, right where it is applied.
    """
    global _import_now
    _import_now = True
    try:
        yield
    finally:
        _import_now = False


def when_imported(module_name: str, apply: Callable[[], None]) -> None:
    """Run ``apply()`` once ``module_name`` is imported: now if it already is.

    vLLM imports most model and layer modules only when a model needs them, so the
    plugin changes them as they load instead of importing them all in every process.
    An error ``apply()`` raises surfaces from that import.
    """
    if _import_now:
        importlib.import_module(module_name)
    if module_name in sys.modules:
        apply()
        return
    if _HOOKS not in sys.meta_path:
        sys.meta_path.insert(0, _HOOKS)
    _HOOKS.callbacks.setdefault(module_name, []).append(apply)


def on_import(module_name: str, apply: Callable[[], None]) -> Callable[[], None]:
    """The code for a ``Change`` that runs ``apply()`` when vLLM imports ``module_name``."""
    return functools.partial(when_imported, module_name, apply)
