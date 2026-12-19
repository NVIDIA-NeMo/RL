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
import pytest
from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR, wrap


def _make_target():
    class Target:
        def double(self, x):
            """Return twice x."""
            return 2 * x

    return Target


def _add_one(original):
    def wrapper(self, x):
        return original(self, x) + 1

    return wrapper


def test_wrap_installs_a_wrapper_that_calls_the_original():
    target = _make_target()
    original = target.double
    assert wrap(target, "double", _add_one) is True
    assert target().double(3) == 7
    assert getattr(target.double, ORIGINAL_ATTR) is original
    assert target.double.__doc__ == "Return twice x."
    assert target.double.__wrapped__ is original


def test_wrap_twice_wraps_once():
    """vLLM may call register() more than once in a process."""
    target = _make_target()
    wrap(target, "double", _add_one)
    installed = target.double
    assert wrap(target, "double", _add_one) is False
    assert target.double is installed
    assert target().double(3) == 7


def test_wrap_stacks_on_another_plugins_wrapper():
    """Another plugin wrapped first; NeMo RL's wrapper calls it, so both run."""
    target = _make_target()

    def times_ten(original):
        return lambda self, x: original(self, x) * 10

    target.double = times_ten(target.double)
    wrap(target, "double", _add_one)
    assert target().double(3) == 61


def test_wrap_raises_when_the_target_is_gone():
    target = _make_target()
    with pytest.raises(RuntimeError, match="has no attribute 'triple'; vLLM changed"):
        wrap(target, "triple", _add_one)


def test_when_imported_runs_after_the_module_first_loads(tmp_path, monkeypatch):
    """vLLM imports most model modules lazily; the change runs as the module loads,
    before any `from module import name` elsewhere can see the old function."""
    import sys

    from nemo_rl_vllm_plugin.patching import when_imported

    (tmp_path / "lazy_target.py").write_text("def f():\n    return 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "lazy_target", raising=False)
    seen = []

    def change():
        module = sys.modules["lazy_target"]
        seen.append(module.f())
        module.f = lambda: 2

    when_imported("lazy_target", change)
    assert seen == []  # not imported yet
    from lazy_target import f

    assert seen == [1] and f() == 2
    monkeypatch.delitem(sys.modules, "lazy_target")


def test_when_imported_runs_now_if_already_imported():
    from nemo_rl_vllm_plugin.patching import when_imported

    seen = []
    when_imported("json", lambda: seen.append("ran"))
    assert seen == ["ran"]


def test_import_now_applies_a_change_to_a_module_not_yet_imported(
    tmp_path, monkeypatch
):
    """The check runs each change under import_now(), so a change whose vLLM module
    no model has imported yet still runs, and fails, right there."""
    import sys

    from nemo_rl_vllm_plugin.patching import import_now, on_import

    (tmp_path / "eager_target.py").write_text("X = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "eager_target", raising=False)
    seen = []
    apply = on_import(
        "eager_target", lambda: seen.append(sys.modules["eager_target"].X)
    )
    with import_now():
        apply()
    assert seen == [1]
    monkeypatch.delitem(sys.modules, "eager_target")

    # Outside import_now() the same code only waits for the import.
    apply()
    assert seen == [1]
    import eager_target  # noqa: F401

    assert seen == [1, 1]
    monkeypatch.delitem(sys.modules, "eager_target")
