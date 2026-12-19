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
"""rewrite() on code shaped like vLLM's: methods, super(), closures, decorators."""

import importlib.util
import sys
import textwrap
import traceback

import pytest
from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR, rewrite

SAMPLE = '''
import functools


def timed(label):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            return (label, fn(*args, **kwargs))

        return wrapper

    return decorator


class Base:
    def __init__(self, x):
        self.x = x


class Child(Base):
    def __init__(self, x):
        super().__init__(x)
        self.__secret = "child"
        self.tag = f"rank_{x}"

    def secret(self):
        return self.__secret

    @timed("call")
    def call(self, y):
        return y + 1

    def explode(self):
        value = 1
        raise ValueError("boom")


def scale(v):
    return v * 2


def make_call(factor):
    """Like vLLM's _support_torch_compile: defines a closure and attaches it."""

    def __call__(self, v):
        return v * factor

    return __call__


class Decorated:
    pass


Decorated.__call__ = make_call(3)
'''


@pytest.fixture
def sample(tmp_path, monkeypatch):
    """Import SAMPLE from a real file, so inspect.getsource can read it."""
    path = tmp_path / "rewrite_sample.py"
    path.write_text(textwrap.dedent(SAMPLE))
    spec = importlib.util.spec_from_file_location("rewrite_sample", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "rewrite_sample", module)
    spec.loader.exec_module(module)
    return module


def test_method_with_super_and_private_names(sample):
    original = sample.Child.__init__
    assert rewrite(
        sample.Child, "__init__", [('f"rank_{x}"', 'f"rank_{x}_dev{x * 10}"')]
    )
    child = sample.Child(2)
    assert child.x == 2  # super() still reaches Base
    assert child.tag == "rank_2_dev20"
    assert child.secret() == "child"  # self.__secret mangled as before
    assert getattr(sample.Child.__init__, ORIGINAL_ATTR) is original


def test_decorated_method_keeps_its_decorator(sample):
    rewrite(sample.Child, "call", [("return y + 1", "return y + 2")])
    assert sample.Child(1).call(5) == ("call", 7)


def test_module_function(sample):
    rewrite(sample, "scale", [("v * 2", "v * 5")])
    assert sample.scale(3) == 15


def test_closure_keeps_its_cells(sample):
    rewrite(sample.Decorated, "__call__", [("v * factor", "v * factor + 1")])
    assert sample.Decorated()(4) == 13  # factor is still 3


def test_rewrites_of_one_function_stack(sample):
    rewrite(sample, "scale", [("v * 2", "v * 2 + 100")])
    rewrite(sample, "scale", [("+ 100", "+ 1000")])
    assert sample.scale(1) == 1002


def test_second_call_is_a_no_op(sample):
    edits = [("v * 2", "v * 3")]
    assert rewrite(sample, "scale", edits) is True
    installed = sample.scale
    assert rewrite(sample, "scale", edits) is False
    assert sample.scale is installed


@pytest.mark.parametrize("old", ["not in the source", "v"])
def test_old_text_must_appear_exactly_once(sample, old):
    with pytest.raises(RuntimeError, match="not once; vLLM changed"):
        rewrite(sample, "scale", [(old, "x")])


def test_missing_function_raises(sample):
    with pytest.raises(RuntimeError, match="has no attribute 'nope'; vLLM changed"):
        rewrite(sample, "nope", [("a", "b")])


def test_traceback_points_at_vllms_line(sample):
    rewrite(sample.Child, "explode", [("value = 1", "value = 2")])
    with pytest.raises(ValueError) as info:
        sample.Child(1).explode()
    frame = traceback.extract_tb(info.tb)[-1]
    assert frame.filename.endswith(
        "rewrite_sample.py (rewritten by nemo-rl-vllm-plugin)"
    )
    assert (
        frame.lineno
        == textwrap.dedent(SAMPLE)
        .splitlines()
        .index('        raise ValueError("boom")')
        + 1
    )


def test_edit_that_keeps_its_old_text_applies_once(sample):
    """An insertion whose new text starts with the old text (RADIO's native-name
    loader) still finds the old text after it applies; it must not apply again."""
    edits = [("return v * 2\n", "return v * 2\n\n\ndef helper():\n    return 0\n")]
    assert rewrite(sample, "scale", edits) is True
    assert rewrite(sample, "scale", edits) is False
    assert sample.scale(3) == 6
