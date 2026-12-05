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
