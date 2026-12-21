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

"""Shared helper for replacing a vLLM function with a wrapper."""

import functools
from collections.abc import Callable
from typing import Any

# Set on every wrapper wrap() installs; holds the function it replaced.
ORIGINAL_ATTR = "__nemo_rl_vllm_plugin_original__"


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
    try:
        original = getattr(owner, name)
    except AttributeError:
        raise RuntimeError(
            f"{owner!r} has no attribute {name!r}; vLLM changed. Update or delete the "
            "nemo-rl-vllm-plugin change that wraps it."
        ) from None
    if hasattr(original, ORIGINAL_ATTR):
        return False
    wrapper = make_wrapper(original)
    functools.update_wrapper(wrapper, original)
    setattr(wrapper, ORIGINAL_ATTR, original)
    setattr(owner, name, wrapper)
    return True
