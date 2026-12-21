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

"""Which vLLM versions each change was tested on, and which code to run for each.

Every change lists vLLM version ranges, each with the code that applies the change on
that range, or ``None`` where vLLM needs no change (for example, vLLM fixed the bug).
A vLLM that no range of an applied change covers is refused, so the plugin never runs
code it was not tested with. A range is a PEP 440 specifier, so a dev build from a
release branch (``0.33.1.dev5+gabc``) uses the range its version falls in; a build from
vLLM main (``0.33.0rc1.dev5+gabc``) is in no range.
"""

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

# Operators that put an upper bound on a range.
_UPPER_BOUNDS = ("<", "<=", "==", "===", "~=")


@dataclass(frozen=True)
class Change:
    """One change NeMo RL makes to vLLM.

    Attributes:
        name: What the change does, in a few words; error messages and the check show
            it.
        by_vllm: vLLM version range (a PEP 440 specifier such as ``">=0.33,<0.34"``) to
            the code that applies the change on it, or to ``None`` where vLLM needs no
            change. A range with code has an upper bound: vLLM releases after it are
            untested. Ranges do not overlap.
        env: For a feature, the env var that turns it on (``nemo_rl_vllm_plugin.envs``);
            ``None`` for a fix, which is always applied.
        at_startup: True if ``register()`` applies it by calling its code with no
            arguments. False for a change NeMo RL applies to an object it built; NeMo RL
            calls ``implementation()`` and runs the result on that object.
        when: For a feature whose env var turns on several changes, a test of what
            the env var holds that says whether this one applies (fp8 refit sets one
            config var; only some of its changes apply to a given config).
    """

    name: str
    by_vllm: Mapping[str, Callable[..., Any] | None]
    env: str | None = None
    at_startup: bool = True
    when: Callable[[], bool] | None = None

    def enabled(self) -> bool:
        """Whether to apply this change.

        A fix is always on. A feature is on when its env var is set and not "0" and
        its ``when`` test, if any, passes.
        """
        if self.env is not None and os.environ.get(self.env, "") in ("", "0"):
            return False
        return self.when is None or self.when()


class UnsupportedVllmError(RuntimeError):
    """No range of a change covers the installed vLLM."""


def installed_vllm() -> str:
    """The installed vLLM's version, as vLLM's package metadata reports it."""
    return version("vllm")


def has_upper_bound(spec: str) -> bool:
    """Whether the range ``spec`` excludes every vLLM after some release."""
    from packaging.specifiers import SpecifierSet

    return any(s.operator in _UPPER_BOUNDS for s in SpecifierSet(spec))


def matching_ranges(change: Change, vllm_version: str) -> list[str]:
    """The ranges of ``change`` that contain ``vllm_version``, dev and fork builds too."""
    from packaging.specifiers import SpecifierSet
    from packaging.version import Version

    parsed = Version(vllm_version)
    return [
        spec
        for spec in change.by_vllm
        if SpecifierSet(spec).contains(parsed, prereleases=True)
    ]


def implementation(
    change: Change, vllm_version: str | None = None
) -> Callable[..., Any] | None:
    """The code that applies ``change`` on ``vllm_version`` (the installed vLLM if None).

    Returns:
        The code for the one range that contains the version, or None if vLLM needs
        no change there.

    Raises:
        UnsupportedVllmError: No range contains the version.
        RuntimeError: More than one range contains it.
    """
    vllm_version = vllm_version or installed_vllm()
    ranges = matching_ranges(change, vllm_version)
    if not ranges:
        raise UnsupportedVllmError(
            f"nemo-rl-vllm-plugin's change {change.name!r} was tested on vLLM "
            f"{', '.join(change.by_vllm)}, not vLLM {vllm_version}. Use a vLLM in those "
            "ranges, or add this version to the change (fern/versions/nightly/pages/vllm-patches-and-plugins.md, "
            '"When vLLM Is Bumped").'
        )
    if len(ranges) > 1:
        raise RuntimeError(
            f"vLLM {vllm_version} is in more than one range of {change.name!r}: {ranges}"
        )
    return change.by_vllm[ranges[0]]


def implementations(
    changes: list[Change], vllm_version: str | None = None
) -> list[tuple[Change, Callable[..., Any] | None]]:
    """Pick the code for every change, or raise one error naming every unsupported one."""
    vllm_version = vllm_version or installed_vllm()
    picked, errors = [], []
    for change in changes:
        try:
            picked.append((change, implementation(change, vllm_version)))
        except UnsupportedVllmError as e:
            errors.append(str(e))
    if errors:
        raise UnsupportedVllmError("\n".join(errors))
    return picked
