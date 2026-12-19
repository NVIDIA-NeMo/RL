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

"""Apply every change to the installed vLLM and report which ones work.

Run it against the vLLM you want to check, on Linux (vLLM has no macOS wheels), from
the repository root, e.g.::

    uv run --no-project --with vllm==0.36.0 --with ./workspaces/vllm_plugins/vllm_0_35
        python -m nemo_rl_vllm_plugin.check --as 0.35.0

``--as`` picks each change's code for another vLLM version: the usual first step of a
vLLM bump is to try the current code on the new vLLM. Every change is applied,
features too, and the vLLM module each change edits is imported right away. A change
NeMo RL applies to an object it built cannot be applied here; the check only shows its
range, and its tests show whether it still works.
"""

import argparse
import sys
import traceback

from nemo_rl_vllm_plugin import changes
from nemo_rl_vllm_plugin.patching import import_now
from nemo_rl_vllm_plugin.versions import (
    UnsupportedVllmError,
    implementation,
    installed_vllm,
    matching_ranges,
)


def run(as_version: str | None = None) -> list[tuple[str, str, str]]:
    """Apply every change; return (change, range, result) rows.

    ``result`` starts with OK, NOT NEEDED, NOT APPLIED HERE, NO RANGE or FAILED.
    """
    version = as_version or installed_vllm()
    rows = []
    for change in changes():
        ranges = matching_ranges(change, version)
        where = ranges[0] if len(ranges) == 1 else ", ".join(ranges) or "-"
        try:
            apply = implementation(change, version)
        except UnsupportedVllmError:
            rows.append((change.name, where, "NO RANGE for this version"))
            continue
        except RuntimeError as e:
            rows.append((change.name, where, f"FAILED: {e}"))
            continue
        if apply is None:
            rows.append((change.name, where, "NOT NEEDED on this version"))
        elif not change.at_startup:
            rows.append((change.name, where, "NOT APPLIED HERE: run its tests"))
        else:
            try:
                with import_now():  # import the vLLM module the change edits
                    apply()
            except Exception as e:  # report every change, not just the first failure
                last = traceback.extract_tb(e.__traceback__)[-1]
                rows.append(
                    (change.name, where, f"FAILED: {e} ({last.filename}:{last.lineno})")
                )
            else:
                rows.append((change.name, where, "OK"))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--as",
        dest="as_version",
        help="pick each change's code for this vLLM version instead of the installed one",
    )
    args = parser.parse_args(argv)
    installed = installed_vllm()
    print(
        f"vLLM {installed} installed; code picked for vLLM {args.as_version or installed}"
    )
    rows = run(args.as_version)
    width = max(len(name) for name, _, _ in rows)
    for name, where, result in rows:
        print(f"{name:<{width}}  {where:<16}  {result}")
    bad = [r for r in rows if r[2].startswith(("FAILED", "NO RANGE"))]
    print(f"{len(rows) - len(bad)} of {len(rows)} changes fine")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
