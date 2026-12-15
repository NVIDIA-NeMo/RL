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
"""Wiring of the nemo-gym build context in docker/Dockerfile.

The image's NeMo Gym must come from the nemo-gym context, once, and no other COPY may
bring in or replace the in-source Gym tree.
"""

import re
from pathlib import Path

DOCKERFILE = Path(__file__).parents[3] / "docker" / "Dockerfile"
GYM_EXCLUDE_PAIRS = (".venv", "cache/uv", "*/*/.venv")


def _instructions() -> list[tuple[str, str]]:
    """Return (stage, instruction) pairs, with continuation lines joined."""
    stage = ""
    out: list[tuple[str, str]] = []
    current = ""
    for line in DOCKERFILE.read_text().splitlines():
        if not current and (not line.strip() or line.lstrip().startswith("#")):
            continue
        current += line.rstrip("\\").strip() + " "
        if line.endswith("\\"):
            continue
        instruction = current.strip()
        current = ""
        if instruction.startswith("FROM "):
            stage = instruction
        out.append((stage, instruction))
    return out


def _copies(stage_header: str) -> list[str]:
    return [
        ins
        for stage, ins in _instructions()
        if stage == stage_header and ins.startswith("COPY ")
    ]


def test_nemo_gym_stage_defaults_to_the_in_source_gym() -> None:
    assert _copies("FROM scratch AS nemo-gym") == [
        "COPY --from=nemo-rl 3rdparty/Gym-workspace/Gym /"
    ]


def test_hermetic_copies_gym_from_the_nemo_gym_context() -> None:
    copies = _copies("FROM base AS hermetic")
    gym_copies = [c for c in copies if "Gym-workspace/Gym/" in c.split()[-1]]
    assert len(gym_copies) == 1, gym_copies
    gym_copy = gym_copies[0]
    assert "--from=nemo-gym" in gym_copy
    for pattern in GYM_EXCLUDE_PAIRS:
        assert f"--exclude={pattern} " in gym_copy, pattern
        assert f"--exclude={pattern}/** " in gym_copy, pattern

    thirdparty = [c for c in copies if c.endswith(" 3rdparty/ ./3rdparty/")]
    assert len(thirdparty) == 1, thirdparty
    assert "--from=nemo-rl" in thirdparty[0]
    assert "--exclude=Gym-workspace/Gym " in thirdparty[0]
    assert "--exclude=Gym-workspace/Gym/** " in thirdparty[0]


def test_release_source_copy_leaves_gym_out() -> None:
    froms = [
        ins for _, ins in _instructions() if re.match(r"FROM \S+ AS release$", ins)
    ]
    assert froms == ["FROM hermetic AS release"]

    source_copies = [
        c for c in _copies("FROM hermetic AS release") if c.endswith(" . /opt/nemo-rl")
    ]
    assert len(source_copies) == 1, source_copies
    assert "--exclude=3rdparty/Gym-workspace/Gym " in source_copies[0]
    assert "--exclude=3rdparty/Gym-workspace/Gym/** " in source_copies[0]


def test_gym_record_runs_before_the_source_copy() -> None:
    """The record reads only the two Gym trees, so a source change must not re-run it."""
    release = [
        ins for stage, ins in _instructions() if stage == "FROM hermetic AS release"
    ]
    (record,) = [
        i
        for i, ins in enumerate(release)
        if ins.startswith("RUN ")
        and "from=nemo-rl,source=3rdparty/Gym-workspace/Gym,target=/tmp/pinned-gym"
        in ins
    ]
    (source_copy,) = [
        i
        for i, ins in enumerate(release)
        if ins.startswith("COPY ") and ins.endswith(" . /opt/nemo-rl")
    ]
    assert record < source_copy
