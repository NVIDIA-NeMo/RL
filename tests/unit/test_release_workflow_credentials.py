# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Check credentials for the RL release and documentation workflows."""

import re
from pathlib import Path

import yaml

GITHUB = Path(__file__).resolve().parents[2] / ".github"


def _load(path: Path) -> dict:
    """Read workflow keys and GitHub expression strings without YAML boolean coercion."""
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


def test_release_jobs_get_the_release_key_from_the_protected_environment() -> None:
    """Keep the release App key out of caller bindings and all publishing jobs in rl-release."""
    release = _load(GITHUB / "workflows/release.yaml")["jobs"]
    freeze = _load(GITHUB / "workflows/release-freeze.yml")["jobs"]["code-freeze"]
    for job in (freeze, release["bump"], release["finalize"]):
        assert job["with"]["release-environment"] == "rl-release"
        bindings = job.get("secrets", {})
        assert isinstance(bindings, dict)
        assert "RELEASE_APP_PRIVATE_KEY" not in bindings
    assert freeze["with"]["freeze-source-branch"] == "main"
    docs = _load(GITHUB / "workflows/release-docs.yml")["jobs"]["publish-docs"]
    assert docs["environment"]["name"] == "rl-release"


def test_docs_publishers_forward_only_named_production_credentials() -> None:
    """Keep both documentation callers in sync with the credentials used by the publisher."""
    workflows = GITHUB / "workflows"
    docs = _load(workflows / "release-docs.yml")
    publish = docs["jobs"]["publish-docs"]
    assert publish["if"] == "${{ !inputs.dry-run }}"
    declared = set(docs["on"]["workflow_call"]["secrets"])
    action_inputs = publish["steps"][0]["with"].values()
    consumed = {
        match[1]
        for value in action_inputs
        if (match := re.fullmatch(r"\$\{\{ secrets\.(\w+) \}\}", value))
    }
    assert len(consumed) == 8
    assert declared == consumed
    nightly = _load(workflows / "release-nightly-docs.yml")["jobs"]["call-release-docs"]
    release = _load(workflows / "release.yaml")["jobs"]["docs"]
    assert (
        nightly["if"]
        == "github.repository == 'NVIDIA-NeMo/RL' && github.ref == 'refs/heads/main'"
    )
    assert nightly["secrets"] == {
        name: "${{ secrets." + name + " }}" for name in declared
    }
    assert release["secrets"] == {
        name: "${{ github.event_name == 'workflow_dispatch' && !inputs.dry-run && secrets."
        + name
        + " || '' }}"
        for name in declared
    }
