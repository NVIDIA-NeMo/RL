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
"""Keep the package-page routes in three Fern files in sync.

fern/versions/nightly.yml owns the routes of the top-level API pages
(nemo_rl, nemo_rl.package_info, ...). fern/legacy-api-fragments.js and the
old-Sphinx redirects in fern/docs.yml repeat them, so a slug rename in the
navigation must update both copies.
"""

import re
from pathlib import Path

import yaml

FERN = Path(__file__).resolve().parents[2] / "fern"
API_PAGE = re.compile(r"^nemo_rl(?:\.\w+)*$")


def _nav_package_routes() -> dict[str, str]:
    """Map each API package page's route to its dotted name, from the navigation."""
    nightly = yaml.safe_load((FERN / "versions/nightly.yml").read_text())
    tab_slug = nightly["tabs"]["api"]["slug"]
    routes = {}
    for item in nightly["navigation"]:
        if item.get("tab") != "api":
            continue
        for section in item["layout"]:
            for entry in section.get("contents", []):
                name = entry.get("page", "")
                if API_PAGE.match(name):
                    routes[f"{tab_slug}/{entry['slug']}"] = name
    return routes


def _script_package_routes() -> dict[str, str]:
    script = (FERN / "legacy-api-fragments.js").read_text()
    block = re.search(r"packagePages = new Map\(\[(.*?)\]\);", script, re.S)
    assert block, "packagePages map not found in legacy-api-fragments.js"
    return dict(re.findall(r'\["([^"]+)",\s*"([^"]+)"\]', block.group(1)))


def test_navigation_has_package_pages() -> None:
    assert _nav_package_routes(), "no nemo_rl package pages in the API navigation"


def test_fragment_script_matches_navigation() -> None:
    assert _script_package_routes() == _nav_package_routes()


def test_legacy_redirects_match_navigation() -> None:
    docs = yaml.safe_load((FERN / "docs.yml").read_text())
    redirects = {r["source"]: r["destination"] for r in docs["redirects"]}
    for route, name in _nav_package_routes().items():
        source = f"/nemo/rl/:version/apidocs/nemo_rl/{name}.html"
        assert redirects.get(source) == f"/nemo/rl/:version/{route}", source
