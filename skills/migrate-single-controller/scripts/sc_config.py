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
"""Helper for SingleController config migration: dump, diff, and CPU validate.

Usage:
    uv run python skills/migrate-single-controller/scripts/sc_config.py dump -o /tmp/v1.json <yaml> [overrides...]
    uv run python skills/migrate-single-controller/scripts/sc_config.py diff /tmp/v1.json <yaml|json> [overrides...]
    uv run python skills/migrate-single-controller/scripts/sc_config.py validate <yaml> [overrides...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _clean_overrides(overrides: list[str]) -> list[str]:
    return overrides[1:] if overrides and overrides[0] == "--" else overrides


def _resolve_yaml(config_path: Path, overrides: list[str]) -> Any:
    from omegaconf import OmegaConf

    from nemo_rl.utils.config import (
        load_config,
        parse_hydra_overrides,
        register_omegaconf_resolvers,
    )

    register_omegaconf_resolvers()
    cfg = load_config(config_path)
    if overrides:
        cfg = parse_hydra_overrides(cfg, overrides)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    return json.loads(json.dumps(resolved, allow_nan=False))


def _flatten(value: Any, prefix: str = "") -> dict[str, str]:
    if isinstance(value, dict):
        if not value:
            return {prefix: "{}"}
        out: dict[str, str] = {}
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else str(key)
            out.update(_flatten(value[key], path))
        return out
    if isinstance(value, list):
        if not value:
            return {prefix: "[]"}
        out = {}
        for idx, item in enumerate(value):
            out.update(_flatten(item, f"{prefix}[{idx}]"))
        return out
    return {prefix: json.dumps(value, sort_keys=True, allow_nan=False)}


def _cmd_dump(args: argparse.Namespace) -> int:
    resolved = _resolve_yaml(args.config, _clean_overrides(args.overrides))
    rendered = json.dumps(resolved, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    before = json.loads(args.before.read_text(encoding="utf-8"))
    overrides = _clean_overrides(args.overrides)
    if args.after.suffix == ".json":
        if overrides:
            raise SystemExit(
                "Overrides cannot be used when comparing against a .json file."
            )
        after = json.loads(args.after.read_text(encoding="utf-8"))
    else:
        after = _resolve_yaml(args.after, overrides)

    bf = _flatten(before)
    af = _flatten(after)
    added = sorted(af.keys() - bf.keys())
    removed = sorted(bf.keys() - af.keys())
    changed = sorted(k for k in (bf.keys() & af.keys()) if bf[k] != af[k])

    if not added and not removed and not changed:
        print("No differences.")
        return 0

    sections: list[str] = []
    if added:
        sections.append("Added:\n" + "\n".join(f"  {k}: {af[k]}" for k in added))
    if removed:
        sections.append("Removed:\n" + "\n".join(f"  {k}: {bf[k]}" for k in removed))
    if changed:
        sections.append(
            "Changed:\n" + "\n".join(f"  {k}: {bf[k]} -> {af[k]}" for k in changed)
        )
    print("\n\n".join(sections))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    from nemo_rl.algorithms.single_controller_utils.config import (
        validate_single_controller_config,
    )
    from nemo_rl.algorithms.single_controller_utils.entrypoint_utils import (
        _load_config,
    )
    from nemo_rl.algorithms.single_controller_utils.setup import _build_loss_fn
    from nemo_rl.data_plane.interfaces import backend_config
    from nemo_rl.models.generation import resolve_generation_class
    from nemo_rl.utils.config import register_omegaconf_resolvers

    register_omegaconf_resolvers()
    master_config = _load_config(
        str(args.config),
        _clean_overrides(args.overrides),
        simulator=None,
    )
    validate_single_controller_config(master_config)
    backend_config(master_config.data_plane)
    resolve_generation_class(master_config.policy["generation"]).validate_settings(
        master_config
    )
    _build_loss_fn(master_config)
    print(
        "SC static config checks passed "
        "(runtime placement, weight-sync construction, and convergence not verified)."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dump, diff, and statically validate SingleController YAML configs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dump = sub.add_parser("dump", help="Dump resolved config as sorted JSON.")
    p_dump.add_argument(
        "-o", "--output", type=Path, default=None, help="Output JSON path."
    )
    p_dump.add_argument("config", type=Path, help="YAML config path.")
    p_dump.add_argument(
        "overrides", nargs=argparse.REMAINDER, help="Hydra CLI overrides."
    )
    p_dump.set_defaults(func=_cmd_dump)

    p_diff = sub.add_parser(
        "diff", help="Diff a saved JSON snapshot against a YAML or JSON."
    )
    p_diff.add_argument("before", type=Path, help="Saved pre-edit JSON snapshot.")
    p_diff.add_argument(
        "after", type=Path, help="Post-edit YAML config or JSON snapshot."
    )
    p_diff.add_argument(
        "overrides", nargs=argparse.REMAINDER, help="Hydra CLI overrides."
    )
    p_diff.set_defaults(func=_cmd_diff)

    p_val = sub.add_parser(
        "validate", help="Run SingleController CPU static validation."
    )
    p_val.add_argument("config", type=Path, help="SingleController YAML config path.")
    p_val.add_argument(
        "overrides", nargs=argparse.REMAINDER, help="Hydra CLI overrides."
    )
    p_val.set_defaults(func=_cmd_validate)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
