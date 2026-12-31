# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from __future__ import annotations

import dataclasses
import os
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union, cast

from hydra._internal.config_loader_impl import ConfigLoaderImpl
from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.core.override_parser.types import Override
from omegaconf import DictConfig, ListConfig, OmegaConf

if TYPE_CHECKING:
    from nemo_rl.models.generation.vllm.config import VllmConfig
    from nemo_rl.models.policy import PolicyConfig


def resolve_worker_cls(
    default_cls: str,
    config: PolicyConfig | VllmConfig,
    *,
    quantized_cls: str | None,
) -> str:
    """Resolve the worker from config, reconciling a quantization requirement.

    Args:
        default_cls: Backend worker used without an extension or quantization.
        config: Worker config, updated in place for legacy quantization recipes.
        quantized_cls: Required worker for quantization, or None when disabled.

    Returns:
        The configured worker FQN, or the backend default when unset.

    Raises:
        ValueError: The configured worker does not match the quantization worker.
    """
    configured_cls = config.get("worker_extension_cls_fqn")
    if quantized_cls is not None:
        if configured_cls is None:
            warnings.warn(
                "quantization requires "
                f"worker_extension_cls_fqn={quantized_cls!r}; setting it automatically. "
                "Set this field explicitly to silence this warning.",
                stacklevel=3,
            )
            config["worker_extension_cls_fqn"] = quantized_cls
        elif configured_cls != quantized_cls:
            raise ValueError(
                f"quantization requires worker_extension_cls_fqn={quantized_cls!r}, "
                f"got {configured_cls!r}."
            )
    configured_cls = config.get("worker_extension_cls_fqn")
    return configured_cls if configured_cls is not None else default_cls


def resolve_path(base_path: Path, path: str) -> Path:
    """Resolve a path relative to the base path."""
    if path.startswith("/"):
        return Path(path)
    return base_path / path


def merge_with_override(
    base_config: DictConfig, override_config: DictConfig
) -> DictConfig:
    """Merge configs with support for _override_ marker to completely override sections."""
    for key in list(override_config.keys()):
        # Keep mandatory values (``???``) unresolved while composing configs.
        # A child config or a CLI override may provide them after inheritance.
        if OmegaConf.is_missing(override_config, key):
            continue
        if isinstance(override_config[key], DictConfig):
            if override_config[key].get("_override_", False):
                # remove the _override_ marker
                override_config[key].pop("_override_")
                # remove the key from base_config so it won't be merged
                if key in base_config:
                    base_config.pop(key)

    merged_config = cast(DictConfig, OmegaConf.merge(base_config, override_config))
    return merged_config


def load_config_with_inheritance(
    config_path: Union[str, Path],
    base_dir: Optional[Union[str, Path]] = None,
) -> DictConfig:
    """Load a config file with inheritance support.

    Args:
        config_path: Path to the config file
        base_dir: Base directory for resolving relative paths. If None, uses config_path's directory

    Returns:
        Merged config dictionary
    """
    config_path = Path(config_path)
    if base_dir is None:
        base_dir = config_path.parent
    base_dir = Path(base_dir)

    config = OmegaConf.load(config_path)
    assert isinstance(config, DictConfig), (
        "Config must be a Dictionary Config (List Config not supported)"
    )

    # Handle inheritance
    if "defaults" in config:
        defaults = config.pop("defaults")
        if isinstance(defaults, (str, Path)):
            defaults = [defaults]
        elif isinstance(defaults, ListConfig):
            defaults = [str(d) for d in defaults]

        # Load and merge all parent configs
        base_config = OmegaConf.create({})
        for default in defaults:
            parent_path = resolve_path(base_dir, str(default))
            # Use parent's directory as base_dir for resolving its own defaults
            parent_config = load_config_with_inheritance(
                parent_path, parent_path.parent
            )
            base_config = cast(
                DictConfig, merge_with_override(base_config, parent_config)
            )

        # Merge with current config
        config = cast(DictConfig, merge_with_override(base_config, config))

    return config


def load_config(config_path: Union[str, Path]) -> DictConfig:
    """Load a config file with inheritance support and convert it to an OmegaConf object.

    The config inheritance system supports:

    1. Single inheritance:
        ```yaml
        # child.yaml
        defaults: parent.yaml
        common:
          value: 43
        ```

    2. Multiple inheritance:
        ```yaml
        # child.yaml
        defaults:
          - parent1.yaml
          - parent2.yaml
        common:
          value: 44
        ```

    3. Nested inheritance:
        ```yaml
        # parent.yaml
        defaults: grandparent.yaml
        common:
          value: 43

        # child.yaml
        defaults: parent.yaml
        common:
          value: 44
        ```

    4. Variable interpolation:
        ```yaml
        # parent.yaml
        base_value: 42
        derived:
          value: ${base_value}

        # child.yaml
        defaults: parent.yaml
        base_value: 43  # This will update both base_value and derived.value
        ```

    The system handles:
    - Relative and absolute paths
    - Multiple inheritance
    - Nested inheritance
    - Variable interpolation

    The inheritance is resolved depth-first, with later configs overriding earlier ones.
    This means in multiple inheritance, the last config in the list takes precedence.

    Args:
        config_path: Path to the config file

    Returns:
        Merged config dictionary
    """
    return load_config_with_inheritance(config_path)


class OverridesError(Exception):
    """Custom exception for Hydra override parsing errors."""

    pass


def _nest_flat_checkpointing_keys(
    cfg: DictConfig, overrides: list[Override]
) -> list[Override]:
    """Move flat checkpointing keys in a config and its overrides to the nested layout.

    The flat keys in ``cfg.checkpointing`` move into ``save`` and ``load`` as in
    ``CheckpointingConfig``, so an override of a nested key is not lost to a
    recipe's flat key, and an override of a flat key such as
    ``checkpointing.enabled`` is applied to its nested path.

    Args:
        cfg: Composed config, updated in place.
        overrides: Parsed Hydra overrides.

    Returns:
        The overrides, each flat checkpointing key replaced by its nested path.
    """
    # Deferred: nemo_rl.utils.checkpoint loads torch, which config loading does not need.
    from nemo_rl.utils.checkpoint import (
        FLAT_CHECKPOINTING_KEY_SECTIONS,
        nest_flat_checkpointing_keys,
    )

    checkpointing = cfg.get("checkpointing")
    if isinstance(checkpointing, DictConfig) and (
        FLAT_CHECKPOINTING_KEY_SECTIONS.keys() & checkpointing.keys()
    ):
        # resolve=False moves interpolations as written; they resolve from the root.
        cfg.checkpointing = nest_flat_checkpointing_keys(
            cast(dict[str, Any], OmegaConf.to_container(checkpointing, resolve=False))
        )

    nested_overrides = []
    for override in overrides:
        root, _, path = override.key_or_group.partition(".")
        section = FLAT_CHECKPOINTING_KEY_SECTIONS.get(path.split(".")[0])
        if root == "checkpointing" and section is not None:
            nested_path = f"checkpointing.{section}.{path}"
            nested_overrides.append(
                dataclasses.replace(override, key_or_group=nested_path)
            )
        else:
            nested_overrides.append(override)
    return nested_overrides


def parse_hydra_overrides(cfg: DictConfig, overrides: list[str]) -> DictConfig:
    """Parse and apply Hydra overrides to an OmegaConf config.

    Flat ``checkpointing`` keys in cfg and in overrides are moved to the nested
    ``save`` and ``load`` sections before the overrides are applied.

    Args:
        cfg: OmegaConf config to apply overrides to
        overrides: List of Hydra override strings

    Returns:
        Updated config with overrides applied

    Raises:
        OverridesError: If there's an error parsing or applying overrides
    """
    try:
        OmegaConf.set_struct(cfg, True)
        parser = OverridesParser.create()
        parsed = parser.parse_overrides(overrides=overrides)
        parsed = _nest_flat_checkpointing_keys(cfg, parsed)
        ConfigLoaderImpl._apply_overrides_to_config(overrides=parsed, cfg=cfg)
        return cfg
    except Exception as e:
        raise OverridesError(f"Failed to parse Hydra overrides: {str(e)}") from e


def warn_if_config_path_overridden(
    key: str,
    *,
    configured: Optional[str],
    effective: Optional[str],
    reason: str,
) -> None:
    """Emit a soft warning when a configured path is replaced at runtime.

    A replaced path sends output somewhere other than where the config says, so
    call sites that replace one report it here. Nothing is reported when the
    path is unset (``None`` or empty) or both paths name the same location.

    Args:
        key: Dotted config key, e.g. ``"logger.log_dir"``.
        configured: The path the config specifies.
        effective: The path the run uses instead.
        reason: Why the path is replaced; shown in parentheses.
    """
    if not configured:
        return
    same_location = effective is not None and (
        os.path.abspath(str(configured)) == os.path.abspath(str(effective))
    )
    if same_location:
        return
    warnings.warn(
        f"Config value {key}={configured!r} is overridden; using {effective!r} "
        f"({reason}).",
        stacklevel=2,
    )


def register_omegaconf_resolvers() -> None:
    """Register shared OmegaConf resolvers used in configs."""
    if not OmegaConf.has_resolver("add"):
        OmegaConf.register_new_resolver("add", lambda a, b: a + b)
    if not OmegaConf.has_resolver("mul"):
        OmegaConf.register_new_resolver("mul", lambda a, b: a * b)
    if not OmegaConf.has_resolver("div"):
        OmegaConf.register_new_resolver("div", lambda a, b: a / b)
    if not OmegaConf.has_resolver("max"):
        OmegaConf.register_new_resolver("max", lambda a, b: max(a, b))
