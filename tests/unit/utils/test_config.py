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
import os
import tempfile
import warnings
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from nemo_rl.models.generation.vllm.utils import resolve_generation_worker_cls
from nemo_rl.models.policy.utils import resolve_policy_worker_cls
from nemo_rl.utils.config import (
    load_config,
    parse_hydra_overrides,
    register_omegaconf_resolvers,
    warn_if_config_path_overridden,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ULTRA_CONFIG_PATHS = [
    "examples/nemo_gym/nemotron-3-ultra/student_rlvr1.yaml",
    "examples/nemo_gym/nemotron-3-ultra/student_rlvr2.yaml",
    "examples/nemo_gym/nemotron-3-ultra/ifbench_teacher.yaml",
    "examples/nemo_gym/nemotron-3-ultra/reasoning_teacher.yaml",
    "examples/nemo_gym/nemotron-3-ultra/rlhf_teacher.yaml",
    "examples/nemo_gym/nemotron-3-ultra/swe_teacher.yaml",
    "examples/nemo_gym/nemotron-3-ultra/mopd.yaml",
]
NEMO_GYM_CONFIG_PATHS = ULTRA_CONFIG_PATHS + [
    "examples/nemo_gym/nemotron-3.5-lightning/rlvr.yaml",
]
# Select by content: every example that pins a service port range must stay
# inside the layout in virtual_cluster.py. Configs without a port key inherit
# the defaults and cannot violate the invariant themselves.
PORT_ISOLATION_CONFIG_PATHS = sorted(
    str(path.relative_to(REPO_ROOT))
    for path in (REPO_ROOT / "examples").rglob("*.yaml")
    if "port_range" in path.read_text()
)
assert PORT_ISOLATION_CONFIG_PATHS, "port-isolation config selection matched nothing"


@pytest.fixture
def temp_config_dir():
    """Create a temporary directory for test configs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


def create_test_config(config_dir: Path, name: str, content: str):
    """Create a test config file."""
    config_path = config_dir / name
    config_path.write_text(content)
    return config_path


def test_single_inheritance(temp_config_dir):
    """Test basic inheritance from a single parent."""
    # Create parent config
    parent_content = """
    common:
      value: 42
    parent_only:
      value: 100
    """
    create_test_config(temp_config_dir, "parent.yaml", parent_content)

    # Create child config
    child_content = """
    defaults: parent.yaml
    common:
      value: 43
    child_only:
      value: 200
    """
    child_path = create_test_config(temp_config_dir, "child.yaml", child_content)

    # Load and verify
    config = load_config(child_path)
    assert config.common.value == 43  # Child overrides parent
    assert config.parent_only.value == 100  # Parent value preserved
    assert config.child_only.value == 200  # Child-only value exists


def test_multiple_inheritance(temp_config_dir):
    """Test inheritance from multiple parents."""
    # Create first parent
    parent1_content = """
    common:
      value: 42
    parent1_only:
      value: 100
    """
    create_test_config(temp_config_dir, "parent1.yaml", parent1_content)

    # Create second parent
    parent2_content = """
    common:
      value: 43
    parent2_only:
      value: 200
    """
    create_test_config(temp_config_dir, "parent2.yaml", parent2_content)

    # Create child config
    child_content = """
    defaults:
      - parent1.yaml
      - parent2.yaml
    common:
      value: 44
    child_only:
      value: 300
    """
    child_path = create_test_config(temp_config_dir, "child.yaml", child_content)

    # Load and verify
    config = load_config(child_path)
    assert config.common.value == 44  # Child overrides both parents
    assert config.parent1_only.value == 100  # First parent value preserved
    assert config.parent2_only.value == 200  # Second parent value preserved
    assert config.child_only.value == 300  # Child-only value exists


def test_absolute_path_inheritance(temp_config_dir):
    """Test inheritance using absolute paths."""
    # Create parent config
    parent_content = """
    common:
      value: 42
    """
    parent_path = create_test_config(temp_config_dir, "parent.yaml", parent_content)

    # Create child config with absolute path
    child_content = f"""
    defaults: {parent_path}
    common:
      value: 43
    """
    child_path = create_test_config(temp_config_dir, "child.yaml", child_content)

    # Load and verify
    config = load_config(child_path)
    assert config.common.value == 43  # Child overrides parent


def test_no_inheritance(temp_config_dir):
    """Test config without inheritance."""
    content = """
    common:
      value: 42
    """
    config_path = create_test_config(temp_config_dir, "config.yaml", content)

    # Load and verify
    config = load_config(config_path)
    assert config.common.value == 42


def test_nested_inheritance(temp_config_dir):
    """Test nested inheritance (parent inherits from grandparent)."""
    # Create grandparent config
    grandparent_content = """
    common:
      value: 42
    grandparent_only:
      value: 100
    """
    create_test_config(temp_config_dir, "grandparent.yaml", grandparent_content)

    # Create parent config
    parent_content = """
    defaults: grandparent.yaml
    common:
      value: 43
    parent_only:
      value: 200
    """
    create_test_config(temp_config_dir, "parent.yaml", parent_content)

    # Create child config
    child_content = """
    defaults: parent.yaml
    common:
      value: 44
    child_only:
      value: 300
    """
    child_path = create_test_config(temp_config_dir, "child.yaml", child_content)

    # Load and verify
    config = load_config(child_path)
    assert config.common.value == 44  # Child overrides all
    assert config.grandparent_only.value == 100  # Grandparent value preserved
    assert config.parent_only.value == 200  # Parent value preserved
    assert config.child_only.value == 300  # Child-only value exists


def test_inheritance_preserves_missing_mandatory_value(temp_config_dir):
    """Test that a mandatory parent value can be supplied after inheritance."""
    create_test_config(temp_config_dir, "parent.yaml", "required: ???")
    child_path = create_test_config(
        temp_config_dir,
        "child.yaml",
        "defaults: parent.yaml",
    )

    config = load_config(child_path)

    assert OmegaConf.is_missing(config, "required")


def test_interpolation(temp_config_dir):
    """Test that interpolation works with inherited configs."""
    # Create parent config
    parent_content = """
    base_value: 42
    derived:
      value: ${base_value}
    """
    create_test_config(temp_config_dir, "parent.yaml", parent_content)

    # Create child config
    child_content = """
    defaults: parent.yaml
    base_value: 43
    """
    child_path = create_test_config(temp_config_dir, "child.yaml", child_content)

    # Load and verify
    config = load_config(child_path)
    assert config.base_value == 43
    assert config.derived.value == 43  # Interpolation uses child's base_value


def test_add_resolver():
    """Test the arithmetic resolver used by Ultra configs."""
    register_omegaconf_resolvers()
    config = OmegaConf.create({"value": "${add:2,3}"})

    assert config.value == 5


@pytest.mark.parametrize("config_path", NEMO_GYM_CONFIG_PATHS)
def test_nemo_gym_configs_satisfy_current_grpo_contract(config_path):
    """Ensure production NeMo Gym configs satisfy the current GRPO contract."""
    from nemo_rl.algorithms.grpo import MasterConfig
    from nemo_rl.utils.checkpoint import CheckpointManager

    register_omegaconf_resolvers()
    config = load_config(REPO_ROOT / config_path)

    # These values are intentionally supplied by recipe launchers at runtime.
    config.policy.model_name = "test-model"
    for split in ("train", "validation"):
        datasets = config.data.get(split)
        if datasets is None:
            continue
        if not OmegaConf.is_list(datasets):
            datasets = [datasets]
        for dataset in datasets:
            if "data_path" in dataset:
                dataset.data_path = "/tmp/test-data.jsonl"

    if OmegaConf.is_missing(config, "sif_dir"):
        config["sif_dir"] = "/tmp/test-sifs"
    if "_teachers" in config and OmegaConf.is_missing(config["_teachers"], "general"):
        config["_teachers"]["general"] = "/tmp/test-teacher"

    resolved = OmegaConf.to_container(config, resolve=True)

    # The real contract checks: the config validates against GRPO's MasterConfig
    # schema and the checkpointing block is accepted by CheckpointManager.
    master_config = MasterConfig.model_validate(resolved)
    CheckpointManager(master_config.checkpointing)


@pytest.mark.parametrize("config_path", PORT_ISOLATION_CONFIG_PATHS)
def test_example_service_port_ranges_are_isolated(config_path):
    """Resolved example configs must not bypass the below-9000 port layout."""
    from nemo_rl.distributed.virtual_cluster import (
        DEFAULT_GENERATION_PORT_RANGE_HIGH,
        DEFAULT_GENERATION_PORT_RANGE_LOW,
        DEFAULT_GENERATION_ROUTER_PORT_RANGE_HIGH,
        DEFAULT_GENERATION_ROUTER_PORT_RANGE_LOW,
        DEFAULT_GYM_PORT_RANGE_HIGH,
        DEFAULT_GYM_PORT_RANGE_LOW,
        DEFAULT_MASTER_PORT_RANGE_HIGH,
        DEFAULT_MASTER_PORT_RANGE_LOW,
    )

    config = load_config(REPO_ROOT / config_path)

    def select_int(path: str, default: int) -> int:
        value = OmegaConf.select(config, path, default=default)
        assert isinstance(value, int)
        return value

    def effective_range(
        prefix: str, default_low: int, default_high: int
    ) -> tuple[int, int]:
        return (
            select_int(f"{prefix}.port_range_low", default_low),
            select_int(f"{prefix}.port_range_high", default_high),
        )

    router_range = effective_range(
        "async_rl.generation_router",
        DEFAULT_GENERATION_ROUTER_PORT_RANGE_LOW,
        DEFAULT_GENERATION_ROUTER_PORT_RANGE_HIGH,
    )
    generation_range = effective_range(
        "policy.generation",
        DEFAULT_GENERATION_PORT_RANGE_LOW,
        DEFAULT_GENERATION_PORT_RANGE_HIGH,
    )
    gym_range = effective_range(
        "env.nemo_gym",
        DEFAULT_GYM_PORT_RANGE_LOW,
        DEFAULT_GYM_PORT_RANGE_HIGH,
    )

    # cluster uses master_port_range_low/high rather than a nested master block.
    master_range = (
        select_int(
            "cluster.master_port_range_low",
            DEFAULT_MASTER_PORT_RANGE_LOW,
        ),
        select_int(
            "cluster.master_port_range_high",
            DEFAULT_MASTER_PORT_RANGE_HIGH,
        ),
    )

    assert (
        DEFAULT_GENERATION_ROUTER_PORT_RANGE_LOW
        <= router_range[0]
        < router_range[1]
        <= DEFAULT_GENERATION_ROUTER_PORT_RANGE_HIGH
    )
    assert DEFAULT_MASTER_PORT_RANGE_LOW <= master_range[0] < master_range[1]
    assert master_range[1] <= DEFAULT_MASTER_PORT_RANGE_HIGH
    assert (
        DEFAULT_GENERATION_PORT_RANGE_LOW
        <= generation_range[0]
        < generation_range[1]
        <= DEFAULT_GENERATION_PORT_RANGE_HIGH
    )
    assert (
        DEFAULT_GYM_PORT_RANGE_LOW
        <= gym_range[0]
        < gym_range[1]
        <= DEFAULT_GYM_PORT_RANGE_HIGH
    )
    assert router_range[1] <= master_range[0]
    assert master_range[1] <= generation_range[0]
    assert generation_range[1] <= gym_range[0]
    assert gym_range[1] < 9000


def test_parse_hydra_overrides():
    """Test parsing and applying Hydra overrides."""
    from nemo_rl.utils.config import OverridesError, parse_hydra_overrides

    # Create initial config
    cfg = OmegaConf.create(
        {
            "model": {"type": "default", "hidden_size": 768},
            "training": {"batch_size": 32, "learning_rate": 1e-4},
        }
    )

    # Test basic override
    overrides = ["model.type=transformer"]
    updated_cfg = parse_hydra_overrides(cfg, overrides)
    assert updated_cfg.model.type == "transformer"
    assert updated_cfg.model.hidden_size == 768  # Unchanged

    # Test nested override
    overrides = ["model.hidden_size=1024"]
    updated_cfg = parse_hydra_overrides(cfg, overrides)
    assert updated_cfg.model.hidden_size == 1024

    # Test multiple overrides
    overrides = ["training.batch_size=64", "training.learning_rate=2e-4"]
    updated_cfg = parse_hydra_overrides(cfg, overrides)
    assert updated_cfg.training.batch_size == 64
    assert updated_cfg.training.learning_rate == 2e-4

    # Test invalid override
    overrides = ["nonexistent.key=value"]
    with pytest.raises(OverridesError):
        parse_hydra_overrides(cfg, overrides)

    # Test invalid syntax
    overrides = ["invalid.syntax"]
    with pytest.raises(OverridesError):
        parse_hydra_overrides(cfg, overrides)

    # Test empty overrides
    overrides = []
    updated_cfg = parse_hydra_overrides(cfg, overrides)
    assert updated_cfg == cfg  # Config should be unchanged

    # Test override additions and deletions
    overrides = [
        "+model.num_layers=12",
        "++model.type=transformer",
        "~training.batch_size",
    ]
    updated_cfg = parse_hydra_overrides(cfg, overrides)
    assert updated_cfg.model.num_layers == 12
    assert updated_cfg.model.type == "transformer"
    assert "batch_size" not in updated_cfg.training


@pytest.fixture
def nested_checkpointing_cfg():
    return OmegaConf.create(
        {
            "checkpointing": {
                "checkpoint_dir": "results/base",
                "save": {"enabled": True, "save_period": 10},
                "load": {"pretrained_checkpoint": None},
            }
        }
    )


def test_flat_checkpointing_overrides_set_the_nested_keys(nested_checkpointing_cfg):
    # The flat keys that tests/functional/sft.sh overrides.
    cfg = parse_hydra_overrides(
        nested_checkpointing_cfg,
        [
            "checkpointing.enabled=false",
            "checkpointing.save_period=3",
            "checkpointing.checkpoint_dir=/tmp/sft_checkpoints",
        ],
    )

    assert OmegaConf.to_container(cfg.checkpointing) == {
        "checkpoint_dir": "/tmp/sft_checkpoints",
        "save": {"enabled": False, "save_period": 3},
        "load": {"pretrained_checkpoint": None},
    }


def test_prefixed_flat_checkpointing_overrides_set_the_nested_keys(
    nested_checkpointing_cfg,
):
    cfg = parse_hydra_overrides(
        nested_checkpointing_cfg,
        [
            "+checkpointing.keep_top_k=2",
            "++checkpointing.enabled=false",
            "~checkpointing.save_period",
            "++checkpointing.pretrained_checkpoint.path=/ckpt",
        ],
    )

    assert OmegaConf.to_container(cfg.checkpointing) == {
        "checkpoint_dir": "results/base",
        "save": {"enabled": False, "keep_top_k": 2},
        "load": {"pretrained_checkpoint": {"path": "/ckpt"}},
    }


def test_flat_recipe_checkpointing_keys_are_nested_before_overrides(
    temp_config_dir,
):
    create_test_config(
        temp_config_dir,
        "base.yaml",
        """
val_period: 10
checkpointing:
  checkpoint_dir: results/base
  save:
    enabled: false
    save_period: 10
  load:
    pretrained_checkpoint: null
""",
    )
    recipe_path = create_test_config(
        temp_config_dir,
        "recipe.yaml",
        """
defaults: base.yaml
checkpointing:
  enabled: true
  save_period: ${val_period}
  pretrained_checkpoint:
    path: /old
    format: megatron_bridge
  model_save_format: torch_save
""",
    )

    cfg = parse_hydra_overrides(
        load_config(recipe_path),
        [
            "checkpointing.save.enabled=false",
            "checkpointing.pretrained_checkpoint.path=/new",
            "val_period=5",
        ],
    )

    assert OmegaConf.to_container(cfg.checkpointing, resolve=True) == {
        "checkpoint_dir": "results/base",
        "save": {"enabled": False, "save_period": 5},
        "load": {
            "pretrained_checkpoint": {"path": "/new", "format": "megatron_bridge"}
        },
        # Neither a save nor a load key, so CheckpointManager still sees and rejects it.
        "model_save_format": "torch_save",
    }


def test_warn_if_config_path_overridden_reports_both_paths_and_reason():
    with pytest.warns(UserWarning) as record:
        warn_if_config_path_overridden(
            "env.nemo_gym.nemo_gym_log_dir",
            configured="logs/nemo_gym",
            effective="results/run/exp_001/nemo_gym",
            reason="kept with the run's logs",
        )

    assert [str(warning.message) for warning in record] == [
        "Config value env.nemo_gym.nemo_gym_log_dir='logs/nemo_gym' is overridden; "
        "using 'results/run/exp_001/nemo_gym' (kept with the run's logs)."
    ]
    # stacklevel=2 attributes the warning to the code that replaced the path.
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    ("configured", "effective"),
    [
        pytest.param(None, "results/run", id="unset"),
        pytest.param("", "results/run", id="empty"),
        pytest.param("results/run", "results/run", id="unchanged"),
        pytest.param("results/./run/", "results/run", id="respelled"),
    ],
)
def test_warn_if_config_path_overridden_is_silent_without_a_new_location(
    configured, effective
):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_config_path_overridden(
            "logger.log_dir",
            configured=configured,
            effective=effective,
            reason="unused",
        )


def test_warn_if_config_path_overridden_matches_relative_and_absolute_paths(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_config_path_overridden(
            "logger.log_dir",
            configured=os.path.join(tmp_path, "results", "run"),
            effective="results/run",
            reason="unused",
        )


@pytest.fixture(
    params=[
        (
            resolve_policy_worker_cls,
            "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker",
            "nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker",
        ),
        (
            resolve_policy_worker_cls,
            "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker",
            "nemo_rl.modelopt.models.policy.workers.automodel_quant_policy_worker.AutomodelQuantPolicyWorker",
        ),
        (
            resolve_generation_worker_cls,
            "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker",
            "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantGenerationWorker",
        ),
        (
            resolve_generation_worker_cls,
            "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker",
            "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantAsyncGenerationWorker",
        ),
    ],
    ids=["megatron", "automodel", "vllm-sync", "vllm-async"],
)
def worker_resolver(request):
    return request.param


@pytest.mark.parametrize("include_null", [False, True])
def test_quantization_fills_config_once(worker_resolver, include_null: bool) -> None:
    resolve, default_cls, quantized_cls = worker_resolver
    config = {"quant_cfg": "NVFP4"}
    if include_null:
        config["worker_extension_cls_fqn"] = None
    with pytest.warns(UserWarning, match="setting it automatically") as recorded:
        assert resolve(default_cls, config) == quantized_cls
    assert quantized_cls in str(recorded[0].message)
    assert config["worker_extension_cls_fqn"] == quantized_cls
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve(default_cls, config) == quantized_cls


def test_matching_quant_worker_is_accepted_without_warning(worker_resolver) -> None:
    resolve, default_cls, quantized_cls = worker_resolver
    config = {"quant_cfg": "NVFP4", "worker_extension_cls_fqn": quantized_cls}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve(default_cls, config) == quantized_cls


@pytest.mark.parametrize("extension", ["default", "custom", "other_quant_backend"])
def test_quantization_rejects_incompatible_worker(
    worker_resolver, extension: str
) -> None:
    resolve, default_cls, quantized_cls = worker_resolver
    if extension == "default":
        configured_cls = default_cls
    elif extension == "custom":
        configured_cls = "tests.workers.CustomWorker"
    else:
        async_worker = "nemo_rl.modelopt.models.generation.vllm_quant_worker.VllmQuantAsyncGenerationWorker"
        configured_cls = (
            "nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker.MegatronQuantPolicyWorker"
            if quantized_cls == async_worker
            else async_worker
        )
    config = {"quant_cfg": "NVFP4", "worker_extension_cls_fqn": configured_cls}
    with pytest.raises(ValueError, match="quantization requires") as exc:
        resolve(default_cls, config)
    assert quantized_cls in str(exc.value)
    assert configured_cls in str(exc.value)
    assert config["worker_extension_cls_fqn"] == configured_cls


@pytest.mark.parametrize("extension", [None, "tests.workers.CustomWorker"])
def test_unquantized_worker_selection(worker_resolver, extension: str | None) -> None:
    resolve, default_cls, _ = worker_resolver
    config = {"quant_cfg": None, "worker_extension_cls_fqn": extension}
    original = config.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve(default_cls, config) == (extension or default_cls)
    assert config == original
