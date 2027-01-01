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

from pathlib import Path

import pytest
from omegaconf import OmegaConf
from pydantic import ValidationError

from nemo_rl.algorithms.grpo import MasterConfig
from nemo_rl.models.policy.draft_config import (
    DFlashDraftConfig,
    DraftOptimizerConfig,
    DSparkDraftConfig,
    Eagle3DraftConfig,
    draft_duty_cycle,
)
from nemo_rl.utils.config import load_config, register_omegaconf_resolvers

REPO_ROOT = Path(__file__).resolve().parents[4]

register_omegaconf_resolvers()


def test_draft_optimizer_config_is_typed() -> None:
    draft = Eagle3DraftConfig(
        enabled=True,
        optimizer={
            "lr": 1.0e-5,
            "min_lr": 1.0e-6,
            "weight_decay": 0.02,
        },
    )

    assert draft.optimizer == DraftOptimizerConfig(
        lr=1.0e-5,
        min_lr=1.0e-6,
        weight_decay=0.02,
    )


def test_eagle3_draft_config_accepts_legacy_mapping_without_speculator_type() -> None:
    from nemo_rl.models.policy.draft_config import Eagle3DraftConfig

    config = Eagle3DraftConfig.model_validate(
        {"enabled": True, "model_name": "draft", "loss_weight": 0.25}
    )

    assert config.speculator_type == "eagle3"


def test_eagle3_draft_config_preserves_extra_legacy_keys() -> None:
    from nemo_rl.models.policy.draft_config import Eagle3DraftConfig

    config = Eagle3DraftConfig.model_validate({"legacy_extension": 7})

    assert config.model_dump()["legacy_extension"] == 7


def test_eagle3_draft_config_rejects_near_miss_typo_keys() -> None:
    from nemo_rl.models.policy.draft_config import Eagle3DraftConfig

    with pytest.raises(ValidationError, match="did you mean 'enabled'"):
        Eagle3DraftConfig.model_validate({"enalbed": True})
    with pytest.raises(ValidationError, match="did you mean 'loss_weight'"):
        Eagle3DraftConfig.model_validate({"loss_wieght": 0.5})


def test_grpo_master_config_parses_nested_draft_model() -> None:
    path = REPO_ROOT / "examples/configs/grpo_math_1B.yaml"
    raw = OmegaConf.to_container(load_config(path), resolve=True)

    config = MasterConfig(**raw)

    assert isinstance(config.policy["draft"], Eagle3DraftConfig)
    assert config.policy["draft"].speculator_type == "eagle3"


def test_omitted_draft_config_does_not_request_refit() -> None:
    from nemo_rl.models.policy.draft_config import draft_refit_enabled

    assert draft_refit_enabled(None) is False


def test_coerce_draft_config_accepts_a_raw_mapping() -> None:
    """PolicyConfig is a TypedDict, so hand-built configs arrive as dicts.

    Every downstream reader accesses the draft config by attribute, so the
    mapping input has to survive as a validated model rather than a dict.
    """
    from nemo_rl.models.policy.draft_config import coerce_draft_config

    coerced = coerce_draft_config({"enabled": True, "model_name": "draft"})

    assert isinstance(coerced, Eagle3DraftConfig)
    assert coerced.enabled is True
    assert coerced.model_name == "draft"


def test_coerce_draft_config_validates_a_nested_optimizer_mapping() -> None:
    from nemo_rl.models.policy.draft_config import coerce_draft_config

    coerced = coerce_draft_config({"enabled": True, "optimizer": {"lr": 1.0e-5}})

    assert coerced is not None
    assert coerced.optimizer == DraftOptimizerConfig(lr=1.0e-5)


def test_coerce_draft_config_passes_through_models_and_none() -> None:
    from nemo_rl.models.policy.draft_config import coerce_draft_config

    already = Eagle3DraftConfig(enabled=True)

    assert coerce_draft_config(already) is already
    assert coerce_draft_config(None) is None


def test_raw_mapping_draft_config_requests_refit_when_enabled() -> None:
    from nemo_rl.models.policy.draft_config import draft_refit_enabled

    assert draft_refit_enabled({"enabled": True}) is True
    assert draft_refit_enabled({"enabled": False}) is False


@pytest.mark.parametrize(
    "config",
    [
        None,
        DFlashDraftConfig(enabled=True),
        DFlashDraftConfig(enabled=True, train_interval=4, train_burst=4),
        DSparkDraftConfig(enabled=False, train_interval=4, train_burst=1),
        Eagle3DraftConfig(enabled=True),
    ],
    ids=["none", "default", "burst_equals_interval", "disabled", "eagle3"],
)
def test_draft_duty_cycle_is_none_when_the_draft_trains_every_update(config) -> None:
    assert draft_duty_cycle(config) is None


def test_draft_duty_cycle_reads_a_block_drafter_model_or_raw_mapping() -> None:
    assert draft_duty_cycle(
        DSparkDraftConfig(enabled=True, train_interval=12, train_burst=2)
    ) == (12, 2)
    assert draft_duty_cycle(
        {
            "speculator_type": "dflash",
            "enabled": True,
            "train_interval": 24,
            "train_burst": 1,
        }
    ) == (24, 1)
