# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from examples import run_vlm_grpo
from nemo_rl.config.validation import EntryPoint


def test_vlm_entrypoint_materializes_video_contract(monkeypatch):
    """The VLM runner must override vLLM VideoMediaIO's 32-frame default."""

    class Materialized(RuntimeError):
        pass

    config = SimpleNamespace(policy={"generation": {}}, data={})
    materialize = MagicMock(side_effect=Materialized)

    monkeypatch.setattr(
        run_vlm_grpo,
        "parse_args",
        lambda: (Namespace(config="config.yaml"), []),
    )
    monkeypatch.setattr(run_vlm_grpo, "load_config", lambda _: {})
    monkeypatch.setattr(
        run_vlm_grpo.OmegaConf,
        "to_container",
        lambda *_args, **_kwargs: {},
    )
    monkeypatch.setattr(
        run_vlm_grpo, "MasterConfig", SimpleNamespace(model_validate=lambda _: config)
    )
    check_features = MagicMock()
    monkeypatch.setattr(run_vlm_grpo, "check_unsupported_feature", check_features)
    monkeypatch.setattr(run_vlm_grpo, "materialize_vllm_video_config", materialize)

    with pytest.raises(Materialized):
        run_vlm_grpo.main()

    check_features.assert_called_once_with(config, entrypoint=EntryPoint.GRPO)
    materialize.assert_called_once_with(config.policy, config.data)
