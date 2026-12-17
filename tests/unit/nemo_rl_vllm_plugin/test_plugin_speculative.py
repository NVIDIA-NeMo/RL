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
"""The draft module-sharing feature in nemo_rl_vllm_plugin.speculative."""

import importlib.util
import inspect
from types import SimpleNamespace

import pytest
from nemo_rl_vllm_plugin import envs, speculative
from nemo_rl_vllm_plugin.patching import ORIGINAL_ATTR
from nemo_rl_vllm_plugin.versions import implementation


@pytest.fixture
def spec_decode(monkeypatch):
    """vLLM's spec-decode modules; every target is restored after the test."""
    from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    for module in (eagle_utils, dflash_utils):
        monkeypatch.setattr(module, "_should_share", module._should_share)
    return SimpleNamespace(eagle=eagle_utils, dflash=dflash_utils, dspark=dspark_utils)


@pytest.mark.vllm
def test_targets_match_what_the_replacements_assume(spec_decode):
    """Fails on the vLLM bump that renames a target, changes its arguments, or moves
    the decision somewhere the replacements do not reach."""
    should_share = inspect.signature(spec_decode.eagle._should_share)
    assert list(should_share.parameters) == ["eagle", "flag", "draft", "target"]

    # The eagle and dspark loaders decide through eagle's sharing helpers; the helpers
    # and the dflash loader call _should_share.
    for loader in (
        spec_decode.eagle.load_eagle_model,
        spec_decode.dspark.load_dspark_model,
    ):
        source = inspect.getsource(loader)
        assert "share_target_lm_head(" in source, loader.__qualname__
        assert "maybe_share_target_embed(" in source, loader.__qualname__
    for decider in (
        spec_decode.eagle.share_target_lm_head,
        spec_decode.eagle.maybe_share_target_embed,
        spec_decode.dflash.load_dflash_model,
    ):
        assert "_should_share(" in inspect.getsource(decider), decider.__qualname__
    # dflash binds eagle's _should_share when it loads, so its own global is replaced.
    assert spec_decode.dflash._should_share is spec_decode.eagle._should_share
    # dspark imports it from eagle's module on each call, so replacing eagle's covers it.
    assert "_should_share" not in vars(spec_decode.dspark)
    dspark_loader = inspect.getsource(spec_decode.dspark.load_dspark_model)
    assert f"from {speculative.EAGLE_UTILS} import (" in dspark_loader
    # vLLM 0.33's SpecDecodeBaseProposer made a second embed_tokens decision; 0.35 has
    # none, so no change covers it. Fails if it comes back.
    assert importlib.util.find_spec("vllm.v1.spec_decode.llm_base_proposer") is None


def _apply_all() -> None:
    for change in speculative.CHANGES:
        assert change.env == envs.DRAFT_DISABLE_MODULE_SHARING
        implementation(change)()


@pytest.mark.vllm
def test_apply_replaces_every_target_once(spec_decode):
    _apply_all()
    targets = [
        (spec_decode.eagle, "_should_share"),
        (spec_decode.dflash, "_should_share"),
    ]
    installed = [getattr(owner, name) for owner, name in targets]
    for function in installed:
        assert hasattr(function, ORIGINAL_ATTR)
    for module in (spec_decode.eagle, spec_decode.dflash):
        assert module._should_share(None, "has_own_embed_tokens", None, None) is False

    _apply_all()
    assert [getattr(owner, name) for owner, name in targets] == installed
