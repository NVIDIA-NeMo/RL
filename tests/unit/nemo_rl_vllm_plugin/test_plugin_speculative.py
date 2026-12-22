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
    """vLLM's spec-decode modules; every target is restored after the test.

    vLLM 0.33 also decides in ``SpecDecodeBaseProposer``; 0.35 has no base proposer.
    """
    from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    for module in (eagle_utils, dflash_utils):
        monkeypatch.setattr(module, "_should_share", module._should_share)
    base_proposer = proposer = None
    if implementation(speculative.CHANGES[2]) is not None:
        from vllm.v1.spec_decode import llm_base_proposer as base_proposer

        proposer = base_proposer.SpecDecodeBaseProposer
        monkeypatch.setattr(
            proposer, "_maybe_share_embeddings", proposer._maybe_share_embeddings
        )
    return SimpleNamespace(
        eagle=eagle_utils,
        dflash=dflash_utils,
        dspark=dspark_utils,
        base_proposer=base_proposer,
        proposer=proposer,
    )


@pytest.mark.vllm
def test_targets_match_what_the_replacements_assume(spec_decode):
    """Fails on the vLLM bump that renames a target, changes its arguments, or moves
    the decision somewhere the replacements do not reach."""
    should_share = inspect.signature(spec_decode.eagle._should_share)
    assert list(should_share.parameters) == ["eagle", "flag", "draft", "target"]

    # Each loader decides through _should_share. vLLM 0.35 moved the eagle and dspark
    # loaders' decisions into eagle's sharing helpers, which they call.
    if spec_decode.proposer is not None:  # vLLM 0.33
        deciders = (
            spec_decode.eagle.load_eagle_model,
            spec_decode.eagle.maybe_share_target_embed,
            spec_decode.dflash.load_dflash_model,
            spec_decode.dspark.load_dspark_model,
        )
    else:
        deciders = (
            spec_decode.eagle.share_target_lm_head,
            spec_decode.eagle.maybe_share_target_embed,
            spec_decode.dflash.load_dflash_model,
        )
        for loader in (
            spec_decode.eagle.load_eagle_model,
            spec_decode.dspark.load_dspark_model,
        ):
            source = inspect.getsource(loader)
            assert "share_target_lm_head(" in source, loader.__qualname__
            assert "maybe_share_target_embed(" in source, loader.__qualname__
    for decider in deciders:
        assert "_should_share(" in inspect.getsource(decider), decider.__qualname__
    # dflash binds eagle's _should_share when it loads, so its own global is replaced.
    assert spec_decode.dflash._should_share is spec_decode.eagle._should_share
    # dspark imports it from eagle's module on each call, so replacing eagle's covers it.
    assert "_should_share" not in vars(spec_decode.dspark)
    dspark_loader = inspect.getsource(spec_decode.dspark.load_dspark_model)
    assert f"from {speculative.EAGLE_UTILS} import (" in dspark_loader

    if spec_decode.proposer is None:
        # The base-proposer change maps to None only because the module is gone.
        assert importlib.util.find_spec(speculative.BASE_PROPOSER) is None
        return
    share_embeddings = inspect.signature(spec_decode.proposer._maybe_share_embeddings)
    assert list(share_embeddings.parameters) == ["self", "target_language_model"]
    assert "self._maybe_share_embeddings(" in inspect.getsource(
        spec_decode.base_proposer
    )


def _apply_all() -> None:
    for change in speculative.CHANGES:
        assert change.env == envs.DRAFT_DISABLE_MODULE_SHARING
        apply = implementation(change)
        if apply is not None:
            apply()


@pytest.mark.vllm
def test_apply_replaces_every_target_once(spec_decode):
    _apply_all()
    targets = [
        (spec_decode.eagle, "_should_share"),
        (spec_decode.dflash, "_should_share"),
    ]
    if spec_decode.proposer is not None:
        targets.append((spec_decode.proposer, "_maybe_share_embeddings"))
    installed = [getattr(owner, name) for owner, name in targets]
    for function in installed:
        assert hasattr(function, ORIGINAL_ATTR)
    for module in (spec_decode.eagle, spec_decode.dflash):
        assert module._should_share(None, "has_own_embed_tokens", None, None) is False
    if spec_decode.proposer is not None:
        assert spec_decode.proposer._maybe_share_embeddings(None, None) is None

    _apply_all()
    assert [getattr(owner, name) for owner, name in targets] == installed
