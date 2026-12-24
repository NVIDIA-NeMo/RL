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

from types import SimpleNamespace
from typing import Any, Literal, get_args, get_origin, get_type_hints
from unittest.mock import Mock

import pytest


@pytest.mark.mcore
@pytest.mark.parametrize(
    "normalization, policy_divisor",
    [("group_token_mean", 1), ("sequence_mean", 2), ("global_token_mean", 8)],
)
def test_indexer_gradient_scaling_matches_megatron_attention_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    normalization: Literal["group_token_mean", "sequence_mean", "global_token_mean"],
    policy_divisor: int,
) -> None:
    import torch
    from megatron.core import parallel_state
    from megatron.core.pipeline_parallel.schedules import (
        _get_experimental_attention_variant_loss_scale_func,
    )
    from megatron.core.transformer.experimental_attention_variant.dsa import (
        DSAIndexerLossAutoScaler,
    )
    from megatron.core.transformer.transformer_config import TransformerConfig

    from nemo_rl.algorithms.loss import ClippedPGLossFn
    from nemo_rl.algorithms.loss.interfaces import get_objective_reduction
    from nemo_rl.config.schema.algo import ClippedPGLossConfig
    from nemo_rl.models.megatron.draft.step_state import DraftStepState
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    annotation = get_type_hints(TransformerConfig)["experimental_attention_variant"]
    variants = {
        variant
        for option in (annotation, *get_args(annotation))
        if get_origin(option) is Literal
        for variant in get_args(option)
    }
    assert variants
    dsa_variants = {
        variant
        for variant in variants
        if _get_experimental_attention_variant_loss_scale_func(
            SimpleNamespace(experimental_attention_variant=variant)
        )
        is DSAIndexerLossAutoScaler.set_loss_scale
    }
    assert dsa_variants
    # SSA providers can supply their own loss-scale hook outside the default dispatch.
    indexer_variants = dsa_variants | {"ssa"}

    dp_group = object()
    monkeypatch.setattr(parallel_state, "get_data_parallel_group", lambda: dp_group)
    monkeypatch.setattr(torch.distributed, "all_reduce", Mock())
    loss_fn = ClippedPGLossFn(ClippedPGLossConfig(normalization=normalization))

    class ReachedGradientFinalization(Exception):
        pass

    def finalize_model_grads(*_args: Any) -> None:
        # Stop at the optimizer boundary before any real Megatron collectives.
        raise ReachedGradientFinalization

    for variant in sorted(variants | {"ssa"}):
        indexer = torch.nn.Parameter(torch.ones(4))
        indexer.main_grad = torch.ones_like(indexer)
        worker = object.__new__(MegatronPolicyWorkerImpl)
        worker.cfg = {
            "megatron_cfg": {
                "distributed_data_parallel_config": {"overlap_grad_reduce": False},
            },
        }
        worker.model = SimpleNamespace(
            config=SimpleNamespace(experimental_attention_variant=variant),
            named_parameters=lambda: [("decoder.attention.indexer.weight", indexer)],
            scale_gradients=lambda factor: indexer.main_grad.mul_(factor.item()),
        )
        state = {
            "loss_fn": loss_fn,
            "objective_reduction": get_objective_reduction(loss_fn),
            "local_valid_seqs": torch.tensor(2.0),
            "local_valid_toks": torch.tensor(8.0),
            "local_objective_denominator": torch.tensor(1.0),
            "draft_step_state": DraftStepState(),
            "mtp_enabled": False,
            "saved_finalize_model_grads_func": finalize_model_grads,
        }

        with pytest.raises(ReachedGradientFinalization):
            worker._finish_train_step_body(state)

        divisor = (
            8
            if normalization == "group_token_mean" and variant in indexer_variants
            else policy_divisor
        )
        torch.testing.assert_close(
            indexer.main_grad,
            torch.full_like(indexer.main_grad, 1 / divisor),
            msg=f"Unexpected indexer gradient scale for {variant}",
        )


@pytest.mark.mcore
@pytest.mark.parametrize("gradient_owner", ["mtp", "draft"])
def test_indexer_scaling_preserves_other_gradient_owners(gradient_owner: str) -> None:
    # Backend imports stay inside the selected MCore test.
    import torch
    from megatron.core.optimizer.optimizer import (
        GRAD_NORM_GROUP_ATTR,
        MTP_GRAD_NORM_GROUP,
    )

    from nemo_rl.models.megatron.draft.utils import DRAFT_GRAD_NORM_GROUP
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    indexer = torch.nn.Parameter(torch.ones(4))
    owned_indexer = torch.nn.Parameter(torch.ones(4))
    indexer.main_grad = torch.ones_like(indexer)
    owned_indexer.main_grad = torch.ones_like(owned_indexer)
    owner = {"mtp": MTP_GRAD_NORM_GROUP, "draft": DRAFT_GRAD_NORM_GROUP}[gradient_owner]
    setattr(owned_indexer, GRAD_NORM_GROUP_ATTR, owner)
    worker = object.__new__(MegatronPolicyWorkerImpl)
    worker.model = SimpleNamespace(
        named_parameters=lambda: [
            ("decoder.attention.indexer.weight", indexer),
            (f"{gradient_owner}.attention.indexer.weight", owned_indexer),
        ],
    )

    worker._scale_dsa_indexer_param_grads(0.25)

    torch.testing.assert_close(indexer.main_grad, torch.full_like(indexer, 0.25))
    torch.testing.assert_close(owned_indexer.main_grad, torch.ones_like(owned_indexer))


@pytest.mark.mcore
def test_indexer_scaling_skips_frozen_unrelated_and_missing_gradients() -> None:
    # Backend imports stay inside the selected MCore test.
    import torch

    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    indexer = torch.nn.Parameter(torch.ones(4))
    frozen_indexer = torch.nn.Parameter(torch.ones(4), requires_grad=False)
    unrelated = torch.nn.Parameter(torch.ones(4))
    missing_buffer = torch.nn.Parameter(torch.ones(4))
    empty_buffer = torch.nn.Parameter(torch.ones(4))
    for parameter in (indexer, frozen_indexer, unrelated):
        parameter.main_grad = torch.ones_like(parameter)
    empty_buffer.main_grad = None
    worker = object.__new__(MegatronPolicyWorkerImpl)
    worker.model = SimpleNamespace(
        named_parameters=lambda: [
            ("decoder.attention.indexer.weight", indexer),
            ("decoder.attention.indexer.frozen", frozen_indexer),
            ("decoder.attention.not_indexer.weight", unrelated),
            ("decoder.attention.indexer.missing", missing_buffer),
            ("decoder.attention.indexer.empty", empty_buffer),
        ],
    )

    worker._scale_dsa_indexer_param_grads(0.25)

    torch.testing.assert_close(indexer.main_grad, torch.full_like(indexer, 0.25))
    torch.testing.assert_close(
        frozen_indexer.main_grad, torch.ones_like(frozen_indexer)
    )
    torch.testing.assert_close(unrelated.main_grad, torch.ones_like(unrelated))
    assert not hasattr(missing_buffer, "main_grad")
    assert empty_buffer.main_grad is None
