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

    from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
    from nemo_rl.algorithms.loss.interfaces import get_objective_reduction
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

    dp_group = object()
    monkeypatch.setattr(parallel_state, "get_data_parallel_group", lambda: dp_group)
    monkeypatch.setattr(torch.distributed, "all_reduce", Mock())
    loss_fn = ClippedPGLossFn(ClippedPGLossConfig(normalization=normalization))

    class ReachedGradientFinalization(Exception):
        pass

    def finalize_model_grads(*_args: Any) -> None:
        # Stop at the optimizer boundary before any real Megatron collectives.
        raise ReachedGradientFinalization

    for variant in sorted(variants):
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
            if normalization == "group_token_mean" and variant in dsa_variants
            else policy_divisor
        )
        torch.testing.assert_close(
            indexer.main_grad,
            torch.full_like(indexer.main_grad, 1 / divisor),
            msg=f"Unexpected indexer gradient scale for {variant}",
        )
