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
"""Pin the GDPO worker to the NeMo RL interfaces it overrides and calls.

The other unit tests stub these seams out, so a signature change upstream
would pass them and only fail inside a GPU training step. These tests check
the GDPO code against the *real* upstream signatures on CPU instead.
"""

import inspect
import types

import pytest
import torch
from gdpo import MaskedDiffusionConfig, train_gdpo
from gdpo.worker import AutomodelGDPOPolicyWorker

from nemo_rl.algorithms.loss.loss_functions import (
    ClippedPGLossConfig,
    ClippedPGLossFn,
)
from nemo_rl.models.automodel.train import LossPostProcessor
from nemo_rl.models.policy.workers.automodel_policy_worker import (
    AutomodelPolicyWorkerImpl,
)

_WORKER_CLS = AutomodelGDPOPolicyWorker.__ray_metadata__.modified_class


@pytest.mark.parametrize(
    "hook",
    [
        "_forward_backward",
        "_logprobs_for_microbatch",
        "_make_logprobs_post_processor",
    ],
)
def test_worker_overrides_keep_the_base_signature(hook):
    base = inspect.signature(getattr(AutomodelPolicyWorkerImpl, hook))
    override = inspect.signature(getattr(_WORKER_CLS, hook))
    assert [(p.name, p.kind) for p in override.parameters.values()] == [
        (p.name, p.kind) for p in base.parameters.values()
    ]


def test_forward_backward_scores_each_microbatch_with_the_elbo(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        "gdpo.worker.gdpo_forward_backward", lambda **kwargs: captured.update(kwargs)
    )
    worker = types.SimpleNamespace(
        dp_size=2,
        cp_size=1,
        _make_logprobs_post_processor=lambda: "post_processor",
        _gdpo_elbo_logprobs=lambda mb, **kwargs: (mb, kwargs),
    )

    _WORKER_CLS._forward_backward(
        worker,
        iter([]),
        "loss",
        forward_only=False,
        global_valid_seqs=torch.tensor(2),
        global_valid_toks=torch.tensor(6),
        sequence_dim=1,
        num_global_batches=1,
        num_valid_microbatches=1,
        on_microbatch_start=None,
    )

    # The real training loop must accept every argument the worker passes.
    inspect.signature(train_gdpo.gdpo_forward_backward).bind(**captured)
    assert captured["dp_size"] == 2
    assert captured["elbo_scorer"]("mb") == (
        "mb",
        {"post_processing_fn": "post_processor", "sequence_dim": 1},
    )


def test_post_processors_score_tokens_in_place():
    worker = object.__new__(_WORKER_CLS)
    worker.cfg = {}
    worker.cp_mesh = worker.tp_mesh = worker.sampling_params = None
    worker.cp_size = worker.dp_size = 1
    worker.enable_seq_packing = False
    worker.diffusion_cfg = MaskedDiffusionConfig(enabled=True)

    assert worker._make_logprobs_post_processor().shift_labels is False

    loss_post_processor = worker._make_loss_post_processor(
        ClippedPGLossFn(ClippedPGLossConfig()), draft_runtime=None
    )
    loss_input, _ = loss_post_processor.prepare_fn(torch.zeros(1, 3), {}, None)
    assert loss_input["shift_labels"] is False


def test_training_loop_calls_the_loss_with_its_current_signature():
    loss_signature = inspect.signature(LossPostProcessor.__call__)
    calls = []

    def loss_fn(*args, **kwargs):
        # Raises TypeError for a missing required or unexpected argument.
        loss_signature.bind(None, *args, **kwargs)
        calls.append(kwargs)
        return kwargs["logits"].sum(), {"loss": 1.0}

    loss_fn.cp_gradient_fanout = 1

    weight = torch.ones(2, 3, requires_grad=True)
    microbatch = types.SimpleNamespace(processed_inputs=object(), data_dict={})

    results = train_gdpo.gdpo_forward_backward(
        data_iterator=iter([microbatch]),
        post_processing_fn=loss_fn,
        elbo_scorer=lambda mb: weight * 2.0,
        forward_only=False,
        global_valid_seqs=torch.tensor(2),
        global_valid_toks=torch.tensor(6),
        sequence_dim=1,
        dp_size=4,
        cp_size=1,
        num_global_batches=2,
        num_valid_microbatches=1,
        on_microbatch_start=None,
    )

    assert len(calls) == 1 and len(results) == 1
    assert results[0][1]["loss"] == 0.5
    # FSDP averages gradients over the DP ranks, so the loss is scaled by dp_size.
    assert torch.equal(weight.grad, torch.full((2, 3), 8.0))
