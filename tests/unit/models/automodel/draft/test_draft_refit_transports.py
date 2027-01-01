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
"""Draft weights ride every supported refit transport with preserved dtypes."""

import pytest
import torch
from torch import nn

# Skip entire module if nemo_automodel is not available
try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

import nemo_rl.models.policy.workers.automodel_policy_worker as worker_mod
from nemo_rl.models.policy import DFlashDraftConfig
from nemo_rl.models.policy.workers.automodel_policy_worker import (
    AutomodelPolicyWorkerImpl,
)

pytestmark = pytest.mark.automodel


class _TinyDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.register_buffer("d2t", torch.arange(8, dtype=torch.int64))
        self.register_buffer("t2d", torch.zeros(16, dtype=torch.bool))


def _make_worker(with_draft: bool = True) -> AutomodelPolicyWorkerImpl:
    worker = AutomodelPolicyWorkerImpl.__new__(AutomodelPolicyWorkerImpl)
    worker.model = nn.Linear(4, 4, bias=False)
    worker.pipeline = None
    worker._weight_exporter = None
    worker.draft_model = _TinyDraft() if with_draft else None
    worker.cfg = {}
    worker.dtype = torch.bfloat16
    worker.cpu_offload = False
    worker.lora_enabled = False
    worker.rank = 0
    worker.zmq_socket = object()
    worker.maybe_init_zmq = lambda: None
    worker.model_update_group = object()
    return worker


def _collect(params_generator):
    return {name: tensor for name, tensor in params_generator}


def _assert_draft_stream(params: dict[str, torch.Tensor]):
    assert "weight" in params  # policy weight
    assert params["weight"].dtype == torch.bfloat16
    assert "draft.proj.weight" in params
    assert params["draft.proj.weight"].dtype == torch.bfloat16
    # Integer/bool buffers must keep their dtype: token ids and vocab masks
    # are not representable in bf16.
    assert params["draft.d2t"].dtype == torch.int64
    assert params["draft.t2d"].dtype == torch.bool


def test_refit_params_generator_appends_typed_draft_keys():
    worker = _make_worker()
    params = _collect(
        worker_mod.automodel_params_generator(
            worker.model, worker.dtype, draft_model=worker.draft_model
        )
    )
    _assert_draft_stream(params)


def test_refit_params_generator_without_draft_has_no_draft_keys():
    worker = _make_worker(with_draft=False)
    params = _collect(
        worker_mod.automodel_params_generator(
            worker.model, worker.dtype, draft_model=worker.draft_model
        )
    )
    assert not any(name.startswith("draft.") for name in params)


def test_ipc_zmq_transport_carries_draft_stream(monkeypatch):
    captured = {}

    def fake_impl(*, params_generator, **kwargs):
        captured.update(_collect(params_generator))

    monkeypatch.setattr(
        "nemo_rl.models.policy.utils.stream_weights_via_ipc_zmq_impl", fake_impl
    )
    _make_worker().stream_weights_via_ipc_zmq()
    _assert_draft_stream(captured)


def test_collective_transport_carries_draft_stream(monkeypatch):
    captured = {}

    def fake_producer(*, iterator, **kwargs):
        captured.update(_collect(iterator))

    monkeypatch.setattr(worker_mod, "packed_broadcast_producer", fake_producer)
    _make_worker().broadcast_weights_for_collective()
    _assert_draft_stream(captured)


def test_checkpoint_engine_params_carry_draft_stream():
    params = _collect(_make_worker()._checkpoint_engine_params())
    _assert_draft_stream(params)


def test_prepare_refit_info_advertises_typed_draft_entries():
    manifest = _make_worker().prepare_refit_info()
    assert manifest["weight"] == (torch.Size([4, 4]), torch.bfloat16)
    assert manifest["draft.proj.weight"] == (torch.Size([4, 4]), torch.bfloat16)
    assert manifest["draft.d2t"] == (torch.Size([8]), torch.int64)
    assert manifest["draft.t2d"] == (torch.Size([16]), torch.bool)


class _BlockDraft(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, 4)
        self.fc = nn.Linear(4, 4, bias=False)
        self.lm_head = nn.Linear(4, 8, bias=False)


@pytest.mark.parametrize("share", [False, True])
def test_shared_embed_and_head_leave_the_refit_stream_and_manifest(share):
    worker = _make_worker()
    worker.draft_model = _BlockDraft()
    worker.cfg = {
        "draft": DFlashDraftConfig(
            enabled=True,
            model_name="draft",
            train_embed_and_head=not share,
            share_embed_and_head_with_policy=share,
        )
    }
    streamed = _collect(worker._iter_refit_params(include_draft=True))
    manifest = worker.prepare_refit_info()

    shared = {"draft.embed_tokens.weight", "draft.lm_head.weight"}
    assert "draft.fc.weight" in streamed
    assert shared.isdisjoint(streamed) is share
    assert {k for k in manifest if k.startswith("draft.")} == {
        k for k in streamed if k.startswith("draft.")
    }
