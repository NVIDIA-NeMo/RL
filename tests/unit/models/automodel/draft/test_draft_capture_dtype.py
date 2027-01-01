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
"""The block drafter receives captured target hiddens in its own dtype.

Non-HF MoE targets train without autocast, so a float32 capture reaches a bf16
drafter's ``fc`` unless ``DSparkRuntime.compute_loss`` casts it.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

pytestmark = pytest.mark.automodel

HIDDEN = 32
VOCAB = 128
SEQ_LEN = 32
PROMPT_LEN = 8
LAYER_IDS = [0, 1]
OPTIONS = {
    "loss_decay_gamma": 4.0,
    "ce_loss_alpha": 0.1,
    "l1_loss_alpha": 0.9,
    "confidence_loss_alpha": 0.0,
}


class _StandInPolicy(nn.Module):
    """A decoder stack whose ``.layers`` the hidden capture hooks, in one dtype."""

    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList([nn.Linear(HIDDEN, HIDDEN) for _ in LAYER_IDS])
        self.to(dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


def _tiny_bf16_drafter():
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    from nemo_rl.models.automodel.draft.draft_qwen3 import Qwen3DSparkModel

    config = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        vocab_size=VOCAB,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        attention_bias=False,
    )
    config._attn_implementation = "sdpa"
    config.block_size = 4
    config.sample_from_anchor = False
    config.mask_token_id = VOCAB - 1
    config.target_layer_ids = list(LAYER_IDS)
    config.num_anchors = 4
    config.markov_rank = 0
    config.enable_confidence_head = False
    return Qwen3DSparkModel(config).to(torch.bfloat16)


def _run_compute_loss(policy_dtype: torch.dtype) -> SimpleNamespace:
    """Run one microbatch through the capture and ``DSparkRuntime.compute_loss``.

    Records what ``capture.collect()`` returned and what reached the drafter's ``fc``.
    """
    from nemo_rl.models.automodel.draft.runtime import (
        DSparkRuntime,
        draft_capture_ctx,
    )

    torch.manual_seed(0)
    policy = _StandInPolicy(policy_dtype)
    draft = _tiny_bf16_drafter()
    runtime = DSparkRuntime(
        draft_model=draft,
        dspark_options=dict(OPTIONS),
        loss_weight=1.0,
        dp_group=None,
    )
    runtime.attach_capture(policy)

    collected = []
    collect = runtime.capture.collect

    def spy_collect():
        hidden = collect()
        collected.append(hidden)
        return hidden

    runtime.capture.collect = spy_collect
    fc_inputs = []
    handle = draft.fc.register_forward_pre_hook(
        lambda _module, args: fc_inputs.append(args[0].detach().clone())
    )

    input_ids = torch.randint(0, VOCAB - 1, (1, SEQ_LEN))
    token_mask = torch.zeros(1, SEQ_LEN)
    token_mask[:, PROMPT_LEN:] = 1.0
    teacher_logits = torch.randn(1, SEQ_LEN, VOCAB)
    runtime.begin_global_batch(1)
    try:
        with draft_capture_ctx(runtime):
            policy(input_ids)
            runtime.stash_teacher_logits(teacher_logits, need_clone=False)
            loss, metrics = runtime.compute_loss(
                {"input_ids": input_ids, "token_mask": token_mask}
            )
    finally:
        handle.remove()
    return SimpleNamespace(
        draft=draft,
        loss=loss,
        metrics=metrics,
        collected=collected,
        fc_inputs=fc_inputs,
    )


def test_float32_capture_reaches_bf16_drafter_as_bf16():
    """A float32 capture without autocast reaches the bf16 drafter's fc as bf16."""
    out = _run_compute_loss(torch.float32)

    assert [t.dtype for t in out.collected] == [torch.float32]
    assert out.draft.fc.weight.dtype == torch.bfloat16
    assert len(out.fc_inputs) == 1
    assert out.fc_inputs[0].dtype == torch.bfloat16
    assert torch.equal(out.fc_inputs[0], out.collected[0].to(torch.bfloat16))
    assert torch.isfinite(out.loss)

    out.loss.backward()
    grad = out.draft.fc.weight.grad
    assert grad is not None and grad.dtype == torch.bfloat16
    assert torch.isfinite(grad.float()).all()


def test_float32_capture_is_cast_before_cp_gather(monkeypatch):
    """Under context parallelism the cast happens before the gather, which then moves bf16."""
    from nemo_rl.distributed import model_utils
    from nemo_rl.models.automodel.draft.runtime import DSparkRuntime

    gathered = []

    def identity_gather(tensor, cp_group, seq_dim=1):
        gathered.append((tuple(tensor.shape), tensor.dtype))
        return tensor

    monkeypatch.setattr(model_utils, "allgather_cp_sharded_tensor", identity_gather)
    monkeypatch.setattr(DSparkRuntime, "_cp_size", property(lambda self: 2))
    out = _run_compute_loss(torch.float32)

    hidden_gathers = [
        dtype for shape, dtype in gathered if shape[-1] == len(LAYER_IDS) * HIDDEN
    ]
    assert hidden_gathers == [torch.bfloat16]
    assert [t.dtype for t in out.fc_inputs] == [torch.bfloat16]
    assert torch.isfinite(out.loss)


def test_bf16_capture_reaches_drafter_unchanged():
    """A bf16 capture reaches the drafter's fc bit for bit."""
    out = _run_compute_loss(torch.bfloat16)

    assert [t.dtype for t in out.collected] == [torch.bfloat16]
    assert len(out.fc_inputs) == 1
    assert torch.equal(out.fc_inputs[0], out.collected[0])
    assert torch.isfinite(out.loss)
