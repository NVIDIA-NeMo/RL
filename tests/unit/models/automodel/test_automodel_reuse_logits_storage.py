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

"""policy.automodel_cfg.reuse_logits_storage through the AutoModel loss boundary."""

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import torch
import torch.distributed as dist
from torch import nn

try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

from nemo_rl.algorithms.loss.interfaces import LossInputType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import ProcessedInputs
from nemo_rl.models.automodel.train import LossPostProcessor

pytestmark = pytest.mark.automodel

HIDDEN, VOCAB, SEQ, PROMPT, CHUNK = 32, 128, 48, 8, 7
LAYER_IDS = [0, 1]
DSPARK_OPTIONS = {
    "loss_decay_gamma": 4.0,
    "ce_loss_alpha": 0.1,
    "l1_loss_alpha": 0.9,
    "confidence_loss_alpha": 0.0,
}


@pytest.fixture
def singleton_tp_mesh(tmp_path):
    """A size-1 tensor-parallel mesh over a one-rank gloo group, as each FSDP rank has at TP=1."""
    # Earlier tests in the same process may leave a default group (NCCL on GPU) alive.
    initialized_here = not dist.is_initialized()
    if initialized_here:
        dist.init_process_group(
            "gloo", init_method=f"file://{tmp_path / 'init'}", rank=0, world_size=1
        )
    group = dist.new_group(ranks=[0], backend="gloo")
    yield SimpleNamespace(size=lambda: 1, get_group=lambda: group)
    if initialized_here:
        dist.destroy_process_group()
    else:
        dist.destroy_process_group(group)


class WeightedTokenLoss:
    """A logprob loss with signed, nonuniform token weights, shaped like the GRPO actor loss."""

    input_type = LossInputType.LOGPROB

    def __call__(
        self, *, data: Any, next_token_logprobs: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        loss = (next_token_logprobs * data["weights"]).sum()
        return loss, {"loss": float(loss.detach())}


class LogitLoss:
    input_type = LossInputType.LOGIT

    def __call__(
        self, *, data: Any, logits: torch.Tensor, **kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        return logits.float().sum(), {"loss": 0.0}


class StandInPolicy(nn.Module):
    """Decoder layers the draft capture hooks, and an lm_head whose output is the (non-leaf) logits."""

    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList([nn.Linear(HIDDEN, HIDDEN) for _ in LAYER_IDS])
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.to(dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = torch.tanh(layer(hidden))
        return self.lm_head(hidden)


def _tiny_dflash_drafter() -> nn.Module:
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


def _storage(t: torch.Tensor) -> int:
    return t.untyped_storage().data_ptr()


def _run(
    tp_mesh: Any,
    reuse: Optional[bool],
    dtype: torch.dtype,
    *,
    with_draft: bool = False,
) -> SimpleNamespace:
    """One microbatch through the policy, LossPostProcessor (and the draft loss) and backward."""
    from nemo_rl.models.automodel.draft.runtime import DSparkRuntime, draft_capture_ctx

    torch.manual_seed(7)
    policy = StandInPolicy(dtype)
    runtime = None
    if with_draft:
        runtime = DSparkRuntime(
            draft_model=_tiny_dflash_drafter(),
            dspark_options=dict(DSPARK_OPTIONS),
            loss_weight=1.0,
            dp_group=None,
        )
        runtime.attach_capture(policy)
        runtime.begin_global_batch(1)
    g = torch.Generator().manual_seed(11)
    input_ids = torch.randint(0, VOCAB - 1, (1, SEQ), generator=g)
    token_mask = torch.zeros(1, SEQ)
    token_mask[:, PROMPT:] = 1.0
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "token_mask": token_mask,
            "sample_mask": torch.ones(1),
            "weights": torch.randn(1, SEQ - 1, generator=g),
        }
    )
    cfg: dict[str, Any] = {"logprob_chunk_size": CHUNK}
    if reuse is not None:
        cfg["automodel_cfg"] = {"reuse_logits_storage": reuse}
    processor = LossPostProcessor(
        loss_fn=WeightedTokenLoss(),
        cfg=cfg,
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
        draft_runtime=runtime,
        tp_mesh=tp_mesh,
    )
    grad_storages: list[int] = []
    with draft_capture_ctx(runtime) if runtime is not None else nullcontext():
        logits = policy(input_ids)
        if runtime is not None:
            runtime.stash_teacher_logits(logits, need_clone=False)
        loss, _ = processor(
            logits,
            data,
            None,
            torch.tensor(1),
            torch.tensor(SEQ - 1),
            cp_sharder=None,
        )
    logits_storage = _storage(logits)
    logits.register_hook(lambda grad: grad_storages.append(_storage(grad)))
    loss.backward()
    grads = {
        f"policy.{n}": p.grad.clone()
        for n, p in policy.named_parameters()
        if p.grad is not None
    }
    if runtime is not None:
        grads.update(
            {
                f"draft.{n}": p.grad.clone()
                for n, p in runtime.draft_model.named_parameters()
                if p.grad is not None
            }
        )
    return SimpleNamespace(
        loss=loss.detach(),
        grads=grads,
        logits_storage=logits_storage,
        grad_storages=grad_storages,
    )


def _assert_bitwise_equal(on: SimpleNamespace, off: SimpleNamespace) -> None:
    assert torch.equal(on.loss, off.loss)
    assert sorted(on.grads) == sorted(off.grads)
    for name in on.grads:
        assert torch.equal(on.grads[name], off.grads[name]), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_reuse_writes_the_logits_grad_into_the_logits_storage(singleton_tp_mesh, dtype):
    """With the key on the logits' grad is their own storage, and every gradient is unchanged."""
    on = _run(singleton_tp_mesh, True, dtype)
    off = _run(singleton_tp_mesh, False, dtype)
    unset = _run(singleton_tp_mesh, None, dtype)

    assert on.grad_storages == [on.logits_storage]
    assert off.grad_storages != [off.logits_storage]
    assert unset.grad_storages != [unset.logits_storage]
    assert any(name.startswith("policy.lm_head") for name in on.grads)
    _assert_bitwise_equal(on, off)


def test_draft_co_training_is_unchanged_by_reuse(singleton_tp_mesh):
    """The drafter's teacher aliases the policy logits, so it must not read them after the policy backward."""
    on = _run(singleton_tp_mesh, True, torch.bfloat16, with_draft=True)
    off = _run(singleton_tp_mesh, False, torch.bfloat16, with_draft=True)

    assert on.grad_storages == [on.logits_storage]
    assert any(name.startswith("draft.") for name in on.grads)
    _assert_bitwise_equal(on, off)


@pytest.mark.parametrize(
    "loss_fn,use_tp_mesh",
    [(LogitLoss(), True), (WeightedTokenLoss(), False)],
    ids=["logit-loss", "no-singleton-tp-mesh"],
)
def test_reuse_is_refused_off_the_chunked_logprob_path(
    singleton_tp_mesh, loss_fn, use_tp_mesh
):
    """A loss the chunked logprob kernel does not compute fails loudly instead of ignoring the key."""
    processor = LossPostProcessor(
        loss_fn=loss_fn,
        cfg={
            "logprob_chunk_size": CHUNK,
            "automodel_cfg": {"reuse_logits_storage": True},
        },
        cp_mesh=None,
        cp_size=1,
        dp_size=1,
        tp_mesh=singleton_tp_mesh if use_tp_mesh else None,
    )
    logits = torch.randn(1, 9, VOCAB, requires_grad=True) * 1.0
    data = BatchedDataDict(
        {
            "input_ids": torch.randint(0, VOCAB, (1, 9)),
            "weights": torch.randn(1, 8),
        }
    )
    with pytest.raises(ValueError, match="reuse_logits_storage"):
        processor(logits, data, None, torch.tensor(1), torch.tensor(8), cp_sharder=None)


class _CanonicalTokenLayout:
    """A context-parallel token layout that keeps every token in place."""

    def shard_token_tensor(
        self, tensor: torch.Tensor, *, seq_dim: int, fill: int
    ) -> torch.Tensor:
        return tensor

    def gather_token_tensor(
        self, tensor: torch.Tensor, *, seq_dim: int, trim: bool
    ) -> torch.Tensor:
        return tensor


def _reuse_processor(
    tp_mesh: Any, *, cp_size: int = 1, packing: bool = False
) -> LossPostProcessor:
    return LossPostProcessor(
        loss_fn=WeightedTokenLoss(),
        cfg={
            "logprob_chunk_size": CHUNK,
            "automodel_cfg": {"reuse_logits_storage": True},
        },
        cp_mesh=tp_mesh,
        cp_size=cp_size,
        dp_size=1,
        enable_seq_packing=packing,
        tp_mesh=tp_mesh,
    )


def test_reuse_is_refused_under_context_parallelism(singleton_tp_mesh):
    """The CP branch does not pass the flag on, so the key must fail rather than be ignored."""
    processor = _reuse_processor(singleton_tp_mesh, cp_size=2)
    logits = torch.randn(1, SEQ, VOCAB, requires_grad=True) * 1.0
    data = BatchedDataDict(
        {
            "input_ids": torch.randint(0, VOCAB, (1, SEQ)),
            "weights": torch.randn(1, SEQ - 1),
        }
    )
    with pytest.raises(ValueError, match="reuse_logits_storage"):
        loss, _ = processor(
            logits,
            data,
            None,
            torch.tensor(1),
            torch.tensor(SEQ - 1),
            cp_sharder=_CanonicalTokenLayout(),
        )
        loss.backward()


def test_reuse_is_refused_with_sequence_packing(singleton_tp_mesh):
    """Packed sequences are views of one logits tensor, so one grad write breaks the next backward."""
    processor = _reuse_processor(singleton_tp_mesh, packing=True)
    length = 6
    logits = torch.randn(1, 2 * length, VOCAB, requires_grad=True) * 1.0
    input_ids = torch.randint(0, VOCAB, (2, length))
    data = BatchedDataDict(
        {"input_ids": input_ids, "weights": torch.randn(2, length - 1)}
    )
    processed_inputs = ProcessedInputs(
        input_ids=input_ids.reshape(1, -1),
        seq_len=2 * length,
        flash_attn_kwargs=SimpleNamespace(
            cu_seqlens_q=torch.tensor([0, length, 2 * length], dtype=torch.int32)
        ),
    )
    with pytest.raises(ValueError, match="reuse_logits_storage"):
        loss, _ = processor(
            logits,
            data,
            processed_inputs,
            torch.tensor(2),
            torch.tensor(2 * (length - 1)),
            cp_sharder=None,
        )
        loss.backward()
