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
"""Block-draft checkpoints that ship no embed_tokens/lm_head take the policy's values."""

import pytest

# Skip entire module if nemo_automodel is not available
try:
    import nemo_automodel  # noqa: F401
except ImportError:
    pytest.skip("nemo_automodel not available", allow_module_level=True)

import torch
from safetensors.torch import save_file
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from nemo_rl.models.automodel.draft import setup as draft_setup
from nemo_rl.models.automodel.draft.draft_qwen3 import Qwen3DSparkModel

pytestmark = pytest.mark.automodel

_VOCAB = 32
_HIDDEN = 16


def _draft_config() -> Qwen3Config:
    config = Qwen3Config(
        vocab_size=_VOCAB,
        hidden_size=_HIDDEN,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    config.architectures = ["DFlashDraftModel"]
    config.block_size = 4
    config.mask_token_id = _VOCAB - 1
    config.target_layer_ids = [0, 1]
    config.num_anchors = 2
    config.sample_from_anchor = False
    config.markov_rank = 0
    config.enable_confidence_head = False
    return config


def _write_checkpoint(directory, config: Qwen3Config, *, omit: tuple[str, ...]) -> str:
    """Save a draft checkpoint without the ``omit`` tensors; shipped values are 0.5."""
    state = {
        name: torch.full_like(tensor, 0.5)
        for name, tensor in Qwen3DSparkModel(config).state_dict().items()
        if name not in omit
    }
    save_file(state, str(directory / "model.safetensors"))
    config.save_pretrained(str(directory))
    return str(directory)


class _Policy(nn.Module):
    def __init__(self, vocab_size: int = _VOCAB):
        super().__init__()
        torch.manual_seed(0)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, _HIDDEN)
        self.model.layers = nn.ModuleList([nn.Identity()])
        self.lm_head = nn.Linear(_HIDDEN, vocab_size, bias=False)


def _load(path: str, config: Qwen3Config, policy: nn.Module) -> Qwen3DSparkModel:
    return draft_setup.load_dspark_draft_model(
        path,
        draft_hf_config=config,
        torch_dtype=torch.bfloat16,
        device="cpu",
        policy_model=policy,
    )


def test_checkpoint_without_embed_and_head_takes_the_policy_values(tmp_path):
    config = _draft_config()
    path = _write_checkpoint(
        tmp_path, config, omit=("embed_tokens.weight", "lm_head.weight")
    )
    policy = _Policy()
    draft = _load(path, config, policy)
    assert torch.equal(
        draft.embed_tokens.weight, policy.model.embed_tokens.weight.to(torch.bfloat16)
    )
    assert torch.equal(draft.lm_head.weight, policy.lm_head.weight.to(torch.bfloat16))
    # A value copy: the draft keeps its own storage and trains it independently.
    assert (
        draft.embed_tokens.weight.data_ptr()
        != policy.model.embed_tokens.weight.data_ptr()
    )
    assert draft.lm_head.weight.data_ptr() != policy.lm_head.weight.data_ptr()
    assert torch.all(draft.fc.weight == 0.5)


def test_checkpoint_embed_and_head_are_kept(tmp_path):
    config = _draft_config()
    path = _write_checkpoint(tmp_path, config, omit=())
    draft = _load(path, config, _Policy())
    assert torch.all(draft.embed_tokens.weight == 0.5)
    assert torch.all(draft.lm_head.weight == 0.5)


def test_only_the_missing_tensor_is_taken_from_the_policy(tmp_path):
    config = _draft_config()
    path = _write_checkpoint(tmp_path, config, omit=("embed_tokens.weight",))
    policy = _Policy()
    draft = _load(path, config, policy)
    assert torch.equal(
        draft.embed_tokens.weight, policy.model.embed_tokens.weight.to(torch.bfloat16)
    )
    assert torch.all(draft.lm_head.weight == 0.5)


def test_policy_vocab_mismatch_fails_loudly(tmp_path):
    config = _draft_config()
    path = _write_checkpoint(
        tmp_path, config, omit=("embed_tokens.weight", "lm_head.weight")
    )
    with pytest.raises(ValueError, match="embed_tokens.weight"):
        _load(path, config, _Policy(vocab_size=_VOCAB + 8))


def test_fsdp2_sharded_policy_weights_are_gathered(tmp_path):
    config = _draft_config()
    path = _write_checkpoint(
        tmp_path, config, omit=("embed_tokens.weight", "lm_head.weight")
    )
    policy = _Policy()
    embed = policy.model.embed_tokens.weight.detach().clone()
    head = policy.lm_head.weight.detach().clone()
    owns_group = not torch.distributed.is_initialized()
    if owns_group:
        torch.distributed.init_process_group(
            "gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1
        )
    try:
        # Real runs reach the loader with an FSDP2-sharded policy (DTensor weights).
        # A fresh gloo group keeps the CPU all-gather working even if an earlier
        # test left an NCCL default group alive.
        gloo = torch.distributed.new_group(backend="gloo")
        fully_shard(policy, mesh=DeviceMesh.from_group(gloo, "cpu"))
        assert isinstance(policy.lm_head.weight, DTensor)
        draft = _load(path, config, policy)
    finally:
        if owns_group:
            torch.distributed.destroy_process_group()
    assert torch.equal(draft.embed_tokens.weight, embed.to(torch.bfloat16))
    assert torch.equal(draft.lm_head.weight, head.to(torch.bfloat16))


@pytest.mark.parametrize("rank", [0, 1])
def test_copy_is_logged_on_rank_zero_only(tmp_path, monkeypatch, capsys, rank):
    config = _draft_config()
    path = _write_checkpoint(tmp_path, config, omit=("lm_head.weight",))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: rank)
    _load(path, config, _Policy())
    logged = "copied the policy's values" in capsys.readouterr().out
    assert logged == (rank == 0)
