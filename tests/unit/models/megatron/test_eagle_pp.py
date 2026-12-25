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
from unittest.mock import patch

import pytest
import torch
from torch import nn


def _check_pipeline(rank: int, world_size: int) -> None:
    from megatron.core import parallel_state as ps
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer import TransformerConfig

    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.megatron.data import ProcessedMicrobatch
    from nemo_rl.models.megatron.draft.utils import iter_eagle_weights_for_refit
    from nemo_rl.models.megatron.train import (
        LossPostProcessor,
        megatron_forward_backward,
    )

    ps.initialize_model_parallel(pipeline_model_parallel_size=world_size)
    # PP4 has an idle tap source and uneven stage widths. Checkpoint order
    # deliberately differs from the order the layers execute.
    layout = [[1, 2], [3, 4, 5, 6]] if world_size == 2 else [[1, 2], [3], [4], [5, 6]]
    taps = (4, 0, 3)
    last = rank == world_size - 1

    class Stage(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = TransformerConfig(
                num_layers=6,
                hidden_size=8,
                num_attention_heads=2,
                pipeline_model_parallel_size=world_size,
                pipeline_dtype=torch.float32,
            )
            self.embedding = nn.Identity()
            self.increment = nn.Parameter(torch.ones((), device="cuda"))
            self.decoder = nn.Module()
            self.decoder.layers = nn.ModuleList()
            for number in layout[rank]:
                layer = nn.Identity()
                layer.config = self.config
                layer.layer_number = number
                self.decoder.layers.append(layer)

        def set_input_tensor(self, tensors):
            self.activation = tensors[0]

        def forward(self, input_ids, **kwargs):
            x = self.activation
            if rank == 0:
                x = self.embedding(input_ids.T.unsqueeze(-1).expand(-1, -1, 8).float())
            for layer in self.decoder.layers:
                x = layer(x + self.increment)
            return x.transpose(0, 1) if last else x

    class Draft(nn.Module):
        config = SimpleNamespace(
            eagle_aux_hidden_state_layer_ids=taps, sequence_parallel=False
        )

        def forward(self, hidden_states, input_embeds, **kwargs):
            assert not hidden_states.requires_grad and not input_embeds.requires_grad
            return torch.cat([hidden_states, input_embeds], dim=-1)

    class CheckLoss(LossPostProcessor):
        def __call__(self, data_dict, **kwargs):
            if last:
                x = data_dict["input_ids"].T.unsqueeze(-1).expand(-1, -1, 8).float()
                shifted = x.roll(-1, dims=0)
                shifted[[2, 7]] = 0
                expected = torch.cat([*(x + i + 1 for i in taps), shifted], dim=-1)
                torch.testing.assert_close(data_dict["student_logits"], expected)
            else:
                assert "student_logits" not in data_dict
            return lambda output: (output.sum(), {})

    policy = Stage()
    draft = Draft() if last else None
    cu = torch.tensor([0, 3, 8], dtype=torch.int32, device="cuda")
    params = PackedSeqParams(cu_seqlens_q=cu, cu_seqlens_q_padded=cu)

    def batches(count):
        for i in range(count):
            ids = torch.arange(8, device="cuda")[None, :] + 10 * i
            yield ProcessedMicrobatch(
                data_dict=BatchedDataDict({"input_ids": ids}),
                input_ids=ids,
                input_ids_cp_sharded=ids,
                attention_mask=None,
                position_ids=None,
                packed_seq_params=params,
                cu_seqlens_padded=cu,
                original_seq_length=8,
            )

    for count, forward_only in [(1, False), (6, False), (3, True)]:
        policy.zero_grad()
        megatron_forward_backward(
            model=policy,
            data_iterator=batches(count),
            num_microbatches=count,
            seq_length=8,
            mbs=1,
            post_processing_fn=CheckLoss(loss_fn=None, cfg={}),
            draft_model=draft,
            enable_hidden_capture=True,
            forward_only=forward_only,
        )
        if not forward_only:
            assert policy.increment.grad.item() == pytest.approx(64 * len(layout[rank]))

    weights = [("fc.weight", torch.ones(4, 8, device="cuda")), ("d2t", cu)]
    with patch(
        "nemo_rl.models.megatron.draft.utils.export_eagle_weights_to_hf",
        return_value=weights,
    ):
        received = list(
            iter_eagle_weights_for_refit(draft, ps.get_pipeline_model_parallel_group())
        )
        torch.testing.assert_close(dict(received), dict(weights))
    ps.destroy_model_parallel()


@pytest.mark.mcore
@pytest.mark.parametrize("pp_size", [2, 4])
def test_eagle_pipeline_schedule(distributed_test_runner, pp_size):
    distributed_test_runner(_check_pipeline, world_size=pp_size)
