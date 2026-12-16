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

import pytest
import torch

from nemo_rl.algorithms.logits_sampling_utils import TrainingSamplingParams
from nemo_rl.distributed.model_utils import (
    from_parallel_hidden_states_to_logprobs,
    from_parallel_logits_to_logprobs,
)
from nemo_rl.models.megatron.train import apply_temperature_scaling

pytestmark = pytest.mark.mcore


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_fused_and_non_fused_logprobs_match(
    monkeypatch: pytest.MonkeyPatch, temperature: float
) -> None:
    """The fused and full-logits paths must compute the same token logprobs."""

    monkeypatch.setattr(
        torch.distributed,
        "get_world_size",
        lambda group=None: 1,
    )
    monkeypatch.setattr(
        torch.distributed,
        "get_rank",
        lambda group=None: 0,
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, **kwargs: None,
    )

    logits = torch.tensor(
        [
            [
                [0.2, 0.3, 1.0, -0.1],
                [2.0, 1.0, 0.5, -1.0],
                [0.1, 0.2, 0.3, 0.4],
            ]
        ],
        dtype=torch.float32,
    )
    input_ids = torch.tensor([[2, 3, 0]], dtype=torch.long)
    sampling_params = TrainingSamplingParams(
        top_p=1.0,
        temperature=temperature,
    )

    non_fused_logits = logits.clone()
    apply_temperature_scaling(non_fused_logits, sampling_params)
    non_fused_logprobs = from_parallel_logits_to_logprobs(
        vocab_parallel_logits=non_fused_logits,
        target=input_ids,
        vocab_start_index=0,
        vocab_end_index=4,
        tp_group=None,
        inference_only=True,
        chunk_size=256,
        sampling_params=sampling_params,
    )

    hidden_states = logits.transpose(0, 1).contiguous()  # [seq, batch, hidden]
    output_weight = torch.eye(4, dtype=torch.float32)
    fused_logprobs = from_parallel_hidden_states_to_logprobs(
        tensor_parallel_hidden_states=hidden_states,
        output_weight_layer=output_weight,
        runtime_gather_output=False,
        target=input_ids,
        vocab_start_index=0,
        vocab_end_index=4,
        tp_group=None,
        inference_only=True,
        chunk_size=256,
        temperature=temperature,
    )

    torch.testing.assert_close(
        fused_logprobs,
        non_fused_logprobs,
        atol=1e-5,
        rtol=1e-5,
        msg=f"temperature={temperature}: fused={fused_logprobs} "
        f"non_fused={non_fused_logprobs}",
    )


@pytest.mark.parametrize("chunk_size", [1, 256])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_fused_logprobs_gradients_match_autograd(
    monkeypatch: pytest.MonkeyPatch, temperature: float, chunk_size: int
) -> None:
    """The fused backward matches autograd through log_softmax(h @ W.T / T)."""
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, **kwargs: None)
    monkeypatch.setattr(
        torch.distributed,
        "reduce_scatter",
        lambda output, input_list, **kwargs: output.copy_(input_list[0]),
    )

    torch.manual_seed(0)
    hidden_states = torch.randn(3, 1, 5, requires_grad=True)  # [seq, batch, hidden]
    output_weight = torch.randn(4, 5, requires_grad=True)  # [vocab, hidden]
    input_ids = torch.tensor([[2, 3, 0]])

    fused_logprobs = from_parallel_hidden_states_to_logprobs(
        tensor_parallel_hidden_states=hidden_states,
        output_weight_layer=output_weight,
        runtime_gather_output=False,
        target=input_ids,
        vocab_start_index=0,
        vocab_end_index=4,
        tp_group=None,
        chunk_size=chunk_size,
        temperature=temperature,
    )
    fused_logprobs.sum().backward()

    ref_hidden_states = hidden_states.detach().clone().requires_grad_()
    ref_output_weight = output_weight.detach().clone().requires_grad_()
    ref_logits = ref_hidden_states.transpose(0, 1) @ ref_output_weight.T / temperature
    ref_logprobs = (
        torch.log_softmax(ref_logits[:, :-1], dim=-1)
        .gather(-1, input_ids[:, 1:].unsqueeze(-1))
        .squeeze(-1)
    )
    ref_logprobs.sum().backward()

    torch.testing.assert_close(fused_logprobs, ref_logprobs)
    torch.testing.assert_close(hidden_states.grad, ref_hidden_states.grad)
    torch.testing.assert_close(output_weight.grad, ref_output_weight.grad)
