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
"""LogitsAtIndicesPostProcessor on a vocab-sharded DTensor with real collectives."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

pytest.importorskip("nemo_automodel")


def _run(rank: int, world_size: int, init_file: str, enable_seq_packing: bool) -> None:
    """Compare one rank's result with the unsharded reference on a Gloo group."""
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.automodel.train import LogitsAtIndicesPostProcessor
    from nemo_rl.models.policy.interfaces import LOGIT_INDICES_KEY

    torch.distributed.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
        torch.manual_seed(0)  # same tensors on every rank
        vocab_size, k = 16, 3
        if enable_seq_packing:
            lengths = [3, 5]
            seq_len = max(lengths)
            # Two sequences packed into one row, followed by 2 padding positions.
            full = torch.randn(1, sum(lengths) + 2, vocab_size) * 4
            processed_inputs = SimpleNamespace(
                flash_attn_kwargs=SimpleNamespace(cu_seqlens_q=torch.tensor([0, 3, 8]))
            )
        else:
            lengths = [5, 5]
            seq_len = 5
            full = torch.randn(2, seq_len, vocab_size) * 4
            processed_inputs = None
        indices = torch.randint(0, vocab_size, (len(lengths), seq_len, k))
        logits = distribute_tensor(full, mesh, [Shard(-1)])
        data = BatchedDataDict(
            {LOGIT_INDICES_KEY: indices, "input_lengths": torch.tensor(lengths)}
        )

        result = LogitsAtIndicesPostProcessor(
            tp_mesh=mesh["tp"],
            enable_seq_packing=enable_seq_packing,
            return_logsumexp=True,
        )(logits, data, processed_inputs, cp_sharder=None)

        if enable_seq_packing:
            for i, (start, length) in enumerate(zip([0, 3], lengths)):
                row = full[0, start : start + length]
                torch.testing.assert_close(
                    result.logits[i, :length],
                    torch.gather(row, -1, indices[i, :length]),
                )
                torch.testing.assert_close(
                    result.logsumexp[i, :length], torch.logsumexp(row, dim=-1)
                )
                assert not result.logits[i, length:].any()
        else:
            torch.testing.assert_close(result.logits, torch.gather(full, -1, indices))
            torch.testing.assert_close(result.logsumexp, torch.logsumexp(full, dim=-1))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.automodel
@pytest.mark.parametrize("enable_seq_packing", [False, True])
def test_logits_at_indices_on_a_tp2_vocab_sharded_dtensor(tmp_path, enable_seq_packing):
    mp.spawn(
        _run,
        args=(2, str(tmp_path / "init"), enable_seq_packing),
        nprocs=2,
        join=True,
    )
