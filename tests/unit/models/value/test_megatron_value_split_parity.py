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

"""GPU parity for value split training versus the existing whole-batch API."""

from pathlib import Path

import pytest
import ray
import torch

pytest.importorskip("megatron.bridge")

from nemo_rl.algorithms.loss.loss_functions import MseValueLossConfig, MseValueLossFn
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.value.lm_value import Value
from nemo_rl.models.value.tq_value import _aggregate_train_results
from tests.unit.models.value.test_megatron_value_worker import (
    _apply_config_updates,
    _create_value_test_config,
)

pytestmark = [pytest.mark.mcore, pytest.mark.hf_gated]


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "num_gpus,tp,pp,cp,updates,interleave_inference",
    [
        pytest.param(1, 1, 1, 1, {}, False, id="single_gpu"),
        pytest.param(1, 1, 1, 1, {}, True, id="single_gpu_interleaved_inference"),
        pytest.param(2, 1, 1, 1, {}, True, id="dp2_interleaved_inference"),
        (2, 1, 1, 1, {}, False),
        (2, 2, 1, 1, {"sequence_parallel": True}, False),
        (2, 1, 2, 1, {"sequence_packing": True}, False),
        (
            2,
            1,
            1,
            2,
            {
                "sequence_packing": True,
                "context_parallel_size": 2,
                "precision": "bfloat16",
            },
            False,
        ),
        (2, 1, 1, 1, {"dynamic_batching": True}, False),
    ],
)
def test_value_split_parity(
    tiny_qwen2_model_path,
    tmp_path,
    num_gpus,
    tp,
    pp,
    cp,
    updates,
    interleave_inference: bool,
) -> None:
    cluster = RayVirtualCluster(
        name="value-split-parity",
        bundle_ct_per_node_list=[num_gpus],
        use_gpus=True,
        num_gpus_per_node=num_gpus,
        max_colocated_worker_groups=1,
    )
    model = None
    try:
        config = _create_value_test_config(tiny_qwen2_model_path, tp=tp, pp=pp, cp=cp)
        _apply_config_updates(config, updates)
        config["dedicated"] = interleave_inference
        tokenizer = get_tokenizer(config["tokenizer"])
        model = Value(cluster=cluster, config=config, tokenizer=tokenizer, seed=42)
        torch.manual_seed(42)
        data = BatchedDataDict(
            {
                "input_ids": torch.randint(0, 151000, (8, 64)),
                "input_lengths": torch.full((8,), 64, dtype=torch.int32),
                "attention_mask": torch.ones(8, 64),
                "token_mask": torch.ones(8, 64),
                "sample_mask": torch.tensor([1.0, 1, 0, 1, 1, 1, 1, 1]),
                "returns": torch.randn(8, 64) * 0.1,
                "values": torch.zeros(8, 64),
            }
        )
        data["token_mask"][:, :8] = 0
        data["token_mask"][0, -8:] = 0
        loss_fn = MseValueLossFn(MseValueLossConfig(cliprange=0.5))
        # Aborting a partial update must leave predictions unchanged, and the
        # following whole-batch / split steps must still be trainable.
        model.prepare_for_inference()
        before_abort = model.get_values(data)["values"].cpu()
        model.finish_inference()
        model.prepare_for_training()
        wg = model.worker_group
        ray.get(
            wg.run_all_workers_single_data(
                "begin_train_step_presharded", loss_fn=loss_fn, gbs=8, mbs=2
            )
        )
        # The plain layout additionally exercises abort after backward.
        abort_data = BatchedDataDict({key: tensor[:4] for key, tensor in data.items()})
        if not updates:
            shards = abort_data.shard_by_batch_size(
                model.sharding_annotations.get_axis_size("data_parallel")
            )
            axes = ["tensor_parallel", "pipeline_parallel", "context_parallel"]
            wg.get_all_worker_results(
                wg.run_all_workers_sharded_data(
                    "train_microbatch",
                    data=shards,
                    in_sharded_axes=["data_parallel"],
                    replicate_on_axes=axes,
                    output_is_replicated=axes,
                )
            )
        ray.get(wg.run_all_workers_single_data("abort_train_step_presharded"))
        ray.get(wg.run_all_workers_single_data("abort_train_step_presharded"))
        model.finish_training()
        model.prepare_for_inference()
        torch.testing.assert_close(
            model.get_values(data)["values"].cpu(), before_abort, rtol=0, atol=0
        )
        model.finish_inference()
        weights = str(tmp_path / "initial" / "weights")
        model.prepare_for_training()
        model.save_checkpoint(weights_path=weights, is_final_checkpoint=False)
        reference = [model.train(data, loss_fn) for _ in range(2)]
        model.finish_training()
        model.prepare_for_inference()
        expected_values = model.get_values(data)["values"].cpu()
        model.finish_inference()
        model.shutdown()
        model = None
        model = Value(
            cluster=cluster,
            config=config,
            tokenizer=tokenizer,
            seed=42,
            weights_path=Path(weights),
            name_prefix="value_split",
        )
        model.prepare_for_training()
        wg = model.worker_group
        replicas = ["tensor_parallel", "pipeline_parallel", "context_parallel"]
        for expected in reference:
            if interleave_inference:
                model.prepare_for_inference()
                before_step_values = model.get_values(data)["values"].cpu().clone()
                model.finish_inference()
                model.prepare_for_training()
            ray.get(
                wg.run_all_workers_single_data(
                    "begin_train_step_presharded", loss_fn=loss_fn, gbs=8, mbs=2
                )
            )
            for offset in (0, 4):
                chunk = BatchedDataDict(
                    {key: tensor[offset : offset + 4] for key, tensor in data.items()}
                )
                kwargs = {}
                if model.use_sequence_packing:
                    model.sequence_packing_args["max_tokens_per_microbatch"] = config[
                        "sequence_packing"
                    ]["train_mb_tokens"]
                    kwargs["sequence_packing_args"] = model.sequence_packing_args
                elif model.use_dynamic_batches:
                    model.dynamic_batching_args["max_tokens_per_microbatch"] = config[
                        "dynamic_batching"
                    ]["train_mb_tokens"]
                    kwargs["dynamic_batching_args"] = model.dynamic_batching_args
                shards = chunk.shard_by_batch_size(
                    model.sharding_annotations.get_axis_size("data_parallel"), **kwargs
                )
                if kwargs:
                    shards, _ = shards
                wg.get_all_worker_results(
                    wg.run_all_workers_sharded_data(
                        "train_microbatch",
                        data=shards,
                        in_sharded_axes=["data_parallel"],
                        replicate_on_axes=replicas,
                        output_is_replicated=replicas,
                    )
                )
                if interleave_inference and offset == 0:
                    model.prepare_for_inference(preserve_train_step=True)
                    torch.testing.assert_close(
                        model.get_values(data)["values"].cpu(),
                        before_step_values,
                        rtol=0,
                        atol=0,
                    )
                    model.finish_inference(preserve_train_step=True)
            results = ray.get(
                wg.run_all_workers_single_data("finish_train_step_presharded")
            )
            actual = _aggregate_train_results(
                [r for r in results if r["is_replica_leader"]]
            )
            torch.testing.assert_close(
                actual["loss"], expected["loss"], rtol=2e-3, atol=2e-4
            )
            torch.testing.assert_close(
                actual["grad_norm"], expected["grad_norm"], rtol=2e-3, atol=2e-4
            )
        model.finish_training()
        model.prepare_for_inference()
        actual_values = model.get_values(data)["values"].cpu()
        torch.testing.assert_close(
            actual_values,
            expected_values,
            rtol=2e-3,
            atol=1e-2 if config["precision"] == "bfloat16" else 2e-4,
        )
    finally:
        if model is not None:
            model.shutdown()
        cluster.shutdown()
