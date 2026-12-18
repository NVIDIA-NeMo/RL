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
"""End-to-end tests for `MegatronValueWorker` via the `Value` wrapper.

These tests exercise the public `Value` API (init / get_values / train /
checkpoint save+load) using a tiny Qwen2 model on a small Ray cluster.
They cover the PPO-specific value-worker behavior:

  * value head (the model's ``output_layer``, a hidden->1 ``LinearForLastLayer``)
    integration with the Megatron backbone
  * `get_values` forward pass (output shape + finite values), incl. TP / SP /
    dynamic batching
  * `train` step with `MseValueLossFn` (loss is finite + non-negative)
  * Sequence-parallel equivalence (SP must not change values)
  * Checkpoint save+load round-trip preserves the trained value head

Modeled after `tests/unit/models/policy/test_megatron_worker.py`.
"""

import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock, patch

import pytest
import ray
import torch

from nemo_rl.algorithms.loss.loss_functions import (
    MseValueLossConfig,
    MseValueLossFn,
)
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.data_plane.schema import ROUTER_EXCLUDED_ROWS
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.value.config import ValueConfig
from nemo_rl.models.value.lm_value import Value
from nemo_rl.utils.checkpoint import CheckpointManager

pytestmark = pytest.mark.mcore


def test_value_media_mask_only_for_explicit_model_forward() -> None:
    """Qwen2.5-style forwards must not receive the rollout media mask."""
    from nemo_rl.models.megatron.common import model_media_placeholder_token_id

    class _WithMask(torch.nn.Module):
        image_token_index = 42

        def forward(self, input_ids, media_token_validity_mask=None):
            del media_token_validity_mask
            return input_ids

    class _WithoutMask(torch.nn.Module):
        image_token_index = 42

        def forward(self, input_ids):
            return input_ids

    assert model_media_placeholder_token_id(_WithMask()) == 42
    assert model_media_placeholder_token_id(_WithoutMask()) is None


def test_value_head_hook_replaces_nested_vlm_language_head() -> None:
    """VLM critics must replace the head used by the nested language model."""
    from megatron.bridge.training.utils.train_utils import LinearForLastLayer

    from nemo_rl.models.value.workers.megatron_value_worker import (
        make_value_head_hook,
    )

    class _VLMChunk:
        post_process = True
        pg_collection = None

        def __init__(self) -> None:
            self.language_model = SimpleNamespace(
                output_layer=torch.nn.Linear(4, 16, bias=False)
            )

        def sharded_state_dict(
            self, prefix: str = "", sharded_offsets=(), metadata=None
        ):
            del sharded_offsets, metadata
            return {
                f"{prefix}language_model.output_layer.weight": (
                    self.language_model.output_layer.weight
                ),
                f"{prefix}language_model.decoder.weight": torch.ones(1),
            }

    non_post_process_chunk = SimpleNamespace(post_process=False)
    chunk = _VLMChunk()
    result = make_value_head_hook(hidden_size=4, sequence_parallel=False)(
        [non_post_process_chunk, chunk]
    )

    assert result == [non_post_process_chunk, chunk]
    assert isinstance(chunk.language_model.output_layer, LinearForLastLayer)
    assert chunk.language_model.output_layer.out_features == 1
    assert not hasattr(chunk, "output_layer")

    assert "language_model.output_layer.weight" in chunk.sharded_state_dict()
    with chunk.hide_loss_modules():
        state = chunk.sharded_state_dict()
    assert "language_model.output_layer.weight" not in state
    assert "language_model.decoder.weight" in state


def test_value_head_parent_supports_gpt_and_rejects_unknown_layouts() -> None:
    """The scalar head helper must handle GPT chunks and fail closed otherwise."""
    from nemo_rl.models.value.workers.megatron_value_worker import (
        _value_head_parent,
    )

    output_layer = torch.nn.Linear(4, 8, bias=False)
    gpt_chunk = SimpleNamespace(output_layer=output_layer)

    parent, path = _value_head_parent(gpt_chunk)

    assert parent is gpt_chunk
    assert path == "output_layer"
    with pytest.raises(AttributeError, match="no supported output layer"):
        _value_head_parent(SimpleNamespace())


def test_get_values_suspends_activation_offload() -> None:
    """Value inference must preserve the activation-offload training warmup."""
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        PipelineOffloadManager,
    )

    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    class OffloadManager:
        def __init__(self) -> None:
            self.do_offload = True

        def disable_offload(self) -> None:
            self.do_offload = False

        def enable_offload(self) -> None:
            self.do_offload = True

    manager = OffloadManager()
    model_config = SimpleNamespace(fine_grained_activation_offloading=True)
    model = SimpleNamespace(config=model_config, eval=lambda: None)
    worker = SimpleNamespace(
        _train_step_state=None,
        cfg={"train_micro_batch_size": 1},
        model=model,
        _policy_like_cfg={},
        mcore_state=SimpleNamespace(straggler_timer=None),
        defer_fp32_logits=False,
        media_placeholder_token_id=None,
        model_slices_context_parallel_inputs=False,
    )
    observed_states: list[tuple[bool, bool]] = []

    def run_forward_only(**kwargs: Any) -> list[dict[str, torch.Tensor]]:
        assert kwargs["forward_only"] is True
        observed_states.append(
            (model_config.fine_grained_activation_offloading, manager.do_offload)
        )
        return [{"values": torch.tensor([[1.0]])}]

    with (
        patch.object(PipelineOffloadManager, "OFFLOAD_MGR", manager),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.get_microbatch_iterator",
            return_value=(iter([]), 1, 1, 1, 1),
        ),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.get_forward_backward_func",
            return_value=run_forward_only,
        ),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.get_pipeline_model_parallel_group",
            return_value=None,
        ),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.is_pipeline_last_stage",
            return_value=True,
        ),
        patch("nemo_rl.models.value.workers.megatron_value_worker.broadcast_tensor"),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.cuda.nvtx.range_push"),
        patch("torch.cuda.nvtx.range_pop"),
    ):
        result = MegatronValueWorkerImpl.get_values(worker, BatchedDataDict({}))

    torch.testing.assert_close(result["values"], torch.tensor([[1.0]]))
    assert observed_states == [(False, False)]
    assert model_config.fine_grained_activation_offloading is True
    assert manager.do_offload is True


def test_get_values_passes_multimodal_batch_to_model_forward(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Value inference must not silently become image-blind."""
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    batch = BatchedDataDict(
        {
            "input_ids": torch.tensor([[1, 2]]),
            "pixel_values": torch.ones(1, 4),
            "image_grid_thw": torch.tensor([[1, 1, 1]]),
            "media_token_validity_mask": torch.tensor([[True, False]]),
        }
    )
    processed = SimpleNamespace(
        data_dict=batch,
        input_ids_cp_sharded=torch.tensor([[1, 2]]),
        attention_mask=None,
        position_ids=None,
        packed_seq_params=None,
        cu_seqlens_padded=None,
        media_token_validity_mask=batch["media_token_validity_mask"],
    )
    model = SimpleNamespace(
        config=SimpleNamespace(fine_grained_activation_offloading=False),
        eval=lambda: None,
    )
    worker = SimpleNamespace(
        _train_step_state=None,
        cfg={"train_micro_batch_size": 1},
        model=model,
        _policy_like_cfg={},
        mcore_state=SimpleNamespace(straggler_timer=None),
        defer_fp32_logits=False,
        # Exercise the explicit-mask critic path. The None case intentionally
        # removes it, as covered by the multimodal-utils mask tests.
        media_placeholder_token_id=1,
        model_slices_context_parallel_inputs=True,
    )

    def run_forward_only(**kwargs: Any) -> list[dict[str, torch.Tensor]]:
        output, collect = kwargs["forward_step_func"](iter([processed]), model)
        _, collected = collect(output)
        return [collected]

    with (
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.get_microbatch_iterator",
            return_value=(iter([]), 1, 1, 2, 2),
        ) as get_microbatch_iterator,
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.get_forward_backward_func",
            return_value=run_forward_only,
        ),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.model_forward",
            return_value=torch.ones(1, 2, 1),
        ) as model_forward,
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.get_pipeline_model_parallel_group",
            return_value=None,
        ),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.is_pipeline_last_stage",
            return_value=True,
        ),
        patch("nemo_rl.models.value.workers.megatron_value_worker.broadcast_tensor"),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.cuda.nvtx.range_push"),
        patch("torch.cuda.nvtx.range_pop"),
    ):
        result = MegatronValueWorkerImpl.get_values(worker, batch)

    assert model_forward.call_args.kwargs["data_dict"] is batch
    assert "pixel_values" in model_forward.call_args.kwargs["data_dict"]
    assert (
        model_forward.call_args.kwargs["media_token_validity_mask"]
        is batch["media_token_validity_mask"]
    )
    assert (
        model_forward.call_args.kwargs["model_slices_context_parallel_inputs"] is True
    )
    assert (
        get_microbatch_iterator.call_args.kwargs["model_slices_context_parallel_inputs"]
        is True
    )
    torch.testing.assert_close(result["values"], torch.tensor([[0.0, 1.0]]))
    assert (
        "MegatronValueWorker multimodal input fields: image_grid_thw,pixel_values"
        in capsys.readouterr().out
    )


def _create_value_test_config(
    model_name: str,
    tp: int = 1,
    pp: int = 1,
    cp: int = 1,
    precision: str = "float32",
    converter_type: str = "Qwen2ForCausalLM",
) -> ValueConfig:
    """Build a minimal valid `ValueConfig` for tests."""
    return {
        "model_name": model_name,
        "tokenizer": {"name": model_name},
        "train_global_batch_size": 8,
        "train_micro_batch_size": 2,
        "logprob_batch_size": 2,
        "precision": precision,
        "reward_model_cfg": {
            "enabled": False,
            "reward_model_type": "regression",
        },
        "automodel_cfg": {"enabled": False},
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": False},
        "megatron_cfg": {
            "enabled": True,
            "empty_unused_memory_level": 0,
            "activation_checkpointing": False,
            "converter_type": converter_type,
            "tensor_model_parallel_size": tp,
            "expert_tensor_parallel_size": 1,
            "expert_model_parallel_size": 1,
            "pipeline_model_parallel_size": pp,
            "num_layers_in_first_pipeline_stage": None,
            "num_layers_in_last_pipeline_stage": None,
            "context_parallel_size": cp,
            "pipeline_dtype": precision,
            "sequence_parallel": False,
            "freeze_moe_router": True,
            "moe_router_dtype": "fp64",
            "moe_router_load_balancing_type": "none",
            "moe_router_bias_update_rate": 0.0,
            "moe_permute_fusion": False,
            "apply_rope_fusion": True,
            "bias_activation_fusion": True,
            "moe_per_layer_logging": False,
            "moe_enable_deepep": False,
            "moe_token_dispatcher_type": "alltoall",
            "moe_shared_expert_overlap": False,
            "defer_fp32_logits": None,
            "gradient_accumulation_fusion": False,
            "use_fused_weighted_squared_relu": False,
            "train_iters": 100,
            "optimizer": {
                "optimizer": "adam",
                "lr": 5.0e-6,
                "min_lr": 5.0e-7,
                "weight_decay": 0.01,
                "bf16": precision == "bfloat16",
                "fp16": precision == "float16",
                "params_dtype": "float32",
                "adam_beta1": 0.9,
                "adam_beta2": 0.999,
                "adam_eps": 1e-8,
                "use_distributed_optimizer": True,
                "use_precision_aware_optimizer": True,
                "clip_grad": 1.0,
                "optimizer_cpu_offload": False,
                "optimizer_offload_fraction": 0.0,
                "overlap_cpu_optimizer_d2h_h2d": False,
            },
            "scheduler": {
                "start_weight_decay": 0.01,
                "end_weight_decay": 0.01,
                "weight_decay_incr_style": "constant",
                "lr_decay_style": "constant",
                "lr_decay_iters": None,
                "lr_warmup_iters": 0,
                "lr_warmup_init": 5.0e-7,
            },
            "distributed_data_parallel_config": {
                "grad_reduce_in_fp32": False,
                "overlap_grad_reduce": True,
                "overlap_param_gather": False,
                "data_parallel_sharding_strategy": "optim_grads_params",
            },
            "fp8_cfg": {
                "enabled": False,
                "fp8": "hybrid",
                "fp8_recipe": "tensorwise",
                "fp8_param": True,
            },
        },
        "make_sequence_length_divisible_by": tp,
        "max_total_sequence_length": 128,
        "max_grad_norm": 1.0,
        "optimizer": None,
        "scheduler": None,
    }


def _apply_config_updates(config: ValueConfig, config_updates: dict) -> None:
    """Apply test config overrides in place (precision / SP / PP / CP / dynamic batching / sequence packing)."""
    for k, v in config_updates.items():
        if k == "precision":
            config["precision"] = v
            config["megatron_cfg"]["pipeline_dtype"] = v
            config["megatron_cfg"]["optimizer"]["bf16"] = v == "bfloat16"
            config["megatron_cfg"]["optimizer"]["fp16"] = v == "float16"
        elif k == "sequence_parallel":
            config["megatron_cfg"]["sequence_parallel"] = v
        elif k == "pipeline_model_parallel_size":
            config["megatron_cfg"]["pipeline_model_parallel_size"] = v
        elif k == "dynamic_batching":
            mbt = config["max_total_sequence_length"] * config["train_micro_batch_size"]
            lbt = config["max_total_sequence_length"] * config["logprob_batch_size"]
            config["dynamic_batching"] = {
                "enabled": v,
                "train_mb_tokens": mbt,
                "logprob_mb_tokens": lbt,
                "sequence_length_round": 64,
            }
        elif k == "sequence_packing":
            mbt = config["max_total_sequence_length"] * config["train_micro_batch_size"]
            config["sequence_packing"] = {
                "enabled": v,
                "train_mb_tokens": mbt,
                "logprob_mb_tokens": mbt,
                "algorithm": "modified_first_fit_decreasing",
            }
        elif k == "context_parallel_size":
            config["megatron_cfg"]["context_parallel_size"] = v
            # CP splits each packed sequence into 2*CP load-balanced chunks, so
            # the padded sequence length must be divisible by 2*CP*TP.
            config["make_sequence_length_divisible_by"] = (
                2 * v * config["megatron_cfg"]["tensor_model_parallel_size"]
            )
        else:
            raise ValueError(f"Unknown config_updates key: {k!r}")


def test_prepare_for_training_leaves_native_cpu_optimizer_placement():
    """HybridDeviceOptimizer owns state placement for value-model training."""
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    class _TrainableModel:
        def __init__(self) -> None:
            self.train_called = False

        def train(self) -> None:
            self.train_called = True

    worker = object.__new__(MegatronValueWorkerImpl)
    worker._keep_resident = False
    model = _TrainableModel()
    worker.model = model
    worker.optimizer = object()
    worker.optimizer_cpu_offload = True
    worker.cfg = {"megatron_cfg": {"empty_unused_memory_level": 0}}
    worker.move_model = lambda model, device, move_grads, move_params: model
    worker.move_optimizer = lambda device: pytest.fail(
        "native optimizer CPU offload must not use the generic optimizer mover"
    )

    MegatronValueWorkerImpl.prepare_for_training(worker)

    assert model.train_called


@pytest.mark.parametrize("optimizer_cpu_offload", [False, True])
def test_finish_training_updates_eval_cache_before_parameter_offload(
    optimizer_cpu_offload: bool,
) -> None:
    """Mamba's eval cache needs live parameters before CPU offload frees storage."""
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    events: list[str] = []

    class _ModelWithEvalCache:
        def __init__(self) -> None:
            self.a_log: torch.Tensor | None = torch.tensor([0.0, 1.0])
            self.decay: torch.Tensor | None = None

        def eval(self) -> None:
            assert self.a_log is not None, "eval read freed parameter storage"
            self.decay = -torch.exp(self.a_log.float())
            events.append("eval")

    model = _ModelWithEvalCache()

    def move_model(
        moved_model: _ModelWithEvalCache,
        device: str,
        move_params: bool,
        move_grads: bool,
    ) -> _ModelWithEvalCache:
        assert moved_model is model
        assert (device, move_params, move_grads) == ("cpu", True, True)
        # Model offload invalidates the original parameter storage. Accessing it
        # during a later eval() reproduces the Mamba lifecycle failure.
        moved_model.a_log = None
        events.append("model_cpu")
        return moved_model

    def move_optimizer(device: str) -> None:
        assert device == "cpu"
        events.append("optimizer_cpu")

    worker = SimpleNamespace(
        _train_step_state=None,
        _keep_resident=False,
        model=model,
        optimizer=object(),
        optimizer_cpu_offload=optimizer_cpu_offload,
        move_model=move_model,
        move_optimizer=move_optimizer,
        cfg={"megatron_cfg": {}},
    )
    with (
        patch("nemo_rl.models.value.workers.megatron_value_worker.gc.collect"),
        patch("torch.cuda.empty_cache"),
    ):
        MegatronValueWorkerImpl.finish_training(worker)

    assert worker.model is model
    torch.testing.assert_close(model.decay, -torch.exp(torch.tensor([0.0, 1.0])))
    assert events == ["eval", "model_cpu"] + (
        [] if optimizer_cpu_offload else ["optimizer_cpu"]
    )


def test_resident_value_lifecycle_never_moves_model_or_optimizer():
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    model = MagicMock()
    worker = SimpleNamespace(
        _train_step_state=None,
        _keep_resident=True,
        model=model,
        optimizer=object(),
        optimizer_cpu_offload=False,
        cfg={"megatron_cfg": {"empty_unused_memory_level": 0}},
        move_model=MagicMock(side_effect=AssertionError("model moved")),
        move_optimizer=MagicMock(side_effect=AssertionError("optimizer moved")),
    )

    MegatronValueWorkerImpl.prepare_for_training(worker)
    MegatronValueWorkerImpl.prepare_for_inference(worker)
    MegatronValueWorkerImpl.finish_inference(worker)
    MegatronValueWorkerImpl.finish_training(worker)

    assert model.train.call_count == 1
    assert model.eval.call_count == 2
    worker.move_model.assert_not_called()
    worker.move_optimizer.assert_not_called()


def test_open_value_step_preserves_gradients_during_resident_inference():
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
        _ValueTrainStep,
    )

    model = MagicMock()
    gradients = torch.tensor([1.0, 2.0])
    expected_gradients = gradients.clone()
    model.gradients = gradients
    state = _ValueTrainStep(
        loss_fn=object(),
        gbs=2,
        mbs=1,
        counts=torch.zeros(3),
        grad_sync_func=object(),
        no_sync_func=object(),
        finalize_model_grads_func=object(),
    )
    worker = SimpleNamespace(
        _train_step_state=state,
        _keep_resident=True,
        model=model,
        optimizer=MagicMock(),
        move_model=MagicMock(side_effect=AssertionError("model moved")),
        move_optimizer=MagicMock(side_effect=AssertionError("optimizer moved")),
    )

    with pytest.raises(RuntimeError, match="requires resident inference preservation"):
        MegatronValueWorkerImpl.prepare_for_inference(worker)
    with pytest.raises(
        RuntimeError, match="requires a matching resident inference pause"
    ):
        MegatronValueWorkerImpl.finish_inference(worker, preserve_train_step=True)
    MegatronValueWorkerImpl.prepare_for_inference(worker, preserve_train_step=True)
    model.eval.assert_called_once()
    assert state.inference_paused
    with pytest.raises(RuntimeError, match="already paused for inference"):
        MegatronValueWorkerImpl.prepare_for_inference(worker, preserve_train_step=True)
    with pytest.raises(RuntimeError, match="paused for inference"):
        MegatronValueWorkerImpl._assert_train_step_open(worker)
    torch.testing.assert_close(model.gradients, expected_gradients)
    MegatronValueWorkerImpl.finish_inference(worker, preserve_train_step=True)
    model.train.assert_called_once()
    assert not state.inference_paused
    assert MegatronValueWorkerImpl._assert_train_step_open(worker) is state
    torch.testing.assert_close(model.gradients, expected_gradients)
    worker.move_model.assert_not_called()
    worker.move_optimizer.assert_not_called()


def test_value_inference_cannot_preserve_a_closed_step() -> None:
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    worker = SimpleNamespace(_train_step_state=None, _keep_resident=True)
    with pytest.raises(RuntimeError, match="no value train step is open to preserve"):
        MegatronValueWorkerImpl.prepare_for_inference(worker, preserve_train_step=True)
    with pytest.raises(RuntimeError, match="no value train step is open to resume"):
        MegatronValueWorkerImpl.finish_inference(worker, preserve_train_step=True)


def test_shared_value_worker_cannot_preserve_an_open_step() -> None:
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    state = SimpleNamespace(failed=False, inference_paused=False)
    worker = SimpleNamespace(
        _train_step_state=state,
        _keep_resident=False,
        model=MagicMock(),
        move_model=MagicMock(),
    )
    with pytest.raises(RuntimeError, match="requires resident inference preservation"):
        MegatronValueWorkerImpl.prepare_for_inference(worker, preserve_train_step=True)
    assert not state.inference_paused

    # A paused state must still agree with the worker's residency configuration.
    state.inference_paused = True
    with pytest.raises(
        RuntimeError, match="requires a matching resident inference pause"
    ):
        MegatronValueWorkerImpl.finish_inference(worker, preserve_train_step=True)
    assert state.inference_paused
    worker.model.eval.assert_not_called()
    worker.model.train.assert_not_called()
    worker.move_model.assert_not_called()


def test_split_value_accepts_uneven_packed_dp_shard_and_sanitizes_media_mask():
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    state = SimpleNamespace(
        loss_fn=object(),
        mbs=1,
        gbs=128,
        counts=torch.zeros(3, device="cuda"),
        metrics=[],
        num_microbatches=0,
        num_chunks=0,
        failed=False,
    )
    worker = SimpleNamespace(
        _assert_train_step_open=lambda: state,
        _restore_train_hooks=lambda current_state: None,
        _policy_like_cfg={"sequence_packing": {"enabled": True}},
        mcore_state=SimpleNamespace(straggler_timer=None),
        model=SimpleNamespace(no_sync=nullcontext),
        defer_fp32_logits=False,
        cfg={"megatron_cfg": {"empty_unused_memory_level": 0}},
        # Qwen2.5-VL-style forwards do not accept the transported mask.
        media_placeholder_token_id=None,
    )
    data = BatchedDataDict(
        {
            "input_ids": torch.ones((65, 2), dtype=torch.long, device="cuda"),
            "sample_mask": torch.ones(65, device="cuda"),
            "token_mask": torch.ones((65, 2), device="cuda"),
            "media_token_validity_mask": torch.ones(
                (65, 2), dtype=torch.bool, device="cuda"
            ),
        }
    )
    rerun = SimpleNamespace(
        should_run_forward_backward=MagicMock(side_effect=[True, False])
    )
    with (
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.get_microbatch_iterator",
            return_value=(iter(()), 1, 1, None, 2),
        ) as get_microbatch_iterator,
        patch("nemo_rl.models.value.workers.megatron_value_worker.LossPostProcessor"),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.get_rerun_state_machine",
            return_value=rerun,
        ),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.megatron_forward_backward",
            return_value=[],
        ),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.is_pipeline_last_stage",
            return_value=False,
        ),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.broadcast_loss_metrics_from_last_stage",
            return_value=[],
        ),
        patch("torch.cuda.nvtx.range_push"),
        patch("torch.cuda.nvtx.range_pop"),
    ):
        MegatronValueWorkerImpl.train_microbatch(worker, data)

    assert state.counts[2].item() == 65
    assert state.num_chunks == 1
    assert not state.failed
    assert get_microbatch_iterator.call_args.args[0] is data
    assert "media_token_validity_mask" not in data


@pytest.mark.parametrize("router_padding_mask", [False, True])
def test_whole_batch_value_train_ticks_scheduler_by_configured_batch_size(
    router_padding_mask: bool,
):
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    module = "nemo_rl.models.value.workers.megatron_value_worker"
    increments = []
    for gbs in (4, 8):
        worker = SimpleNamespace(
            _train_step_state=None,
            media_placeholder_token_id=None,
            model=MagicMock(spec=["zero_grad_buffer", "train"]),
            optimizer=MagicMock(**{"step.return_value": (True, 0.0, 0)}),
            scheduler=MagicMock(),
            cfg={
                "train_global_batch_size": 2,
                "train_micro_batch_size": 1,
                "megatron_cfg": {"empty_unused_memory_level": 0},
            },
            dp_size=1,
            _policy_like_cfg={},
            _forest_router_padding_mask=router_padding_mask,
            mcore_state=SimpleNamespace(straggler_timer=None),
            model_slices_context_parallel_inputs=None,
            defer_fp32_logits=False,
            _maybe_run_manual_gc=MagicMock(),
        )
        data = BatchedDataDict(
            {"input_ids": torch.ones((gbs, 2), dtype=torch.long, device="cuda")}
        )
        if router_padding_mask:
            data[ROUTER_EXCLUDED_ROWS] = torch.zeros(gbs, dtype=torch.bool)
        rerun = SimpleNamespace(
            should_run_forward_backward=MagicMock(side_effect=[True, False])
        )
        with (
            patch(f"{module}.parallel_state"),
            patch(
                f"{module}.process_global_batch",
                return_value={
                    "batch": data,
                    "global_valid_seqs": torch.tensor(1.0),
                    "global_valid_toks": torch.tensor(1.0),
                },
            ),
            patch(
                f"{module}.get_microbatch_iterator",
                return_value=(iter(()), 1, 1, None, 2),
            ) as get_microbatch_iterator,
            patch(f"{module}.get_rerun_state_machine", return_value=rerun),
            patch(f"{module}.LossPostProcessor"),
            patch(f"{module}.megatron_forward_backward", return_value=[]),
            patch(f"{module}.get_pg_collection"),
            patch(f"{module}.logical_and_across_model_parallel_group"),
            patch(
                f"{module}.reduce_max_stat_across_model_parallel_group",
                return_value=0.0,
            ),
            patch(f"{module}.is_pipeline_last_stage", return_value=True),
            patch(f"{module}.get_pipeline_model_parallel_last_rank"),
            patch(f"{module}.get_pipeline_model_parallel_group"),
            patch("torch.distributed.all_reduce"),
            patch("torch.distributed.broadcast_object_list"),
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.cuda.nvtx.range_push"),
            patch("torch.cuda.nvtx.range_pop"),
        ):
            MegatronValueWorkerImpl.train(worker, data, loss_fn=object(), gbs=gbs)
        worker.optimizer.step.assert_called_once_with()
        assert (
            get_microbatch_iterator.call_args.kwargs["create_router_padding_mask"]
            == router_padding_mask
        )
        increments.append(worker.scheduler.step.call_args.kwargs["increment"])

    assert increments == [2, 2]


def test_finish_training_preserves_model_move_contract(monkeypatch):
    """Check that offloading preserves the model move-parameter contract."""
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    class _EvalModel:
        def eval(self) -> None:
            events.append("eval")

    events = []
    move_kwargs = []
    worker = object.__new__(MegatronValueWorkerImpl)
    worker._keep_resident = False
    worker._train_step_state = None
    worker.model = _EvalModel()
    worker.optimizer = None
    worker.cfg = {"megatron_cfg": {}}
    worker.move_model = lambda model, device, **kwargs: (
        events.append("move_model") or move_kwargs.append(kwargs) or model
    )

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    MegatronValueWorkerImpl.finish_training(worker)

    assert events == ["eval", "move_model"]
    assert move_kwargs == [{"move_params": True, "move_grads": True}]


@pytest.mark.parametrize("clear_caches", [True, False])
def test_finish_training_clears_transient_caches_when_configured(
    monkeypatch, clear_caches: bool
) -> None:
    """clear_memory_caches_before_refit releases the critic's RoPE/MoE caches too."""
    from nemo_rl.models.value.workers import megatron_value_worker
    from nemo_rl.models.value.workers.megatron_value_worker import (
        MegatronValueWorkerImpl,
    )

    events: list[str] = []
    model = SimpleNamespace(eval=lambda: events.append("eval"))
    worker = object.__new__(MegatronValueWorkerImpl)
    worker._keep_resident = False
    worker.model = model
    worker.optimizer = None
    worker._train_step_state = None
    worker.cfg = {"megatron_cfg": {"clear_memory_caches_before_refit": clear_caches}}
    worker.move_model = lambda m, device, **kwargs: events.append("move_model") or m
    monkeypatch.setattr(
        megatron_value_worker,
        "clear_transient_megatron_caches",
        lambda m: events.append("clear") if m is model else None,
    )
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    MegatronValueWorkerImpl.finish_training(worker)

    assert events == ["eval", "move_model"] + (["clear"] if clear_caches else [])


@pytest.fixture
def value_setup(request, tiny_qwen2_model_path):
    """Spin up a `Value` wrapper around a tiny Qwen2 backbone for testing.

    Parameter format: ``(num_gpus, tp, pp, cp, config_updates)``.
    """
    if hasattr(request, "param") and request.param is not None:
        num_gpus, tp, pp, cp, config_updates = request.param
    else:
        num_gpus, tp, pp, cp, config_updates = 2, 1, 1, 1, {}

    value = None
    cluster = None
    data = None
    loss_fn = None

    try:
        cluster_name = f"test-megatron-value-{num_gpus}gpu-tp{tp}-pp{pp}-cp{cp}"
        if config_updates:
            cluster_name += "-" + "-".join(
                f"{k}={v}" for k, v in config_updates.items()
            )
        cluster = RayVirtualCluster(
            name=cluster_name,
            bundle_ct_per_node_list=[num_gpus],
            use_gpus=True,
            num_gpus_per_node=num_gpus,
            max_colocated_worker_groups=1,
        )

        config = _create_value_test_config(
            model_name=tiny_qwen2_model_path,
            tp=tp,
            pp=pp,
            cp=cp,
        )
        _apply_config_updates(config, config_updates)
        tokenizer = get_tokenizer(config["tokenizer"])

        value = Value(cluster=cluster, config=config, tokenizer=tokenizer, seed=42)

        # Build a tiny test batch.
        torch.manual_seed(42)
        batch, seq_len = 8, 64
        input_ids = torch.randint(0, 151000, (batch, seq_len))
        attention_mask = torch.ones(batch, seq_len)
        input_lengths = attention_mask.sum(dim=1).to(torch.int32)
        # Targets ("returns") + old values for the value loss path.
        returns = torch.randn(batch, seq_len) * 0.1
        old_values = torch.randn(batch, seq_len) * 0.1
        token_mask = attention_mask.clone()
        sample_mask = torch.ones(batch)
        data = BatchedDataDict(
            {
                "input_ids": input_ids,
                "input_lengths": input_lengths,
                "attention_mask": attention_mask,
                "returns": returns,
                "values": old_values,
                "token_mask": token_mask,
                "sample_mask": sample_mask,
            }
        )

        loss_fn = MseValueLossFn(MseValueLossConfig(scale=1.0, cliprange=0.5))

        yield value, cluster, data, loss_fn

    except Exception as e:
        print(f"Error during value setup: {e}")
        pytest.skip(f"Value setup failed: {e}")
    finally:
        print("Cleaning up value test resources")
        if value:
            value.shutdown()
        if cluster:
            cluster.shutdown()


@pytest.mark.hf_gated
@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "value_setup",
    [
        # (num_gpus, tp, pp, cp, config_updates)
        (2, 1, 1, 1, {}),
        (2, 2, 1, 1, {}),
        (2, 1, 1, 1, {"precision": "bfloat16"}),
        (2, 2, 1, 1, {"sequence_parallel": True}),
        (2, 1, 1, 1, {"dynamic_batching": True}),
    ],
    indirect=True,
    ids=[
        "2gpu_dp2",
        "2gpu_tp2",
        "2gpu_dp2_bf16",
        "2gpu_tp2sp",
        "2gpu_dp2_dynbatch",
    ],
)
def test_value_worker_init_and_get_values(value_setup):
    """`Value` should initialize and `get_values` should return finite tensors of the expected shape."""
    value, cluster, data, _ = value_setup

    assert value is not None
    assert cluster is not None

    out = value.get_values(data)
    assert "values" in out, "Output should contain 'values' key"
    values = out["values"]
    # [B, S] scalar-per-token; a 3-D [B, S, vocab] result would mean the value
    # head did not replace output_layer at init.
    assert values.ndim == 2, (
        f"Expected per-token scalar values [B, S], got {values.shape}"
    )
    assert values.shape[0] == data["input_ids"].shape[0], (
        f"Batch dim mismatch: values={values.shape}, "
        f"input_ids={data['input_ids'].shape}"
    )
    assert values.shape[1] == data["input_ids"].shape[1], (
        f"Sequence dim mismatch: values={values.shape}, "
        f"input_ids={data['input_ids'].shape}"
    )
    assert not torch.isnan(values).any(), "Values should not contain NaN"
    assert not torch.isinf(values).any(), "Values should not contain Inf"


@pytest.mark.hf_gated
@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "value_setup",
    [
        (2, 1, 1, 1, {}),
        (2, 2, 1, 1, {}),
        (2, 2, 1, 1, {"sequence_parallel": True}),
        (2, 1, 1, 1, {"dynamic_batching": True}),
        (2, 1, 1, 1, {"sequence_packing": True}),
        (2, 1, 2, 1, {"sequence_packing": True}),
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
        ),
    ],
    indirect=True,
    ids=[
        "2gpu_dp2",
        "2gpu_tp2",
        "2gpu_tp2sp",
        "2gpu_dp2_dynbatch",
        "2gpu_dp2_seqpack",
        "2gpu_pp2_seqpack",
        "2gpu_cp2_seqpack",
    ],
)
def test_value_worker_train_step(value_setup):
    """One `train()` call should produce a finite, non-negative MSE value loss."""
    value, cluster, data, loss_fn = value_setup

    value.prepare_for_training()

    results = value.train(data, loss_fn)
    assert "loss" in results, "Train results should contain 'loss'"
    loss_tensor = results["loss"]
    assert not torch.isnan(loss_tensor).any(), "Loss should not be NaN"
    assert not torch.isinf(loss_tensor).any(), "Loss should not be Inf"
    # MSE-based value loss is always non-negative.
    assert (loss_tensor >= 0).all(), "MSE-derived value loss should be non-negative"
    assert "grad_norm" in results, "Train results should contain 'grad_norm'"
    grad_norm = results["grad_norm"]
    assert grad_norm is None or torch.isfinite(torch.as_tensor(grad_norm)).all(), (
        "grad_norm should be finite"
    )

    value.finish_training()


@pytest.mark.hf_gated
@pytest.mark.timeout(420)
@pytest.mark.parametrize(
    ("tp", "feature_updates"),
    [
        (2, {"sequence_parallel": True}),
        (1, {"dynamic_batching": True}),
        (1, {"pipeline_model_parallel_size": 2}),
        (1, {"sequence_packing": True}),
    ],
    ids=[
        "sequence_parallel",
        "dynamic_batching",
        "pipeline_parallel",
        "sequence_packing",
    ],
)
def test_value_worker_parallelism_equivalence(
    tiny_qwen2_model_path, tmp_path, tp, feature_updates
):
    """A perf/sharding feature must not change values.

    The value head (``output_layer``) is randomly initialized per worker, so we
    pin the weights by saving a feature-OFF worker and reloading them into a
    feature-ON worker, then assert ``get_values`` matches on the same batch:

      * sequence parallelism — guards the head's sequence-parallel all-gather
        reassembles the sequence correctly (a wrong gather still yields finite
        values, so finiteness alone would not catch it);
      * dynamic batching — guards the microbatch reorder + ``reorder_data``
        restore round-trips back to the original sample order;
      * pipeline parallelism — guards the head output broadcasts from the last
        pipeline stage to all ranks, and the value head reshards across a
        save@pp1 / load@pp2 checkpoint.
      * sequence packing — guards the packed [1, T] -> [B, S] unpack + per-sequence
        shift round-trips back to the unpacked layout.
    """
    cluster = None
    ref = None
    feat = None
    try:
        feature_id = next(iter(feature_updates))
        cluster = RayVirtualCluster(
            name=f"test-megatron-value-equiv-{feature_id}",
            bundle_ct_per_node_list=[2],
            use_gpus=True,
            num_gpus_per_node=2,
            max_colocated_worker_groups=1,
        )

        torch.manual_seed(42)
        batch, max_seq_len = 8, 64
        # Non-uniform input_lengths so dynamic batching actually reorders samples.
        input_lengths = torch.randint(
            max_seq_len // 2, max_seq_len + 1, (batch,), dtype=torch.int32
        )
        attention_mask = (
            torch.arange(max_seq_len)[None, :] < input_lengths[:, None]
        ).to(torch.float32)
        data = BatchedDataDict(
            {
                "input_ids": torch.randint(0, 151000, (batch, max_seq_len)),
                "input_lengths": input_lengths,
                "attention_mask": attention_mask,
            }
        )

        # Reference worker: feature OFF.
        ref_config = _create_value_test_config(model_name=tiny_qwen2_model_path, tp=tp)
        tokenizer = get_tokenizer(ref_config["tokenizer"])
        ref = Value(cluster=cluster, config=ref_config, tokenizer=tokenizer, seed=42)
        values_ref = ref.get_values(data)["values"].detach().cpu()

        # Save weights, then reload into a feature-ON worker (same weights).
        weights_path = os.path.join(str(tmp_path), "value", "weights")
        ref.prepare_for_inference()
        ref.save_checkpoint(weights_path=weights_path, is_final_checkpoint=False)
        ref.shutdown()
        ref = None

        feat_config = _create_value_test_config(model_name=tiny_qwen2_model_path, tp=tp)
        _apply_config_updates(feat_config, feature_updates)
        feat = Value(
            cluster=cluster,
            config=feat_config,
            tokenizer=tokenizer,
            seed=42,
            weights_path=Path(weights_path),
            name_prefix="lm_value_feat",
        )
        values_feat = feat.get_values(data)["values"].detach().cpu()

        # Padded positions can differ legitimately (the packed-path unpack
        # zero-fills them; the unpacked path runs the model on padding).
        mask = attention_mask.bool()
        torch.testing.assert_close(
            values_feat[mask], values_ref[mask], rtol=1e-3, atol=1e-3
        )
    finally:
        if ref is not None:
            ref.shutdown()
        if feat is not None:
            feat.shutdown()
        if cluster is not None:
            cluster.shutdown()


@pytest.mark.hf_gated
@pytest.mark.timeout(420)
def test_value_worker_context_parallel_equivalence(tiny_qwen2_model_path, tmp_path):
    """Context parallelism must not change values.

    CP needs bf16 (TransformerEngine has no fp32 CP + THD attention backend) and
    sequence packing, so compare ``get_values`` between CP=1 and CP=2 — both
    bf16 + packed — with the value head pinned via save/reload. Guards the
    packed-sequence CP all-gather, which de-interleaves the 2*CP load-balanced
    shards and reassembles per-token values (a wrong gather still yields finite
    values, so finiteness alone would not catch it).
    """
    cluster = None
    ref = None
    feat = None
    try:
        cluster = RayVirtualCluster(
            name="test-megatron-value-equiv-context_parallel",
            bundle_ct_per_node_list=[2],
            use_gpus=True,
            num_gpus_per_node=2,
            max_colocated_worker_groups=1,
        )

        torch.manual_seed(42)
        batch, seq_len = 8, 64
        data = BatchedDataDict(
            {
                "input_ids": torch.randint(0, 151000, (batch, seq_len)),
                "input_lengths": torch.full((batch,), seq_len, dtype=torch.int32),
                "attention_mask": torch.ones(batch, seq_len),
            }
        )

        # Reference: CP=1, bf16, packed.
        ref_config = _create_value_test_config(
            model_name=tiny_qwen2_model_path, tp=1, precision="bfloat16"
        )
        _apply_config_updates(ref_config, {"sequence_packing": True})
        tokenizer = get_tokenizer(ref_config["tokenizer"])
        ref = Value(cluster=cluster, config=ref_config, tokenizer=tokenizer, seed=42)
        values_ref = ref.get_values(data)["values"].detach().cpu()

        # Save weights, then reload into the CP=2 worker (same weights).
        weights_path = os.path.join(str(tmp_path), "value", "weights")
        ref.prepare_for_inference()
        ref.save_checkpoint(weights_path=weights_path, is_final_checkpoint=False)
        ref.shutdown()
        ref = None

        # Feature: CP=2, bf16, packed.
        feat_config = _create_value_test_config(
            model_name=tiny_qwen2_model_path, tp=1, precision="bfloat16"
        )
        _apply_config_updates(
            feat_config, {"context_parallel_size": 2, "sequence_packing": True}
        )
        feat = Value(
            cluster=cluster,
            config=feat_config,
            tokenizer=tokenizer,
            seed=42,
            weights_path=Path(weights_path),
            name_prefix="lm_value_feat",
        )
        values_feat = feat.get_values(data)["values"].detach().cpu()

        # bf16 tolerance, matching the policy CP equivalence test.
        torch.testing.assert_close(values_feat, values_ref, rtol=1e-3, atol=1e-2)
    finally:
        if ref is not None:
            ref.shutdown()
        if feat is not None:
            feat.shutdown()
        if cluster is not None:
            cluster.shutdown()


@pytest.mark.mcore
@pytest.mark.parametrize("boundary_type", [torch.tensor, tuple])
def test_unpack_value_sequences_variable_lengths(
    boundary_type: Callable[[list[int]], torch.Tensor | tuple[int, ...]],
) -> None:
    """`_unpack_value_sequences` unpacks packed [1, T] values to [B, S] with a
    per-sequence right-shift. Runs CPU-only (cp_group=None) and uses variable
    lengths to cover what the uniform-length GPU equivalence test does not.
    """
    from nemo_rl.models.value.workers.megatron_value_worker import (
        _unpack_value_sequences,
    )

    seqs = [
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0]),
        torch.tensor([7.0, 8.0]),
    ]
    packed = torch.cat(seqs).unsqueeze(0)  # [1, 10]
    cu_seqlens_padded = boundary_type([0, 3, 8, 10])
    unpacked_seqlen = 5

    with patch.object(
        torch.Tensor, "item", side_effect=AssertionError("per-sequence item()")
    ):
        out = _unpack_value_sequences(
            packed, cu_seqlens_padded, unpacked_seqlen, cp_group=None
        )

    assert out.shape == (3, unpacked_seqlen)
    expected = torch.zeros(3, unpacked_seqlen)
    for i, v in enumerate(seqs):
        # values[t] = V(state before token t): prepend 0, drop last.
        expected[i, : v.shape[0]] = torch.cat([torch.zeros(1), v[:-1]])
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("boundary_type", [torch.tensor, tuple])
def test_unpack_value_sequences_context_parallel(
    boundary_type: Callable[[list[int]], torch.Tensor | tuple[int, ...]],
) -> None:
    """Gather each packed sequence before shifting and truncating its values."""
    # Megatron is an optional dependency loaded only for mcore tests.
    from nemo_rl.models.value.workers.megatron_value_worker import (
        _unpack_value_sequences,
    )

    # CP rank 0 owns the first and last quarter of each sequence.
    packed = torch.tensor([[1.0, 4.0, 10.0, 20.0, 70.0, 80.0]])
    sequences = [
        torch.tensor([1.0, 2.0, 3.0, 4.0]),
        torch.arange(10.0, 90.0, 10.0),
    ]
    cp_group = object()
    with (
        patch("torch.distributed.get_world_size", return_value=2),
        patch(
            "nemo_rl.models.value.workers.megatron_value_worker.allgather_cp_sharded_tensor",
            side_effect=sequences,
        ) as gather,
        patch.object(
            torch.Tensor, "item", side_effect=AssertionError("per-sequence item()")
        ),
    ):
        out = _unpack_value_sequences(
            packed, boundary_type([0, 4, 12]), 5, cp_group=cp_group
        )

    assert gather.call_count == 2
    for call, expected_shard in zip(
        gather.call_args_list, [packed[0, :2], packed[0, 2:]]
    ):
        torch.testing.assert_close(call.args[0], expected_shard)
        assert call.args[1] is cp_group
        assert call.kwargs == {"seq_dim": 0}
    torch.testing.assert_close(
        out,
        torch.tensor([[0.0, 1.0, 2.0, 3.0, 0.0], [0.0, 10.0, 20.0, 30.0, 40.0]]),
    )


def test_value_loss_prepare_fn_shift_and_truncate():
    """`_value_loss_prepare_fn` (the value-model LossPostProcessor prepare_fn)
    right-shifts the value-head output (values[t] = V(state before token t)),
    drops a trailing singleton, and truncates to the returns length. CPU-only
    (cp_group=None, so the CP all-gather is a no-op).
    """
    from nemo_rl.models.value.workers.megatron_value_worker import (
        _value_loss_prepare_fn,
    )

    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    data = BatchedDataDict({"returns": torch.zeros(2, 3)})
    # Right-shift by one, then truncate to the returns length (3).
    expected = torch.tensor([[0.0, 1.0, 2.0], [0.0, 5.0, 6.0]])

    out, _ = _value_loss_prepare_fn(logits, data, context_parallel_group=None)
    torch.testing.assert_close(out["logits"], expected)

    # The value head's trailing singleton [B, S, 1] is squeezed first.
    out_3d, _ = _value_loss_prepare_fn(
        logits.unsqueeze(-1), data, context_parallel_group=None
    )
    torch.testing.assert_close(out_3d["logits"], expected)


def test_loss_post_processor_rejects_fuse_loss_with_custom_prepare_fn():
    """The fused sequence-packing path prepares loss via
    ``prepare_packed_loss_input`` and cannot honor a custom ``prepare_fn``. The
    value model passes ``_value_loss_prepare_fn``, so ``fuse_loss=true`` together
    with a custom ``prepare_fn`` must fail fast rather than silently bypass the
    value-specific prep. CPU-only: the guard fires before any Megatron
    parallel-state call.
    """
    from nemo_rl.models.megatron.train import LossPostProcessor
    from nemo_rl.models.value.workers.megatron_value_worker import (
        _value_loss_prepare_fn,
    )

    loss_post_processor = LossPostProcessor(
        loss_fn=lambda *args, **kwargs: None,
        cfg={"sequence_packing": {"enabled": True, "fuse_loss": True}},
        num_microbatches=1,
        prepare_fn=_value_loss_prepare_fn,
    )
    # packed_seq_params only needs to be non-None; its attributes are read after
    # the guard, so a bare sentinel suffices.
    with pytest.raises(AssertionError, match="fuse_loss"):
        loss_post_processor(BatchedDataDict({}), packed_seq_params=object())


@pytest.mark.hf_gated
@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "value_setup",
    [(2, 1, 1, 1, {})],
    indirect=True,
    ids=["2gpu_dp2"],
)
def test_value_worker_train_decreases_loss(value_setup):
    """A few training steps on a fixed batch should drive the value MSE loss down.

    Mirrors `test_megatron_policy_training` but for the value model: we expect
    the value head + backbone to reduce MSE against fixed `returns` targets.
    """
    value, _, data, loss_fn = value_setup

    value.prepare_for_training()
    losses: list[float] = []
    for _ in range(3):
        results = value.train(data, loss_fn)
        loss_tensor = results["loss"]
        assert not torch.isnan(loss_tensor).any()
        assert not torch.isinf(loss_tensor).any()
        losses.append(float(loss_tensor.mean().item()))
    value.finish_training()

    # Loss should generally decrease — allow a small tolerance for stochasticity.
    assert losses[-1] <= losses[0] + 1e-3, (
        f"Value loss should not increase after 3 steps; got {losses}"
    )


@pytest.mark.hf_gated
@pytest.mark.timeout(360)
@pytest.mark.parametrize(
    "value_setup",
    [(2, 1, 1, 1, {})],
    indirect=True,
    ids=["2gpu_dp2"],
)
def test_value_worker_checkpoint_save_and_load(value_setup, tmp_path):
    """Round-trip model, optimizer, and scheduler state through an MCore checkpoint.

    MCore embeds optimizer and scheduler state in the weights distributed
    checkpoint; it does not create the logical ``value/optimizer`` path. This
    test verifies that the resume-path resolver still enables optimizer loading,
    then re-saves the restored worker and compares the logical checkpoint state.

    The restored output differing from fresh initialization proves that model
    weights were loaded. Comparing the plain distributed tensors covers model
    and optimizer tensors, while comparing the common state covers optimizer
    metadata and the parameter scheduler.
    """
    value, cluster, data, loss_fn = value_setup

    # State 1: fresh — capture get_values output before any training.
    values_fresh = value.get_values(data)["values"].detach().cpu()

    # Train one step so weights diverge from base init.
    value.prepare_for_training()
    value.train(data, loss_fn)
    value.finish_training()

    # Put the trained model in inference state before saving.
    # Keep the model on GPU (no `finish_inference` here) because the next
    # `save_checkpoint` call below expects live GPU storage for the sharded
    # dist_checkpoint write — offloading first triggers
    # `setStorage: ... out of bounds for storage of size 0` in
    # `megatron/core/transformer/mlp.py` during sharded save. Mirrors the
    # `test_megatron_checkpoint_save_kill_and_restore` policy-worker test,
    # which also saves while still in inference mode.
    value.prepare_for_inference()
    values_trained = value.get_values(data)["values"].detach().cpu()
    assert not torch.allclose(values_trained, values_fresh, atol=1e-4), (
        "Training should change value predictions before checkpointing"
    )

    # Save weights + optimizer alongside the way `ppo.setup()` does:
    #   <ckpt_root>/value/weights/  ,  <ckpt_root>/value/optimizer/
    ckpt_root = str(tmp_path / "value_ckpt_root")
    weights_path = os.path.join(ckpt_root, "value", "weights")
    optimizer_path = os.path.join(ckpt_root, "value", "optimizer")
    value.save_checkpoint(
        weights_path=weights_path,
        optimizer_path=optimizer_path,
        is_final_checkpoint=False,
    )

    # Verify on-disk artifacts.
    assert os.path.isdir(weights_path), (
        f"weights_path {weights_path} should exist after save"
    )
    assert os.listdir(weights_path), "weights_path should contain saved files"

    # Free GPU memory before re-init on the same cluster.
    saved_model_name = value.cfg["model_name"]
    value.shutdown()

    # MCore embeds optimizer state under weights; the nonexistent optimizer
    # path is a non-None sentinel that enables loading in Megatron Bridge.
    assert not Path(optimizer_path).exists()
    resume_weights_path, resume_optimizer_path = CheckpointManager.get_resume_paths(
        ckpt_root,
        model_component="value",
    )
    assert resume_weights_path == Path(weights_path)
    assert resume_optimizer_path == Path(optimizer_path)

    # Reconstruct the value worker pointed at the saved checkpoint.
    config = _create_value_test_config(model_name=saved_model_name)
    tokenizer = get_tokenizer(config["tokenizer"])
    resumed = Value(
        cluster=cluster,
        config=config,
        tokenizer=tokenizer,
        seed=42,
        weights_path=resume_weights_path,
        optimizer_path=resume_optimizer_path,
        name_prefix="lm_value_resumed",
    )
    try:
        # Workers alive after restore.
        workers_alive = ray.get(
            [w.is_alive.remote() for w in resumed.worker_group.workers]
        )
        assert all(workers_alive), "All resumed workers should be alive"

        # State 3: resumed — capture get_values output after loading the ckpt.
        values_resumed = resumed.get_values(data)["values"].detach().cpu()
        assert not torch.isnan(values_resumed).any(), (
            "Resumed worker get_values should not produce NaNs"
        )
        assert not torch.isinf(values_resumed).any(), (
            "Resumed worker get_values should not produce Infs"
        )

        # The restored model must exactly reproduce the state that was saved,
        # rather than merely differ from fresh initialization.
        torch.testing.assert_close(
            values_resumed,
            values_trained,
            msg="Resumed value predictions should match the saved trained model",
        )
        # Re-save without another update. Comparing the two logical distributed
        # checkpoints proves that optimizer tensors and scheduler state were
        # loaded, rather than merely proving that they were present on disk.
        resaved_weights_path = str(
            tmp_path / "value_ckpt_resaved" / "value" / "weights"
        )
        resaved_optimizer_path = str(
            tmp_path / "value_ckpt_resaved" / "value" / "optimizer"
        )
        resumed.save_checkpoint(
            weights_path=resaved_weights_path,
            optimizer_path=resaved_optimizer_path,
            is_final_checkpoint=False,
        )
        assert not Path(resaved_optimizer_path).exists()

        saved_iteration_dirs = sorted(Path(weights_path).glob("iter_*"))
        resaved_iteration_dirs = sorted(Path(resaved_weights_path).glob("iter_*"))
        assert len(saved_iteration_dirs) == 1
        assert len(resaved_iteration_dirs) == 1

        # Megatron is optional outside the MCore test environment, so defer
        # these imports until this MCore-only test executes.
        from megatron.core.dist_checkpointing import (
            load_common_state_dict,
            load_plain_tensors,
        )
        from megatron.core.dist_checkpointing.dict_utils import diff

        saved_iteration = str(saved_iteration_dirs[0])
        resaved_iteration = str(resaved_iteration_dirs[0])
        # MCore's plain-tensor reader calls torch.distributed.get_rank() even
        # though the underlying DCP load uses no_dist=True. The pytest driver is
        # not part of the workers' process groups, so give this comparison a
        # temporary, isolated single-rank group. This satisfies MCore's caller
        # contract while following the test-local PG lifecycle used elsewhere.
        created_process_group = False
        try:
            if not torch.distributed.is_initialized():
                torch.distributed.init_process_group(
                    backend="gloo",
                    init_method=f"file://{tmp_path / 'checkpoint_compare_pg'}",
                    rank=0,
                    world_size=1,
                )
                created_process_group = True

            saved_tensors = load_plain_tensors(saved_iteration)
            resaved_tensors = load_plain_tensors(resaved_iteration)
            tensor_keys = {str(key) for key in saved_tensors}
            for optimizer_state in ("exp_avg", "exp_avg_sq"):
                assert any(
                    key.startswith("optimizer.") and optimizer_state in key.split(".")
                    for key in tensor_keys
                ), f"Saved checkpoint should contain Adam {optimizer_state} tensors"
            tensor_diffs = diff(saved_tensors, resaved_tensors)
            assert not any(map(bool, tensor_diffs)), tensor_diffs

            saved_common = load_common_state_dict(saved_iteration)
            resaved_common = load_common_state_dict(resaved_iteration)
            for state_key in ("optimizer", "opt_param_scheduler"):
                assert state_key in saved_common
                assert state_key in resaved_common
                state_diffs = diff(saved_common[state_key], resaved_common[state_key])
                assert not any(map(bool, state_diffs)), state_diffs
            assert saved_common["opt_param_scheduler"]["num_steps"] > 0
        finally:
            if created_process_group and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
    finally:
        resumed.shutdown()
