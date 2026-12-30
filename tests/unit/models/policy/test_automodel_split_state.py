# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""SC ownership tests with real CPU gradients, optimizer, and mutable MoE state."""

from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

pytest.importorskip("nemo_automodel")
from nemo_automodel.components._peft.lora import (
    PeftConfig,
    apply_lora_to_linear_modules,
)
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import Gate, MoE
from nemo_automodel.components.moe.parallelizer import (
    _preserve_gate_load_during_recompute,
)
from transformers import Gemma4Config, LlamaConfig, Qwen3_5MoeConfig

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn
from nemo_rl.algorithms.loss.interfaces import CURR_LOGPROBS_KEY, ROW_OUTPUTS_KEY
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import get_microbatch_iterator, process_global_batch
from nemo_rl.models.policy.workers import automodel_policy_worker as implementation
from nemo_rl.utils.timer import Timer

pytestmark = pytest.mark.automodel


@pytest.fixture
def worker(monkeypatch):
    worker = object.__new__(implementation.AutomodelPolicyWorkerImpl)
    worker._train_step_state = None
    worker._train_step_commit_failed = False
    worker.lora_enabled = False
    worker.cfg = {
        "train_global_batch_size": 4,
        "train_micro_batch_size": 1,
        "dynamic_batching": {"enabled": False},
        "automodel_cfg": {},
    }
    worker.dp_size = 2
    worker.cp_size = 1
    worker.is_moe_model = False
    worker.enable_seq_packing = False
    worker.model = torch.nn.Linear(2, 1, bias=False)
    worker.optimizer = torch.optim.SGD(worker.model.parameters(), lr=0.1, momentum=0.9)
    worker.scheduler = torch.optim.lr_scheduler.StepLR(worker.optimizer, 1, gamma=0.5)
    worker.max_grad_norm = 1.0
    worker.device_mesh = worker.moe_mesh = worker.cp_mesh = worker.tp_mesh = None
    worker.pipeline = None
    worker.dp_mesh = Mock()
    worker.timer = Timer()
    worker.tokenizer = SimpleNamespace(pad_token_id=0)
    worker.sampling_params = worker._router_replay_gates = None
    worker._is_reward_model = False
    worker.allow_flash_attn_args = False
    worker.dtype = torch.float32
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    tensor_factory = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return tensor_factory(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(implementation, "check_sequence_dim", lambda data: (1, 2))
    monkeypatch.setattr(implementation, "LossPostProcessor", Mock())
    monkeypatch.setattr(
        implementation,
        "process_global_batch",
        lambda data, *a, **kw: {
            "batch": data,
            "global_valid_seqs": torch.tensor(4),
            "global_valid_toks": torch.tensor(8),
        },
    )
    monkeypatch.setattr(
        implementation, "get_microbatch_iterator", lambda *a, **kw: (None, 2)
    )

    def backward(**kwargs):
        for _ in range(2):
            loss = worker.model(torch.ones(1, 2)).sum() / 2
            loss.backward()
            yield loss, {"num_valid_samples": 1, "loss": loss.item()}

    monkeypatch.setattr(implementation, "automodel_forward_backward", backward)
    monkeypatch.setattr(
        implementation,
        "aggregate_training_statistics",
        lambda **kw: {
            "global_loss": torch.tensor(kw["losses"]),
            "grad_norm": None,
        },
    )
    monkeypatch.setattr(
        implementation,
        "scale_grads_and_clip_grad_norm",
        lambda max_norm, models, **kw: torch.nn.utils.clip_grad_norm_(
            models[0].parameters(), max_norm
        ),
    )
    return worker


def dispatch(worker):
    data = Mock(size=2)
    data.to.return_value = data
    worker.train_microbatch(data)


def test_pipeline_row_outputs_reach_replica_leader(worker, monkeypatch):
    """The first stage writes back token rows computed on the last stage."""
    worker.pipeline = SimpleNamespace(
        pp_microbatch_size=1,
        pp_batch_size=2,
        info=SimpleNamespace(has_last_stage=True),
        pp_mesh=Mock(),
    )
    monkeypatch.setattr(
        worker,
        "_plan_execution_batches",
        Mock(return_value=[SimpleNamespace(num_real_microbatches=2)]),
    )
    rows = [torch.tensor([-1.0]), torch.tensor([-2.0])]
    results = [
        (
            torch.tensor(1.0),
            {
                "num_valid_samples": 1,
                "loss": 1.0,
                ROW_OUTPUTS_KEY: {CURR_LOGPROBS_KEY: [row]},
            },
        )
        for row in rows
    ]
    monkeypatch.setattr(
        implementation, "pipeline_forward_backward", Mock(side_effect=[results, []])
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda group, rank: rank)
    sent = []

    def broadcast(payload, *, src, group):
        if worker.pipeline.info.has_last_stage:
            sent.extend(payload)
        else:
            payload[:] = sent

    monkeypatch.setattr(torch.distributed, "broadcast_object_list", broadcast)
    monkeypatch.setattr(implementation, "release_pipeline_runtime_state", Mock())
    data = Mock(size=2)
    data.to.return_value = data
    worker.begin_train_step(Mock())
    worker.train_microbatch(data)
    worker.abort_train_step()
    worker.pipeline.info.has_last_stage = False
    worker.begin_train_step(Mock())
    outputs = worker.train_microbatch(data)
    torch.testing.assert_close(outputs[CURR_LOGPROBS_KEY], rows)
    worker.abort_train_step()


def test_pipeline_parallel_full_batch_commit_abort_and_guards(worker, monkeypatch):
    worker.pipeline = SimpleNamespace(pp_microbatch_size=1, pp_batch_size=2)
    execution_batches = [SimpleNamespace(num_real_microbatches=2)]
    plan = Mock(return_value=execution_batches)
    monkeypatch.setattr(worker, "_plan_execution_batches", plan)

    def pp_backward(pipeline, batches, post_processing_fn, **kwargs):
        assert pipeline is worker.pipeline
        assert batches is execution_batches
        assert kwargs["num_global_batches"] == 1
        out = []
        for _ in range(2):
            loss = worker.model(torch.ones(1, 2)).sum() / 2
            loss.backward()
            out.append((loss, {"num_valid_samples": 1, "loss": loss.item()}))
        return out

    monkeypatch.setattr(implementation, "pipeline_forward_backward", pp_backward)
    broadcast = Mock(side_effect=lambda _pipeline, payload: payload)
    monkeypatch.setattr(implementation, "broadcast_object_from_last_stage", broadcast)
    release_pp = Mock()
    monkeypatch.setattr(implementation, "release_pipeline_runtime_state", release_pp)
    clip = Mock(wraps=implementation.scale_grads_and_clip_grad_norm)
    monkeypatch.setattr(implementation, "scale_grads_and_clip_grad_norm", clip)

    # Mismatched mbs is rejected at begin_train_step before opening state.
    with pytest.raises(ValueError, match="pp_microbatch_size|train_micro_batch_size"):
        worker.begin_train_step(Mock(), gbs=4, mbs=2)
    assert worker._train_step_state is None

    # Full-batch dispatch -> finish commits one step with PP grad clipping and metrics broadcast.
    before = worker.model.weight.detach().clone()
    worker.begin_train_step(Mock())
    dispatch(worker)
    plan.assert_called_once()
    broadcast.assert_called_once()
    result = worker.finish_train_step()
    assert clip.call_args.kwargs["pp_enabled"] is True
    assert clip.call_args.kwargs["pp_axis_name"] == "pp"
    torch.testing.assert_close(result["grad_norm"], torch.tensor(2.0).sqrt())
    assert not torch.equal(before, worker.model.weight)
    assert worker.scheduler.last_epoch == 1

    # Partial (streaming) dispatch is rejected under PP and marks step failed until abort.
    committed = worker.model.weight.detach().clone()
    worker.begin_train_step(Mock())
    partial = Mock(size=1)
    partial.to.return_value = partial
    with pytest.raises(
        NotImplementedError, match="SingleController streaming training"
    ):
        worker.train_microbatch(partial)
    worker.abort_train_step()
    release_pp.assert_called_once_with(worker.pipeline)
    torch.testing.assert_close(worker.model.weight, committed)
    assert worker.scheduler.last_epoch == 1

    # Full-batch dispatch -> abort discards gradients and releases pipeline runtime state.
    worker.begin_train_step(Mock())
    dispatch(worker)
    worker.abort_train_step()
    assert release_pp.call_count == 2
    torch.testing.assert_close(worker.model.weight, committed)
    assert worker.model.weight.grad is None
    assert worker.scheduler.last_epoch == 1


def test_single_commit_and_retained_gradients(worker):
    before = worker.model.weight.detach().clone()
    worker.begin_train_step(Mock())
    with pytest.raises(RuntimeError, match="already open"):
        worker.begin_train_step(Mock())
    with pytest.raises(RuntimeError, match="successfully completed"):
        worker.finish_train_step()
    dispatch(worker)
    with pytest.raises(RuntimeError, match="exactly one"):
        dispatch(worker)
    torch.testing.assert_close(before, worker.model.weight)
    torch.testing.assert_close(worker.model.weight.grad, torch.ones_like(before))
    assert worker.scheduler.last_epoch == 0
    worker.model.eval()
    result = worker.finish_train_step()
    torch.testing.assert_close(result["grad_norm"], torch.tensor(2.0).sqrt())
    assert worker.model.training
    assert worker.scheduler.last_epoch == 1
    assert worker.optimizer.param_groups[0]["lr"] == 0.05
    assert worker._train_step_state is None
    assert worker.model.weight.grad is None
    assert not torch.equal(before, worker.model.weight)
    with pytest.raises(RuntimeError, match="successfully completed"):
        worker.finish_train_step()


def test_expert_parallel_commit_and_abort(worker, monkeypatch):
    worker.moe_mesh = SimpleNamespace(mesh_dim_names=("ep", "ep_shard"))
    clip = Mock(wraps=implementation.scale_grads_and_clip_grad_norm)
    cleanup = Mock()
    monkeypatch.setattr(implementation, "scale_grads_and_clip_grad_norm", clip)
    monkeypatch.setattr(implementation, "release_moe_dispatcher_state", cleanup)
    worker.begin_train_step(Mock())
    dispatch(worker)
    worker.finish_train_step()
    assert clip.call_args.kwargs["moe_mesh"] is worker.moe_mesh
    assert clip.call_args.kwargs["ep_axis_name"] == "ep"
    cleanup.assert_called_once_with(worker.model)
    assert worker.scheduler.last_epoch == 1
    committed = worker.model.weight.detach().clone()
    worker.begin_train_step(Mock())
    dispatch(worker)
    worker.abort_train_step()
    torch.testing.assert_close(worker.model.weight, committed)
    assert worker.model.weight.grad is None
    assert worker.scheduler.last_epoch == 1
    assert cleanup.call_count == 2


def test_train_microbatch_returns_curr_logprobs_of_real_microbatches_only(
    worker, monkeypatch
):
    """Row outputs leave the metrics before aggregation; a padding microbatch adds none."""
    monkeypatch.setattr(
        implementation, "get_microbatch_iterator", lambda *a, **kw: (None, 1)
    )
    rows = [torch.tensor([-1.0, -2.0]), torch.tensor([-3.0])]

    def backward(**kwargs):
        for row in rows:
            loss = worker.model(torch.ones(1, 2)).sum() / 2
            loss.backward()
            yield (
                loss,
                {
                    "num_valid_samples": 1,
                    "loss": loss.item(),
                    ROW_OUTPUTS_KEY: {CURR_LOGPROBS_KEY: [row]},
                },
            )

    aggregated: list[list[dict[str, Any]]] = []

    def aggregate(**kw):
        aggregated.append(kw["all_mb_metrics"])
        return {"global_loss": torch.tensor(kw["losses"]), "grad_norm": None}

    monkeypatch.setattr(implementation, "automodel_forward_backward", backward)
    monkeypatch.setattr(implementation, "aggregate_training_statistics", aggregate)
    worker.begin_train_step(Mock())
    data = Mock(size=2)
    data.to.return_value = data

    row_outputs = worker.train_microbatch(data)

    # The second microbatch pads the iterator; only the first one's rows are real.
    assert list(row_outputs) == [CURR_LOGPROBS_KEY]
    assert len(row_outputs[CURR_LOGPROBS_KEY]) == 1
    torch.testing.assert_close(row_outputs[CURR_LOGPROBS_KEY][0], rows[0])
    state = worker._train_step_state
    metrics = aggregated[0] if aggregated else state.all_mb_metrics
    assert metrics and all(ROW_OUTPUTS_KEY not in m for m in metrics)
    worker.abort_train_step()


@pytest.mark.parametrize("backward", [False, True])
def test_abort_does_not_update(worker, backward):
    before = worker.model.weight.detach().clone()
    worker.begin_train_step(Mock())
    if backward:
        dispatch(worker)
    worker.abort_train_step()
    worker.abort_train_step()
    torch.testing.assert_close(before, worker.model.weight)
    assert worker.model.weight.grad is None
    assert not worker.optimizer.state
    assert worker.scheduler.last_epoch == 0
    worker.begin_train_step(Mock())
    worker.abort_train_step()


def _real_gate() -> Gate:
    config = MoEConfig(
        n_routed_experts=4,
        n_shared_experts=0,
        n_activated_experts=1,
        n_expert_groups=1,
        n_limited_groups=1,
        train_gate=True,
        gate_bias_update_factor=1e-3,
        aux_loss_coeff=0.0,
        score_func="sigmoid",
        route_scale=1.0,
        dim=2,
        inter_dim=4,
        moe_inter_dim=4,
        norm_topk_prob=False,
        dtype=torch.float32,
    )
    gate = Gate(config)
    with torch.no_grad():
        # Every token routes to expert 0, so the load and the bias update are fixed.
        gate.weight.copy_(
            torch.tensor([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        )
    return gate


def route(gate: Gate, tokens: int) -> None:
    gate(torch.ones(tokens, 2), torch.ones(tokens, dtype=torch.bool), None)


def test_dynamic_rejects_router_bias_updates_at_setup_and_step_start(
    worker: Any,
) -> None:
    worker.cfg["dynamic_batching"]["enabled"] = True
    worker.model.add_module("gate", _real_gate())
    with pytest.raises(ValueError, match="bias_update_factor"):
        worker.validate_sc_moe_gates()
    with pytest.raises(ValueError, match="bias_update_factor"):
        worker.begin_train_step(Mock())
    assert worker._train_step_state is None


def test_moe_abort_restores_router_load_and_finish_updates_bias_once(
    worker: Any,
) -> None:
    gate = _real_gate()
    worker.model.add_module("gate", gate)
    worker.model.update_moe_gate_bias = gate.update_bias
    worker.is_moe_model = True
    worker.model.train()

    # No load at begin: abort drops the load the step's forwards accumulated.
    worker.begin_train_step(Mock())
    assert gate._cumulative_expert_load is None
    route(gate, 3)
    assert gate._cumulative_expert_load is not None
    dispatch(worker)
    worker.abort_train_step()
    assert gate._cumulative_expert_load is None
    torch.testing.assert_close(gate.e_score_correction_bias, torch.zeros(4))

    # Finish sums the step's forwards and applies one sign(avg - load) update.
    worker.begin_train_step(Mock())
    route(gate, 3)
    route(gate, 5)
    torch.testing.assert_close(gate._cumulative_expert_load, torch.tensor([8, 0, 0, 0]))
    dispatch(worker)
    worker.model.eval()
    worker.finish_train_step()
    assert worker.optimizer.state  # The optimizer committed before the hook.
    assert gate._cumulative_expert_load is None
    committed = torch.tensor([-1.0, 1.0, 1.0, 1.0]) * 1e-3
    torch.testing.assert_close(gate.e_score_correction_bias, committed)

    # A load present at begin, and the committed bias, both survive an abort.
    route(gate, 2)
    worker.begin_train_step(Mock())
    route(gate, 4)
    dispatch(worker)
    worker.abort_train_step()
    torch.testing.assert_close(gate._cumulative_expert_load, torch.tensor([2, 0, 0, 0]))
    torch.testing.assert_close(gate.e_score_correction_bias, committed)


@pytest.mark.parametrize(
    "failure", ["clip", "optimizer", "gate_bias", "scheduler", "dispatcher"]
)
def test_failed_commit_requires_recovery(worker, monkeypatch, failure):
    worker.begin_train_step(Mock())
    dispatch(worker)
    failing_call = Mock(side_effect=RuntimeError("commit failed"))
    if failure == "clip":
        monkeypatch.setattr(
            implementation, "scale_grads_and_clip_grad_norm", failing_call
        )
    elif failure == "optimizer":
        monkeypatch.setattr(worker.optimizer, "step", failing_call)
    elif failure == "gate_bias":
        monkeypatch.setattr(worker, "_update_moe_gate_bias_if_supported", failing_call)
    elif failure == "scheduler":
        monkeypatch.setattr(worker.scheduler, "step", failing_call)
    else:
        monkeypatch.setattr(
            implementation, "release_moe_dispatcher_state", failing_call
        )
    with pytest.raises(RuntimeError, match="commit failed"):
        worker.finish_train_step()
    assert worker._train_step_state is None
    assert worker.model.weight.grad is None
    worker.abort_train_step()
    with pytest.raises(RuntimeError, match="restart the run"):
        worker.begin_train_step(Mock())


def test_cleanup_failure_after_update_requires_recovery(worker, monkeypatch):
    worker.begin_train_step(Mock())
    dispatch(worker)
    monkeypatch.setattr(
        worker.optimizer, "zero_grad", Mock(side_effect=RuntimeError("cleanup failed"))
    )
    with pytest.raises(RuntimeError, match="cleanup failed"):
        worker.finish_train_step()
    assert worker.scheduler.last_epoch == 1
    assert worker._train_step_state is None
    worker.abort_train_step()
    with pytest.raises(RuntimeError, match="restart the run"):
        worker.begin_train_step(Mock())


@pytest.mark.parametrize("gbs,mbs", [(0, 1), (4, 0), (3, 1), (4, 3)])
def test_invalid_sizes(worker, gbs, mbs):
    with pytest.raises(ValueError, match="divisible"):
        worker.begin_train_step(Mock(), gbs=gbs, mbs=mbs)
    assert worker._train_step_state is None


def test_dynamic_gbs6_dp2_mbs2_commits_once(worker):
    with pytest.raises(ValueError, match="DP size × MBS"):
        worker.begin_train_step(Mock(), gbs=6, mbs=2)
    worker.cfg["dynamic_batching"]["enabled"] = True
    worker.begin_train_step(Mock(), gbs=6, mbs=2)
    batch = Mock(size=3)
    batch.to.return_value = batch
    worker.train_microbatch(batch)
    assert worker._train_step_state.global_rows == 6
    assert worker.scheduler.last_epoch == 0
    worker.finish_train_step()
    assert worker.scheduler.last_epoch == 1


@pytest.mark.parametrize("gbs,mbs", [(0, 2), (6, 0), (5, 2)])
def test_dynamic_rejects_invalid_sizes(worker, gbs, mbs):
    worker.cfg["dynamic_batching"]["enabled"] = True
    with pytest.raises(ValueError, match="positive.*divisible"):
        worker.begin_train_step(Mock(), gbs=gbs, mbs=mbs)
    assert worker._train_step_state is None


@pytest.mark.parametrize("streaming", [False, True], ids=["full_batch", "streaming"])
@pytest.mark.parametrize("normalization", ["global_token_mean", "sequence_mean"])
@pytest.mark.parametrize("masked_prefix", [False, True])
@pytest.mark.parametrize("dynamic_gbs", [3, 4], ids=["complete", "dapo_tail"])
def test_dynamic_partitions_preserve_gradients_and_optimizer_state(
    worker, monkeypatch, streaming, normalization, masked_prefix, dynamic_gbs: int
):
    worker.dp_size = 1
    worker.cfg.update(
        sequence_packing={"enabled": False},
        automodel_cfg={"sequence_parallel": False},
    )
    monkeypatch.setattr(torch.Tensor, "cuda", lambda tensor: tensor)
    monkeypatch.setattr(BatchedDataDict, "to", lambda batch, *args: batch)
    monkeypatch.setattr(implementation, "process_global_batch", process_global_batch)
    monkeypatch.setattr(
        implementation, "get_microbatch_iterator", get_microbatch_iterator
    )

    fail_later = False
    executed_shapes: list[tuple[int, int]] = []

    def backward(*, data_iterator, global_valid_toks, global_valid_seqs, **kwargs):
        results = []
        for processed in data_iterator:
            if fail_later and executed_shapes:
                raise RuntimeError("later microbatch failed")
            rows, width = processed.processed_inputs.input_ids.shape
            executed_shapes.append((rows, width))
            batch = processed.data_dict
            tokens = batch["input_ids"].float() / 12
            features = torch.stack((tokens, tokens.square()), dim=-1)
            predictions = worker.model(features).squeeze(-1)
            token_losses = (predictions - 0.5).square() * batch["token_mask"]
            if normalization == "global_token_mean":
                loss = (
                    token_losses.sum(dim=1) * batch["sample_mask"]
                ).sum() / global_valid_toks
            else:
                loss = (
                    token_losses.sum(dim=1)
                    / batch["token_mask"].sum(dim=1).clamp_min(1)
                    * batch["sample_mask"]
                ).sum() / global_valid_seqs
            loss.backward()
            results.append(
                (
                    loss,
                    {
                        "num_valid_samples": batch["sample_mask"].sum().item(),
                        "loss": loss.item(),
                    },
                )
            )
        return results

    monkeypatch.setattr(implementation, "automodel_forward_backward", backward)
    batch = BatchedDataDict(
        input_ids=torch.arange(12)[None, :].expand(3, -1),
        input_lengths=torch.tensor([3, 7, 11]),
        token_mask=(
            (torch.arange(12)[None, :] < torch.tensor([3, 7, 11])[:, None])
            & (torch.arange(12)[None, :] > 0)
        ).float(),
        sample_mask=torch.tensor([0.0 if masked_prefix else 1.0, 0.0, 1.0]),
    )
    gradients = []
    original_clip = implementation.scale_grads_and_clip_grad_norm

    def capture_gradient(*args, **kwargs):
        gradients.append(worker.model.weight.grad.clone())
        return original_clip(*args, **kwargs)

    monkeypatch.setattr(
        implementation, "scale_grads_and_clip_grad_norm", capture_gradient
    )
    loss_fn = ClippedPGLossFn(ClippedPGLossConfig(normalization=normalization))
    initial = deepcopy(worker.model.state_dict())
    initial_optimizer = deepcopy(worker.optimizer.state_dict())
    initial_scheduler = deepcopy(worker.scheduler.state_dict())
    results = []
    for dynamic in (False, True):
        worker.model.load_state_dict(initial)
        worker.optimizer.load_state_dict(initial_optimizer)
        worker.scheduler.load_state_dict(initial_scheduler)
        worker.cfg["dynamic_batching"]["enabled"] = dynamic
        dispatches = (batch,)
        if dynamic:
            if streaming:
                dispatches = (batch.slice(0, 2), batch.slice(2, 3))
                for dispatch, width in zip(dispatches, (8, 12), strict=True):
                    dispatch.micro_batch_indices = [[[0, dispatch.size]]]
                    dispatch.micro_batch_lengths = [[width]]
            else:
                batch.micro_batch_indices = [[[0, 2], [2, 3]]]
                batch.micro_batch_lengths = [[8, 12]]
        # Compare an exhausted DAPO step against a fixed batch of only the accepted rows.
        worker.begin_train_step(
            loss_fn, gbs=dynamic_gbs if dynamic else batch.size, mbs=2 if dynamic else 1
        )
        if dynamic:
            executed_shapes.clear()
            fail_later = True
            with pytest.raises(RuntimeError, match="later microbatch failed"):
                for dispatch in dispatches:
                    worker.train_microbatch(dispatch)
            assert worker.model.weight.grad is not None
            torch.testing.assert_close(worker.model.state_dict(), initial)
            assert not worker.optimizer.state
            assert worker.scheduler.last_epoch == 0
            with pytest.raises(RuntimeError, match="no failure"):
                worker.finish_train_step()
            worker.abort_train_step()
            assert worker.model.weight.grad is None
            fail_later = False
            worker.begin_train_step(loss_fn, gbs=dynamic_gbs, mbs=2)
        executed_shapes.clear()
        for dispatch in dispatches:
            worker.train_microbatch(dispatch)
        torch.testing.assert_close(worker.model.state_dict(), initial)
        assert worker.scheduler.last_epoch == 0
        metrics = worker.finish_train_step()
        results.append(
            (
                gradients[-1],
                deepcopy(worker.model.state_dict()),
                deepcopy(worker.optimizer.state_dict()),
                metrics["global_loss"],
                metrics["grad_norm"],
            )
        )
        assert worker.scheduler.last_epoch == 1
        if dynamic:
            assert executed_shapes == [(2, 8), (1, 12)]
        else:
            assert executed_shapes == [(1, 12)] * 3
    torch.testing.assert_close(results[0], results[1], rtol=1e-6, atol=1e-7)


def test_dispatch_requires_begin(worker):
    with pytest.raises(RuntimeError, match="begin_train_step"):
        dispatch(worker)


@pytest.mark.parametrize("aux,bias", [(0.01, 0.0), (0.0, 0.001)])
def test_packed_router_rejection(worker, aux, bias):
    gate = _real_gate()
    gate.aux_loss_coeff, gate.bias_update_factor = aux, bias
    worker.model.add_module("gate", gate)
    with pytest.raises(ValueError, match="zero MoE router auxiliary"):
        worker.configure_sequence_packing()


def test_sequence_packing_rejects_native_qwen3_moe(worker):
    from nemo_automodel.components.models.qwen3_moe.model import Qwen3MoeForCausalLM

    model = Qwen3MoeForCausalLM.__new__(Qwen3MoeForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(model_type="qwen3_moe")
    worker.model = model
    with pytest.raises(ValueError, match="unsupported for native Qwen3 MoE"):
        worker.configure_sequence_packing()


def test_sequence_packing_rejects_native_qwen3_next(worker: Any) -> None:
    from nemo_automodel.components.models.qwen3_next.model import Qwen3NextForCausalLM

    model = Qwen3NextForCausalLM.__new__(Qwen3NextForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(model_type="qwen3_next")
    worker.model = model
    with pytest.raises(ValueError, match="unsupported for native Qwen3-Next"):
        worker.configure_sequence_packing()


@pytest.mark.parametrize(
    "minimum,maximum,dynamic,gbs,mbs",
    [
        (minimum, maximum, dynamic, 4, 1)
        for minimum, maximum in [(1, 2), (2, 3), (0, 0), (3, 3)]
        for dynamic in (False, True)
    ]
    + [(3, 3, False, 8, 2)],
)
def test_rejects_incomplete_or_unequal_dp_batch(
    worker: Any,
    monkeypatch: pytest.MonkeyPatch,
    minimum: int,
    maximum: int,
    dynamic: bool,
    gbs: int,
    mbs: int,
) -> None:
    worker.cfg["dynamic_batching"]["enabled"] = dynamic

    def reduce_sizes(sizes, **kwargs):
        sizes.copy_(torch.tensor([minimum, -maximum]))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_sizes)
    before = worker.model.weight.detach().clone()
    worker.begin_train_step(Mock(), gbs=gbs, mbs=mbs)
    with pytest.raises(ValueError, match="every DP rank"):
        worker.train_microbatch(Mock(size=minimum))
    with pytest.raises(RuntimeError, match="successfully completed"):
        worker.finish_train_step()
    worker.abort_train_step()
    torch.testing.assert_close(before, worker.model.weight)
    assert worker.model.weight.grad is None
    assert not worker.optimizer.state
    assert worker.scheduler.last_epoch == 0


@pytest.mark.parametrize("dynamic", [False, True])
def test_failed_backward_can_abort_and_start_again(worker, monkeypatch, dynamic):
    worker.cfg["dynamic_batching"]["enabled"] = dynamic
    original = implementation.automodel_forward_backward

    def fail_after_backward(**kwargs):
        worker.model(torch.ones(1, 2)).sum().backward()
        raise RuntimeError("backward failed")

    monkeypatch.setattr(
        implementation, "automodel_forward_backward", fail_after_backward
    )
    worker.begin_train_step(Mock())
    with pytest.raises(RuntimeError, match="backward failed"):
        dispatch(worker)
    with pytest.raises(RuntimeError, match="failed"):
        dispatch(worker)
    worker.abort_train_step()
    monkeypatch.setattr(implementation, "automodel_forward_backward", original)
    worker.begin_train_step(Mock())
    dispatch(worker)
    torch.testing.assert_close(
        worker.model.weight.grad, torch.ones_like(worker.model.weight)
    )
    worker.finish_train_step()


@pytest.mark.parametrize("dynamic", [False, True])
def test_full_batch_without_valid_tokens_cannot_commit(worker, monkeypatch, dynamic):
    worker.cfg["dynamic_batching"]["enabled"] = dynamic
    monkeypatch.setattr(
        implementation,
        "process_global_batch",
        lambda data, *args, **kwargs: {
            "batch": data,
            "global_valid_seqs": torch.tensor(0),
            "global_valid_toks": torch.tensor(0),
        },
    )
    before = worker.model.weight.detach().clone()
    worker.begin_train_step(Mock())
    with pytest.raises(ValueError, match="no valid response tokens"):
        dispatch(worker)
    with pytest.raises(RuntimeError, match="no failure"):
        worker.finish_train_step()
    worker.abort_train_step()
    torch.testing.assert_close(worker.model.weight, before)
    assert worker.scheduler.last_epoch == 0
    assert not worker.optimizer.state


def partial_batch(worker: Any, *, masked: bool = False) -> None:
    batch = BatchedDataDict(
        {
            "input_ids": torch.ones((1, 3), dtype=torch.int64),
            "sample_mask": torch.tensor([0.0 if masked else 1.0]),
            "token_mask": torch.tensor([[0.0, 1.0, 1.0]]),
        }
    )
    batch.to = lambda *args: batch
    worker.train_microbatch(batch)


def test_packed_finish_counts_filtered_rows(worker, monkeypatch):
    worker.enable_seq_packing = True
    monkeypatch.setattr(
        torch.distributed, "all_reduce", lambda tensor, **kw: tensor.mul_(2)
    )
    worker.begin_train_step(ClippedPGLossFn(ClippedPGLossConfig()))
    partial_batch(worker)
    monkeypatch.setattr(worker, "_is_replica_leader", lambda: True)
    worker.finish_train_step_presharded(skipped_rows=2)
    assert worker.scheduler.last_epoch == 1


@pytest.mark.parametrize(
    "second_dispatch,error,message",
    [
        (None, RuntimeError, "complete train batch"),
        ((2, 1), ValueError, "1 empty DP ranks"),
        ((3, 0), ValueError, "at most 4 samples per step"),
    ],
    ids=["incomplete_finish", "empty_rank", "cumulative_overflow"],
)
def test_packed_step_rejects_invalid_rows_and_can_abort(
    worker: Any,
    monkeypatch: pytest.MonkeyPatch,
    second_dispatch: tuple[int, int] | None,
    error: type[Exception],
    message: str,
) -> None:
    worker.enable_seq_packing = True
    reductions = iter([(2, 0)] + ([second_dispatch] if second_dispatch else []))

    def reduce_sizes(sizes: torch.Tensor, **kwargs: Any) -> None:
        assert sizes.tolist() == [1, 0]
        assert kwargs.get("op", torch.distributed.ReduceOp.SUM) == (
            torch.distributed.ReduceOp.SUM
        )
        sizes.copy_(torch.tensor(next(reductions)))

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_sizes)
    before = worker.model.weight.detach().clone()
    worker.begin_train_step(ClippedPGLossFn(ClippedPGLossConfig()))
    partial_batch(worker)
    assert worker._train_step_state.global_rows == 2
    assert worker.model.weight.grad is not None
    with pytest.raises(error, match=message):
        if second_dispatch is None:
            worker.finish_train_step()
        else:
            partial_batch(worker)
    assert worker._train_step_state.failed
    assert not worker.optimizer.state
    assert worker.scheduler.last_epoch == 0
    torch.testing.assert_close(worker.model.weight, before)
    worker.abort_train_step()
    assert worker._train_step_state is None
    assert worker.model.weight.grad is None
    worker.begin_train_step(Mock())
    worker.abort_train_step()


def test_sc_lora_rejects_dynamic_router_bias(
    worker: implementation.AutomodelPolicyWorkerImpl,
) -> None:
    worker.lora_enabled = True
    worker.model.add_module("gate", _real_gate())
    with pytest.raises(ValueError, match="gate_bias_update_factor=0"):
        worker.validate_sc_lora()


@pytest.mark.parametrize("is_tied", [True, False])
@pytest.mark.parametrize("composite", [False, True])
def test_sc_lora_checks_only_adapted_output_head(
    worker: implementation.AutomodelPolicyWorkerImpl, *, is_tied: bool, composite: bool
) -> None:
    if composite:
        config_cls = Gemma4Config if is_tied else Qwen3_5MoeConfig
        worker.model_config = config_cls(
            tie_word_embeddings=is_tied,
            text_config={"tie_word_embeddings": not is_tied},
        )
    else:
        worker.model_config = LlamaConfig(tie_word_embeddings=is_tied)
    worker.lora_enabled = True
    worker.model = torch.nn.Module()
    worker.model.config = worker.model_config
    worker.model.proj = torch.nn.Linear(2, 2)
    worker.model.lm_head = torch.nn.Linear(2, 4)
    apply_lora_to_linear_modules(worker.model, PeftConfig(target_modules=["proj"]))
    worker.validate_sc_lora()
    apply_lora_to_linear_modules(worker.model, PeftConfig(target_modules=["lm_head"]))
    if is_tied:
        with pytest.raises(ValueError, match="tied lm_head"):
            worker.validate_sc_lora()
    else:
        worker.validate_sc_lora()


@pytest.mark.parametrize("token_level", [True, False])
def test_streaming_retains_gradients_until_one_update(
    worker: Any, monkeypatch: pytest.MonkeyPatch, token_level: bool
) -> None:
    worker.begin_train_step(
        ClippedPGLossFn(
            ClippedPGLossConfig(
                normalization="global_token_mean" if token_level else "sequence_mean"
            )
        )
    )
    before = worker.model.weight.detach().clone()
    partial_batch(worker)
    first_grad = worker.model.weight.grad.clone()
    partial_batch(worker)
    torch.testing.assert_close(worker.model.weight.grad, first_grad * 2)
    torch.testing.assert_close(worker.model.weight, before)
    assert not worker.optimizer.state
    assert worker.scheduler.last_epoch == 0
    seen = []
    original_clip = implementation.scale_grads_and_clip_grad_norm

    def capture(*args, **kwargs):
        seen.append(worker.model.weight.grad.clone())
        return original_clip(*args, **kwargs)

    monkeypatch.setattr(implementation, "scale_grads_and_clip_grad_norm", capture)
    worker.finish_train_step()
    torch.testing.assert_close(seen[0], first_grad * 2 / (4 if token_level else 2))
    assert worker.scheduler.last_epoch == 1
    assert worker.model.weight.grad is None


@pytest.mark.parametrize("num_chunks", [1, 2])
def test_short_step_normalizes_only_accepted_tokens(
    worker: Any, num_chunks: int
) -> None:
    worker.cfg["train_global_batch_size"] = 8
    worker.max_grad_norm = 100.0
    before = worker.model.weight.detach().clone()
    worker.begin_train_step(
        ClippedPGLossFn(ClippedPGLossConfig(normalization="global_token_mean"))
    )
    for _ in range(num_chunks):
        partial_batch(worker)
        torch.testing.assert_close(worker.model.weight, before)
        assert not worker.optimizer.state
        assert worker.scheduler.last_epoch == 0
    numerator_gradient = worker.model.weight.grad.detach().clone()
    worker.finish_train_step()
    expected_gradient = numerator_gradient / (2 * num_chunks)
    torch.testing.assert_close(worker.model.weight, before - 0.1 * expected_gradient)
    torch.testing.assert_close(
        worker.optimizer.state[worker.model.weight]["momentum_buffer"],
        expected_gradient,
    )
    assert worker.scheduler.last_epoch == 1


def test_streaming_zero_tokens_requires_abort(worker: Any) -> None:
    worker.begin_train_step(ClippedPGLossFn(ClippedPGLossConfig()))
    partial_batch(worker, masked=True)
    with pytest.raises(ValueError, match="no valid response"):
        worker.finish_train_step()
    assert not worker.optimizer.state
    assert worker.scheduler.last_epoch == 0
    with pytest.raises(RuntimeError, match="failed"):
        partial_batch(worker)
    worker.abort_train_step()
    assert worker.model.weight.grad is None


def test_streaming_failure_after_successful_chunk_cannot_commit(
    worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker.cfg["train_global_batch_size"] = 6
    worker.begin_train_step(ClippedPGLossFn(ClippedPGLossConfig()))
    partial_batch(worker)
    monkeypatch.setattr(
        implementation,
        "automodel_forward_backward",
        Mock(side_effect=RuntimeError("chunk failed")),
    )
    with pytest.raises(RuntimeError, match="chunk failed"):
        partial_batch(worker)
    with pytest.raises(RuntimeError, match="no failure"):
        worker.finish_train_step()
    worker.abort_train_step()
    assert not worker.optimizer.state
    assert worker.model.weight.grad is None


def test_streaming_rejects_aux_before_forward(
    worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = object.__new__(Gate)
    torch.nn.Module.__init__(gate)
    gate._cumulative_expert_load = None
    gate.aux_loss_coeff = 0.01
    worker.model.add_module("gate", gate)
    with pytest.raises(ValueError, match="router_aux_loss_coef"):
        worker.validate_sc_moe_gates()
    forward = Mock()
    monkeypatch.setattr(implementation, "automodel_forward_backward", forward)
    worker.begin_train_step(ClippedPGLossFn(ClippedPGLossConfig()))
    with pytest.raises(ValueError, match="auxiliary loss"):
        partial_batch(worker)
    forward.assert_not_called()
    worker.abort_train_step()


def test_dynamic_begin_rejects_aux_loss_before_opening_step(worker: Any) -> None:
    worker.cfg["dynamic_batching"]["enabled"] = True
    gate = object.__new__(Gate)
    torch.nn.Module.__init__(gate)
    gate._cumulative_expert_load = None
    gate.aux_loss_coeff = 0.01
    worker.model.add_module("gate", gate)
    with pytest.raises(ValueError, match="auxiliary loss"):
        worker.begin_train_step(ClippedPGLossFn(ClippedPGLossConfig()))
    assert worker._train_step_state is None


@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_streaming_real_gate_bias_commits_once_and_abort_restores(
    worker: Any, monkeypatch: pytest.MonkeyPatch, activation_checkpointing: bool
) -> None:
    gate = Gate(
        MoEConfig(
            n_routed_experts=2,
            n_shared_experts=0,
            n_activated_experts=1,
            n_expert_groups=0,
            n_limited_groups=0,
            train_gate=True,
            gate_bias_update_factor=0.01,
            aux_loss_coeff=0.0,
            score_func="sigmoid",
            route_scale=1.0,
            dim=2,
            inter_dim=4,
            moe_inter_dim=4,
            norm_topk_prob=True,
            dtype=torch.float32,
        )
    )
    with torch.no_grad():
        gate.weight.copy_(torch.tensor([[1.0, 0.0], [-1.0, 0.0]]))
    worker.model.add_module("gate", gate)
    block = torch.nn.Module()
    block.moe = object.__new__(MoE)
    torch.nn.Module.__init__(block.moe)
    block.moe.gate = gate
    update = Mock(wraps=gate.update_bias)
    worker.model.update_moe_gate_bias = update

    def backward(**kwargs: Any) -> list[tuple[torch.Tensor, dict[str, Any]]]:
        def forward(inputs: torch.Tensor) -> torch.Tensor:
            weights, _, _ = gate(inputs, torch.ones(1, dtype=torch.bool), None)
            return worker.model(inputs).sum() + weights.sum()

        inputs = torch.ones(1, 2, requires_grad=True)
        if activation_checkpointing:
            loss = checkpoint(
                forward,
                inputs,
                use_reentrant=False,
                context_fn=_preserve_gate_load_during_recompute(block),
            )
        else:
            loss = forward(inputs)
        loss.backward()
        return [(loss, {"num_valid_samples": 1, "loss": loss.item()})]

    monkeypatch.setattr(implementation, "automodel_forward_backward", backward)
    worker.begin_train_step(ClippedPGLossFn(ClippedPGLossConfig()))
    partial_batch(worker)
    gate.eval()
    with torch.no_grad():
        gate(torch.ones(1, 2), torch.ones(1, dtype=torch.bool), None)
    torch.testing.assert_close(gate._cumulative_expert_load, torch.tensor([1, 0]))
    partial_batch(worker)
    torch.testing.assert_close(gate._cumulative_expert_load, torch.tensor([2, 0]))
    torch.testing.assert_close(gate.e_score_correction_bias, torch.zeros(2))
    worker.finish_train_step()
    update.assert_called_once()
    torch.testing.assert_close(
        gate.e_score_correction_bias, torch.tensor([-0.01, 0.01])
    )
    assert gate._cumulative_expert_load is None
    worker.begin_train_step(ClippedPGLossFn(ClippedPGLossConfig()))
    partial_batch(worker)
    worker.abort_train_step()
    torch.testing.assert_close(
        gate.e_score_correction_bias, torch.tensor([-0.01, 0.01])
    )
    assert gate._cumulative_expert_load is None
    update.assert_called_once()


def test_context_parallel_dp_scaling_and_replica_leader(
    worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker.dp_size = 2
    worker.cp_size = 2
    worker.cp_mesh = Mock()
    worker.moe_mesh = SimpleNamespace(mesh_dim_names=("ep", "ep_shard"))
    loss_post_processor_cls = Mock()
    forward = Mock(wraps=implementation.automodel_forward_backward)
    clip = Mock(wraps=implementation.scale_grads_and_clip_grad_norm)
    monkeypatch.setattr(implementation, "LossPostProcessor", loss_post_processor_cls)
    monkeypatch.setattr(implementation, "automodel_forward_backward", forward)
    monkeypatch.setattr(implementation, "scale_grads_and_clip_grad_norm", clip)

    def _mesh(cp_rank: int) -> dict[str, Any]:
        return {
            "tp": SimpleNamespace(get_local_rank=lambda: 0),
            "cp": SimpleNamespace(get_local_rank=lambda: cp_rank),
            "pp": SimpleNamespace(get_local_rank=lambda: 0),
        }

    worker.device_mesh = _mesh(cp_rank=0)
    worker.begin_train_step(Mock())
    dispatch(worker)
    leader_result = worker.finish_train_step_presharded()

    assert loss_post_processor_cls.call_args.kwargs["cp_mesh"] is worker.cp_mesh
    assert loss_post_processor_cls.call_args.kwargs["cp_size"] == 2
    assert forward.call_args.kwargs["cp_size"] == 2
    assert forward.call_args.kwargs["dp_size"] == 2
    assert clip.call_args.kwargs["dp_group_size"] == 4
    assert clip.call_args.kwargs["moe_mesh"] is worker.moe_mesh
    assert clip.call_args.kwargs["ep_axis_name"] == "ep"
    assert leader_result["is_replica_leader"] is True

    worker.device_mesh = _mesh(cp_rank=1)
    worker.begin_train_step(Mock())
    dispatch(worker)
    follower_result = worker.finish_train_step_presharded()
    assert follower_result["is_replica_leader"] is False


@pytest.mark.parametrize("token_level", [True, False])
def test_streaming_context_parallel_normalizes_and_cleans_up(
    worker: Any, monkeypatch: pytest.MonkeyPatch, token_level: bool
) -> None:
    worker.dp_size = 2
    worker.cp_size = 2
    worker.cp_mesh = Mock()
    worker.moe_mesh = SimpleNamespace(mesh_dim_names=("ep", "ep_shard"))
    worker.device_mesh = {
        "tp": SimpleNamespace(get_local_rank=lambda: 0),
        "cp": SimpleNamespace(get_local_rank=lambda: 0),
        "pp": SimpleNamespace(get_local_rank=lambda: 0),
    }
    cleanup = Mock()
    forward = Mock(wraps=implementation.automodel_forward_backward)
    monkeypatch.setattr(implementation, "release_moe_dispatcher_state", cleanup)
    monkeypatch.setattr(implementation, "automodel_forward_backward", forward)

    # Simulate dp_size=2 all_reduce (each DP rank has 2 seqs, 4 toks -> 4 seqs, 8 toks).
    def dp_all_reduce(tensor, **kwargs):
        assert kwargs.get("group") is worker.dp_mesh.get_group()
        if tensor.dtype == torch.float64:
            tensor.mul_(worker.dp_size)

    monkeypatch.setattr(torch.distributed, "all_reduce", dp_all_reduce)

    seen_grad = []
    clip_calls: list[dict[str, Any]] = []

    def clip_wrapper(max_norm, models, **kwargs):
        seen_grad.append(worker.model.weight.grad.clone())
        clip_calls.append(kwargs)
        return torch.nn.utils.clip_grad_norm_(models[0].parameters(), max_norm)

    monkeypatch.setattr(implementation, "scale_grads_and_clip_grad_norm", clip_wrapper)

    worker.begin_train_step(
        ClippedPGLossFn(
            ClippedPGLossConfig(
                normalization="global_token_mean" if token_level else "sequence_mean"
            )
        )
    )
    partial_batch(worker)
    first_grad = worker.model.weight.grad.clone()
    assert cleanup.call_count == 1
    partial_batch(worker)
    assert cleanup.call_count == 2
    torch.testing.assert_close(worker.model.weight.grad, first_grad * 2)

    result = worker.finish_train_step_presharded()
    # Global counts across DP=2: 8 tokens or 4 sequences.
    torch.testing.assert_close(seen_grad[0], first_grad * 2 / (8 if token_level else 4))
    assert forward.call_args.kwargs["cp_size"] == 2
    assert clip_calls[0]["dp_group_size"] == 4
    assert clip_calls[0]["ep_axis_name"] == "ep"
    assert cleanup.call_count == 3
    assert result["is_replica_leader"] is True
    assert worker.model.weight.grad is None
