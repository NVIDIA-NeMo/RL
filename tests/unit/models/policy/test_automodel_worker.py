# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import contextlib
import os
import pprint
import tempfile
import weakref
from collections.abc import Iterable, Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import ray
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from nemo_rl.algorithms.loss import ClippedPGLossConfig, ClippedPGLossFn, NLLLossFn
from nemo_rl.algorithms.loss.interfaces import LossFunction
from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.policy import AutomodelKwargs, PolicyConfig
from nemo_rl.models.policy.draft_config import DFlashDraftConfig
from nemo_rl.models.policy.lm_policy import Policy
from nemo_rl.utils.checkpoint import CheckpointManager
from nemo_rl.utils.flops_tracker import FLOPTracker, get_hf_config
from tests.unit.test_utils import SimpleLossFn, UnitSequenceLossFn

try:
    from nemo_automodel.components.moe.megatron.token_dispatcher import (
        MoEFlexTokenDispatcher,
    )

    import nemo_rl.models.policy.workers.automodel_policy_worker as worker_mod
    from nemo_rl.models.automodel.config import (
        ModelAndOptimizerState,
        RuntimeConfig,
    )
    from nemo_rl.models.policy.workers.automodel_policy_worker import (
        AutomodelPolicyWorkerImpl,
        _maybe_adapt_tensor_to_hf,
        automodel_lora_params_generator,
        automodel_params_generator,
    )

    NEMO_AUTOMODEL_AVAILABLE = True
except ImportError:
    NEMO_AUTOMODEL_AVAILABLE = False


def create_test_config(
    model_name: str,
    tp: int = 1,
    cp: int = 1,
    sp: bool = False,
    cpu_offload: bool = False,
    activation_checkpointing: bool = False,
    custom_parallel_plan: str | None = None,
    precision: str = "float32",
    expert_parallel_size: int = 1,
    sequence_packing_enabled: bool = False,
    automodel_kwargs: AutomodelKwargs | None = None,
    enable_loras: bool = False,
) -> PolicyConfig:
    config = {
        "model_name": model_name,
        "tokenizer": {"name": model_name},
        "generation_batch_size": 1,  # Small batch size for testing
        "train_global_batch_size": 4,
        "train_micro_batch_size": 1,
        "learning_rate": 5e-6,
        "logprob_batch_size": 1,
        "precision": precision,
        "offload_optimizer_for_logprob": False,
        "generation": {
            "backend": "hf",
            "lora_refit_mode": "merged",
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": None,
            "max_new_tokens": 16,  # Small number of tokens for testing
            "stop_token_ids": None,
            "stop_strings": None,
            "colocated": {
                "enabled": True,
                "resources": {
                    "gpus_per_node": None,
                    "num_nodes": None,
                },
            },
        },
        "automodel_cfg": {
            "enabled": True,
            "checkpoint": {
                "model_save_format": "safetensors",
                "save_consolidated": "false",
                "single_rank_consolidation": False,
                "consolidation_timeout_minutes": 30,
            },
            "cpu_offload": cpu_offload,
            "sequence_parallel": sp,
            "activation_checkpointing": activation_checkpointing,
            "tensor_parallel_size": tp,
            "context_parallel_size": cp,
            "pipeline_parallel_size": 1,
            "custom_parallel_plan": custom_parallel_plan,
            "expert_parallel_size": expert_parallel_size,
            "lora_cfg": {
                "enabled": enable_loras,
                "target_modules": [],
                "exclude_modules": [],
                "match_all_linear": True,
                "dim": 32,
                "alpha": 32,
                "dropout": 0.0,
                "dropout_position": "post",
                "lora_A_init": "xavier",
                "use_triton": True,
            },
        },
        "dynamic_batching": {
            "enabled": True,
            "train_mb_tokens": 128,
            "logprob_mb_tokens": 128,
            "sequence_length_round": 4,
        },
        "sequence_packing": {
            "enabled": sequence_packing_enabled,
            "train_mb_tokens": 128,
        },
        "optimizer": {
            "name": "torch.optim.AdamW",
            "kwargs": {
                "lr": 5e-6,
                "weight_decay": 0.01,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "foreach": False,
                "fused": False,
            },
        },
        "scheduler": {
            "name": "torch.optim.lr_scheduler.CosineAnnealingLR",
            "kwargs": {
                "T_max": 100,
            },
        },
        "max_grad_norm": 1.0,
    }
    if automodel_kwargs is not None:
        config["automodel_cfg"]["automodel_kwargs"] = automodel_kwargs
    return config


def update_lora_config(
    config: PolicyConfig,
    enabled: bool = True,
    target_modules: list[str] = [],
    exclude_modules: list[str] = [],
    match_all_linear: bool = True,
    dim: int = 32,
    alpha: int = 32,
    dropout: float = 0.0,
    dropout_position: str = "post",
    lora_A_init: str = "xavier",
    use_triton: bool = True,
):
    if enabled:
        config["automodel_cfg"]["checkpoint"]["model_save_format"] = "safetensors"

    config["automodel_cfg"]["lora_cfg"].update(
        {
            "enabled": enabled,
            "target_modules": target_modules,
            "exclude_modules": exclude_modules,
            "match_all_linear": match_all_linear,
            "dim": dim,
            "alpha": alpha,
            "dropout": dropout,
            "dropout_position": dropout_position,
            "lora_A_init": lora_A_init,
            "use_triton": use_triton,
        }
    )


def create_test_batch(
    batch_size: int = 8,
    seq_len: int = 128,
    vocab_size: int = 32000,
    mode: str = "train",
) -> BatchedDataDict:
    """Create a test batch for training or logprob computation."""
    torch.manual_seed(66)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    input_lengths = attention_mask.sum(dim=1).to(torch.int32)
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": input_lengths,
            "attention_mask": attention_mask,
            **(
                {
                    "labels": torch.randint(0, vocab_size, (batch_size, seq_len)),
                    "sample_mask": torch.ones(batch_size).cuda(),
                }
                if mode == "train"
                else {}
            ),
        }
    )
    data = data.to("cpu")
    return data


def calculate_token_logprobs(model_name: str, data: BatchedDataDict):
    data = data.to("cuda")
    input_ids = data["input_ids"]

    with torch.no_grad():
        # run the log prob of regular hf model here
        hf_model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map="cuda", torch_dtype=torch.float32
        )
        hf_model.eval()
        outputs = hf_model(**data)

    log_probs = torch.nn.functional.log_softmax(
        outputs.logits.to(torch.float32), dim=-1
    )
    next_tokens = input_ids[:, 1:]
    log_probs = log_probs[:, :-1]
    token_logprobs = log_probs.gather(dim=-1, index=next_tokens.unsqueeze(-1)).squeeze(
        -1
    )
    token_logprobs = torch.cat(
        [torch.zeros_like(token_logprobs[:, :1]), token_logprobs], dim=1
    ).cpu()

    data = data.to("cpu")
    return token_logprobs


class _FakeTrainableModel:
    def __init__(self):
        self.train_called = False
        self.eval_called = False

    def train(self):
        self.train_called = True

    def eval(self):
        self.eval_called = True


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_prepare_for_training_restores_optimizer(monkeypatch):
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    model = _FakeTrainableModel()
    restored_devices = []

    worker.model = model
    worker.optimizer = object()
    worker.cpu_offload = False
    worker.move_to_cuda = lambda model: model
    worker.move_optimizer_to_device = lambda device: restored_devices.append(device)

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    AutomodelPolicyWorkerImpl.prepare_for_training(worker)

    assert model.train_called
    assert restored_devices == ["cuda"]


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
@pytest.mark.parametrize("keep_train_buffers", [False, True])
def test_prepare_for_lp_inference_keep_train_buffers(monkeypatch, keep_train_buffers):
    """``keep_train_buffers`` suppresses the optimizer offload and nothing else.

    ``True`` is not reachable from an Automodel run today -- the split train API
    that leaves a step open (begin_train_step / train_microbatch /
    finish_train_step) exists only on the Megatron worker -- but the branch is
    here, so pin it: inverted, it would strand the optimizer on CPU for the rest
    of the step.
    """
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    model = _FakeTrainableModel()
    offloaded_devices = []

    worker.model = model
    worker.optimizer = object()
    worker.cpu_offload = False
    worker.offload_optimizer_for_logprob = True
    worker.move_to_cuda = lambda model: model
    worker.move_optimizer_to_device = lambda device: offloaded_devices.append(device)

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    # The allocator wake-up is a real ``.cuda()`` call; keep this test CPU-only.
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: MagicMock())

    AutomodelPolicyWorkerImpl.prepare_for_lp_inference(
        worker, keep_train_buffers=keep_train_buffers
    )

    assert model.eval_called
    assert offloaded_devices == ([] if keep_train_buffers else ["cpu"])


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
@pytest.mark.parametrize("entry", ["offload_before_refit", "offload_after_refit"])
def test_offload_releases_moe_dispatcher_state_before_empty_cache(monkeypatch, entry):
    """MoE dispatch state must be released before the allocator cache is emptied.

    Otherwise the recompute activations it keeps alive pin cached segments and
    colocated generation wakes up with too little free memory.
    """
    manager = SimpleNamespace(
        num_experts=8, token_probs=torch.rand(4, 8, requires_grad=True) * 1.0
    )
    dispatcher = MoEFlexTokenDispatcher.__new__(MoEFlexTokenDispatcher)
    dispatcher._comm_manager = manager
    experts = nn.Linear(2, 2)
    experts.token_dispatcher = dispatcher

    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.model = nn.Sequential(experts)
    worker.optimizer = None
    worker.pipeline = None
    worker.move_to_cpu = lambda model: model
    token_probs_at_empty_cache = []

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    # The allocator wake-up is a real ``.cuda()`` call; keep this test CPU-only.
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 0)
    monkeypatch.setattr(
        torch.cuda,
        "empty_cache",
        lambda: token_probs_at_empty_cache.append(manager.token_probs),
    )

    getattr(AutomodelPolicyWorkerImpl, entry)(worker)

    assert token_probs_at_empty_cache == [None]
    assert manager.num_experts == 8


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_update_moe_gate_bias_called_when_supported():
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.model = MagicMock()
    worker.model.update_moe_gate_bias = MagicMock()

    AutomodelPolicyWorkerImpl._update_moe_gate_bias_if_supported(worker)

    worker.model.update_moe_gate_bias.assert_called_once_with()


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_update_moe_gate_bias_noop_when_unsupported():
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    # A real module without the hook: getattr(..., None) must short-circuit so
    # models that do not expose update_moe_gate_bias are unaffected.
    worker.model = nn.Linear(1, 1)

    # Should be a no-op and must not raise.
    AutomodelPolicyWorkerImpl._update_moe_gate_bias_if_supported(worker)


def _draft_train_worker(monkeypatch, draft: DFlashDraftConfig):
    """A worker whose train() runs for real around recorders of what it delegates."""
    real_tensor = torch.tensor
    # train() puts the dataset size on CUDA; keep this test CPU-only.
    monkeypatch.setattr(
        torch,
        "tensor",
        lambda *args, device=None, **kwargs: real_tensor(*args, **kwargs),
    )
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)

    policy_param = nn.Parameter(torch.zeros(4))
    draft_params = [nn.Parameter(torch.zeros(4)), nn.Parameter(torch.ones(4))]
    rec = SimpleNamespace(
        draft_params=draft_params, draft_runtimes=[], draft_clips=[], steps=[]
    )

    optimizer = MagicMock(name="optimizer")
    optimizer.param_groups = [
        {"name": "policy", "params": [policy_param], "lr": 1.0e-6, "step": 3},
        {"name": "draft", "params": draft_params, "lr": 1.0e-4, "step": 3},
    ]

    def fused_adam_like_step():
        # TE FusedAdam advances every non-empty group's step, with or without grads.
        rec.steps.append(
            {
                group["name"]: [param.grad is not None for param in group["params"]]
                for group in optimizer.param_groups
            }
        )
        for group in optimizer.param_groups:
            group["step"] += 1

    optimizer.step.side_effect = fused_adam_like_step

    def make_loss_post_processor(loss_fn, *, draft_runtime):
        rec.draft_runtimes.append(draft_runtime)
        return SimpleNamespace(draft_runtime=draft_runtime)

    def forward_backward(data_iterator, loss_post_processor, **kwargs):
        policy_param.grad = torch.ones(4)
        if loss_post_processor.draft_runtime is not None:
            for param in draft_params:
                param.grad = torch.ones(4)
        return [(torch.tensor(0.5), {"num_valid_samples": 1, "loss": 0.5})]

    def clip_draft(max_grad_norm, models, **kwargs):
        rec.draft_clips.append(models)
        return 1.0

    def aggregate(**kwargs):
        rec.mb_metrics = kwargs["all_mb_metrics"]
        return {"global_loss": torch.tensor([0.5]), "grad_norm": kwargs["grad_norm"]}

    monkeypatch.setattr(
        worker_mod, "check_sequence_dim", lambda data, skip_keys=None: (1, None)
    )
    monkeypatch.setattr(
        worker_mod,
        "process_global_batch",
        lambda data, *args, **kwargs: {
            "batch": data,
            "global_valid_seqs": torch.tensor(1),
            "global_valid_toks": torch.tensor(2),
        },
    )
    monkeypatch.setattr(
        worker_mod, "get_microbatch_iterator", lambda *args, **kwargs: (iter([{}]), 1)
    )
    monkeypatch.setattr(
        worker_mod, "synchronize_tp_replica_gradients", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(worker_mod, "scale_grads_and_clip_grad_norm", clip_draft)
    monkeypatch.setattr(worker_mod, "aggregate_training_statistics", aggregate)

    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.cfg = {"train_global_batch_size": 1, "train_micro_batch_size": 1}
    worker.cfg["draft"] = draft
    worker.timer = MagicMock(name="timer")
    worker.dp_size, worker.cp_size = 1, 1
    worker.dp_mesh, worker.device_mesh = MagicMock(), MagicMock()
    worker.pipeline = None
    worker.tokenizer = SimpleNamespace(pad_token_id=0)
    worker.max_grad_norm, worker.dtype = 1.0, torch.bfloat16
    worker.model, worker.draft_model = MagicMock(name="model"), MagicMock(name="draft")
    worker.draft_runtime = SimpleNamespace(name="draft_runtime")
    worker.optimizer, worker.scheduler = optimizer, MagicMock(name="scheduler")
    worker._make_loss_post_processor = make_loss_post_processor
    worker._forward_backward = forward_backward
    worker._clip_policy_grad_norm = lambda: torch.tensor(1.0)
    worker._update_moe_gate_bias_if_supported = lambda: None

    data = MagicMock(name="data")
    data.size = 1
    data.to.return_value = data
    return worker, rec, data


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_train_holds_the_draft_on_updates_outside_its_duty_cycle(monkeypatch):
    draft = DFlashDraftConfig(
        enabled=True, model_name="draft", train_interval=4, train_burst=1
    )
    worker, rec, data = _draft_train_worker(monkeypatch, draft)
    for param in rec.draft_params:
        param.grad = torch.zeros(4)  # stale zero grads must not reach the step

    metrics = AutomodelPolicyWorkerImpl.train(worker, data, MagicMock(), draft_update=5)

    assert rec.draft_runtimes == [None]
    worker.draft_model.train.assert_not_called()
    assert rec.draft_clips == []
    assert rec.steps == [{"policy": [True], "draft": [False, False]}]
    assert [group["step"] for group in worker.optimizer.param_groups] == [4, 3]
    worker.scheduler.step.assert_called_once_with()
    assert "draft_grad_norm" not in metrics
    assert "draft_lr" in rec.mb_metrics[0]


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
@pytest.mark.parametrize(
    ("duty_cycle", "train_kwargs"),
    [({"train_interval": 4, "train_burst": 1}, {"draft_update": 8}), ({}, {})],
    ids=["training_update", "no_duty_cycle"],
)
def test_train_trains_the_draft_on_its_duty_cycle_updates(
    monkeypatch, duty_cycle, train_kwargs
):
    draft = DFlashDraftConfig(enabled=True, model_name="draft", **duty_cycle)
    worker, rec, data = _draft_train_worker(monkeypatch, draft)

    metrics = AutomodelPolicyWorkerImpl.train(worker, data, MagicMock(), **train_kwargs)

    assert rec.draft_runtimes == [worker.draft_runtime]
    worker.draft_model.train.assert_called_once_with()
    assert rec.draft_clips == [[worker.draft_model]]
    assert rec.steps == [{"policy": [True], "draft": [True, True]}]
    assert [group["step"] for group in worker.optimizer.param_groups] == [4, 4]
    assert metrics["draft_grad_norm"].item() == 1.0


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_train_refuses_a_draft_duty_cycle_without_an_update_index(monkeypatch):
    draft = DFlashDraftConfig(
        enabled=True, model_name="draft", train_interval=4, train_burst=1
    )
    worker, rec, data = _draft_train_worker(monkeypatch, draft)

    with pytest.raises(ValueError, match="draft_update"):
        AutomodelPolicyWorkerImpl.train(worker, data, MagicMock())

    assert rec.steps == []


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
@pytest.mark.parametrize("num_rows", [1, 2, 3])
def test_score_returns_one_score_per_row_including_single_row(monkeypatch, num_rows):
    """score() keeps the batch dim, even for the one-row batches SingleController sends.

    The real ScorePostProcessor already squeezes the reward head's size-1 dim; a
    second squeeze in score() turned a one-row batch into a 0-d tensor.
    """
    micro_batch_size = 2
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.pipeline = None
    worker.cfg = {"batch_size": micro_batch_size}
    worker.model = _FakeTrainableModel()
    worker.dp_mesh = MagicMock()
    worker.device_mesh = MagicMock()
    worker.cp_size = 1
    worker.tokenizer = SimpleNamespace(pad_token_id=0)
    worker.sampling_params = None
    worker._autocast_context = contextlib.nullcontext

    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda _name: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    monkeypatch.setattr(BatchedDataDict, "to", lambda self, _device: self)
    monkeypatch.setattr(worker_mod, "check_sequence_dim", lambda _data: (1, 4))
    # One microbatch per micro_batch_size rows; each carries its rows' ids.
    row_ids = torch.arange(num_rows)
    microbatches = [
        SimpleNamespace(processed_inputs=row_ids[start : start + micro_batch_size])
        for start in range(0, num_rows, micro_batch_size)
    ]
    monkeypatch.setattr(
        worker_mod,
        "get_microbatch_iterator",
        lambda *args, **kwargs: (iter(microbatches), len(microbatches)),
    )
    monkeypatch.setattr(
        worker_mod,
        "prepare_model_forward",
        lambda _model, ids, **kwargs: SimpleNamespace(
            model_context_factory=contextlib.nullcontext, ids=ids
        ),
    )

    def forward(*, prepared, post_processing_fn, **kwargs):
        # A reward head emits [rows, 1]; score each row with its id.
        logits = prepared.ids.to(torch.float32).unsqueeze(-1)
        return post_processing_fn(logits), {}, None

    monkeypatch.setattr(worker_mod, "forward_with_post_processing_fn", forward)

    data = BatchedDataDict(
        {
            "input_ids": torch.ones(num_rows, 4, dtype=torch.long),
            "input_lengths": torch.full((num_rows,), 4),
        }
    )
    out = AutomodelPolicyWorkerImpl.score(worker, data)

    assert out["scores"].shape == (num_rows,)
    assert out["scores"].dtype == torch.float32
    assert out["scores"].tolist() == row_ids.to(torch.float32).tolist()


@pytest.fixture
def two_gpu_virtual_cluster():
    cluster_name = "test"
    print(f"Creating virtual cluster '{cluster_name}'...")
    cluster = RayVirtualCluster(
        name=cluster_name,
        bundle_ct_per_node_list=[2],  # Use tp bundles, one per GPU
        use_gpus=True,
        num_gpus_per_node=2,  # Using tp GPUs
        max_colocated_worker_groups=1,  # Only one worker group
    )
    yield cluster
    print("Shutting down virtual cluster...")
    cluster.shutdown()


@pytest.mark.hf_gated
@pytest.mark.automodel
@pytest.mark.timeout(360)
@pytest.mark.parametrize("save_optimizer", [True, False])
def test_checkpoint_save_and_load(
    two_gpu_virtual_cluster,
    tiny_llama_model_path,
    save_optimizer,
):
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpointing_config = {
            "enabled": True,
            "checkpoint_dir": tmpdir,
            "metric_name": None,  # Save most recent checkpoints
            "higher_is_better": False,
            "keep_top_k": 2,
            "save_period": 30,
            "checkpoint_must_save_by": None,
            "save_optimizer": save_optimizer,
        }

        config = create_test_config(
            model_name=tiny_llama_model_path,
            tp=2,
            cp=1,
        )

        policy = Policy(
            tokenizer=get_tokenizer(config["tokenizer"]),
            config=config,
            init_optimizer=True,
            init_reference_model=False,
            cluster=two_gpu_virtual_cluster,
            name_prefix="lm_policy_checkpoint",
        )

        try:
            weights_path = os.path.join(tmpdir, "policy", "weights")
            optimizer_path = (
                os.path.join(tmpdir, "policy", "optimizer") if save_optimizer else None
            )

            # Save checkpoint
            policy.save_checkpoint(
                weights_path=weights_path,
                optimizer_path=optimizer_path,
                is_final_checkpoint=False,
            )
            policy.finalize_async_save()

            # Verify checkpoint files were created
            assert os.path.exists(weights_path), "Weights path should exist after save"

            # Load checkpoint into a new policy
            config2 = create_test_config(
                model_name=tiny_llama_model_path,
                tp=2,
                cp=1,
            )

            # Shutdown original policy first to free GPU memory
            policy.shutdown()
            policy = None

            # Check if the optimizer exists in the checkpoint
            weights_path, optimizer_path = CheckpointManager.get_resume_paths(tmpdir)
            if save_optimizer:
                assert optimizer_path is not None, "Optimizer path should not be None"
            else:
                assert optimizer_path is None, "Optimizer path should be None"

            policy2 = Policy(
                tokenizer=get_tokenizer(config2["tokenizer"]),
                config=config2,
                init_optimizer=True,
                init_reference_model=False,
                cluster=two_gpu_virtual_cluster,
                name_prefix="lm_policy_checkpoint_loaded",
                weights_path=weights_path,
                optimizer_path=optimizer_path,
            )

            # Verify policy was loaded successfully
            assert len(policy2.worker_group.workers) == 2
            worker_alive = ray.get(
                [w.is_alive.remote() for w in policy2.worker_group.workers]
            )
            assert all(worker_alive)

            policy2.shutdown()
        finally:
            if policy is not None:
                policy.shutdown()


@pytest.mark.hf_gated
@pytest.mark.automodel
@pytest.mark.timeout(360)
@pytest.mark.parametrize("precision", ["bfloat16", "float16"])
def test_mixed_precision_training_and_logprobs(
    two_gpu_virtual_cluster,
    tiny_llama_model_path,
    precision,
):
    config = create_test_config(
        model_name=tiny_llama_model_path,
        tp=2,
        cp=1,
        precision=precision,
    )

    policy = Policy(
        tokenizer=get_tokenizer(config["tokenizer"]),
        config=config,
        init_optimizer=True,
        init_reference_model=False,
        cluster=two_gpu_virtual_cluster,
        name_prefix=f"lm_policy_{precision}_mixed",
    )

    try:
        # --- Test Training ---
        train_data = create_test_batch(mode="train")
        loss_fn = SimpleLossFn()

        policy.prepare_for_training()
        results = policy.train(train_data, loss_fn)

        # Verify training completed successfully
        assert "loss" in results
        loss_tensor = results["loss"]
        assert not torch.isnan(loss_tensor).any(), (
            f"Loss should not be NaN with precision={precision}"
        )
        assert not torch.isinf(loss_tensor).any(), (
            f"Loss should not be Inf with precision={precision}"
        )
        # Loss is returned in float32 (reduced in float32 for numerical stability)
        assert loss_tensor.dtype == torch.float32, (
            f"Loss should be float32, got {loss_tensor.dtype}"
        )
        num_global_batches = train_data.size // config["train_global_batch_size"]
        scaled_metric_loss = sum(results["all_mb_metrics"]["loss"])
        torch.testing.assert_close(
            loss_tensor.sum(),
            torch.tensor(
                scaled_metric_loss * num_global_batches,
                dtype=loss_tensor.dtype,
            ),
            rtol=1e-4,
            atol=1e-5,
        )

        policy.finish_training()

        # --- Test Logprobs ---
        logprob_data = create_test_batch(mode="logprob")

        policy.prepare_for_lp_inference()
        logprobs = policy.get_logprobs(logprob_data)

        # Verify logprobs were computed successfully
        assert "logprobs" in logprobs
        logprobs_tensor = logprobs["logprobs"]
        assert logprobs_tensor.shape[0] == logprob_data.size
        assert not torch.isnan(logprobs_tensor).any(), (
            f"Logprobs should not be NaN with precision={precision}"
        )
        assert not torch.isinf(logprobs_tensor).any(), (
            f"Logprobs should not be Inf with precision={precision}"
        )
        # Logprobs are returned in float32 for numerical stability
        assert logprobs_tensor.dtype == torch.float32, (
            f"Logprobs should be float32 for numerical stability, got {logprobs_tensor.dtype}"
        )

        # Verify the configured precision by checking worker info
        worker_info = ray.get(policy.worker_group.workers[0].get_gpu_info.remote())
        assert worker_info is not None, "Should get worker info"
    finally:
        policy.shutdown()


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
class TestMaybeAdaptTensorToHF:
    """Tests for the _maybe_adapt_tensor_to_hf helper function."""

    def test_no_adapter_returns_single_tuple(self):
        """Test that when model has no adapter, returns single FQN-tensor tuple."""
        # Arrange
        model = nn.Linear(10, 10)
        fqn = "layer.weight"
        tensor = torch.randn(10, 10)

        # Act
        result = _maybe_adapt_tensor_to_hf(model, fqn, tensor)

        # Assert
        assert len(result) == 1, "Should return single tuple when no adapter"
        assert result[0][0] == fqn, "FQN should be unchanged"
        assert torch.equal(result[0][1], tensor), "Tensor should be unchanged"

    def test_adapter_converts_single_tensor(self):
        """Test that adapter is called when present on model."""
        # Arrange
        model = nn.Linear(10, 10)
        adapter_mock = Mock()
        adapter_mock.convert_single_tensor_to_hf.return_value = [
            ("adapted.weight", torch.randn(10, 10)),
            ("adapted.bias", torch.randn(10)),
        ]
        model.state_dict_adapter = adapter_mock

        fqn = "layer.weight"
        tensor = torch.randn(10, 10)

        # Act
        result = _maybe_adapt_tensor_to_hf(model, fqn, tensor)

        # Assert
        adapter_mock.convert_single_tensor_to_hf.assert_called_once_with(
            fqn,
            tensor,
            exclude_key_regex=r".*_extra_state.*",
            quantization=False,
        )
        assert len(result) == 2, "Should return multiple adapted tensors"
        assert result[0][0] == "adapted.weight"
        assert result[1][0] == "adapted.bias"

    def test_adapter_with_quantization_flag(self):
        """Test that quantization flag is passed to adapter correctly."""
        # Arrange
        model = nn.Linear(10, 10)
        adapter_mock = Mock()
        adapter_mock.convert_single_tensor_to_hf.return_value = [
            ("quantized.weight", torch.randn(10, 10))
        ]
        model.state_dict_adapter = adapter_mock

        fqn = "layer.weight"
        tensor = torch.randn(10, 10)

        # Act
        result = _maybe_adapt_tensor_to_hf(model, fqn, tensor, quantization=True)

        # Assert
        adapter_mock.convert_single_tensor_to_hf.assert_called_once_with(
            fqn,
            tensor,
            exclude_key_regex=r".*_extra_state.*",
            quantization=True,
        )
        assert len(result) == 1

    def test_adapter_excludes_extra_state_regex(self):
        """Test that _extra_state regex is always passed to exclude such tensors."""
        # Arrange
        model = nn.Linear(10, 10)
        adapter_mock = Mock()
        adapter_mock.convert_single_tensor_to_hf.return_value = []
        model.state_dict_adapter = adapter_mock

        fqn = "layer._extra_state"
        tensor = torch.randn(10)

        # Act
        _maybe_adapt_tensor_to_hf(model, fqn, tensor)

        # Assert
        adapter_mock.convert_single_tensor_to_hf.assert_called_once()
        call_kwargs = adapter_mock.convert_single_tensor_to_hf.call_args[1]
        assert call_kwargs["exclude_key_regex"] == r".*_extra_state.*", (
            "Should exclude extra_state tensors"
        )


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
class TestAutomodelParamsGenerator:
    """Tests for the automodel_params_generator helper function."""

    def test_refit_excludes_module_extra_state(self) -> None:
        class LinearWithExtraState(nn.Linear):
            def get_extra_state(self) -> torch.Tensor:
                return torch.empty(0, dtype=torch.uint8)

        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.model = nn.Sequential(LinearWithExtraState(2, 2, bias=False))
        worker.model.register_buffer("keep_extra_state", torch.ones(1))
        worker.draft_model = None
        worker.dtype = torch.bfloat16
        worker._weight_exporter = None
        worker.lora_enabled = False

        metadata = worker.prepare_refit_info()
        payload = dict(worker._refit_params_generator())
        assert payload.keys() == {"0.weight", "keep_extra_state"}
        assert metadata == {k: (v.shape, v.dtype) for k, v in payload.items()}

    def test_simple_model_yields_adapted_tensors(self):
        """Test that generator yields correct (name, tensor) pairs for a simple model."""
        # Arrange
        model = nn.Linear(10, 5)
        target_dtype = torch.float32

        # Act
        results = list(automodel_params_generator(model, target_dtype))

        # Assert
        assert len(results) == 2, "Linear layer should have weight and bias"
        names = [name for name, _ in results]
        assert "weight" in names
        assert "bias" in names

        # Check that tensors are in the correct dtype and contiguous
        for name, tensor in results:
            assert tensor.dtype == target_dtype, (
                f"Tensor {name} should be {target_dtype}"
            )
            assert tensor.is_contiguous(), f"Tensor {name} should be contiguous"

    def test_dtype_conversion(self):
        """Test that tensors are converted to target dtype."""
        # Arrange
        model = nn.Linear(10, 5)
        # Initialize with float32
        model = model.to(torch.float32)
        target_dtype = torch.bfloat16

        # Act
        results = list(automodel_params_generator(model, target_dtype))

        # Assert
        for name, tensor in results:
            assert tensor.dtype == target_dtype, (
                f"Tensor {name} should be converted to {target_dtype}"
            )

    def test_preserves_fp32_router_correction_bias(self):
        """FP32 MoE router state must not be downcast during refit."""

        class RouterModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer(
                    "e_score_correction_bias", torch.arange(4, dtype=torch.float32)
                )
                self.register_buffer(
                    "ordinary_buffer", torch.arange(4, dtype=torch.float32)
                )

        results = dict(automodel_params_generator(RouterModel(), torch.bfloat16))

        assert results["e_score_correction_bias"].dtype == torch.float32
        assert results["ordinary_buffer"].dtype == torch.bfloat16

    @staticmethod
    def _lora_block(seed: int = 0) -> nn.Module:
        from nemo_automodel.components._peft.lora import LinearLoRA

        torch.manual_seed(seed)
        block = nn.Module()
        block.proj = LinearLoRA(nn.Linear(8, 6, bias=False), dim=2, alpha=4)
        nn.init.normal_(block.proj.lora_B.weight)  # zero-initialized otherwise
        return block

    @staticmethod
    def _expected_merge(proj) -> torch.Tensor:
        w = proj.weight.detach().float()
        delta = (
            proj.lora_B.weight.detach().float() @ proj.lora_A.weight.detach().float()
        )
        return (w + proj.scale * delta).to(proj.weight.dtype)

    def test_merges_lora_inside_activation_checkpoint_wrapper(self):
        """Refit merges LoRA into the weights of activation-checkpointed blocks.

        ``CheckpointWrapper`` strips ``_checkpoint_wrapped_module.`` from
        ``state_dict()`` keys but not from ``named_modules()``, so a lookup keyed by
        raw module names misses every LoRA module inside a block and the refit
        streams the bare base weight.
        """
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            checkpoint_wrapper,
        )

        block = self._lora_block()
        model = nn.Module()
        model.layers = nn.ModuleList([checkpoint_wrapper(block)])
        expected = self._expected_merge(block.proj)

        results = dict(automodel_params_generator(model, torch.float32))

        assert set(results) == {"layers.0.proj.weight"}
        torch.testing.assert_close(results["layers.0.proj.weight"], expected)
        assert not torch.equal(
            results["layers.0.proj.weight"], block.proj.weight.detach()
        ), "refit tensor must not be the unmerged base weight"

    def test_raises_when_lora_module_has_no_state_dict_weight(self):
        """A LoRA module the merge cannot map to its weight would refit the base weight."""

        class RenamingWrapper(nn.Module):
            """Drops its ``inner.`` component from state_dict keys, like CheckpointWrapper."""

            def __init__(self, inner):
                super().__init__()
                self.inner = inner
                self._register_state_dict_hook(self._strip_inner)

            @staticmethod
            def _strip_inner(module, state_dict, prefix, local_metadata):
                inner = f"{prefix}inner."
                for key in [k for k in state_dict if k.startswith(inner)]:
                    state_dict[prefix + key[len(inner) :]] = state_dict.pop(key)

        model = nn.Module()
        model.block = RenamingWrapper(self._lora_block())

        with pytest.raises(RuntimeError, match="block.inner.proj"):
            list(automodel_params_generator(model, torch.float32))

    def test_bf16_lora_merge_matches_offline_fp32_merge(self):
        """The merged bf16 weight equals a single-rounded fp32 merge of the adapter.

        Computing ``B @ A`` and the sum in bf16 rounds twice and can differ from the
        offline merge (``W.float() + scale * B.float() @ A.float()``, cast once) by a
        bf16 ulp; the refit must serve exactly the weights a merged checkpoint has.
        """
        block = self._lora_block(seed=1).to(torch.bfloat16)
        model = nn.Module()
        model.layers = nn.ModuleList([block])
        expected = self._expected_merge(block.proj)

        results = dict(automodel_params_generator(model, torch.bfloat16))

        assert results["layers.0.proj.weight"].dtype == torch.bfloat16
        assert torch.equal(results["layers.0.proj.weight"], expected)

    def test_contiguous_output(self):
        """Test that output tensors are contiguous."""
        # Arrange
        model = nn.Linear(10, 5)
        target_dtype = torch.float32

        # Act
        results = list(automodel_params_generator(model, target_dtype))

        # Assert
        for name, tensor in results:
            assert tensor.is_contiguous(), f"Tensor {name} should be contiguous"

    def test_with_adapter_model(self):
        """Test that adapter is used when present on model."""
        # Arrange
        model = nn.Linear(10, 5)
        adapter_mock = Mock()
        # Mock adapter to return multiple tensors for a single input
        adapter_mock.convert_single_tensor_to_hf.return_value = [
            ("adapted.weight.1", torch.randn(5, 10)),
            ("adapted.weight.2", torch.randn(5, 10)),
        ]
        model.state_dict_adapter = adapter_mock
        target_dtype = torch.float32

        # Act
        results = list(automodel_params_generator(model, target_dtype))

        # Assert
        # Each state_dict entry (weight, bias) goes through adapter
        # Adapter returns 2 tensors for each, so we expect 4 total
        assert len(results) >= 4, "Should have adapted tensors from adapter"

        # Verify adapter was called
        assert adapter_mock.convert_single_tensor_to_hf.call_count >= 2

    def test_empty_model(self):
        """Test handling of model with no parameters."""
        # Arrange
        model = nn.Module()  # Empty module with no parameters
        target_dtype = torch.float32

        # Act
        results = list(automodel_params_generator(model, target_dtype))

        # Assert
        assert len(results) == 0, "Empty model should yield no parameters"

    def test_generator_is_iterable(self):
        """Test that automodel_params_generator returns an iterable generator."""
        # Arrange
        model = nn.Linear(10, 5)
        target_dtype = torch.float32

        # Act
        gen = automodel_params_generator(model, target_dtype)

        # Assert
        from collections.abc import Generator as ABCGenerator

        assert isinstance(gen, ABCGenerator), "Should return a generator"

        # Verify we can iterate over it
        results = list(gen)
        assert len(results) > 0, "Should yield at least one item"

    def test_multiple_layers(self):
        """Test generator with a more complex model with multiple layers."""
        # Arrange
        model = nn.Sequential(
            nn.Linear(10, 5),
            nn.ReLU(),
            nn.Linear(5, 2),
        )
        target_dtype = torch.float32

        # Act
        results = list(automodel_params_generator(model, target_dtype))

        # Assert
        # Should have 4 parameters: 2 weights + 2 biases from the Linear layers
        assert len(results) == 4, (
            "Sequential with 2 Linear layers should have 4 parameters"
        )

        # Check all tensors
        for name, tensor in results:
            assert tensor.dtype == target_dtype
            assert tensor.is_contiguous()


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
class TestAutomodelLoraParamsGenerator:
    class FactorizedModel(nn.Module):
        def __init__(self, *, incomplete: bool = False):
            super().__init__()
            self.layer = nn.Module()
            self.layer.base = nn.Linear(4, 4, bias=False)
            self.layer.lora_A = nn.Linear(4, 2, bias=False)
            if not incomplete:
                self.layer.lora_B = nn.Linear(2, 4, bias=False)
            self.layer.base.weight.requires_grad_(False)

    def test_yields_only_complete_factorized_adapter(self):
        model = self.FactorizedModel()

        tensors = dict(automodel_lora_params_generator(model, torch.bfloat16))

        assert set(tensors) == {"layer.lora_A.weight", "layer.lora_B.weight"}
        assert all(tensor.dtype == torch.bfloat16 for tensor in tensors.values())
        assert all(tensor.is_contiguous() for tensor in tensors.values())

    def test_accepts_activation_checkpoint_wrapped_parameter_names(self):
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
            checkpoint_wrapper,
        )

        model = self.FactorizedModel()
        model.layer = checkpoint_wrapper(model.layer)

        tensors = dict(automodel_lora_params_generator(model, torch.bfloat16))

        assert set(tensors) == {"layer.lora_A.weight", "layer.lora_B.weight"}

    def test_adapts_grouped_internal_factors_to_hf_pairs(self):
        from nemo_automodel.components.models.nemotron_v3.state_dict_adapter import (
            NemotronV3StateDictAdapter,
        )

        class GroupedFactorizedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([nn.Module()])
                self.model.layers[0].mixer = nn.Module()
                self.model.layers[0].mixer.experts = nn.Module()
                experts = self.model.layers[0].mixer.experts
                experts.lora_gate_and_up_A = nn.Parameter(torch.randn(2, 4, 2))
                experts.lora_gate_and_up_B = nn.Parameter(torch.randn(2, 2, 6))
                experts.lora_down_A = nn.Parameter(torch.randn(2, 6, 2))
                experts.lora_down_B = nn.Parameter(torch.randn(2, 2, 4))
                self.state_dict_adapter = NemotronV3StateDictAdapter(
                    config=MagicMock(),
                    moe_config=SimpleNamespace(
                        n_routed_experts=2,
                        moe_inter_dim=6,
                        expert_activation="relu2",
                    ),
                    backend=MagicMock(),
                )

        model = GroupedFactorizedModel()

        tensors = dict(automodel_lora_params_generator(model, torch.bfloat16))

        assert set(tensors) == {
            f"backbone.layers.0.mixer.experts.{expert_id}.{projection}.lora_{factor}.weight"
            for expert_id in range(2)
            for projection in ("up_proj", "down_proj")
            for factor in ("A", "B")
        }
        experts = model.model.layers[0].mixer.experts
        for expert_id in range(2):
            prefix = f"backbone.layers.0.mixer.experts.{expert_id}"
            expected = {
                f"{prefix}.up_proj.lora_A.weight": experts.lora_gate_and_up_A[
                    expert_id
                ].T,
                f"{prefix}.up_proj.lora_B.weight": experts.lora_gate_and_up_B[
                    expert_id
                ].T,
                f"{prefix}.down_proj.lora_A.weight": experts.lora_down_A[expert_id].T,
                f"{prefix}.down_proj.lora_B.weight": experts.lora_down_B[expert_id].T,
            }
            for name, expected_tensor in expected.items():
                torch.testing.assert_close(
                    tensors[name], expected_tensor.to(torch.bfloat16)
                )

            trainer_up_delta = (
                experts.lora_gate_and_up_A[expert_id]
                @ experts.lora_gate_and_up_B[expert_id]
            )
            # nn.Linear stores the transposed weight, so the PEFT/vLLM
            # update B @ A must equal the transpose of Automodel's A @ B.
            vllm_up_weight_delta = (
                experts.lora_gate_and_up_B[expert_id].T
                @ experts.lora_gate_and_up_A[expert_id].T
            )
            torch.testing.assert_close(
                vllm_up_weight_delta,
                trainer_up_delta.T,
            )

            trainer_down_delta = (
                experts.lora_down_A[expert_id] @ experts.lora_down_B[expert_id]
            )
            vllm_down_weight_delta = (
                experts.lora_down_B[expert_id].T @ experts.lora_down_A[expert_id].T
            )
            torch.testing.assert_close(
                vllm_down_weight_delta,
                trainer_down_delta.T,
            )
        assert all(tensor.dtype == torch.bfloat16 for tensor in tensors.values())
        assert all(tensor.is_contiguous() for tensor in tensors.values())

        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.model = model
        worker.pipeline = None
        worker._weight_exporter = None
        worker.dtype = torch.bfloat16
        worker.lora_enabled = True
        worker.lora_refit_mode = "native"
        refit_info = AutomodelPolicyWorkerImpl.prepare_refit_info(worker)

        assert refit_info == {
            name: (tensor.shape, tensor.dtype) for name, tensor in tensors.items()
        }

    def test_rejects_incomplete_factor_pair(self):
        model = self.FactorizedModel(incomplete=True)

        with pytest.raises(RuntimeError, match="complete A/B pairs"):
            list(automodel_lora_params_generator(model, torch.bfloat16))

    def test_rejects_non_lora_trainable_parameter(self):
        model = self.FactorizedModel()
        model.layer.base.weight.requires_grad_(True)

        with pytest.raises(RuntimeError, match="only LoRA A/B tensors"):
            list(automodel_lora_params_generator(model, torch.bfloat16))

    def test_rejects_dynamically_updated_router_buffer(self):
        model = self.FactorizedModel()
        model.router = nn.Module()
        model.router.bias_update_factor = 1e-3
        model.router.register_buffer(
            "e_score_correction_bias", torch.zeros(4, dtype=torch.float32)
        )

        with pytest.raises(RuntimeError, match="dynamically updated MoE router"):
            list(automodel_lora_params_generator(model, torch.bfloat16))

    def test_prepare_refit_info_contains_only_factor_metadata(self):
        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.model = self.FactorizedModel()
        worker.pipeline = None
        worker._weight_exporter = None
        worker.dtype = torch.bfloat16
        worker.lora_enabled = True
        worker.lora_refit_mode = "native"

        refit_info = AutomodelPolicyWorkerImpl.prepare_refit_info(worker)

        assert refit_info is not None
        assert set(refit_info) == {
            "layer.lora_A.weight",
            "layer.lora_B.weight",
        }
        assert all(dtype == torch.bfloat16 for _, dtype in refit_info.values())

    def test_ipc_producer_uses_worker_refit_generator(self, monkeypatch):
        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.model = self.FactorizedModel()
        worker.pipeline = None
        worker._weight_exporter = None
        worker.dtype = torch.bfloat16
        worker.lora_enabled = True
        worker.lora_refit_mode = "native"
        worker.cpu_offload = False
        worker.zmq_socket = object()
        worker.rank = 0
        worker.maybe_init_zmq = lambda: None
        sentinel = torch.ones(1)

        def refit_generator():
            yield "sentinel", sentinel

        stream_impl = MagicMock()
        worker._refit_params_generator = refit_generator
        monkeypatch.setattr(
            "nemo_rl.models.policy.utils.stream_weights_via_ipc_zmq_impl",
            stream_impl,
        )

        worker.stream_weights_via_ipc_zmq(buffer_size_bytes=128)

        assert list(stream_impl.call_args.kwargs["params_generator"]) == [
            ("sentinel", sentinel)
        ]

    def test_collective_producer_uses_worker_refit_generator(self, monkeypatch):
        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.model = self.FactorizedModel()
        worker.pipeline = None
        worker._weight_exporter = None
        worker.dtype = torch.bfloat16
        worker.lora_enabled = True
        worker.lora_refit_mode = "native"
        worker.cpu_offload = False
        worker.model_update_group = object()
        sentinel = torch.ones(1)

        def refit_generator():
            yield "sentinel", sentinel

        producer = MagicMock()
        worker._refit_params_generator = refit_generator
        monkeypatch.setattr(worker_mod, "packed_broadcast_producer", producer)

        worker._broadcast_weights_for_collective()

        assert list(producer.call_args.kwargs["iterator"]) == [("sentinel", sentinel)]

    @pytest.mark.parametrize(
        ("mode", "expected"), [("native", "lora"), ("merged", "full")]
    )
    def test_refit_params_generator_selects_by_mode(self, monkeypatch, mode, expected):
        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.model = self.FactorizedModel()
        worker.pipeline = None
        worker._weight_exporter = None
        worker.draft_model = None
        worker.dtype = torch.bfloat16
        worker.lora_enabled = True
        worker.lora_refit_mode = mode
        monkeypatch.setattr(
            worker_mod,
            "automodel_lora_params_generator",
            lambda *_: iter([("lora", torch.ones(1))]),
        )
        monkeypatch.setattr(
            worker_mod,
            "automodel_params_generator",
            lambda *_, **__: iter([("full", torch.ones(1))]),
        )

        assert [name for name, _ in worker._refit_params_generator()] == [expected]


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
class TestAutomodelSglangDistributedRefit:
    """Contract tests for AutomodelPolicyWorkerImpl.update_weights_to_sglang_distributed."""

    @staticmethod
    def _make_worker(*, rank: int, cpu_offload: bool = False):
        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.rank = rank
        worker.cpu_offload = cpu_offload
        worker.model = nn.Linear(2, 2, bias=False)
        worker.dtype = torch.bfloat16
        worker.draft_model = None
        worker._weight_exporter = None
        return worker

    def test_non_rank0_drains_collectives_without_retaining_weights(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pending = MagicMock()
        pending.wait.return_value = torch.ones(2, dtype=torch.bfloat16)

        def fake_iter_params(
            *, include_draft: bool
        ) -> Iterator[tuple[str, torch.Tensor]]:
            assert include_draft is False
            weight = torch.ones(2, dtype=torch.bfloat16)
            previous_weight = weakref.ref(weight)
            yield "first", weight
            del weight
            assert previous_weight() is None
            yield "second", pending

        follower = self._make_worker(rank=1)
        follower._iter_refit_params = fake_iter_params
        broadcast_mock = MagicMock()
        monkeypatch.setattr(
            worker_mod, "broadcast_hf_buckets_via_distributed_impl", broadcast_mock
        )
        follower.update_weights_to_sglang_distributed(
            rollout_engines=[MagicMock()],
            rollout_engine_lock=MagicMock(),
            buffer_size_bytes=1024,
            sglang_quantization_cfg={"scheme": "bf16"},
        )
        pending.wait.assert_called_once_with()
        broadcast_mock.assert_not_called()

    def test_rank0_broadcasts_versioned_buckets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_iter_params(
            *, include_draft: bool
        ) -> Iterator[tuple[str, torch.Tensor]]:
            assert include_draft is False
            yield "first", torch.ones(2, 2, dtype=torch.bfloat16)
            yield "second", torch.ones(2, 2, dtype=torch.bfloat16)

        leader = self._make_worker(rank=0)
        leader._iter_refit_params = fake_iter_params
        group = MagicMock(name="sglang_nccl_group")
        leader._refit_transport_state("sglang_dist").update(
            {"group_name": "nemo_rl_sglang", "group": group}
        )
        broadcast_mock = MagicMock()
        monkeypatch.setattr(
            worker_mod, "broadcast_hf_buckets_via_distributed_impl", broadcast_mock
        )
        engine = MagicMock()
        lock = MagicMock()
        for expected_version in (1, 2):
            leader.update_weights_to_sglang_distributed(
                rollout_engines=[engine],
                rollout_engine_lock=lock,
                buffer_size_bytes=8,
                sglang_quantization_cfg={"scheme": "bf16"},
            )
            broadcast = broadcast_mock.call_args.kwargs
            assert broadcast["weight_version"] == expected_version
            assert broadcast["group_name"] == "nemo_rl_sglang"
            assert broadcast["model_update_group"] is group
            buckets = broadcast["bucket_iterator"]
            assert [[name for name, _ in bucket] for bucket in buckets] == [
                ["first"],
                ["second"],
            ]

    def test_cpu_offload_restores_model_to_cpu_on_failure(self, monkeypatch):
        worker = self._make_worker(rank=0, cpu_offload=True)
        worker._refit_transport_state("sglang_dist").update(
            {"group_name": "nemo_rl_sglang", "group": MagicMock()}
        )
        worker._iter_refit_params = lambda *, include_draft: iter(
            [("w", torch.ones(2, dtype=torch.bfloat16))]
        )
        moves: list[str] = []
        worker.move_to_cuda = lambda m: (moves.append("cuda"), m)[1]
        worker.move_to_cpu = lambda m: (moves.append("cpu"), m)[1]
        monkeypatch.setattr(
            worker_mod,
            "broadcast_hf_buckets_via_distributed_impl",
            MagicMock(side_effect=RuntimeError("boom")),
        )

        with pytest.raises(RuntimeError, match="boom"):
            worker.update_weights_to_sglang_distributed(
                rollout_engines=[MagicMock()],
                rollout_engine_lock=MagicMock(),
                buffer_size_bytes=1024,
                sglang_quantization_cfg={"scheme": "bf16"},
            )
        assert moves == ["cuda", "cpu"]

    def test_validation_guards_fail_fast(self):
        worker = self._make_worker(rank=0)
        with pytest.raises(ValueError, match="does not match"):
            worker.update_weights_to_sglang_distributed(
                rollout_engines=[],
                rollout_engine_lock=MagicMock(),
                buffer_size_bytes=1024,
                target_precision="bf16",
                sglang_quantization_cfg={"scheme": "fp8"},
            )
        with pytest.raises(ValueError, match="only supports BF16"):
            worker.update_weights_to_sglang_distributed(
                rollout_engines=[],
                rollout_engine_lock=MagicMock(),
                buffer_size_bytes=1024,
                target_precision="fp8",
                sglang_quantization_cfg={"scheme": "fp8"},
            )
        with pytest.raises(
            RuntimeError, match="connect_sglang_rollout_engines_distributed"
        ):
            worker.update_weights_to_sglang_distributed(
                rollout_engines=[],
                rollout_engine_lock=MagicMock(),
                buffer_size_bytes=1024,
                sglang_quantization_cfg={"scheme": "bf16"},
            )


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_prepare_refit_info_preserves_fp32_router_correction_bias():
    """Refit metadata must match the FP32 router-bias payload dtype."""

    class RouterModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "e_score_correction_bias", torch.arange(4, dtype=torch.float32)
            )
            self.register_buffer(
                "ordinary_buffer", torch.arange(4, dtype=torch.float32)
            )

    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.model = RouterModel()
    worker.pipeline = None
    worker._weight_exporter = None
    worker.dtype = torch.bfloat16
    worker.draft_model = None
    worker.lora_enabled = False

    refit_info = AutomodelPolicyWorkerImpl.prepare_refit_info(worker)

    assert refit_info["e_score_correction_bias"][1] == torch.float32
    assert refit_info["ordinary_buffer"][1] == torch.bfloat16


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
@pytest.mark.parametrize("source_dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_refit_ssm_a_log_precision_and_metadata(source_dtype: torch.dtype) -> None:
    """Metadata and payload must preserve native FP32 A_log values through refit."""
    model = nn.Module()
    model.linear_attn = nn.Module()
    model.linear_attn.A_log = nn.Parameter(
        torch.tensor([0.123456, 0.876543], dtype=source_dtype)
    )
    model.linear_attn.dt_bias = nn.Parameter(torch.ones(2, dtype=torch.float32))
    expected_dtype = torch.float32 if source_dtype == torch.float32 else torch.bfloat16

    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.model = model
    worker.pipeline = None
    worker._weight_exporter = None
    worker.dtype = torch.bfloat16
    worker.draft_model = None
    worker.lora_enabled = False
    metadata = worker.prepare_refit_info()
    payload = dict(automodel_params_generator(model, worker.dtype))

    assert metadata["linear_attn.A_log"] == (torch.Size([2]), expected_dtype)
    assert payload["linear_attn.A_log"].dtype == expected_dtype
    torch.testing.assert_close(
        payload["linear_attn.A_log"],
        model.linear_attn.A_log.to(expected_dtype),
        rtol=0,
        atol=0,
    )
    if source_dtype == torch.float32:
        assert not torch.equal(
            payload["linear_attn.A_log"], model.linear_attn.A_log.bfloat16().float()
        )
    # dt_bias follows the inference model dtype; its contract differs from A_log.
    assert metadata["linear_attn.dt_bias"][1] == torch.bfloat16
    assert payload["linear_attn.dt_bias"].dtype == torch.bfloat16


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
@pytest.mark.parametrize(
    "leaf_name",
    ["hc_attn_base", "hc_attn_scale", "hc_ffn_base", "hc_ffn_scale"],
)
def test_refit_mhc_hyperconnection_fp32_precision_and_metadata(leaf_name: str) -> None:
    """Metadata and payload must preserve FP32 mHC hyper-connection parameters."""
    model = nn.Module()
    model.layer = nn.Module()
    setattr(
        model.layer,
        leaf_name,
        nn.Parameter(torch.tensor([0.123456, 0.876543, 1.000123], dtype=torch.float32)),
    )
    model.layer.ordinary = nn.Parameter(
        torch.tensor([0.123456, 0.876543], dtype=torch.float32)
    )

    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.model = model
    worker.pipeline = None
    worker._weight_exporter = None
    worker.dtype = torch.bfloat16
    worker.draft_model = None
    worker.lora_enabled = False
    metadata = worker.prepare_refit_info()
    payload = dict(automodel_params_generator(model, worker.dtype))

    fqn = f"layer.{leaf_name}"
    source_param = getattr(model.layer, leaf_name)
    assert metadata[fqn] == (torch.Size([3]), torch.float32)
    assert payload[fqn].dtype == torch.float32
    torch.testing.assert_close(payload[fqn], source_param, rtol=0, atol=0)
    assert not torch.equal(payload[fqn], source_param.bfloat16().float())
    assert metadata["layer.ordinary"][1] == torch.bfloat16
    assert payload["layer.ordinary"].dtype == torch.bfloat16


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
class TestAutocastContext:
    """Tests for the precision context retained by the policy worker."""

    def test_disabled_returns_noop_context(self):
        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.autocast_enabled = False

        with worker._autocast_context():
            assert not torch.is_autocast_enabled("cuda")

    @patch("nemo_rl.models.policy.workers.automodel_policy_worker.torch.autocast")
    def test_enabled_uses_worker_dtype(self, mock_autocast):
        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.autocast_enabled = True
        worker.dtype = torch.bfloat16
        expected_context = MagicMock()
        mock_autocast.return_value = expected_context

        result = worker._autocast_context()

        assert result is expected_context
        mock_autocast.assert_called_once_with(device_type="cuda", dtype=torch.bfloat16)


def _init_v2_worker_mocked(
    monkeypatch,
    *,
    init_reference_model,
    weights_path,
    optimizer_path,
    model_type=None,
):
    """Run AutomodelPolicyWorkerImpl.__init__ with all heavy deps mocked.

    Returns (worker, call_log, setup_mock, load_checkpoint_mock).
    """
    call_log = []

    monkeypatch.setattr(worker_mod, "apply_transformer_engine_patch", lambda: None)
    monkeypatch.setattr(worker_mod.ray, "get_gpu_ids", lambda: [0])
    monkeypatch.setattr(
        "nemo_rl.distributed.numa_utils.bind_to_gpu_numa", lambda gpu_id: None
    )
    monkeypatch.setattr(
        "nemo_rl.models.automodel.setup.get_tokenizer",
        lambda cfg, get_processor=False: MagicMock(name="tokenizer"),
    )

    # Unpacked as runtime config at the end of __init__.
    runtime_config = RuntimeConfig(
        model_class="model_class",
        model_config=SimpleNamespace(model_type=model_type),
        hf_config_overrides={},
        allow_flash_attn_args=False,
        attn_impl="attn_impl",
        dtype=None,
        enable_seq_packing=False,
        max_grad_norm=1.0,
        cpu_offload=False,
        offload_optimizer_for_logprob=False,
        is_generation_colocated=False,
        sampling_params=None,
        is_reward_model=False,
    )
    monkeypatch.setattr(
        worker_mod, "validate_and_prepare_config", lambda **kw: runtime_config
    )
    monkeypatch.setattr(worker_mod, "setup_distributed", lambda **kw: MagicMock())
    monkeypatch.setattr(worker_mod.torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(
        worker_mod, "maybe_preinit_nixl_checkpoint_engine", lambda cfg: None
    )

    load_checkpoint_mock = MagicMock(
        side_effect=lambda **kw: call_log.append("load_checkpoint")
    )

    def fake_init_checkpoint_manager(self, config_updates=None):
        self._test_checkpoint_config_updates = config_updates
        self.checkpoint_manager = MagicMock()
        self.checkpoint_manager.load_checkpoint = load_checkpoint_mock

    monkeypatch.setattr(
        AutomodelPolicyWorkerImpl,
        "_init_checkpoint_manager",
        fake_init_checkpoint_manager,
    )

    # Unpacked as model_and_optimizer_state.
    model_and_optimizer_state = ModelAndOptimizerState(
        model=MagicMock(name="model"),
        optimizer=MagicMock(name="optimizer"),
        scheduler=MagicMock(name="scheduler"),
        is_hf_model=False,
        is_moe_model=False,
        is_reward_model=False,
        model_class="model_class",
        model_config="model_config",
        peft_config=None,
        autocast_enabled=False,
    )
    setup_mock = MagicMock(
        side_effect=lambda **kw: (
            call_log.append("setup_model_and_optimizer"),
            model_and_optimizer_state,
        )[1]
    )
    monkeypatch.setattr(worker_mod, "setup_model_and_optimizer", setup_mock)

    ref_state = {"ref": "state"}
    monkeypatch.setattr(
        worker_mod,
        "setup_reference_model_state",
        lambda model, *, lora_enabled: (
            call_log.append("setup_reference_model_state"),
            ref_state,
        )[1],
    )

    config = {
        "model_name": "base-model",
        "tokenizer": {},
        "automodel_cfg": {
            "checkpoint": {
                "model_save_format": "safetensors",
                "save_consolidated": "false",
            },
        },
        "generation": {},
    }
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    AutomodelPolicyWorkerImpl.__init__(
        worker,
        config,
        weights_path=weights_path,
        optimizer_path=optimizer_path,
        init_optimizer=True,
        init_reference_model=init_reference_model,
    )
    return worker, call_log, setup_mock, load_checkpoint_mock


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
@pytest.mark.parametrize(
    ("model_type", "expected_async"),
    [("deepseek_v4", False), ("deepseek_v3", True)],
)
def test_scopes_synchronous_checkpointing_to_dsv4(
    monkeypatch, model_type, expected_async
):
    worker, *_ = _init_v2_worker_mocked(
        monkeypatch,
        init_reference_model=False,
        weights_path=None,
        optimizer_path=None,
        model_type=model_type,
    )

    assert worker._test_checkpoint_config_updates["is_async"] is expected_async


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_resume_with_reference_model_defers_checkpoint_load(monkeypatch):
    """On resume with a KL reference, the reference must be captured from base
    weights (checkpoint load deferred until after the capture)."""
    worker, call_log, setup_mock, load_mock = _init_v2_worker_mocked(
        monkeypatch,
        init_reference_model=True,
        weights_path="/ckpt/weights",
        optimizer_path="/ckpt/optim",
    )
    # (a) base weights used for setup: checkpoint paths not passed through.
    assert setup_mock.call_args.kwargs["weights_path"] is None
    assert setup_mock.call_args.kwargs["optimizer_path"] is None
    # (b) reference captured BEFORE the checkpoint load.
    assert call_log == [
        "setup_model_and_optimizer",
        "setup_reference_model_state",
        "load_checkpoint",
    ]
    assert worker.reference_model_state_dict == {"ref": "state"}
    # (c) checkpoint still loaded, with the original paths.
    assert load_mock.call_args.kwargs["weights_path"] == "/ckpt/weights"
    assert load_mock.call_args.kwargs["optimizer_path"] == "/ckpt/optim"
    assert load_mock.call_args.kwargs["model"] is worker.model
    assert load_mock.call_args.kwargs["optimizer"] is worker.optimizer


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_resume_without_reference_model_passes_paths_through(monkeypatch):
    worker, call_log, setup_mock, load_mock = _init_v2_worker_mocked(
        monkeypatch,
        init_reference_model=False,
        weights_path="/ckpt/weights",
        optimizer_path="/ckpt/optim",
    )
    assert setup_mock.call_args.kwargs["weights_path"] == "/ckpt/weights"
    assert setup_mock.call_args.kwargs["optimizer_path"] == "/ckpt/optim"
    load_mock.assert_not_called()
    assert worker.reference_model_state_dict is None


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_fresh_run_with_reference_model_does_not_defer(monkeypatch):
    worker, call_log, setup_mock, load_mock = _init_v2_worker_mocked(
        monkeypatch,
        init_reference_model=True,
        weights_path=None,
        optimizer_path=None,
    )
    assert setup_mock.call_args.kwargs["weights_path"] is None
    load_mock.assert_not_called()
    assert worker.reference_model_state_dict == {"ref": "state"}


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
@pytest.mark.parametrize("lora_enabled", [False, True], ids=["full", "lora"])
def test_reference_model_swap_copies_selected_state(
    monkeypatch: pytest.MonkeyPatch, lora_enabled: bool
) -> None:
    copied_keys: list[set[str]] = []

    def copy_to_cpu(
        state_items: Iterable[tuple[str, torch.Tensor]], *, pin_memory: bool
    ) -> dict[str, torch.Tensor]:
        snapshot = {
            name: value.to(device="cpu", copy=True) for name, value in state_items
        }
        copied_keys.append(set(snapshot))
        return snapshot

    monkeypatch.setattr(
        "nemo_rl.models.automodel.setup.get_cpu_state_dict", copy_to_cpu
    )
    monkeypatch.setattr(worker_mod, "get_cpu_state_dict", copy_to_cpu)

    model = nn.Module()
    model.weight = nn.Parameter(torch.tensor([1.0]), requires_grad=False)
    model.adapter = nn.Parameter(torch.tensor([2.0]))
    model.register_buffer("e_score_correction_bias", torch.tensor([3.0]))
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.model = model
    worker.lora_enabled = lora_enabled
    worker.sampling_params = None
    # The reference can contain nonzero donor adapters.
    worker.reference_model_state_dict = worker_mod.setup_reference_model_state(
        model, lora_enabled=lora_enabled
    )
    assert not worker.reference_model_state_dict["adapter"].requires_grad

    with torch.no_grad():
        if not lora_enabled:
            model.weight.fill_(11.0)
        model.adapter.fill_(12.0)
        model.e_score_correction_bias.fill_(13.0)
    frozen_version = model.weight._version

    with worker.use_reference_model():
        torch.testing.assert_close(model.weight, torch.tensor([1.0]))
        torch.testing.assert_close(model.adapter, torch.tensor([2.0]))
        torch.testing.assert_close(model.e_score_correction_bias, torch.tensor([3.0]))

    expected_keys = {"adapter", "e_score_correction_bias"}
    if lora_enabled:
        assert model.weight._version == frozen_version
    else:
        expected_keys.add("weight")
    assert copied_keys == [expected_keys, expected_keys]
    torch.testing.assert_close(
        model.weight, torch.tensor([1.0 if lora_enabled else 11.0])
    )
    torch.testing.assert_close(model.adapter, torch.tensor([12.0]))
    torch.testing.assert_close(model.e_score_correction_bias, torch.tensor([13.0]))


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_reference_model_swap_with_fsdp2_lora(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """The LoRA swap must load and restore real FSDP2 DTensor adapters."""
    import torch.distributed as dist
    from nemo_automodel.components._peft.lora import (
        PeftConfig,
        apply_lora_to_linear_modules,
    )
    from nemo_automodel.components.distributed.tensor_utils import (
        get_cpu_state_dict,
    )
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import DTensor

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 6, bias=False)
            self.lm_head = nn.Linear(6, 4, bias=False)
            self.register_buffer("e_score_correction_bias", torch.zeros(4))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.lm_head(self.proj(x)) + self.e_score_correction_bias

    def copy_to_cpu(
        state_items: Iterable[tuple[str, torch.Tensor]], *, pin_memory: bool
    ) -> dict[str, torch.Tensor]:
        # Pinned memory and the CUDA sync need a GPU; the DTensor copy is the real one.
        return get_cpu_state_dict(state_items, pin_memory=False)

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(
        "nemo_rl.models.automodel.setup.get_cpu_state_dict", copy_to_cpu
    )
    monkeypatch.setattr(worker_mod, "get_cpu_state_dict", copy_to_cpu)

    assert not dist.is_initialized()
    dist.init_process_group(
        "gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1
    )
    try:
        torch.manual_seed(0)
        model = TinyModel()
        apply_lora_to_linear_modules(
            model,
            PeftConfig(target_modules=["*proj", "*lm_head"], dim=2, alpha=4),
        )
        with torch.no_grad():
            # The reference can contain nonzero donor adapters.
            nn.init.normal_(model.proj.lora_B.weight)
            nn.init.normal_(model.lm_head.lora_B.weight)
        # Same layout as Automodel: each block is its own group, and the root group
        # (here lm_head) stays unsharded after a forward.
        mesh = init_device_mesh("cpu", (1,))
        fully_shard(model.proj, mesh=mesh)
        fully_shard(model, mesh=mesh, reshard_after_forward=False)

        worker = object.__new__(AutomodelPolicyWorkerImpl)
        worker.model = model
        worker.lora_enabled = True
        worker.sampling_params = None
        worker.reference_model_state_dict = worker_mod.setup_reference_model_state(
            model, lora_enabled=True
        )
        assert set(worker.reference_model_state_dict) == {
            "proj.lora_A.weight",
            "proj.lora_B.weight",
            "lm_head.lora_A.weight",
            "lm_head.lora_B.weight",
            "e_score_correction_bias",
        }

        x = torch.randn(3, 8)
        with torch.no_grad():
            reference_out = model(x).clone()
            # Move the adapters and the buffer, as training would.
            for name, value in model.state_dict(keep_vars=True).items():
                if name in worker.reference_model_state_dict:
                    local = value.to_local() if isinstance(value, DTensor) else value
                    local.detach().add_(0.5)
            policy_out = model(x).clone()
        assert not torch.allclose(reference_out, policy_out)

        with worker.use_reference_model():
            torch.testing.assert_close(model(x), reference_out)
        with torch.no_grad():
            torch.testing.assert_close(model(x), policy_out)
    finally:
        dist.destroy_process_group()


def _check_tq_coordinates(rank: int, world_size: int) -> None:
    from torch.distributed.device_mesh import init_device_mesh

    # PP=2, DP=1: both pipeline stages of the single DP rank are replicas.
    worker = object.__new__(AutomodelPolicyWorkerImpl)
    worker.device_mesh = init_device_mesh(
        "cuda",
        (2, 1, 1, 1, 1),
        mesh_dim_names=("pp", "dp_replicate", "dp_shard", "cp", "tp"),
    )
    coords = worker._local_coords()
    assert coords == {
        "tensor_parallel": 0,
        "context_parallel": 0,
        "pipeline_parallel": rank,
    }
    # Exactly one rank of the DP replica writes back to TQ.
    leaders = [None] * world_size
    torch.distributed.all_gather_object(leaders, worker._is_replica_leader())
    assert leaders == [True, False]
    replica_group = worker._get_replica_group()
    assert torch.distributed.get_process_group_ranks(replica_group) == [0, 1]


@pytest.mark.automodel
@pytest.mark.skipif(not NEMO_AUTOMODEL_AVAILABLE, reason="nemo_automodel not available")
def test_tq_coordinates_include_pipeline_stage(distributed_test_runner):
    distributed_test_runner(_check_tq_coordinates, world_size=2)


def _base_setup_impl(request, cluster):
    """Implementation for base setup - can be used with any cluster."""
    params = request.param if hasattr(request, "param") else None
    assert params is not None, "params is not set"

    mode = params["mode"]
    model_fixture_name = params["model_fixture_name"]
    specified_config = params["specified_config"]
    enable_loras = params["enable_loras"]
    lora_config = params["lora_config"]
    model_name = request.getfixturevalue(model_fixture_name)

    policy = None
    data = None
    loss_fn = None

    try:
        config = create_test_config(model_name, **specified_config)

        if enable_loras:
            update_lora_config(config, **lora_config)

        tokenizer = get_tokenizer(config["tokenizer"])
        print(f"Creating {mode} Policy with {specified_config}...")
        policy = Policy(
            cluster=cluster,
            config=config,
            tokenizer=tokenizer,
            init_reference_model=False,
        )
        print("Creating test batch...")
        data = create_test_batch(mode=mode)

        if mode == "train":
            # Create loss function
            loss_fn: LossFunction = SimpleLossFn()
            yield policy, data, loss_fn
        elif mode == "logprob":
            token_logprobs = calculate_token_logprobs(model_name, data)
            yield policy, data, token_logprobs

    finally:
        print("Cleaning up resources for test")
        if policy:
            policy.shutdown()


def _test_worker_training(policy, data, loss_fn):
    def verify_loss_tensor(loss_tensor):
        assert not torch.isnan(loss_tensor).any(), "Loss should not be NaN"
        assert not torch.isinf(loss_tensor).any(), "Loss should not be Inf"
        return loss_tensor

    # Verify resources were created properly
    assert policy is not None, "Training policy was not created properly"
    assert data is not None, "Test data was not created properly"
    assert loss_fn is not None, "Loss function was not created properly"

    # Call prepare_for_training if available
    print("\nPreparing for training...")
    policy.prepare_for_training()

    losses = []
    for steps in range(2):
        results = policy.train(data, loss_fn)

        # Verify results
        assert "loss" in results, "Training results should contain 'loss'"
        loss_tensor = results["loss"]
        verify_loss_tensor(loss_tensor)

        # global_loss reports the mathematical objective, not the DP/CP factor
        # applied only to compensate FSDP gradient averaging during backward.
        # all_mb_metrics are divided by num_global_batches in the worker, so
        # undo that scaling before comparing the two reporting paths.
        num_global_batches = loss_tensor.numel()
        scaled_metric_loss = sum(results["all_mb_metrics"]["loss"])
        torch.testing.assert_close(
            loss_tensor.sum(),
            loss_tensor.new_tensor(scaled_metric_loss * num_global_batches),
            rtol=1e-4,
            atol=1e-5,
        )
        losses.append(loss_tensor[-1].item())

        print(f"Training loss: {results['loss']}")

    policy.finish_training()

    # Verify loss changed between iterations (model parameters were updated)
    assert losses[0] > losses[-1], "Loss should decrease over training iterations"

    # Verify the train function returns the performance metrics

    if policy.flops_tracker is not None:
        assert "total_flops" in results and isinstance(
            results["total_flops"], (int, float)
        ), "training backend should report total_flops"
        assert results["total_flops"] > 0, "total_flops should be positive"
        assert "num_ranks" in results and isinstance(results["num_ranks"], int), (
            "training backend should report num_ranks"
        )
        assert results["num_ranks"] > 0, "num_ranks should be positive"

        # we don't always require theoretical_tflops since the data about the GPU
        # is not always available.
        if "theoretical_tflops" in results:
            assert isinstance(results["theoretical_tflops"], (int, float)), (
                "training backend should report theoretical_tflops"
            )
            assert results["theoretical_tflops"] > 0, (
                "theoretical_tflops should be positive"
            )


def _test_worker_logprob(policy, data, logprobs):
    # Verify resources were created properly assert policy is not None, "Policy was not created properly"
    assert data is not None, "Test data was not created properly"

    # Generate logprobs
    print("\nGenerating logprobs...")
    policy.prepare_for_lp_inference()
    policy_logprobs = policy.get_logprobs(data)["logprobs"]

    print("## MAX DIFF ###", torch.max(torch.abs(policy_logprobs - logprobs)))
    assert torch.allclose(policy_logprobs, logprobs), (
        f"max diff {torch.max(torch.abs(policy_logprobs - logprobs))}"
    )


@pytest.mark.hf_gated
class TestSingleGPUCluster:
    """Tests that run on a single GPU cluster."""

    @pytest.fixture(scope="class")
    def single_gpu_cluster(self):
        """Class-scoped single GPU virtual cluster fixture."""
        cluster_name = "test_single_gpu"
        print(f"Creating single GPU virtual cluster '{cluster_name}'...")
        cluster = RayVirtualCluster(
            name=cluster_name,
            bundle_ct_per_node_list=[1],  # Single GPU bundle
            use_gpus=True,
            num_gpus_per_node=1,  # Using 1 GPU
            max_colocated_worker_groups=1,  # Only one worker group
        )
        yield cluster
        print("Shutting down single GPU virtual cluster...")
        cluster.shutdown()

    @pytest.mark.timeout(360)
    @pytest.mark.automodel
    def test_single_gpu_training(self, single_gpu_cluster, tiny_llama_model_path):
        """Test Automodel training with a single GPU cluster (no parallelism)."""
        config = create_test_config(
            tiny_llama_model_path,
            tp=1,
            cp=1,
            sp=False,
            cpu_offload=False,
            activation_checkpointing=False,
        )
        tokenizer = get_tokenizer(config["tokenizer"])
        config["generation"] = configure_generation_config(
            config["generation"], tokenizer
        )

        print("Creating Policy with single GPU cluster...")
        policy = Policy(
            cluster=single_gpu_cluster,
            config=config,
            tokenizer=tokenizer,
            init_reference_model=False,
        )

        try:
            # Verify we have one worker
            assert len(policy.worker_group.workers) == 1, (
                "Should have 1 worker for single GPU"
            )

            # Check worker is alive
            worker_alive = ray.get(
                [w.is_alive.remote() for w in policy.worker_group.workers]
            )
            assert all(worker_alive), f"Worker is not alive: {worker_alive}"

            # Get GPU info to verify setup
            gpu_infos = ray.get(
                [w.get_gpu_info.remote() for w in policy.worker_group.workers]
            )
            assert len(gpu_infos) == 1, "Should have 1 GPU info"
            assert gpu_infos[0]["world_size"] == 1, (
                "World size should be 1 for single GPU"
            )
            assert gpu_infos[0]["rank"] == 0, "Rank should be 0 for single GPU"

            # Create test batch
            data = create_test_batch(mode="train")
            loss_fn = SimpleLossFn()

            # Test training
            policy.prepare_for_training()

            losses = []
            for step in range(2):
                results = policy.train(data, loss_fn)
                assert "loss" in results, "Training results should contain 'loss'"
                loss_tensor = results["loss"]
                assert not torch.isnan(loss_tensor).any(), "Loss should not be NaN"
                assert not torch.isinf(loss_tensor).any(), "Loss should not be Inf"
                losses.append(loss_tensor[-1].item())
                print(f"Step {step} - Training loss: {results['loss']}")

            policy.finish_training()

            # Verify loss changed (model was updated)
            assert losses[0] > losses[-1], (
                "Loss should decrease over training iterations"
            )

        finally:
            policy.shutdown()

    @pytest.mark.timeout(360)
    @pytest.mark.automodel
    def test_single_gpu_logprob(self, single_gpu_cluster, tiny_llama_model_path):
        """Test Automodel logprob computation with a single GPU cluster (no parallelism)."""
        config = create_test_config(
            tiny_llama_model_path,
            tp=1,
            cp=1,
            sp=False,
            cpu_offload=False,
            activation_checkpointing=False,
        )
        tokenizer = get_tokenizer(config["tokenizer"])
        config["generation"] = configure_generation_config(
            config["generation"], tokenizer
        )

        print("Creating Policy with single GPU cluster for logprob...")
        policy = Policy(
            cluster=single_gpu_cluster,
            config=config,
            tokenizer=tokenizer,
            init_reference_model=False,
        )

        try:
            # Verify we have one worker
            assert len(policy.worker_group.workers) == 1, (
                "Should have 1 worker for single GPU"
            )

            # Create test batch and compute reference logprobs
            data = create_test_batch(mode="logprob")
            expected_logprobs = calculate_token_logprobs(tiny_llama_model_path, data)

            # Test logprob computation
            policy.prepare_for_lp_inference()
            policy_logprobs = policy.get_logprobs(data)["logprobs"]

            max_diff = torch.max(torch.abs(policy_logprobs - expected_logprobs))
            print(f"Max logprob diff: {max_diff}")
            assert torch.allclose(policy_logprobs, expected_logprobs), (
                f"Logprobs should match reference. Max diff: {max_diff}"
            )

        finally:
            policy.shutdown()


@pytest.mark.hf_gated
class TestTwoGPUCluster:
    """Tests that run on a two GPU cluster."""

    @pytest.fixture(scope="class")
    def two_gpu_cluster(self):
        """Class-scoped two GPU virtual cluster fixture."""
        cluster_name = "test_two_gpu"
        print(f"Creating virtual cluster '{cluster_name}'...")
        cluster = RayVirtualCluster(
            name=cluster_name,
            bundle_ct_per_node_list=[2],  # Use tp bundles, one per GPU
            use_gpus=True,
            num_gpus_per_node=2,  # Using tp GPUs
            max_colocated_worker_groups=1,  # Only one worker group
        )
        yield cluster
        print("Shutting down virtual cluster...")
        cluster.shutdown()

    @pytest.fixture
    def policy_setup(self, request, two_gpu_cluster, tiny_llama_model_path):
        """Setup and teardown for policy tests - creates a virtual cluster and policy."""
        params = request.param if hasattr(request, "param") else {}
        enable_loras = params.get("enable_loras", False)

        config = create_test_config(tiny_llama_model_path, enable_loras=enable_loras)
        tokenizer = get_tokenizer(config["tokenizer"])
        config["generation"] = configure_generation_config(
            config["generation"], tokenizer
        )

        print("Creating Policy...")
        policy = Policy(cluster=two_gpu_cluster, config=config, tokenizer=tokenizer)

        yield policy

        print("Shutting down policy...")
        policy.shutdown()

    @pytest.fixture(
        params=[
            # model_fixture_name        tp cp  sp     cpu    act
            ("tiny_llama_model_path", 1, 1, False, False, False),
            ("tiny_llama_model_path", 1, 1, True, False, False),
            ("tiny_llama_model_path", 1, 1, False, True, False),
            ("tiny_llama_model_path", 1, 1, False, False, True),
            ("tiny_llama_model_path", 1, 2, False, False, False),
            ("tiny_qwen2_model_path", 1, 1, True, True, False),
            ("tiny_qwen2_model_path", 1, 1, True, False, True),
            ("tiny_qwen2_model_path", 1, 1, False, True, True),
            ("tiny_qwen2_model_path", 1, 1, True, True, True),
            ("tiny_qwen2_model_path", 1, 2, False, False, False),
            ("tiny_qwen3_model_path", 1, 1, True, True, False),
            ("tiny_qwen3_model_path", 1, 1, True, False, True),
            ("tiny_qwen3_model_path", 1, 1, False, True, True),
            ("tiny_qwen3_model_path", 1, 1, True, True, True),
            ("tiny_qwen3_model_path", 1, 2, False, False, False),
            (
                "tiny_gemma3_model_path",
                1,
                1,
                True,
                True,
                False,
            ),  # gemma3 doesn't support spda
            ("tiny_gemma3_model_path", 1, 1, True, False, True),
            ("tiny_gemma3_model_path", 1, 1, False, True, True),
            ("tiny_gemma3_model_path", 1, 1, True, True, True),
            # CP doesn't support gemma3 due to spda input has attent_mask != None.
            # Nemotron-H doesn't support SP https://github.com/NVIDIA-NeMo/RL/issues/881
            # ("tiny_nemotron5_h_model_path", 1, 1, True, True, False),
            # ("tiny_nemotron5_h_model_path", 1, 1, True, False, True),
            # ("tiny_nemotron5_h_model_path", 1, 1, True, True, True),
            # Disabled until https://github.com/NVIDIA-NeMo/RL/issues/4211 is fixed
            # ("tiny_nemotron5_h_model_path", 1, 1, False, False, False),
            # ("tiny_nemotron5_h_model_path", 1, 1, False, True, True),
            # nemotron5_h doesn't support cp
            # TP2, SP=True
            ("tiny_llama_model_path", 2, 1, True, False, False),
            ("tiny_qwen2_model_path", 2, 1, True, False, False),
        ]
    )
    def training_setup(self, request, two_gpu_cluster):
        """Setup and teardown specifically for training tests."""
        request.param = {
            "mode": "train",
            "enable_loras": False,
            "lora_config": None,
            "model_fixture_name": request.param[0],
            "specified_config": {
                "tp": request.param[1],
                "cp": request.param[2],
                "sp": request.param[3],
                "cpu_offload": request.param[4],
                "activation_checkpointing": request.param[5],
            },
        }
        yield from _base_setup_impl(request, two_gpu_cluster)

    @pytest.fixture(
        params=[
            # TP=2, CP=1
            ("tiny_qwen2_model_path", 2, 1, False, True, False),
            ("tiny_qwen2_model_path", 2, 1, False, False, False),
            ("tiny_llama_model_path", 2, 1, False, False, False),
            ("tiny_llama_model_path", 2, 1, False, True, False),
            ("tiny_llama_model_path", 2, 1, False, True, True),
            ("tiny_qwen3_model_path", 2, 1, False, True, False),
            ("tiny_qwen3_model_path", 2, 1, False, False, False),
            ("tiny_gemma3_model_path", 2, 1, False, True, False),
            ("tiny_gemma3_model_path", 2, 1, False, False, False),
            # TP=1, CP=2 — skipped: CP=2 hits Automodel redistribute assertion with transformers v5 (hemil)
            ("tiny_qwen2_model_path", 1, 2, False, True, False),
            ("tiny_qwen2_model_path", 1, 2, False, False, False),
            ("tiny_llama_model_path", 1, 2, False, False, False),
            ("tiny_llama_model_path", 1, 2, False, True, False),
            ("tiny_llama_model_path", 1, 2, False, True, True),
            ("tiny_qwen3_model_path", 1, 2, False, True, False),
            ("tiny_qwen3_model_path", 1, 2, False, False, False),
        ]
    )
    def logprob_setup(self, request, two_gpu_cluster):
        """Setup and teardown specifically for logprob tests."""
        request.param = {
            "mode": "logprob",
            "enable_loras": False,
            "lora_config": None,
            "model_fixture_name": request.param[0],
            "specified_config": {
                "tp": request.param[1],
                "cp": request.param[2],
                "sp": request.param[3],
                "cpu_offload": request.param[4],
                "activation_checkpointing": request.param[5],
            },
        }
        yield from _base_setup_impl(request, two_gpu_cluster)

    @pytest.fixture(
        params=[
            # model_name,             target_modules, exclude_modules, match_all_linear, dim,  alpha, dropout, dropout_position, lora_A_init, use_triton
            (
                "tiny_llama_model_path",
                [],
                [],
                True,
                16,
                32,
                0.0,
                "post",
                "xavier",
                True,
            ),
            ("tiny_qwen2_model_path", [], [], True, 32, 32, 0.0, "pre", "xavier", True),
            (
                "tiny_qwen2_model_path",
                ["q_proj", "k_proj", "*gate_proj*", "*up_proj*", "*down_proj*"],
                [],
                False,
                32,
                16,
                0.0,
                "post",
                "uniform",
                True,
            ),
            (
                "tiny_qwen2_model_path",
                [],
                ["q_proj", "k_proj"],
                False,
                32,
                16,
                0.0,
                "post",
                "uniform",
                True,
            ),
        ]
    )
    def training_with_lora_setup(self, request, two_gpu_cluster):
        """Setup and teardown specifically for training with lora tests."""
        request.param = {
            "mode": "train",
            "enable_loras": True,
            "model_fixture_name": request.param[0],
            "specified_config": {},
            "lora_config": {
                "target_modules": request.param[1],
                "exclude_modules": request.param[2],
                "match_all_linear": request.param[3],
                "dim": request.param[4],
                "alpha": request.param[5],
                "dropout": request.param[6],
                "dropout_position": request.param[7],
                "lora_A_init": request.param[8],
                "use_triton": request.param[9],
            },
        }
        yield from _base_setup_impl(request, two_gpu_cluster)

    @pytest.fixture(
        params=[
            # model_name,             target_modules, exclude_modules, match_all_linear, dim,  alpha, dropout, dropout_position, lora_A_init, use_triton
            (
                "tiny_llama_model_path",
                [],
                [],
                True,
                16,
                32,
                0.0,
                "post",
                "xavier",
                True,
            ),
            ("tiny_qwen2_model_path", [], [], True, 32, 32, 0.0, "pre", "xavier", True),
            (
                "tiny_qwen2_model_path",
                ["q_proj", "k_proj", "*gate_proj*", "*up_proj*", "*down_proj*"],
                [],
                False,
                32,
                16,
                0.0,
                "post",
                "uniform",
                True,
            ),
            (
                "tiny_qwen2_model_path",
                [],
                ["q_proj", "k_proj"],
                False,
                32,
                16,
                0.0,
                "post",
                "uniform",
                True,
            ),
        ]
    )
    def logprob_with_lora_setup(self, request, two_gpu_cluster):
        """Setup and teardown specifically for logprob with lora tests."""
        request.param = {
            "mode": "logprob",
            "enable_loras": True,
            "model_fixture_name": request.param[0],
            "specified_config": {},
            "lora_config": {
                "target_modules": request.param[1],
                "exclude_modules": request.param[2],
                "match_all_linear": request.param[3],
                "dim": request.param[4],
                "alpha": request.param[5],
                "dropout": request.param[6],
                "dropout_position": request.param[7],
                "lora_A_init": request.param[8],
                "use_triton": request.param[9],
            },
        }
        yield from _base_setup_impl(request, two_gpu_cluster)

    @pytest.mark.timeout(360)
    @pytest.mark.automodel
    @pytest.mark.parametrize(
        "policy_setup",
        [{"enable_loras": False}, {"enable_loras": True}],
        indirect=True,
    )
    def test_lm_policy_init(self, policy_setup, request):
        policy = policy_setup

        # Verify we have two workers, one per GPU
        assert len(policy.worker_group.workers) == 2, (
            "Should have 2 workers, one per GPU"
        )

        # Check workers are alive
        worker_alive = ray.get(
            [w.is_alive.remote() for w in policy.worker_group.workers]
        )
        assert all(worker_alive), f"Not all workers are alive: {worker_alive}"

        # Get GPU info from both workers to verify GPU usage
        print("\nGetting GPU information from workers...")
        gpu_infos = ray.get(
            [w.get_gpu_info.remote() for w in policy.worker_group.workers]
        )
        print("\nGPU Information:")
        for i, info in enumerate(gpu_infos):
            print(f"\nWorker {i} GPU Info:")
            pprint.pprint(info)

        # Check 1: Verify workers have different ranks
        gpu_ranks = [info["rank"] for info in gpu_infos]
        assert len(set(gpu_ranks)) == 2, f"Expected 2 different ranks, got {gpu_ranks}"
        assert set(gpu_ranks) == {0, 1}, f"Expected ranks 0 and 1, got {gpu_ranks}"

        # Check 2: Verify workers have different local_ranks
        local_ranks = [info["local_rank"] for info in gpu_infos]
        assert len(set(local_ranks)) == 2, (
            f"Expected 2 different local_ranks, got {local_ranks}"
        )
        assert set(local_ranks) == {0, 1}, (
            f"Expected local_ranks 0 and 1, got {local_ranks}"
        )

        # Check 3: Verify workers have different CUDA_VISIBLE_DEVICES
        cuda_visible_devices = [
            info["env_vars"].get("CUDA_VISIBLE_DEVICES") for info in gpu_infos
        ]
        assert len(set(cuda_visible_devices)) == 2, (
            f"Expected different CUDA_VISIBLE_DEVICES, got {cuda_visible_devices}"
        )

        # Check 4: Verify all workers report correct world_size
        for info in gpu_infos:
            assert info["world_size"] == 2, (
                f"Expected world_size=2, got {info['world_size']}"
            )
            assert info["env_vars"]["WORLD_SIZE"] == "2", (
                f"Expected WORLD_SIZE=2, got {info['env_vars']['WORLD_SIZE']}"
            )

        # Check 5: Verify GPU memory is allocated on both GPUs
        for info in gpu_infos:
            assert info["memory_allocated_mb"] > 10, (
                f"Not enough memory allocated on GPU for rank {info['rank']}: {info['memory_allocated_mb']:.2f} MB"
            )

        # Check 6: Verify model parameters are on CUDA devices for both workers
        for info in gpu_infos:
            param_sample = list(info["parameter_sample"].values())[0]
            assert "cuda" in param_sample["device"], (
                f"Parameter not on CUDA device: {param_sample['device']}"
            )

        # Check 8: Verify same model parameters are being tracked across workers
        param_names = [list(info["parameter_sample"].keys())[0] for info in gpu_infos]
        assert len(set(param_names)) == 1, (
            f"Workers are not tracking the same parameter: {param_names}"
        )

        # Check 9: Both workers should see their device as cuda:0 (correct distributed behavior)
        for info in gpu_infos:
            param_device = list(info["parameter_sample"].values())[0]["device"]
            assert param_device == "cuda:0", (
                f"Expected parameter device to be cuda:0, got {param_device}"
            )

        # Check 10: With LoRA on, base weights are frozen, so the first trainable param
        # is an adapter.
        lora_on = request.node.callspec.params["policy_setup"]["enable_loras"]
        assert (".lora_" in param_names[0]) == lora_on, param_names[0]

    @pytest.mark.timeout(360)
    @pytest.mark.automodel
    def test_worker_training(self, training_setup):
        policy, data, loss_fn = training_setup
        _test_worker_training(policy, data, loss_fn)

    @pytest.mark.timeout(360)
    @pytest.mark.automodel
    def test_worker_training_with_lora(self, training_with_lora_setup):
        policy, data, loss_fn = training_with_lora_setup
        _test_worker_training(policy, data, loss_fn)

    @pytest.mark.timeout(360)
    @pytest.mark.automodel
    def test_worker_logprob_tp2_or_cp2_matches_unsharded(self, logprob_setup):
        policy, data, logprobs = logprob_setup
        _test_worker_logprob(policy, data, logprobs)

    @pytest.mark.timeout(360)
    @pytest.mark.automodel
    def test_worker_logprob_with_lora(self, logprob_with_lora_setup):
        policy, data, logprobs = logprob_with_lora_setup
        _test_worker_logprob(policy, data, logprobs)

    @pytest.mark.automodel
    def test_tp_and_tied_model_with_custom_parallel_plan(
        self, two_gpu_cluster, tiny_llama_tied_model_path
    ):
        """Test that Automodel with a tp > 1 and a tied model with a custom parallel plan works."""
        from torch.distributed.tensor.parallel import ColwiseParallel
        from torch.distributed.tensor.placement_types import Replicate

        custom_parallel_plan = {
            "lm_head": ColwiseParallel(output_layouts=Replicate()),
            "model.embed_tokens": ColwiseParallel(output_layouts=Replicate()),
        }
        config = create_test_config(
            model_name=tiny_llama_tied_model_path,
            tp=2,
            cp=1,
            sp=False,
            cpu_offload=False,
            activation_checkpointing=False,
            custom_parallel_plan=custom_parallel_plan,
        )
        tokenizer = get_tokenizer(config["tokenizer"])

        policy = Policy(
            tokenizer=tokenizer,
            config=config,
            init_optimizer=False,
            init_reference_model=False,
            cluster=two_gpu_cluster,
        )

        # Verify that the model is parallelized as expected
        state_dict = ray.get(policy.worker_group.workers[0].return_state_dict.remote())
        total_shape = state_dict["lm_head.weight"].shape
        sharded_shape = state_dict["lm_head.weight"].to_local().shape
        assert total_shape[0] == sharded_shape[0], (
            "lm_head.weight should have the same number of rows"
        )
        assert total_shape[1] == sharded_shape[1] * 2, (
            "lm_head.weight should be sharded across 2 GPUs"
        )

        # Clean up
        policy.shutdown()

    @pytest.mark.timeout(180)
    @pytest.mark.parametrize("eval_mode", [False, True])
    def test_packed_dummy_batches_do_not_affect_metrics(
        self,
        two_gpu_cluster: RayVirtualCluster,
        tiny_llama_model_path: str,
        monkeypatch: pytest.MonkeyPatch,
        eval_mode: bool,
    ) -> None:
        """Uneven packed ranks must report only real samples across global batches."""
        config = create_test_config(tiny_llama_model_path)
        config["precision"] = "bfloat16"
        config["dynamic_batching"]["enabled"] = False
        config["make_sequence_length_divisible_by"] = 1
        config["sequence_packing"] = {
            "enabled": True,
            "train_mb_tokens": 128,
            "algorithm": "first_fit_decreasing",
        }
        tokenizer = get_tokenizer(config["tokenizer"])
        policy = Policy(
            cluster=two_gpu_cluster,
            config=config,
            tokenizer=tokenizer,
            init_reference_model=False,
        )
        try:
            # Two global batches, each with two long and two short sequences.
            # Pack each rank independently to exercise the worker's dummy path:
            # rank 0 has two real microbatches and rank 1 has one plus a dummy.
            data = create_test_batch(mode="train", batch_size=8, seq_len=128)
            data["input_lengths"] = torch.tensor([96, 96, 16, 16] * 2)
            packing_args = {
                **policy.sequence_packing_args,
                "max_tokens_per_microbatch": 128,
            }
            sharded_data = []
            for indices in ([0, 1, 4, 5], [2, 3, 6, 7]):
                rank_data = data.select_indices(indices)
                packed_shards, _ = rank_data.shard_by_batch_size(
                    shards=1, batch_size=2, sequence_packing_args=packing_args
                )
                sharded_data.extend(packed_shards)
            for batch_idx in range(2):
                counts = [
                    shard.get_batch(
                        batch_idx=batch_idx, batch_size=2
                    ).get_microbatch_iterator_for_packable_sequences_len()[0]
                    for shard in sharded_data
                ]
                assert counts == [2, 1]
            monkeypatch.setattr(
                policy, "_shard_for_train", lambda data, batch_size: sharded_data
            )

            policy.prepare_for_training()
            results = policy.train(data, UnitSequenceLossFn(), eval_mode=eval_mode)

            # Each global batch has mean sequence loss 1, irrespective of dummies.
            torch.testing.assert_close(results["loss"], torch.ones(2))
            metrics = results["all_mb_metrics"]
            assert len(metrics["loss"]) == 6
            assert sum(metrics["loss"]) == pytest.approx(1.0)
            assert sum(metrics["num_valid_samples"]) == pytest.approx(4.0)
        finally:
            policy.shutdown()

    @pytest.mark.timeout(180)
    def test_loss_independent_of_microbatch_size_two_gpus(
        self, two_gpu_cluster, tiny_llama_model_path
    ):
        """Tests that changing microbatch size while keeping global batch size constant does not affect loss values in Automodel."""
        # Create test batch with global batch size of 8
        global_batch_size = 8
        seq_len = 128
        vocab_size = 32000

        # Create test input_ids and attention_mask
        input_ids = torch.randint(0, vocab_size, (global_batch_size, seq_len))
        attention_mask = torch.ones(global_batch_size, seq_len)
        input_lengths = attention_mask.sum(dim=1).to(torch.int32)

        # Create data dictionary
        data = BatchedDataDict(
            {
                "input_ids": input_ids,
                "input_lengths": input_lengths,
                "attention_mask": attention_mask,
                "token_mask": torch.triu(
                    torch.ones(global_batch_size, seq_len), diagonal=1
                ),  # give different examples different numbers of valid tokens
                "sample_mask": torch.ones((global_batch_size,)),
                "labels": torch.randint(0, vocab_size, (global_batch_size, seq_len)),
                "num_valid_tokens_in_batch": torch.tensor(
                    [seq_len] * global_batch_size, dtype=torch.float32
                ),
                "advantages": torch.randn(global_batch_size, seq_len),
                "prev_logprobs": torch.randn(global_batch_size, seq_len),
                "reference_policy_logprobs": torch.randn(global_batch_size, seq_len),
                "generation_logprobs": torch.randn(global_batch_size, seq_len),
            }
        )

        # Test with mbs=1, 2 microbatches per GPU
        config = create_test_config(tiny_llama_model_path)
        tokenizer = get_tokenizer(config["tokenizer"])

        print("Creating training Policy with mbs=1...")
        policy_mbs1 = Policy(
            cluster=two_gpu_cluster,
            config=config,
            init_reference_model=False,
            tokenizer=tokenizer,
        )

        # Test NLLLossFn and ClippedPGLossFn with mbs=1
        nll_loss_fn = NLLLossFn()
        pg_loss_fn = ClippedPGLossFn(
            ClippedPGLossConfig(reference_policy_kl_penalty=0.1)
        )

        policy_mbs1.prepare_for_training()
        mbs1_nll_results = policy_mbs1.train(data, nll_loss_fn)
        mbs1_nll_loss = mbs1_nll_results["loss"]

        mbs1_pg_results = policy_mbs1.train(data, pg_loss_fn)
        mbs1_pg_loss = mbs1_pg_results["loss"]

        policy_mbs1.worker_group.shutdown()

        # Test with mbs=2, 1 microbatch per GPU
        config = create_test_config(tiny_llama_model_path)
        config["train_micro_batch_size"] = 2
        config["generation"] = configure_generation_config(
            config["generation"], tokenizer
        )

        print("Creating training Policy with mbs=2...")
        policy_mbs2 = Policy(
            cluster=two_gpu_cluster,
            config=config,
            init_reference_model=False,
            tokenizer=tokenizer,
        )

        # Test NLLLossFn and ClippedPGLossFn with mbs=2
        policy_mbs2.prepare_for_training()
        mbs2_nll_results = policy_mbs2.train(data, nll_loss_fn)
        mbs2_nll_loss = mbs2_nll_results["loss"]

        mbs2_pg_results = policy_mbs2.train(data, pg_loss_fn)
        mbs2_pg_loss = mbs2_pg_results["loss"]

        # Verify both loss functions are independent of microbatch size
        torch.testing.assert_close(mbs1_nll_loss, mbs2_nll_loss, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(mbs1_pg_loss, mbs2_pg_loss, rtol=1e-5, atol=1e-5)

        policy_mbs2.worker_group.shutdown()

    @pytest.mark.timeout(300)
    @pytest.mark.automodel
    def test_policy_flops_range_check(self, tiny_llama_model_path, two_gpu_cluster):
        """Test that the returned FLOPS is within a reasonable range using the Automodel backend.

        Performs 2 warmup iterations and checks FLOPS for the next 3 iterations.
        """
        batch_size = 8
        seq_len = 128
        vocab_size = 32000

        config = create_test_config(tiny_llama_model_path)

        # Update config for FLOPS testing with larger batch and sequence length
        config["train_global_batch_size"] = batch_size
        config["train_micro_batch_size"] = (
            batch_size  # Use full batch size for single microbatch
        )

        tokenizer = get_tokenizer(config["tokenizer"])
        config["generation"] = configure_generation_config(
            config["generation"], tokenizer
        )

        policy = Policy(
            cluster=two_gpu_cluster,
            config=config,
            tokenizer=tokenizer,
            init_reference_model=False,
        )

        # Create test data
        torch.manual_seed(42)
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        input_lengths = attention_mask.sum(dim=1).to(torch.int32)

        data = BatchedDataDict(
            {
                "input_ids": input_ids,
                "input_lengths": input_lengths,
                "attention_mask": attention_mask,
                "labels": torch.randint(0, vocab_size, (batch_size, seq_len)),
                "sample_mask": torch.ones(batch_size),
            }
        )

        # Create loss function
        loss_fn = SimpleLossFn()

        try:
            # Prepare for training
            policy.prepare_for_training()

            # Perform 2 warmup iterations
            print("Performing warmup iterations...")
            for warmup_step in range(2):
                results = policy.train(data, loss_fn)

            print("Checking FLOPS on 3 iterations...")
            for train_step in range(3):
                results = policy.train(data, loss_fn)

            # Check if FLOPS tracking is available
            if policy.flops_tracker is not None:
                assert "total_flops" in results, (
                    "Training results should contain 'total_flops'"
                )
                total_flops = results["total_flops"]

                assert isinstance(total_flops, (int, float)), (
                    "total_flops should be numeric"
                )
                assert total_flops > 0, "total_flops should be positive"

                expected_tracker = FLOPTracker.from_config(
                    config["model_name"],
                    get_hf_config(
                        config["model_name"],
                        **(config.get("hf_config_overrides") or {}),
                    ),
                )
                expected_tracker.track_batch(input_lengths.tolist())
                expected_total_flops = expected_tracker.total_flops

                assert total_flops == pytest.approx(expected_total_flops, rel=0.05), (
                    f"Expected {expected_total_flops:.2e} FLOPS, got {total_flops:.2e}"
                )

                total_tflops = total_flops / 1e12
                print(f"Total FLOPS: {total_flops:.2e} ({total_tflops:.4f} TFLOPS)")

                if "theoretical_tflops" in results:
                    theoretical_tflops = results["theoretical_tflops"]
                    assert isinstance(theoretical_tflops, (int, float)), (
                        "theoretical_tflops should be numeric"
                    )
                    assert theoretical_tflops > 0, (
                        "theoretical_tflops should be positive"
                    )

                    utilization = total_tflops / theoretical_tflops
                    print(f"Theoretical TFLOPS: {theoretical_tflops:.2f}")
                    print(f"Model utilization: {utilization * 100:.2f}%")

                    assert utilization <= 1.0, (
                        f"Model utilization {utilization * 100:.2f}% should not exceed 100%"
                    )
            else:
                print("FLOPS tracker not available, skipping FLOPS range check")
                pytest.skip("FLOPS tracker not supported for this model configuration")

        finally:
            policy.shutdown()
