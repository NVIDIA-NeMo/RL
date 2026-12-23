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

import datetime
import gc
import os
from collections import defaultdict
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional, TypeVar

import ray
import torch
from megatron.bridge.training.checkpointing import (
    maybe_finalize_async_save,
    save_checkpoint,
)
from megatron.bridge.training.utils.pg_utils import get_pg_collection
from megatron.bridge.training.utils.train_utils import (
    LinearForLastLayer,
    logical_and_across_model_parallel_group,
    reduce_max_stat_across_model_parallel_group,
)
from megatron.bridge.utils.common_utils import get_rank_safe
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
    FullyShardedDataParallelV1,
    FullyShardedDataParallelV2,
)
from megatron.core.models.gpt import GPTModel
from megatron.core.optimizer import ChainedOptimizer
from megatron.core.parallel_state import (
    get_context_parallel_group,
    get_context_parallel_world_size,
    get_pipeline_model_parallel_group,
    get_pipeline_model_parallel_last_rank,
    is_pipeline_last_stage,
)
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.transformer import MegatronModule
from transformers import PreTrainedTokenizerBase

from nemo_rl.algorithms.loss.interfaces import LossFunction, LossType, MetricNormalizer
from nemo_rl.data.multimodal_utils import (
    PACKED_MULTIMODAL_FIELDS,
    attach_media_token_validity_mask,
)
from nemo_rl.data_plane.worker_mixin import TQWorkerMixin
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.model_utils import allgather_cp_sharded_tensor
from nemo_rl.distributed.named_sharding import NamedSharding
from nemo_rl.models.megatron.common import (
    broadcast_tensor,
    clear_transient_megatron_caches,
    get_aux_loss_track_names,
    get_moe_metrics,
    model_media_placeholder_token_id,
    model_slices_context_parallel_inputs,
    validate_forest_routers,
)
from nemo_rl.models.megatron.data import (
    get_microbatch_iterator,
    process_global_batch,
)
from nemo_rl.models.megatron.manual_gc import ManualGCMixin
from nemo_rl.models.megatron.pipeline_parallel import (
    broadcast_loss_metrics_from_last_stage,
)
from nemo_rl.models.megatron.setup import (
    _distributed_timeout_minutes,
    finalize_megatron_setup,
    handle_model_import,
    make_policy_like_config,
    setup_distributed,
    setup_model_and_optimizer,
    validate_and_set_config,
    validate_megatron_config,
    validate_model_paths,
)
from nemo_rl.models.megatron.train import (
    LossPostProcessor,
    megatron_forward_backward,
    model_forward,
    suspend_activation_offload_for_forward_only,
)
from nemo_rl.models.policy.utils import get_runtime_env_for_policy_worker
from nemo_rl.models.policy.workers.base_policy_worker import AbstractPolicyWorker
from nemo_rl.models.policy.workers.patches import apply_transformer_engine_patch
from nemo_rl.models.value.config import ValueConfig
from nemo_rl.models.value.interfaces import ValueOutputSpec
from nemo_rl.models.value.utils import (
    gather_and_right_shift_values,
    right_shift_values,
)
from nemo_rl.telemetry.setup import (
    init_telemetry_worker,
    traced_worker_init,
)
from nemo_rl.utils.nsys import wrap_with_nvtx_name
from nemo_rl.utils.path_utils import maybe_enable_msc
from nemo_rl.utils.sequence_lengths import CpuIntTuple, to_cpu_int_tuple
from nemo_rl.utils.tensor_ops import pad_and_concat

TokenizerType = TypeVar("TokenizerType", bound=PreTrainedTokenizerBase)


@dataclass
class _ValueTrainStep:
    loss_fn: LossFunction
    gbs: int
    mbs: int
    counts: torch.Tensor
    grad_sync_func: Any
    no_sync_func: Any
    finalize_model_grads_func: Any
    metrics: list[dict[str, Any]] = field(default_factory=list)
    num_microbatches: int = 0
    num_chunks: int = 0
    failed: bool = False
    inference_paused: bool = False


def _report_multimodal_input_once(worker: Any, data: BatchedDataDict[Any]) -> None:
    """Emit one rank-zero marker proving that media reached the value worker."""
    if getattr(worker, "_reported_multimodal_input", False):
        return
    media_fields = sorted(field for field in PACKED_MULTIMODAL_FIELDS if field in data)
    if not media_fields or getattr(worker, "rank", 0) != 0:
        return
    print(
        "MegatronValueWorker multimodal input fields: " + ",".join(media_fields),
        flush=True,
    )
    worker._reported_multimodal_input = True


def _value_head_parent(chunk: MegatronModule) -> tuple[Any, str]:
    """Return the module and state-dict path that own a chunk's language head.

    Plain GPT models expose ``output_layer`` directly. Megatron-Bridge VLM
    wrappers (including Qwen2.5-VL) keep the causal-LM head under
    ``language_model.output_layer``; installing a top-level head on those
    wrappers leaves the real vocabulary head active and makes the critic emit
    logits instead of scalar values.
    """
    language_model = getattr(chunk, "language_model", None)
    if language_model is not None and hasattr(language_model, "output_layer"):
        return language_model, "language_model.output_layer"
    if hasattr(chunk, "output_layer"):
        return chunk, "output_layer"
    raise AttributeError(
        f"Post-process model chunk {type(chunk).__name__} has no supported output layer"
    )


def _install_value_head_load_skip(
    chunk: MegatronModule, output_layer_path: str
) -> None:
    """Install ``hide_loss_modules`` for the actual scalar-head state-dict path.

    The freshly-initialized value head is never in a base checkpoint, so Megatron-Bridge
    enters this context during finetune loads (and HF->Megatron conversion) to skip it.
    Resume loads run with ``finetune=False``, so the trained head is restored normally.
    """
    chunk._skip_value_head_in_sharded_sd = False
    original_sharded_state_dict = chunk.sharded_state_dict

    def sharded_state_dict(
        prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ):
        sharded_sd = original_sharded_state_dict(
            prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata
        )
        if chunk._skip_value_head_in_sharded_sd:
            for key in list(sharded_sd.keys()):
                if key.startswith(f"{prefix}{output_layer_path}."):
                    del sharded_sd[key]
        return sharded_sd

    chunk.sharded_state_dict = sharded_state_dict

    @contextmanager
    def hide_loss_modules():
        previous = chunk._skip_value_head_in_sharded_sd
        chunk._skip_value_head_in_sharded_sd = True
        try:
            yield
        finally:
            chunk._skip_value_head_in_sharded_sd = previous

    chunk.hide_loss_modules = hide_loss_modules


# Megatron-Bridge's public create_value_head_hook currently hard-codes a
# top-level "output_layer". Keep this local equivalent until that API accepts
# an output_layer_path for VLM wrappers with nested language-model heads.
def make_value_head_hook(hidden_size: int, sequence_parallel: bool):
    """Build a pre-wrap scalar-head hook for both GPT and VLM model layouts."""

    def hook(model):
        chunks = model if isinstance(model, list) else [model]
        for chunk in chunks:
            if not getattr(chunk, "post_process", False):
                continue
            output_parent, output_layer_path = _value_head_parent(chunk)
            output_parent.output_layer = LinearForLastLayer(
                input_size=hidden_size,
                output_size=1,
                sequence_parallel=sequence_parallel,
                bias=False,
                dropout=0.0,
                output_in_fp32=True,
                tp_group=getattr(getattr(chunk, "pg_collection", None), "tp", None),
            )
            _install_value_head_load_skip(chunk, output_layer_path)
        return chunks

    return hook


def _unpack_value_sequences(
    values: torch.Tensor,
    cu_seqlens_padded: torch.Tensor | CpuIntTuple,
    unpacked_seqlen: int,
    cp_group: Optional[torch.distributed.ProcessGroup] = None,
) -> torch.Tensor:
    """Unpack packed (and CP-sharded) per-token values back to ``[B, S]``.

    ``values`` is the value head output for a packed microbatch, shape ``[1, T // CP]``
    (SP/TP already gathered inside the head). For each sequence delimited by
    ``cu_seqlens_padded`` (indices into the full, non-CP-adjusted packed layout) the local
    CP shard is all-gathered to the full sequence, then shifted right by one so
    ``values[t] = V(state before token t)`` — matching the unpacked path.
    """
    cp_size = 1 if cp_group is None else torch.distributed.get_world_size(cp_group)
    cu_seqlens_padded_cpu = to_cpu_int_tuple(cu_seqlens_padded)
    batch_size = len(cu_seqlens_padded_cpu) - 1
    values = values.squeeze(0)  # [T // CP]

    if cp_size > 1:
        full = torch.zeros(
            values.shape[0] * cp_size, dtype=values.dtype, device=values.device
        )
        for i in range(batch_size):
            start = cu_seqlens_padded_cpu[i]
            end = cu_seqlens_padded_cpu[i + 1]
            full[start:end] = allgather_cp_sharded_tensor(
                values[start // cp_size : end // cp_size], cp_group, seq_dim=0
            )
        values = full

    out = torch.zeros(
        (batch_size, unpacked_seqlen), dtype=values.dtype, device=values.device
    )
    for i in range(batch_size):
        start = cu_seqlens_padded_cpu[i]
        end = cu_seqlens_padded_cpu[i + 1]
        seq_values = values[start:end]
        seq_values = torch.cat(
            [torch.zeros_like(seq_values[:1]), seq_values[:-1]], dim=0
        )
        seq_len = min(seq_values.shape[0], unpacked_seqlen)
        out[i, :seq_len] = seq_values[:seq_len]
    return out


def _value_loss_prepare_fn(
    logits: torch.Tensor,
    data: BatchedDataDict[Any],
    loss_fn: Optional[LossFunction] = None,
    vocab_parallel_rank: Optional[int] = None,
    vocab_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
    context_parallel_group: Optional[torch.distributed.ProcessGroup] = None,
) -> tuple[dict[str, torch.Tensor], BatchedDataDict[Any]]:
    """Prepare the value-head output for ``MseValueLossFn`` (LossPostProcessor prepare_fn).

    All-gather across CP (packed only — CP requires packing), shift right by one
    so ``values[t] = V(state before token t)``, then truncate to ``data["returns"]``.
    """
    values = logits
    # Drop the value head's trailing singleton ([..., 1]).
    if values.ndim > 2 and values.shape[-1] == 1:
        values = values.squeeze(-1)
    values = gather_and_right_shift_values(values, context_parallel_group)
    values = values[:, : data["returns"].shape[1]]
    return {"logits": values}, data


# Classes with @ray.remote can't be inherited from, so we split the implementation out.
# This is useful when using worker extension classes.
class MegatronValueWorkerImpl(ManualGCMixin, TQWorkerMixin, AbstractPolicyWorker):
    """Megatron-Core based value function worker for PPO.

    This worker wraps a Megatron-Core GPT model backbone with a value head
    (Linear: hidden_size -> 1) to predict per-token state values.

    Supports:
    - Tensor parallelism (TP)
    - Pipeline parallelism (PP)
    - Context parallelism (CP)
    - Sequence packing
    - Activation checkpointing
    - FP8 quantization
    - MoE models
    """

    def __repr__(self):
        if torch.distributed.is_initialized():
            return f"{self.__class__.__qualname__}[rank={torch.distributed.get_rank()}]"
        else:
            return f"{self.__class__.__qualname__}"

    def _local_coords(self) -> dict[str, int]:
        """Axis to local-rank mapping. Deliberate copy of MegatronPolicyWorkerImpl."""
        if not torch.distributed.is_initialized():
            return {}
        return {
            "tensor_parallel": parallel_state.get_tensor_model_parallel_rank(),
            "context_parallel": parallel_state.get_context_parallel_rank(),
            "pipeline_parallel": parallel_state.get_pipeline_model_parallel_rank(),
        }

    def _get_replica_group(self) -> Optional[Any]:
        """Replica group = TP x CP x PP siblings within this DP rank.

        Deliberate copy of MegatronPolicyWorkerImpl._get_replica_group; see
        there for why it is never gated on CP > 1 and why new_group has to be
        called collectively.
        """
        if not torch.distributed.is_initialized():
            return None
        cached = getattr(self, "_replica_group_cache", "uninit")
        if cached != "uninit":
            return cached

        world_size = torch.distributed.get_world_size()
        my_dp_rank = parallel_state.get_data_parallel_rank()
        my_replica_ranks_t = torch.full(
            (world_size,),
            -1,
            dtype=torch.long,
            device="cuda",
        )
        my_replica_ranks_t[torch.distributed.get_rank()] = my_dp_rank
        torch.distributed.all_reduce(
            my_replica_ranks_t, op=torch.distributed.ReduceOp.MAX
        )
        all_dp_ranks = my_replica_ranks_t.tolist()

        timeout_minutes = _distributed_timeout_minutes(self.cfg)
        groups: dict[int, Any] = {}
        for dp in sorted(set(all_dp_ranks)):
            ranks = [r for r, d in enumerate(all_dp_ranks) if d == dp]
            grp = torch.distributed.new_group(
                ranks=ranks,
                backend="nccl",
                timeout=None
                if timeout_minutes is None
                else datetime.timedelta(minutes=timeout_minutes),
            )
            groups[dp] = grp
        self._replica_group_cache = groups[my_dp_rank]
        return self._replica_group_cache

    @staticmethod
    def configure_worker(
        num_gpus: int | float,
        bundle_indices: Optional[tuple[int, list[int]]] = None,
        num_gpus_per_node: Optional[int] = None,
    ) -> tuple[dict[str, Any], dict[str, str], dict[str, Any], dict[str, Any]]:
        """Worker-controlled Ray actor configuration.

        Mirrors `MegatronPolicyWorker` to ensure NVLS communication functions correctly.

        Args:
            num_gpus: Original GPU allocation for this worker based on the placement group
            bundle_indices: Tuple of (node_idx, local_bundle_indices) for this server
            num_gpus_per_node: Per-node GPU count (unused here; part of the shared
                configure_worker contract).

        Returns:
            tuple with complete worker configuration:
              - 'resources': Resource allocation (e.g., num_gpus)
              - 'env_vars': Environment variables for this worker
              - 'init_kwargs': Parameters to pass to __init__ of the worker
              - 'runtime_env': Additional runtime_env options (e.g., nsight config)
        """
        del bundle_indices  # one GPU per worker; no per-bundle seeding needed
        del num_gpus_per_node  # not needed; one GPU per worker
        resources: dict[str, Any] = {"num_gpus": num_gpus}
        env_vars: dict[str, str] = {"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"}
        init_kwargs: dict[str, Any] = {}
        return resources, env_vars, init_kwargs, {}

    @traced_worker_init("rl.value.load_model", **{"rl.backend": "megatron"})
    def __init__(
        self,
        config: ValueConfig,
        tokenizer: TokenizerType,
        weights_path: Optional[str] = None,
        optimizer_path: Optional[str] = None,
        init_optimizer: bool = True,
        *,
        worker_sharding_annotations: NamedSharding,
        **kwargs: Any,
    ):
        """Initialize the MegatronValueWorker.

        Args:
            config: Value model configuration.
            tokenizer: HuggingFace tokenizer.
            weights_path: Path to load finetuned weights from (optional).
            optimizer_path: Path to load optimizer state from (optional).
            init_optimizer: Whether to initialize the optimizer.
            worker_sharding_annotations: Sharding topology for distributed training.
        """
        # Resume loads from weights_path/optimizer_path during setup, before any
        # save; Megatron-Bridge only sees msc:// URLs once MSC is enabled.
        maybe_enable_msc(weights_path, optimizer_path)
        # Must be the first CUDA-touching call in this process.
        # With `RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1` (set by `configure_worker()`),
        self._train_step_state: Optional[_ValueTrainStep] = None
        gpu_ids = ray.get_gpu_ids()
        local_rank = int(gpu_ids[0])
        os.environ["LOCAL_RANK"] = str(local_rank)
        torch.cuda.set_device(local_rank)

        apply_transformer_engine_patch()

        from nemo_rl.distributed.numa_utils import bind_to_gpu_numa

        # Pin to this worker's GPU-local CPUs/memory before model load, matching
        # the policy workers. local_rank (== ray.get_gpu_ids()[0]) is the physical
        # GPU index that keys the affinity file. Pass it explicitly:
        # CUDA_VISIBLE_DEVICES lists all node devices here
        # (RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1).
        bind_to_gpu_numa(local_rank)

        # OTel providers are process-global, so the driver's setup does not
        # reach this actor. No-op unless telemetry is enabled.
        init_telemetry_worker()

        self.cfg = config
        self._keep_resident = bool(config.get("dedicated"))
        self.rank = get_rank_safe()
        # Fail on a bad manual_gc config before the expensive setup below; GC itself
        # is disabled at the end of __init__ (_maybe_enable_manual_gc).
        self._manual_gc_interval_from_cfg()

        # Step 1: Setup distributed
        setup_distributed(config)

        # Step 2: Validate and setup model paths
        # Value config uses the same model_name field as policy config.
        # Adapt it once and cache it — the result is deterministic for `config`,
        # and downstream `train` / `get_values` calls reuse this attribute.
        self._policy_like_cfg = make_policy_like_config(config)

        hf_model_name, pretrained_path, pt_checkpoint_exists = validate_model_paths(
            self._policy_like_cfg
        )
        handle_model_import(
            self._policy_like_cfg,
            hf_model_name,
            pretrained_path,
            pt_checkpoint_exists,
        )

        # Store tokenizer
        self.tokenizer = tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Step 3: Setup model configuration
        runtime_config = validate_and_set_config(
            self._policy_like_cfg,
            self.rank,
            hf_model_name,
            pretrained_path,
            weights_path,
            optimizer_path,
        )

        self.megatron_cfg = runtime_config.megatron_cfg
        self.dtype = runtime_config.dtype
        self.optimizer_cpu_offload = runtime_config.optimizer_cpu_offload
        self.offload_optimizer_for_logprob = (
            runtime_config.offload_optimizer_for_logprob
        )
        self.final_padded_vocab_size = runtime_config.final_padded_vocab_size

        self.defer_fp32_logits = config["megatron_cfg"].get(
            "defer_fp32_logits", None
        ) and (runtime_config.model_cfg.fp16 or runtime_config.model_cfg.bf16)

        # Validate configuration
        validate_megatron_config(self.megatron_cfg, self._policy_like_cfg)

        assert self.megatron_cfg.model.virtual_pipeline_model_parallel_size in (
            None,
            1,
        ), (
            "Virtual pipeline parallelism (VPP) is not supported for the "
            "Megatron PPO value model."
        )

        # Step 4: Setup Megatron model and components
        # The value head is an independent hidden->1 head, not tied to the input
        # embedding. Untie before building so PP>1 does not set up an embedding/
        # output-weight grad all-reduce that mismatches the [1, hidden] head and hangs.
        self.megatron_cfg.model.share_embeddings_and_output_weights = False
        # Replace output_layer with a hidden->1 value head before DDP wrapping, so grad
        # sync, the optimizer, dist-checkpoint save/load, PP, and SP are all inherited.
        value_head_hook = make_value_head_hook(
            hidden_size=self.megatron_cfg.model.hidden_size,
            sequence_parallel=self.megatron_cfg.model.sequence_parallel,
        )

        model_and_optimizer_state = setup_model_and_optimizer(
            self._policy_like_cfg,
            self.megatron_cfg,
            init_optimizer,
            additional_pre_wrap_hooks=[value_head_hook],
        )

        self.mcore_state = model_and_optimizer_state.state
        self.model = model_and_optimizer_state.model
        self.optimizer = model_and_optimizer_state.optimizer
        self.scheduler = model_and_optimizer_state.scheduler
        self.checkpointing_context = model_and_optimizer_state.checkpointing_context
        param_sync_func = model_and_optimizer_state.param_sync_func

        if param_sync_func is not None:
            self.megatron_cfg.param_sync_func = param_sync_func

        # The value head (output_layer) is now a model parameter, so it is
        # trained by the main optimizer and saved/loaded via the normal
        # dist-checkpoint — no separate value-head optimizer or sidecar needed.

        # Step 6: Finalize setup
        (
            self.megatron_tokenizer,
            self.megatron_bridge,
            self.should_disable_forward_pre_hook,
            self.dp_size,
        ) = finalize_megatron_setup(
            self._policy_like_cfg,
            self.megatron_cfg,
            hf_model_name,
            worker_sharding_annotations,
            self.model,
            self.optimizer,
        )
        self.media_placeholder_token_id = model_media_placeholder_token_id(self.model)
        self.model_slices_context_parallel_inputs = (
            model_slices_context_parallel_inputs(self.model)
        )

        # Set by configure_forest_router_padding under Forest training when the
        # critic's expert-bias statistics need the padding mask.
        self._forest_router_padding_mask = False

        print(f"MegatronValueWorker initialized on rank {self.rank}")
        self._maybe_enable_manual_gc()

    def configure_forest_router_padding(self) -> None:
        """Run the policy's Forest router checks; set the critic's padding mask flag."""
        self._forest_router_padding_mask = validate_forest_routers(
            self.model,
            pack_sequences=self._policy_like_cfg["sequence_packing"]["enabled"],
        )

    def enable_forward_pre_hook(self):
        if isinstance(self.model, DistributedDataParallel):
            self.model.enable_forward_pre_hook()

    def disable_forward_pre_hook(self, param_sync=True):
        if isinstance(self.model, DistributedDataParallel):
            self.model.disable_forward_pre_hook(param_sync=param_sync)

    @wrap_with_nvtx_name("megatron_value_worker/train")
    def train(
        self,
        data: BatchedDataDict,
        loss_fn: LossFunction,
        eval_mode: bool = False,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
    ) -> dict[str, Any]:
        """Train the value function on a batch of data with a given loss function.

        Args:
            data: BatchedDataDict containing training data with keys:
                - input_ids, input_lengths, token_mask, sample_mask, returns
            loss_fn: Value loss function (e.g., MseValueLossFn).
            eval_mode: If True, run forward only without parameter updates.
            gbs: Global batch size override.
            mbs: Micro batch size override.

        Returns:
            Dictionary with training metrics (global_loss, grad_norm, etc.)
        """
        if self._train_step_state is not None:
            raise RuntimeError("finish or abort the open value train step before train")
        attach_media_token_validity_mask(data, self.media_placeholder_token_id)
        _report_multimodal_input_once(self, data)
        self.model.zero_grad_buffer()
        if hasattr(self.model, "inference_params"):
            self.model.inference_params = None

        if gbs is None:
            gbs = self.cfg["train_global_batch_size"]
        if mbs is None:
            mbs = self.cfg["train_micro_batch_size"]
        local_gbs = gbs // self.dp_size
        total_dataset_size = torch.tensor(data.size, device="cuda")
        torch.distributed.all_reduce(
            total_dataset_size,
            op=torch.distributed.ReduceOp.SUM,
            group=parallel_state.get_data_parallel_group(),
        )
        num_global_batches = int(total_dataset_size.item()) // gbs

        if eval_mode:
            ctx: AbstractContextManager[Any] = torch.no_grad()
            self.model.eval()
        else:
            ctx = nullcontext()
            self.model.train()

        with ctx:
            all_mb_metrics = []
            losses = []
            total_num_microbatches = 0

            for gb_idx in range(num_global_batches):
                gb_result = process_global_batch(
                    data,
                    loss_fn=loss_fn,
                    dp_group=parallel_state.get_data_parallel_group(),
                    batch_idx=gb_idx,
                    batch_size=local_gbs,
                )
                batch = gb_result["batch"]
                global_valid_seqs = gb_result["global_valid_seqs"]
                global_valid_toks = gb_result["global_valid_toks"]

                (
                    data_iterator,
                    num_microbatches,
                    micro_batch_size_actual,
                    seq_length,
                    padded_seq_length,
                ) = get_microbatch_iterator(
                    batch,
                    self._policy_like_cfg,
                    mbs,
                    straggler_timer=self.mcore_state.straggler_timer,
                    create_router_padding_mask=self._forest_router_padding_mask,
                    model_slices_context_parallel_inputs=self.model_slices_context_parallel_inputs,
                )
                total_num_microbatches += int(num_microbatches)

                rerun_state_machine = get_rerun_state_machine()
                while rerun_state_machine.should_run_forward_backward(data_iterator):
                    # Zero gradients
                    self.model.zero_grad_buffer()
                    self.optimizer.zero_grad()

                    # Reuse the policy LossPostProcessor; prepare_fn does the
                    # value-specific right-shift + CP all-gather.
                    loss_post_processor = LossPostProcessor(
                        loss_fn=loss_fn,
                        cfg=self._policy_like_cfg,
                        num_microbatches=num_microbatches,
                        prepare_fn=_value_loss_prepare_fn,
                    )
                    losses_reduced = megatron_forward_backward(
                        model=self.model,
                        data_iterator=data_iterator,
                        num_microbatches=num_microbatches,
                        seq_length=padded_seq_length,
                        mbs=micro_batch_size_actual,
                        post_processing_fn=loss_post_processor,
                        forward_only=eval_mode,
                        defer_fp32_logits=self.defer_fp32_logits,
                        global_valid_seqs=global_valid_seqs,
                        global_valid_toks=global_valid_toks,
                        model_slices_context_parallel_inputs=self.model_slices_context_parallel_inputs,
                    )

                # Empty unused memory
                if self.cfg["megatron_cfg"]["empty_unused_memory_level"] >= 1:
                    torch.cuda.empty_cache()

                # Update parameters
                if not eval_mode:
                    update_successful, grad_norm, num_zeros_in_grad = (
                        self.optimizer.step()
                    )
                    # Once per optimizer step, as in the policy worker.
                    self._maybe_run_manual_gc()

                    pg_collection = get_pg_collection(self.model)
                    update_successful = logical_and_across_model_parallel_group(
                        update_successful, mp_group=pg_collection.mp
                    )
                    grad_norm = reduce_max_stat_across_model_parallel_group(
                        grad_norm, mp_group=pg_collection.mp
                    )
                else:
                    update_successful, grad_norm, num_zeros_in_grad = (
                        True,
                        0.0,
                        0.0,
                    )

                if self.cfg["megatron_cfg"]["empty_unused_memory_level"] >= 2:
                    torch.cuda.empty_cache()

                if is_pipeline_last_stage(ignore_virtual=True):
                    gb_loss_metrics = []
                    mb_losses = []
                    for x in losses_reduced:
                        loss_metrics = {}
                        for k in x.keys():
                            if "_min" in k or "_max" in k:
                                loss_metrics[k] = x[k]
                            else:
                                loss_metrics[k] = x[k] / num_global_batches
                        gb_loss_metrics.append(loss_metrics)
                        curr_lr = self.scheduler.get_lr(self.optimizer.param_groups[0])
                        curr_wd = self.scheduler.get_wd()
                        loss_metrics["lr"] = curr_lr
                        loss_metrics["wd"] = curr_wd
                        loss_metrics["global_valid_seqs"] = global_valid_seqs.item()
                        loss_metrics["global_valid_toks"] = global_valid_toks.item()
                        mb_losses.append(loss_metrics["loss"])

                    torch.distributed.broadcast_object_list(
                        [gb_loss_metrics],
                        src=get_pipeline_model_parallel_last_rank(),
                        group=get_pipeline_model_parallel_group(),
                    )
                else:
                    loss_metrics = [None]
                    torch.distributed.broadcast_object_list(
                        loss_metrics,
                        src=get_pipeline_model_parallel_last_rank(),
                        group=get_pipeline_model_parallel_group(),
                    )
                    gb_loss_metrics = loss_metrics[0]
                    mb_losses = [x["loss"] for x in gb_loss_metrics]

                all_mb_metrics.extend(gb_loss_metrics)
                losses.append(torch.tensor(mb_losses).sum().item())

        if not eval_mode:
            # The schedule is sized in configured-batch samples, so one train()
            # call ticks by the configured size even when gbs is the Forest row count.
            self.scheduler.step(increment=self.cfg["train_global_batch_size"])

        # Aggregate metrics
        mb_metrics = defaultdict(list)
        for m in all_mb_metrics:
            for k, v in m.items():
                mb_metrics[k].append(v)

        with torch.no_grad():
            global_loss = torch.tensor(losses, device="cuda")
            torch.distributed.all_reduce(
                global_loss,
                op=torch.distributed.ReduceOp.SUM,
                group=parallel_state.get_data_parallel_group(),
            )

        metrics = {
            "global_loss": global_loss.cpu(),
            "rank": torch.distributed.get_rank(),
            "all_mb_metrics": dict(mb_metrics),
            "grad_norm": torch.tensor([grad_norm])
            if grad_norm is not None
            else torch.tensor([0.0]),
        }

        # Collect MoE aux metrics if applicable
        # Use getattr-by-string so "config" stays out of co_names; torch 2.11
        # cloudpickle otherwise matches torch.distributed.config (non-pickleable).
        model_config = getattr(self.model, "config", None)
        num_moe_experts = getattr(model_config, "num_moe_experts", None)
        if num_moe_experts is not None and num_moe_experts > 1:
            moe_loss_scale = 1.0 / max(1, total_num_microbatches)
            moe_metrics = get_moe_metrics(
                loss_scale=moe_loss_scale,
                per_layer_logging=self.cfg["megatron_cfg"].get(
                    "moe_per_layer_logging", False
                ),
                # Pre-initialize the aux-loss tracker on every PP rank so the
                # cross-PP all_reduce inside get_moe_metrics does not hang when a
                # rank recorded no aux loss this step (e.g. a stage with no MoE
                # layer, or MTP MoE on the last stage).
                num_layers=getattr(model_config, "num_layers", None),
                mtp_num_layers=getattr(model_config, "mtp_num_layers", None),
                track_names=get_aux_loss_track_names(model_config),
            )
            if moe_metrics:
                metrics["moe_metrics"] = moe_metrics

        return metrics

    def _assert_train_step_open(self) -> _ValueTrainStep:
        state = self._train_step_state
        if state is None:
            raise RuntimeError("no value train step open; call begin_train_step first")
        if state.failed:
            raise RuntimeError("value train step failed; call abort_train_step first")
        if state.inference_paused:
            raise RuntimeError("value train step is paused for inference")
        return state

    def _restore_train_hooks(self, state: _ValueTrainStep) -> None:
        model_config = getattr(self.model, "config")
        model_config.grad_sync_func = state.grad_sync_func
        model_config.no_sync_func = state.no_sync_func
        model_config.finalize_model_grads_func = state.finalize_model_grads_func

    @wrap_with_nvtx_name("megatron_value_worker/begin_train_step")
    def begin_train_step(
        self,
        loss_fn: LossFunction,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
    ) -> None:
        """Open one optimizer step; subsequent chunks accumulate unreduced gradients."""
        if self._train_step_state is not None:
            raise RuntimeError("a value train step is already open; finish or abort it")
        gbs = self.cfg["train_global_batch_size"] if gbs is None else gbs
        mbs = self.cfg["train_micro_batch_size"] if mbs is None else mbs
        if gbs <= 0 or mbs <= 0 or gbs % self.dp_size:
            raise ValueError(
                "positive gbs/mbs and gbs divisible by DP size are required"
            )
        model_config = getattr(self.model, "config")
        if model_config.finalize_model_grads_func is None:
            raise RuntimeError(
                "value split training requires the Megatron gradient finalizer"
            )
        if hasattr(self.model, "inference_params"):
            self.model.inference_params = None
        self.model.train()
        self.model.zero_grad_buffer()
        self.optimizer.zero_grad()
        state = _ValueTrainStep(
            loss_fn=loss_fn,
            gbs=gbs,
            mbs=mbs,
            counts=torch.zeros(3, dtype=torch.float64, device="cuda"),
            grad_sync_func=model_config.grad_sync_func,
            no_sync_func=model_config.no_sync_func,
            finalize_model_grads_func=model_config.finalize_model_grads_func,
        )
        self._train_step_state = state
        # A pipeline schedule normally finalizes every invocation. Across chunks,
        # even one such reduction would corrupt the still-local gradient buffer.
        model_config.grad_sync_func = None
        model_config.no_sync_func = nullcontext
        model_config.finalize_model_grads_func = None

    @wrap_with_nvtx_name("megatron_value_worker/train_microbatch")
    def train_microbatch(self, data: BatchedDataDict[Any]) -> dict[str, Any]:
        """Accumulate one DP shard without stepping or synchronizing gradients.

        Returns no per-row outputs: the value loss returns none.
        """
        state = self._assert_train_step_open()
        try:
            if data.size == 0:
                raise ValueError(
                    "value training requires a nonempty chunk on every DP rank"
                )
            if (
                not self._policy_like_cfg.get("sequence_packing", {}).get(
                    "enabled", False
                )
                and not self._policy_like_cfg.get("dynamic_batching", {}).get(
                    "enabled", False
                )
                and data.size % state.mbs
            ):
                raise ValueError(
                    "each value train chunk must contain complete microbatches per DP rank"
                )
            attach_media_token_validity_mask(data, self.media_placeholder_token_id)
            sample_mask = data["sample_mask"]
            state.counts[0] += sample_mask.sum()
            state.counts[1] += (
                data["token_mask"][:, 1:] * sample_mask.unsqueeze(-1)
            ).sum()
            state.counts[2] += data.size
            iterator, nmb, actual_mbs, _, padded_length = get_microbatch_iterator(
                data,
                self._policy_like_cfg,
                state.mbs,
                straggler_timer=self.mcore_state.straggler_timer,
            )
            processor = LossPostProcessor(
                loss_fn=state.loss_fn,
                cfg=self._policy_like_cfg,
                num_microbatches=nmb,
                prepare_fn=_value_loss_prepare_fn,
            )
            # Sum the loss now; normalize once using all chunks' valid counts.
            one = torch.tensor(1.0, device="cuda")
            with self.model.no_sync():
                rerun = get_rerun_state_machine()
                executed = False
                while rerun.should_run_forward_backward(iterator):
                    if executed:
                        raise RuntimeError(
                            "value split training cannot replay one chunk on accumulated "
                            "gradients; abort and retry the complete train step"
                        )
                    losses = megatron_forward_backward(
                        model=self.model,
                        data_iterator=iterator,
                        num_microbatches=nmb,
                        seq_length=padded_length,
                        mbs=actual_mbs,
                        post_processing_fn=processor,
                        forward_only=False,
                        defer_fp32_logits=self.defer_fp32_logits,
                        global_valid_seqs=one,
                        global_valid_toks=one,
                    )
                    executed = True
                if not executed:
                    raise RuntimeError(
                        "value train chunk did not execute forward/backward"
                    )
            metrics = losses if is_pipeline_last_stage(ignore_virtual=True) else None
            state.metrics.extend(broadcast_loss_metrics_from_last_stage(metrics))
            state.num_microbatches += int(nmb)
            state.num_chunks += 1
            if self.cfg["megatron_cfg"]["empty_unused_memory_level"] >= 1:
                torch.cuda.empty_cache()
        except Exception:
            # Cleanup applies to any backend failure; never allow a partial
            # forward/backward to be committed or retried on dirty gradients.
            state.failed = True
            self._restore_train_hooks(state)
            raise
        return {}

    @wrap_with_nvtx_name("megatron_value_worker/finish_train_step")
    def finish_train_step(self) -> dict[str, Any]:
        """Finalize one complete global batch and return the usual value metrics."""
        state = self._assert_train_step_open()
        try:
            if state.num_chunks == 0:
                raise RuntimeError("cannot finish an empty value train step")
            counts = state.counts.clone()
            torch.distributed.all_reduce(
                counts, group=parallel_state.get_data_parallel_group()
            )
            seqs, toks, samples = counts.tolist()
            if samples != state.gbs:
                raise ValueError(
                    f"value train step has {samples} samples; expected {state.gbs}"
                )
            count = counts[1 if state.loss_fn.loss_type == LossType.TOKEN_LEVEL else 0]
            denominator = count.item()
            if denominator <= 0:
                raise ValueError(
                    "value train step has no valid training tokens or sequences"
                )
            inv_n = 1.0 / denominator
            self.model.scale_gradients(count.reciprocal())
            if self.cfg["megatron_cfg"]["distributed_data_parallel_config"][
                "overlap_grad_reduce"
            ]:
                self.model.start_grad_sync()
            state.finalize_model_grads_func([self.model], None)
            torch.cuda.synchronize()
            _, grad_norm, _ = self.optimizer.step()
            grad_norm = reduce_max_stat_across_model_parallel_group(
                grad_norm,
                mp_group=get_pg_collection(self.model).mp,
            )
            lr = self.scheduler.get_lr(self.optimizer.param_groups[0])
            wd = self.scheduler.get_wd()
            # One tick per step by the configured size, as in train().
            self.scheduler.step(increment=self.cfg["train_global_batch_size"])
            normalizers = getattr(state.loss_fn, "metric_normalizations", {})
            mb_metrics = defaultdict(list)
            for metrics in state.metrics:
                for name, value in metrics.items():
                    kind = normalizers.get(name)
                    scale = inv_n
                    if (
                        "_min" in name
                        or "_max" in name
                        or kind is MetricNormalizer.NONE
                    ):
                        scale = 1.0
                    elif kind is MetricNormalizer.TOKENS:
                        scale = 1.0 / max(toks, 1)
                    elif kind is MetricNormalizer.SEQUENCES:
                        scale = 1.0 / max(seqs, 1)
                    mb_metrics[name].append(value * scale)
                for name, value in (
                    ("lr", lr),
                    ("wd", wd),
                    ("global_valid_seqs", seqs),
                    ("global_valid_toks", toks),
                ):
                    mb_metrics[name].append(value)
            loss = torch.tensor([sum(mb_metrics["loss"])], device="cuda")
            torch.distributed.all_reduce(
                loss, group=parallel_state.get_data_parallel_group()
            )
            result = {
                "global_loss": loss.cpu(),
                "rank": torch.distributed.get_rank(),
                "all_mb_metrics": dict(mb_metrics),
                "grad_norm": torch.tensor(
                    [grad_norm if grad_norm is not None else 0.0]
                ),
            }
            model_config = getattr(self.model, "config")
            if (getattr(model_config, "num_moe_experts", None) or 0) > 1:
                result["moe_metrics"] = get_moe_metrics(
                    loss_scale=1.0 / max(1, state.num_microbatches),
                    per_layer_logging=self.cfg["megatron_cfg"].get(
                        "moe_per_layer_logging", False
                    ),
                    num_layers=model_config.num_layers,
                    mtp_num_layers=getattr(model_config, "mtp_num_layers", None),
                    track_names=get_aux_loss_track_names(model_config),
                )
            if self.cfg["megatron_cfg"]["empty_unused_memory_level"] >= 2:
                torch.cuda.empty_cache()
            self._train_step_state = None
            self._maybe_run_manual_gc()
            return result
        except Exception:
            state.failed = True
            raise
        finally:
            self._restore_train_hooks(state)

    @wrap_with_nvtx_name("megatron_value_worker/abort_train_step")
    def abort_train_step(self) -> None:
        """Discard uncommitted gradients. Idempotent; cannot undo an optimizer step."""
        state = self._train_step_state
        if state is None:
            return
        self._restore_train_hooks(state)
        self.model.zero_grad_buffer()
        self.optimizer.zero_grad()
        self._train_step_state = None

    @wrap_with_nvtx_name("megatron_value_worker/get_values")
    def get_values(
        self, data: BatchedDataDict[Any], micro_batch_size: Optional[int] = None
    ) -> BatchedDataDict[ValueOutputSpec]:
        """Get per-token value predictions for a batch of data.

        Args:
            data: BatchedDataDict containing input_ids and input_lengths.
            micro_batch_size: Override for inference micro batch size.

        Returns:
            BatchedDataDict with "values" key of shape [batch_size, seq_length].
        """
        if (
            self._train_step_state is not None
            and not self._train_step_state.inference_paused
        ):
            raise RuntimeError(
                "finish or abort the value train step before inference/offload"
            )

        attach_media_token_validity_mask(data, self.media_placeholder_token_id)
        _report_multimodal_input_once(self, data)
        no_grad = torch.no_grad()
        no_grad.__enter__()

        value_batch_size = (
            micro_batch_size
            if micro_batch_size is not None
            else self.cfg.get("logprob_batch_size", self.cfg["train_micro_batch_size"])
        )

        self.model.eval()

        pp_grp = get_pipeline_model_parallel_group()

        (
            mb_iterator,
            num_microbatches,
            micro_batch_size_actual,
            seq_length,
            padded_seq_length,
        ) = get_microbatch_iterator(
            data,
            self._policy_like_cfg,
            value_batch_size,
            straggler_timer=self.mcore_state.straggler_timer,
            model_slices_context_parallel_inputs=self.model_slices_context_parallel_inputs,
        )

        def forward_step_fn(
            data_iterator: Iterator[BatchedDataDict[Any]], model: GPTModel
        ):
            processed_mb = next(data_iterator)
            data_dict = processed_mb.data_dict
            input_ids_cp_sharded = processed_mb.input_ids_cp_sharded
            attention_mask = processed_mb.attention_mask
            position_ids = processed_mb.position_ids
            packed_seq_params = processed_mb.packed_seq_params

            output_tensor = model_forward(
                model=model,
                data_dict=data_dict,
                input_ids_cp_sharded=input_ids_cp_sharded,
                position_ids=position_ids,
                attention_mask=attention_mask,
                packed_seq_params=packed_seq_params,
                defer_fp32_logits=self.defer_fp32_logits,
                straggler_timer=self.mcore_state.straggler_timer,
                media_token_validity_mask=processed_mb.media_token_validity_mask,
                model_slices_context_parallel_inputs=self.model_slices_context_parallel_inputs,
            )

            def collection_fn(output_tensor):
                # The head-owning stage returns per-token values (SP/TP already
                # gathered in the head); other stages return hidden states whose
                # collection output is discarded (values are broadcast from the
                # last stage below).
                if not is_pipeline_last_stage(ignore_virtual=True):
                    values = torch.zeros(1, device=output_tensor.device)
                    return torch.tensor(0.0, device=values.device), {"values": values}

                if processed_mb.cu_seqlens_padded is not None:
                    # Packed (and possibly CP-sharded) [1, T // CP, 1] -> [B, S],
                    # per-sequence shift + CP all-gather.
                    cp_size = get_context_parallel_world_size()
                    values = _unpack_value_sequences(
                        output_tensor.squeeze(-1),
                        processed_mb.cu_seqlens_padded,
                        seq_length,
                        cp_group=get_context_parallel_group() if cp_size > 1 else None,
                    )
                else:
                    # [B, S]: shift right by 1 so values[t] = V(state before token t).
                    values = right_shift_values(output_tensor.squeeze(-1))
                return torch.tensor(0.0, device=values.device), {"values": values}

            return output_tensor, collection_fn

        forward_backward_func = get_forward_backward_func()
        with suspend_activation_offload_for_forward_only(self.model, True):
            list_of_values = forward_backward_func(
                forward_step_func=forward_step_fn,
                data_iterator=mb_iterator,
                model=self.model,
                num_microbatches=num_microbatches,
                seq_length=padded_seq_length,
                micro_batch_size=micro_batch_size_actual,
                decoder_seq_length=padded_seq_length,
                forward_only=True,
            )

        if is_pipeline_last_stage(ignore_virtual=True):
            values_tensor = pad_and_concat(
                [v["values"] for v in list_of_values], target_len=seq_length
            )
            broadcast_tensor(values_tensor, torch.distributed.get_rank(), pp_grp)
        else:
            values_tensor = broadcast_tensor(
                None, get_pipeline_model_parallel_last_rank(), pp_grp
            )

        no_grad.__exit__(None, None, None)

        return BatchedDataDict[ValueOutputSpec](values=values_tensor.cpu())

    def prepare_for_training(self) -> None:
        """Move model and optimizer to CUDA for training."""
        if not self._keep_resident:
            self.model = self.move_model(
                self.model, "cuda", move_grads=True, move_params=True
            )
        self.model.train()

        if (
            hasattr(self, "optimizer")
            and self.optimizer is not None
            and not self.optimizer_cpu_offload
            and not self._keep_resident
        ):
            self.move_optimizer("cuda")

        if (
            not self._keep_resident
            and self.cfg["megatron_cfg"]["empty_unused_memory_level"] >= 1
        ):
            torch.cuda.empty_cache()

    def prepare_for_inference(self, *, preserve_train_step: bool = False):
        """Prepare model for value inference."""
        state = self._train_step_state
        if state is not None:
            if not preserve_train_step or not self._keep_resident or state.failed:
                raise RuntimeError(
                    "an open value train step requires resident inference preservation"
                )
            if state.inference_paused:
                raise RuntimeError("value train step is already paused for inference")
            state.inference_paused = True
        elif preserve_train_step:
            raise RuntimeError("no value train step is open to preserve")

        if not self._keep_resident:
            self.model = self.move_model(self.model, "cuda", move_grads=False)
        self.model.eval()

        # Offload gradients
        if not self._keep_resident:
            self.model = self.move_model(
                self.model, "cpu", move_params=False, move_grads=True
            )
            gc.collect()
            torch.cuda.empty_cache()

    @torch.no_grad()
    def move_model(
        self,
        model: torch.nn.Module,
        device: str,
        move_params: bool = True,
        move_grads: bool = True,
    ) -> torch.nn.Module:
        """Move model parameters and gradient buffers to the specified device."""
        if isinstance(model, DistributedDataParallel):
            for buffers in [model.buffers, model.expert_parallel_buffers]:
                for buffer_idx in range(len(buffers)):
                    if device == "cpu":
                        buffers[buffer_idx].offload_to_cpu(
                            move_params=move_params, move_grads=move_grads
                        )
                    elif device == "cuda":
                        buffers[buffer_idx].reload_from_cpu(
                            move_params=move_params, move_grads=move_grads
                        )
                    else:
                        raise ValueError(
                            f"Invalid device: {device}. Only 'cpu' and 'cuda' are supported."
                        )
        elif isinstance(
            model, (FullyShardedDataParallelV1, FullyShardedDataParallelV2)
        ):
            if device == "cpu":
                model.param_and_grad_buffer.offload_to_cpu(move_params, move_grads)
            elif device == "cuda":
                model.param_and_grad_buffer.reload_from_cpu(
                    move_params=move_params, move_grads=move_grads
                )
            else:
                raise ValueError(
                    f"Invalid device: {device}. Only 'cpu' and 'cuda' are supported."
                )
        else:
            if move_params:
                new_state_dict = {}
                for name, item in model.state_dict().items():
                    if isinstance(item, torch.Tensor):
                        item = item.detach().to(
                            device=device, non_blocking=True, copy=True
                        )
                    new_state_dict[name] = item
                model.load_state_dict(new_state_dict)
        return model

    def move_optimizer(self, device: str):
        """Move optimizer state to the specified device."""
        if isinstance(self.optimizer, ChainedOptimizer):
            optimizer_state = self.optimizer.state
        else:
            optimizer_state = self.optimizer._get_state()
        for _, state in optimizer_state.items():
            for k, v in state.items():
                if torch.is_tensor(v):
                    if device == "cpu" and v.is_cuda:
                        state[k] = v.to("cpu")
                    elif device == "cuda" and not v.is_cuda:
                        state[k] = v.to("cuda")

    def save_checkpoint(
        self,
        weights_path: str,
        optimizer_path: Optional[str] = None,
        tokenizer_path: Optional[str] = None,
        **kwargs,
    ):
        """Save a checkpoint of the value model.

        The value head is the model's ``output_layer`` and is saved as part of
        the normal Megatron dist-checkpoint — no separate value-head sidecar.
        """
        if self._train_step_state is not None:
            raise RuntimeError(
                "finish or abort the value train step before checkpointing"
            )

        if not torch.distributed.is_initialized():
            raise RuntimeError(
                "Distributed process group is not initialized. Cannot save checkpoint."
            )

        maybe_enable_msc(weights_path)

        original_save_path = self.mcore_state.cfg.checkpoint.save

        try:
            maybe_finalize_async_save(
                self.mcore_state,
                ckpt_cfg=self.mcore_state.cfg.checkpoint,
                blocking=False,
            )
            self.mcore_state.cfg.checkpoint.save = weights_path

            optimizer_to_save = None
            scheduler_to_save = None
            if optimizer_path is not None:
                if self.optimizer is not None:
                    optimizer_to_save = self.optimizer
                if self.scheduler is not None:
                    scheduler_to_save = self.scheduler

            if self.should_disable_forward_pre_hook:
                self.disable_forward_pre_hook()
            if self.scheduler is not None:
                # Megatron-Bridge copies consumed_train_samples into scheduler.num_steps
                # on checkpoint resume (override_opt_param_scheduler). This is defined
                # as RL steps x GBS, where GBS is consistent with Bridge thus this
                # normalizes the warmup and decay to RL steps instead of samples.
                self.mcore_state.train_state.consumed_train_samples = (
                    self.scheduler.num_steps
                )

            # Save Megatron backbone checkpoint
            save_checkpoint(
                state=self.mcore_state,
                model=[self.model],
                optimizer=optimizer_to_save,
                opt_param_scheduler=scheduler_to_save,
                num_floating_point_operations_so_far=self.mcore_state.train_state.floating_point_operations_so_far,
                checkpointing_context=self.checkpointing_context,
            )

            maybe_finalize_async_save(
                self.mcore_state,
                ckpt_cfg=self.mcore_state.cfg.checkpoint,
                blocking=True,
                terminate=True,
            )

            if self.should_disable_forward_pre_hook:
                self.enable_forward_pre_hook()

            torch.distributed.barrier()
            print(f"Saved value model checkpoint to {weights_path}")

        except Exception as e:
            print(f"Failed to save value checkpoint to {weights_path}: {e}")
            raise
        finally:
            self.mcore_state.cfg.checkpoint.save = original_save_path

    def load_checkpoint(self, weights_path: str, optimizer_path: Optional[str] = None):
        """Load a checkpoint for the value model."""
        raise NotImplementedError(
            "Loading checkpoints outside of init is not yet implemented for MegatronValueWorker."
        )

    def finish_inference(self, *, preserve_train_step: bool = False) -> None:
        """Offload model params to CPU after inference."""
        state = self._train_step_state
        if state is not None:
            if (
                not preserve_train_step
                or not self._keep_resident
                or not state.inference_paused
            ):
                raise RuntimeError(
                    "an open value train step requires a matching resident inference pause"
                )
            self.model.train()
            state.inference_paused = False
            return
        if preserve_train_step:
            raise RuntimeError("no value train step is open to resume")

        if not self._keep_resident:
            self.model = self.move_model(
                self.model, "cpu", move_params=True, move_grads=False
            )
            gc.collect()
            torch.cuda.empty_cache()

    def finish_training(self) -> None:
        """Offload model, gradients, and optimizer to CPU after training."""
        if self._train_step_state is not None:
            raise RuntimeError(
                "finish or abort the value train step before inference/offload"
            )
        # MambaMixer.train(False), called by eval(), refreshes its inference cache
        # from A_log (-torch.exp(A_log.float())). Do this before model offload frees
        # CUDA parameter storage; refreshing afterward would read invalid storage.
        self.model.eval()
        if self._keep_resident:
            return
        self.model = self.move_model(
            self.model, "cpu", move_params=True, move_grads=True
        )

        if (
            hasattr(self, "optimizer")
            and self.optimizer is not None
            and not self.optimizer_cpu_offload
        ):
            self.move_optimizer("cpu")

        # Same transient caches the policy clears before refit; see
        # clear_transient_megatron_caches.
        if self.cfg["megatron_cfg"].get("clear_memory_caches_before_refit"):
            clear_transient_megatron_caches(self.model)

        gc.collect()
        torch.cuda.empty_cache()


@ray.remote(
    runtime_env=get_runtime_env_for_policy_worker("megatron_policy_worker")
)  # pragma: no cover
class MegatronValueWorker(MegatronValueWorkerImpl):
    pass
