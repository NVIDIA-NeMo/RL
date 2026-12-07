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

"""TRT-LLM WorkerExtension for NCCL / IPC weight synchronisation.

Injected into TRT-LLM's RayGPUWorker via ``ray_worker_extension_cls``.

- ``update_weights_from_collective`` — NCCL broadcast via
  ``packed_broadcast_consumer``, used in non-colocated mode.
- ``update_weights_via_ipc_zmq`` — CUDA IPC handles streamed over a
  per-GPU ZMQ socket, used in colocated mode (NCCL can't form a group
  when train and inference processes share the same physical GPU).
"""

import gc
import inspect
import os
import re
import time
from collections import OrderedDict
from typing import Any, Optional

import torch
import zmq
from tensorrt_llm.executor.ray.utils import control_action_decorator
from tensorrt_llm.llmapi.rlhf_utils import WorkerExtension

from nemo_rl.models.generation.trtllm.quantization import fp8 as fp8_quantization
from nemo_rl.models.policy.utils import (
    IPCProtocol,
    calculate_aligned_size,
    rebuild_cuda_tensor_from_ipc,
)
from nemo_rl.utils import dsv41_delta_refit as _dsv41_delta
from nemo_rl.utils.packed_tensor import packed_broadcast_consumer

_DSV41_ENGINE_SUPPLIED = (".gate.e_score_correction_bias_img",)

# Disable TRT-LLM weight loader's ThreadPoolExecutor: serial loading keeps
# all copies on the caller's stream (same as NCCL writes), so the existing
# stream-level sync in packed_broadcast_consumer covers them without us
# needing defensive cross-stream synchronize() calls. Also lower peak memory.
os.environ.setdefault("TRT_LLM_DISABLE_LOAD_WEIGHTS_IN_PARALLEL", "True")


def _require_fp8_refit_hooks(model_loader: Any) -> None:
    """Require TRT-LLM hooks for transactional FP8 refits."""
    required_hooks = (
        "begin_update_weights",
        "finalize_update_weights",
        "abort_update_weights",
    )
    missing_hooks = [
        hook_name
        for hook_name in required_hooks
        if not callable(getattr(model_loader, hook_name, None))
    ]
    if missing_hooks:
        raise RuntimeError(
            "FP8 refit requires TRT-LLM weight-update hooks. "
            f"Missing APIs: {missing_hooks}."
        )


class NcclExtension(WorkerExtension):
    """NCCL-based weight update extension for TRT-LLM Ray workers.

    Attributes set by TRT-LLM's mixin injection (from ``RayGPUWorker``):
        self.engine    – ``PyExecutor`` instance
        self.device_id – int GPU ordinal

    The extension has no constructor of its own, so the refit state below is
    declared here and populated by the refit setup calls.
    """

    # Routed-expert prefix -> expert ids this rank stores (see
    # fp8_quantization.build_local_expert_lookup); None converts every expert.
    _local_expert_lookup: Optional[fp8_quantization.LocalExpertLookup] = None
    # nccl_reshard: per-PP-stage bulk communicators, the transfer plan, the misc
    # broadcast's (shape, dtype) map, and the bulk param -> local slot specs.
    pp_comm_groups: Optional[dict[int, Any]] = None
    nccl_reshard_refit_info: Optional[dict[str, Any]] = None
    misc_state_dict_info: Optional[dict[str, Any]] = None
    hf_to_local_param_map: Optional[Any] = None
    # nccl_reshard: converted expert stacks waiting for one batched reload, and
    # the expert prefix -> MoE weight-owner module map (built once).
    _pending_bulk_reload: Optional[dict[str, Any]] = None
    _moe_weight_owner_map: Optional[dict[str, Any]] = None
    # nccl_reshard env knobs, parsed in prepare_nccl_reshard_refit_info.
    # Converted bytes to accumulate before one ``model_loader.reload`` call:
    # every reload walks the whole module tree, so batching keeps that host cost
    # off the transfer's critical path; 0 means one reload per received stack.
    _reload_batch_bytes: int = 2 << 30
    # Receive streams across PP stages.
    _refit_num_streams: int = 2
    # DeepSeek-V4.1 per-layer & delta refit state.
    _dsv41_lm_cache: Any = None
    _dsv41_plan: Optional[dict] = None
    _dsv41_local: Optional[dict] = None
    _dsv41_static: Optional[dict] = None
    _dsv41_groups: Optional[dict] = None
    _dsv41_seen: Optional[dict] = None
    _dsv41_stats: Optional[dict] = None
    _dsv41_delta_units: Optional[dict] = None
    _dsv41_delta_num_units: int = 0
    _dsv41_delta_base_ok: bool = False
    _dsv41_units_now: Optional[set] = None
    _dsv41_plan_now: Optional[dict] = None
    _dsv41_moe_names: Optional[dict] = None
    _dsv41_refits_done: int = 0
    _DSV41_LAYER_RE = re.compile(r"^layers\.(\d+)\.")
    _DSV41_EXPERT_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.")
    _DSV41_MOE_MODULE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")
    _DSV41_DROP_PREFIXES = _dsv41_delta.ENGINE_DROPS_PREFIXES
    _DSV41_DROP_KEYS = _dsv41_delta.ENGINE_DROPS_KEYS
    _DSV41_ALWAYS_SKIP = ("draft_model", ".engram.multi_head_embedding")

    # ------------------------------------------------------------------ #
    #  Collective initialisation (called once during setup)
    # ------------------------------------------------------------------ #

    # Park the executor loop while the refit group is built: its NCCL collectives
    # deadlock against the blocking ncclCommInitRank (seen as a 600 s watchdog kill).
    @control_action_decorator
    def init_collective(
        self,
        rank_prefix: int,
        ip: str,
        port: int,
        world_size: int,
        train_world_size: int,
    ) -> None:
        from nemo_rl.distributed.stateless_process_group import StatelessProcessGroup

        assert torch.distributed.is_initialized(), (
            "TRT-LLM backend requires torch.distributed to be initialized before init_collective"
        )
        local_rank = torch.distributed.get_rank()
        rank = train_world_size + rank_prefix + local_rank

        pg = StatelessProcessGroup(
            master_address=ip,
            port=port,
            rank=rank,
            world_size=world_size,
        )
        pg.init_nccl_communicator(device=self.device_id)
        self.model_update_group = pg

    # ------------------------------------------------------------------ #
    #  GPU profiling (runs inside each nsys-wrapped GPU worker)
    # ------------------------------------------------------------------ #

    def start_gpu_profiling(self) -> None:
        """Start CUDA profiler on this GPU worker (nsys capture-range trigger)."""
        torch.cuda.profiler.start()

    def stop_gpu_profiling(self) -> None:
        """Stop CUDA profiler on this GPU worker."""
        torch.cuda.profiler.stop()

    # ------------------------------------------------------------------ #
    #  Refit metadata (weight name → (shape, dtype) mapping)
    # ------------------------------------------------------------------ #

    def prepare_refit_info(self, state_dict_info: dict[str, Any]) -> None:
        marker = state_dict_info.get(_dsv41_delta.MARKER)
        if marker is not None:
            state_dict_info = {
                k: v for k, v in state_dict_info.items() if k != _dsv41_delta.MARKER
            }
        self.state_dict_info = state_dict_info
        model = self.engine.model_engine.model
        self._local_expert_lookup = None
        if self._dsv41_lm() is not None:
            self._dsv41_prepare(state_dict_info)
            self._dsv41_delta_units = None
            self._dsv41_delta_base_ok = False
            if marker is not None:
                self._dsv41_delta_prepare(marker)
            return
        if fp8_quantization.is_quantized_expert_refit(model.model_config.quant_config):
            fp8_quantization.validate_routed_experts(state_dict_info)
            _require_fp8_refit_hooks(self.engine.model_engine.model_loader)
            # Every rank receives the full expert stacks but loads only its
            # own slots; convert just those (EP16: 32 of 512 experts).
            self._local_expert_lookup = fp8_quantization.build_local_expert_lookup(
                model
            )

    # ------------------------------------------------------------------ #
    #  NCCL weight receive + reload
    # ------------------------------------------------------------------ #

    def update_weights_from_collective(
        self,
        *,
        drain: bool = True,
        recompute_kv: bool = False,
    ) -> bool:
        """Receive weights via NCCL broadcast and update model parameters.

        Args:
            drain: If True (default), wait for all in-flight requests to
                drain before applying weights — exclusive engine access.
                If False, the swap happens at a scheduler step boundary
                with in-flight requests still in the engine (in-flight
                weight update).
            recompute_kv: If True, call ``recompute_active_requests()`` after
                the refit: in-flight requests are re-prefilled under the new
                weights and the prefix cache is reset. If False, in-flight
                requests keep decoding with their current KV cache. With
                ``drain=True`` there are no in-flight requests, so True reduces
                to a prefix-cache reset.
        """
        assert hasattr(self, "state_dict_info") and self.state_dict_info is not None, (
            "state_dict_info not set — call prepare_refit_info first"
        )
        with self.engine.control_action(drain=drain):
            try:
                # Delegate the whole refit lifecycle to WorkerExtension: begin
                # unwraps a torch.compile'd model (without which load_weights
                # matches nothing and allow_partial_loading silently keeps the
                # old weights), finish re-wraps it and resets the prefix cache.
                # The device is already quiesced -- py_executor's
                # _handle_control_request synchronizes before releasing the
                # barrier control_action waits on.
                if self._dsv41_lm() is not None:
                    items, _verify = self._dsv41_delta_begin()
                    self.begin_weight_update()
                    if self._dsv41_units_now is None or len(self._dsv41_units_now) > 0:
                        packed_broadcast_consumer(
                            iterator=items,
                            group=self.model_update_group,
                            src=0,
                            post_unpack_func=self._dsv41_receive,
                        )
                        self._dsv41_flush()
                    self._finish_refit(recompute_kv)
                    self._dsv41_delta_base_ok = True
                else:
                    self.begin_weight_update()
                    packed_broadcast_consumer(
                        iterator=iter(self.state_dict_info.items()),
                        group=self.model_update_group,
                        src=0,
                        post_unpack_func=self._reload_bucket,
                    )
                    self._finish_refit(recompute_kv)
            except Exception:
                self._dsv41_groups = self._dsv41_seen = self._dsv41_stats = None
                self._dsv41_plan_now = self._dsv41_units_now = None
                self._dsv41_delta_base_ok = False
                self.engine.model_engine.model_loader.abort_update_weights()
                raise

        return True

    # ------------------------------------------------------------------ #
    #  IPC weight receive + reload (colocated mode)
    # ------------------------------------------------------------------ #

    def get_zmq_address(self) -> str:
        # Trainer side binds the same path (per-GPU UUID) so workers sharing
        # the same physical GPU meet on one socket.
        return f"ipc:///tmp/{self.report_device_id()}.sock"

    def maybe_init_zmq(self) -> None:
        if hasattr(self, "zmq_socket"):
            return
        self.zmq_context = zmq.Context()
        self.zmq_socket = self.zmq_context.socket(zmq.REP)
        self.zmq_socket.setsockopt(zmq.SNDTIMEO, 120000)
        self.zmq_socket.setsockopt(zmq.RCVTIMEO, 120000)
        self.zmq_socket.setsockopt(zmq.LINGER, 0)
        self.zmq_socket.connect(self.get_zmq_address())

    @control_action_decorator
    def update_weights_via_ipc_zmq(self) -> bool:
        """Receive weights via CUDA-IPC + ZMQ, reload model.

        Trainer sends ``(ipc_handle, list_keys, used_bytes)`` chunks; end of
        refit is signalled by ``IPCProtocol.COMPLETE``.
        """
        assert hasattr(self, "state_dict_info") and self.state_dict_info is not None, (
            "state_dict_info not set — call prepare_refit_info first"
        )
        model_engine = self.engine.model_engine
        model = model_engine.model

        buffer = None
        weights = None
        try:
            self.maybe_init_zmq()
            self.begin_weight_update()

            while True:
                payload = self.zmq_socket.recv_pyobj()

                if payload == IPCProtocol.COMPLETE:
                    self.zmq_socket.send(IPCProtocol.ACK.value.encode())
                    break

                ipc_handle, list_keys, used_bytes = payload
                buffer = rebuild_cuda_tensor_from_ipc(ipc_handle, self.device_id)

                weights = {}
                offset = 0
                for key in list_keys:
                    shape, dtype = self.state_dict_info[key]
                    if isinstance(shape, list):
                        shape = torch.Size(shape)
                    size_in_bytes = dtype.itemsize * shape.numel()
                    weights[key] = (
                        buffer[offset : offset + size_in_bytes]
                        .view(dtype=dtype)
                        .view(shape)
                    )
                    offset += calculate_aligned_size(size_in_bytes)

                assert offset == used_bytes, (
                    f"IPC payload offset mismatch: computed={offset}, sent={used_bytes}. "
                    "Likely stale state_dict_info (wrong shape/dtype for some key)."
                )

                if fp8_quantization.is_quantized_expert_refit(
                    model.model_config.quant_config
                ):
                    weights = fp8_quantization.load_weights(
                        weights.items(),
                        is_mx=fp8_quantization.is_mxfp8_model(
                            model.model_config.quant_config
                        ),
                        local_experts=self._local_expert_lookup,
                    )
                    # The mapper may retain split QKVZ/BA views across IPC chunks;
                    # detach them before ACK lets the trainer reuse the buffer.
                    weights = fp8_quantization.clone_mapper_staging_weights(weights)

                model_engine.model_loader.reload(
                    model,
                    weights,
                    allow_partial_loading=True,
                )
                torch.cuda.current_stream().synchronize()

                # Drop views before ACK — trainer reuses the buffer on the
                # next chunk, lingering views would read corrupted data.
                del weights, buffer
                weights = None
                buffer = None
                self.zmq_socket.send(IPCProtocol.ACK.value.encode())

            self.finalize_weight_update()
            self.finish_weight_update()
            gc.collect()
            torch.cuda.empty_cache()
            return True
        except Exception:
            model_engine.model_loader.abort_update_weights()
            raise

    def cleanup_zmq(self) -> None:
        """Close ZMQ socket if open — called from worker shutdown."""
        if hasattr(self, "zmq_socket"):
            self.zmq_socket.close()
            del self.zmq_socket
        if hasattr(self, "zmq_context"):
            self.zmq_context.destroy()
            del self.zmq_context

    # ------------------------------------------------------------------ #
    #  Utilities
    # ------------------------------------------------------------------ #

    def report_device_id(self) -> str:
        from tensorrt_llm._torch.utils import get_device_uuid

        return get_device_uuid(self.device_id)

    # ------------------------------------------------------------------ #
    #  Per-bucket reload shared by the collective and nccl_reshard paths
    # ------------------------------------------------------------------ #
    def _finish_refit(self, recompute_kv: bool) -> None:
        """Finalize a refit inside control_action."""
        self.finalize_weight_update()
        if recompute_kv:
            # Re-prefill in-flight requests under the new weights; this
            # also resets the prefix cache (NVIDIA/TensorRT-LLM#17937).
            self.engine.recompute_active_requests()
        self.finish_weight_update()

    def _reload_bucket(self, weight_list) -> None:
        """Convert routed experts if the engine is FP8/MXFP8, then reload."""
        model_engine = self.engine.model_engine
        model = model_engine.model
        quant_config = model.model_config.quant_config
        if fp8_quantization.is_quantized_expert_refit(quant_config):
            weights = fp8_quantization.load_weights(
                weight_list,
                is_mx=fp8_quantization.is_mxfp8_model(quant_config),
                local_experts=self._local_expert_lookup,
            )
        else:
            weights = dict(weight_list)
        model_engine.model_loader.reload(
            model,
            weights,
            allow_partial_loading=True,
        )

    # ------------------------------------------------------------------ #
    #  DeepSeek-V4.1: per-layer & delta refit via DeepseekV41WeightLoader
    # ------------------------------------------------------------------ #
    def _dsv41_lm(self):
        cached = self._dsv41_lm_cache
        if cached is None:
            cached = False
            try:
                from tensorrt_llm._torch.models.modeling_deepseekv41 import (
                    DeepseekV41ForCausalLM,
                )
            except ImportError:
                DeepseekV41ForCausalLM = None
            if DeepseekV41ForCausalLM is not None:
                for module in self.engine.model_engine.model.modules():
                    if isinstance(module, DeepseekV41ForCausalLM):
                        cached = module
                        break
            self._dsv41_lm_cache = cached
        return cached or None

    def _dsv41_group(self, name: str):
        """Decoder layer index, 'global', or None for tensors the engine does not hold."""
        if name.startswith(self._DSV41_DROP_PREFIXES) or name in self._DSV41_DROP_KEYS:
            return None
        if ".engram.embed." in name:
            raise ValueError(
                f"DeepSeek-V4.1 refit received frozen Engram table {name!r}; "
                "the trainer must exclude it so the engine keeps the released table."
            )
        match = self._DSV41_LAYER_RE.match(name)
        return int(match.group(1)) if match is not None else "global"

    def _dsv41_group_or_none(self, name: str):
        if ".engram.embed." in name:
            return None
        return self._dsv41_group(name)

    def _dsv41_checkpoint_dir(self) -> Optional[str]:
        model_config = getattr(self.engine.model_engine.model, "model_config", None)
        pretrained = getattr(model_config, "pretrained_config", None)
        return getattr(pretrained, "_name_or_path", None)

    def _dsv41_prepare(self, state_dict_info: dict) -> None:
        lm = self._dsv41_lm()
        plan: dict = {}
        for name in state_dict_info:
            group = self._dsv41_group(name)
            if group is not None:
                plan[group] = plan.get(group, 0) + 1
        num_layers = int(lm.config.num_hidden_layers)
        missing = [layer for layer in range(num_layers) if layer not in plan]
        if missing or "global" not in plan:
            raise ValueError(
                f"DeepSeek-V4.1 refit: missing tensors for layers {missing[:8]}"
                f"{' or embedding/head' if 'global' not in plan else ''}"
            )
        local: dict = {}
        self._dsv41_moe_names = {}
        for name, module in lm.named_modules():
            match = self._DSV41_MOE_MODULE_RE.search(name)
            if match is None:
                continue
            self._dsv41_moe_names[int(match.group(1))] = name
            ids = getattr(module, "initial_local_expert_ids", None)
            if ids is None:
                ids = getattr(
                    getattr(module, "backend", None), "initial_local_expert_ids", None
                )
            local[int(match.group(1))] = (
                None if ids is None else frozenset(int(i) for i in ids)
            )
        for layer in lm.model.layers:
            if len(layer._parameters) > 0:
                raise NotImplementedError(
                    f"DeepSeek-V4.1 refit: {type(layer).__name__} owns parameters directly"
                )
        self._dsv41_check_layout(state_dict_info)
        self._dsv41_plan, self._dsv41_local = plan, local

    def _dsv41_check_layout(self, state_dict_info: dict) -> None:
        """Validate that exported shapes/dtypes match the checkpoint's native MXFP4/FP8 layout."""
        import json

        from safetensors import safe_open

        ckpt = self._dsv41_checkpoint_dir()
        index = os.path.join(ckpt or "", "model.safetensors.index.json")
        if not os.path.exists(index):
            return
        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        sent = {
            name for name in state_dict_info if self._dsv41_group(name) is not None
        }
        unknown = sorted(sent - set(weight_map))
        by_shard: dict = {}
        for name in sent - set(unknown):
            by_shard.setdefault(weight_map[name], []).append(name)
        dtypes = {
            "BF16": torch.bfloat16,
            "F32": torch.float32,
            "F8_E4M3": torch.float8_e4m3fn,
            "F8_E8M0": torch.float8_e8m0fnu,
            "I8": torch.int8,
            "U8": torch.uint8,
        }
        differ = []
        for shard, names in by_shard.items():
            with safe_open(os.path.join(ckpt, shard), "pt", device="cpu") as f:
                for name in names:
                    sl = f.get_slice(name)
                    want = (
                        tuple(sl.get_shape()),
                        dtypes.get(sl.get_dtype(), sl.get_dtype()),
                    )
                    shape, dtype = state_dict_info[name]
                    if (tuple(shape), dtype) != want:
                        differ.append(
                            f"{name}: sent {tuple(shape)} {dtype}, checkpoint {want[0]} {want[1]}"
                        )
        expected = {
            name for name in weight_map if self._dsv41_group_or_none(name) is not None
        }
        not_sent = sorted(expected - sent)
        static = [name for name in not_sent if name.endswith(_DSV41_ENGINE_SUPPLIED)]
        not_sent = [
            name for name in not_sent if not name.endswith(_DSV41_ENGINE_SUPPLIED)
        ]
        self._dsv41_static = {}
        for name in static:
            with safe_open(
                os.path.join(ckpt, weight_map[name]), "pt", device="cpu"
            ) as f:
                self._dsv41_static[name] = f.get_tensor(name)
        if unknown or differ or not_sent:
            raise ValueError(
                "DeepSeek-V4.1 refit: export does not match checkpoint layout: "
                f"{len(unknown)} unknown {unknown[:4]}, "
                f"{len(not_sent)} missing {not_sent[:4]}, "
                f"{len(differ)} shape/dtype mismatches {differ[:4]}"
            )

    def _dsv41_receive(self, weight_list) -> None:
        if self._dsv41_groups is None:
            self._dsv41_groups, self._dsv41_seen = {}, {}
            self._dsv41_stats = {
                "t0": time.time(),
                "load_s": 0.0,
                "kept": 0,
                "layers": 0,
                "copy_s": 0.0,
                "copy_bytes": 0,
            }
        plan = (
            self._dsv41_plan_now
            if self._dsv41_plan_now is not None
            else self._dsv41_plan
        )
        local, seen, groups = self._dsv41_local, self._dsv41_seen, self._dsv41_groups
        for name, tensor in weight_list:
            group = self._dsv41_group(name)
            if group is None:
                continue
            seen[group] = seen.get(group, 0) + 1
            expert = self._DSV41_EXPERT_RE.match(name)
            ids = None if expert is None else local.get(int(expert.group(1)))
            if ids is None or int(expert.group(2)) in ids:
                copy_start = time.time()
                groups.setdefault(group, {})[name] = tensor.detach().to(
                    "cpu", copy=True
                )
                self._dsv41_stats["copy_s"] += time.time() - copy_start
                self._dsv41_stats["copy_bytes"] += (
                    tensor.numel() * tensor.element_size()
                )
                self._dsv41_stats["kept"] += 1
            if group != "global" and seen[group] == plan[group]:
                units = self._dsv41_units_now
                if units is None or (2 * group + 1) in units:
                    self._dsv41_load_group(group)

    def _dsv41_skip_modules(self, group) -> list:
        lm = self._dsv41_lm()
        skip = list(self._DSV41_ALWAYS_SKIP)
        if group == "global":
            return skip + ["model.layers."]
        num_layers = len(lm.model.layers)
        skip += [f"model.layers.{j}." for j in range(num_layers) if j != group]
        for name, module in lm.named_modules():
            if (
                name
                and not name.startswith("model.layers.")
                and len(module._parameters) > 0
            ):
                skip.append(name)
        return skip

    def _dsv41_load_group(self, group) -> None:
        from tensorrt_llm._torch import pinned_weight_staging
        from tensorrt_llm._torch.models.modeling_deepseekv41 import (
            DeepseekV41Engram,
            DeepseekV41WeightLoader,
        )

        weights = self._dsv41_groups.pop(group, {})
        if group != "global":
            prefix = f"layers.{group}."
            weights.update(
                {
                    k: v
                    for k, v in (self._dsv41_static or {}).items()
                    if k.startswith(prefix)
                }
            )
        lm = self._dsv41_lm()
        t0 = time.time()
        loader = DeepseekV41WeightLoader(lm)
        skip = self._dsv41_skip_modules(group)
        with torch.no_grad(), pinned_weight_staging.staging_scope():
            loader._load_weights_impl(weights, skip_modules=skip)
        prefix = "model." if group == "global" else f"model.layers.{group}."
        for name, module in lm.named_modules():
            if isinstance(module, DeepseekV41Engram) and name.startswith(prefix):
                module._gate_norm_product = None
        if torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()
        self._dsv41_stats["load_s"] += time.time() - t0
        self._dsv41_stats["layers"] += 1

    def _dsv41_load_rest(self, layers: list, with_global: bool) -> None:
        """Load non-MoE layer updates (and optional globals) in one loader walk."""
        from tensorrt_llm._torch import pinned_weight_staging
        from tensorrt_llm._torch.models.modeling_deepseekv41 import (
            DeepseekV41Engram,
            DeepseekV41WeightLoader,
        )

        weights: dict = {}
        for layer in layers:
            weights.update(self._dsv41_groups.pop(layer, {}))
        prefixes = tuple(f"layers.{layer}." for layer in layers)
        weights.update(
            {
                k: v
                for k, v in (self._dsv41_static or {}).items()
                if k.startswith(prefixes)
            }
        )
        if with_global:
            weights.update(self._dsv41_groups.pop("global", {}))
        lm = self._dsv41_lm()
        t0 = time.time()
        chosen = set(layers)
        skip = list(self._DSV41_ALWAYS_SKIP)
        skip += [
            f"model.layers.{j}."
            for j in range(len(lm.model.layers))
            if j not in chosen
        ]
        skip += [self._dsv41_moe_names[layer] for layer in layers]
        if not with_global:
            for name, module in lm.named_modules():
                if (
                    name
                    and not name.startswith("model.layers.")
                    and len(module._parameters) > 0
                ):
                    skip.append(name)
        loader = DeepseekV41WeightLoader(lm)
        with torch.no_grad(), pinned_weight_staging.staging_scope():
            loader._load_weights_impl(weights, skip_modules=skip)
        reset = (
            ("model.",)
            if with_global
            else tuple(f"model.layers.{layer}." for layer in layers)
        )
        for name, module in lm.named_modules():
            if isinstance(module, DeepseekV41Engram) and name.startswith(reset):
                module._gate_norm_product = None
        if torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()
        self._dsv41_stats["load_s"] += time.time() - t0
        self._dsv41_stats["layers"] += len(layers) + int(with_global)

    def _dsv41_flush(self) -> None:
        groups, seen, stats = (
            self._dsv41_groups,
            self._dsv41_seen,
            self._dsv41_stats,
        )
        if groups is None:
            return
        self._dsv41_refits_done += 1
        plan = (
            self._dsv41_plan_now
            if self._dsv41_plan_now is not None
            else self._dsv41_plan
        )
        incomplete = {
            group: (seen.get(group, 0), count)
            for group, count in plan.items()
            if group != "global" and seen.get(group, 0) != count
        }
        if incomplete or seen.get("global", 0) != plan.get("global", 0):
            self._dsv41_groups = self._dsv41_seen = self._dsv41_stats = None
            self._dsv41_plan_now = None
            raise RuntimeError(
                f"DeepSeek-V4.1 refit incomplete: {incomplete}, "
                f"global {seen.get('global', 0)}/{plan.get('global', 0)}"
            )
        try:
            deferred = sorted(group for group in groups if group != "global")
            if deferred:
                self._dsv41_load_rest(
                    deferred, with_global=bool(plan.get("global", 0))
                )
            elif plan.get("global", 0):
                self._dsv41_load_group("global")
        finally:
            self._dsv41_groups = self._dsv41_seen = self._dsv41_stats = None
            self._dsv41_plan_now = None
        gc.collect()
        print(
            f"[refit] dsv41 #{self._dsv41_refits_done}: {stats['layers']} groups loaded, "
            f"{stats['kept']} tensors kept; loader {stats['load_s']:.1f} s, "
            f"total {time.time() - stats['t0']:.1f} s",
            flush=True,
        )

    def _dsv41_delta_prepare(self, marker) -> None:
        names = [
            name for name in self.state_dict_info if self._dsv41_group(name) is not None
        ]
        dropped = len(self.state_dict_info) - len(names)
        if dropped:
            raise NotImplementedError(
                f"DeepSeek-V4.1 delta refit: trainer sends {dropped} tensors the engine drops"
            )
        num_layers = _dsv41_delta.num_layers_of(names)
        units = _dsv41_delta.num_units(num_layers)
        if tuple(marker[0]) != (units + 1,) or num_layers != len(
            self._dsv41_lm().model.layers
        ):
            raise ValueError(
                f"DeepSeek-V4.1 delta refit: mask shape {tuple(marker[0])} does not match "
                f"{units} units in {num_layers} layers"
            )
        missing = [
            layer for layer in range(num_layers) if layer not in self._dsv41_moe_names
        ]
        if missing:
            raise NotImplementedError(
                f"DeepSeek-V4.1 delta refit: no MoE module in layers {missing[:4]}"
            )
        self._dsv41_delta_units = {
            name: _dsv41_delta.unit_of(name, num_layers) for name in names
        }
        self._dsv41_delta_num_units = units

    def _dsv41_delta_begin(self):
        units = self._dsv41_delta_units
        self._dsv41_plan_now = self._dsv41_units_now = None
        if units is None:
            return iter(self.state_dict_info.items()), False
        count = self._dsv41_delta_num_units
        mask = torch.zeros(count + 1, dtype=torch.uint8, device="cuda")
        self.model_update_group.broadcast(mask, src=0)
        torch.cuda.current_stream().synchronize()
        return self._dsv41_delta_select(mask.tolist())

    def _dsv41_delta_select(self, mask: list):
        units, count = self._dsv41_delta_units, self._dsv41_delta_num_units
        selected = {unit for unit in range(count) if mask[unit]}
        num_layers = (count - 1) // 2
        others = {u for u in range(count) if u == 2 * num_layers or u % 2 == 0}
        if selected and not others <= selected:
            raise RuntimeError(
                "DeepSeek-V4.1 delta refit: refit must include all non-expert units; "
                f"missing {sorted(others - selected)[:6]}"
            )
        if len(selected) != count and not self._dsv41_delta_base_ok:
            raise RuntimeError(
                "DeepSeek-V4.1 delta refit: engine has not completed a full refit before delta"
            )
        self._dsv41_delta_base_ok = False
        items = [
            (name, info)
            for name, info in self.state_dict_info.items()
            if units[name] in selected
        ]
        plan: dict = {}
        for name, _info in items:
            group = self._dsv41_group(name)
            plan[group] = plan.get(group, 0) + 1
        self._dsv41_units_now, self._dsv41_plan_now = selected, plan
        return iter(items), bool(mask[count])

    # ------------------------------------------------------------------ #
    #  nccl_reshard (shard-to-shard) refit
    # ------------------------------------------------------------------ #
    # The trainer reshards the routed experts straight into each engine's
    # EP-local slots over one communicator per PP stage (that stage's train
    # ranks + this engine layout's ranks); everything else rides the misc
    # packed broadcast on model_update_group, loaded by _reload_bucket.
    @control_action_decorator
    def init_nccl_reshard_comm_group(
        self,
        rank_prefix: int,
        pp_ips: list[str],
        pp_ports: list[int],
        pp_size: int,
        train_ranks_per_stage: int,
        sub_world_size: int,
    ) -> None:
        """Join the bulk-path communicator of every PP stage.

        Parked at a step boundary for the same reason as ``init_collective``:
        ncclCommInitRank across train + inference ranks deadlocks against the
        executor loop's own NCCL object collectives.
        """
        from nemo_rl.distributed.refit_watchdog import RELEASE_GRACE_S, release_within
        from nemo_rl.distributed.stateless_process_group import StatelessProcessGroup

        assert torch.distributed.is_initialized(), (
            "TRT-LLM backend requires torch.distributed to be initialized before "
            "init_nccl_reshard_comm_group"
        )
        gen_rank_in_group = (
            train_ranks_per_stage + rank_prefix + torch.distributed.get_rank()
        )
        stale_groups = list((self.pp_comm_groups or {}).values())
        self.pp_comm_groups = {}
        torch.cuda.empty_cache()
        for stage in range(pp_size):
            print(
                f"  refit: reshard rendezvous [gen] stage={stage} "
                f"addr={pp_ips[stage]}:{pp_ports[stage]} "
                f"rank={gen_rank_in_group} world_size={sub_world_size}",
                flush=True,
            )
            group = StatelessProcessGroup(
                master_address=pp_ips[stage],
                port=pp_ports[stage],
                rank=gen_rank_in_group,
                world_size=sub_world_size,
            )
            group.init_nccl_communicator(device=self.device_id)
            self.pp_comm_groups[stage] = group
        for previous in stale_groups:
            release_within(
                previous.abort, RELEASE_GRACE_S, "a previous reshard bulk communicator"
            )
        refit_info = self.nccl_reshard_refit_info
        if refit_info is not None:
            self.hf_to_local_param_map = self._build_expert_local_param_map(refit_info)

    def prepare_nccl_reshard_refit_info(self, refit_info: dict) -> None:
        """Keep the per-layer transfer plan and map its bulk params to local slots."""
        from nemo_rl.weight_sync.nccl_reshard_utils import (
            _STR_TO_DTYPE,
            restore_refit_info_placements,
        )

        # Parsed here, before any refit: a bad value raised mid-receive would
        # leave the trainers blocked on sends that are never received.
        self._reload_batch_bytes = int(
            os.environ.get("NRL_TRTLLM_REFIT_RELOAD_BATCH_BYTES", str(2 << 30))
        )
        self._refit_num_streams = int(os.environ.get("NRL_REFIT_NUM_STREAMS", "2"))
        self.nccl_reshard_refit_info = restore_refit_info_placements(refit_info)
        model = self.engine.model_engine.model
        quant_config = model.model_config.quant_config
        # The local-expert lookup doubles as the slot oracle for the bulk
        # specs, so build it for bf16 engines too.
        self._local_expert_lookup = fp8_quantization.build_local_expert_lookup(model)
        if self._local_expert_lookup is None:
            raise RuntimeError(
                "nccl_reshard refit needs the MoE modules' initial_local_expert_ids "
                "(none found, or an expert load balancer is active)"
            )
        if fp8_quantization.is_quantized_expert_refit(quant_config):
            _require_fp8_refit_hooks(self.engine.model_engine.model_loader)
        misc_meta = self.nccl_reshard_refit_info.get("misc_meta", {})
        self.misc_state_dict_info = {
            name: (torch.Size(meta["shape"]), _STR_TO_DTYPE[meta["dtype"]])
            for name, meta in misc_meta.items()
        }
        if self.pp_comm_groups:
            self.hf_to_local_param_map = self._build_expert_local_param_map(
                self.nccl_reshard_refit_info
            )

    def _build_expert_local_param_map(self, refit_info: dict):
        """One LocalParamSpec per grouped routed-expert projection.

        ``pre`` allocates a canonical ``[E_local, out, in]`` bf16 staging
        buffer for this rank's EP slice, ``post`` turns it into per-expert HF
        entries (FP8/MXFP8 for quantized engines) and hands them to TRT-LLM's
        reload. The EP slice must be the slots TRT-LLM loads
        (``initial_local_expert_ids``); a mismatch is an error, never a
        silent partial update.
        """
        from torch.distributed._tensor import Shard

        from nemo_rl.weight_sync.nccl_reshard_utils import (
            _STR_TO_DTYPE,
            HFToLocalParamMap,
            LocalParamSpec,
            RefitCtx,
        )
        from nemo_rl.weight_sync.xferdtensor_python import local_shard_slices

        pp_comm_groups = self.pp_comm_groups
        if not pp_comm_groups:
            raise RuntimeError(
                "nccl_reshard refit mapping needs the per-PP-stage communicators"
            )
        lookup = self._local_expert_lookup
        assert lookup is not None, "prepare_nccl_reshard_refit_info must run first"
        device = torch.device("cuda", self.device_id)
        specs = {}
        for layer_name in refit_info["layer_names"]:
            for param_info in refit_info["per_layer_params"][layer_name]:
                name = param_info["name"]
                projection = param_info.get("grouped_expert_proj")
                if projection is None:
                    raise NotImplementedError(
                        "TRT-LLM nccl_reshard refit moves grouped routed experts only; "
                        f"bulk param {name!r} would need this engine's TP layout"
                    )
                bad_dims = [
                    placement.dim
                    for placement in param_info["dst_placements"]
                    if isinstance(placement, Shard) and placement.dim != 0
                ]
                if bad_dims:
                    raise ValueError(
                        f"{name!r}: TRT-LLM experts shard on EP only (dst Shard dims "
                        f"{bad_dims} unsupported)"
                    )
                stage = param_info.get("pp_stage", 0)
                if stage not in pp_comm_groups:
                    raise RuntimeError(f"no reshard communicator for PP stage {stage}")
                rank = pp_comm_groups[stage].rank
                slices = local_shard_slices(param_info, rank)
                global_shape = tuple(param_info["global_shape"])
                local_shape = []
                for size, sl in zip(global_shape, slices):
                    start = 0 if sl.start is None else sl.start
                    stop = size if sl.stop is None else sl.stop
                    local_shape.append(stop - start)
                local_shape = tuple(local_shape)
                expert_start = 0 if slices[0].start is None else slices[0].start
                expert_ids = list(range(expert_start, expert_start + local_shape[0]))
                prefix = name.rsplit(f".{projection}.weight", 1)[0]
                expected = lookup(prefix)
                if expected is None:
                    raise RuntimeError(
                        f"{name!r}: no MoE module for expert prefix {prefix!r} on this rank"
                    )
                if list(expected) != expert_ids:
                    raise RuntimeError(
                        f"{name!r}: reshard EP slice {expert_ids[0]}..{expert_ids[-1]} "
                        f"differs from TRT-LLM's local slots "
                        f"{list(expected)[0]}..{list(expected)[-1]}"
                    )
                dtype_value = param_info.get("dtype")
                dtype = (
                    dtype_value
                    if isinstance(dtype_value, torch.dtype)
                    else _STR_TO_DTYPE.get(str(dtype_value))
                )
                if dtype is None:
                    raise ValueError(
                        f"{name!r}: unsupported wire dtype {dtype_value!r}"
                    )

                def pre(_base, shape=local_shape, dtype=dtype):
                    return RefitCtx(buf=torch.empty(shape, dtype=dtype, device=device))

                def post(
                    ctx, prefix=prefix, projection=projection, expert_ids=expert_ids
                ):
                    self._queue_received_experts(
                        prefix, projection, expert_ids, ctx.buf
                    )

                specs[name] = LocalParamSpec(
                    base=None, pre=pre, post=post, wire_dtype=dtype
                )
        return HFToLocalParamMap(specs=specs)

    def _convert_received_experts(
        self, prefix: str, projection: str, expert_ids: list[int], stack: torch.Tensor
    ) -> dict:
        """Turn one received ``[E_local, out, in]`` stack into loader-ready tensors."""
        model = self.engine.model_engine.model
        quant_config = model.model_config.quant_config
        if fp8_quantization.is_quantized_expert_refit(quant_config):
            weights: dict = {}
            fp8_quantization.convert_expert_projection_stack(
                weights,
                prefix=prefix,
                projection=projection,
                tensor=stack,
                expert_ids=expert_ids,
                is_mx=fp8_quantization.is_mxfp8_model(quant_config),
            )
            return weights
        # bf16 engines load the staging views directly; keep them alive until
        # the batched reload has copied them (record_stream is on the caller).
        return {
            f"{prefix}.{expert_id}.{projection}.weight": expert
            for expert_id, expert in zip(expert_ids, stack.unbind(0))
        }

    def _queue_received_experts(
        self, prefix: str, projection: str, expert_ids: list[int], stack: torch.Tensor
    ) -> None:
        """Convert one received stack and reload it, batched under the byte budget."""
        weights = self._convert_received_experts(prefix, projection, expert_ids, stack)
        pending = self._pending_bulk_reload
        if pending is None:
            pending = self._pending_bulk_reload = {"weights": {}, "bytes": 0}
        pending["weights"].update(weights)
        pending["bytes"] += sum(t.numel() * t.element_size() for t in weights.values())
        if pending["bytes"] >= self._reload_batch_bytes:
            self._flush_received_experts()

    @staticmethod
    def _direct_expert_load_enabled() -> bool:
        """Load received expert stacks straight into their MoE modules.

        ``model_loader.reload`` walks every module of the model per call and
        ends with a stream synchronize, so each call stalls the receive loop
        until every transfer enqueued so far has landed. The direct path replays
        the loader's MoE branch for just the modules the queued stacks belong
        to and leaves the copies enqueued. NRL_TRTLLM_REFIT_DIRECT_EXPERT_LOAD=0
        falls back to the loader.
        """
        return os.environ.get("NRL_TRTLLM_REFIT_DIRECT_EXPERT_LOAD", "1") != "0"

    def _moe_weight_owners(self) -> dict:
        """``expert prefix -> module`` for every MoE weight owner, built once."""
        owners = self._moe_weight_owner_map
        if owners is not None:
            return owners
        from tensorrt_llm._torch.moe.fused_moe.weight_owner import (
            is_moe_weight_owner,
        )

        owners = {}
        for name, module in self.engine.model_engine.model.named_modules():
            if not is_moe_weight_owner(module):
                continue
            # The loader addresses ConfigurableMoE's weight-owning backend by
            # its parent's name (see _load_weights_impl_v2).
            if name.endswith(".backend"):
                name = name[: -len(".backend")]
            owners[name] = module
        self._moe_weight_owner_map = owners
        return owners

    def _moe_weight_owner(self, prefix: str) -> Any:
        """The MoE weight owner of an expert prefix, matched as a dotted suffix.

        Owners are named from the engine's root module, while weight prefixes
        are named from the module the mapper loads into: a VLM wrapper
        (Qwen3.5) nests its decoder under ``llm.``, and the mapper is bound to
        that decoder only once ``load_weights`` has run.
        """
        owners = self._moe_weight_owners()
        module = owners.get(prefix)
        if module is not None:
            return module
        matches = [
            owner for name, owner in owners.items() if name.endswith("." + prefix)
        ]
        if len(matches) != 1:
            # Every queued weight is a routed expert: no single match means the
            # owner names no longer line up with the weight names.
            raise RuntimeError(
                f"expected one TRT-LLM MoE weight owner for expert prefix "
                f"{prefix!r}, found {len(matches)} (known owners: "
                f"{sorted(owners)[:4]}...)"
            )
        owners[prefix] = matches[0]
        return matches[0]

    def _load_expert_weights_direct(self, weights: dict) -> dict:
        """Replay the loader's per-module MoE branch for the queued stacks.

        This copies upstream TRT-LLM code at the pinned ``[tool.trtllm].ref``:
        the per-module branch of ``_load_weights_impl_v2``
        (tensorrt_llm/_torch/models/modeling_utils.py) and, for mappers that
        take ``allow_partial_loading`` (Qwen3.5), the ``preprocess_weights``
        call of the model's ``load_weights``. Other mappers (Qwen3 MoE) inherit
        the base no-op that returns None, and their models never call it, so
        it is skipped. It skips the
        ``params_map`` rename, ``should_skip_module``,
        ``does_require_special_handling`` and ``mark_consumed`` steps, which do
        not apply to routed-expert stacks; re-check this copy on every TRT-LLM
        bump.

        Returns the weights that no MoE module claimed: only entries the mapper
        filtered out of every owner's prefix (loaded by the generic loader
        afterwards).
        """
        model_loader = self.engine.model_engine.model_loader
        mapper = model_loader.weight_mapper
        if mapper is None:
            return weights
        preprocess = mapper.preprocess_weights
        if "allow_partial_loading" in inspect.signature(preprocess).parameters:
            weights = preprocess(weights, allow_partial_loading=True)
        # "<prefix>.<expert>.<projection>.<leaf>" -> "<prefix>"
        prefixes = {name.rsplit(".", 3)[0] for name in weights if name.count(".") >= 3}
        leftover = dict(weights)
        for prefix in sorted(prefixes):
            module = self._moe_weight_owner(prefix)
            module_weights = mapper.filter_weights(prefix, weights)
            if not module_weights:
                continue
            module_name = prefix.rsplit(".", 1)[-1]
            if mapper.is_special_instance_module(module):
                mapper.handle_special_instance_module(
                    module, module_name, module_weights, allow_partial_loading=True
                )
            else:
                module.load_weights(
                    weights=[module_weights], allow_partial_loading=True
                )
            for key in list(leftover):
                if key.startswith(prefix + "."):
                    del leftover[key]
        return leftover

    def _flush_received_experts(self) -> None:
        """Reload every queued converted stack in one loader call."""
        pending = self._pending_bulk_reload
        if not pending or not pending["weights"]:
            return
        weights = pending["weights"]
        self._pending_bulk_reload = {"weights": {}, "bytes": 0}
        model_engine = self.engine.model_engine
        if self._direct_expert_load_enabled():
            weights = self._load_expert_weights_direct(weights)
        if weights:
            model_engine.model_loader.reload(
                model_engine.model, weights, allow_partial_loading=True
            )

    def _recv_bulk_params(self) -> None:
        """Receive every bulk param of every PP stage into its local slots."""
        from nemo_rl.weight_sync.xferdtensor import DTensorRef, xferdtensor

        refit_info = self.nccl_reshard_refit_info
        pp_comm_groups = self.pp_comm_groups
        param_map = self.hf_to_local_param_map
        stage_params = OrderedDict()
        for layer_name in refit_info["layer_names"]:
            for param_info in refit_info["per_layer_params"][layer_name]:
                stage_params.setdefault(param_info.get("pp_stage", 0), []).append(
                    param_info
                )
        num_streams = max(1, min(self._refit_num_streams, len(stage_params)))
        streams = [torch.cuda.Stream() for _ in range(num_streams)]
        events = {}
        for idx, (stage, params) in enumerate(stage_params.items()):
            if (idx - num_streams) in events:
                events[idx - num_streams].synchronize()
            stream = streams[idx % num_streams]
            with torch.cuda.stream(stream):
                group = pp_comm_groups[stage]
                for param_info in params:
                    spec = param_map.get(param_info["name"])
                    assert spec is not None, (
                        f"nccl_reshard_refit: {param_info['name']!r} has no local spec "
                        "(its weights would be discarded)"
                    )
                    ctx = spec.materialize()
                    xferdtensor(
                        None,
                        param_info["src_mesh_info"],
                        param_info["src_placements"],
                        DTensorRef(ctx.buf, param_info["global_shape"]),
                        param_info["dst_mesh_info"],
                        param_info["dst_placements"],
                        group,
                        stream,
                    )
                    if spec.post is not None:
                        spec.post(ctx)
                    del ctx
                # Whatever is still queued belongs to this stage's stream.
                self._flush_received_experts()
                event = torch.cuda.Event()
                event.record()
                events[idx] = event
        self._flush_received_experts()
        torch.cuda.synchronize()

    def _receive_and_load_misc_params(self) -> None:
        """Misc params: the collective path's packed broadcast + per-bucket reload."""
        misc_state_dict_info = self.misc_state_dict_info or {}
        if not misc_state_dict_info:
            return
        packed_broadcast_consumer(
            iterator=iter(misc_state_dict_info.items()),
            group=self.model_update_group,
            src=0,
            post_unpack_func=self._reload_bucket,
        )

    def nccl_reshard_refit(
        self, refit_timeout_s=None, *, drain: bool = True, recompute_kv: bool = False
    ) -> bool:
        """Receive a refit shard-to-shard, then the misc broadcast, then finalize.

        Same engine bracket as ``update_weights_from_collective``: ``drain``
        picks exclusive access at a step boundary (True) or the in-flight
        weight update (False, ``recompute_kv`` as there); the refit lifecycle
        (torch.compile unwrap, deferred weight processing, prefix-cache reset)
        is delegated to ``WorkerExtension`` via ``begin_weight_update`` /
        ``finalize_weight_update`` / ``finish_weight_update``.
        """
        refit_info = self.nccl_reshard_refit_info
        if refit_info is None:
            raise RuntimeError(
                "prepare_nccl_reshard_refit_info must run before the refit"
            )
        if not self.pp_comm_groups:
            raise RuntimeError("init_nccl_reshard_comm_group must run before the refit")
        if self.hf_to_local_param_map is None:
            self.hf_to_local_param_map = self._build_expert_local_param_map(refit_info)
        with self.engine.control_action(drain=drain):
            try:
                self.begin_weight_update()
                self._recv_bulk_params()
                torch.cuda.empty_cache()
                self._receive_and_load_misc_params()
                self._finish_refit(recompute_kv)
            except Exception:
                # Drop converted stacks of the failed refit; never reload them later.
                self._pending_bulk_reload = None
                self.engine.model_engine.model_loader.abort_update_weights()
                raise
        return True
