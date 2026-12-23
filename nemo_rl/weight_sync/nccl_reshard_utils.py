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

"""Refit metadata builders and lightweight wrapper types for nccl_reshard.

This module provides:
- MeshInfo: lightweight DeviceMesh-compatible wrapper that doesn't require a
  shared torch.distributed process group (needed for cross-world transfers)
- Placement rules: mapping param names to TP/EP sharding strategies
- build_nccl_reshard_refit_info: compute per-layer param metadata for refit
- make_nccl_reshard_refit_info_wire_safe: convert placements and meshes into
  plain dicts/lists before the refit metadata crosses a process boundary
- restore_refit_info_placements: undo msgspec dict-flattening of placements
  and meshes on the receiving side

The transfer kernel (``xferdtensor``) and its ``DTensorRef`` src/dst wrapper
live in ``nemo_rl/weight_sync/xferdtensor.py`` — import both from there.
"""

import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, cast, runtime_checkable

import torch
from torch.distributed._tensor import Shard
from torch.distributed.tensor.placement_types import Replicate

# =========================================================================
# MeshInfo — lightweight mesh wrapper type
# =========================================================================


class MeshInfo:
    """Lightweight mesh metadata compatible with xferdtensor.

    Provides the same .mesh / ._mesh interface as DeviceMesh but without
    requiring torch.distributed process groups -- allowing xferdtensor
    to read mesh topology across separate torch.distributed worlds.
    """

    def __init__(self, rank_tensor: torch.Tensor):
        self.mesh = rank_tensor
        self._mesh = rank_tensor

    @property
    def ndim(self):
        return self.mesh.ndim


# =========================================================================
# Per-param refit interface — backend-agnostic
# =========================================================================


@dataclass
class RefitCtx:
    """Handoff between a param's ``pre`` and ``post`` refit hooks.

    The transfer API (xferdtensor) reads only ``buf``: bulk weights use
    canonical HF layout. Quantized sources use BF16; unquantized sources retain
    their dtype. Metadata and receiver buffers use the same transfer dtype.
    ``extra`` is provided for flexible, backend-specific state.

    Use case:
    - vLLM merged params tracks the merged param slice in ``extra["region"]``
    """

    buf: torch.Tensor
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class LocalParamSpec:
    """A backend's recipe for transferring one HF param via ``xferdtensor``.

        base: base form of the param tensor.
        pre:  ``base -> RefitCtx``; materializes the transfer subject/object
            in RefitCtx.buf. If ``None``, ``RefitCtx(buf=base)`` is used.
            e.g., stack grouped MoE expert params.
            e.g., Create a temporary buffer for the merged param.
        post: ``RefitCtx -> None``; runs after xferdtensor
            e.g., copy back the received buffer into the merged param.
        wire_dtype: dtype required for ``RefitCtx.buf``, defaulting to BF16.
            Independent of the dtype or quantization format of local storage.

    Layout-specific backends can receive into canonical storage in ``pre``, load
    each logical component in ``post``, and use a transport-level finalizer after
    all components land. FlashInfer TRTLLM uses this path for grouped experts.
    """

    base: Any
    pre: Optional[Callable[[Any], "RefitCtx"]] = None
    post: Optional[Callable[["RefitCtx"], None]] = None
    wire_dtype: torch.dtype = torch.bfloat16

    def materialize(self) -> RefitCtx:
        """Prepare the buffer and check the dtype declared by this spec."""
        ctx = self.pre(self.base) if self.pre is not None else RefitCtx(buf=self.base)
        if ctx.buf.dtype != self.wire_dtype:
            raise ValueError(
                f"Refit buffer dtype {ctx.buf.dtype} does not match "
                f"wire_dtype {self.wire_dtype}."
            )
        return ctx


@dataclass
class HFToLocalParamMap:
    """``hf_name -> LocalParamSpec`` container returned by build_hf_to_local_param_map.

    Holds LocalParamSpec for each HF param name.
    """

    specs: dict[str, LocalParamSpec] = field(default_factory=dict)

    def get(
        self, hf_name: str, default: Optional[LocalParamSpec] = None
    ) -> Optional[LocalParamSpec]:
        """Spec for ``hf_name`` or ``default`` (``None``); loops assert non-None."""
        return self.specs.get(hf_name, default)


# =========================================================================
# Per-param refit interface — per-backend protocol
# =========================================================================


@runtime_checkable
class RefitBuilderInterface(Protocol):
    """Structural contract for an nccl_reshard refit backend (train src / gen dst).

    A backend builds its ``hf_name -> LocalParamSpec`` map once via
    :meth:`build_hf_to_local_param_map`, then its ``nccl_reshard_refit`` loop drives
    each param's transfer through the spec's ``pre``/``post`` hooks.
    """

    def build_hf_to_local_param_map(self, refit_info: dict) -> HFToLocalParamMap:
        """Build the unified ``hf_name -> LocalParamSpec`` map for nccl_reshard refit."""
        ...


# =========================================================================
# Placement rules (from xferdtensor/src/placement_rules.py)
# =========================================================================

# FFN column-parallel suffixes: TP shards along dim 0 (output / intermediate).
COLUMN_PARALLEL_SUFFIXES = ("gate_proj.weight", "up_proj.weight")
# FFN row-parallel suffix: TP shards along dim 1 (input dimension).
ROW_PARALLEL_SUFFIXES = ("down_proj.weight",)


def get_tp_shard_dim(param_name: str) -> Optional[int]:
    """Return the TP shard dim for an FFN weight, or None if not TP-sharded.

    gate/up are column-parallel (dim 0), down is row-parallel (dim 1).  MoE
    experts shard on EP not TP, so they return None here — ``get_placements``
    routes experts through ``_get_expert_tp_shard_dim`` instead.
    """
    if ".experts." in param_name:
        return None
    if param_name.endswith(COLUMN_PARALLEL_SUFFIXES):
        return 0
    if param_name.endswith(ROW_PARALLEL_SUFFIXES):
        return 1
    return None


def is_expert_param(param_name: str) -> bool:
    """Return True if the parameter is a MoE expert weight (sharded by EP)."""
    return ".experts." in param_name


# FFN projection weights (dense MLP + per-expert MoE) — bulk xferdtensor path.
FFN_PROJ_WEIGHT_SUFFIXES = (
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
)
# Grouped-GEMM MoE experts (e.g. Qwen3.5-VL) exported as pre-stacked 3D tensors
# with gate+up fused: ``experts.gate_up_proj`` [E, 2*inter, hidden] and
# ``experts.down_proj`` [E, hidden, inter] — no per-expert index, no ``.weight``.
FFN_GROUPED_EXPERT_SUFFIXES = (
    "experts.gate_up_proj",
    "experts.down_proj",
)


def is_nccl_reshard_param(param_name: str) -> bool:
    """Return True iff the param takes the xferdtensor bulk reshard path.

    FFN projection weights take the bulk path: the split ``gate_proj`` /
    ``up_proj`` / ``down_proj`` (dense MLP + per-expert MoE) and the grouped
    gate-up-fused MoE experts (``experts.gate_up_proj`` / ``experts.down_proj``).
    Everything else falls back to the misc packed_broadcast + vLLM
    ``load_weights`` path.

    Shared-expert FFN weights (``*.shared_expert.*``) are routed to misc path.
    Bare ``mtp.``-prefixed HF names are routed to misc too, because vLLM keeps
    the MTP drafter separate and updates it through ``load_weights``. That only
    covers families whose HF names keep the ``mtp.`` prefix. DeepSeek exports
    MTP under ``model.layers.N`` HF names (the ``mtp.`` appears only on the
    Megatron side), so those return True here; the caller drops them instead,
    using the layer set from ``_collect_mtp_hf_layer_names``.
    """
    if "shared_expert" in param_name:
        return False
    if param_name.startswith("mtp."):
        return False
    return param_name.endswith(FFN_PROJ_WEIGHT_SUFFIXES) or param_name.endswith(
        FFN_GROUPED_EXPERT_SUFFIXES
    )


def _get_expert_tp_shard_dim(param_name: str) -> Optional[int]:
    """Like get_tp_shard_dim but does NOT skip .experts. params."""
    if param_name.endswith(COLUMN_PARALLEL_SUFFIXES):
        return 0
    if param_name.endswith(ROW_PARALLEL_SUFFIXES):
        return 1
    return None


# =========================================================================
# Dtype lookup (used when receiving msgspec'd dtype names over the wire)
# =========================================================================

_STR_TO_DTYPE = {
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
    "torch.float32": torch.float32,
    "torch.float8_e4m3fn": torch.float8_e4m3fn,
    "torch.float8_e5m2": torch.float8_e5m2,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
}


# =========================================================================
# Placement restoration (undo msgspec dict-serialization on the wire)
# =========================================================================


def _restore_placement(p):
    """Reconstruct a single placement object after msgspec round-trip.

    vLLM's collective_rpc serializes ``Shard(N)`` to ``{"dim": N}`` and
    ``Replicate()`` to ``{}``; this restores them to real instances. No-op
    if the input is already a Shard/Replicate.
    """
    if isinstance(p, (Shard, Replicate)):
        return p
    if isinstance(p, dict):
        if "dim" in p:
            return Shard(p["dim"])
        return Replicate()
    return Replicate()


def make_nccl_reshard_refit_info_wire_safe(refit_info: dict) -> dict:
    """Copy refit metadata into types safe for vLLM's subprocess RPC.

    Importing ``megatron.core`` replaces ``torch.storage._load_from_bytes`` with
    a Megatron function, so Tensor pickles require Megatron at unpickle time.
    vLLM subprocesses may not have it importable; convert the metadata to the
    plain representation accepted by ``restore_refit_info_placements``.
    """

    def _wire_mesh(mesh):
        if isinstance(mesh, MeshInfo):
            return {"mesh": mesh.mesh.tolist()}
        return mesh

    def _wire_placement(placement):
        if isinstance(placement, Shard):
            return {"dim": placement.dim}
        if isinstance(placement, Replicate):
            return {}
        return placement

    wire_info = dict(refit_info)
    wire_layers = {}
    for layer_name, params in refit_info.get("per_layer_params", {}).items():
        wire_params = []
        for param_info in params:
            wire_param = dict(param_info)
            for key in ("src_mesh_info", "dst_mesh_info"):
                if key in wire_param:
                    wire_param[key] = _wire_mesh(wire_param[key])
            for key in ("src_placements", "dst_placements"):
                if key in wire_param:
                    wire_param[key] = [_wire_placement(p) for p in wire_param[key]]
            wire_params.append(wire_param)
        wire_layers[layer_name] = wire_params
    wire_info["per_layer_params"] = wire_layers
    return wire_info


def restore_refit_info_placements(refit_info: dict) -> dict:
    """Restore placements and meshes in ``refit_info`` after msgspec transit.

    vLLM's collective_rpc encodes ``Shard``/``Replicate`` as plain dicts and
    ``MeshInfo`` as a dict with a nested mesh list.  This rebuilds the
    original Python objects in place so that the canonical
    ``xferdtensor`` (which relies on ``isinstance(p, Shard)``) works
    correctly.  Idempotent — safe to call on already-restored ``refit_info``.
    """
    for layer_name in refit_info.get("layer_names", []):
        for param_info in refit_info.get("per_layer_params", {}).get(layer_name, []):
            param_info["src_placements"] = [
                _restore_placement(p) for p in param_info["src_placements"]
            ]
            param_info["dst_placements"] = [
                _restore_placement(p) for p in param_info["dst_placements"]
            ]
            # Reconstruct MeshInfo if serialized to dict
            for key in ("src_mesh_info", "dst_mesh_info"):
                mesh = param_info.get(key)
                if mesh is not None and not isinstance(mesh, MeshInfo):
                    if isinstance(mesh, dict) and "mesh" in mesh:
                        mesh_tensor = mesh["mesh"]
                        if not isinstance(mesh_tensor, torch.Tensor):
                            mesh_tensor = torch.tensor(mesh_tensor)
                        param_info[key] = MeshInfo(mesh_tensor)
    return refit_info


# =========================================================================
# Mesh and placement construction
# =========================================================================


def build_mesh_info(
    num_gpus: int,
    rank_offset: int,
    tp_size: int = 1,
    ep_size: int = 1,
    pp_size: int = 1,
) -> tuple:
    """Build a ``MeshInfo`` and *dim_map* from a parallelism config.

    Dims are emitted in the order ``(tp, ep, dp, pp)``, size-1 dims are
    dropped, and the survivors are reversed into the row-major rank tensor
    (outer->inner).  So the *first* surviving dim in that order becomes the
    **innermost** (rightmost, fastest-varying) axis — consecutive global ranks
    differ in it.

    Callers build separate non-expert (TP) and expert (EP/ETP) meshes. An
    expert mesh may activate both EP and expert TP. The active axes use
    Megatron's rank order, with TP innermost and EP immediately outside it:

      * **TP** in the non-expert mesh (EP dropped): ``global_rank % tp_size``
        recovers the TP coord, the standard Megatron non-expert layout.
      * **EP** in an EP-only expert mesh: ``global_rank % ep_size`` recovers
        the EP coord.
      * **ETP + EP** in a generation expert mesh: ETP is the innermost axis,
        matching Megatron-Core's expert rank generator.

    Returns:
        ``(MeshInfo, dim_map)`` where *dim_map* maps ``"tp"``/``"ep"``/``"dp"``/``"pp"``
        to the corresponding mesh-tensor axis index.
    """
    dp_size = num_gpus // (tp_size * ep_size * pp_size)
    assert dp_size * tp_size * ep_size * pp_size == num_gpus, (
        f"Cannot divide {num_gpus} GPUs into TP={tp_size} EP={ep_size} PP={pp_size} DP={dp_size}"
    )

    dim_sizes = {"tp": tp_size, "ep": ep_size, "dp": dp_size, "pp": pp_size}
    active_dims = [
        (n, dim_sizes[n]) for n in ("tp", "ep", "dp", "pp") if dim_sizes[n] > 1
    ]

    if not active_dims:
        return MeshInfo(torch.arange(rank_offset, rank_offset + num_gpus)), {}

    # Reverse to outer->inner for the row-major rank tensor
    active_dims_rev = list(reversed(active_dims))
    mesh_shape = [s for _, s in active_dims_rev]
    dim_map = {name: i for i, (name, _) in enumerate(active_dims_rev)}
    ranks = torch.arange(rank_offset, rank_offset + num_gpus).reshape(mesh_shape)
    return MeshInfo(ranks), dim_map


def get_placements(param_name: str, dim_map: dict, ndim: int) -> list:
    """Determine DTensor placements for a parameter given a *dim_map*.

    1-D params (layernorm, bias) are always fully replicated.
    Expert params shard dim 0 on EP; their ETP shard dims are shifted by +1.
    """
    num_mesh_dims = len(dim_map) or 1
    placements: list[Shard | Replicate] = [Replicate() for _ in range(num_mesh_dims)]

    if ndim < 2:
        # For 1-D params, it assumes that it is always fully replicated.
        return placements

    if is_expert_param(param_name):
        if "ep" in dim_map:
            placements[dim_map["ep"]] = Shard(0)
        # The grouped HF tensor has a leading expert dimension, so the usual
        # projection shard dimension is shifted by one for ETP. This remains
        # independent of EP's Shard(0) when both axes are active.
        tp_dim = _get_expert_tp_shard_dim(param_name)
        if tp_dim is not None and "tp" in dim_map:
            placements[dim_map["tp"]] = Shard(tp_dim + 1)
    else:
        # for non-expert params
        tp_dim = get_tp_shard_dim(param_name)
        if tp_dim is not None and "tp" in dim_map:
            placements[dim_map["tp"]] = Shard(tp_dim)

    return placements


# =========================================================================
# MoE expert param fusion
# =========================================================================

# Matches individual expert params: model.layers.X.mlp.experts.Y.proj.weight
# Anchored with ``$`` so it doesn't prefix-match FP8 ``_scale_inv`` siblings
# (scale_inv siblings take the misc refit path via ``is_nccl_reshard_param`` and
# must not appear in the per-expert weight fusion groups).
_INDIVIDUAL_EXPERT_RE = re.compile(
    r"(.+\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)


def group_expert_params_in_metadata(
    state_dict_metadata: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Group per-expert MoE params into backend-agnostic grouped HF entries.

    This function replaces expert entries in the state_dict_metadata with
    grouped-expert entries.

    For each MoE projection, stack every expert's HF param into ONE entry along
    a new leading expert dim, keeping the *HF* projection name:
      - gate_proj : [E, intermediate, hidden]
      - up_proj   : [E, intermediate, hidden]
      - down_proj : [E, hidden, intermediate]
    Each grouped entry is tagged ``grouped_expert_proj`` ("gate_proj" /
    "up_proj" / "down_proj").

    The input ``state_dict_metadata`` has a global view of the parameters.
    Non-expert params are passed through unchanged.
    """
    # Group individual expert params by (prefix, proj_type)
    expert_groups: dict[tuple[str, str], list[tuple[str, dict]]] = {}
    grouped_metadata: dict[str, dict[str, Any]] = OrderedDict()
    pre_grouped_experts = False  # whether any already-fused expert was tagged

    for name, meta in state_dict_metadata.items():
        m = _INDIVIDUAL_EXPERT_RE.match(name)
        if m:
            prefix = m.group(1)  # e.g., "model.layers.0.mlp.experts"
            proj = m.group(3)  # "gate_proj", "up_proj", "down_proj"
            expert_groups.setdefault((prefix, proj), []).append((name, meta))
        elif name.endswith("experts.gate_up_proj"):
            # Grouped-GEMM export (e.g. Qwen3.5-VL): experts arrive already
            # stacked as ``[E, 2*inter, hidden]`` with gate+up fused.  The train
            # side (``_iter_local_hf_param_shards``) un-fuses each expert into
            # canonical ``gate_proj`` / ``up_proj`` halves, so here we only
            # split the *shape* into the two ``[E, inter, hidden]`` grouped
            # entries — no un-fuse metadata needed; they then look exactly like
            # ordinary grouped gate/up.
            prefix = name[: -len(".gate_up_proj")]  # ".../experts"
            e_global, inter, hidden = meta["shape"]
            for role in ("gate_proj", "up_proj"):
                grouped_metadata[f"{prefix}.{role}.weight"] = {
                    "shape": [e_global, inter // 2, hidden],
                    "dtype": meta["dtype"],
                    "grouped_expert_proj": role,
                }
            pre_grouped_experts = True
        elif name.endswith("experts.down_proj"):
            # Already-grouped down ``[E, hidden, inter]``: canonicalize the name
            # (add ``.weight``) and tag it — indistinguishable from an ordinary
            # grouped down_proj from here on.
            grouped_metadata[f"{name}.weight"] = {
                **meta,
                "grouped_expert_proj": "down_proj",
            }
            pre_grouped_experts = True
        else:
            grouped_metadata[name] = meta

    # Dense model without any experts.
    if not expert_groups and not pre_grouped_experts:
        return state_dict_metadata

    # Stack each (prefix, proj) group into one [E, *per_expert_shape] grouped
    # HF entry.
    for (prefix, proj), entries in expert_groups.items():
        num_experts_global = len(entries)
        per_expert_shape = list(entries[0][1]["shape"])
        grouped_metadata[f"{prefix}.{proj}.weight"] = {
            "shape": [num_experts_global, *per_expert_shape],
            "dtype": entries[0][1]["dtype"],
            "grouped_expert_proj": proj,
        }

    return grouped_metadata


# =========================================================================
# Layer grouping and refit-info construction
# =========================================================================

# Match the per-layer prefix and the top-level module group for both the
# Llama/Qwen HF convention (``model.layers.N`` / ``model.embed_tokens`` /
# ``model.norm``) and the NemotronH convention (``backbone.layers.N`` /
# ``backbone.embeddings`` / ``backbone.norm_f``).  Keeping these naming-agnostic
# lets _extract_layer_name produce a stable per-layer key that matches the keys
# _build_layer_to_pp_stage emits, so PP-stage filtering works for both families.
# Capture any module prefix before ``layers.N`` so per-layer grouping works for
# any HF layout without enumerating model families: ``model.layers.N``
# (Llama/Qwen), ``model.language_model.layers.N`` (Qwen-VL), ``backbone.layers.N``
# (NemotronH), or a bare ``layers.N`` (DeepSeek).
_LAYER_RE = re.compile(r"^(?:(?P<prefix>.+)\.)?layers\.(?P<index>\d+)(?:\.|$)")
_MODEL_PREFIX_RE = re.compile(r"^((?:model|backbone)\.\w+)\.")


def _extract_layer_prefix(param_name: str) -> Optional[str]:
    """Return the module prefix before ``layers.N``.

    ``model`` / ``model.language_model`` / ``backbone`` for the usual layouts,
    ``""`` for a bare ``layers.N``, or None if the name has no ``layers.N``.
    """
    m = _LAYER_RE.match(param_name)
    if m is None:
        return None
    return m.group("prefix") or ""


def _extract_layer_name(param_name: str) -> str:
    """Extract the per-layer group name from a parameter name.

    Examples:
        ``model.layers.0.mlp.gate_proj.weight`` -> ``model.layers.0``
        ``model.language_model.layers.1.mlp.up_proj.weight``
            -> ``model.language_model.layers.1``
        ``backbone.layers.3.mixer.experts.0.down_proj.weight``
            -> ``backbone.layers.3``
        ``layers.2.ffn.shared_experts.w2.weight`` -> ``layers.2``
    """
    m = _LAYER_RE.match(param_name)
    if m:
        prefix = m.group("prefix")
        return (
            f"{prefix}.layers.{m.group('index')}"
            if prefix
            else f"layers.{m.group('index')}"
        )
    m = _MODEL_PREFIX_RE.match(param_name)
    if m:
        return m.group(1)
    return param_name.split(".")[0]


def is_blockwise_fp8_param_storage(fp8_cfg: Optional[dict[str, Any]]) -> bool:
    """Whether training stores TE blockwise FP8 weights for physical FP8 export."""
    return bool(
        fp8_cfg
        and fp8_cfg.get("fp8_param", False)
        and fp8_cfg.get("fp8_recipe") == "blockwise"
    )


def _speculative_config_carries_draft_weights(speculative_config: Any) -> bool:
    """Whether a vLLM speculative_config enables a co-trained draft speculator.

    A ``model`` without ``method`` counts: vLLM can infer the method from the
    draft checkpoint. ``num_speculative_tokens == 0`` disables speculation.
    """
    # Lazy: the vllm package __init__ imports the generation workers.
    from nemo_rl.models.generation.vllm.speculator_runtime import SPECULATOR_TYPES

    if not isinstance(speculative_config, dict):
        return False
    num_tokens = speculative_config.get("num_speculative_tokens")
    if num_tokens is not None and num_tokens <= 0:
        return False
    method = speculative_config.get("method")
    if method is None:
        return speculative_config.get("model") is not None
    return method in SPECULATOR_TYPES


def check_trtllm_nccl_reshard_bulk_params(refit_info: dict[str, Any]) -> None:
    """Reject a refit plan whose bulk params TRT-LLM cannot receive.

    The TRT-LLM destination writes grouped routed-expert stacks
    (``grouped_expert_proj``) into its EP slots and nothing else: a dense MLP
    projection also takes the bulk path (see ``is_nccl_reshard_param``) but
    would need the engine's TP layout. Which params a model has is only known
    once the trainer has built the plan, so this runs on the controller right
    after that, before the plan reaches the engines.

    Raises:
        ValueError: if any bulk param is not a grouped routed-expert stack.
    """
    unsupported = [
        param_info["name"]
        for layer_name in refit_info["layer_names"]
        for param_info in refit_info["per_layer_params"][layer_name]
        if not param_info.get("grouped_expert_proj")
    ]
    if unsupported:
        raise ValueError(
            "refit_transport='nccl_reshard' with the TRT-LLM backend moves grouped "
            f"routed experts only, but this model has {len(unsupported)} other bulk "
            f"param(s), e.g. {unsupported[:3]} (dense MLP layers). Use "
            "refit_transport=null (the collective refit) for this model."
        )


def check_nccl_reshard_refit_support(
    master_config: Any, *, check_model_config: bool = True
) -> None:
    """Validate ``master_config`` against every precondition of nccl_reshard_refit.

    Typed ``Any`` because the annotation was ``dict`` and the body reads
    ``master_config.policy`` -- attribute access a plain dict does not support. Both
    callers pass a MasterConfig object (grpo's and the single-controller's are different
    classes), so there is no one concrete type to name here; what is required is an object
    exposing ``.policy`` as a mapping.

    Collects all violations and raises a single ``ValueError`` listing them, so
    a user fixing their config can address everything in one pass rather than
    re-running after each individual failure.  No-op on success.

    Conditions checked here are everything that can be decided from
    ``master_config`` alone (no model loading, no GPU work).  The following
    additional constraint cannot be checked from config and is enforced at
    runtime by the MoE fusion regex:

      - MoE experts must use the ``...experts.N.{up_proj,down_proj}.weight``
        naming, optionally with a ``gate_proj`` sibling.  Both gated SwiGLU
        (gate_proj + up_proj) and non-gated ReLU^2 (up_proj only) are fused;
        an expert naming the fusion regex doesn't recognize falls through and
        vLLM's ``w13_weight`` / ``w2_weight`` consumers will then reject it.

    Raises:
        ValueError: if any precondition is violated.
    """
    policy = master_config.policy
    generation = policy.get("generation", {}) or {}
    megatron_cfg = policy.get("megatron_cfg", {}) or {}
    automodel_cfg = policy.get("automodel_cfg", {}) or {}
    vllm_cfg = generation.get("vllm_cfg", {}) or {}
    vllm_kwargs = generation.get("vllm_kwargs", {}) or {}
    mcore_generation_cfg = {
        **megatron_cfg,
        **(generation.get("mcore_generation_config", {}) or {}),
    }

    violations: list[str] = []

    # Non-colocated — refit happens cross-world; colocated path uses IPC.
    if generation.get("colocated", {}).get("enabled", False):
        violations.append(
            "policy.generation.colocated.enabled must be False "
            "(nccl_reshard_refit is only for disaggregated train/gen)."
        )

    # Generation backends with a destination-side HFToLocalParamMap adapter.
    backend = generation.get("backend")
    if backend not in ("vllm", "megatron", "trtllm", "sglang"):
        violations.append(
            f"policy.generation.backend must be 'vllm', 'megatron', 'trtllm', or 'sglang' (got {backend!r})."
        )

    if backend == "sglang":
        violations.extend(
            sglang_nccl_reshard_violations(
                policy, generation, check_model_config=check_model_config
            )
        )

    if backend == "vllm" and vllm_kwargs.get("enable_eplb"):
        violations.append(
            "policy.generation.vllm_kwargs.enable_eplb must be False "
            "(nccl_reshard_refit fixes the expert->rank mapping at setup; "
            "dynamic expert load balancing can change ownership afterwards)."
        )

    if vllm_cfg.get("refit_with_reload_api"):
        violations.append(
            "policy.generation.vllm_cfg.refit_with_reload_api=true is "
            "explicitly unsupported with refit_transport='nccl_reshard' "
            "(nccl_reshard_refit is its own refit path and does not use "
            "vLLM's reload_weights API)."
        )

    # nccl_reshard lacks coverage and finalization for draft.* weights.
    # MTP weights use a separate finalization path.
    speculative_config = vllm_kwargs.get("speculative_config")
    if _speculative_config_carries_draft_weights(speculative_config):
        assert isinstance(speculative_config, dict)
        violations.append(
            "policy.generation.vllm_kwargs.speculative_config.method must not be "
            f"{speculative_config.get('method')!r} "
            "(nccl_reshard_refit finalizes the target model only; co-trained "
            "drafter weights would stay partially finalized after every refit)."
        )

    # ModelOpt real-quant rollout holds packed vLLM parameters and refits
    # through vLLM's layerwise-reload weight loaders; the bulk xferdtensor
    # path writes directly into param storage, bypassing both.
    if generation.get("real_quant"):
        violations.append(
            "policy.generation.real_quant must be False "
            "(nccl_reshard_refit's bulk xferdtensor writes bypass the "
            "layerwise-reload weight loaders that ModelOpt real quant requires)."
        )
    # Fake quant folds weight quantizers and exports amax per conversion task;
    # the bulk path skips both, leaving unfolded weights and unsent amax.
    for key, quant_cfg in (
        ("policy.quant_cfg", policy.get("quant_cfg")),
        ("policy.generation.quant_cfg", generation.get("quant_cfg")),
    ):
        if quant_cfg is not None:
            violations.append(
                f"{key} must be null (nccl_reshard_refit's bulk xferdtensor "
                "writes skip ModelOpt weight folding and amax export)."
            )

    # Only Megatron training currently provides the local Bridge source views;
    # Automodel training is not supported by this transport yet.
    megatron_enabled = megatron_cfg.get("enabled", False)
    automodel_enabled = automodel_cfg.get("enabled", False)
    if not megatron_enabled:
        violations.append(
            "policy.megatron_cfg.enabled must be True "
            "(this initial version supports the Megatron train backend only)."
        )
    if automodel_enabled:
        violations.append(
            "policy.automodel_cfg.enabled must be False "
            "(this initial version supports the Megatron train backend only)."
        )

    if megatron_enabled:
        etp = megatron_cfg.get("expert_tensor_parallel_size", 1)

        # ETP with vLLM or TRT-LLM generation has not been fully tested yet.
        if backend in ("vllm", "trtllm") and etp not in (1, None):
            backend_name = "vLLM" if backend == "vllm" else "TRT-LLM"
            violations.append(
                "policy.megatron_cfg.expert_tensor_parallel_size must be 1 "
                f"for {backend_name} generation until ETP is fully tested (got {etp})."
            )

        # PP-layout knobs that _build_layer_to_pp_stage doesn't yet handle.
        if megatron_cfg.get("pipeline_model_parallel_layout") is not None:
            violations.append(
                "policy.megatron_cfg.pipeline_model_parallel_layout must be unset."
            )
        vpp = megatron_cfg.get("virtual_pipeline_model_parallel_size")
        if vpp not in (None, 1):
            violations.append(
                "policy.megatron_cfg.virtual_pipeline_model_parallel_size must be "
                f"None or 1 (got {vpp})."
            )
        if megatron_cfg.get("account_for_embedding_in_pipeline_split", False):
            violations.append(
                "policy.megatron_cfg.account_for_embedding_in_pipeline_split must be False."
            )
        if megatron_cfg.get("account_for_loss_in_pipeline_split", False):
            violations.append(
                "policy.megatron_cfg.account_for_loss_in_pipeline_split must be False."
            )

        # Bulk values use canonical HF layout and preserve unquantized source
        # dtypes. Quantized sources use BF16; destination hooks own quantization.
        fp8_cfg = megatron_cfg.get("fp8_cfg", {}) or {}
        fp8_param = fp8_cfg.get("fp8_param", False)
        if fp8_param and not fp8_cfg.get("enabled", False):
            violations.append(
                "policy.megatron_cfg.fp8_cfg.fp8_param=True requires "
                "policy.megatron_cfg.fp8_cfg.enabled=True."
            )
        if backend == "vllm":
            gen_precision = vllm_cfg.get("precision", None)
            if gen_precision not in (
                None,
                "auto",
                "bf16",
                "bfloat16",
                "fp8",
                "half",
                "float16",
                "float",
                "float32",
            ):
                violations.append(
                    f"policy.generation.vllm_cfg.precision={gen_precision!r} is not "
                    "supported by nccl_reshard_refit (use 'auto', 'bf16'/'bfloat16', "
                    "'half'/'float16', 'float'/'float32', 'fp8', or leave unset)."
                )
            # FlashInfer's MXFP8 quantizer accepts BF16/FP16 inputs. Quantized
            # sources use BF16 on the wire; unquantized sources keep their dtype.
            if (
                gen_precision == "fp8"
                and vllm_cfg.get("is_mx", False)
                and not fp8_param
                and policy.get("precision") not in ("bfloat16", "float16")
            ):
                violations.append(
                    "policy.generation.vllm_cfg.is_mx=True with unquantized training "
                    "storage requires policy.precision='bfloat16' or 'float16' "
                    f"(got {policy.get('precision')!r}); vLLM's MXFP8 quantizer "
                    "rejects FP32 wire buffers."
                )
            if is_blockwise_fp8_param_storage(fp8_cfg) and (
                gen_precision != "fp8" or vllm_cfg.get("is_mx", False)
            ):
                # This matches the source's _is_fp8_export condition. Its misc
                # stream still carries physical FP8 weights and scale_inv;
                # canonical BF16 bulk hooks do not convert those other weights.
                violations.append(
                    "Blockwise FP8 training storage requires "
                    "policy.generation.vllm_cfg.precision='fp8' and is_mx=False "
                    "because the unchanged misc refit stream contains physical "
                    "FP8 weights and scale_inv tensors."
                )

        if backend == "megatron":
            gen_pp = mcore_generation_cfg.get("pipeline_model_parallel_size", 1)
            if gen_pp != 1:
                violations.append(
                    "policy.generation.mcore_generation_config."
                    "pipeline_model_parallel_size must be 1 for nccl_reshard refit "
                    f"(got {gen_pp})."
                )

            gen_fp8_cfg = mcore_generation_cfg.get("fp8_cfg", {}) or {}
            if gen_fp8_cfg.get("enabled") and gen_fp8_cfg.get("fp8_recipe") not in (
                "mxfp8",
                "blockwise",
            ):
                violations.append(
                    "Megatron-generation nccl_reshard refit supports BF16, MXFP8, or blockwise FP8 "
                    "inference weights; policy.generation.mcore_generation_config."
                    "fp8_cfg.fp8_recipe must be 'mxfp8' or 'blockwise' when FP8 is enabled."
                )

            if (
                gen_fp8_cfg.get("enabled")
                and gen_fp8_cfg.get("fp8_recipe") == "blockwise"
                and mcore_generation_cfg.get("transformer_impl")
                == "inference_optimized"
            ):
                violations.append(
                    "Blockwise FP8 Megatron destinations require Transformer Engine "
                    "storage, not transformer_impl='inference_optimized'."
                )

            # TE caches FP8 compute weights from ordinary parameters after the
            # first inference forward. Refits do not reset is_first_microbatch.
            if (
                gen_fp8_cfg.get("enabled")
                and not gen_fp8_cfg.get("fp8_param")
                and mcore_generation_cfg.get("transformer_impl")
                != "inference_optimized"
                and not (mcore_generation_cfg.get("model_overrides") or {}).get(
                    "disable_parameter_transpose_cache"
                )
            ):
                violations.append(
                    "FP8 Megatron generation with Transformer Engine layers requires "
                    "fp8_cfg.fp8_param=True or "
                    "model_overrides.disable_parameter_transpose_cache=True in "
                    "policy.generation.mcore_generation_config for nccl_reshard "
                    "refit, so inference does not reuse stale cached FP8 weights. "
                    "A generation-side model_overrides replaces "
                    "policy.megatron_cfg.model_overrides, so copy those keys into it."
                )

    if backend == "trtllm":
        # TRT-LLM's loader needs full EP-local experts; validate every engine role.
        # Dense MLP layers are rejected later (check_trtllm_nccl_reshard_bulk_params).
        from nemo_rl.models.generation.disagg_layout import resolve_disagg_layout
        from nemo_rl.models.generation.trtllm.config import (
            TrtllmConfig,
            resolve_role_overrides,
            role_engine_config,
        )

        trtllm_generation = cast(TrtllmConfig, generation)
        if resolve_disagg_layout(trtllm_generation).enabled:
            # Idempotent, so an already-resolved config passes through as is.
            resolved = resolve_role_overrides(trtllm_generation)
            roles = {
                f"trtllm_cfg.{role}_engine": role_engine_config(resolved, role)
                for role in ("prefill", "decode")
            }
        else:
            roles = {"trtllm_cfg": generation.get("trtllm_cfg", {}) or {}}
        for label, kwargs in roles.items():
            tp = int(kwargs.get("tensor_parallel_size", 1) or 1)
            ep = int(kwargs.get("moe_expert_parallel_size", 1) or 1)
            if ep != tp:
                violations.append(
                    f"policy.generation.{label}: "
                    f"moe_expert_parallel_size ({ep}) must equal tensor_parallel_size "
                    f"({tp}) for nccl_reshard_refit (pure expert parallelism)."
                )
            if int(kwargs.get("pipeline_parallel_size", 1) or 1) != 1:
                violations.append(
                    f"policy.generation.{label}: pipeline_parallel_size must be 1 "
                    "for nccl_reshard_refit (this initial version)."
                )
    # Gen-backend restrictions. The reshard supports gen-side TP, DP, EP, and
    # Megatron ETP. vLLM experts can span TP and native DP ranks. PP is not yet
    # supported gen-side.
    if backend == "vllm":
        gen_tp = vllm_cfg.get("tensor_parallel_size", 1)
        gen_ep = vllm_cfg.get("expert_parallel_size", 1)
        gen_pp = vllm_cfg.get("pipeline_parallel_size", 1)
        # Megatron-source ETP has unit coverage but has not been fully tested
        # end to end with a vLLM destination. Keep it disabled until it has.
        train_etp = megatron_cfg.get("expert_tensor_parallel_size", 1)
        if train_etp != 1:
            violations.append(
                "policy.megatron_cfg.expert_tensor_parallel_size must be 1 "
                "for a vLLM destination with nccl_reshard refit "
                f"(got {train_etp})."
            )
        if gen_ep > 1 and (gen_tp < 1 or gen_ep % gen_tp != 0):
            violations.append(
                "policy.generation.vllm_cfg.expert_parallel_size must be a multiple "
                f"of tensor_parallel_size (got ep={gen_ep}, tp={gen_tp})."
            )
        if gen_pp != 1:
            violations.append(
                f"policy.generation.vllm_cfg.pipeline_parallel_size must be 1 (got {gen_pp})."
            )

    if violations:
        raise ValueError(
            "nccl_reshard_refit cannot be enabled with the current config:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )


def _sglang_nccl_reshard_model_type_violations(
    policy: Any, generation: Any
) -> list[str]:
    """Validate that the configured SGLang/policy model resolves to dense Qwen2."""
    config = generation["sglang_cfg"]
    hf_overrides = dict(policy.get("hf_config_overrides") or {})
    policy_model = policy.get("model_name")
    sglang_model = config.get("model_path")

    checks: list[tuple[str, str | None, dict[str, Any]]] = []
    if policy_model:
        checks.append(("policy.model_name", policy_model, hf_overrides))
    elif "model_type" in hf_overrides:
        if hf_overrides["model_type"] != "qwen2":
            return [
                "SGLang NCCL reshard currently supports dense Qwen2 only "
                f"(got hf_config_overrides model_type={hf_overrides['model_type']!r})."
            ]
    if sglang_model and sglang_model != policy_model:
        checks.append(("sglang_cfg.model_path", sglang_model, {}))
    if not checks:
        return []

    from transformers import AutoConfig

    violations: list[str] = []
    for label, source, overrides in checks:
        if "model_type" in overrides:
            model_type = overrides["model_type"]
        else:
            try:
                model_cfg = AutoConfig.from_pretrained(
                    source, trust_remote_code=True, **overrides
                )
            except Exception as exc:
                violations.append(
                    f"SGLang NCCL reshard could not verify model_type for "
                    f"{label}={source!r}: {exc}"
                )
                continue
            model_type = getattr(model_cfg, "model_type", None)
        if model_type != "qwen2":
            violations.append(
                "SGLang NCCL reshard currently supports dense Qwen2 only "
                f"(got {label}={source!r} with model_type={model_type!r})."
            )
    return violations


def _sglang_nccl_reshard_tied_embedding_violations(
    policy: Any, generation: Any
) -> list[str]:
    """Reject a trainer/serving mismatch in tied input/output embeddings.

    The trainer only sends ``lm_head.weight`` when its embeddings are untied,
    and a serving checkpoint with ``tie_word_embeddings`` drops a received
    ``lm_head.weight`` (or never receives one it needs) while still reporting
    success, so the two sides must agree before any transfer.
    """
    policy_model = policy.get("model_name")
    serving_model = generation["sglang_cfg"].get("model_path") or policy_model
    if not serving_model:
        return []
    hf_overrides = dict(policy.get("hf_config_overrides") or {})
    model_overrides = dict(policy["megatron_cfg"].get("model_overrides") or {})

    from transformers import AutoConfig

    loaded: dict[str, Any] = {}

    def tied(source: str) -> bool:
        if source not in loaded:
            loaded[source] = AutoConfig.from_pretrained(source, trust_remote_code=True)
        return bool(getattr(loaded[source], "tie_word_embeddings", False))

    try:
        if "share_embeddings_and_output_weights" in model_overrides:
            train_tied = bool(model_overrides["share_embeddings_and_output_weights"])
            train_source = "policy.megatron_cfg.model_overrides.share_embeddings_and_output_weights"
        elif "tie_word_embeddings" in hf_overrides:
            train_tied = bool(hf_overrides["tie_word_embeddings"])
            train_source = "policy.hf_config_overrides.tie_word_embeddings"
        elif policy_model:
            train_tied = tied(policy_model)
            train_source = f"policy.model_name={policy_model!r}"
        else:
            return []
        serving_tied = tied(serving_model)
    except Exception as exc:
        return [
            "SGLang NCCL reshard could not verify tie_word_embeddings for "
            f"{serving_model!r}: {exc}"
        ]
    if train_tied != serving_tied:
        return [
            "SGLang NCCL reshard requires the trainer and the SGLang checkpoint to "
            "agree on tied embeddings: the trainer has "
            f"share_embeddings_and_output_weights={train_tied} (from {train_source}) "
            f"but {serving_model!r} has tie_word_embeddings={serving_tied}, so "
            "lm_head.weight would be dropped or left stale. Make them match."
        ]
    return []


def sglang_nccl_reshard_violations(
    policy: Any, generation: Any, *, check_model_config: bool = True
) -> list[str]:
    """Return unsupported settings for the dense BF16 SGLang reshard path."""
    config = generation["sglang_cfg"]
    server = config["sglang_server_config"]
    megatron = policy["megatron_cfg"]
    violations = []
    if generation["colocated"]["enabled"]:
        violations.append("SGLang NCCL reshard requires non-colocated generation.")
    if not megatron["enabled"]:
        violations.append("SGLang NCCL reshard requires Megatron training.")
    if policy["automodel_cfg"]["enabled"]:
        violations.append("SGLang NCCL reshard does not support Automodel training.")
    if policy["precision"] != "bfloat16" or (megatron.get("fp8_cfg") or {}).get(
        "enabled"
    ):
        violations.append("SGLang NCCL reshard requires unquantized BF16 training.")
    if (megatron.get("peft") or {}).get("enabled"):
        violations.append(
            "SGLang NCCL reshard does not support Megatron PEFT/LoRA adapters: it "
            "sends the frozen base FFN weight shards rather than Megatron Bridge's "
            "merged LoRA export, so adapter updates would be lost. Set "
            "policy.generation.refit_transport=null for Megatron LoRA."
        )
    if config["quantization"]["scheme"] != "bf16":
        violations.append("SGLang NCCL reshard requires BF16 generation weights.")
    if config.get("dtype") != "bfloat16":
        violations.append("SGLang NCCL reshard generation dtype must be bfloat16.")
    if config.get("kv_cache_dtype") not in (None, "auto", "bf16", "bfloat16"):
        violations.append("SGLang NCCL reshard requires an unquantized KV cache.")
    if config["pp_size"] != 1 or config["ep_size"] != 1 or config["dp_size"] != 1:
        violations.append("SGLang NCCL reshard requires generation PP=EP=DP=1.")
    if server.get("num_gpus") not in (None, config["tp_size"]):
        violations.append("SGLang NCCL reshard currently supports one rollout engine.")
    if server["pause_generation_mode"] == "in_place":
        violations.append("SGLang NCCL reshard requires abort or retract pause mode.")
    if server["needs_offload"]:
        violations.append("SGLang NCCL reshard currently requires needs_offload=false.")
    if "cpu_offload_gb" in config and config["cpu_offload_gb"] > 0:
        violations.append(
            "SGLang NCCL reshard requires GPU-resident weights. "
            "Set sglang_cfg.cpu_offload_gb to 0 or omit it."
        )
    if config["sglang_fault_tolerance_config"].get("use_fault_tolerance"):
        violations.append("SGLang NCCL reshard engine recovery is not supported yet.")
    if check_model_config:
        model_violations = _sglang_nccl_reshard_model_type_violations(
            policy, generation
        )
        if not model_violations:
            model_violations = _sglang_nccl_reshard_tied_embedding_violations(
                policy, generation
            )
        violations.extend(model_violations)
    return violations


def check_misc_buffer_bytes_agree(plans: list[Optional[dict[str, Any]]]) -> int:
    """Return the shared packed misc-broadcast size of the trainers' plans.

    Each trainer computes ``misc_buffer_bytes`` from its own
    ``NRL_REFIT_BUFFER_MEMORY_RATIO`` and GPU memory. The packed broadcast cuts
    batches at that size, so trainers that disagree would split the stream
    differently and hang or corrupt the collective.
    """
    sizes = {plan["misc_buffer_bytes"] for plan in plans if plan is not None}
    if len(sizes) != 1:
        raise ValueError(
            "NCCL reshard trainers disagree on the packed misc-broadcast size "
            f"(misc_buffer_bytes={sorted(sizes)}). Set NRL_REFIT_BUFFER_MEMORY_RATIO "
            "identically on every trainer."
        )
    (size,) = sizes
    if not isinstance(size, int) or size <= 0:
        raise ValueError(f"misc_buffer_bytes must be a positive int, got {size!r}.")
    return size


def build_nccl_reshard_refit_info(
    state_dict_metadata: dict[str, dict[str, Any]],
    train_parallelism: dict[str, int],
    gen_parallelism: dict[str, int],
    train_world_size: int,
    gen_world_size: int,
    layer_to_pp_stage: Optional[dict[str, int]] = None,
) -> dict[str, Any]:
    """Build per-layer parameter info for nccl_reshard-based refit.

    Args:
        state_dict_metadata: ``{hf_param_name: {"shape": list, "dtype": str}}``
            The input ``state_dict_metadata`` has a global view of the parameters
        train_parallelism / gen_parallelism:
            ``{"tp_size", "ep_size", "etp_size", "pp_size"}``
        train_world_size / gen_world_size: number of GPUs per side
        layer_to_pp_stage: optional mapping from layer name to PP stage index.
            When provided (PP>1), per-stage meshes are built so each PP stage's
            train ranks + all gen ranks form an independent sub-group.

    Returns:
        ``{"layer_names": [...], "per_layer_params": {layer: [param_info, ...]},
           "pp_size": int}``
    """
    # state_dict_metadata is already pre-filtered to exclude misc params
    # (caller separates misc into a parallel dict for the
    # packed_broadcast-based misc refit path).

    # Group per-expert MoE params into backend-agnostic grouped HF entries
    # (gate_proj/up_proj/down_proj, each [E, ...]).  Grouping is universal; the
    # gen backend maps these into its own fused layout (e.g., vLLM w13/w2) gen-side.
    # No-op for dense (non-MoE) models (early return when there are no expert params)
    state_dict_metadata = group_expert_params_in_metadata(state_dict_metadata)

    pp_size = train_parallelism.get("pp_size", 1)
    tp_size = train_parallelism.get("tp_size", 1)
    ep_size = train_parallelism.get("ep_size", 1)
    etp_size = train_parallelism.get("etp_size", 1)
    use_per_stage = pp_size > 1
    if use_per_stage:
        assert layer_to_pp_stage is not None, (
            "layer_to_pp_stage must be provided when pp_size > 1"
        )

    # Non-expert params partition ranks by (tp, dp); expert params partition
    # them by (etp, ep, edp), matching MCore's separate expert rank grid.
    def _build_train_src_meshes(num_gpus: int, rank_offset: int, stage_pp: int):
        non_expert_mesh, non_expert_dim_map = build_mesh_info(
            num_gpus,
            rank_offset=rank_offset,
            tp_size=tp_size,
            ep_size=1,
            pp_size=stage_pp,
        )
        expert_mesh, expert_dim_map = build_mesh_info(
            num_gpus,
            rank_offset=rank_offset,
            tp_size=etp_size,
            ep_size=ep_size,
            pp_size=stage_pp,
        )
        return (non_expert_mesh, non_expert_dim_map), (expert_mesh, expert_dim_map)

    # Gen (dst) side.  Non-expert params are TP-sharded across the gen ranks.
    # Expert params follow the generation backend's EP/ETP layout. vLLM uses
    # TP for experts when EP=1, whereas Megatron can keep ETP=1 and replicate
    # experts across its ordinary TP ranks.
    gen_tp = gen_parallelism.get("tp_size", 1) or 1
    gen_ep = gen_parallelism.get("ep_size", 1) or 1
    # Bind to a definite int: _build_dst_meshes closes over this, and a
    # narrowed-in-place Optional would still read as int | None inside it.
    gen_etp = gen_parallelism.get("etp_size", gen_tp if gen_ep == 1 else 1)
    gen_pp = gen_parallelism.get("pp_size", 1) or 1

    def _build_dst_meshes(num_gpus: int, rank_offset: int):
        non_expert = build_mesh_info(
            num_gpus,
            rank_offset=rank_offset,
            tp_size=gen_tp,
            ep_size=1,
            pp_size=gen_pp,
        )
        expert = build_mesh_info(
            num_gpus,
            rank_offset=rank_offset,
            tp_size=gen_etp,
            ep_size=gen_ep,
            pp_size=gen_pp,
        )
        return non_expert, expert

    if use_per_stage:
        # Per-PP-stage meshes: within each sub-group, train ranks are
        # 0..train_ranks_per_stage-1 and gen ranks follow immediately after.
        train_ranks_per_stage = train_world_size // pp_size
        per_stage_src_nonexpert = {}
        per_stage_src_expert = {}
        for s in range(pp_size):
            (
                per_stage_src_nonexpert[s],
                per_stage_src_expert[s],
            ) = _build_train_src_meshes(
                train_ranks_per_stage, rank_offset=0, stage_pp=1
            )

        # dst mesh: gen ranks start at train_ranks_per_stage within each sub-group
        dst_non_expert, dst_expert = _build_dst_meshes(
            gen_world_size, rank_offset=train_ranks_per_stage
        )
    else:
        # Single global mesh pair (PP=1 or no per-stage mapping)
        (non_expert_mesh, non_expert_dim_map), (expert_mesh, expert_dim_map) = (
            _build_train_src_meshes(train_world_size, rank_offset=0, stage_pp=pp_size)
        )
        dst_non_expert, dst_expert = _build_dst_meshes(
            gen_world_size, rank_offset=train_world_size
        )

    per_layer_params: dict[str, list] = OrderedDict()
    for name, meta in state_dict_metadata.items():
        layer = _extract_layer_name(name)
        ndim = len(meta["shape"])
        expert = is_expert_param(name)
        # Pick the gen (dst) mesh: experts go to the EP/TP-expert mesh, all other
        # params to the TP non-expert mesh (identical when gen EP is off).
        dst_mesh, dst_dim_map = dst_expert if expert else dst_non_expert

        if use_per_stage:
            # Guaranteed non-None when use_per_stage (asserted above); narrow it
            # here too so the type checker sees it in this separate block.
            assert layer_to_pp_stage is not None
            if layer not in layer_to_pp_stage:
                raise KeyError(
                    f"nccl_reshard: no PP stage for layer {layer!r}. "
                    f"An out-of-range layer (e.g. MTP) or a "
                    f"layer_prefix mismatch reaches here."
                )
            stage = layer_to_pp_stage[layer]
            stage_src_mesh, stage_src_dim_map = (
                per_stage_src_expert[stage]
                if expert
                else per_stage_src_nonexpert[stage]
            )
            info = {
                "name": name,
                "global_shape": tuple(meta["shape"]),
                "dtype": meta["dtype"],
                "pp_stage": stage,
                "src_mesh_info": stage_src_mesh,
                "src_placements": get_placements(name, stage_src_dim_map, ndim),
                "dst_mesh_info": dst_mesh,
                "dst_placements": get_placements(name, dst_dim_map, ndim),
            }
        else:
            this_src_mesh, this_src_dim_map = (
                (expert_mesh, expert_dim_map)
                if expert
                else (non_expert_mesh, non_expert_dim_map)
            )
            info = {
                "name": name,
                "global_shape": tuple(meta["shape"]),
                "dtype": meta["dtype"],
                "src_mesh_info": this_src_mesh,
                "src_placements": get_placements(name, this_src_dim_map, ndim),
                "dst_mesh_info": dst_mesh,
                "dst_placements": get_placements(name, dst_dim_map, ndim),
            }

        # Propagate the grouped-expert projection tag (gate_proj/up_proj/
        # down_proj) so the train side stacks the matching per-expert tensors
        # (MegatronReshardParamSpecCollection._grouped_expert_spec) and the gen
        # backend maps the grouped HF param into its own fused layout (w13/w2).
        if "grouped_expert_proj" in meta:
            info["grouped_expert_proj"] = meta["grouped_expert_proj"]

        per_layer_params.setdefault(layer, []).append(info)

    return {
        "layer_names": list(per_layer_params.keys()),
        "per_layer_params": per_layer_params,
        "train_world_size": train_world_size,
        "gen_world_size": gen_world_size,
        "pp_size": pp_size,
        "gen_tp_size": gen_parallelism.get("tp_size", 1),
    }
