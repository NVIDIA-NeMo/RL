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
"""Stable boundary between NeMo-RL and data-plane implementations.

Wire shape adapters must support:
  * ``fields``: ``TensorDict`` with tensor leaves AND optional
    ``NonTensorStack`` / ``NonTensorData`` leaves (TQ-native non-tensor
    passthrough). TQ's storage backends handle encoding per backend
    (simple keeps Python objects; mooncake_client pickles internally).
  * ``tags``: ``list[dict[str, Any]]`` per-sample primitives (kept
    separate from ``fields`` so non-tensor metadata like
    ``input_lengths`` doesn't pollute the leaf-level schema).
  * ``keys``: per-sample string uids.
  * ``partition_id``: string-named address spaces with declared
    ``consumer_tasks`` and ``fields`` schemas.

All call sites in ``nemo_rl/algorithms``, ``nemo_rl/experience`` and
``nemo_rl/models`` go through :class:`DataPlaneClient` — never
``import transfer_queue`` directly. This is what makes the
implementation swappable.

See ``nemo_rl/data_plane/README.md`` for the full design.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, NotRequired, Sequence, TypedDict

from pydantic import (
    AllowInfNan,
    BaseModel,
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from tensordict import TensorDict

from nemo_rl.data_plane.checkpoint import CheckpointCapture
from nemo_rl.data_plane.local_disk import default_ssd_dir

DATA_PLANE_CHECKPOINT_SCHEMA_VERSION = 2
# Default SSD-tier directories, under the node's NVMe (local_disk.default_ssd_dir).
MOONCAKE_SSD_DIRNAME = "nrl_mooncake_ssd_offload"
NIXL_SSD_DIRNAME = "nrl_nixl_ssd"
SIMPLE_SSD_DIRNAME = "nrl_simple_ssd_offload"


class SsdOffloadConfig(BaseModel, extra="allow"):
    """TQ SimpleStorage SSD offload: large field values live on node-local SSD.

    Each storage unit writes under ``path`` on its own node, so no shared
    filesystem is needed; ``path: null`` is the node's NVMe
    (``local_disk.default_ssd_dir``, resolved on the driver since TQ creates
    the directory in its own actor). Values whose encoded size is ``>= threshold_bytes``
    go to SSD; smaller ones stay in host memory. The data is temporary:
    ``tq.close()`` removes it, and a run that dies without closing leaves its
    ``<path>/transfer_queue_ssd_offload/<run_id>`` directory behind.

    A data-plane checkpoint saved with ``enabled=true`` must be resumed with
    ``enabled=true`` (TQ raises at load otherwise); ``path`` and
    ``threshold_bytes`` may change between save and resume.
    """

    enabled: bool = False
    path: str | None = None  # absolute; null: the node's NVMe (dir())
    threshold_bytes: PositiveInt = 1048576  # 1 MiB

    @model_validator(mode="after")
    def _require_absolute_path(self) -> "SsdOffloadConfig":
        # Storage actors resolve a relative path against their own cwd, which
        # differs per node/process, so it would not be one node-local dir.
        if self.path is not None and not Path(self.path).is_absolute():
            raise ValueError(
                "data_plane.simple.ssd_offload.path must be an absolute "
                "node-local SSD directory, or null for the node's NVMe; got "
                f"{self.path!r}."
            )
        return self

    def dir(self) -> str:
        """The offload directory: ``path``, or the NVMe default (picked on the driver)."""
        return self.path or default_ssd_dir(SIMPLE_SSD_DIRNAME)


class SimpleStorageConfig(BaseModel, extra="allow"):
    """Sizing for ``backend="simple"``. Ignored by every other backend.

    ``num_storage_units`` scales with the cluster: TQ round-robins storage
    units over Ray nodes and recommends ``>= 2 x`` the node count. No static
    default is correct across cluster sizes, so this is required rather than
    defaulted — a class field cannot see ``cluster.num_nodes``, only the
    exemplar YAML can, via ``${mul:2, ${cluster.num_nodes}}``. Every recipe
    inherits that from the exemplar; set a plain int to pin it.
    """

    storage_capacity: int = 1000000  # max samples retained per partition
    num_storage_units: int
    # Clusters whose nodes host the units, round-robin: "all" or a list of
    # names (train, inference, teacher:<name>). None keeps TQ's own SPREAD
    # placement over every Ray node.
    storage_unit_placement: list[str] | Literal["all"] | None = None
    ssd_offload: SsdOffloadConfig = Field(default_factory=SsdOffloadConfig)
    # Retain an in-memory cut and persist it after rollout dispatch resumes.
    async_checkpoint: bool = False
    # RPC wait budget for each retained-view persist/release operation.
    checkpoint_io_timeout_s: Annotated[PositiveFloat, AllowInfNan(False)] = 600.0

    @model_validator(mode="after")
    def _validate_async_checkpoint(self) -> "SimpleStorageConfig":
        if self.async_checkpoint and self.ssd_offload.enabled:
            raise ValueError(
                "SimpleStorage async_checkpoint does not support SSD offload"
            )
        return self


class MooncakeSsdOffloadConfig(BaseModel, extra="allow"):
    """Mooncake SSD offload: segment owners spill DRAM to node-local SSD.

    Once memory use across all segments passes ``offload_threshold`` (a share
    of their total), Mooncake moves objects to the SSD of the process owning
    them, under its own subdirectory of ``path`` (node-local, absolute).
    Offload runs in every segment owner: the storage units when they are on,
    otherwise every client with a segment (see
    ``nemo_rl.data_plane.adapters.mooncake_ssd_offload``).
    Size ``path`` for about (segment owners on the node) x (peak data
    offloaded at once): owners delete the files of cleared keys every 30 s.
    Operation, cleanup and the full-disk data-loss risk are described under
    "Mooncake SSD offload" in nemo_rl/data_plane/README.md.

    On by default: data stays in memory while there is room and spills only
    past ``offload_threshold``. The first spill logs a warning, since reads of
    spilled objects go through the SSD. ``path: null`` (the default) is the
    node's NVMe: ``/raid/nrl_mooncake_ssd_offload-<uid>`` when the node mounts
    ``/raid``, else ``/tmp/nrl_mooncake_ssd_offload-<uid>``
    (``local_disk.default_ssd_dir``). Either must be a disk, not a RAM-backed
    tmpfs.
    """

    enabled: bool = True
    path: str | None = None  # absolute; null: the node's NVMe (dir())
    offload_threshold: Annotated[float, Field(gt=0, le=1)] = 0.8

    @model_validator(mode="after")
    def _require_absolute_path(self) -> "MooncakeSsdOffloadConfig":
        if self.path is not None and not Path(self.path).is_absolute():
            raise ValueError(
                "data_plane.mooncake_cpu.ssd_offload.path must be an absolute "
                f"node-local SSD directory, or null for the node's NVMe; got {self.path!r}."
            )
        return self

    def dir(self) -> str:
        """The offload directory on this node: ``path``, or the NVMe default."""
        return self.path or default_ssd_dir(MOONCAKE_SSD_DIRNAME)


class MooncakeCpuConfig(BaseModel, extra="allow"):
    """Sizing and RDMA knobs for ``backend="mooncake_cpu"``. Ignored otherwise.

    ``global_segment_size`` / ``local_buffer_size`` are per client *process*
    (one per GPU), so a node pays ``gpus_per_node x (segment + buffer)``. Under
    RDMA that memory is pinned and resident from setup, so keep the per-node
    product in mind when raising them. Under-sizing surfaces as
    ``batch_get_tensor returned None``.

    ``reuse_registered_buffers`` keeps a pool of RDMA-registered buffers alive
    instead of registering a fresh one per transfer; set false to fall back to
    upstream's per-call registration.

    ``staging_buffer_size`` is that pool's per-slot ceiling (mooncake's native
    ``BufferPool``, carved out of ``local_buffer_size``, which must be at
    least 4 x this). A bigger payload still transfers, with a transient
    registration. Raise it only when a per-key payload (one sample of one
    field) genuinely exceeds it.

    ``use_gdr`` lets CUDA-initialized clients transfer through TransferQueue's
    persistent GPU staging buffer. ``gdr_staging_buffer_mb`` is the positive
    HBM capacity of that buffer per active GDR client. CPU-only clients keep
    using the registered host-buffer path.

    ``gdr_keep_teacher_payload_on_gpu`` only matters for MOPD with
    ``use_gdr: true``. When true, each teacher keeps what it writes to the data
    plane on the GPU until the PUT: its logprobs and, with full-vocabulary MOPD,
    its hidden-state or logits payload. The GDR PUT then copies them GPU to GPU
    into its staging buffer instead of GPU -> CPU -> GPU. The cost is teacher
    GPU memory: each teacher holds its share of one prompt group's outputs until
    the PUT, which for a full-vocabulary payload is tokens x hidden (or
    vocabulary) size x payload dtype bytes, and briefly about twice that while
    it is joined and packed. Set it to false to copy them to CPU first, which
    was the behavior before this option. It is ignored without ``use_gdr``.

    Every RDMA rail on the host is offered to mooncake (see ``rdma_devices``).
    That is only safe with ``MC_ENABLE_DEST_DEVICE_AFFINITY=1``, which pins each
    transfer's peer rail to the local one by name; on a rail-isolated RoCE
    fabric a cross-rail pair has no route. It is set on RoCE-only hosts by
    ``nemo_rl.data_plane.adapters.transfer_queue_env.configure_engine_env``.
    """

    global_segment_size: int = 68719476736  # 64 GiB per client process
    # The staging pool is carved out of this buffer, one staging_buffer_size
    # slot per TQ transfer thread (MAX_BATCH_WORKER_THREADS = 4; per process,
    # not per GPU): must be >= 4 x staging_buffer_size while
    # reuse_registered_buffers is on.
    local_buffer_size: int = 2147483648  # 2 GiB = 4 TQ threads x 512 MiB
    reuse_registered_buffers: bool = True
    # A payload above this is registered per transfer instead of pooled.
    staging_buffer_size: int = 536870912  # 512 MiB per pool slot
    use_gdr: bool = False
    gdr_staging_buffer_mb: PositiveInt = 1024
    gdr_keep_teacher_payload_on_gpu: bool = True
    # >0: only CPU MooncakeStorageUnit actors own Mooncake memory (this many
    # bytes each); every other process is a client and off the save path.
    storage_unit_segment_size: NonNegativeInt = 0
    # Total units, like simple.num_storage_units; None: 2 per selected node.
    num_storage_units: PositiveInt | None = None
    # Clusters whose nodes host units: "all" or a list of names (train,
    # inference, teacher:<name>).
    storage_unit_placement: list[str] | Literal["all"] = "all"
    ssd_offload: MooncakeSsdOffloadConfig = Field(
        default_factory=MooncakeSsdOffloadConfig
    )

    def owned_segment_size(self, segment_size: int | None) -> int:
        """Bytes of Mooncake memory a process owns.

        ``segment_size`` is what the process asked for (a storage unit's size,
        or 0 for a client that owns nothing); ``None`` takes the controller's
        default, which is 0 for every client once storage units are on.
        """
        if segment_size is not None:
            return segment_size
        return 0 if self.storage_unit_segment_size else self.global_segment_size


class NixlSsdConfig(BaseModel, extra="forbid"):
    """SSD tier of the nixl storage units (see ``tq_nixl.ssd_config``).

    A put the unit's put area cannot take goes to a file under ``path``
    (node-local, absolute) through an IO area of ``staging_bytes`` (default a
    quarter of ``unit_slab_bytes``) that the unit pins beside its slab, so the
    put area keeps its configured size: with the tier on a unit holds
    ``unit_slab_bytes + staging_bytes`` of pinned memory.
    A spilled put is acknowledged once its bytes are in the IO area; the file
    write runs behind the ack on the unit's ``io_threads`` file-I/O threads,
    which also read spilled blobs back. One thread moves about 2.5 GB/s on
    NVMe, so a workload that spills a large share of every step needs several.

    On by default: a put spills only when the unit's put area is full, and the
    driver logs a warning at the first spill of a run (reads of spilled blobs
    wait for the SSD). ``path: null`` (the default) is the node's NVMe:
    ``/raid/nrl_nixl_ssd-<uid>`` when the node mounts ``/raid``, else
    ``/tmp/nrl_nixl_ssd-<uid>`` (``local_disk.default_ssd_dir``). Either must
    be a disk, not a RAM-backed tmpfs.
    """

    enabled: bool = True
    path: str | None = None  # absolute; null: the node's NVMe (dir())
    staging_bytes: PositiveInt | None = (
        None  # pinned beside the slab; None: unit_slab_bytes // 4
    )
    pickup_s: float = 10.0
    io_threads: PositiveInt = 4

    @model_validator(mode="after")
    def _require_absolute_path(self) -> "NixlSsdConfig":
        if self.path is not None and not Path(self.path).is_absolute():
            raise ValueError(
                "data_plane.nixl.ssd.path must be an absolute node-local SSD "
                f"directory, or null for the node's NVMe; got {self.path!r}."
            )
        return self


class NixlAgentConfig(BaseModel, extra="forbid"):
    """The NIXL agent every nixl client and unit creates."""

    backend_name: str = "UCX"
    backend_init_params: dict[str, Any] = Field(default_factory=dict)


class NixlStoreConfig(BaseModel, extra="allow"):
    """Sizing and placement for ``backend="nixl"``. Ignored otherwise.

    The NIXL data plane (``nemo_rl.data_plane.nixl``) is a TransferQueue storage
    backend. Storage lives in CPU ``NixlStorageUnit`` actors that own one
    registered DRAM slab each; trainer / vLLM / controller processes are clients
    that move bytes with one-sided NIXL RDMA and send small control messages
    (alloc / release) to units over ZMQ. Ray only starts the units.

    Transport: RDMA only. Clients and units refuse to start unless ``UCX_TLS``
    is an explicit RDMA list (default ``rc,cuda_copy,cuda_ipc,self,sm``, the
    NIXL refit's list) and ``UCX_NET_DEVICES`` names RDMA devices; NIXL's UCX
    backend honours those env vars over its own params.

    Unit placement, as in SimpleStorage or the Mooncake storage units:
    ``storage_unit_placement`` picks the nodes (``all``: every alive GPU node,
    or a list of clusters, ``train`` / ``inference``); ``num_storage_units``
    round-robins units over them (``None``: one per node), or
    ``storage_units_per_node`` puts that many on each of them. One unit per
    node is enough: a unit's CPU only serves small control calls while RDMA
    moves the bytes, and 2x the units measured no faster at 86 nodes. With
    ``numa="auto"`` the k-th unit on a multi-socket node is pinned (CPUs + slab
    memory) to socket ``k % sockets``; single-socket nodes are unaffected.
    """

    num_storage_units: PositiveInt | None = None
    storage_units_per_node: PositiveInt | None = None
    storage_unit_placement: list[Literal["train", "inference"]] | Literal["all"] = "all"
    # Explicit unit nodes; when unset, _init_tq resolves storage_unit_placement.
    node_ids: list[str] | None = None
    unit_slab_bytes: int = (
        17179869184  # 16 GiB put area; 20 GiB pinned with the default SSD tier
    )
    # A put over this is split at key boundaries; None: a quarter of the put
    # area (the slab).
    max_blob_bytes: PositiveInt | None = None
    numa: Literal["auto", "off"] = "auto"
    # Client registered-buffer pool: base buffers plus kept-registered oversize ones.
    client_staging_bytes: int = 1073741824  # 1 GiB per base buffer
    client_staging_buffers: PositiveInt = 2
    client_pool_max_bytes: int = 4294967296  # oversize buffers kept registered
    # Put path: zero-copy (register the caller's memory) inside this window,
    # parallel copy into a pooled buffer above parallel_copy_min_bytes.
    zero_copy_min_bytes: int = 1048576
    zero_copy_max_bytes: int = 33554432
    parallel_copy_min_bytes: int = 16777216
    # read_pin_s must be >= transfer_timeout_s + lease_margin_s (checked at
    # start): a read pins its blobs for read_pin_s.
    # None: exactly that sum, so raising the transfer timeout raises the pin.
    read_pin_s: float | None = None
    transfer_timeout_s: float = 120.0
    lease_margin_s: float = 30.0
    # Deadline of one put / get, bounding all of its waits; None: 2x transfer.
    op_timeout_s: float | None = None
    # Unfinished NIXL transfers may retain this much memory before the
    # process refuses further transfers (DataPlaneFatal).
    graveyard_max_bytes: int = 4294967296
    # Debug: report non-finite floats and all-False masks on put and get.
    debug_check_finite: bool = False
    ssd: NixlSsdConfig = Field(default_factory=NixlSsdConfig)
    nixl: NixlAgentConfig = Field(default_factory=NixlAgentConfig)
    # Hold a cut of the units' blobs and write it after rollout dispatch resumes.
    # The caller must not update or clear a key of the cut until release(): the
    # persist fails then and writes no completion marker. Single-Controller clears
    # consumed keys after training, so do not enable this for Single-Controller runs.
    async_checkpoint: bool = False
    # RPC wait budget for each held-cut persist/release operation.
    checkpoint_io_timeout_s: Annotated[PositiveFloat, AllowInfNan(False)] = 600.0


class DataPlaneConfig(TypedDict):
    """Feature-gated config; defaults to disabled.

    ``backend`` is the storage backend *inside* TransferQueue; it is owned by
    the TQ adapter, not by NeMo-RL. ``impl`` selects which adapter we go
    through.

    Backend-specific knobs live under a block named for the backend that reads
    them — ``simple:`` and ``mooncake_cpu:`` — mirroring TransferQueue's own
    ``config.yaml`` and the per-backend overlay :func:`_init_tq` builds. Only
    the block named by ``backend`` is consulted, so a config selecting
    ``simple`` never has to mention mooncake's RDMA sizing at all. An absent
    ``mooncake_cpu:`` block means "use :class:`MooncakeCpuConfig`'s
    defaults" — but ``simple:`` is **not** optional: ``num_storage_units``
    has no static default, since no single value is right across cluster
    sizes, so a ``simple`` run without the block fails validation.

    Required keys (always set in the exemplar YAML): ``enabled``, ``impl``,
    ``backend``, ``claim_meta_poll_interval_s``.

    ``storage_capacity`` / ``num_storage_units`` / ``global_segment_size`` /
    ``local_buffer_size`` used to sit at this level. A config still using that
    spelling is not rejected — the flat key is simply never read, and
    :func:`backend_config` resolves the nested block (or its defaults) as if it
    were absent. See there.
    """

    enabled: bool
    impl: Literal["transfer_queue"]
    backend: Literal["simple", "mooncake_cpu", "nixl"]
    claim_meta_poll_interval_s: float
    simple: NotRequired[SimpleStorageConfig]
    mooncake_cpu: NotRequired[MooncakeCpuConfig]
    nixl: NotRequired[NixlStoreConfig]
    controller_address: NotRequired[str]
    metrics_port: NotRequired[Annotated[int, Field(strict=True, ge=1024, le=65535)]]
    ack_timeout_ms: NotRequired[int]
    observability: NotRequired["ObservabilityConfig"]


_CHECKPOINTABLE_BACKENDS: frozenset[str] = frozenset({"simple", "mooncake_cpu", "nixl"})


def data_plane_supports_checkpointing(cfg: DataPlaneConfig) -> bool:
    """Return whether the configured backend supports complete save/load.

    Simple and Mooncake support native TQ checkpoints. The existing
    checkpointing settings decide whether a run saves data-plane state;
    normal PUTs remain memory-only. An unrecognized future backend defaults to
    unsupported until its storage payload and controller metadata are both
    known to round-trip through a checkpoint.
    """
    return cfg["backend"] in _CHECKPOINTABLE_BACKENDS


_BACKEND_MODELS: dict[str, type[BaseModel]] = {
    "simple": SimpleStorageConfig,
    "mooncake_cpu": MooncakeCpuConfig,
    "nixl": NixlStoreConfig,
}


def backend_config(cfg: DataPlaneConfig) -> Any:
    """Return the validated sizing block for ``cfg["backend"]``.

    Reads the nested block and lets the model supply anything it omits, so no
    caller ever writes a fallback. Works whether ``cfg`` came through pydantic
    (block already coerced to a model) or as a plain dict from a test.

    Sizing is read only from the nested block. A config still using the
    pre-nesting flat spelling gets this backend's defaults, not its own values.
    """
    backend = cfg["backend"]
    nested = cfg.get(backend) or {}
    if isinstance(nested, BaseModel):
        nested = nested.model_dump(exclude_unset=True)
    return _BACKEND_MODELS[backend].model_validate(nested)


def gdr_enabled(cfg: DataPlaneConfig) -> bool:
    """Return whether the selected TransferQueue backend requests GDR."""
    return cfg["backend"] == "mooncake_cpu" and bool(backend_config(cfg).use_gdr)


def storage_unit_placement(cfg: DataPlaneConfig) -> list[str] | Literal["all"] | None:
    """Where this config's storage units go, or None when they are off.

    ``mooncake_cpu``: on when ``storage_unit_segment_size > 0``. ``simple``: on
    when ``simple.storage_unit_placement`` is set.
    """
    backend = cfg["backend"]
    if backend == "mooncake_cpu":
        block = backend_config(cfg)
        return block.storage_unit_placement if block.storage_unit_segment_size else None
    # An absent simple block cannot validate: num_storage_units has no default.
    if backend == "simple" and "simple" in cfg:
        return backend_config(cfg).storage_unit_placement
    return None


class ObservabilityConfig(TypedDict):
    """Optional middleware that records per-op metrics on the client.

    Off by default. When ``enabled=True`` the factory wraps the chosen
    adapter with :class:`MetricsDataPlaneClient`. ``callback`` is
    injected programmatically (callables don't round-trip through
    YAML) — set ``cfg["observability"]["callback"] = my_fn`` before
    :func:`build_data_plane_client` to plug into wandb / file / log.
    There is no default callback: per-step metrics reach the logger via
    ``get_step_metrics``, so a per-op sink is opt-in.

    ``verify_tensor_hash`` is a correctness check, not a metric: each put
    records a per-row ``torch.hash_tensor`` fold of the row's values, mixed
    with the row's dtype and shape, and each get re-checks it, so a value
    that changes between wire-in and wire-out is reported
    (``hash/mismatches``) instead of silently training on it. It reads every
    tensor element a second time on both sides — roughly 8 ms for a 107 MB
    batch — so leave it off outside of debugging. It does not detect a
    permutation *within* a row; see ``data_plane/README.md``.
    """

    enabled: bool
    callback: NotRequired[Callable[[dict[str, Any]], None]]
    verify_tensor_hash: NotRequired[bool]


class LocalDataPlaneConfig(BaseModel, extra="allow"):
    """User configuration for process-local data transfer.

    ``max_partitions`` limits retained step batches. Set it to ``1`` for only
    the active step or ``2`` to retain one prefetched step as well.
    """

    enabled: Literal[True] = True
    impl: Literal["local"] = "local"
    max_partitions: Annotated[int, Field(ge=1)] = 2
    observability: ObservabilityConfig | None = None


DataPlaneRuntimeConfig = DataPlaneConfig | LocalDataPlaneConfig


@dataclass
class KVBatchMeta:
    """Per-batch metadata for data-plane KV operations.

    Carries the per-sample IDs (``sample_ids``) that address rows in the
    KV store plus per-row metadata (``fields``, ``sequence_lengths``,
    ``tags``) needed for downstream routing without fetching tensor data.
    Vocabulary is intentionally NeMo-RL-native rather than 1:1 with any
    specific backend — the adapter translates at the boundary.

    Two roles:
      * Result type returned by :meth:`DataPlaneClient.claim_meta` — callers
        extract ``.sample_ids`` / ``.partition_id`` and pass them to
        :meth:`get_samples` / :meth:`get_data`.
      * Argument type for the per-DP-rank fetch entrypoints.
        ``sequence_lengths`` lets the driver compute a balanced per-rank
        shard from metadata only (control plane), without ever
        materializing tensor data.
    """

    partition_id: str
    task_name: str | None
    sample_ids: list[str]
    fields: list[str] | None = None
    sequence_lengths: list[int] | None = None
    extra_info: dict[str, Any] = field(default_factory=dict)
    # Per-sample primitive sidecar. Aligned 1:1 with ``sample_ids`` when
    # populated. Producers stamp filter scalars (std, total_reward,
    # weight_version, …) here at ``put_samples`` time so consumers
    # can filter without fetching tensor data. Mirrors verl's pattern
    # and TQ's underlying ``KVBatchMeta.tags``.
    tags: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        if self.tags is not None and len(self.tags) != len(self.sample_ids):
            raise ValueError(
                f"KVBatchMeta: tags ({len(self.tags)}) must align 1:1 with "
                f"sample_ids ({len(self.sample_ids)})"
            )

    @property
    def size(self) -> int:
        return len(self.sample_ids)

    def stamp_tags(self, scalars: dict[str, "Sequence[Any]"]) -> None:
        """Mirror per-row scalar columns onto :attr:`tags`.

        Each entry in ``scalars`` is a length-``size`` sequence (list,
        tensor, ndarray) whose elements are written to ``tags[i][name]``.
        Initializes ``tags`` to a list of empty dicts if currently None.
        """
        n = self.size
        if self.tags is None:
            self.tags = [{} for _ in range(n)]
        for name, values in scalars.items():
            if len(values) != n:
                raise ValueError(
                    f"stamp_tags: {name!r} has {len(values)} values, expected {n}"
                )
            for i, v in enumerate(values):
                self.tags[i][name] = v  # type: ignore[bad-specialization]

    # ── Pure-metadata transforms (no I/O) ──────────────────────────────
    # Used by dynamic_sampling on the meta path: filter zero-std rows
    # (subset), accumulate survivors across iterations (concat), trim
    # an over-full cache to the training batch size (slice). Each
    # returns a fresh KVBatchMeta — caller is responsible for clear_samples-
    # ing any uids dropped from the working set.

    def _replace(
        self,
        *,
        sample_ids: list[str],
        sequence_lengths: list[int] | None,
        tags: list[dict[str, Any]] | None = None,
    ) -> "KVBatchMeta":
        """Return a copy with new sample_ids/sequence_lengths/tags, same metadata otherwise."""
        return KVBatchMeta(
            partition_id=self.partition_id,
            task_name=self.task_name,
            sample_ids=list(sample_ids),
            fields=self.fields,
            sequence_lengths=list(sequence_lengths)
            if sequence_lengths is not None
            else None,
            extra_info=dict(self.extra_info or {}),
            tags=list(tags) if tags is not None else None,
        )

    def subset(self, indices: "Sequence[int]") -> "KVBatchMeta":
        """Return a new meta with only the rows at ``indices`` (any order)."""
        return self._replace(
            sample_ids=[self.sample_ids[i] for i in indices],
            sequence_lengths=(
                [self.sequence_lengths[i] for i in indices]
                if self.sequence_lengths is not None
                else None
            ),
            tags=([self.tags[i] for i in indices] if self.tags is not None else None),
        )

    def slice(self, start: int, stop: int) -> "KVBatchMeta":
        """Return a new meta with rows in the contiguous range ``[start, stop)``."""
        return self._replace(
            sample_ids=self.sample_ids[start:stop],
            sequence_lengths=(
                self.sequence_lengths[start:stop]
                if self.sequence_lengths is not None
                else None
            ),
            tags=self.tags[start:stop] if self.tags is not None else None,
        )

    def concat(self, *others: "KVBatchMeta") -> "KVBatchMeta":
        """Append metadata from the same partition.

        Sample IDs are concatenated in argument order, while fields are
        unioned in first-seen order. Sequence lengths and tags are retained
        only when every input provides them.

        Args:
            *others: Metadata batches whose ``partition_id`` matches this
                batch.

        Returns:
            A new metadata batch containing all input rows.

        Raises:
            ValueError: If any input has a different ``partition_id``.
        """
        if any(o.partition_id != self.partition_id for o in others):
            raise ValueError("KVBatchMeta.concat: partition_ids must match")
        all_m = (self, *others)
        sample_ids = [k for m in all_m for k in m.sample_ids]
        all_have_lens = all(m.sequence_lengths is not None for m in all_m)
        seq_lens = (
            [s for m in all_m for s in (m.sequence_lengths or [])]
            if all_have_lens
            else None
        )
        all_have_tags = all(m.tags is not None for m in all_m)
        tags = [t for m in all_m for t in (m.tags or [])] if all_have_tags else None
        merged_fields = list(
            dict.fromkeys(field for meta in all_m for field in (meta.fields or []))
        )
        result = self._replace(
            sample_ids=sample_ids, sequence_lengths=seq_lens, tags=tags
        )
        result.fields = merged_fields or None
        return result

    def drop(self, indices: "Sequence[int]") -> "KVBatchMeta | None":
        """Complement of :meth:`subset`. Returns ``None`` when all rows are dropped."""
        dropped = set(indices)
        keep = [i for i in range(self.size) if i not in dropped]
        if not keep:
            return None
        return self.subset(keep)

    def with_fields(self, field_names: "Sequence[str]") -> "KVBatchMeta":
        """Return a copy with ``field_names`` merged into ``fields`` (deduped, order-preserving)."""
        merged = list(dict.fromkeys([*(self.fields or []), *field_names]))
        return KVBatchMeta(
            partition_id=self.partition_id,
            task_name=self.task_name,
            sample_ids=list(self.sample_ids),
            fields=merged,
            sequence_lengths=(
                list(self.sequence_lengths)
                if self.sequence_lengths is not None
                else None
            ),
            extra_info=dict(self.extra_info or {}),
            tags=[dict(tag) for tag in self.tags] if self.tags is not None else None,
        )


class DataPlaneClient(ABC):
    """Stable, swappable data-plane boundary.

    The methods are split into three groups by intent. Argument order
    mirrors the underlying ``transfer_queue`` API 1:1 so a future adapter
    (e.g. the NIXL data plane) is a thin pass-through too.

    A. *Task-mediated* — used by stages that wait for upstream production
       via the per-task consumer counter:
       :meth:`register_partition`, :meth:`claim_meta`, :meth:`get_data`,
       :meth:`check_consumption_status`.
    B. *Direct-by-key* — used by stages that already know the exact uids
       (e.g. driver-side fan-out to DP ranks):
       :meth:`put_samples`, :meth:`get_samples`, :meth:`clear_samples`.
    C. *Lifecycle* — :meth:`save_checkpoint`, :meth:`load_checkpoint`, and
       :meth:`close`.

    Stage-completion signal: there is intentionally no ``mark_consumed``.
    The authoritative signal in TransferQueue is *field production* —
    when a stage calls :meth:`put_samples` for a new field, the controller
    flips ``production_status[sample, field] = 1``. Downstream consumers
    waiting on that field only see those samples once produced.
    """

    # ── (A) task-mediated ───────────────────────────────────────────────

    @abstractmethod
    def register_partition(
        self,
        partition_id: str,
        fields: list[str],
        num_samples: int,
        consumer_tasks: list[str],
        grpo_group_size: int | None = None,
        enums: dict[str, list[str]] | None = None,
    ) -> None:
        """Declare the partition schema and consumer tasks.

        Args:
            partition_id: Partition name.
            fields: Superset of fields any producer may write here.
            num_samples: Expected total samples; sizes controller arrays.
            consumer_tasks: Named tasks; each gets its own consumption cursor.
            grpo_group_size: Group size for GRPO balanced sampling.
            enums: Per-field fixed-vocab string codec, shipped once at register.
        """

    @abstractmethod
    def claim_meta(
        self,
        partition_id: str,
        task_name: str,
        required_fields: list[str],
        batch_size: int,
        dp_rank: int | None = None,
        blocking: bool = True,
        timeout_s: float = 60.0,
    ) -> KVBatchMeta:
        """Discover and **claim** up to ``batch_size`` ready samples.

        Advances ``task_name``'s per-sample consumption cursor (TQ's
        ``mode='fetch'``); claimed uids won't be returned again. Samples
        stay readable via :meth:`get_samples` until :meth:`clear_samples`.

        Args:
            partition_id: Partition to claim from.
            task_name: Consumer task whose cursor is advanced.
            required_fields: Fields that must be produced for a sample to be claimable.
            batch_size: Max samples to claim.
            dp_rank: Reserved; driver-side balancing via :func:`shard_meta_for_dp` is used today.
            blocking: Block until the batch can be claimed.
            timeout_s: Max blocking time before raising.

        Returns:
            ``KVBatchMeta`` for the claimed batch; pass to :meth:`get_data`.
        """

    @abstractmethod
    def get_data(
        self,
        meta: KVBatchMeta,
        select_fields: list[str] | None = None,
    ) -> TensorDict:
        """Resolve a meta to tensor data.

        Field-set resolution: (1) explicit ``select_fields``; (2)
        ``meta.fields`` if non-None; (3) *fail loudly* — never silently
        fetch all fields.

        Args:
            meta: From :meth:`claim_meta` or hand-built with explicit keys.
            select_fields: Subset of fields to fetch.

        Returns:
            ``TensorDict`` keyed by field name, batched along ``meta.sample_ids``.
        """

    @abstractmethod
    def check_consumption_status(
        self, partition_id: str, task_names: list[str]
    ) -> bool:
        """True iff every task has consumed all samples in the partition.

        Authoritative across workers — uses TQ's controller-side counter,
        not the per-process client cache.

        Args:
            partition_id: Partition to check.
            task_names: Tasks whose consumption cursors are inspected.

        Returns:
            ``True`` iff every task in ``task_names`` has consumed all samples.
        """

    # ── (B) direct-by-key (TQ-aligned signatures) ──────────────────────

    @abstractmethod
    def put_samples(
        self,
        sample_ids: list[str],
        partition_id: str,
        fields: TensorDict | None = None,
        tags: list[dict[str, Any]] | None = None,
    ) -> KVBatchMeta:
        """Write fields for ``sample_ids`` — the producer entrypoint.

        Writing a field flips the controller's ``production_status`` bit
        for ``(sample, field)``; that flip is the "stage finished" signal
        downstream consumers wait on. Tensor and ``NonTensorStack`` leaves
        both pass through to TQ; non-tensor encoding is per-backend.

        Args:
            sample_ids: Per-sample uids being written.
            partition_id: Partition these samples belong to.
            fields: Tensor / ``NonTensorStack`` leaves to write.
            tags: Optional per-sample primitive metadata.

        Returns:
            ``KVBatchMeta`` covering ``sample_ids`` — usable for direct :meth:`get_samples`.
        """

    @abstractmethod
    def get_samples(
        self,
        sample_ids: list[str],
        partition_id: str,
        select_fields: list[str],
    ) -> TensorDict:
        """Direct fetch by uids.

        Used by per-DP-rank slice fetches. Does NOT advance any per-task
        consumption cursor — that only happens via :meth:`claim_meta`.

        ``select_fields`` is required (no implicit "fetch every field"
        fallback): bulk schemas are wide and silent over-fetch is the
        most expensive shape the wire can take. Callers must name what
        they read.

        Every requested field must exist on every requested row, or the
        backend raises. Callers reading rows that carry different fields
        (e.g. image and text samples) split the request by row set, as
        :func:`nemo_rl.data_plane.column_io.fetch_columns` does for media.

        Args:
            sample_ids: Uids to fetch.
            partition_id: Partition the samples live in.
            select_fields: Subset of fields to fetch.

        Returns:
            ``TensorDict`` keyed by field name, batched along ``sample_ids``.
        """

    @abstractmethod
    def list_sample_ids(self, partition_id: str) -> list[str]:
        """List the sample IDs currently stored in a partition.

        This metadata-only operation is intended for recovery validation and
        reconciliation. It must not fetch tensor payloads or advance consumer
        cursors.

        Args:
            partition_id: Partition whose stored keys should be listed.

        Returns:
            The sample IDs, in no particular order. An unknown or empty
            partition returns an empty list.
        """

    @abstractmethod
    def clear_samples(
        self,
        sample_ids: list[str] | None,
        partition_id: str,
    ) -> None:
        """Drop key-value pairs.

        Explicit form (``sample_ids=[...]``) drops exactly those uids and
        is the form callers should use whenever they have the meta in
        hand — both sync GRPO callers (driver passes ``meta.sample_ids``)
        and future async-RL data-loader actors that don't share a
        process-local registry with the producer.

        Convenience form (``sample_ids=None``) drops "everything this
        process knows produced in this partition". Adapters implement
        this via a local registry populated by :meth:`put_samples`, with
        a fallback query to the underlying store. Useful for step-end
        teardown when the caller is the producer (driver in sync GRPO).
        Workers / loader actors that didn't produce the samples should
        pass explicit IDs — the ``None`` form may silently no-op for
        them, and adapters are expected to warn when that happens.

        Args:
            sample_ids: Uids to drop; ``None`` clears every uid this
                process produced in the partition.
            partition_id: Partition the samples live in.
        """

    # ── (C) lifecycle ──────────────────────────────────────────────────

    def capture_checkpoint(
        self,
        checkpoint_dir: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> CheckpointCapture | None:
        """Retain a stable checkpoint view under the caller's mutation barrier.

        The caller may resume mutations before persisting the returned handle,
        but must release it after writes settle, including on failure. Return
        None to request the synchronous save_checkpoint path instead. Raise
        CheckpointReleaseError when a failed capture cannot release its view.
        """
        return None

    @abstractmethod
    def save_checkpoint(
        self,
        checkpoint_dir: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Persist the complete data-plane state to ``checkpoint_dir``.

        The checkpoint must include both data and the implementation's
        scheduling/consumption metadata. Callers must serialize checkpoint
        saves and prevent destructive operations such as clears until this
        method returns.

        Args:
            checkpoint_dir: New durable directory for this checkpoint.
            metadata: Optional JSON-compatible recovery metadata.
        """

    @abstractmethod
    def load_checkpoint(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        """Restore a complete data-plane checkpoint.

        The data-plane implementation must already be initialized, but no data
        operations may have run before restore. Implementations must reject a
        load after operations through the same client; callers must also ensure
        that no other client has modified shared data-plane state.

        Args:
            checkpoint_dir: Directory previously written by
                :meth:`save_checkpoint`.

        Returns:
            User metadata supplied to :meth:`save_checkpoint`. The caller may
            validate this metadata, but restoring data-plane state does not
            restore the surrounding controller or trainer state.
        """

    @abstractmethod
    def close(self) -> None:
        """Release controller / storage handles. Idempotent."""
