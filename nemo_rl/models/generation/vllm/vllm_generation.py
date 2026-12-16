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

import asyncio
import logging
import os
import random
import secrets
import time
import warnings
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Optional,
    Union,
    cast,
)

import numpy as np
import ray
from ray.util.placement_group import PlacementGroup
from ray.util.queue import Empty
from ray.util.queue import Queue as RayQueue

from nemo_rl.config.constants import REFITTABLE_FP8_KV_CACHE_DTYPES
from nemo_rl.data.multimodal_utils import VLLM_PROMPT_KEYS
from nemo_rl.distributed.batched_data_dict import BatchedDataDict, SlicedDataDict
from nemo_rl.distributed.named_sharding import NamedSharding
from nemo_rl.distributed.ray_actor_environment_registry import get_actor_python_env
from nemo_rl.distributed.refit_watchdog import RefitAborted
from nemo_rl.distributed.virtual_cluster import NVLINK_DOMAIN_UNKNOWN, RayVirtualCluster
from nemo_rl.distributed.worker_groups import RayWorkerBuilder, RayWorkerGroup
from nemo_rl.models.generation.disagg_layout import plan_engines, resolve_disagg_layout
from nemo_rl.models.generation.dynamo.config import (
    dynamo_cfg,
    dynamo_enabled,
    trace_export_env,
)
from nemo_rl.models.generation.dynamo.disaggregation import (
    resolve_dynamo_disaggregation,
)
from nemo_rl.models.generation.fleet_health import (
    GenerationFleetHealth,
    HealthyShardSelector,
)
from nemo_rl.models.generation.interfaces import (
    GenerationDatumSpec,
    GenerationInterface,
    GenerationOutputSpec,
    agreed_media_columns,
    verify_right_padding,
)
from nemo_rl.models.generation.rollout_result import rollout_result_from_wire
from nemo_rl.models.generation.vllm.config import (
    VllmConfig,
    validate_vllm_async_actor_settings,
    validate_vllm_quantization_config,
)
from nemo_rl.models.generation.vllm.draft_utils import (
    DRAFT_DISABLE_MODULE_SHARING_ENV,
    draft_module_sharing_disable_required,
)
from nemo_rl.models.generation.vllm.metric_names import BATCH_DURATION_KEY
from nemo_rl.models.generation.vllm.request_pipeline import rollout_output
from nemo_rl.models.generation.vllm.utils import (
    aggregate_spec_decode_counters,
    assert_reload_refit_config_supported,
    compute_engine_step_metrics,
    compute_spec_decode_metrics,
    resolve_generation_worker_cls,
)
from nemo_rl.models.generation.vllm.worker_utils import (
    resolve_vllm_dp_size,
    resolve_vllm_rank_prefixes,
)
from nemo_rl.telemetry.instrumentation import trace_fn
from nemo_rl.telemetry.metrics import record_rl_metrics, warn_once
from nemo_rl.telemetry.setup import get_telemetry_handle
from nemo_rl.telemetry.span_groups import RLSpanGroup
from nemo_rl.utils.fastokens import normalize_fastokens_env
from nemo_rl.utils.multimodal_payload_metrics import (
    collect_multimodal_payload_metrics,
    collect_sharded_multimodal_payload_metrics,
    print_multimodal_payload_metrics,
)
from nemo_rl.weight_sync.interfaces import WeightSynchronizer
from nemo_rl.weight_sync.membership import RefitMembership

if TYPE_CHECKING:
    from nemo_rl.algorithms.single_controller_utils.config import MasterConfig
    from nemo_rl.data.captured_media import MediaColumnSpec
    from nemo_rl.data_plane.interfaces import DataPlaneConfig
    from nemo_rl.models.generation.dynamo.managed_runtime import ManagedDynamoRuntime

logger = logging.getLogger(__name__)


def resolve_refit_rank_prefixes(
    membership: RefitMembership,
    total_workers: int,
    dp_size: int,
    vllm_dp_size: int,
) -> dict[int, int]:
    """Use instance prefixes for native DP, preserving compacted shard prefixes otherwise."""
    if vllm_dp_size == 1:
        return membership.shard_prefixes
    if (
        sorted(membership.shard_prefixes) != list(range(dp_size))
        or membership.world_size - membership.train_world_size != total_workers
    ):
        raise RuntimeError("Partial-shard rebuild is not supported with vLLM DP")
    prefixes = resolve_vllm_rank_prefixes(total_workers, dp_size, vllm_dp_size)
    return {shard_idx: prefixes[shard_idx] for shard_idx in membership.shard_prefixes}


def http_server_api_key_and_worker_config(
    config: VllmConfig,
) -> tuple[Optional[str], VllmConfig]:
    """Generate the exposed HTTP server's bearer token and the worker config carrying it.

    Reads ``vllm_cfg.http_server_api_key_required`` and ``vllm_cfg.expose_http_server``
    from ``config``. When the flag is off, no key exists and ``config`` is returned as
    the worker config. When it is on, a random URL-safe key is generated and placed as
    ``vllm_cfg.http_server_api_key`` in a shallow copy of ``config``; the workers
    receive that copy and refuse OpenAI-route requests without the key. ``config``
    itself is never modified, so the job's saved and logged configuration does not
    carry the key. The flag without an exposed server is a configuration error:
    there would be no server to protect and no key to hand to Gym.

    Returns:
        ``(api_key, worker_config)``; ``api_key`` is None when no key is required.
    """
    vllm_cfg = config["vllm_cfg"]
    if "http_server_api_key" in vllm_cfg:
        # A key set in the YAML would be enforced by the workers but never
        # handed to Gym (every call a 401), and would land in the saved and
        # logged configuration.
        raise ValueError(
            "policy.generation.vllm_cfg.http_server_api_key is filled by "
            "VllmGeneration and must not be set in the configuration; set "
            "vllm_cfg.http_server_api_key_required: true instead."
        )
    if not vllm_cfg.get("http_server_api_key_required"):
        return None, config
    if not vllm_cfg.get("expose_http_server"):
        raise ValueError(
            "policy.generation.vllm_cfg.http_server_api_key_required requires "
            "vllm_cfg.expose_http_server: true"
        )
    api_key = secrets.token_urlsafe(32)
    worker_config = {**config, "vllm_cfg": {**vllm_cfg, "http_server_api_key": api_key}}
    return api_key, worker_config


def _record_vllm_generation_metrics(
    model_name: str | None,
    data: BatchedDataDict,
    combined: BatchedDataDict,
    batch_duration_s: float | None = None,
) -> None:
    """Record vLLM token-usage metrics to nemo-lens (no-op unless exporting)."""
    telemetry = get_telemetry_handle()
    if telemetry is None or not telemetry.is_exporting:
        return
    from nemo.lens.instruments.inference import record_inference_metrics

    # Guards only the recording: this runs per generation call, so it must not
    # break generation, but a permanently dead metric should still be visible
    # once at default verbosity rather than only under debug.
    try:
        input_tokens = (
            int(data["input_lengths"].sum()) if "input_lengths" in data else None
        )
        output_tokens = (
            int(combined["generation_lengths"].sum())
            if "generation_lengths" in combined
            else None
        )
        # No duration: this call is a batch across every data-parallel shard,
        # and record_inference_metrics would put it in the per-request
        # gen_ai.server.request.duration histogram. The token counts are sums
        # over the batch, which is what those instruments mean.
        record_inference_metrics(
            telemetry.meter,
            None,
            model=model_name or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider_name="vllm",
        )
        if batch_duration_s is not None:
            record_rl_metrics({BATCH_DURATION_KEY: batch_duration_s})
    except Exception:
        warn_once("vllm_inference_metrics", "nemo-lens: failed to record vLLM metrics")


@dataclass(frozen=True)
class _TokenCaptureSetup:
    """The arguments setup_token_capture fanned out, kept for restart_shard."""

    dp_cfg: "DataPlaneConfig"
    staging_partition: str
    capture_media: bool
    media_family: str | None
    top_logprobs: int
    generation_prefix_cuts_enabled: bool
    generation_cut_control_token: str | None
    generation_cut_control_timeout_s: float | None
    prefix_write_max_rows: int
    prefix_write_max_tokens: int
    prefix_writers: int
    prefix_read_max_rows: int
    invalidate_rewritten_history: bool


class VllmGeneration(GenerationInterface):
    # Dynamo serving (policy.generation.dynamo): __init__ starts etcd, NATS and
    # the frontends; each engine registers itself once its AsyncLLM runs. Class
    # defaults, so shutdown() also works when __init__ failed before starting them.
    _dynamo_runtime: Optional["ManagedDynamoRuntime"] = None
    dynamo_frontend_urls: tuple[str, ...] = ()

    @classmethod
    def validate_settings(cls, master_config: "MasterConfig") -> None:
        """Reject pure-config vLLM settings the SC entrypoint cannot honor."""
        generation_config = cast(VllmConfig, master_config.policy["generation"])
        assert_reload_refit_config_supported(generation_config)
        if resolve_dynamo_disaggregation(generation_config).enabled:
            if (
                master_config.policy["is_vlm"]
                or master_config.policy["router_replay"]["enabled"]
            ):
                raise ValueError(
                    "Dynamo P/D currently requires a text policy without router replay"
                )
            if master_config.rollout_recovery.generation_prefix_cuts_enabled:
                raise ValueError(
                    "Dynamo P/D does not yet support generation prefix cuts"
                )
            if not master_config.async_rl.recompute_kv_cache_after_weight_updates:
                raise ValueError(
                    "Dynamo P/D requires recompute_kv_cache_after_weight_updates=true"
                )
        if dynamo_enabled(generation_config):
            if master_config.async_rl.generation_router.enabled:
                raise ValueError(
                    "async_rl.generation_router.enabled=true does not apply with "
                    "policy.generation.dynamo=true: NeMo-Gym calls the Dynamo "
                    "frontends, each of which routes to the whole fleet. "
                    "Disable the generation router."
                )
            if master_config.async_rl.generation_fleet_health.enabled:
                raise ValueError(
                    "async_rl.generation_fleet_health.enabled=true is not supported "
                    "with policy.generation.dynamo=true yet: the Dynamo frontend "
                    "picks engines itself, and a restarted shard does not register "
                    "with it. Disable fleet health."
                )
            if master_config.env.get("should_use_nemo_gym") and generation_config[
                "vllm_cfg"
            ].get("skip_tokenizer_init"):
                raise ValueError(
                    "vllm_cfg.skip_tokenizer_init=true does not work with NeMo-Gym "
                    "and policy.generation.dynamo=true: the engine detokenizes the "
                    "replies Gym's chat calls get through the frontend."
                )

    @staticmethod
    def init_cluster_placement_groups(
        cluster: RayVirtualCluster,
        config: VllmConfig,
    ) -> None:
        """Pre-initialize placement groups matching the strategy VllmGeneration expects.

        Call this *before* constructing ``VllmGeneration`` when other components
        compete for the same Ray resources and you need deterministic ordering —
        topology-constrained inference PGs should be created before unconstrained
        ones so they claim domain-aligned nodes first.

        ``VllmGeneration.__init__`` calls ``_init_placement_groups`` internally,
        but that call early-returns when PGs already exist, so calling this
        method first is safe.
        """
        tp = config["vllm_cfg"]["tensor_parallel_size"]
        pp = config["vllm_cfg"]["pipeline_parallel_size"]
        model_parallel_size = tp * pp
        colocated = config["colocated"]["enabled"]

        strategy = None if colocated else "PACK"
        needs_cross_node = model_parallel_size > cluster.num_gpus_per_node

        cluster._init_placement_groups(
            strategy=strategy,
            use_unified_pg=needs_cross_node,
        )

    def __init__(
        self,
        cluster: RayVirtualCluster,
        config: VllmConfig,
        name_prefix: str = "vllm_policy",
        workers_per_node: Optional[Union[int, list[int]]] = None,
        defer_model_load: bool = False,
    ):
        """Initialize a vLLM policy with distributed workers.

        When defer_model_load=True, workers only reserve ports (seconds) and
        dp_openai_server_base_urls is populated immediately from reserved ports.
        Call load_and_start() later to perform heavy model loading. This enables
        overlapping vLLM model loading with NeMo Gym init.

        Args:
            cluster: Virtual cluster for worker placement
            config: VllmConfig dictionary
            name_prefix: Prefix for Ray actor names
            workers_per_node: Workers per node override
            defer_model_load: If True, defer model loading for overlapped init
        """
        validate_vllm_quantization_config(config)
        validate_vllm_async_actor_settings(config)

        # Store config
        self.cfg = config
        self._defer_model_load = defer_model_load
        self.weight_synchronizer: WeightSynchronizer | None = None
        self.tp_size = self.cfg["vllm_cfg"]["tensor_parallel_size"]
        self.pp_size = self.cfg["vllm_cfg"]["pipeline_parallel_size"]
        self.ep_size = self.cfg["vllm_cfg"]["expert_parallel_size"]
        self.model_parallel_size = self.tp_size * self.pp_size

        assert cluster.world_size() % self.model_parallel_size == 0, (
            "World size must be a multiple of model parallel size. "
            f"Got world size {cluster.world_size()} and model parallel size (TP * PP) {self.model_parallel_size}."
        )
        self.dp_size = cluster.world_size() // self.model_parallel_size
        layout = resolve_dynamo_disaggregation(self.cfg)
        if layout.enabled:
            if cluster.num_gpus_per_node > 16:
                raise ValueError(
                    "Dynamo P/D supports at most 16 generation GPUs per node"
                )
            plan_engines(
                cluster.world_size(),
                layout=layout,
                aggregated_width=self.model_parallel_size,
                prefill_width=self.model_parallel_size,
                decode_width=self.model_parallel_size,
                backend_cfg_key="vllm_cfg",
            )

        if self.pp_size > 1:
            assert self.cfg["vllm_cfg"]["async_engine"], (
                "When pipeline_parallel_size > 1, async_engine must be set to True in the vLLM configuration. "
                "You can enable it by adding `policy.generation.vllm_cfg.async_engine=true` to your command."
            )

        if self.ep_size > 1:
            assert self.ep_size % self.tp_size == 0, (
                "When EP > 1, EP must be a multiple of TP since vLLM's EP = DP * TP. "
                "Please update your configuration to set expert_parallel_size to a multiple of tensor_parallel_size."
            )
        self.vllm_dp_size = resolve_vllm_dp_size(self.tp_size, self.ep_size)
        assert self.dp_size % self.vllm_dp_size == 0, (
            f"Data parallel size ({self.dp_size}) must be a multiple of vLLM data parallel size ({self.vllm_dp_size})."
        )

        if dynamo_enabled(self.cfg) and not self.cfg["vllm_cfg"]["async_engine"]:
            raise ValueError(
                "policy.generation.dynamo=true serves the async vLLM engine; set "
                "vllm_cfg.async_engine=true (configure_generation_config does)."
            )

        # Validate sampling parameters early to avoid resource allocation with unsupported configs.
        top_k: int | None = self.cfg["top_k"]
        if top_k is not None and top_k != -1 and top_k < 1:
            raise ValueError(
                f"top_k valid values: i) None or -1: no filtering. ii) >= 1: top-k filtering. Got top_k={top_k}."
            )

        top_p: float = self.cfg["top_p"]
        if top_p <= 0 or top_p > 1.0:
            raise ValueError(
                f"top_p valid values: i) 1.0: no filtering. ii) (0, 1]: top-p filtering. Got top_p={top_p}."
            )

        # Ensure all required VllmConfig fields are present
        missing_keys = [
            key for key in VllmConfig.__required_keys__ if key not in self.cfg
        ]
        # Also check for model_name which is required by VllmGenerationWorker but marked as NotRequired in GenerationConfig because it's not expected to be set in the job yaml.
        if "model_name" not in self.cfg:
            missing_keys.append("model_name")

        assert not missing_keys, (
            f"VLLM Configuration Error: Missing required keys in VllmConfig.\n"
            f"Missing keys: {', '.join(missing_keys)}\n"
            f"Provided keys: {', '.join(self.cfg.keys())}\n"
            f"Please update your configuration to include all required VLLM parameters."
        )

        discard_weights_on_sleep = self.cfg["vllm_cfg"].get("discard_weights_on_sleep")
        if discard_weights_on_sleep is True:
            if not self.cfg["colocated"]["enabled"]:
                raise ValueError(
                    "generation.vllm_cfg.discard_weights_on_sleep has no effect "
                    "when generation.colocated.enabled is false."
                )
            if self._speculation_blocks_weight_discard():
                raise ValueError(
                    "generation.vllm_cfg.discard_weights_on_sleep is not supported "
                    "with this speculative decoding method and policy refit "
                    "configuration. Disable discard for this configuration. See #2646."
                )

        assert_reload_refit_config_supported(self.cfg)

        if self.cfg["vllm_cfg"]["async_engine"]:
            worker_cls = "nemo_rl.models.generation.vllm.vllm_worker_async.VllmAsyncGenerationWorker"
        else:
            worker_cls = (
                "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker"
            )
        worker_cls = resolve_generation_worker_cls(worker_cls, self.cfg)
        # Validate registration before allocating workers or placement groups.
        get_actor_python_env(worker_cls)

        self.sharding_annotations = NamedSharding(
            layout=np.arange(cluster.world_size()).reshape(
                self.dp_size, self.pp_size, self.tp_size
            ),
            names=["data_parallel", "pipeline_parallel", "tensor_parallel"],
        )

        # non-colocated needs to use PACK strategy to avoid uneven node_bundles
        # e.g. assuming we use 3 nodes with 8GPUs, 2 nodes for train and 1 node for inference.
        # if we use SPREAD, then the node bundles will be something like 0: [0,3,6] 1: [1,4,7] 2: [2,5], which is not correct.
        strategy = None if self.cfg["colocated"]["enabled"] else "PACK"

        # Determine if we need cross-node model parallelism
        needs_cross_node_parallelism = (
            self.model_parallel_size > cluster.num_gpus_per_node
        )

        # Initialize placement groups with the appropriate mode
        cluster._init_placement_groups(
            strategy=strategy,
            use_unified_pg=needs_cross_node_parallelism,
        )

        # The exposed HTTP server's per-job bearer token. Generated once here so
        # every worker checks the same key, and kept on the instance so setup can
        # hand it to the NeMo-Gym model server as policy_api_key. Only the copy of
        # the config the workers receive carries it.
        self.http_server_api_key, worker_config = http_server_api_key_and_worker_config(
            config
        )
        if self.cfg["vllm_cfg"]["async_engine"]:
            worker_builder = RayWorkerBuilder(
                worker_cls, worker_config, defer_model_load=defer_model_load
            )
        else:
            worker_builder = RayWorkerBuilder(worker_cls, worker_config)

        normalize_fastokens_env()

        # It's necessary to set env_vars here to ensure that vllm non-leader workers also have these env_vars
        env_vars = {}
        # User-supplied per-recipe env vars (e.g. vllm_cfg.env_vars in the yaml).
        # Scoped to this generation config so it does not impact other test cases.
        for k, v in (self.cfg["vllm_cfg"].get("env_vars") or {}).items():
            env_vars[str(k)] = str(v)
        # Explicitly set NCCL_CUMEM_ENABLE to 1 to avoid the P2P initialization error for PyNCCLCommunicator.
        # See https://github.com/NVIDIA-NeMo/RL/issues/564 for more details.
        if not self.cfg["colocated"]["enabled"]:
            env_vars["NCCL_CUMEM_ENABLE"] = "1"

        if needs_cross_node_parallelism:
            # When using cross-node model parallelism with non-colocated inference,
            # we are disabling NCCL_NVLS_ENABLE to avoid the NCCL error.
            # See https://github.com/NVIDIA-NeMo/RL/issues/1352 for more details.
            env_vars["NCCL_NVLS_ENABLE"] = "0"
            print(
                "[INFO] NCCL_NVLS_ENABLE is set to 0 for non-colocated inference with cross-node model parallelism."
                "See https://github.com/NVIDIA-NeMo/RL/issues/1352 for more details."
            )

        # Set via runtime_env (not a later os.environ mutation in __init__)
        # because this actor's own vLLM engine spawns further Ray actors for
        # each TP rank when tensor_parallel_size > 1 (e.g. RayWorkerProc); a
        # parent actor's runtime os.environ changes are invisible to those
        # child actors, but runtime_env.env_vars set here (via
        # RayWorkerGroup(env_vars=...) below) is inherited by them.
        if draft_module_sharing_disable_required(self.cfg):
            env_vars[DRAFT_DISABLE_MODULE_SHARING_ENV] = "1"
        if dynamo_enabled(self.cfg):
            # dynamo._core fixes its log format and its trace context when the engine
            # first imports it, before engine_env is applied: both go in the actor's env.
            env_vars["DYN_SDK_DISABLE_ANSI_LOGGING"] = "1"
            env_vars.update(trace_export_env())

        # Check if we need parallelism-aware worker group creation
        if self.model_parallel_size > 1:
            # For parallelism, create node-aware worker groups
            node_bundle_indices = self._get_tied_worker_bundle_indices(cluster)

            self.worker_group = RayWorkerGroup(
                cluster,
                worker_builder,
                name_prefix=name_prefix,
                bundle_indices_list=node_bundle_indices,
                sharding_annotations=self.sharding_annotations,
                env_vars=env_vars,
                nsys_gpu_metrics_on_shared_gpu=False,
            )
        else:
            # Use standard worker group creation for non-parallel case
            self.worker_group = RayWorkerGroup(
                cluster,
                worker_builder,
                name_prefix=name_prefix,
                workers_per_node=workers_per_node,
                sharding_annotations=self.sharding_annotations,
                env_vars=env_vars,
                nsys_gpu_metrics_on_shared_gpu=False,
            )

        # Number of data parallel groups is the number of tied worker groups
        assert self.dp_size == self.worker_group.dp_size, (
            f"Data parallel size mismatch. Expected {self.dp_size}, got {self.worker_group.dp_size}"
        )

        # Used to track the round-robin selection of worker groups for generate_async
        # when no fleet selector is attached.
        self.current_generate_dp_shard_idx = 0

        # Set by attach_fleet_health when async_rl.generation_fleet_health is enabled. While None,
        # shard selection stays health-blind, which is the historical behaviour.
        self.fleet_monitor: Optional[GenerationFleetHealth] = None
        self.fleet_selector: Optional[HealthyShardSelector] = None
        # Declared here rather than springing into existence in set_refit_membership.
        # None means "no shard has been lost", which is the state for the whole life of
        # any run that never loses one -- so absence is a real value, not a missing one,
        # and it should not be discovered with getattr at the read site.
        self._refit_membership: Optional["RefitMembership"] = None
        # What setup_token_capture installed and the weight version last stamped, kept so
        # restart_shard can give a replacement leader the same capture as the fleet. None
        # means token capture was never set up.
        self._token_capture_setup: Optional[_TokenCaptureSetup] = None
        self._token_capture_media: Optional["MediaColumnSpec"] = None
        self._rollout_weight_version: Optional[int] = None

        if dynamo_enabled(self.cfg):
            self._start_dynamo_services(cluster)

        if defer_model_load:
            # Workers only reserved ports — collect URLs immediately and defer
            # the heavy model loading (and HTTP server start) to load_and_start().
            self.dp_openai_server_base_urls = self._collect_reserved_urls()
            self.device_uuids = None
        else:
            # Full init: call some collective rpc functions in the worker when
            # initializing the vLLM engine (necessary for async engine to work),
            # then report server URLs and device ids.
            self._post_init()
            # dp_openai_server_base_urls is only returned by the async vLLM flow
            # when the http server is active.
            self.dp_openai_server_base_urls = self._report_dp_openai_server_base_urls()
            self.device_uuids = self._report_device_id()
            self._register_dynamo_engines()

        self._step_metrics_snapshot: dict[str | tuple[str, int], float] | None = None

    def _get_tied_worker_bundle_indices(
        self, cluster: RayVirtualCluster
    ) -> list[tuple[int, list[int]]]:
        """Calculate bundle indices for tensor and pipeline parallel workers.

        Handles both unified placement groups (for cross-node model parallelism) and
        per-node placement groups (for node-local model parallelism).
        """
        # Get the placement groups from the cluster
        placement_groups = cluster.get_placement_groups()

        if not placement_groups:
            raise ValueError("No placement groups available in the cluster")

        # Total parallel sizes
        tp_size = self.sharding_annotations.get_axis_size("tensor_parallel")
        pp_size = self.sharding_annotations.get_axis_size("pipeline_parallel")
        model_parallel_size = tp_size * pp_size

        if len(placement_groups) == 1:
            # Single unified placement group used when we need multiple nodes for model parallelism
            unified_pg = placement_groups[0]

            def get_node_bundles(
                pg: PlacementGroup,
            ) -> dict[str, list[int]]:
                # Retrieve mapping from node ID to bundle indices from a placement group.
                try:
                    pg_table = ray.util.placement_group_table(pg)
                    bundle_to_node = pg_table["bundles_to_node_id"]
                except Exception as e:
                    raise RuntimeError(
                        "Failed to retrieve bundle/node mapping from placement group"
                    ) from e

                node_bundles: dict[str, list[int]] = defaultdict(list)
                for bundle_idx, node_id in bundle_to_node.items():
                    node_bundles[node_id].append(bundle_idx)
                for bundles in node_bundles.values():
                    bundles.sort()
                return dict(node_bundles)

            def allocate_worker_groups(
                pg: PlacementGroup,
                tp_size: int,
                pp_size: int,
                sorted_bundle_indices: list[int] | None = None,
                nvlink_domain_per_bundle_index: tuple[str, ...] | None = None,
            ) -> list[tuple[int, list[int]]]:
                """Partition a unified PG's bundles into model-parallel worker groups.

                Slices the flat bundle list into consecutive chunks of ``tp_size * pp_size``
                bundles. Each chunk becomes one DP replica (one vLLM engine instance).

                Args:
                    pg: The single unified placement group containing all inference bundles.
                    tp_size: Tensor-parallel degree.
                    pp_size: Pipeline-parallel degree.
                    sorted_bundle_indices: Topology-sorted bundle order from
                        ``RayVirtualCluster._sorted_bundle_indices``. When provided, bundles
                        are ordered by (NVLink domain, topo_rank, gpu_id) so consecutive
                        slices of TP*PP stay within the same NVLink domain (when the domain
                        GPU count is divisible by TP*PP). When None, bundles are sorted by
                        (node_id, bundle_idx) as a deterministic fallback.
                    nvlink_domain_per_bundle_index: Per-bundle NVLink domain from
                        ``RayVirtualCluster._nvlink_domain_per_bundle_index``. Used only
                        for logging a warning when a worker group straddles multiple
                        NVLink domains.

                Returns:
                    List of (node_idx, bundle_indices) tuples — one per DP replica.
                    ``node_idx`` is the index of the first bundle's physical node within the
                    PG's sorted unique node set.
                """
                pg_table = ray.util.placement_group_table(pg)
                bundle_to_node = pg_table["bundles_to_node_id"]

                model_parallel_size = tp_size * pp_size

                if sorted_bundle_indices is not None:
                    # Topology-aware: bundles sorted by (domain, topo_rank, gpu_id).
                    # Each model-parallel group is a consecutive slice of that list; it
                    # stays within one NVLink domain only when TP*PP divides the usable
                    # GPU count per domain in this ordering (see topology logs).
                    flat = list(sorted_bundle_indices)
                else:
                    # Fallback: sort by node ID for deterministic ordering.
                    node_bundles = get_node_bundles(pg)
                    if not node_bundles:
                        raise ValueError("Placement group contains no bundles")
                    counts = [len(b) for b in node_bundles.values()]
                    assert len(set(counts)) == 1, (
                        "All nodes must have identical bundle counts"
                    )
                    sorted_nodes = sorted(node_bundles)
                    flat = []
                    for nid in sorted_nodes:
                        flat.extend(node_bundles[nid])

                num_groups = len(flat) // model_parallel_size
                if num_groups == 0:
                    raise ValueError(
                        "Unable to allocate any worker groups with the available resources."
                    )

                unique_nodes = sorted(set(bundle_to_node.values()))
                node_idx = {nid: idx for idx, nid in enumerate(unique_nodes)}

                groups: list[tuple[int, list[int]]] = []
                for i in range(num_groups):
                    slice_ = flat[
                        i * model_parallel_size : (i + 1) * model_parallel_size
                    ]
                    if (
                        nvlink_domain_per_bundle_index is not None
                        and sorted_bundle_indices is not None
                    ):
                        domains: set[str] = set()
                        for bidx in slice_:
                            if 0 <= bidx < len(nvlink_domain_per_bundle_index):
                                d = nvlink_domain_per_bundle_index[bidx]
                                if d != NVLINK_DOMAIN_UNKNOWN:
                                    domains.add(d)
                        if len(domains) > 1:
                            logger.warning(
                                "[TOPOLOGY] Model-parallel group %s (TP*PP=%s) spans %s NVLink "
                                "domains %s; cross-domain collectives may use slower links (e.g. "
                                "IB). Prefer TP*PP that divides usable GPUs per domain, or adjust "
                                "segment/domain allocation.",
                                i,
                                model_parallel_size,
                                len(domains),
                                sorted(domains),
                            )
                    first_node = bundle_to_node[slice_[0]]
                    groups.append((node_idx[first_node], slice_))

                return groups

            tied_groups = allocate_worker_groups(
                unified_pg,
                tp_size,
                pp_size,
                sorted_bundle_indices=cluster._sorted_bundle_indices,
                nvlink_domain_per_bundle_index=cluster._nvlink_domain_per_bundle_index,
            )
        else:
            tied_groups = []
            # For per-node PGs, each PG represents a node
            for pg_idx, pg in enumerate(placement_groups):
                if pg.bundle_count == 0:
                    continue

                # Check if this PG has enough bundles for at least one group
                num_groups_in_pg = pg.bundle_count // model_parallel_size

                # Create groups within this PG
                for group_idx in range(num_groups_in_pg):
                    start_idx = group_idx * model_parallel_size
                    end_idx = start_idx + model_parallel_size
                    bundle_indices = list(range(start_idx, end_idx))
                    # Use pg_idx as the node identifier
                    tied_groups.append((pg_idx, bundle_indices))

        if not tied_groups:
            raise ValueError(
                "Unable to allocate any worker groups with the available resources."
            )

        return tied_groups

    def _report_device_id(self) -> list[list[str]]:
        """Report the device ID of vllm workers."""
        # Choose the appropriate method based on async_engine setting
        method_name = (
            "report_device_id_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "report_device_id"
        )
        # Use run_all_workers_single_data for methods that don't need data
        futures = self.worker_group.run_all_workers_single_data(
            method_name, run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"]
        )
        # Wait for all futures to complete
        results = ray.get(futures)
        return results

    def _report_dp_openai_server_base_urls(self) -> list[Optional[str]]:
        """Report the data parallel OpenAI server base URLs of vLLM workers, only populated if it is async vLLM engine and the HTTP server is active."""
        if not self.cfg["vllm_cfg"]["async_engine"]:
            return [None]  # Not applicable since this is sync

        # Use run_all_workers_single_data for methods that don't need data
        futures = self.worker_group.run_all_workers_single_data(
            "report_dp_openai_server_base_url",
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )
        # Wait for all futures to complete
        results = ray.get(futures)
        return results

    def _collect_reserved_urls(self) -> list[Optional[str]]:
        """Collect reserved URLs from DP leaders before model loading.

        Only called when defer_model_load=True. Workers have bound ports
        during __init__ and can report their reserved URLs immediately.
        """
        if not self.cfg["vllm_cfg"]["async_engine"]:
            return [None]

        futures = self.worker_group.run_all_workers_single_data(
            "get_reserved_url",
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )
        results = ray.get(futures)
        return results

    def load_and_start(self) -> None:
        """Load models on all workers and start HTTP servers.

        Called after a deferred init (defer_model_load=True) to perform the
        heavy model loading. Updates dp_openai_server_base_urls with the actual
        running server URLs and populates device_uuids.
        """
        chat_settings: Optional[RayQueue] = None
        if self._dynamo_runtime is not None and self._dynamo_runtime.serves_chat:
            # The frontend builds its render workers from one engine's chat
            # settings while the engines load, so NeMo-Gym's first calls do
            # not wait for them.
            chat_settings = RayQueue(actor_options={"num_cpus": 0})
            leader = self.worker_group.workers[
                self.worker_group.get_dp_leader_worker_idx(0)
            ]
            ray.get(leader.announce_dynamo_chat_settings_to.remote(chat_settings))

        # Call load_model() on all model-owner workers
        futures = self.worker_group.run_all_workers_single_data(
            "load_model",
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )
        if chat_settings is not None:
            self._publish_dynamo_chat_settings(chat_settings, futures)
        ray.get(futures)

        # Post-init (collective rpc functions needed for async engine)
        self._post_init()

        # Refresh URLs from the actual running servers
        self.dp_openai_server_base_urls = self._report_dp_openai_server_base_urls()

        # Save device UUIDs
        self.device_uuids = self._report_device_id()
        self._register_dynamo_engines()

    @property
    def client_base_urls(self) -> list[Optional[str]]:
        """Where OpenAI clients such as NeMo-Gym send requests.

        The Dynamo frontends when they serve this fleet (``policy.generation.dynamo``);
        otherwise every data-parallel shard's own server, as
        ``dp_openai_server_base_urls``. Known before a deferred model load.
        """
        if self.dynamo_frontend_urls:
            return list(self.dynamo_frontend_urls)
        return self.dp_openai_server_base_urls

    def _start_dynamo_services(self, cluster: RayVirtualCluster) -> None:
        """Start the etcd, NATS and frontends this fleet's engines register with."""
        from nemo_rl.models.generation.dynamo.managed_runtime import (
            ManagedDynamoRuntime,
        )

        runtime = ManagedDynamoRuntime(
            dynamo_cfg=dynamo_cfg(self.cfg),
            model_name=self.cfg["model_name"],
            # The workers' venv carries ai-dynamo, so the frontend runs the same
            # release as every engine.
            frontend_python=self.worker_group.py_executable,
            ray_address=ray.get_runtime_context().gcs_address,
            # NeMo-Gym's chat calls need the flag, and the native worker starts
            # its chat server on it.
            serves_chat=bool(self.cfg["vllm_cfg"].get("expose_http_server")),
        )
        runtime.start(frontend_node_ids=cluster.get_node_ids())
        self._dynamo_runtime = runtime
        self.dynamo_frontend_urls = tuple(runtime.frontend_urls)

    def _publish_dynamo_chat_settings(
        self, chat_settings: RayQueue, loads: list[ray.ObjectRef]
    ) -> None:
        """Hand the frontend the chat settings an engine sends before it loads.

        Returns without them once any of ``loads`` has ended: registration
        then gives the frontend its settings, as without this.
        """
        assert self._dynamo_runtime is not None
        try:
            while True:
                try:
                    settings = chat_settings.get(timeout=1)
                except Empty:
                    ended, _ = ray.wait(loads, num_returns=1, timeout=0)
                    if ended:
                        return
                    continue
                self._dynamo_runtime.publish_chat_settings(settings)
                return
        finally:
            chat_settings.shutdown()

    def _register_dynamo_engines(self) -> None:
        """Serve every shard's engine through Dynamo; wait until it routes to all."""
        runtime = self._dynamo_runtime
        if runtime is None:
            return
        leader_indices = [
            self.worker_group.get_dp_leader_worker_idx(shard)
            for shard in range(self.dp_size)
        ]
        ray.get(
            [
                self.worker_group.workers[idx].start_dynamo_endpoint_async.remote(
                    namespace=runtime.namespace,
                    engine_env=runtime.engine_env,
                    leader_worker_idx=idx,
                )
                for idx in leader_indices
            ]
        )
        if resolve_disagg_layout(self.cfg).enabled:
            roles = self._dynamo_engine_roles()
            runtime.wait_for_engines(
                {
                    "prefill": roles.count("prefill"),
                    "backend": roles.count("decode"),
                },
                check_engines=self._check_dynamo_endpoints,
            )
        else:
            runtime.wait_for_engines(
                self.dp_size, check_engines=self._check_dynamo_endpoints
            )

    def _dynamo_engine_roles(self) -> list[str]:
        """The role of each native vLLM engine, in worker-group order."""
        width = self.model_parallel_size
        roles, _, _ = plan_engines(
            self.dp_size * width,
            layout=resolve_disagg_layout(self.cfg),
            aggregated_width=width,
            prefill_width=width,
            decode_width=width,
            backend_cfg_key="vllm_cfg",
        )
        return roles

    def _dynamo_role_workers(self, role: str) -> list[Any]:
        """Model-owning Ray actors for one role, retaining refit rank order."""
        return [
            self.worker_group.workers[self.worker_group.get_dp_leader_worker_idx(shard)]
            for shard, worker_role in enumerate(self._dynamo_engine_roles())
            if worker_role == role
        ]

    def _pause_dynamo_pd(
        self, *, clear_cache: bool, timeout_s: Optional[float]
    ) -> bool:
        """Drain P, then D, before any engine receives new weights."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s

        def remaining() -> Optional[float]:
            if deadline is None:
                return None
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise RefitAborted("Dynamo P/D did not drain before the refit deadline")
            return budget

        if not clear_cache:
            raise ValueError("Dynamo P/D requires clear_cache=true for refit")
        try:
            for role in ("prefill", "decode"):
                workers = self._dynamo_role_workers(role)
                if role == "decode":
                    # A wait pause does not start requests queued for remote KV.
                    while any(
                        ray.get(
                            [
                                worker.unfinished_dynamo_requests_async.remote()
                                for worker in workers
                            ],
                            timeout=remaining(),
                        )
                    ):
                        remaining()
                        time.sleep(0.05)
                results = ray.get(
                    [
                        worker.pause_generation_async.remote(
                            clear_cache=clear_cache, mode="wait"
                        )
                        for worker in workers
                    ],
                    timeout=remaining(),
                )
                if not all(results):
                    raise RuntimeError(
                        f"Failed to drain Dynamo {role} engines before refit"
                    )
        except ray.exceptions.GetTimeoutError as exc:
            raise RefitAborted(
                "Dynamo P/D did not drain before the refit deadline"
            ) from exc
        return True

    def _check_dynamo_endpoints(self) -> None:
        """Raise if a DP leader exited or its Dynamo endpoint stopped serving."""
        leaders = [
            self.worker_group.workers[self.worker_group.get_dp_leader_worker_idx(shard)]
            for shard in range(self.dp_size)
        ]
        try:
            errors = ray.get(
                [leader.dynamo_endpoint_error.remote() for leader in leaders]
            )
        except ray.exceptions.RayActorError as error:
            raise RuntimeError(
                "A vLLM engine exited while waiting for Dynamo registration."
            ) from error
        for shard, error in enumerate(errors):
            if error is not None:
                raise RuntimeError(
                    f"The Dynamo endpoint of generation shard {shard} stopped "
                    f"serving: {error}"
                )

    def _post_init(self):
        # Choose the appropriate method based on async_engine setting
        method_name = (
            "post_init_async" if self.cfg["vllm_cfg"]["async_engine"] else "post_init"
        )
        # Use run_all_workers_single_data for methods that don't need data
        futures = self.worker_group.run_all_workers_single_data(
            method_name, run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"]
        )
        # Wait for all futures to complete
        results = ray.get(futures)
        return results

    def setup_token_capture(
        self,
        dp_cfg: "DataPlaneConfig",
        staging_partition: str,
        *,
        capture_media: bool = False,
        media_family: str | None = None,
        top_logprobs: int = 0,
        generation_prefix_cuts_enabled: bool = False,
        generation_cut_control_token: str | None = None,
        generation_cut_control_timeout_s: float | None = None,
        prefix_write_max_rows: int,
        prefix_write_max_tokens: int,
        prefix_writers: int,
        prefix_read_max_rows: int,
        invalidate_rewritten_history: bool = False,
    ) -> "Optional[MediaColumnSpec]":
        """Install ledger-authoritative token capture in every DP-leader worker.

        Called once at setup when ``token_capture.enabled``; each async worker
        builds its in-worker data-plane client + TQTokenSink and makes the
        single Gym ``install_capture`` call. Returns the media column spec the
        leaders pinned (``None`` for text-only capture). The arguments are kept
        so ``restart_shard`` can install the same capture in a replacement.
        ``top_logprobs`` > 0 also stages sampler top-k log-probs.
        """
        assert self.cfg["vllm_cfg"]["async_engine"], (
            "token capture requires the async vLLM engine (the capture host "
            "is the worker's in-process HTTP server)"
        )
        setup = _TokenCaptureSetup(
            dp_cfg,
            staging_partition,
            capture_media,
            media_family,
            top_logprobs,
            generation_prefix_cuts_enabled,
            generation_cut_control_token,
            generation_cut_control_timeout_s,
            prefix_write_max_rows,
            prefix_write_max_tokens,
            prefix_writers,
            prefix_read_max_rows,
            invalidate_rewritten_history,
        )
        futures = self.worker_group.run_all_workers_single_data(
            "setup_token_capture",
            **asdict(setup),
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )
        self._token_capture_media = agreed_media_columns(ray.get(futures))
        self._token_capture_setup = setup
        if self._dynamo_runtime is not None:
            # NeMo-Gym's calls through Dynamo read their prefix in the frontend,
            # which also takes Gym's generation cuts for the engines.
            self._dynamo_runtime.publish_chat_capture(
                dp_cfg=dp_cfg,
                staging_partition=staging_partition,
                capture_media=capture_media,
                generation_cut_control_token=(
                    generation_cut_control_token
                    if generation_prefix_cuts_enabled
                    else None
                ),
                generation_cut_control_timeout_s=generation_cut_control_timeout_s,
            )
        return self._token_capture_media

    def get_data_plane_snapshots(self) -> list[dict[str, Any]]:
        """Capture-client counters from every frontend on each DP-leader worker."""
        futures = self.worker_group.run_all_workers_single_data(
            "get_data_plane_snapshots",
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )
        return [snapshot for snapshots in ray.get(futures) for snapshot in snapshots]

    def set_rollout_weight_version(self, version: int) -> None:
        """Rotate the weight version refit members stamp on captured model calls.

        Addresses the refit members, not the whole worker group. A dead shard's actor
        cannot answer, and a replacement that is still restarting is not built yet;
        walking every worker would raise on the first and wait on the second. A
        replacement gets the current version from restart_shard and every later one
        here, once it rejoins the refit.
        """
        self._rollout_weight_version = version
        leaders = self._refit_leaders_by_shard()
        if self.fleet_monitor is not None:
            # The membership is the last reconcile's, but the handles are live: a shard
            # condemned since then may already hold a replacement that is still loading.
            # A shard is absent before its handle is swapped and until restart_shard
            # returns, and restart_shard stamps the replacement itself, so reading the
            # absent set after the snapshot never addresses a replacement mid-build.
            absent = set(self.fleet_monitor.absent_shards())
            leaders = [leader for leader in leaders if leader[0] not in absent]
        futures = [
            worker.set_rollout_weight_version.remote(version=version)
            for _, _, worker in leaders
        ]
        for (shard_idx, leader_idx, worker), future in zip(leaders, futures):
            try:
                ray.get(future)
            except ray.exceptions.ActorDiedError as exc:
                if self.fleet_monitor is None:
                    raise
                # A late error from an old actor must not condemn its replacement.
                if self.worker_group.workers[leader_idx] is worker:
                    self.fleet_monitor.record_actor_death(shard_idx, error=str(exc))

    def _get_raw_spec_counters(self) -> dict[str | tuple[str, int], float]:
        """Collect raw spec decode counters from workers."""
        futures = self.worker_group.run_all_workers_single_data(
            "_get_raw_spec_counters",
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )
        worker_metrics = ray.get(futures)

        # Aggregate across workers
        return aggregate_spec_decode_counters(worker_metrics)

    def snapshot_step_metrics(self) -> None:
        """Snapshot current spec decode counters to begin tracking a training step.

        Call this before generation to establish a baseline for metrics delta.

        Raises:
            RuntimeWarning: If called twice without get_step_metrics() in between.
        """
        if self._step_metrics_snapshot is not None:
            warnings.warn(
                "snapshot_step_metrics() called again without get_step_metrics(). "
                "Previous snapshot will be overwritten.",
                RuntimeWarning,
            )
        # Callers do not guard this, and vLLM metric names change between
        # releases. None on failure, so the paired get_step_metrics returns {}
        # rather than delta-ing against a stale baseline.
        try:
            self._step_metrics_snapshot = self._get_raw_spec_counters()
        except ray.exceptions.RayActorError:
            # A dead generation actor is the caller's to handle: it has its own
            # RayActorError handler and this is not an observability failure.
            self._step_metrics_snapshot = None
            raise
        except Exception:
            warn_once(
                "vllm_step_metrics_snapshot", "failed to snapshot vLLM step metrics"
            )
            self._step_metrics_snapshot = None

    def get_step_metrics(self, *, keep_snapshot: bool = False) -> dict[str, float]:
        """Get vLLM engine metric deltas for the current window.

        Covers the speculative-decoding family plus the engine's token,
        sequence-length, request-outcome, prefix-cache and preemption series, all derived from the same
        pair of snapshots so the wider coverage costs no extra RPC.

        Args:
            keep_snapshot: Retain the end counters for the next window. A missing
                baseline is initialized without emitting deltas.

        Returns:
            Dictionary of delta metrics with 'vllm/' prefix.
            Returns empty dict when no baseline is available.

        Raises:
            RuntimeWarning: If no baseline is available and keep_snapshot is false.
        """
        if self._step_metrics_snapshot is None and not keep_snapshot:
            warnings.warn(
                "get_step_metrics() called without snapshot_step_metrics(). "
                "Call snapshot_step_metrics() before generation to track metrics.",
                RuntimeWarning,
            )
            return {}

        counters_start = self._step_metrics_snapshot
        # Reset before the work, not after: on failure a stale snapshot would
        # make the next snapshot_step_metrics() warn about a double snapshot.
        self._step_metrics_snapshot = None

        # Callers merge this into the step's metrics dict unguarded, so a
        # vLLM rename must cost observability rather than the run.
        try:
            counters_end = self._get_raw_spec_counters()
            if counters_start is None:
                self._step_metrics_snapshot = counters_end
                return {}
            step_metrics = compute_spec_decode_metrics(counters_start, counters_end)
            step_metrics.update(
                compute_engine_step_metrics(counters_start, counters_end)
            )
            if keep_snapshot:
                self._step_metrics_snapshot = counters_end
        except ray.exceptions.RayActorError:
            # See snapshot_step_metrics: the caller handles a dead actor.
            raise
        except Exception:
            warn_once("vllm_step_metrics_read", "failed to collect vLLM step metrics")
            return {}

        return step_metrics

    def init_collective(
        self, ip: str, port: int, world_size: int, *, train_world_size: int
    ) -> list[ray.ObjectRef]:
        """Initialize the collective communication."""
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        # Choose the appropriate method based on async_engine setting
        method_name = (
            "init_collective_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "init_collective"
        )

        total_workers = len(self.worker_group.workers)
        rank_prefix_list = resolve_vllm_rank_prefixes(
            total_workers, self.dp_size, self.vllm_dp_size
        )

        # Send world_size and rank for init collective to all workers
        futures = self.worker_group.run_all_workers_multiple_data(
            method_name,
            rank_prefix=rank_prefix_list,
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
            common_kwargs={
                "ip": ip,
                "port": port,
                "world_size": world_size,
                "train_world_size": train_world_size,
            },
        )

        # this function should co-work with lm_policy, so we should wait for all futures to complete outside
        return futures

    def shard_liveness_ref(self, shard_idx: int) -> ray.ObjectRef:
        """Liveness of the worker leading this shard. The caller need not know the layout."""
        leader_idx = self.worker_group.get_dp_leader_worker_idx(shard_idx)
        return self.worker_group.workers[leader_idx].is_alive.remote()

    def log_shard_gpu_state(
        self, shard_idx: int, *, label: str, timeout_s: float = 30.0
    ) -> None:
        """Read the shard leader's GPU from its own node. Never raises.

        The leader is enough: every worker of a shard is on the same bundle set and it is
        the leader's device that the replacement engine allocates on first.
        """
        if not self.worker_group or not self.worker_group.workers:
            return
        try:
            leader_idx = self.worker_group.get_dp_leader_worker_idx(shard_idx)
            self.worker_group.log_worker_gpu_state(
                leader_idx, label=label, timeout_s=timeout_s
            )
        except Exception as e:  # noqa: BLE001 - a diagnostic must never fail the restart
            print(f"  [GPU_DIAG] {label}: {type(e).__name__}: {e}", flush=True)

    def restart_shard(self, shard_idx: int) -> Optional[str]:
        """Rebuild one data-parallel shard's workers and bring its engine back up.

        Blocking and slow -- it reloads the model -- so callers run it off the control
        loop. Only this shard's workers are touched; the rest of the fleet keeps serving
        throughout.

        Mirrors the startup sequence (`create workers -> load_model -> post_init ->
        report URL`) rather than inventing a shorter one, because anything the deferred-
        load path does at startup is equally required for a replacement. It also
        installs the token capture that setup adds after startup (setup_token_capture
        and the current weight version), before the URL is returned, so a replacement
        is never published without it.

        Returns:
            The replacement's OpenAI base URL, or None for a sync engine that exposes no
            HTTP server. **The URL is expected to differ from the old one**: the new
            engine binds its own port, so callers must publish it rather than assume the
            fleet's URL list is still accurate.
        """
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        leader_idx = self.worker_group.get_dp_leader_worker_idx(shard_idx)
        # A shard is model_parallel_size workers; all of them died with the engine.
        worker_indices = range(leader_idx, leader_idx + self.model_parallel_size)
        for worker_idx in worker_indices:
            self.worker_group.recreate_worker(worker_idx)

        leader = self.worker_group.workers[leader_idx]
        # load_model ONLY on the deferred path, because only there is the model still
        # unloaded after __init__.
        #
        # The two startup paths are not the same sequence. With defer_model_load=True the
        # worker reserves a port and stashes its bundle_indices and seed for later, and
        # load_and_start() does the heavy lifting. With the default False -- which is what
        # every SingleController config uses -- __init__ loads the model itself, and
        # _deferred_seed is left at the None it was initialised to, because the branch that
        # assigns it returns early:
        #
        #     if not self.is_model_owner or not defer_model_load:
        #         return
        #     self._deferred_seed = seed
        #
        # Calling load_model there re-enters _create_engine with seed=None, and vLLM's
        # ModelConfig requires an int, so this fails five restarts in a row with
        # "ValidationError: seed - Input should be a valid integer". The recreated worker
        # already had a working engine; this call broke it.
        #
        # post_init and the URL report stay unconditional -- eager startup runs both too,
        # from VllmGeneration.__init__ rather than from load_and_start.
        if self._defer_model_load:
            ray.get(leader.load_model.remote())
        method_name = (
            "post_init_async" if self.cfg["vllm_cfg"]["async_engine"] else "post_init"
        )
        ray.get(getattr(leader, method_name).remote())

        # setup_token_capture runs once, at setup, so a recreated leader starts with
        # capture dormant: it would serve calls without staging them. Install the same
        # capture the fleet has, and its current weight version, before the URL is
        # published.
        if self._token_capture_setup is not None:
            media = ray.get(
                leader.setup_token_capture.remote(**asdict(self._token_capture_setup))
            )
            if media != self._token_capture_media:
                raise RuntimeError(
                    f"restarted shard {shard_idx} pinned media column spec {media}, "
                    f"but the fleet pinned {self._token_capture_media}"
                )
            if self._rollout_weight_version is not None:
                ray.get(
                    leader.set_rollout_weight_version.remote(
                        version=self._rollout_weight_version
                    )
                )
            print(
                f"  restart_shard: shard {shard_idx} token capture reinstalled "
                f"(weight version {self._rollout_weight_version})",
                flush=True,
            )

        if not self.cfg["vllm_cfg"]["async_engine"]:
            return None
        url = ray.get(leader.report_dp_openai_server_base_url.remote())
        if shard_idx < len(self.dp_openai_server_base_urls):
            self.dp_openai_server_base_urls[shard_idx] = url
        return url

    def set_refit_membership(self, membership: "RefitMembership") -> None:
        """Record which shards take part in refits from now on.

        Rebuilding the communicator is not enough on its own. Every refit dispatch --
        ``update_weights_from_collective``, ``nccl_reshard_refit`` -- goes through
        ``run_all_workers_*``, which walks the whole worker group. Left alone they would
        keep calling the dead shard's Ray actor after the rebuild and fail the refit with
        RayActorError, so the run would still die, just differently.
        """
        self._refit_membership = membership

    def _refit_leaders_by_shard(self) -> list[tuple[int, int, Any]]:
        """Snapshot (shard index, leader index, worker) in refit rank order.

        Falls back to every leader when no membership has been recorded, which is the
        state for the entire life of a run that never loses a shard.
        """
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")
        workers = self.worker_group.workers
        membership = self._refit_membership
        if membership is None:
            per_shard = len(workers) // self.dp_size
            shard_indices = range(self.dp_size)
        else:
            per_shard = membership.workers_per_shard
            shard_indices = membership.shard_prefixes
        leaders = []
        for shard_idx in shard_indices:
            leader_idx = shard_idx * per_shard
            if leader_idx >= len(workers):
                raise RuntimeError(
                    f"shard {shard_idx} maps to worker {leader_idx}, but the group has "
                    f"{len(workers)} workers"
                )
            leaders.append((shard_idx, leader_idx, workers[leader_idx]))
        return leaders

    def _refit_leader_workers(self) -> list[Any]:
        """DP leaders that should receive refit calls, in rank order."""
        return [worker for _, _, worker in self._refit_leaders_by_shard()]

    def rebuild_collective(
        self, membership: "RefitMembership", ip: str, port: int
    ) -> list[ray.ObjectRef]:
        """Re-init the collective over the surviving shards only.

        Deliberately not ``init_collective`` with a filter.
        ``run_all_workers_multiple_data`` walks every worker in the group, so it would
        dispatch to the shard we are rebuilding *because* it is gone -- and calling into
        a dead Ray actor is the hang this is meant to end. Here the surviving DP leaders
        are addressed directly.

        Only leaders are called: each one ``collective_rpc``s into its own TP/PP workers,
        so one Ray call per shard reaches every rank in it.
        """
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        rank_prefixes = resolve_refit_rank_prefixes(
            membership,
            len(self.worker_group.workers),
            self.dp_size,
            self.vllm_dp_size,
        )

        method_name = (
            "init_collective_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "init_collective"
        )
        workers = self.worker_group.workers
        futures: list[ray.ObjectRef] = []
        for shard_idx, rank_prefix in rank_prefixes.items():
            leader_idx = shard_idx * membership.workers_per_shard
            if leader_idx >= len(workers):
                raise RuntimeError(
                    f"shard {shard_idx} maps to worker {leader_idx}, but the group has "
                    f"{len(workers)} workers"
                )
            futures.append(
                getattr(workers[leader_idx], method_name).remote(
                    rank_prefix=rank_prefix,
                    ip=ip,
                    port=port,
                    world_size=membership.world_size,
                    train_world_size=membership.train_world_size,
                )
            )
        return futures

    @trace_fn(RLSpanGroup.GENERATION, "rl.vllm.generate")
    def generate(
        self, data: BatchedDataDict[GenerationDatumSpec], greedy: bool = False
    ) -> BatchedDataDict[GenerationOutputSpec]:
        """Generate a batch of data using vLLM."""
        assert isinstance(data, BatchedDataDict), (
            f"data must be a BatchedDataDict, got type: {type(data)}"
        )
        assert "input_ids" in data and "input_lengths" in data, (
            "input_ids and input_lengths are required in data for vLLM generation"
        )
        started_at = time.perf_counter()

        # Shard the data across the tied worker groups
        dp_size = self.sharding_annotations.get_axis_size("data_parallel")
        sharded_data: list[SlicedDataDict] = data.shard_by_batch_size(
            dp_size, allow_uneven_shards=True
        )
        print_multimodal_payload_metrics(
            collect_sharded_multimodal_payload_metrics(
                sharded_data,
                "vllm_generation",
                enabled=bool(self.cfg.get("_debug_payload_metrics")),
            )
        )
        future_bundle = self.worker_group.run_all_workers_sharded_data(
            "generate",
            data=sharded_data,
            in_sharded_axes=["data_parallel"],
            replicate_on_axes=None,  # just run on tp rank 0
            output_is_replicated=None,
            common_kwargs={"greedy": greedy},
        )

        # Get results from the workers, respecting tied worker groups (only one result per tied worker group)
        results = self.worker_group.get_all_worker_results(future_bundle)

        # Combine results from all tied worker groups
        combined: BatchedDataDict[GenerationOutputSpec] = BatchedDataDict.from_batches(
            results, pad_value_dict={"output_ids": self.cfg["_pad_token_id"]}
        )

        # Verify the output has all required fields
        required_keys = [
            "output_ids",
            "generation_lengths",
            "unpadded_sequence_lengths",
            "logprobs",
        ]
        missing_keys = [key for key in required_keys if key not in combined]
        if missing_keys:
            raise ValueError(
                f"Missing required keys for GenerationOutputSpec: {missing_keys}"
            )

        _record_vllm_generation_metrics(
            self.cfg.get("model_name"),
            data,
            combined,
            batch_duration_s=time.perf_counter() - started_at,
        )
        return combined

    @trace_fn(RLSpanGroup.GENERATION, "rl.vllm.generate_text")
    def generate_text(
        self, data: BatchedDataDict[GenerationDatumSpec], greedy: bool = False
    ) -> BatchedDataDict[GenerationOutputSpec]:
        """Generate text responses using vLLM."""
        assert isinstance(data, BatchedDataDict), (
            f"data must be a BatchedDataDict, got type: {type(data)}"
        )

        # Check if async engine is enabled
        if self.cfg["vllm_cfg"]["async_engine"]:
            raise RuntimeError(
                "generate_text cannot be used with async_engine=True. Use generate_text_async instead."
            )
        started_at = time.perf_counter()

        # Shard the data across the tied worker groups
        dp_size = self.sharding_annotations.get_axis_size("data_parallel")
        sharded_data: list[SlicedDataDict] = data.shard_by_batch_size(
            dp_size, allow_uneven_shards=True
        )
        print_multimodal_payload_metrics(
            collect_sharded_multimodal_payload_metrics(
                sharded_data,
                "vllm_text_generation",
                enabled=bool(self.cfg.get("_debug_payload_metrics")),
            )
        )
        future_bundle = self.worker_group.run_all_workers_sharded_data(
            "generate_text",
            data=sharded_data,
            in_sharded_axes=["data_parallel"],
            replicate_on_axes=None,  # just run on tp rank 0
            output_is_replicated=None,
            common_kwargs={"greedy": greedy},
        )

        # Get results from the workers, respecting tied worker groups (only one result per tied worker group)
        results = self.worker_group.get_all_worker_results(future_bundle)

        # Combine results from all tied worker groups
        combined: BatchedDataDict[GenerationOutputSpec] = BatchedDataDict.from_batches(
            results, pad_value_dict={"output_ids": self.cfg["_pad_token_id"]}
        )

        # Verify the output has all required fields
        required_keys = ["texts"]
        missing_keys = [key for key in required_keys if key not in combined]
        if missing_keys:
            raise ValueError(
                f"Missing required keys for GenerationOutputSpec: {missing_keys}"
            )

        _record_vllm_generation_metrics(
            self.cfg.get("model_name"),
            data,
            combined,
            batch_duration_s=time.perf_counter() - started_at,
        )
        return combined

    async def _async_generate_base(
        self,
        data: BatchedDataDict[GenerationDatumSpec],
        method_name: str,
        data_validation_fn,
        greedy: bool = False,
    ) -> AsyncGenerator[tuple[int, BatchedDataDict[GenerationOutputSpec]], None]:
        """Base async generation method that handles common worker management logic.

        Args:
            data: Input data for generation
            method_name: Name of the worker method to call ('generate_async' or 'generate_text_async')
            data_validation_fn: Function to validate input data
            greedy: Whether to use greedy decoding

        Yields:
            Tuple of (original_index, BatchedDataDict containing generation result)
        """
        if not self.cfg["vllm_cfg"]["async_engine"]:
            raise RuntimeError(
                f"{method_name} can only be used when async_engine is enabled in vLLM config."
            )

        assert isinstance(data, BatchedDataDict), (
            f"data must be a BatchedDataDict, got type: {type(data)}"
        )

        # Validate input data and handle empty case
        if not data_validation_fn(data):
            return

        # VllmAsyncGenerationWorker.generate_async: one sample per call.
        assert data.size == 1, (
            f"{method_name} is restricted to handle only single samples, "
            f"but received batch_size={data.size}. Please handle batching "
            f"outside this method."
        )

        # Pick the data-parallel shard to serve this request. With a fleet selector
        # attached, a quarantined shard is skipped; without one this is the historical
        # health-blind round-robin, so an unconfigured run behaves exactly as before.
        dp_shard_idx = self._next_dp_shard_idx()
        leader_worker_idx = self.worker_group.get_dp_leader_worker_idx(dp_shard_idx)
        print_multimodal_payload_metrics(
            collect_multimodal_payload_metrics(
                data,
                "vllm_generation_async",
                enabled=bool(self.cfg.get("_debug_payload_metrics")),
            )
        )

        if self.fleet_selector is not None:
            self.fleet_selector.acquire(dp_shard_idx)
        try:
            async for result in self._generate_on_shard(
                data=data,
                method_name=method_name,
                greedy=greedy,
                dp_shard_idx=dp_shard_idx,
                leader_worker_idx=leader_worker_idx,
            ):
                yield result
        finally:
            if self.fleet_selector is not None:
                self.fleet_selector.release(dp_shard_idx)

    def attach_fleet_health(
        self,
        monitor: GenerationFleetHealth,
        selector: HealthyShardSelector,
    ) -> None:
        """Route generation through fleet health from now on.

        Args:
            monitor: Owns shard eligibility and receives observed failures.
            selector: Picks among the shards the monitor considers serving.
        """
        if monitor.shard_count != self.worker_group.dp_size:
            raise ValueError(
                f"fleet monitor tracks {monitor.shard_count} shards but the worker "
                f"group has {self.worker_group.dp_size} data-parallel shards"
            )
        self.fleet_monitor = monitor
        self.fleet_selector = selector

    def _next_dp_shard_idx(self) -> int:
        """Return the data-parallel shard that should serve the next request."""
        if self.fleet_selector is not None:
            return self.fleet_selector.next_shard()

        shard_idx = self.current_generate_dp_shard_idx
        self.current_generate_dp_shard_idx = (
            self.current_generate_dp_shard_idx + 1
        ) % self.worker_group.dp_size
        return shard_idx

    async def _generate_on_shard(
        self,
        *,
        data: BatchedDataDict[GenerationDatumSpec],
        method_name: str,
        greedy: bool,
        dp_shard_idx: int,
        leader_worker_idx: int,
    ) -> AsyncGenerator[tuple[int, BatchedDataDict[GenerationOutputSpec]], None]:
        """Run one generation on a chosen shard, reporting its failures to the fleet.

        A dead worker surfaces here as a Ray actor error. Reporting it is what lets the
        next request skip this shard instead of rediscovering the same corpse, and
        re-raising it as ``GenerationUnavailable`` is what tells the rollout retry policy
        the prompt is fine and worth re-dispatching.
        """
        # Local import: nemo_rl.experience pulls the rollout stack, which must not
        # become a load-time dependency of the generation backend.
        from nemo_rl.experience.failures import GenerationUnavailable

        timeout_seconds = float(
            os.environ.get("NRL_VLLM_ASYNC_TIMEOUT_SECONDS", "900")
        )  # Default 15 minutes

        # Propagate cancellation to the Ray worker and its vLLM request.
        try:
            worker_gen_proxy = self.worker_group.run_single_worker_single_data(
                method_name=method_name,
                worker_idx=leader_worker_idx,
                data=data,
                greedy=greedy,
            )

            try:
                sample_result_ref = await anext(worker_gen_proxy)
            except StopAsyncIteration:
                raise RuntimeError(
                    f"Worker produced no output for the given sample {data}."
                )

            # Materialize the result from Ray's object store. ``anext`` above
            # resolves when the worker yields, but the object bytes have not yet
            # crossed the network to the driver — this is where that happens, and
            # where a Ray deadlock / unreachable worker would manifest, hence the
            # timeout.
            try:
                sample_result = await asyncio.wait_for(
                    sample_result_ref, timeout=timeout_seconds
                )
            except asyncio.TimeoutError as error:
                ray.cancel(worker_gen_proxy)
                # Reported and typed, not a bare RuntimeError. This is the one failure
                # the fleet-health docstrings cite to justify reactive reporting -- an
                # engine that answers is_alive from a live worker and still never
                # returns a generation -- and it used to be the one case that never
                # reached the ledger, because raising inside the try meant the
                # RayError handler below could not see it. The shard then dropped back
                # to inflight=0 and became the *preferred* next pick, at 900s a visit.
                if self.fleet_monitor is not None:
                    self.fleet_monitor.report_failure(dp_shard_idx, error)
                raise GenerationUnavailable(
                    f"generation shard {dp_shard_idx} (worker {leader_worker_idx}) "
                    f"did not return within {timeout_seconds}s. For longer sequences, "
                    f"increase timeout by setting: "
                    f"export NRL_VLLM_ASYNC_TIMEOUT_SECONDS="
                    f"{int(timeout_seconds * 2)}"
                ) from error

            # sample_result is a tuple: (original_idx, BatchedDataDict).
            original_idx, result_batch = sample_result
            result_batch["gen_leader_worker_idx"] = [int(leader_worker_idx)]
            # Clears the reported-failure streak: it counts *consecutive* failures, so
            # without a success signal it is monotonic and any shard eventually reaches
            # unhealthy_threshold however healthy it is.
            if self.fleet_monitor is not None:
                self.fleet_monitor.report_success(dp_shard_idx)
            # Inside the try: main added the cancellation handler below precisely so a
            # consumer abandoning this generator mid-yield still cancels the Ray call.
            yield (original_idx, result_batch)
        except ray.exceptions.RayError as error:
            if self.fleet_monitor is not None:
                self.fleet_monitor.report_failure(dp_shard_idx, error)
            raise GenerationUnavailable(
                f"generation shard {dp_shard_idx} (worker {leader_worker_idx}) "
                f"is unavailable: {type(error).__name__}: {error}"
            ) from error
        except (asyncio.CancelledError, GeneratorExit):
            ray.cancel(worker_gen_proxy)
            raise

    async def generate_text_async(
        self, data: BatchedDataDict[GenerationDatumSpec], greedy: bool = False
    ) -> AsyncGenerator[tuple[int, BatchedDataDict[GenerationOutputSpec]], None]:
        """Generate text responses asynchronously, yielding results as they are ready.

        Args:
            data: BatchedDataDict containing prompts with text strings
            greedy: Whether to use greedy decoding instead of sampling

        Yields:
            Tuple of (original_index, BatchedDataDict containing single text response)
        """

        def validate_text_data(data):
            if len(data["prompts"]) == 0:
                return False  # Return False for empty case to trigger early return
            return True

        async for result in self._async_generate_base(
            data, "generate_text_async", validate_text_data, greedy
        ):
            yield result

    async def generate_async(
        self, data: BatchedDataDict[GenerationDatumSpec], greedy: bool = False
    ) -> AsyncGenerator[tuple[int, BatchedDataDict[GenerationOutputSpec]], None]:
        """Generate responses asynchronously, yielding individual samples as they complete.

        This method provides per-sample streaming across all workers, yielding each
        sample result as soon as it's ready, regardless of which worker processed it.
        """

        def validate_generate_data(data):
            if "input_ids" not in data or "input_lengths" not in data:
                raise AssertionError(
                    "input_ids and input_lengths are required in data for vLLM generation"
                )
            if len(data["input_ids"]) == 0:
                return False  # Return False for empty case to trigger early return
            return True

        if self._dynamo_serves(data):
            if "sampling_params" in data:
                raise ValueError(
                    "Per-request sampling is unavailable with Dynamo generation"
                )
            if validate_generate_data(data):
                yield await self._generate_through_dynamo(data, greedy)
            return
        async for result in self._async_generate_base(
            data, "generate_async", validate_generate_data, greedy
        ):
            yield result

    def _dynamo_serves(self, data: BatchedDataDict[GenerationDatumSpec]) -> bool:
        """Whether a rollout goes through the Dynamo frontend's KV-aware router.

        Media-backed prompts keep this class's own dispatch: the engine does not
        yet take them through the frontend.
        """
        return bool(self.dynamo_frontend_urls) and not (VLLM_PROMPT_KEYS & data.keys())

    async def _generate_through_dynamo(
        self, data: BatchedDataDict[GenerationDatumSpec], greedy: bool
    ) -> tuple[int, BatchedDataDict[GenerationOutputSpec]]:
        """One rollout through the frontend, sampled by the engine as natively."""
        # Local import: nemo_rl.experience pulls the rollout stack, which must not
        # become a load-time dependency of the generation backend.
        from nemo_rl.experience.failures import (
            GenerationUnavailable,
            UnsupportedOutputCap,
        )
        from nemo_rl.models.generation.dynamo.rollout_client import (
            post_rollout,
            rollout_payload,
        )

        assert data.size == 1, (
            "generate_async is restricted to handle only single samples, "
            f"but received batch_size={data.size}. Please handle batching "
            "outside this method."
        )
        if (data.get("max_new_tokens_for_sample") or [None])[0] is not None:
            raise UnsupportedOutputCap(
                "Per-sample max_new_tokens_for_sample caps are not supported "
                "through the Dynamo frontend; set policy.generation.dynamo=false "
                "to use them."
            )
        verify_right_padding(data, pad_value=self.cfg["_pad_token_id"])
        input_length = int(data["input_lengths"][0].item())
        input_ids = data["input_ids"][0]
        stop_strings = data.get("stop_strings", [None])[0]
        payload = rollout_payload(
            model_name=self.cfg["model_name"],
            prompt_token_ids=input_ids[:input_length].tolist(),
            max_model_len=int(self.cfg["vllm_cfg"]["max_model_len"]),
            greedy=greedy,
            stop_strings=stop_strings,
        )
        url = f"{random.choice(self.dynamo_frontend_urls)}/completions"
        try:
            engine_data = await post_rollout(
                url, payload, dynamo_cfg(self.cfg).request_timeout_s
            )
        except RuntimeError as error:
            raise GenerationUnavailable(str(error)) from error
        output = rollout_output(
            rollout_result_from_wire(engine_data["rollout"]),
            input_ids=input_ids,
            input_length=input_length,
        )
        output["gen_leader_worker_idx"] = [int(engine_data["gen_leader_worker_idx"])]
        return 0, output

    def prepare_for_generation(self, *args: Any, **kwargs: Any) -> bool:
        """Wake workers up for colocated inference."""
        # non-colocated no need to wake up
        if not self.cfg["colocated"]["enabled"]:
            return True

        try:
            # Choose the appropriate method based on async_engine setting
            method_name = (
                "wake_up_async" if self.cfg["vllm_cfg"]["async_engine"] else "wake_up"
            )
            # Use run_all_workers_single_data for methods that don't need data
            futures = self.worker_group.run_all_workers_single_data(
                method_name,
                run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
                **kwargs,
            )
            # Wait for all futures to complete
            results = ray.get(futures)
            return all(result for result in results if result is not None)
        except Exception as e:
            print(f"Error during policy preparation: {e}")
            return False

    def finish_generation(
        self,
        *args: Any,
        discard_weights: bool = False,
        **kwargs: Any,
    ) -> bool:
        """Sleep workers and reset prefix cache.

        Args:
            discard_weights: Use vLLM sleep level 2 to release weight storage.
                Set this only when a full refit is guaranteed before the next
                generation.
        """
        try:
            # Choose the appropriate method based on setting
            # non-colocated only needs reset prefix cache, no need to sleep.
            if self.cfg["colocated"]["enabled"]:
                method_name = (
                    "sleep_async" if self.cfg["vllm_cfg"]["async_engine"] else "sleep"
                )
            else:
                method_name = (
                    "reset_prefix_cache_async"
                    if self.cfg["vllm_cfg"]["async_engine"]
                    else "reset_prefix_cache"
                )
            worker_kwargs = {"sleep_level": 2 if discard_weights else 1}
            if not self.cfg["colocated"]["enabled"]:
                worker_kwargs = {}

            # Use run_all_workers_single_data for methods that don't need data
            futures = self.worker_group.run_all_workers_single_data(
                method_name,
                run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
                **worker_kwargs,
            )
            # Wait for all futures to complete
            results = ray.get(futures)
            return all(result for result in results if result is not None)
        except Exception as e:
            print(f"Error during policy preparation: {e}")
            return False

    def _speculation_blocks_weight_discard(self) -> bool:
        """Return whether the speculative decoding and refit setup blocks discard."""
        vllm_kwargs = self.cfg.get("vllm_kwargs")
        if not vllm_kwargs:
            return False

        speculative_config = vllm_kwargs.get("speculative_config")
        if (
            not speculative_config
            or speculative_config.get("num_speculative_tokens") == 0
        ):
            return False

        method = speculative_config.get("method")
        if method in ("deepseek_mtp", "mtp"):
            return self.cfg.get("_mtp_weights_from_refit") is not True

        # Partial streams can omit draft-private parameters such as embeddings.
        return (
            self.cfg.get("_draft_weights_from_refit") is not True
            or self.cfg.get("_draft_full_refit") is not True
        )

    def shutdown(self) -> bool:
        """Shut down all vLLM workers and clean up resources."""
        try:
            if self.weight_synchronizer is not None:
                self.weight_synchronizer.shutdown()
            # Use the worker group's shutdown method with the worker's cleanup method
            return self.worker_group.shutdown(cleanup_method="shutdown")
        except ray.exceptions.RayActorError:
            # Workers already dead (e.g., shut down via another handle to the same actors).
            return True
        except Exception as e:
            print(f"Error during policy shutdown: {e}")
            return False
        finally:
            # After the engines: they leave discovery as their processes exit.
            if self._dynamo_runtime is not None:
                self._dynamo_runtime.shutdown()
                self._dynamo_runtime = None

    def __getstate__(self) -> dict[str, Any]:
        """Leave the driver-owned Dynamo services behind when shipped to an actor.

        Rollout actors receive this object; a copy keeps the frontend URL and the
        worker handles, but the service processes stay with the driver.
        """
        state = self.__dict__.copy()
        state["_dynamo_runtime"] = None
        return state

    def prepare_refit_info(
        self, state_dict_info: Optional[dict[str, Any]]
    ) -> Optional[list[str]]:
        """Prepare the info for refit.

        Returns:
            When MXFP8 trainer-side pre-quantization is enabled
            (vllm_cfg.refit_prequantize), the parameter names the engine wants
            quantized on the trainer before streaming. None otherwise.
        """
        if state_dict_info is None:
            return None
        # Choose the appropriate method based on async_engine setting
        method_name = (
            "prepare_refit_info_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "prepare_refit_info"
        )

        # Surviving leaders only, like update_weights_from_collective and the reshard
        # plan distribution. run_all_workers_single_data walks the WHOLE group, so once a
        # shard is lost this called its dead actor and raised ActorDiedError -- out of
        # reconcile_communicator, past the recovery, and into the run -- killing it
        # seconds after the rebuild had already succeeded. It is reached on the recovery
        # path precisely because a shard is absent, so the whole-group fan-out is wrong
        # exactly when it runs.
        #
        # rank_0_only over tensor_parallel/pipeline_parallel is what the group call did,
        # and _refit_leader_workers is the same set restricted to the live membership.
        futures = [
            getattr(worker, method_name).remote(state_dict_info=state_dict_info)
            for worker in self._refit_leader_workers()
        ]

        # Union the fp8-eligible parameter names across workers: replicas are
        # equivalent, but with pipeline parallelism each worker only reports
        # the parameters of its local shard.
        names = sorted(
            {name for result in ray.get(futures) if result for name in result}
        )
        if self.cfg["vllm_cfg"].get("refit_prequantize") and not names:
            raise RuntimeError(
                "vllm_cfg.refit_prequantize=true, but vLLM reported no "
                "FP8-eligible parameters; check the FP8 config and ignored layers."
            )
        return names or None

    def update_weights_via_ipc_zmq(self) -> list[ray.ObjectRef]:
        """Update weights of the policy using IPC handles via ZMQ socket."""
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        # Choose the appropriate method based on async_engine setting
        method_name = (
            "update_weights_via_ipc_zmq_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "update_weights_via_ipc_zmq"
        )

        # Use run_all_workers_single_data since no data needs to be passed
        futures = self.worker_group.run_all_workers_single_data(
            method_name,
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )

        # this function should co-work with lm_policy, so we should wait for all futures to complete outside
        return futures

    def update_weights_from_collective(
        self, refit_timeout_s: Optional[float] = None
    ) -> list[ray.ObjectRef]:
        """Update weights of the policy using collective communication."""
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        # Choose the appropriate method based on async_engine setting
        method_name = (
            "update_weights_from_collective_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "update_weights_from_collective"
        )

        # Addressed per surviving leader rather than via run_all_workers_single_data,
        # which walks the whole group: after a shard is lost that would call its dead
        # actor and fail the refit, undoing the rebuild that just happened.
        futures = [
            getattr(worker, method_name).remote(refit_timeout_s=refit_timeout_s)
            for worker in self._refit_leader_workers()
        ]

        # this function should co-work with lm_policy, so we should wait for all futures to complete outside
        return futures

    def init_nccl_reshard_comm_group(
        self,
        pp_ips: list[str],
        pp_ports: list[int],
        pp_size: int,
        train_ranks_per_stage: int,
        sub_world_size: int,
    ) -> list[ray.ObjectRef]:
        """Initialize the nccl_reshard bulk-path comm group(s) on all gen workers.

        One group per PP stage (non-PP = ``pp_size`` 1).
        """
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        method_name = (
            "init_nccl_reshard_comm_group_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "init_nccl_reshard_comm_group"
        )

        rank_prefix_list = resolve_vllm_rank_prefixes(
            len(self.worker_group.workers), self.dp_size, self.vllm_dp_size
        )

        futures = self.worker_group.run_all_workers_multiple_data(
            method_name,
            rank_prefix=rank_prefix_list,
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
            common_kwargs={
                "pp_ips": pp_ips,
                "pp_ports": pp_ports,
                "pp_size": pp_size,
                "train_ranks_per_stage": train_ranks_per_stage,
                "sub_world_size": sub_world_size,
            },
        )
        # co-works with lm_policy; wait for all futures to complete outside
        return futures

    def prepare_nccl_reshard_refit_info(self, refit_infos: list[dict]) -> None:
        """Forward per-layer param metadata to vLLM workers for nccl_reshard refit."""
        assert len(refit_infos) == 1, "vLLM generation has a single reshard layout"
        refit_info = refit_infos[0]
        method_name = (
            "prepare_nccl_reshard_refit_info_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "prepare_nccl_reshard_refit_info"
        )
        # Surviving leaders only; see update_weights_from_collective. This one matters
        # doubly: the plan being distributed is the *regenerated* one, sized for the
        # surviving fleet, and handing it to a shard that is not in that fleet is
        # meaningless even if its actor happened to answer.
        futures = [
            getattr(worker, method_name).remote(refit_info=refit_info)
            for worker in self._refit_leader_workers()
        ]
        ray.get(futures)

    def rebuild_nccl_reshard_comm_group(
        self,
        membership: "RefitMembership",
        pp_ips: list[str],
        pp_ports: list[int],
        pp_size: int,
        train_ranks_per_stage: int,
        sub_world_size: int,
        layout_index: int = 0,
    ) -> list[ray.ObjectRef]:
        """Re-init the bulk-path comm groups over the surviving shards only.

        The bulk groups are sized ``train_ranks_per_stage + inference_world_size``, so
        losing a shard changes their world size as well as the shared
        ``model_update_group``'s -- both families have to be rebuilt together or the two
        disagree about who is present.
        """
        assert layout_index == 0, "vLLM generation has a single reshard layout"
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        rank_prefixes = resolve_refit_rank_prefixes(
            membership,
            len(self.worker_group.workers),
            self.dp_size,
            self.vllm_dp_size,
        )

        method_name = (
            "init_nccl_reshard_comm_group_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "init_nccl_reshard_comm_group"
        )
        workers = self.worker_group.workers
        futures: list[ray.ObjectRef] = []
        for shard_idx, rank_prefix in rank_prefixes.items():
            leader = workers[shard_idx * membership.workers_per_shard]
            futures.append(
                getattr(leader, method_name).remote(
                    rank_prefix=rank_prefix,
                    pp_ips=pp_ips,
                    pp_ports=pp_ports,
                    pp_size=pp_size,
                    train_ranks_per_stage=train_ranks_per_stage,
                    sub_world_size=sub_world_size,
                )
            )
        return futures

    def nccl_reshard_refit(
        self, refit_timeout_s: Optional[float] = None
    ) -> list[ray.ObjectRef]:
        """Receive weights from training workers via nccl_reshard (xferdtensor)."""
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        method_name = (
            "nccl_reshard_refit_async"
            if self.cfg["vllm_cfg"]["async_engine"]
            else "nccl_reshard_refit"
        )
        # Surviving leaders only; see update_weights_from_collective.
        return [
            getattr(worker, method_name).remote(refit_timeout_s=refit_timeout_s)
            for worker in self._refit_leader_workers()
        ]

    def start_gpu_profiling(self) -> None:
        """Start GPU profiling."""
        futures = self.worker_group.run_all_workers_single_data("start_gpu_profiling")
        ray.get(futures)

    def stop_gpu_profiling(self) -> None:
        """Stop GPU profiling."""
        futures = self.worker_group.run_all_workers_single_data("stop_gpu_profiling")
        ray.get(futures)

    def _collect_vllm_logger_metrics(self, worker_method_name: str) -> dict[str, Any]:
        """Collect one logger payload from every model-owner vLLM worker."""
        if not self.cfg["vllm_cfg"].get("enable_vllm_metrics_logger", False):
            return {}
        if not self.cfg["vllm_cfg"].get("async_engine", False):
            return {}

        futures: list[ray.ObjectRef] = []
        dp_indices: list[int] = []
        for dp_idx in range(self.worker_group.dp_size):
            worker_idx = self.worker_group.get_dp_leader_worker_idx(dp_idx)
            future = self.worker_group.run_single_worker_single_data(
                worker_method_name,
                worker_idx=worker_idx,
            )
            futures.append(future)
            dp_indices.append(dp_idx)

        results = ray.get(futures)
        vllm_logger_metrics: dict[str, dict[int, list[Any]]] = {
            "inflight_batch_sizes": {},  # dp_idx -> list[int]
            "num_pending_samples": {},  # dp_idx -> list[int]
            "kv_cache_usage_perc": {},  # dp_idx -> list[float]
            "generation_tokens": {},  # dp_idx -> list[int]
        }

        for dp_idx, stats in zip(dp_indices, results):
            if not stats:
                continue
            inflight_batch_sizes = stats.get("inflight_batch_sizes")
            if inflight_batch_sizes:
                vllm_logger_metrics["inflight_batch_sizes"][dp_idx] = (
                    inflight_batch_sizes
                )
            num_pending_samples = stats.get("num_pending_samples")
            if num_pending_samples:
                vllm_logger_metrics["num_pending_samples"][dp_idx] = num_pending_samples
            kv_cache_usage_perc = stats.get("kv_cache_usage_perc")
            if kv_cache_usage_perc:
                vllm_logger_metrics["kv_cache_usage_perc"][dp_idx] = kv_cache_usage_perc
            generation_tokens = stats.get("generation_tokens")
            if generation_tokens:
                vllm_logger_metrics["generation_tokens"][dp_idx] = generation_tokens

        return vllm_logger_metrics

    def get_vllm_logger_metrics(self) -> dict[str, Any]:
        """Collect vLLM metric histories for step-level performance reports."""
        return self._collect_vllm_logger_metrics("get_vllm_logger_metrics")

    def drain_latest_vllm_logger_metrics(self) -> dict[str, Any]:
        """Consume bounded latest-value snapshots for frequent telemetry polls."""
        return self._collect_vllm_logger_metrics("drain_latest_vllm_logger_metrics")

    def clear_vllm_logger_metrics(self) -> None:
        if not self.cfg["vllm_cfg"].get("enable_vllm_metrics_logger", False):
            return
        if not self.cfg["vllm_cfg"].get("async_engine", False):
            return
        futures = self.worker_group.run_all_workers_single_data(
            "clear_vllm_logger_metrics",
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )
        ray.get(futures)

    def clear_logger_metrics(self) -> None:
        """Clear logger metrics for performance reporting."""
        self.clear_vllm_logger_metrics()

    def get_logger_metrics(self) -> dict[str, Any]:
        """Get logger metrics for performance reporting."""
        return self.get_vllm_logger_metrics()

    def drain_latest_logger_metrics(self) -> dict[str, Any]:
        """Consume latest values without transferring full worker histories."""
        metrics = self.drain_latest_vllm_logger_metrics()
        # From the URLs: the controller's pickled copy has no runtime object.
        if metrics and self.dynamo_frontend_urls:
            # Deferred: only a Dynamo run loads the managed runtime.
            from nemo_rl.models.generation.dynamo.managed_runtime import frontend_load

            # A call waiting in a frontend is in no engine's counts.
            metrics.update(frontend_load(self.dynamo_frontend_urls))
        return metrics

    def __del__(self) -> None:
        """Shuts down the worker groups when the object is deleted or is garbage collected.

        This is an extra safety net in case the user forgets to call shutdown() and the pointer to
        the object is lost due to leaving a function scope. It's always recommended that the
        user calls shutdown().
        """
        self.shutdown()

    def invalidate_kv_cache(self) -> bool:
        """Invalidate reusable caches in vLLM (e.g., prefix/KV cache) after weight updates.

        For async_engine, calls reset_prefix_cache_async on workers. For sync, calls reset_prefix_cache.
        Returns True if all workers report success.
        """
        try:
            method_name = (
                "reset_prefix_cache_async"
                if self.cfg["vllm_cfg"]["async_engine"]
                else "reset_prefix_cache"
            )
            futures = self.worker_group.run_all_workers_single_data(
                method_name,
                run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
            )
            results = ray.get(futures)
            return all(result for result in results if result is not None)
        except Exception as e:
            print(f"Error invalidating vLLM caches: {e}")
            return False

    def pause_generation_for_refit(
        self, *, clear_cache: bool, timeout_s: Optional[float] = None
    ) -> bool:
        """Pause every async vLLM engine while preserving in-flight requests."""
        if not self.cfg["vllm_cfg"]["async_engine"]:
            return super().pause_generation_for_refit(
                clear_cache=clear_cache, timeout_s=timeout_s
            )
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        if resolve_disagg_layout(self.cfg).enabled:
            return self._pause_dynamo_pd(clear_cache=clear_cache, timeout_s=timeout_s)

        # Address surviving DP leaders directly. SingleController may have rebuilt the
        # refit communicator after losing a shard; walking the whole worker group here
        # would call the dead Ray actor and undo that recovery before the refit starts.
        futures = [
            worker.pause_generation_async.remote(clear_cache=clear_cache)
            for worker in self._refit_leader_workers()
        ]
        try:
            results = ray.get(futures, timeout=timeout_s)
        except ray.exceptions.GetTimeoutError as exc:
            raise RefitAborted(
                f"vLLM generation pause did not return within {timeout_s}s"
            ) from exc
        if not all(results):
            raise RuntimeError("Failed to pause every async vLLM engine")
        return True

    def captured_call_progress(
        self, *, timeout_s: Optional[float] = None
    ) -> list[dict[str, Any]]:
        """Collect each paused engine's running captured calls and their lengths."""
        if not self.cfg["vllm_cfg"]["async_engine"]:
            return []
        futures = [
            worker.captured_call_progress.remote()
            for worker in self._refit_leader_workers()
        ]
        return [
            progress
            for progress in ray.get(futures, timeout=timeout_s)
            if progress is not None
        ]

    def resume_generation_after_refit(
        self, *, timeout_s: Optional[float] = None
    ) -> bool:
        """Resume surviving engines; fleet health excludes confirmed actor deaths."""
        if not self.cfg["vllm_cfg"]["async_engine"]:
            return super().resume_generation_after_refit(timeout_s=timeout_s)
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")

        if resolve_disagg_layout(self.cfg).enabled:
            deadline = None if timeout_s is None else time.monotonic() + timeout_s
            for role in ("decode", "prefill"):
                budget = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                results = ray.get(
                    [
                        worker.resume_generation_async.remote()
                        for worker in self._dynamo_role_workers(role)
                    ],
                    timeout=budget,
                )
                if not all(results):
                    raise RuntimeError(f"Failed to resume Dynamo {role} engines")
            return True

        leaders = self._refit_leaders_by_shard()
        futures = [worker.resume_generation_async.remote() for _, _, worker in leaders]
        # Settle all calls within one budget before inspecting failures. A dead leader
        # must not prevent us from waiting for the surviving engines to resume.
        _, pending = ray.wait(futures, num_returns=len(futures), timeout=timeout_s)
        if pending:
            raise RefitAborted(
                f"vLLM generation resume did not return within {timeout_s}s"
            )
        for (shard_idx, leader_idx, worker), future in zip(leaders, futures):
            try:
                resumed = ray.get(future)
            except ray.exceptions.ActorDiedError as exc:
                if self.fleet_monitor is None:
                    raise
                # A late error from an old actor must not condemn its replacement.
                if self.worker_group.workers[leader_idx] is worker:
                    self.fleet_monitor.record_actor_death(shard_idx, error=str(exc))
                continue
            if not resumed:
                raise RuntimeError("Failed to resume every async vLLM engine")
        if self.fleet_monitor is not None:
            self.fleet_monitor.raise_if_exhausted()
        return True

    def flush_obsolete_generation_cut_rows(
        self, epoch: int, *, timeout_s: Optional[float] = None
    ) -> bool:
        """Delete chunk rows of calls that ended before snapshot ``epoch``."""
        if not self.cfg["vllm_cfg"]["async_engine"]:
            raise RuntimeError(
                "flush_obsolete_generation_cut_rows requires async_engine=True"
            )
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")
        futures = self.worker_group.run_all_workers_single_data(
            "flush_obsolete_generation_cut_rows_async",
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
            epoch=epoch,
        )
        if not all(ray.get(futures, timeout=timeout_s)):
            raise RuntimeError(
                "flush_obsolete_generation_cut_rows failed on an async vLLM engine"
            )
        return True

    def get_generation_prefix_counts(self) -> dict[str, int]:
        """Sum over workers and their HTTP frontends of generation-prefix counts."""
        if not self.worker_group or not self.worker_group.workers:
            raise RuntimeError("Worker group is not initialized")
        futures = self.worker_group.run_all_workers_single_data(
            "get_generation_prefix_counts_per_frontend",
            run_rank_0_only_axes=["tensor_parallel", "pipeline_parallel"],
        )
        totals: dict[str, int] = {}
        for counts in (
            frontend for frontends in ray.get(futures) for frontend in frontends
        ):
            for name, value in counts.items():
                totals[name] = totals.get(name, 0) + value
        return totals

    @property
    def requires_kv_scale_sync(self) -> bool:
        """Check if KV cache scales should be synchronized during refit.

        Only traditional per-tensor FP8 caches expose separately refittable
        k_scale/v_scale parameters.
        """
        kv_cache_dtype = self.cfg["vllm_cfg"].get("kv_cache_dtype")
        return kv_cache_dtype in REFITTABLE_FP8_KV_CACHE_DTYPES
