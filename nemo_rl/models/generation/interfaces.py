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
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cache
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    NotRequired,
    Optional,
    TypedDict,
    Union,
)

import ray
import torch
from pydantic import (
    BaseModel,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    model_validator,
)

from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import DEFAULT_DISAGG_FRONTEND_PORT_RANGE_LOW

if TYPE_CHECKING:
    from nemo_rl.data.captured_media import MediaColumnSpec
    from nemo_rl.data_plane.interfaces import DataPlaneConfig

# Routed-expert index tensors ([seq, layers, topk]) are carried in the narrowest
# signed dtype that fits ids 0..num_experts-1 plus the -1 missing-route sentinel:
# int8 for <=128 experts (e.g. Qwen3-MoE), int16 for <=32768 (e.g. DeepSeek-V3),
# int32 beyond. This shrinks message logs, transports, replay buffers, and
# checkpoints 2-4x vs int32. The Megatron replay install converts to int64 at the
# gather site, so training math is unaffected. When the expert count cannot be
# determined, fall back to int16.
ROUTED_EXPERTS_FALLBACK_DTYPE = torch.int16

# A routed-expert row whose every top-k slot is this value means "no route was
# captured for this token"; the Megatron replay install falls back to the model's
# own router for those rows. Partially-negative rows are rejected as corruption.
ROUTED_EXPERTS_MISSING_ROUTE_SENTINEL = -1

_ROUTED_EXPERTS_DTYPE_NAMES = {
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
}


@cache
def _warn_unsupported_in_flight_refit_pause_once(backend_name: str) -> None:
    """Warn once per backend type when native refit pause is unavailable."""
    print(
        f"⚠️ {backend_name} has no native generation pause/resume support; "
        "continuing with the backend's existing in-flight refit behavior"
    )


def get_num_routed_experts(hf_config: Any) -> Optional[int]:
    """Best-effort read of the routed-expert count from a HF model config.

    Checks the attribute names used by the common MoE architectures (Qwen-MoE,
    DeepSeek, Mixtral), including nested ``text_config`` for VLMs. Returns None
    for dense models or unrecognized configs.
    """
    for owner in (hf_config, getattr(hf_config, "text_config", None)):
        if owner is None:
            continue
        for attr in ("num_experts", "n_routed_experts", "num_local_experts"):
            value = getattr(owner, attr, None)
            if isinstance(value, int) and value > 0:
                return value
    return None


def resolve_routed_experts_dtype(num_experts: Optional[int]) -> torch.dtype:
    """Return the narrowest signed dtype that fits expert ids and the -1 sentinel."""
    if num_experts is None:
        return ROUTED_EXPERTS_FALLBACK_DTYPE
    if num_experts - 1 <= torch.iinfo(torch.int8).max:
        return torch.int8
    if num_experts - 1 <= torch.iinfo(torch.int16).max:
        return torch.int16
    return torch.int32


def resolve_routed_experts_dtype_name_for_model(model_name: str) -> str:
    """Resolve the routed-experts carry dtype name ("int8"/"int16"/"int32") for a model.

    Used where only the model name is available (e.g. building the NeMo-Gym env
    config on the driver). Falls back to the default dtype name if the config
    cannot be loaded.
    """
    # Deferred import: transformers config loading is only needed for this sizing.
    from transformers import AutoConfig

    try:
        hf_config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    except (OSError, ValueError):
        return _ROUTED_EXPERTS_DTYPE_NAMES[ROUTED_EXPERTS_FALLBACK_DTYPE]
    return _ROUTED_EXPERTS_DTYPE_NAMES[
        resolve_routed_experts_dtype(get_num_routed_experts(hf_config))
    ]


def verify_right_padding(
    data: Union[
        BatchedDataDict["GenerationDatumSpec"], BatchedDataDict["GenerationOutputSpec"]
    ],
    pad_value: int = 0,
    raise_error: bool = True,
) -> tuple[bool, Union[str, None]]:
    """Verify that a tensor is right-padded according to the provided lengths.

    Arguments:
        data: The BatchedDataDict to check, containing either:
            - For GenerationDatumSpec: input_ids and input_lengths
            - For GenerationOutputSpec: output_ids and unpadded_sequence_lengths
        pad_value: The expected padding value (default: 0)
        raise_error: Whether to raise an error if wrong padding is detected

    Returns:
        Tuple of (is_right_padded, error_message)
        - is_right_padded: True if right padding confirmed, False otherwise
        - error_message: None if properly padded, otherwise a description of the issue
    """
    # Extract tensors from the BatchedDataDict
    assert isinstance(data, BatchedDataDict), (
        f"data must be a BatchedDataDict, got type: {type(data)}"
    )

    assert pad_value is not None, (
        "Tokenizer does not have a pad_token_id. \n"
        "Please use the nemo_rl.algorithms.utils.get_tokenizer(...) API which sets pad_token_id if absent."
    )

    # Determine which type of data we're dealing with
    if "input_ids" in data and "input_lengths" in data:
        # GenerationDatumSpec
        tensor = data["input_ids"]
        lengths = data["input_lengths"]
    elif "output_ids" in data and "unpadded_sequence_lengths" in data:
        # GenerationOutputSpec
        tensor = data["output_ids"]
        lengths = data["unpadded_sequence_lengths"]
    else:
        msg = f"Could not find the required pairs of fields. Expected either (input_ids, input_lengths) or (output_ids, unpadded_sequence_lengths). Got keys: {data.keys()}"
        if raise_error:
            raise ValueError(msg)
        return False, msg

    if tensor.ndim != 2:
        msg = f"Expected 2D tensor for padding check, got shape {tensor.shape}"
        if raise_error:
            raise ValueError(msg)
        return False, msg

    batch_size, seq_len = tensor.shape
    if lengths.shape[0] != batch_size:
        msg = f"Mismatch between tensor batch size ({batch_size}) and lengths tensor size ({lengths.shape[0]})"
        if raise_error:
            raise ValueError(msg)
        return False, msg

    # Check each sequence to verify zero padding on the right
    for i in range(batch_size):
        length = lengths[i].item()
        if length > seq_len:
            msg = f"Length {length} at index {i} exceeds tensor sequence dimension {seq_len}"
            if raise_error:
                raise ValueError(msg)
            return False, msg

        # Check that all positions after length are pad_value
        if length < seq_len and not torch.all(tensor[i, length:] == pad_value):
            non_pad_indices = torch.where(tensor[i, length:] != pad_value)[0] + length
            msg = f"Non-padding values found after specified length at index {i}: positions {non_pad_indices.tolist()}"
            if raise_error:
                raise ValueError(msg)
            return False, msg

    return True, None


class ResourcesConfig(TypedDict):
    gpus_per_node: int
    num_nodes: int


class OptionalResourcesConfig(TypedDict):
    """Allow null resource counts before validation."""

    gpus_per_node: int | None
    num_nodes: int | None


class DisaggConfig(BaseModel, extra="allow"):
    """Prefill/decode disaggregation, in the terms every backend shares."""

    enabled: bool = False

    # Engines per replica; independent, so the P:D ratio is free.
    num_prefill_engines: int = 1
    num_decode_engines: int = 1

    # Frontend servers per replica, each its own actor with a distinct URL. The
    # rollout client shards conversations across them by session, so one
    # frontend's CPU stops being the replica's throughput ceiling.
    num_frontend_workers: int = 1

    # Render and tokenize on the frontends instead of the prefill adapter,
    # which is one thread per engine and scales only by adding GPUs.
    # Frontends are CPU-only -- this is what num_frontend_workers buys.
    frontend_tokenize: bool = False

    # base + replica_idx * num_frontend_workers + frontend_idx. Deterministic
    # so a restarted frontend re-binds the same port and its URL stays valid.
    # Like every service port it must stay below 9000, the ephemeral floor on
    # some DGX/GB200 nodes; the default band is virtual_cluster's
    # DEFAULT_DISAGG_FRONTEND_PORT_RANGE_*.
    frontend_base_port: int = DEFAULT_DISAGG_FRONTEND_PORT_RANGE_LOW


class ColocationConfig(TypedDict):
    enabled: bool
    resources: OptionalResourcesConfig


class CheckpointEngineConfig(TypedDict):
    """Normalized internal configuration for checkpoint-engine refit."""

    # "nixl" or a "module:ClassName" path to a CheckpointEngine implementation
    backend: str
    # fraction of total GPU memory used by each transfer bucket
    update_weights_bucket_memory_ratio: float
    # per-backend constructor kwargs, keyed by the configured backend string
    engine_kwargs: dict[str, dict[str, Any]]


class SamplerReplayConfig(BaseModel, extra="allow"):
    """Sampler replay, with or without loss_fn.score_centering."""

    # Renormalize the trainer's top-k/top-p log-probs over the support the sampler
    # actually drew from (its captured top-K head) instead of recomputing the
    # filters. Requires top_logprobs >= top_k and token capture. False: the
    # trainer recomputes top_k/top_p on its own logits.
    enabled: bool = False


class RemoteGeneratorEndpoint(BaseModel, extra="forbid"):
    """One generator of ``RemoteGenerationConfig.generators``.

    Its other settings override the block's; None keeps the block's value.
    """

    endpoint: str
    run_id: str | None = None
    timeout_s: PositiveFloat | None = None
    api_key_env: str | None = None
    wait_for_ready_s: NonNegativeFloat | None = None


class RemoteGenerationConfig(BaseModel, extra="forbid"):
    """Generators served by other jobs (``examples/run_component.py``).

    With this block the SingleController reserves no inference GPUs and reaches
    the generators over HTTP; ``backend`` must name the backend they serve.
    Name one generator with ``endpoint``, or several with ``generators``.
    """

    # Base URL the generator host advertised, e.g. "http://10.0.0.5:8000".
    endpoint: str | None = None
    # Several generators, each in its own job, serving the same model.
    generators: list[RemoteGeneratorEndpoint] | None = None
    # Logical run the hosts were started with (their --run-id).
    run_id: str
    # Per-call timeout; weight updates block for their full duration.
    timeout_s: PositiveFloat = 600.0
    # Environment variable holding the hosts' bearer token, if they require one.
    api_key_env: str | None = None
    # How long to wait for a generator host that is still starting (0: fail at once).
    wait_for_ready_s: NonNegativeFloat = 0.0

    @model_validator(mode="after")
    def _one_target(self) -> "RemoteGenerationConfig":
        if (self.endpoint is None) == (self.generators is None):
            raise ValueError(
                "policy.generation.remote takes exactly one of endpoint or generators"
            )
        urls = [entry.endpoint for entry in self.generators or []]
        if self.endpoint is not None:
            urls.append(self.endpoint)
        if bad := [url for url in urls if not url.startswith(("http://", "https://"))]:
            raise ValueError(
                "policy.generation.remote endpoints need http:// or https://, e.g. "
                f"http://10.0.0.5:8000; got {bad}"
            )
        if self.generators is not None:
            if not self.generators:
                raise ValueError("policy.generation.remote.generators is empty")
            endpoints = [entry.endpoint.rstrip("/") for entry in self.generators]
            if len(set(endpoints)) != len(endpoints):
                raise ValueError(
                    "policy.generation.remote.generators repeats an endpoint: "
                    f"{endpoints}"
                )
        return self

    def targets(self) -> list["RemoteGenerationConfig"]:
        """One single-endpoint block per generator, with its overrides applied."""
        if self.generators is None:
            return [self]
        return [
            self.model_copy(
                update={
                    **entry.model_dump(exclude_none=True),
                    "generators": None,
                }
            )
            for entry in self.generators
        ]


class GenerationConfig(TypedDict):
    """Configuration for generation."""

    backend: str
    # Generators served by other jobs; see RemoteGenerationConfig. None (or absent):
    # generation runs in this job.
    remote: NotRequired[RemoteGenerationConfig | None]
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int | None
    # Sampler replay (see SamplerReplayConfig); absent means disabled.
    sampler_replay: NotRequired[SamplerReplayConfig]
    # Number of sampler candidates per token. Zero disables collection.
    top_logprobs: NotRequired[Annotated[int, Field(strict=True, ge=0)]]
    # Validation sampling defaults to training via YAML interpolation. Native SC
    # vLLM and SGLang pass overrides per request. Gym vLLM/TRT-LLM servers use
    # temperature and top_p to distinguish profiles, so top_k alone cannot differ.
    val_temperature: float
    val_top_p: float
    val_top_k: int | None
    model_name: NotRequired[str]  # Not Required b/c GRPO writes this
    stop_token_ids: list[int] | None
    stop_strings: list[str] | None
    bad_words: NotRequired[list[str] | None]
    ignore_eos: NotRequired[bool]
    colocated: NotRequired[ColocationConfig]
    port_range_low: NotRequired[int]
    port_range_high: NotRequired[int]
    use_async_rollouts: NotRequired[bool]
    # This isn't meant to be passed by the user, but is populated by nemo_rl.models.generation.__init__.configure_generation_config
    _pad_token_id: NotRequired[int]
    # Eagle draft weights arrive via refit when policy.draft.enabled=true.
    _draft_weights_from_refit: NotRequired[bool]
    # MTP draft weights arrive via refit if the trainer trains the MTP layer.
    _mtp_weights_from_refit: NotRequired[bool]
    # The trainer streams the drafter's full weight set (incl. embed/lm_head)
    # on refit (Automodel draft co-training); drafter module sharing must be
    # disabled and the draft manifest is validated exactly.
    _draft_full_refit: NotRequired[bool]
    # Internal debug-only measurement of exact Ray generation arguments.
    # Populated from grpo.debug_payload_metrics; not meant to be set by the user.
    _debug_payload_metrics: NotRequired[bool]

    # The layout, in the terms every backend shares. How a backend *implements*
    # disaggregation goes in that backend's own block.
    disaggregation: NotRequired[DisaggConfig]


def sampler_replay_enabled(config: GenerationConfig) -> bool:
    """Whether ``policy.generation.sampler_replay.enabled`` is set; absent means off.

    The block is a dict until MasterConfig validates it into a SamplerReplayConfig.
    """
    replay = config.get("sampler_replay")
    return replay is not None and SamplerReplayConfig.model_validate(replay).enabled


def should_use_async_rollouts(
    generation_config: GenerationConfig | None,
) -> bool:
    """Determine whether a generation backend uses asynchronous rollouts."""
    if generation_config is None:
        return False
    backend = generation_config.get("backend", "")

    if backend == "sglang":
        return bool(generation_config.get("use_async_rollouts", False))

    if backend == "vllm":
        return bool(generation_config.get("vllm_cfg", {}).get("async_engine", False))

    return backend in ("trtllm", "megatron")


@dataclass
class GenerationSamplingParams:
    """Sampling profile threaded explicitly through rollout entry points.

    Rollout callers construct one from the relevant ``GenerationConfig``
    fields (train or validation) so the sampling used for a rollout is
    visible at the call site instead of flowing through config side-channels.
    Named to distinguish it from ``TrainingSamplingParams`` (train-time logit
    filtering) and vLLM's own ``SamplingParams``.
    """

    temperature: float
    top_p: float
    top_k: int | None

    @classmethod
    def from_generation_config(
        cls, generation_config: "GenerationConfig"
    ) -> "GenerationSamplingParams":
        """Build the train-time sampling profile from a generation config."""
        return cls(
            temperature=generation_config["temperature"],
            top_p=generation_config["top_p"],
            top_k=generation_config["top_k"],
        )


class GenerationDatumSpec(TypedDict):
    """Specification for input data required by generation models.

    - input_ids: Tensor of token IDs representing the input sequences (right padded)
    - input_lengths: Tensor containing the actual length of each sequence (without padding)
    - stop_strings: Optional list of strings to stop generation (per sample)
    - max_new_tokens_for_sample: Optional per-sample cap on generated tokens (vLLM
      only); None keeps the configured max_new_tokens for that sample
    - sampling_params: Optional per-sample override for native vLLM async or SGLang generation
    - __extra__: Additional model-specific data fields

    Example of a batch with 4 entries with different sequence lengths:
    ```
    # Batch of 4 sequences with lengths [3, 5, 2, 4]

    input_ids (padded):
    [
      [101, 2054, 2003,    0,    0],  # Length 3
      [101, 2054, 2003, 2001, 1996],  # Length 5
      [101, 2054,    0,    0,    0],  # Length 2
      [101, 2054, 2003, 2001,    0],  # Length 4
    ]

    input_lengths:
    [3, 5, 2, 4]
    ```

    All functions receiving or returning GenerationDatumSpec should ensure
    right padding is maintained. Use verify_right_padding() to check.
    """

    input_ids: torch.Tensor
    input_lengths: torch.Tensor
    stop_strings: NotRequired[list[str]]
    max_new_tokens_for_sample: NotRequired[list[int | None]]
    sampling_params: NotRequired[list[GenerationSamplingParams]]
    __extra__: Any


class GenerationOutputSpec(TypedDict):
    """Specification for output data returned by generation models.

    - output_ids: Tensor of token IDs representing the generated sequences (right padded)
    - generation_lengths: Tensor containing the actual length of each generated sequence
    - unpadded_sequence_lengths: Tensor containing the actual length of each input + generated sequence (without padding)
    - logprobs: Tensor of log probabilities for each generated token (right padded with zeros)
    - truncated: Boolean tensor indicating if each sequence was truncated (hit max_tokens limit)
    - __extra__: Additional model-specific data fields

    Example of a batch with 2 sequences:
    ```
    # Sample batch with 2 examples
    # - Example 1: Input length 3, generated response length 4
    # - Example 2: Input length 5, generated response length 2

    output_ids (right-padded):
    [
      [101, 2054, 2003, 2023, 2003, 1037, 2200,    0],  # 7 valid tokens (3 input + 4 output)
      [101, 2054, 2003, 2001, 1996, 3014, 2005,    0],  # 7 valid tokens (5 input + 2 output)
    ]

    generation_lengths:
    [4, 2]  # Length of just the generated response part

    unpadded_sequence_lengths:
    [7, 7]  # Length of full valid sequence (input + generated response)

    logprobs (right-padded with zeros):
    [
      [0.0, 0.0, 0.0, -1.2, -0.8, -2.1, -1.5, 0.0],  # First 3 are 0 (input tokens), next 4 are actual logprobs
      [0.0, 0.0, 0.0, 0.0, 0.0, -0.9, -1.7, 0.0],     # First 5 are 0 (input tokens), next 2 are actual logprobs
    ]

    truncated:
    [False, True]  # Example 2 was truncated (hit max_tokens limit without EOS)
    ```

    All functions receiving or returning GenerationOutputSpec should ensure
    right padding is maintained. Use verify_right_padding() to check.
    """

    output_ids: torch.Tensor
    generation_lengths: torch.Tensor  # Length of just the generated response part
    unpadded_sequence_lengths: (
        torch.Tensor
    )  # Length of full valid sequence (input + generated response)
    logprobs: torch.Tensor
    routed_experts: NotRequired[torch.Tensor]
    r3_routed_experts_missing_routes: NotRequired[torch.Tensor]
    r3_routed_experts_expected_routes: NotRequired[torch.Tensor]
    r3_routed_experts_actual_routes: NotRequired[torch.Tensor]
    truncated: NotRequired[
        torch.Tensor
    ]  # Whether each sequence was truncated and hit max_tokens without stop token
    __extra__: Any


@dataclass(frozen=True)
class CollectiveSenderSpec:
    """Policy-side protocol and packing geometry for NCCL weight transfer."""

    nccl_peer: str = "nemo"
    buffer_size_bytes: int | None = None
    num_buffers: int | None = None
    use_legacy_packing: bool = False


def agreed_media_columns(
    reported: list["Optional[MediaColumnSpec]"],
) -> "Optional[MediaColumnSpec]":
    """The one media column spec the capture workers pinned, or ``None``.

    Each ``setup_token_capture`` fan-out target reports the spec it pinned its
    staging media column to (``None`` from text-only workers and ranks that
    host no capture). The reassembler mints empty media rows from this spec,
    so two workers disagreeing would publish two pixel dtypes or widths into
    one column; that is refused here, at setup, rather than found by
    TransferQueue mid-run.
    """
    specs = {spec for spec in reported if spec is not None}
    if len(specs) > 1:
        raise RuntimeError(
            "capture workers pinned different media column specs: "
            f"{sorted(map(str, specs))}"
        )
    return next(iter(specs), None)


def reject_unenforceable_refit_deadline(
    backend: str, refit_timeout_s: Optional[float]
) -> None:
    """Refuse a refit deadline the backend cannot actually apply.

    Accepting it and doing nothing would be worse than refusing. The deadline exists so
    that a generation rank dying mid-refit cannot hang the weight-sync collective
    forever; a user who sets it on a backend that ignores it gets exactly that hang,
    while believing they are protected. Only transports whose workers own an
    abortable collective can enforce it.

    ``None`` disables the deadline and passes through untouched.
    """
    if refit_timeout_s is not None:
        raise NotImplementedError(
            f"{backend} refit cannot enforce a refit deadline "
            f"(refit_timeout_s={refit_timeout_s}). Unset "
            "async_rl.generation_fleet_health.refit_timeout_s, or select a refit "
            "transport with worker-side watchdog support."
        )


class GenerationInterface(ABC):
    """Abstract base class defining the interface for RL policies."""

    @property
    @abstractmethod
    def GENERATOR_CAPABILITIES(self) -> tuple[str, ...]:
        """Optional GeneratorAPI capabilities (nemo_rl.components.api) this backend implements.

        Declare it as a class attribute, e.g. ``GENERATOR_CAPABILITIES = ("collective_weights",)``.
        It is abstract so that a backend that forgets it cannot be constructed, rather than
        being taken to support every capability.
        """

    @abstractmethod
    def init_collective(
        self, ip: str, port: int, world_size: int, *, train_world_size: int
    ) -> list[ray.ObjectRef]:
        """Initialize the collective communication."""
        pass

    @abstractmethod
    def generate(
        self, data: BatchedDataDict["GenerationDatumSpec"], greedy: bool
    ) -> BatchedDataDict["GenerationOutputSpec"]:
        pass

    @abstractmethod
    def prepare_for_generation(self, *args: Any, **kwargs: Any) -> bool:
        """Ready the engine for a generation phase (start or wake it).

        Idempotent wake: calling this on an already-running engine must be safe and cheap.
        """
        pass

    @abstractmethod
    def finish_generation(self, *args: Any, **kwargs: Any) -> bool:
        """Wind down after a generation phase.

        Callers may pass `release_gpu` (keyword-only, default True):
        True means the caller needs the GPUs for itself (a training step or a checkpoint save),
        so even a colocated engine must fully stand down;
        False means the phase is merely over, and a colocated engine must keep serving
        usable with no intervening prepare_for_generation.
        Only the colocated Megatron backend honors the flag today; other backends
        ignore it, as do engines on dedicated GPUs.
        """
        pass

    @abstractmethod
    def shutdown(self) -> bool:
        """Shut down generation resources; repeated calls must be safe."""
        pass

    def pause_generation(self, mode: str) -> None:
        """Pause in-flight generation on the backend."""
        raise NotImplementedError

    def continue_generation(self) -> None:
        """Resume previously paused generation on the backend."""
        raise NotImplementedError

    def restart_shard(self, shard_idx: int) -> Optional[str]:
        """Rebuild one data-parallel shard's workers and bring its engine back up.

        Declared here because ``EngineSupervisor`` calls it by name on whatever backend it
        was handed. Undeclared, a backend that does not implement it -- or one that loses
        the method to a merge, which has happened once already -- degrades to an
        ``AttributeError`` swallowed by the supervisor's ``except``, and the shard is
        recorded as a failed restart rather than as an unsupported one. Raising here says
        which it is.

        Blocking and slow -- it reloads the model -- so callers run it off the control
        loop.

        Returns:
            The replacement's OpenAI base URL, or None for an engine that exposes no HTTP
            server. The URL is expected to differ from the old one: the new engine binds
            its own port, so callers must publish it rather than assume the fleet's URL
            list is still accurate.
        """
        raise NotImplementedError

    def shard_liveness_ref(self, shard_idx: int) -> ray.ObjectRef:
        """Liveness of the worker leading one data-parallel shard.

        Which Ray worker leads shard N depends on how shards are laid out across workers,
        which is the backend's business. Asking for it by shard index keeps that here
        rather than in the control loop, where the same arithmetic had a second copy that
        also assumed every backend has a ``worker_group``.
        """
        raise NotImplementedError

    def log_shard_gpu_state(
        self, shard_idx: int, *, label: str, timeout_s: float = 30.0
    ) -> None:
        """Print the state of the GPU one shard holds, from that shard's own node.

        A no-op by default rather than ``NotImplementedError``, unlike ``restart_shard``
        above: this is a diagnostic taken on the restart path, and a backend that cannot
        provide it should cost the caller nothing. Failing a restart over a missing log
        line would be worse than the missing log line.
        """

    @property
    def requires_kv_scale_sync(self) -> bool:
        """Whether the generation backend requires KV cache scales synchronization."""
        return False

    def prepare_refit_info(
        self, state_dict_info: Optional[dict[str, Any]]
    ) -> Optional[list[str]]:
        """Prepare the info for refit.

        Returns:
            Optionally, the parameter names the backend wants pre-quantized on
            the trainer before streaming (e.g. vllm_cfg.refit_prequantize);
            None when no trainer-side pre-quantization is requested. The vLLM
            implementation also installs its FP8 configuration on the workers.
        """
        raise NotImplementedError

    def update_weights_via_ipc_zmq(self) -> list[ray.ObjectRef]:
        """Update the model weights from the given IPC handles."""
        raise NotImplementedError

    def update_weights_from_collective(
        self, refit_timeout_s: Optional[float] = None
    ) -> list[ray.ObjectRef]:
        """Update the model weights from collective communication.

        ``refit_timeout_s`` bounds the receive side of the refit. It is part of the
        signature for every backend, not just the ones that can act on it, because the
        synchronizer calls this polymorphically -- a backend that omits the parameter
        does not fail at import or type-check time, it fails at the Ray boundary during
        the first refit. Backends that cannot enforce it should say so via
        ``reject_unenforceable_refit_deadline`` rather than accept it silently.
        """
        raise NotImplementedError

    def get_collective_sender_spec(self) -> CollectiveSenderSpec:
        """Return policy-side NCCL protocol and packed-buffer requirements."""
        return CollectiveSenderSpec()

    def get_inference_world_size(self) -> int | None:
        """Return a backend-specific collective world size when required."""
        return None

    def prepare_nccl_reshard_refit_info(self, refit_infos: list[dict]) -> None:
        """Prepare per-layer param metadata for nccl_reshard-based refit.

        ``refit_infos`` holds one plan per destination layout, in the order of
        the ``layout_index`` the bulk communicators were built with. vLLM and
        Megatron generation have a single layout; disaggregated TRT-LLM has one
        per engine role.
        """
        raise NotImplementedError

    def nccl_reshard_refit(
        self, refit_timeout_s: Optional[float] = None
    ) -> list[ray.ObjectRef]:
        """Receive weights from training workers via nccl_reshard.

        Takes the deadline for the same reason its sibling above does, and the reason is
        worth repeating because this is the hook that was missed: the synchronizer calls
        both polymorphically, so a backend whose signature omits the parameter does not
        fail at import or type-check time -- it fails at the Ray boundary during the first
        refit, a long way from the signature that caused it.

        Args:
            refit_timeout_s: Deadline for this collective, after which the worker aborts
                its own communicator. None leaves the refit path unchanged.
        """
        raise NotImplementedError

    def attach_fleet_health(self, monitor: Any, selector: Any) -> None:
        """Route this backend's shard selection through fleet health.

        Declared here rather than discovered with ``hasattr`` at the call site, so an
        unsupported backend says so itself and the capability is greppable from the
        interface. Same shape as the refit hooks above.

        Args:
            monitor: ``GenerationFleetHealth`` owning shard eligibility, which the
                backend also reports observed failures and successes to.
            selector: ``HealthyShardSelector`` picking among the serving shards.
        """
        raise NotImplementedError(
            "async_rl.generation_fleet_health.enabled=true is not supported for the "
            f"{type(self).__name__} generation backend"
        )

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
        """Install token capture in the serving workers (``token_capture.enabled``).

        Declared here for the same reason as :meth:`attach_fleet_health`: the
        single-controller setup calls this on whichever backend is configured, so an
        unsupported backend says so itself instead of failing with AttributeError.

        Args:
            dp_cfg: Data-plane config the workers use to build their in-worker client.
            staging_partition: Data-plane partition that captured rows are staged in.
            top_logprobs: Number of sampler candidates to stage per generated token;
                zero disables collection. Unsupported backends reject a positive count.
            capture_media: Whether the staging partition carries media columns and
                the workers must stage the media the engine consumed beside each
                call's tokens.
            media_family: With ``capture_media``, the family the driver picked from
                the run's processor (``captured_media.media_capture_family``); the
                workers check that their engine built the matching processor.
                ``None`` for text-only capture.
            generation_prefix_cuts_enabled: Allow checkpoint-time cuts of active
                model calls for prefix recovery.
            generation_cut_control_token: Bearer token used by Gym's checkpoint
                coordinator to authorize generation-cut requests.
            generation_cut_control_timeout_s: Bound on one generation-cut
                request; calls not cut by then are acknowledged as failures.
            prefix_write_max_rows: Maximum rows per TQ write at a checkpoint cut.
            prefix_write_max_tokens: Maximum tokens per TQ write at a checkpoint
                cut; a single larger row is written alone.
            prefix_writers: Writer actors per engine, or per HTTP frontend on
                native vLLM, that build and write a cut's rows in parallel, on
                a TransferQueue data plane.
            prefix_read_max_rows: Maximum rows per TQ read at restore; 1 reads
                each restore on its own.
            invalidate_rewritten_history: Whether workers fail the capture of a
                call whose assistant history matches no captured call, masking
                its rollout (``token_capture.forest.invalidate_rewritten_history``).

        Returns:
            With ``capture_media``, the pixel dtype and patch size the workers
            pinned the staging media column to (every worker reports the same
            spec); the reassembler publishes empty media rows in that geometry
            for groups without media. ``None`` for text-only capture.
        """
        raise NotImplementedError(
            f"token_capture.enabled is not supported for {type(self).__name__}"
        )

    def set_rollout_weight_version(self, version: int) -> None:
        """Rotate the weight version workers stamp on captured model calls.

        Args:
            version: Trainer weight version now being served, applied to all
                subsequent captured requests.
        """
        raise NotImplementedError(
            f"token_capture.enabled is not supported for {type(self).__name__}"
        )

    def captured_call_progress(
        self, *, timeout_s: Optional[float] = None
    ) -> list[dict[str, Any]]:
        """Report how far each running captured call got, while paused for a refit.

        Returns one ``{"weight_version": v, "calls": [[model_call_id,
        generated_tokens], ...]}`` per serving engine: the tokens each call
        generated on version ``v`` before the refit replaces it. Backends that
        cannot report this return nothing, and their calls count every token
        under the version they began on.

        Args:
            timeout_s: How long to wait for the engines; ``None`` waits forever.
        """
        return []

    def invalidate_kv_cache(self) -> bool:
        """Confirm stale KV state cannot be reused after a weight update.

        Backends may implement this by invalidating active-request KV state directly or
        by performing equivalent engine-side handling atomically with refit. Clearing
        only unreferenced prefix-cache entries is insufficient while requests are active.

        Returns:
            True only when the backend guarantees the recompute contract; False when it
            is unsupported or could not be completed.
        """
        return False

    def pause_generation_for_refit(
        self, *, clear_cache: bool, timeout_s: Optional[float] = None
    ) -> bool:
        """Arrange a safe generation pause around the upcoming weight refit.

        Backends with native in-flight refit support override this hook. The default
        implementation warns once per backend type and lets the refit continue with
        the backend's existing in-flight behavior. Native pause implementations
        freeze requests until :meth:`resume_generation_after_refit`. A backend
        may instead acknowledge a lifecycle owned by its weight synchronizer,
        which must pause and handle the requested cache clearing before transfer
        and resume before returning. Such backends document their request handling
        and timeout semantics; for example, SGLang may retract or abort requests.

        Args:
            clear_cache: Also clear the engine's reusable caches at pause time so
                preserved requests recompute their KV after the weight update.
            timeout_s: Maximum time to wait for engines to pause; None waits indefinitely.

        Returns:
            True if every engine paused or the weight synchronizer guarantees the
            lifecycle above; False when neither is supported. Pause failures raise
            from this hook or the synchronizer that owns the pause.
        """
        _warn_unsupported_in_flight_refit_pause_once(type(self).__name__)
        return False

    def resume_generation_after_refit(
        self, *, timeout_s: Optional[float] = None
    ) -> bool:
        """Resume generation paused by :meth:`pause_generation_for_refit`.

        The default implementation shares the once-per-backend warning emitted by
        :meth:`pause_generation_for_refit` and lets the refit continue for backends
        without native pause/resume support.

        Args:
            timeout_s: Maximum time to wait for engines to resume; None waits indefinitely.

        Returns:
            True if every surviving engine resumed, including when the weight
            synchronizer already performed the resume; False when neither path is
            supported. With fleet health, confirmed dead engines may be excluded
            if enough survivors remain. Other resume failures raise.
        """
        _warn_unsupported_in_flight_refit_pause_once(type(self).__name__)
        return False

    def flush_obsolete_generation_cut_rows(
        self, epoch: int, *, timeout_s: Optional[float] = None
    ) -> bool:
        """Delete chunk rows of calls that ended before snapshot ``epoch``.

        Returns once every worker's delete is done, so none overlaps the
        snapshot's TQ save. A worker ignores an epoch no newer than one it
        already flushed.
        """
        raise NotImplementedError(
            "generation-prefix checkpointing is not supported for "
            f"{type(self).__name__}"
        )

    def get_generation_prefix_counts(self) -> dict[str, int]:
        """Sum over workers of generation-prefix restore and cut counts.

        Returns:
            Counts since the workers started: ``restored_calls`` and their
            ``restored_prefix_tokens``, and the progress-read counts named by
            ``PrefixRecovery.counts``.
        """
        raise NotImplementedError(
            "generation-prefix checkpointing is not supported for "
            f"{type(self).__name__}"
        )

    def blocks_training(self) -> bool:
        """Whether this engine must stand down before a training step.

        True when generation shares GPUs with training (colocated): the
        training loop then pauses collection and winds the engine down
        before training. Engines on dedicated GPUs never block training.
        """
        return False

    def wake_carries_weight_updates(self) -> bool:
        """Whether prepare_for_generation alone serves the latest weights.

        True when waking the engine suffices for it to serve weights updated while it slept
        (colocated Megatron: the wake reshards, or the engine shares the training tensors outright).
        The async loop may then defer a wake past a checkpoint save and advance
        the collector's weight version with no explicit transfer.
        Backends whose wake does not reload weights must return False so the loop refits instead.
        """
        return False

    def clear_logger_metrics(self) -> None:
        """Clear logger metrics for performance reporting.

        This is an optional method that backends can implement to clear
        telemetry metrics. Default implementation does nothing.
        """
        pass

    def get_logger_metrics(self) -> dict[str, Any]:
        """Get logger metrics for performance reporting.

        This is an optional method that backends can implement to collect
        telemetry metrics. Default implementation returns empty dict.

        Returns:
            Dictionary of metrics. Format may vary by backend.
        """
        return {}

    def snapshot_step_metrics(self) -> None:
        """Begin a per-training-step generation metric window.

        Backends without per-step generation metrics may use this default no-op.
        """

    def get_step_metrics(self, *, keep_snapshot: bool = False) -> dict[str, float]:
        """Finish the current metric window and return generation metrics.

        Args:
            keep_snapshot: Use this window's end as the next window's baseline.

        Returns:
            Metrics accumulated since the current baseline. Backends without
            per-step generation metrics return an empty dictionary.
        """
        return {}

    def drain_latest_logger_metrics(self) -> dict[str, Any]:
        """Consume a bounded latest-value snapshot for frequent telemetry polls.

        Implementations may clear or compact their accumulated metric histories.
        Callers must not assume that a later ``get_logger_metrics`` includes values
        observed before this drain. Backends supporting raw rollout throughput
        should return cumulative sampled-token counters under ``generation_tokens``
        as ``data_parallel_worker_id -> list[counter]``. The controller computes
        per-worker deltas before summing them, so counter resets are detectable.
        """
        return self.get_logger_metrics()
