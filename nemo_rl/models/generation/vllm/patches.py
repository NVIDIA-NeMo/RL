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
import functools
import importlib.metadata
import json
import os
import time
import weakref
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, cast

from packaging.version import Version

if TYPE_CHECKING:
    import torch
    from vllm.config import ModelConfig

# Keep this module free of NeMo RL imports, including lazy ones inside
# functions: tools/external_gym_vllm/serve_vllm_on_ray.py loads it by path and
# calls _apply_vllm_patches in serving containers that do not install NeMo RL.

# PackedCaptureLogprobs replaces private OutputProcessor/LogprobsProcessor state
# that was checked on this vLLM release.
_PACKED_CAPTURE_VLLM_RELEASE = (0, 33)


class PackedCaptureLogprobs:
    """Install packed histories for captured FINAL_ONLY requests, with or without top-k."""

    def __init__(
        self,
        processor: Any,
        is_captured: Callable[[], bool],
        *,
        history_factory: Callable[..., Any],
    ) -> None:
        installed = importlib.metadata.version("vllm")
        if Version(installed).release[:2] != _PACKED_CAPTURE_VLLM_RELEASE:
            expected = ".".join(map(str, _PACKED_CAPTURE_VLLM_RELEASE))
            raise RuntimeError(
                "packed_capture_logprobs replaces vLLM's private request state, "
                f"checked on vLLM {expected}.x; vLLM {installed} is installed. "
                "Re-check nemo_rl.models.generation.vllm.patches.PackedCaptureLogprobs."
            )
        # vLLM is optional outside the generation worker's environment.
        from vllm.logprobs import FlatLogprobs, Logprob
        from vllm.sampling_params import RequestOutputKind

        self._processor = processor
        self._original = processor.add_request
        self._closed = False

        @functools.wraps(self._original)
        def add_request(request: Any, *args: Any, **kwargs: Any) -> Any:
            result = self._original(request, *args, **kwargs)
            if not is_captured():
                return result
            state = processor.request_states[request.request_id]
            lp = state.logprobs_processor
            if (
                lp is None
                or not isinstance(lp.logprobs, FlatLogprobs)
                # -1 asks for every vocabulary entry; packing keeps fixed-width rows.
                or lp.num_logprobs < 0
                or lp.num_prompt_logprobs is not None
                or state.output_kind != RequestOutputKind.FINAL_ONLY
            ):
                return result
            if len(lp.logprobs):
                raise RuntimeError("Install packed capture before the first token")
            width = lp.num_logprobs + 1
            history = history_factory(Logprob, width=width)
            lp.logprobs = history
            reference = weakref.ref(lp)

            def update(lists: Any) -> None:
                current = reference()
                if current is None:
                    raise RuntimeError("Captured logprob processor was released")
                token_ids, values, ranks, _ = lists
                before = len(history)
                # vLLM pads every row to the step's widest top-k; native vLLM keeps
                # the sampled token and this request's own top-k, the first columns.
                history.append_arrays(token_ids[:, :width], values[:, :width], ranks)
                current.cumulative_logprob = history.cumulative_after(
                    current.cumulative_logprob, start=before
                )

            lp._update_sample_logprobs = update
            return result

        self._wrapper = add_request
        processor.add_request = add_request

    def close(self) -> None:
        if not self._closed and self._processor.add_request is self._wrapper:
            self._processor.add_request = self._original
        self._closed = True


def load_draft_weights_with_stable_kv_buffers(
    draft_model: Any,
    weights: list[tuple[str, "torch.Tensor"]],
    *,
    vllm_version: str,
) -> None:
    """Refresh the draft while retaining the KV buffer addresses CUDA graphs use."""
    import torch

    if vllm_version != "0.33.0":
        raise RuntimeError(
            f"DSpark/DFlash draft refit requires vLLM 0.33.0 for stable context KV "
            f"buffers, but found {vllm_version}. Install the pinned vLLM or "
            "revalidate the context KV buffer layout before updating the patch."
        )
    backbone = getattr(draft_model, "model", None)
    # The Qwen3 DSpark and DFlash loaders rebuild these private context KV tensors.
    buffer_names = ("_fused_kv_weight", "_fused_kv_bias", "_k_norm_weights")
    buffers = {name: getattr(backbone, name, None) for name in buffer_names}
    draft_model.load_weights(weights=weights)
    for name, captured in buffers.items():
        if captured is None:
            continue
        updated = getattr(backbone, name)
        if updated is captured:
            continue
        if updated is None or updated.shape != captured.shape:
            raise RuntimeError(f"Draft refit changed the layout of {name}.")
        with torch.inference_mode():
            captured.copy_(updated)
        setattr(backbone, name, captured)


def _forward_env_vars_to_ray_workers(extra_env_vars: list[str] | None) -> None:
    """Forward extra env vars to vLLM's Ray workers.

    Uses vLLM's additive VLLM_RAY_EXTRA_ENV_VARS_TO_COPY hook. NCCL_*, HF_*, and
    HUGGING_FACE_* vars are already copied by vLLM's default prefix list (this
    includes the NCCL_CUMEM_ENABLE/NCCL_NVLS_ENABLE workaround from
    https://github.com/NVIDIA-NeMo/RL/pull/898).

    The workers' interpreter needs no patch: RayExecutorV2 creates them with a
    ``runtime_env`` that omits ``py_executable``, so they inherit the value the
    parent NeMo-RL actor set.
    """
    env_vars_to_copy = ["RAY_ENABLE_UV_RUN_RUNTIME_ENV", *(extra_env_vars or [])]
    existing = os.environ.get("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", "")
    merged = {
        var.strip() for var in (*existing.split(","), *env_vars_to_copy) if var.strip()
    }
    os.environ["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] = ",".join(sorted(merged))


_RADIO_INDEX_FILE = "model.safetensors.index.json"


def _immutable_revision(model_config: "ModelConfig") -> str | None:
    revision = (
        getattr(model_config.hf_config, "_commit_hash", None) or model_config.revision
    )
    if (
        isinstance(revision, str)
        and len(revision) == 40
        and all(char in "0123456789abcdefABCDEF" for char in revision)
    ):
        return revision
    return None


def _is_identity_radio(radio_config: Any) -> bool:
    # vLLM builds its own RadioConfig and sets ls1/ls2 to initializer_factor.
    return (
        getattr(radio_config, "model_type", None) == "radio"
        and getattr(radio_config, "initializer_factor", None) == 1.0
    )


def uses_identity_radio(model: "torch.nn.Module") -> bool:
    """Whether the model's vision encoder is a vLLM RADIO with identity LayerScales."""
    unwrap = getattr(model, "unwrap", None)
    if callable(unwrap):
        model = cast("torch.nn.Module", unwrap())
    radio = getattr(model, "vision_model", None)
    return _is_identity_radio(getattr(radio, "config", None))


def prefetch_radio_checkpoint_index(model_config: "ModelConfig") -> None:
    """Cache the RADIO checkpoint index on this worker before the first refit.

    Dummy-loaded generation workers never download checkpoint files, so the
    LayerScale identity check could otherwise miss the index at refit time.
    """
    if Path(model_config.model).is_dir():
        return
    revision = _immutable_revision(model_config)
    if revision is None:
        return
    import httpx
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(model_config.model, _RADIO_INDEX_FILE, revision=revision)
    # Hub, offline and cache errors are OSErrors; proxy and exhausted-retry
    # transport errors escape as httpx errors.
    except (OSError, httpx.HTTPError) as error:
        import logging

        logging.getLogger(__name__).warning(
            "Could not cache %s for %s@%s; RADIO refits that omit LayerScales "
            "will fail: %s",
            _RADIO_INDEX_FILE,
            model_config.model,
            revision,
            error,
        )


def _radio_has_identity_checkpoint(
    radio_config: Any, model_config: "ModelConfig"
) -> bool:
    """Verify the original checkpoint's optional, absent identity LayerScales."""
    if not _is_identity_radio(radio_config):
        return False

    source = Path(model_config.model)
    index = source / _RADIO_INDEX_FILE
    if source.is_dir():
        if not index.is_file():
            return False
    else:
        revision = _immutable_revision(model_config)
        if revision is None:
            return False
        # Read only the cached immutable revision; prepare_refit_info prefetches it.
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            model_config.model, _RADIO_INDEX_FILE, revision=revision
        )
        if not isinstance(cached, str):
            return False
        index = Path(cached)
    with index.open() as handle:
        keys = json.load(handle)["weight_map"]
    vision_keys = [key for key in keys if key.startswith("vision_model.")]
    return bool(vision_keys) and not any(
        part in ("ls1", "ls2", "layer_scale1", "layer_scale2", "lambda1")
        for key in vision_keys
        for part in key.split(".")
    )


def finalize_radio_layerscale_loading(
    model: "torch.nn.Module", model_config: "ModelConfig"
) -> None:
    """Complete RADIO scales once all explicit refit weights have been loaded."""
    unwrap = getattr(model, "unwrap", None)
    if callable(unwrap):
        model = cast("torch.nn.Module", unwrap())
    radio = getattr(model, "vision_model", None)
    initialized = getattr(radio, "_nemo_rl_loaded_layerscale", None)
    if initialized is None:
        return

    # Read native metadata only while a real layerwise refit is active.
    import torch
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

    updates = []
    for prefix, layer in radio.named_modules():
        names = {name for name in ("ls1", "ls2") if name in layer._parameters}
        if not names:
            continue
        info = get_layerwise_info(layer)
        if info.kernel_tensors is None:
            continue
        pending = {name for name, _ in info.loaded_weights}
        for name in names - pending:
            full_name = f"{prefix}.{name}"
            if full_name not in initialized:
                updates.append((full_name, layer, name, None))
            elif pending:
                # A partially updated parent must retain its omitted partner.
                updates.append((full_name, layer, name, info.kernel_tensors[0][name]))

    if any(weight is None for _, _, _, weight in updates):
        if not _radio_has_identity_checkpoint(
            getattr(radio, "config", None), model_config
        ):
            raise ValueError(
                "RADIO refit omitted uninitialized LayerScale weights without a "
                "verified identity-only checkpoint; export the explicit policy scales"
            )
    for full_name, layer, name, weight in updates:
        param = getattr(layer, name)
        if weight is None:
            info = get_layerwise_info(layer)
            weight = torch.ones_like(info.kernel_tensors[0][name])
        param.weight_loader(param, weight)
        initialized.add(full_name)


@contextmanager
def radio_layerscale_full_reload(
    model: "torch.nn.Module", model_config: "ModelConfig"
) -> Iterator[None]:
    """Finish buffered RADIO vision loading before the runner finalizes reload."""
    radio = getattr(model, "vision_model", None)
    if getattr(getattr(radio, "config", None), "model_type", None) != "radio":
        yield
        return
    # vLLM models add load_weights beyond nn.Module's declared interface.
    reloadable = cast(Any, model)
    original = reloadable.load_weights
    had_override = "load_weights" in vars(model)

    def load_weights(
        weights: Iterable[tuple[str, "torch.Tensor"]],
    ) -> set[str] | None:
        result = original(weights)
        finalize_radio_layerscale_loading(model, model_config)
        return result

    reloadable.load_weights = load_weights
    try:
        yield
    finally:
        if had_override:
            reloadable.load_weights = original
        else:
            del reloadable.load_weights


@contextmanager
def modelopt_moe_amax_aliases(model: "torch.nn.Module") -> Iterator[None]:
    """Temporarily expose nested ModelOpt MoE amax buffers to vLLM's loader.

    Verified against vLLM 0.26.0: ``RoutedExperts.load_weights`` maps expert
    amax keys to names such as ``w13_input_quantizer._amax``, then resolves
    them with one ``getattr``. This refit path sends ModelOpt buffers through
    that loader, which offers no hook for resolving nested target names.

    Nemotron-H reached this loader after vLLM removed the inner
    ``NemotronHModel.load_weights`` in 0.26.0. Its old flat parameter lookup
    accepted dotted keys exposed by our buffer-to-parameter adapter:
    https://github.com/vllm-project/vllm/commit/c233d90aa826df072872df47b201450059be8e71

    Aliases reference the original tensors without registering additional
    buffers or state-dict entries. Existing attributes belong to the caller
    or an outer context and are preserved. Only aliases created here are
    removed, including when setup or weight loading raises.

    Args:
        model: ModelOpt model whose MoE quantizer buffers will be refitted.
    """
    aliased: list[tuple["torch.nn.Module", str]] = []
    try:
        for module in model.modules():
            for child_name, child in module.named_children():
                if not child_name.startswith(("w13_", "w2_")):
                    continue
                if not child_name.endswith("_quantizer"):
                    continue
                for buf_name, buf in child.named_buffers(recurse=False):
                    if not buf_name.endswith("_amax"):
                        continue
                    alias = f"{child_name}.{buf_name}"
                    if hasattr(module, alias):
                        continue
                    setattr(module, alias, buf)
                    aliased.append((module, alias))
        yield
    finally:
        for module, alias in reversed(aliased):
            delattr(module, alias)


def install_output_loop_yield(llm: Any, *, reader_budget_s: float) -> None:
    """Make ``llm``'s output loops yield to other tasks on the event loop.

    AsyncLLM runs two loops on the generation actor's event loop: the socket
    reader (``AsyncMPClient``) that receives EngineCore outputs, and
    ``output_handler`` (``AsyncLLM``) that does the per-token work. Under a
    generation backlog each finds its next message already waiting, and awaiting
    a done future does not yield, so either can hold the loop for minutes and
    starve refit and other Ray calls to the actor.

    ``output_handler`` now yields once per engine step, and the reader once it
    has run for ``reader_budget_s`` without waiting. Yielding the reader on every
    message instead starves it against ``output_handler`` and moves the backlog
    into the socket. This bounds how long control calls wait behind generation;
    it does not make the per-token work cheaper.

    Args:
        llm: The ``vllm.v1.engine.async_llm.AsyncLLM`` whose output loops to patch.
        reader_budget_s: How long the socket reader may run without yielding.

    Raises:
        ValueError: If ``reader_budget_s`` is not positive.
        RuntimeError: If the installed vLLM does not have the internals this patches.
    """
    if reader_budget_s <= 0:
        raise ValueError(f"reader_budget_s must be positive, got {reader_budget_s}")
    try:
        from vllm.v1.engine.core_client import AsyncMPClient

        original_get = AsyncMPClient.get_output_async
        socket = llm.engine_core.resources.output_socket
        original_recv = socket.recv_multipart
    except (ImportError, AttributeError) as e:
        raise RuntimeError(
            "output-loop yielding is enabled (vllm_cfg.output_loop_yield_budget_ms) but "
            "the installed vLLM does not have the AsyncMPClient output-loop internals it "
            "patches; disable it or update install_output_loop_yield in "
            "nemo_rl/models/generation/vllm/patches.py for this vLLM version"
        ) from e

    # output_handler: yield once per engine step. Patched on the class once per process.
    if not getattr(AsyncMPClient, "_nrl_output_loop_yield", False):

        async def get_output_async(self):
            outputs = await original_get(self)
            await asyncio.sleep(0)
            return outputs

        AsyncMPClient.get_output_async = get_output_async
        AsyncMPClient._nrl_output_loop_yield = True

    # Reader: yield after reader_budget_s of work; patch this socket instance only.
    state = {"since": time.monotonic()}

    async def recv_multipart(*args, **kwargs):
        # A done future means a message was waiting; awaiting it does not yield.
        future = original_recv(*args, **kwargs)
        if not future.done():
            # This receive waits, so the loop gets its turn; restart the budget.
            frames = await future
            state["since"] = time.monotonic()
            return frames
        frames = await future
        if time.monotonic() - state["since"] >= reader_budget_s:
            await asyncio.sleep(0)
            state["since"] = time.monotonic()
        return frames

    socket.recv_multipart = recv_multipart


def _apply_vllm_patches(*, extra_env_vars: list[str] | None = None) -> None:
    """Prepare this process for a vLLM engine: forward env vars to its Ray workers.

    NeMo RL's changes to vLLM's code are applied by its vLLM plugin
    (workspaces/nemo_rl_vllm_plugin), which vLLM loads in every process it starts.
    """
    _forward_env_vars_to_ray_workers(extra_env_vars)
