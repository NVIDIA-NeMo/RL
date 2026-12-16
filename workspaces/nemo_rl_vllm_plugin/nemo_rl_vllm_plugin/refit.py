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

"""Refit helpers NeMo RL's generation workers call while loading new weights into vLLM.

Not applied by ``register()``: only NeMo RL's refit path needs them. They read vLLM's
model objects, and import vLLM, torch and vLLM's own dependencies (huggingface_hub,
httpx) inside functions.
"""

import json
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from nemo_rl_vllm_plugin.versions import Change, implementation

if TYPE_CHECKING:
    import torch
    from vllm.config import ModelConfig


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


def load_draft_weights_with_stable_kv_buffers(
    draft_model: Any, weights: list[tuple[str, "torch.Tensor"]]
) -> None:
    """Load a DSpark or DFlash draft's new weights, keeping its context KV buffers.

    vLLM's Qwen3 DSpark and DFlash loaders rebuild private context KV tensors on every
    load, but the CUDA graphs captured at startup keep reading the old tensors. So the
    rebuilt values are copied into the captured tensors, which stay in place.

    Raises:
        UnsupportedVllmError: The change has no range for the installed vLLM. The
            buffer layout was checked on vLLM 0.33.0 only.
        RuntimeError: The load changed a buffer's shape.
    """
    load = implementation(DRAFT_STABLE_KV_BUFFERS)
    if load is None:
        draft_model.load_weights(weights=weights)
    else:
        load(draft_model, weights)


def _load_draft_weights_with_stable_kv_buffers_v0_33_0(
    draft_model: Any, weights: list[tuple[str, "torch.Tensor"]]
) -> None:
    import torch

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


DRAFT_STABLE_KV_BUFFERS = Change(
    "DSpark/DFlash draft refit keeps its context KV buffers",
    # Only 0.33.0: check the buffer layout again before widening the range.
    by_vllm={"==0.33.0": _load_draft_weights_with_stable_kv_buffers_v0_33_0},
    at_startup=False,
)
CHANGES = (DRAFT_STABLE_KV_BUFFERS,)
