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

"""Fixes to vLLM model code NeMo RL trains: Eagle3, RADIO, Nemotron VL and GLM.

Each fix is always applied; it changes only the model it names.
"""

from typing import Any

from nemo_rl_vllm_plugin.patching import on_import, rewrite, wrap
from nemo_rl_vllm_plugin.versions import Change


def _wrap_eagle3_init(original: Any) -> Any:
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self.has_own_lm_head = self.config.draft_vocab_size != self.config.vocab_size

    return init


def keep_eagle3_draft_lm_head() -> None:
    """Keep a truncated Eagle3 draft's own lm_head.

    vLLM swaps the target model's lm_head into an Eagle3 draft unless the draft sets
    ``has_own_lm_head``. A draft with a smaller vocab must keep its own.
    """
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM

    wrap(Eagle3LlamaForCausalLM, "__init__", _wrap_eagle3_init)


# RadioModel.load_weights: load explicit LayerScale weights and fill the rest.
RADIO_LAYERSCALE_EDITS = (
    # Stop discarding explicit LayerScale weights from legacy radio_model.* checkpoints.
    (
        """                    # Skip layer-scale entries that vLLM doesn't use
                    if suffix in {"ls1", "ls2"} or suffix.startswith(("ls1.", "ls2.")):
                        continue
""",
        "",
    ),
    # Give every LayerScale parameter the checkpoint did not supply the configured
    # identity factor instead of dummy-init noise. Refit calls load_weights once per
    # batch, so names any earlier batch loaded are remembered and never re-filled.
    (
        """                loaded_params.add(vllm_key)

        return loaded_params
""",
        """                loaded_params.add(vllm_key)

        initializer_factor = getattr(self.config, "initializer_factor", 1.0)
        ever_loaded_ls = getattr(self, "_nemo_rl_loaded_layerscale", set())
        ever_loaded_ls.update(n for n in loaded_params if n.endswith((".ls1", ".ls2")))
        self._nemo_rl_loaded_layerscale = ever_loaded_ls
        for ls_name, ls_param in params_dict.items():
            if (
                ls_name.endswith((".ls1", ".ls2"))
                and ls_name not in ever_loaded_ls
                and not ls_param.is_meta
            ):
                # Native reload defers defaults until the complete refit ends.
                weight_loader = getattr(ls_param, "weight_loader", default_weight_loader)
                weight_loader(ls_param, torch.full_like(ls_param, initializer_factor))
                ever_loaded_ls.add(ls_name)
                loaded_params.add(ls_name)

        return loaded_params
""",
    ),
)


def fill_radio_layerscale() -> None:
    """Load explicit RADIO LayerScale weights and initialize folded ones.

    ``RadioVisionEncoderLayer`` scales each residual branch by ``ls1``/``ls2``, but
    ``RadioModel.load_weights`` discards those entries for legacy ``radio_model.*``
    checkpoints, and folded checkpoints ship no LayerScale tensors. NeMo RL loads
    with ``load_format=dummy`` because weights arrive by refit, so anything the loader
    does not fill keeps its random initialization and the vision tower multiplies every
    residual branch by noise: unchanged step time, a collapsed reward.
    Remove once vLLM includes https://github.com/vllm-project/vllm/pull/58468 (loads
    ``ls1``/``ls2``) and the fill drafted in https://github.com/terrykong/vllm/pull/1.
    """
    from vllm.model_executor.models.radio import RadioModel

    rewrite(RadioModel, "load_weights", RADIO_LAYERSCALE_EDITS)


# vLLM 0.35's RadioModel.load_weights loads explicit LayerScale weights itself, legacy
# ls1/ls2 names included (its name mapper routes them to layer_scale{1,2}.lambda1). Fill
# only the ones the checkpoint did not supply, with config.layerscale_value.
RADIO_LAYERSCALE_EDITS_V0_35 = (
    (
        """        return loaded
""",
        """        layerscale_value = getattr(self.config, "layerscale_value", 1.0)
        ever_loaded_ls = getattr(self, "_nemo_rl_loaded_layerscale", set())
        ever_loaded_ls.update(n for n in loaded if n.endswith(".lambda1"))
        self._nemo_rl_loaded_layerscale = ever_loaded_ls
        for ls_name, ls_param in self.named_parameters():
            if (
                ls_name.endswith(".lambda1")
                and ls_name not in ever_loaded_ls
                and not ls_param.is_meta
            ):
                from vllm.model_executor.model_loader.weight_utils import (
                    default_weight_loader,
                )

                # Native reload defers defaults until the complete refit ends.
                weight_loader = getattr(ls_param, "weight_loader", default_weight_loader)
                weight_loader(ls_param, torch.full_like(ls_param, layerscale_value))
                ever_loaded_ls.add(ls_name)
                loaded.add(ls_name)
        return loaded
""",
    ),
)


def fill_radio_layerscale_v0_35() -> None:
    """Give RADIO LayerScale weights the checkpoint did not supply their identity value.

    vLLM 0.35 loads explicit LayerScale weights, but folded checkpoints ship none, so
    with ``load_format=dummy`` they keep their random initialization (see
    ``fill_radio_layerscale``). Remove once vLLM includes the fill drafted in
    https://github.com/terrykong/vllm/pull/1.
    """
    from vllm.model_executor.models.radio import RadioModel

    rewrite(RadioModel, "load_weights", RADIO_LAYERSCALE_EDITS_V0_35)


# Map transformers-native RADIO names (and Automodel r0.6.0's legacy-prefixed form) onto
# vLLM's keys, and write q/k/v as shards of the fused QKVParallelLinear.
RADIO_NATIVE_NAME_EDITS = (
    (
        """    def load_weights(self, weights) -> set[str]:
        loaded_params: set[str] = set()
        params_dict = dict(self.named_parameters())
""",
        """    def load_weights(self, weights) -> set[str]:
        loaded_params: set[str] = set()
        params_dict = dict(self.named_parameters())

        def native_to_vllm(sub: str) -> tuple[str, str | None] | None:
            # transformers-native RadioModel names -> vLLM keys (+ qkv shard).
            # Returns None for names the legacy code path below handles.
            for source, target in (
                ("embeddings.patch_projection.", "model.patch_generator.embedder."),
                (
                    "embeddings.video_patch_projection.",
                    "model.patch_generator.video_embedder.",
                ),
                ("embeddings.position_embedding", "model.patch_generator.pos_embed"),
                ("embeddings.cls_register_token", "model.patch_generator.cls_token.token"),
            ):
                if sub.startswith(source):
                    return target + sub[len(source) :], None
            for prefix in ("encoder.layer.", "model.blocks."):
                if not sub.startswith(prefix):
                    continue
                layer_idx, _, suffix = sub[len(prefix) :].partition(".")
                for source, (target, shard_id) in (
                    ("attention.attention.query.", ("attn.qkv.", "q")),
                    ("attention.attention.key.", ("attn.qkv.", "k")),
                    ("attention.attention.value.", ("attn.qkv.", "v")),
                    ("attention.output.dense.", ("attn.proj.", None)),
                    ("layer_scale1.lambda1", ("ls1", None)),
                    ("layer_scale2.lambda1", ("ls2", None)),
                ):
                    if suffix.startswith(source):
                        vllm_suffix = target + suffix[len(source) :]
                        return f"model.encoder.layers.{layer_idx}.{vllm_suffix}", shard_id
                if prefix == "encoder.layer.":
                    return f"model.encoder.layers.{layer_idx}.{suffix}", None
                return None
            return None
""",
    ),
    (
        """        for name, weight in weights_list:
            if not name.startswith("radio_model."):
                # Skip non-radio weights
                continue

            sub = name[len("radio_model.") :]  # drop "radio_model." prefix

            # Skip buffers not used in vLLM
            if sub in {"summary_idxs"}:
                continue
            if sub.startswith("input_conditioner."):
                # we normalize in the input processor,
                # based on norm and std values from the config
                continue

            vllm_key = None
            if sub.startswith("model.patch_generator."):
""",
        """        for name, weight in weights_list:
            is_legacy = name.startswith("radio_model.")
            sub = name.removeprefix("radio_model.")  # drop "radio_model." prefix
            if not is_legacy and not sub.startswith(("embeddings.", "encoder.layer.")):
                # Skip non-radio weights
                continue

            # Skip buffers not used in vLLM
            if sub in {"summary_idxs"}:
                continue
            if sub.startswith("input_conditioner."):
                # we normalize in the input processor,
                # based on norm and std values from the config
                continue

            native = native_to_vllm(sub)
            if native is not None:
                vllm_key, shard_id = native
                param = params_dict.get(vllm_key)
                if param is not None:
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    if shard_id is None:
                        weight_loader(param, weight)
                    else:
                        weight_loader(param, weight, shard_id)
                    loaded_params.add(vllm_key)
                continue

            vllm_key = None
            if sub.startswith("model.patch_generator."):
""",
    ),
)
NANO_VL_NATIVE_NAME_EDITS = (
    (
        """        def is_vision_weights(name: str) -> bool:
            return name.startswith("vision_model.radio_model.")
""",
        """        def is_vision_weights(name: str) -> bool:
            # Legacy "vision_model.radio_model.*" and transformers-native
            # "vision_model.{embeddings,encoder}.*" RADIO names.
            return name.startswith("vision_model.")
""",
    ),
)


def load_native_radio_names() -> None:
    """Accept transformers-native RADIO weight names in vLLM's RADIO loader.

    vLLM's ``RadioModel.load_weights`` understands only the legacy timm-style layout
    (``radio_model.model.blocks.N.attn.qkv``). Nemotron 3.5 Super VL ships
    transformers-native code, so refit sends
    ``encoder.layer.N.attention.attention.{query,key,value}`` and
    ``layer_scale{1,2}.lambda1``, which stock vLLM silently drops, keeping stale vision
    weights once the vision tower is trained. Ported from the ``super_vl_rl_v0.25.1``
    fork loader (TomerBN-Nvidia/vllm commit 436aefb8).
    Remove once vLLM includes https://github.com/vllm-project/vllm/pull/58468.
    """
    from vllm.model_executor.models.radio import RadioModel

    rewrite(RadioModel, "load_weights", RADIO_NATIVE_NAME_EDITS)


def route_native_radio_names_to_vision_model() -> None:
    """Send transformers-native RADIO names to the vision tower's loader (see above).

    Remove once vLLM includes https://github.com/vllm-project/vllm/pull/58468.
    """
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    rewrite(NemotronH_Nano_VL_V2, "load_weights", NANO_VL_NATIVE_NAME_EDITS)


def _apply_vision_final_layernorm(self: Any, vit_embeds: Any) -> Any:
    if not self._vision_final_layernorm_enabled:
        return vit_embeds
    assert self.vision_final_layernorm is not None
    output_dtype = vit_embeds.dtype
    return self.vision_final_layernorm(vit_embeds.float()).to(output_dtype)


# NemotronH_Nano_VL_V2: run the final vision LayerNorm in FP32 before the BF16 cast,
# only once both affine parameters have loaded, and also read the bare
# vision_final_layernorm.* names. Edits by method:
NANO_VL_FINAL_LAYERNORM_EDITS = {
    "__init__": (
        (
            """            # Match the HF vision projector for checkpoints trained with MTP.
            self.vision_final_layernorm = (
                nn.LayerNorm(
                    vit_hidden_size,
                    eps=getattr(vision_config, "layer_norm_eps", 1e-6),
                ).to(llm_dtype)
                if (getattr(config.text_config, "num_nextn_predict_layers", 0) or 0) > 0
                else None
            )
""",
            """            self.vision_final_layernorm: nn.LayerNorm | None = None
            if (
                getattr(config.text_config, "num_nextn_predict_layers", 0) or 0
            ) > 0:
                # Keep the tiny affine in fp32 so normalization matches the
                # Megatron scoring path; checkpoint BF16 values load into it.
                self.vision_final_layernorm = nn.LayerNorm(
                    vit_hidden_size,
                    eps=getattr(vision_config, "layer_norm_eps", 1.0e-6),
                ).float()
            self._loaded_vision_final_layernorm_params: set[str] = set()
            self._vision_final_layernorm_enabled = False
""",
        ),
    ),
    "extract_feature_dynamic": (
        (
            """        _, vit_embeds = self.vision_model(pixel_values, imgs_sizes=imgs_sizes)
        vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
        if self.vision_final_layernorm is not None:
            vit_embeds = self.vision_final_layernorm(vit_embeds)
""",
            """        _, vit_embeds = self.vision_model(pixel_values, imgs_sizes=imgs_sizes)
        vit_embeds = self._apply_vision_final_layernorm(vit_embeds)
        vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
""",
        ),
    ),
    "extract_feature": (
        (
            """            else:
                _, vit_embeds = self.vision_model(chunk)
            vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
            if self.vision_final_layernorm is not None:
                vit_embeds = self.vision_final_layernorm(vit_embeds)
""",
            """            else:
                _, vit_embeds = self.vision_model(chunk)
            vit_embeds = self._apply_vision_final_layernorm(vit_embeds)
            vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
""",
        ),
    ),
    "load_weights": (
        (
            """        vision_norm_prefix = "vision_projector.vision_final_layernorm."

        def is_vision_norm_weights(name: str) -> bool:
            return name.startswith(vision_norm_prefix)
""",
            """        def get_final_layernorm_name(name: str) -> str | None:
            for prefix in (
                "vision_final_layernorm.",
                "vision_projector.vision_final_layernorm.",
            ):
                if name.startswith(prefix):
                    return name.removeprefix(prefix)
            return None
""",
        ),
        (
            """                elif is_vision_norm_weights(name):
                    if not load_multimodal_weights:
                        continue
                    param_name = name.removeprefix(vision_norm_prefix)
                    assert param_name in vision_norm_params, (
                        f"Unexpected vision LayerNorm weight: {name}"
                    )
                    with torch.no_grad():
                        default_weight_loader(vision_norm_params[param_name], w)
""",
            """                elif (param_name := get_final_layernorm_name(name)) is not None:
                    if not load_multimodal_weights:
                        continue
                    if self.vision_final_layernorm is None:
                        raise ValueError(
                            "Checkpoint has final vision LayerNorm weights but "
                            "the model configuration did not construct the layer"
                        )
                    param = vision_norm_params[param_name]
                    with torch.no_grad():
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, w)
                    self._loaded_vision_final_layernorm_params.add(param_name)
                    if (
                        self._loaded_vision_final_layernorm_params
                        >= vision_norm_params.keys()
                    ):
                        self._vision_final_layernorm_enabled = True
""",
        ),
    ),
}


def match_final_vision_layernorm() -> None:
    """Make vLLM's Super Omni final vision LayerNorm match the Megatron scoring path.

    vLLM 0.33 and 0.35 run the layer in the LLM dtype after the BF16 cast, apply it
    even when no checkpoint weights were loaded, and read only the ``vision_projector.``
    weight names. References: RL #4036. Remove once vLLM includes the fix drafted in
    https://github.com/terrykong/vllm/pull/2.
    """
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    NemotronH_Nano_VL_V2._apply_vision_final_layernorm = _apply_vision_final_layernorm
    for method, edits in NANO_VL_FINAL_LAYERNORM_EDITS.items():
        rewrite(NemotronH_Nano_VL_V2, method, edits)


NANO_VL_PROJECTOR_EDITS = (
    (
        """                param = adapter_dict[trimmed_name]
                with torch.no_grad():
                    default_weight_loader(param, w)
""",
        """                param = adapter_dict[trimmed_name]
                with torch.no_grad():
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, w)
""",
    ),
)


def load_nano_vl_projector_through_hooks() -> None:
    """Load the Nano Nemotron VL projector through each parameter's weight loader.

    vLLM 0.33 and 0.35 write ``mlp1`` through ``default_weight_loader``, which native
    layerwise reload drops. Remove once vLLM includes
    https://github.com/vllm-project/vllm/pull/71870.
    """
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    rewrite(NemotronH_Nano_VL_V2, "load_weights", NANO_VL_PROJECTOR_EDITS)


GLM_SEQUENCE_PARALLEL_MOE_EDITS = (
    (
        """        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe
            and parallel_config.pipeline_parallel_size == 1
            and is_moe_layer
        )
""",
        """        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe
            and parallel_config.pipeline_parallel_size == 1
            and is_moe_layer
            # vLLM 0.25.1's decoder-level SP-MoE path corrupts iterative
            # decoding for GLM-5.1/5.2. Retain the vLLM 0.24 MoE-local path.
            and getattr(config, "model_type", None) != "glm_moe_dsa"
        )
""",
    ),
)


# vLLM 0.35 dropped the pipeline-parallel term from the same condition.
GLM_SEQUENCE_PARALLEL_MOE_EDITS_V0_35 = (
    (
        """        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe and is_moe_layer
        )
""",
        """        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe
            and is_moe_layer
            # vLLM 0.25.1's decoder-level SP-MoE path corrupts iterative
            # decoding for GLM-5.1/5.2. Retain the vLLM 0.24 MoE-local path.
            and getattr(config, "model_type", None) != "glm_moe_dsa"
        )
""",
    ),
)


def keep_glm_moe_local_sequence_parallel() -> None:
    """Turn off decoder-level sequence-parallel MoE for GLM DSA models.

    With TP, DP and EP all on, vLLM's decoder-level SP-MoE path corrupts GLM-5.1/5.2
    decode after the first token. Keep vLLM's MoE-local sequence parallelism.
    Remove once vLLM includes https://github.com/vllm-project/vllm/pull/50155
    (issue https://github.com/vllm-project/vllm/issues/50154).
    """
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer

    rewrite(DeepseekV2DecoderLayer, "__init__", GLM_SEQUENCE_PARALLEL_MOE_EDITS)


def keep_glm_moe_local_sequence_parallel_v0_35() -> None:
    """The same fix for vLLM 0.35's condition (see the function above)."""
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer

    rewrite(DeepseekV2DecoderLayer, "__init__", GLM_SEQUENCE_PARALLEL_MOE_EDITS_V0_35)


MODELS = "vllm.model_executor.models"

# Each fix runs when vLLM imports its model's module.
CHANGES = (
    Change(
        "keep a truncated Eagle3 draft's own lm_head",
        by_vllm={
            ">=0.33,<0.34": on_import(
                f"{MODELS}.llama_eagle3", keep_eagle3_draft_lm_head
            ),
            ">=0.35,<0.36": on_import(
                f"{MODELS}.llama_eagle3", keep_eagle3_draft_lm_head
            ),
        },
    ),
    Change(
        "fill RADIO LayerScale weights",
        by_vllm={
            ">=0.33,<0.34": on_import(f"{MODELS}.radio", fill_radio_layerscale),
            ">=0.35,<0.36": on_import(f"{MODELS}.radio", fill_radio_layerscale_v0_35),
        },
    ),
    Change(
        "load transformers-native RADIO weight names",
        # vLLM 0.35 loads native names itself (vllm#58468).
        by_vllm={
            ">=0.33,<0.34": on_import(f"{MODELS}.radio", load_native_radio_names),
            ">=0.35,<0.36": None,
        },
    ),
    Change(
        "route native RADIO names to Nano VL's vision tower",
        by_vllm={
            ">=0.33,<0.34": on_import(
                f"{MODELS}.nano_nemotron_vl", route_native_radio_names_to_vision_model
            ),
            # vLLM 0.35 sends every vision_model.* name to the vision tower.
            ">=0.35,<0.36": None,
        },
    ),
    Change(
        "match Super Omni's final vision LayerNorm to Megatron",
        by_vllm={
            ">=0.33,<0.34": on_import(
                f"{MODELS}.nano_nemotron_vl", match_final_vision_layernorm
            ),
            ">=0.35,<0.36": on_import(
                f"{MODELS}.nano_nemotron_vl", match_final_vision_layernorm
            ),
        },
    ),
    Change(
        "load the Nano VL projector through weight loaders",
        by_vllm={
            ">=0.33,<0.34": on_import(
                f"{MODELS}.nano_nemotron_vl", load_nano_vl_projector_through_hooks
            ),
            ">=0.35,<0.36": on_import(
                f"{MODELS}.nano_nemotron_vl", load_nano_vl_projector_through_hooks
            ),
        },
    ),
    Change(
        "keep MoE-local sequence parallelism for GLM DSA",
        by_vllm={
            ">=0.33,<0.34": on_import(
                f"{MODELS}.deepseek_v2", keep_glm_moe_local_sequence_parallel
            ),
            ">=0.35,<0.36": on_import(
                f"{MODELS}.deepseek_v2", keep_glm_moe_local_sequence_parallel_v0_35
            ),
        },
    ),
)
