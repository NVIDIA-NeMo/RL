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


# vLLM 0.35's RadioModel.load_weights loads explicit LayerScale weights itself, legacy
# ls1/ls2 names included (its name mapper routes them to layer_scale{1,2}.lambda1). Fill
# only the ones the checkpoint did not supply, with config.layerscale_value.
RADIO_LAYERSCALE_EDITS = (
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


def fill_radio_layerscale() -> None:
    """Give RADIO LayerScale weights the checkpoint did not supply their identity value.

    vLLM 0.35 loads explicit LayerScale weights, but folded checkpoints ship none. NeMo
    RL loads with ``load_format=dummy`` because weights arrive by refit, so anything the
    loader does not fill keeps its random initialization and the vision tower multiplies
    every residual branch by noise: unchanged step time, a collapsed reward.
    Remove once vLLM includes the fill drafted in https://github.com/terrykong/vllm/pull/1.
    """
    from vllm.model_executor.models.radio import RadioModel

    rewrite(RadioModel, "load_weights", RADIO_LAYERSCALE_EDITS)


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

    vLLM 0.35 runs the layer in the LLM dtype after the BF16 cast, applies it even when
    no checkpoint weights were loaded, and reads only the ``vision_projector.`` weight
    names. References: RL #4036. Remove once vLLM includes the fix drafted in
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

    vLLM 0.35 writes ``mlp1`` through ``default_weight_loader``, which native
    layerwise reload drops. Remove once vLLM includes
    https://github.com/vllm-project/vllm/pull/71870.
    """
    from vllm.model_executor.models.nano_nemotron_vl import NemotronH_Nano_VL_V2

    rewrite(NemotronH_Nano_VL_V2, "load_weights", NANO_VL_PROJECTOR_EDITS)


GLM_SEQUENCE_PARALLEL_MOE_EDITS = (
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


MODELS = "vllm.model_executor.models"

# Each fix runs when vLLM imports its model's module.
CHANGES = (
    Change(
        "keep a truncated Eagle3 draft's own lm_head",
        by_vllm={
            ">=0.35,<0.36": on_import(
                f"{MODELS}.llama_eagle3", keep_eagle3_draft_lm_head
            )
        },
    ),
    Change(
        "fill RADIO LayerScale weights",
        by_vllm={">=0.35,<0.36": on_import(f"{MODELS}.radio", fill_radio_layerscale)},
    ),
    Change(
        "match Super Omni's final vision LayerNorm to Megatron",
        by_vllm={
            ">=0.35,<0.36": on_import(
                f"{MODELS}.nano_nemotron_vl", match_final_vision_layernorm
            )
        },
    ),
    Change(
        "load the Nano VL projector through weight loaders",
        by_vllm={
            ">=0.35,<0.36": on_import(
                f"{MODELS}.nano_nemotron_vl", load_nano_vl_projector_through_hooks
            )
        },
    ),
    Change(
        "keep MoE-local sequence parallelism for GLM DSA",
        by_vllm={
            ">=0.35,<0.36": on_import(
                f"{MODELS}.deepseek_v2", keep_glm_moe_local_sequence_parallel
            )
        },
    ),
)
