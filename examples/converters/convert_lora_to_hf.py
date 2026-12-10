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


"""Export a Megatron LoRA adapter checkpoint to HuggingFace format.

The following workflows require MLM bridge adapter export, which is not yet implemented:

1. Merge the base model and LoRA adapter, then export a standard HuggingFace model.
2. Export only the LoRA adapter to a HuggingFace PEFT-compatible directory without merging.

Usage (requires mcore extra):

    # Export adapter only (recommended when you want PEFT format)
    uv run --extra mcore python examples/converters/convert_lora_to_hf.py \
        --base-ckpt ~/.cache/huggingface/nemo_rl/zai-org/GLM-5/iter_0000000 \
        --adapter-only \
        --adapter-ckpt results/dpo_glm5/step_5/policy/weights/iter_0000000 \
        --hf-model-name zai-org/GLM-5 \
        --hf-ckpt-path ./hf_lora_adapter

    # Merge base model + adapter and export a full HF checkpoint
    uv run --extra mcore python examples/converters/convert_lora_to_hf.py \
        --base-ckpt ~/.cache/huggingface/nemo_rl/zai-org/GLM-5/iter_0000000 \
        --adapter-ckpt results/dpo_glm5/step_5/policy/weights/iter_0000000 \
        --hf-model-name zai-org/GLM-5 \
        --hf-ckpt-path ./merged_hf_model

"""

import argparse
import logging
import os


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export Megatron LoRA checkpoint to HuggingFace format"
    )
    parser.add_argument(
        "--base-ckpt",
        type=str,
        required=True,
        help="Path to base model Megatron checkpoint (iter_XXXXXXX directory). Required for both merged and adapter-only export.",
    )
    parser.add_argument(
        "--adapter-ckpt",
        type=str,
        required=True,
        help="Path to LoRA adapter Megatron checkpoint (iter_XXXXXXX directory)",
    )
    parser.add_argument(
        "--hf-model-name",
        type=str,
        required=True,
        help="HuggingFace model name (e.g. zai-org/GLM-5)",
    )
    parser.add_argument(
        "--hf-ckpt-path",
        type=str,
        required=True,
        help="Output path for the exported HF checkpoint or adapter directory",
    )
    parser.add_argument(
        "--adapter-only",
        action="store_true",
        help="Export only the LoRA adapter in HuggingFace PEFT format without merging into the base model.",
    )
    args = parser.parse_args()
    return args


def _build_megatron_model_with_lora(
    base_ckpt: str, adapter_ckpt: str, hf_model_name: str
):
    """Require native MLM bridge adapter reconstruction and export."""
    raise NotImplementedError(
        "MLM provides native LoRA training, but its bridge does not yet implement "
        "HF adapter or merged-model export. The MLM migration remains a draft."
    )


def merge_lora_to_hf(
    base_ckpt: str,
    adapter_ckpt: str,
    hf_model_name: str,
    hf_ckpt_path: str,
) -> str:
    """Merge a Megatron LoRA adapter with its base model and export to HuggingFace format.

    Args:
        base_ckpt: Path to the base model Megatron checkpoint (iter_XXXXXXX directory).
        adapter_ckpt: Path to the LoRA adapter Megatron checkpoint (iter_XXXXXXX directory).
                      Must contain a ``run_config.yaml`` with a ``peft`` section.
        hf_model_name: HuggingFace model identifier (e.g. ``zai-org/GLM-5``).
        hf_ckpt_path: Output directory for the merged HuggingFace checkpoint.

    Returns:
        The *hf_ckpt_path* that was written to.

    Raises:
        FileExistsError: If *hf_ckpt_path* already exists.
        ValueError: If the adapter's ``run_config.yaml`` has no ``peft`` section.
    """
    if os.path.exists(hf_ckpt_path):
        raise FileExistsError(f"Output path already exists: {hf_ckpt_path}")

    with _build_megatron_model_with_lora(
        base_ckpt=base_ckpt,
        adapter_ckpt=adapter_ckpt,
        hf_model_name=hf_model_name,
    ) as (bridge, megatron_model, _):
        logger.info("Saving merged model in HuggingFace format...")
        bridge.save_hf_pretrained(
            megatron_model,
            hf_ckpt_path,
            strict=False,
            merge_adapter_weights=True,
        )

    logger.info(f"Done! Merged HF model saved to: {hf_ckpt_path}")
    return hf_ckpt_path


def export_lora_adapter_to_hf(
    base_ckpt: str,
    adapter_ckpt: str,
    hf_model_name: str,
    hf_ckpt_path: str,
) -> str:
    """Export a Megatron LoRA adapter to HuggingFace PEFT format.

    Args:
        base_ckpt: Path to the base model Megatron checkpoint (iter_XXXXXXX directory).
        adapter_ckpt: Path to the LoRA adapter Megatron checkpoint (iter_XXXXXXX directory).
                      Must contain a ``run_config.yaml`` with a ``peft`` section.
        hf_model_name: HuggingFace model identifier (e.g. ``zai-org/GLM-5``).
        hf_ckpt_path: Output directory for the HuggingFace PEFT adapter checkpoint.

    Returns:
        The *hf_ckpt_path* that was written to.

    Raises:
        FileExistsError: If *hf_ckpt_path* already exists.
        ValueError: If the adapter's ``run_config.yaml`` has no ``peft`` section.
    """
    if os.path.exists(hf_ckpt_path):
        raise FileExistsError(f"Output path already exists: {hf_ckpt_path}")

    with _build_megatron_model_with_lora(
        base_ckpt=base_ckpt,
        adapter_ckpt=adapter_ckpt,
        hf_model_name=hf_model_name,
    ) as (bridge, megatron_model, peft):
        logger.info("Saving LoRA adapter in HuggingFace PEFT format...")
        bridge.save_hf_adapter(
            megatron_model,
            hf_ckpt_path,
            peft_config=peft,
            base_model_name_or_path=hf_model_name,
        )

    logger.info(f"Done! HF adapter saved to: {hf_ckpt_path}")
    return hf_ckpt_path


def main():
    args = parse_args()
    if args.adapter_only:
        export_lora_adapter_to_hf(
            base_ckpt=args.base_ckpt,
            adapter_ckpt=args.adapter_ckpt,
            hf_model_name=args.hf_model_name,
            hf_ckpt_path=args.hf_ckpt_path,
        )
    else:
        merge_lora_to_hf(
            base_ckpt=args.base_ckpt,
            adapter_ckpt=args.adapter_ckpt,
            hf_model_name=args.hf_model_name,
            hf_ckpt_path=args.hf_ckpt_path,
        )


if __name__ == "__main__":
    main()
