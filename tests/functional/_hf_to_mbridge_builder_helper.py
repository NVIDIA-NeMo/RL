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

"""Import a HuggingFace model into a builder-format Megatron-Bridge checkpoint.

Mirrors ``AutoBridge.import_ckpt`` on the ``ModelConfig`` / ``ModelBuilder``
conversion path while disabling ``gradient_accumulation_fusion`` so CPU/Gloo
conversion succeeds in containers without APEX's
``fused_weight_gradient_mlp_cuda`` extension.
"""

import argparse
import os

from megatron.bridge import AutoBridge
from megatron.bridge.training.model_load_save import temporary_distributed_context


def hf_to_mbridge_builder(*, hf_model: str, output_dir: str) -> None:
    """Write a builder-format Megatron-Bridge checkpoint for ``hf_model`` under ``output_dir``."""
    # Clear container-level TE attention overrides (e.g. NVTE_FLASH_ATTN=0) before model construction.
    for nvte_var in ("NVTE_FUSED_ATTN", "NVTE_FLASH_ATTN", "NVTE_UNFUSED_ATTN"):
        os.environ.pop(nvte_var, None)

    bridge = AutoBridge.from_hf_pretrained(hf_model, trust_remote_code=True)
    with temporary_distributed_context(backend="gloo"):
        model_config = bridge.get_model_config()
        model_config.transformer.use_cpu_initialization = True
        # Container builds without APEX lack fused_weight_gradient_mlp_cuda for MCore's output layer.
        model_config.transformer.gradient_accumulation_fusion = False
        megatron_model = bridge.get_model(
            model_config,
            wrap_with_ddp=False,
            mixed_precision_wrapper=None,
        )
        bridge.save_megatron_model(
            megatron_model,
            output_dir,
            hf_tokenizer_path=hf_model,
            hf_tokenizer_kwargs={"trust_remote_code": True},
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--hf-model",
        required=True,
        help="HuggingFace model ID or local path to convert.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output root directory for the builder-format Megatron-Bridge checkpoint.",
    )
    args = parser.parse_args()
    hf_to_mbridge_builder(hf_model=args.hf_model, output_dir=args.output_dir)
    print(f"Wrote builder-format Megatron-Bridge checkpoint to {args.output_dir}")


if __name__ == "__main__":
    main()
