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

import argparse

from nemo_rl.models.automodel.draft.convert import convert_draft_dcp_to_hf


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert a co-trained Automodel draft checkpoint (Torch DCP) to an HF safetensors checkpoint"
    )
    parser.add_argument(
        "--dcp-ckpt-path",
        type=str,
        required=True,
        help="Policy weights directory of the checkpoint (step_N/policy/weights); the draft is read from its sibling draft/ directory",
    )
    parser.add_argument(
        "--hf-ckpt-path",
        type=str,
        required=True,
        help="Path to save the HF draft checkpoint",
    )
    parser.add_argument(
        "--draft-model-name",
        type=str,
        default=None,
        help="Draft checkpoint the run started from (directory or HF repo id); defaults to the model_name recorded with the draft checkpoint",
    )
    parser.add_argument(
        "--omit-embed-and-head",
        action="store_true",
        help="Leave out embed_tokens.weight and lm_head.weight so vLLM serves the target model's",
    )
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    hf_ckpt = convert_draft_dcp_to_hf(
        dcp_ckpt_path=args.dcp_ckpt_path,
        hf_ckpt_path=args.hf_ckpt_path,
        draft_model_name=args.draft_model_name,
        omit_embed_and_head=args.omit_embed_and_head,
    )
    print(f"Saved HF draft checkpoint to: {hf_ckpt}")


if __name__ == "__main__":
    main()
