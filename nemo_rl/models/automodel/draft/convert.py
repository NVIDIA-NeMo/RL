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
"""Offline conversion of a co-trained draft checkpoint to Hugging Face safetensors."""

import glob
import json
import os
import shutil
import tempfile
from typing import Optional

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

from nemo_rl.models.automodel.draft.checkpoint import (
    DSPARK_META_FILENAME,
    draft_checkpoint_dir,
)
from nemo_rl.models.automodel.draft.runtime import draft_refit_export_name
from nemo_rl.models.automodel.draft.setup import eagle3_checkpoint_key_to_module_name

# The drafter's copies of target-owned modules; vLLM shares the target's when a checkpoint omits them.
EMBED_AND_HEAD_NAMES = frozenset({"embed_tokens.weight", "lm_head.weight"})

# Torch dtype of each safetensors header dtype that safetensors' torch loader supports.
SAFETENSORS_TORCH_DTYPES = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "U16": torch.uint16,
    "I16": torch.int16,
    "U32": torch.uint32,
    "I32": torch.int32,
    "U64": torch.uint64,
    "I64": torch.int64,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
    "F8_E4M3FNUZ": torch.float8_e4m3fnuz,
    "F8_E5M2FNUZ": torch.float8_e5m2fnuz,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
    "C64": torch.complex64,
}


def convert_draft_dcp_to_hf(
    dcp_ckpt_path: str,
    hf_ckpt_path: str,
    *,
    draft_model_name: Optional[str] = None,
    omit_embed_and_head: bool = False,
) -> str:
    """Convert a co-trained draft's DCP checkpoint to a Hugging Face checkpoint vLLM can serve.

    The draft's tensors take the names its refit streams to vLLM, must match the
    original draft checkpoint's names and shapes, and are cast to its dtypes. The
    output holds ``model.safetensors`` and the original ``config.json``, and
    appears only after the written file reads back equal to the exported tensors.

    Args:
        dcp_ckpt_path: The checkpoint's policy weights directory, for example
            step_N/policy/weights; the draft is read from its sibling ``draft``.
        hf_ckpt_path: Path to save the HF checkpoint; must not exist.
        draft_model_name: The draft checkpoint the run started from, a local
            directory or a Hugging Face repo id. Defaults to the ``model_name``
            recorded in the draft checkpoint's metadata.
        omit_embed_and_head: Leave out ``embed_tokens.weight`` and
            ``lm_head.weight`` so vLLM serves the target model's, as for a
            drafter that trained with the policy's embedding and head.

    Returns:
        Path to the saved HF checkpoint.

    Raises:
        FileNotFoundError: If the draft checkpoint or its metadata is missing.
        FileExistsError: If the HF checkpoint path already exists.
        ValueError: If the draft's tensors do not match the original checkpoint's
            layout, or omit_embed_and_head is set for a reduced-vocabulary drafter.
        RuntimeError: If the written file does not read back as the exported tensors.
    """
    draft_dir = draft_checkpoint_dir(dcp_ckpt_path)
    meta_path = os.path.join(draft_dir, DSPARK_META_FILENAME)
    if not os.path.isfile(os.path.join(draft_dir, ".metadata")) or not os.path.isfile(
        meta_path
    ):
        raise FileNotFoundError(
            f"No draft checkpoint at {draft_dir}: expected a DCP .metadata file and "
            f"{DSPARK_META_FILENAME}, which GRPO saves beside policy/weights when "
            "policy.draft is enabled."
        )
    if os.path.exists(hf_ckpt_path):
        raise FileExistsError(
            f"HF checkpoint already exists at {hf_ckpt_path}. Delete it to run."
        )
    with open(meta_path) as f:
        meta = json.load(f)
    if draft_model_name is None:
        draft_model_name = meta["model_name"]
    original_dir = (
        draft_model_name
        if os.path.isdir(draft_model_name)
        else snapshot_download(
            draft_model_name, allow_patterns=["config.json", "*.safetensors"]
        )
    )
    original = _tensor_layout(original_dir)
    if meta.get("algo") == "eagle3":
        # Compare under the refit's names: SpecForge checkpoints store layer 0 as midlayer.*.
        original = {
            draft_refit_export_name(eagle3_checkpoint_key_to_module_name(name)): layout
            for name, layout in original.items()
        }

    parent_dir = os.path.dirname(os.path.abspath(hf_ckpt_path))
    os.makedirs(parent_dir, exist_ok=True)
    # mkdtemp makes the directory 0700 and safetensors writes 0600 files; the export
    # gets the modes os.makedirs and open() give instead, so other accounts can read it.
    umask = os.umask(0)
    os.umask(umask)
    # Staged beside the output and renamed into place, so a failed run leaves no partial output.
    staging_dir = tempfile.mkdtemp(prefix=".draft_export_", dir=parent_dir)
    try:
        os.chmod(staging_dir, 0o777 & ~umask)
        state_path = os.path.join(staging_dir, "draft_state.pt")
        dcp_to_torch_save(draft_dir, state_path)
        state_dict = torch.load(state_path, map_location="cpu", weights_only=True)
        os.remove(state_path)
        tensors = _export_tensors(state_dict, original, omit_embed_and_head)
        weights_path = os.path.join(staging_dir, "model.safetensors")
        save_file(tensors, weights_path, metadata={"format": "pt"})
        os.chmod(weights_path, 0o666 & ~umask)
        written = load_file(weights_path)
        if written.keys() != tensors.keys() or not all(
            _same_bytes(written[name], tensor) for name, tensor in tensors.items()
        ):
            raise RuntimeError(
                f"{weights_path} does not read back as the exported draft tensors."
            )
        # copyfile, not copy: the umask, not the source file's mode, sets config.json's mode.
        shutil.copyfile(
            os.path.join(original_dir, "config.json"),
            os.path.join(staging_dir, "config.json"),
        )
        os.rename(staging_dir, hf_ckpt_path)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
    return hf_ckpt_path


def _tensor_layout(checkpoint_dir: str) -> dict[str, tuple[torch.dtype, torch.Size]]:
    """Dtype and shape of every tensor in a safetensors checkpoint directory."""
    paths = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors")))
    if not paths:
        raise FileNotFoundError(f"No .safetensors files in {checkpoint_dir}.")
    layout: dict[str, tuple[torch.dtype, torch.Size]] = {}
    for path in paths:
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                if name in layout:
                    raise ValueError(
                        f"Tensor {name} appears twice in {checkpoint_dir}."
                    )
                # Read from the header, so no tensor data is loaded.
                header = f.get_slice(name)
                dtype = header.get_dtype()
                if dtype not in SAFETENSORS_TORCH_DTYPES:
                    raise ValueError(
                        f"Tensor {name} in {path} has the safetensors dtype {dtype}, "
                        "which the converter does not support; supported dtypes: "
                        f"{sorted(SAFETENSORS_TORCH_DTYPES)}."
                    )
                layout[name] = (
                    SAFETENSORS_TORCH_DTYPES[dtype],
                    torch.Size(header.get_shape()),
                )
    return layout


def _export_tensors(
    state_dict: dict[str, torch.Tensor],
    original: dict[str, tuple[torch.dtype, torch.Size]],
    omit_embed_and_head: bool,
) -> dict[str, torch.Tensor]:
    """The draft's tensors under vLLM's names, checked against and cast to the original layout."""
    exported: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        name = draft_refit_export_name(key)
        if name in exported:
            raise ValueError(f"Two draft tensors map to the name {name}.")
        exported[name] = tensor
    required = set(original)
    if omit_embed_and_head:
        if "d2t" in exported:
            raise ValueError(
                "omit_embed_and_head needs a drafter with the target's vocabulary; "
                "this one maps a reduced vocabulary (d2t), so the target's "
                "embedding and head cannot stand in for its own."
            )
        exported = {n: t for n, t in exported.items() if n not in EMBED_AND_HEAD_NAMES}
        required -= EMBED_AND_HEAD_NAMES
    problems = []
    if missing := sorted(required - set(exported)):
        problems.append(f"missing {missing}")
    if unexpected := sorted(set(exported) - set(original) - EMBED_AND_HEAD_NAMES):
        problems.append(f"unexpected {unexpected}")
    if shapes := sorted(
        f"{n} {tuple(exported[n].shape)} != {tuple(original[n][1])}"
        for n in set(exported) & set(original)
        if exported[n].shape != original[n][1]
    ):
        problems.append(f"shape mismatches {shapes}")
    if problems:
        raise ValueError(
            "The draft checkpoint does not match the original draft checkpoint's "
            "layout: " + "; ".join(problems)
        )

    def target_dtype(name: str) -> torch.dtype:
        if name in original:
            return original[name][0]
        # embed/head absent from the original take the dtype of its floating tensors.
        floating = {d for d, _ in original.values() if d.is_floating_point}
        if len(floating) != 1:
            raise ValueError(
                f"Cannot choose a dtype for {name}: the original draft checkpoint "
                f"stores floating tensors as {sorted(map(str, floating))}."
            )
        return floating.pop()

    return {
        name: tensor.to(target_dtype(name)).contiguous()
        for name, tensor in sorted(exported.items())
    }


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(
            a.contiguous().reshape(-1).view(torch.uint8),
            b.contiguous().reshape(-1).view(torch.uint8),
        )
    )
