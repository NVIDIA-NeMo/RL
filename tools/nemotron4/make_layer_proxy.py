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
"""Cut a Nemotron Shortcut checkpoint (Lightning or Super) to its first layers for plumbing checks.

The decoder layers of Nemotron Shortcut are independent blocks on the wide residual, so a prefix is a valid
slice. The first twelve layers hold every layer type (linear attention, dense MLP, shortcut MoE with attention
and with gated delta product) and six MoE layers. The multi-token-prediction head, the vision tower, the
projector, the embedding and the LM head are kept unchanged.

    uv run tools/nemotron4/make_layer_proxy.py <checkpoint-dir> <output-dir> [--layers 12]
"""

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MAX_SHARD_BYTES = 5_000_000_000
INDEX_FILE = "model.safetensors.index.json"
LAYER_KEY = re.compile(r"^model\.language_model\.layers\.(\d+)\..*$")


def kept_keys(weight_map: dict[str, str], num_layers: int) -> list[str]:
    """Return the tensor names to keep: every non-decoder tensor and the first ``num_layers`` decoder layers."""
    keep = []
    for key in weight_map:
        match = LAYER_KEY.match(key)
        if match is None or int(match[1]) < num_layers:
            keep.append(key)
    return keep


def make_proxy(source: Path, output: Path, num_layers: int) -> None:
    """Write the proxy of ``source`` with ``num_layers`` decoder layers to the new directory ``output``."""
    config = json.loads((source / "config.json").read_text())
    text_config = config["text_config"]
    layer_types = text_config["layer_types"][:num_layers]
    if {"linear_attention", "mlp", "shortcut_moe_attn", "shortcut_moe_gdp"} - set(
        layer_types
    ):
        raise SystemExit(
            f"the first {num_layers} layers miss a layer type: {sorted(set(layer_types))}"
        )
    weight_map = json.loads((source / INDEX_FILE).read_text())["weight_map"]
    keys = kept_keys(weight_map, num_layers)

    output.mkdir(parents=True)
    for file in source.iterdir():
        if (
            file.is_file()
            and file.suffix != ".safetensors"
            and file.name not in (INDEX_FILE, "config.json")
        ):
            shutil.copy(file, output / file.name)
    text_config["layer_types"] = layer_types
    if "num_hidden_layers" in text_config:
        text_config["num_hidden_layers"] = num_layers
    (output / "config.json").write_text(json.dumps(config, indent=2))

    keys_by_shard = defaultdict(list)
    for key in keys:
        keys_by_shard[weight_map[key]].append(key)

    output_map: dict[str, str] = {}
    pending: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    shard_count = 0

    def flush() -> None:
        nonlocal pending_bytes, shard_count
        if not pending:
            return
        shard_count += 1
        shard = f"model-{shard_count:05d}.safetensors"
        save_file(pending, output / shard, metadata={"format": "pt"})
        output_map.update(dict.fromkeys(pending, shard))
        pending.clear()
        pending_bytes = 0

    for shard, shard_keys in sorted(keys_by_shard.items()):
        with safe_open(source / shard, "pt") as tensors:
            for key in shard_keys:
                tensor = tensors.get_tensor(key).contiguous()
                pending[key] = tensor
                pending_bytes += tensor.numel() * tensor.element_size()
                if pending_bytes > MAX_SHARD_BYTES:
                    flush()
    flush()
    (output / INDEX_FILE).write_text(
        json.dumps({"metadata": {}, "weight_map": output_map}, indent=2)
    )
    print(
        f"Wrote {len(output_map)} tensors in {shard_count} shards to {output}; layer types {layer_types}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layers", type=int, default=12)
    args = parser.parse_args()
    make_proxy(args.source, args.output, args.layers)
