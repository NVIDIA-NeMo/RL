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
"""Cut GLM-5.4 to 12 layers for plumbing checks.

Keeps four layers from each region (prelude, loop, coda), the MTP layer, and every
non-decoder tensor, so the loop still runs twice and all layer types are present.

    uv run tools/glm5_4/make_layer_proxy.py <GLM-5.4-BF16-dir> <output-dir>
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

LAYERS_PER_REGION = 4
MAX_SHARD_BYTES = 5_000_000_000
INDEX_FILE = "model.safetensors.index.json"
LAYER_KEY = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..*)$")
PER_LAYER_CONFIG_KEYS = ("indexer_types", "layer_types", "mlp_layer_types")


def kept_layers(text_config: dict) -> list[int]:
    """Return the source index of each decoder layer the proxy keeps, in order."""
    loop_start = text_config["loop_prelude_layers"]
    coda_start = loop_start + text_config["loop_layers"]
    return [
        start + offset
        for start in (0, loop_start, coda_start)
        for offset in range(LAYERS_PER_REGION)
    ]


def renamed_keys(weight_map: dict[str, str], layer_map: dict[int, int]) -> dict:
    """Map each kept source tensor name to its name in the proxy."""
    names = {}
    for key in weight_map:
        match = LAYER_KEY.match(key)
        if match is None:
            names[key] = key
        elif int(match[2]) in layer_map:
            names[key] = f"{match[1]}{layer_map[int(match[2])]}{match[3]}"
    return names


def make_proxy(source: Path, output: Path) -> None:
    """Write the 12-layer proxy of ``source`` to the new directory ``output``."""
    config = json.loads((source / "config.json").read_text())
    text_config = config["text_config"]
    keep = kept_layers(text_config)
    layer_map = {layer: index for index, layer in enumerate(keep)}
    layer_map[text_config["num_hidden_layers"]] = len(keep)  # MTP layer

    weight_map = json.loads((source / INDEX_FILE).read_text())["weight_map"]
    names = renamed_keys(weight_map, layer_map)

    output.mkdir(parents=True)
    for file in source.iterdir():
        if file.is_file() and file.suffix != ".safetensors" and file.name != INDEX_FILE:
            shutil.copy(file, output / file.name)

    text_config["num_hidden_layers"] = len(keep)
    for region in ("loop_prelude_layers", "loop_layers", "loop_coda_layers"):
        text_config[region] = LAYERS_PER_REGION
    for key in PER_LAYER_CONFIG_KEYS:
        text_config[key] = [text_config[key][layer] for layer in keep]
    (output / "config.json").write_text(json.dumps(config, indent=2))

    keys_by_shard = defaultdict(list)
    for key in names:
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

    for shard, keys in sorted(keys_by_shard.items()):
        with safe_open(source / shard, "pt") as tensors:
            for key in keys:
                tensor = tensors.get_tensor(key).contiguous()
                pending[names[key]] = tensor
                pending_bytes += tensor.numel() * tensor.element_size()
                if pending_bytes > MAX_SHARD_BYTES:
                    flush()
    flush()
    (output / INDEX_FILE).write_text(
        json.dumps({"metadata": {}, "weight_map": output_map}, indent=2)
    )
    print(f"Wrote {len(output_map)} tensors in {shard_count} shards to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_proxy(args.source, args.output)
