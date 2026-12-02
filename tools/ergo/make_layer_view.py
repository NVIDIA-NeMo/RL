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
"""Build a first-N-layer view of an Ergo HF checkpoint without copying weights.

The view symlinks every file of the source checkpoint except ``config.json`` and
``model.safetensors.index.json``, which it rewrites: ``num_hidden_layers = N`` and an
index holding only tensors outside the decoder layers plus layers ``0..N-1``. Only the
shards those tensors live in must exist, so a partial download of the first shards is
enough (layers 0-3 of Amazon-FMR/Ergo-bf16 are in shards 1-5, ~111 GB).

    python tools/ergo/make_layer_view.py /path/to/Ergo-bf16 /path/to/ergo-bf16-4layers 4
"""

import argparse
import json
import os
import re


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", help="Ergo HF checkpoint directory")
    parser.add_argument("dst", help="output view directory")
    parser.add_argument("num_layers", type=int, help="decoder layers to keep")
    args = parser.parse_args()
    src, dst, n = os.path.abspath(args.src), args.dst, args.num_layers

    with open(os.path.join(src, "model.safetensors.index.json")) as f:
        index = json.load(f)
    weight_map = {
        name: shard
        for name, shard in index["weight_map"].items()
        if not (m := re.match(r"layers\.(\d+)\.", name)) or int(m.group(1)) < n
    }
    shards = set(weight_map.values())
    missing = sorted(s for s in shards if not os.path.exists(os.path.join(src, s)))
    if missing:
        raise SystemExit(f"shards needed by layers 0-{n - 1} are missing: {missing}")

    os.makedirs(dst, exist_ok=True)
    for name in os.listdir(src):
        if name in ("config.json", "model.safetensors.index.json"):
            continue
        if name.endswith(".safetensors") and name not in shards:
            continue
        link = os.path.join(dst, name)
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.join(src, name), link)

    with open(os.path.join(src, "config.json")) as f:
        config = json.load(f)
    config["num_hidden_layers"] = n
    with open(os.path.join(dst, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as f:
        json.dump(
            {"metadata": index["metadata"], "weight_map": weight_map}, f, indent=2
        )
    print(f"{dst}: {len(weight_map)} tensors from {len(shards)} shards")


if __name__ == "__main__":
    main()
