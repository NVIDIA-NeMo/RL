# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Compat-patch integrity and canonical scale restoration before hot reload."""

import ast
import concurrent.futures
import os
import shutil
import threading
import time
from importlib.metadata import distribution
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from nemo_rl.models.generation.sglang.utils import patches


@pytest.mark.parametrize(
    "patcher",
    [
        patches._patch_sglang_qwen_mxfp8_inputs,
        patches._patch_sglang_non_gated_fp8_moe,
        patches._patch_sglang_mxfp8_moe_scale_layout,
        patches._patch_sglang_mxfp8_moe_hidden_size,
        patches._patch_sglang_nvfp4_cutedsl_refit_padding,
        patches._patch_sglang_nvfp4_cutedsl_refit_scales,
    ],
)
def test_upstream_anchor_drift_does_not_overwrite_files(tmp_path, monkeypatch, patcher):
    files = {}

    def locate(relative_path):
        path = tmp_path / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Upstream implementation with incompatible anchors.\n")
        files[relative_path] = path
        return str(path)

    monkeypatch.setattr(patches, "_get_sglang_file", locate)
    with pytest.raises(RuntimeError, match="anchor mismatch"):
        patcher()

    assert files
    for path in files.values():
        assert (
            path.read_text() == "# Upstream implementation with incompatible anchors.\n"
        )
        assert not list(path.parent.glob("*.tmp"))


def test_qwen_mxfp8_cast_preserves_activations_before_quantization(
    tmp_path, monkeypatch
):
    projections = {
        "qwen3": ("qkv_proj", "hidden_states"),
        "qwen2": ("gate_up_proj", "x"),
    }
    for model, (projection, activation) in projections.items():
        (tmp_path / f"{model}.py").write_text(
            f"class Layer:\n    def forward(self, {activation}):\n"
            "        if (\n"
            "            should_force_bfloat16_dense_tensor_math()\n"
            f"            or {activation}.dtype != self.{projection}.weight.dtype\n"
            "        ):\n"
            f"            {activation} = {activation}.to(self.{projection}.weight.dtype)\n"
            f"        return {activation}\n"
        )
    monkeypatch.setattr(
        patches, "_get_sglang_file", lambda path: str(tmp_path / Path(path).name)
    )
    patches._patch_sglang_qwen_mxfp8_inputs()
    for model, (projection, _) in projections.items():
        scope = {"should_force_bfloat16_dense_tensor_math": lambda: False}
        exec((tmp_path / f"{model}.py").read_text(), scope)
        layer = scope["Layer"]()
        values = torch.tensor([1.0625, 1.1875], dtype=torch.float32)
        for compute_dtype in (torch.float16, torch.bfloat16):
            setattr(
                layer,
                projection,
                SimpleNamespace(
                    weight=SimpleNamespace(dtype=torch.float8_e4m3fn),
                    params_dtype=compute_dtype,
                    quant_method=SimpleNamespace(use_mxfp8=True),
                ),
            )
            for inputs in (values, values.to(compute_dtype)):
                torch.testing.assert_close(
                    layer.forward(inputs), values.to(compute_dtype)
                )
        setattr(
            layer,
            projection,
            SimpleNamespace(
                weight=SimpleNamespace(dtype=torch.bfloat16),
                params_dtype=torch.float16,
                quant_method=SimpleNamespace(),
            ),
        )
        torch.testing.assert_close(layer.forward(values), values.bfloat16())


@pytest.mark.parametrize("rows", [33, 128])
def test_scale_layout_patch_pads_rows_and_restores_canonical_refit_shape(
    tmp_path: Path, monkeypatch, rows: int
):
    source = tmp_path / "fp8.py"
    source.write_text(
        "class Quantizer:\n"
        "    use_mxfp8 = True\n"
        "    def swizzle(self, scale, weight_shape):\n"
        "        if self.use_mxfp8:\n"
        "            num_experts, m, k = weight_shape\n"
        "            aligned_m = ((m + 127) // 128) * 128\n"
        "            scale = scale.view(num_experts, aligned_m, k // 32)\n"
        "            return scale\n\n"
        "    def align(self, layer):\n"
        "        if self.use_mxfp8:\n"
        "            align_mxfp8_moe_weights_for_flashinfer_trtllm(layer)\n\n"
        "    def process_weights_after_loading(self, layer: Module) -> None:\n"
        "        pass\n"
    )
    monkeypatch.setattr(patches, "_get_sglang_file", lambda _: str(source))
    patches._patch_sglang_mxfp8_moe_scale_layout()
    namespace = {"torch": torch, "Module": torch.nn.Module}
    exec(compile(source.read_text(), str(source), "exec"), namespace)
    quantizer = namespace["Quantizer"]()
    scale = torch.arange(2 * rows * 2).reshape(2, rows, 2).to(torch.uint8)

    packed = quantizer.swizzle(scale, (2, rows, 64))

    assert packed.shape == (2, 128, 2)
    assert torch.equal(packed[:, :rows], scale)
    assert torch.count_nonzero(packed[:, rows:]) == 0
    layer = SimpleNamespace(
        w13_weight=torch.zeros((2, rows, 64)),
        w2_weight=torch.zeros((2, rows, 64)),
        w13_weight_scale_inv=torch.nn.Parameter(packed.clone(), requires_grad=False),
        w2_weight_scale_inv=torch.nn.Parameter(packed.clone(), requires_grad=False),
    )

    quantizer.restore_weights_before_loading(layer)

    for restored in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
        assert restored.shape == scale.shape
        assert restored.format_ue8m0 is True
        restored.data.copy_(scale)
        assert torch.equal(quantizer.swizzle(restored, (2, rows, 64))[:, :rows], scale)
    patched = source.read_bytes()
    patches._patch_sglang_mxfp8_moe_scale_layout()
    assert source.read_bytes() == patched


def test_partial_scale_patch_is_rejected_before_write(tmp_path: Path, monkeypatch):
    source = tmp_path / "fp8.py"
    original = "scale = scale.reshape(num_experts, m, k // 32)\n"
    source.write_text(original)
    monkeypatch.setattr(patches, "_get_sglang_file", lambda _: str(source))

    with pytest.raises(RuntimeError, match="anchor mismatch"):
        patches._patch_sglang_mxfp8_moe_scale_layout()

    assert source.read_text() == original


def _minimal_fp8_source() -> str:
    return (
        "class Fp8MoEMethod:\n"
        "    def create_weights(self, layer):\n"
        "        tp_size = get_parallel().tp_size\n\n"
        "        params = dict(\n"
        "            is_concat=True,\n"
        "        )\n"
        "        if self.with_bias:\n"
        "            w13_up_dim = (\n"
        "                2 * intermediate_size_per_partition\n"
        "                if layer.moe_runner_config.is_gated\n"
        "                else intermediate_size_per_partition\n"
        "            )\n"
        "            w13_weight_bias = torch.nn.Parameter(\n"
        "                torch.empty(num_experts, w13_up_dim, dtype=torch.float32),\n"
        "            )\n"
        "        a = 2 * intermediate_size_per_partition\n"
        "        b = 2 * intermediate_size_per_partition\n"
        "        c = 2 * intermediate_size_per_partition\n"
        "        d = 2 * intermediate_size_per_partition\n"
        "        e = 2 * intermediate_size_per_partition\n"
        "        s = 2 * ((intermediate_size_per_partition + block_n - 1) // block_n)\n"
        "            # Allocate 2 scales for w1 and w3 respectively.\n"
        "            # They will be combined to a single scale after weight loading.\n"
        "            w13_weight_scale = torch.nn.Parameter(\n"
        "                torch.ones(num_experts, 2, dtype=torch.float32), requires_grad=False\n"
        "            )\n"
        "            assert layer.w13_weight_scale is not None\n"
        "            shard_size = layer.intermediate_size_per_partition\n"
        "            max_w13_scales = layer.w13_weight_scale.max(dim=1).values\n"
        "            for expert_id in range(layer.num_local_experts):\n"
        "                start = 0\n"
        "                for shard_id in range(2):\n"
        "                    dq_weight = per_tensor_dequantize(\n"
        "                        layer.w13_weight[expert_id][start : start + shard_size, :],\n"
        "                        layer.w13_weight_scale[expert_id][shard_id],\n"
        "                    )\n"
        "                    (\n"
        "                        layer.w13_weight[expert_id][start : start + shard_size, :],\n"
        "                        _,\n"
        "                    ) = scaled_fp8_quant(dq_weight, max_w13_scales[expert_id])\n"
        "                    start += shard_size\n"
        "        assert layer.w13_weight_scale is not None\n"
        "        shard_size = layer.intermediate_size_per_partition\n"
        "        max_w13_scales = layer.w13_weight_scale.max(dim=1).values\n"
        "            for shard_id in range(2):\n"
        "                if layer.w13_weight_scale[expert_id][shard_id] != max_w13_scale_fp8:\n"
        "                    pass\n"
        "        intermediate_size_per_partition = layer.intermediate_size_per_partition\n\n"
        "        self.ab_strides1 = torch.full(\n"
        "            (1,), 0\n"
        "        )\n\n"
        "    def swizzle(self, scale, weight_shape):\n"
        "        if self.use_mxfp8:\n"
        "            num_experts, m, k = weight_shape\n"
        "            aligned_m = ((m + 127) // 128) * 128\n"
        "            scale = scale.view(num_experts, aligned_m, k // 32)\n"
        "            align_mxfp8_moe_weights_for_flashinfer_trtllm(layer)\n\n"
        "    def process_weights_after_loading(self, layer: Module) -> None:\n"
        "        pass\n"
    )


def test_concurrent_fp8_patchers_preserve_both_edits(tmp_path: Path, monkeypatch):
    """Concurrent workers running both fp8.py patchers must not clobber each other."""
    source = tmp_path / "fp8.py"
    source.write_text(_minimal_fp8_source())
    monkeypatch.setattr(patches, "_get_sglang_file", lambda _: str(source))

    original_write = patches._write_and_verify

    def slow_write(file_path, content, sentinel):
        # Widen the read-modify-write window so unlocked workers reliably race.
        time.sleep(0.02)
        original_write(file_path, content, sentinel)

    monkeypatch.setattr(patches, "_write_and_verify", slow_write)

    def worker() -> None:
        patches._patch_sglang_non_gated_fp8_moe()
        patches._patch_sglang_mxfp8_moe_scale_layout()

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(worker) for _ in range(6)]
        for future in futures:
            future.result()

    final = source.read_text()
    assert "w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1" in final
    assert "scale = scale.reshape(num_experts, m, k // 32)" in final
    assert "Restore canonical MXFP8 MoE scales before hot reload." in final
    assert not list(tmp_path.glob("*.tmp"))


def test_fp8_patcher_cannot_write_back_content_read_before_another_patch(
    tmp_path: Path, monkeypatch
):
    """Force the lost-update interleaving the per-file lock exists to prevent."""
    source = tmp_path / "fp8.py"
    source.write_text(_minimal_fp8_source())
    monkeypatch.setattr(patches, "_get_sglang_file", lambda _: str(source))
    original_write = patches._write_and_verify
    non_gated_read = threading.Event()
    scale_written = threading.Event()

    def ordered_write(file_path, content, sentinel):
        if "scale = scale.reshape(num_experts, m, k // 32)" in sentinel:
            original_write(file_path, content, sentinel)
            scale_written.set()
            return
        non_gated_read.set()
        # Unlocked, the scale-layout patch lands here and is then overwritten;
        # locked, it cannot read fp8.py until this write is done.
        scale_written.wait(timeout=0.5)
        original_write(file_path, content, sentinel)

    monkeypatch.setattr(patches, "_write_and_verify", ordered_write)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        non_gated = pool.submit(patches._patch_sglang_non_gated_fp8_moe)
        assert non_gated_read.wait(timeout=5)
        scale_layout = pool.submit(patches._patch_sglang_mxfp8_moe_scale_layout)
        non_gated.result()
        scale_layout.result()

    final = source.read_text()
    assert "w13_num_shards = 2 if layer.moe_runner_config.is_gated else 1" in final
    assert "scale = scale.reshape(num_experts, m, k // 32)" in final
    assert "Restore canonical MXFP8 MoE scales before hot reload." in final


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_already_patched_read_only_install_needs_no_write_access(
    tmp_path: Path, monkeypatch
):
    """A patched install on a read-only filesystem must still start workers."""
    package = tmp_path / "sglang"
    package.mkdir()
    source = package / "fp8.py"
    source.write_text(_minimal_fp8_source())
    monkeypatch.setattr(patches, "_get_sglang_file", lambda _: str(source))
    patchers = (
        patches._patch_sglang_non_gated_fp8_moe,
        patches._patch_sglang_mxfp8_moe_scale_layout,
    )
    for patcher in patchers:
        patcher()
    for lock in package.glob("*.lock"):
        lock.unlink()
    patched = source.read_text()

    source.chmod(0o444)
    package.chmod(0o555)
    try:
        for patcher in patchers:
            patcher()
    finally:
        package.chmod(0o755)
        source.chmod(0o644)

    assert source.read_text() == patched
    assert not list(package.glob("*.lock"))


@pytest.mark.sglang
def test_installed_sglang_patches_preserve_hidden_padding_during_refit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    relative_paths = (
        "srt/models/qwen3.py",
        "srt/models/qwen2.py",
        "srt/layers/quantization/fp8.py",
        "srt/layers/moe/moe_runner/flashinfer_trtllm.py",
        "srt/layers/moe/fused_moe_triton/layer.py",
        "srt/layers/moe/moe_runner/flashinfer_cutedsl.py",
        "srt/layers/quantization/modelopt_quant.py",
    )
    files = {}
    installed_sglang = distribution("sglang")
    for relative_path in relative_paths:
        destination = tmp_path / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            installed_sglang.locate_file(f"sglang/{relative_path}"), destination
        )
        files[relative_path] = destination
    monkeypatch.setattr(patches, "_get_sglang_file", lambda path: str(files[path]))

    patchers = (
        patches._patch_sglang_qwen_mxfp8_inputs,
        patches._patch_sglang_non_gated_fp8_moe,
        patches._patch_sglang_mxfp8_moe_scale_layout,
        patches._patch_sglang_mxfp8_moe_hidden_size,
        patches._patch_sglang_nvfp4_cutedsl_refit_padding,
        patches._patch_sglang_nvfp4_cutedsl_refit_scales,
    )
    for patcher in patchers:
        patcher()
    patched_sources = {path: path.read_bytes() for path in files.values()}
    for patcher in patchers:
        patcher()
    assert {path: path.read_bytes() for path in files.values()} == patched_sources

    helper_names = {
        "_pad_mxfp8_moe_hidden_size_for_flashinfer_trtllm",
        "_narrow_mxfp8_hidden_padding_for_load",
    }
    helpers = []
    for path in files.values():
        tree = ast.parse(path.read_text())
        helpers.extend(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name in helper_names
        )
    assert {helper.name for helper in helpers} == helper_names
    namespace = {"torch": torch, "logger": patches.logger}
    exec(
        compile(ast.Module(body=helpers, type_ignores=[]), "<helpers>", "exec"),
        namespace,
    )

    original = (
        torch.full((2, 32, 2688), 0.5, dtype=torch.bfloat16),
        torch.full((2, 32, 84), 120, dtype=torch.uint8),
        torch.full((2, 2688, 32), 0.25, dtype=torch.bfloat16),
        torch.full((2, 2688, 1), 121, dtype=torch.uint8),
    )
    pad = namespace["_pad_mxfp8_moe_hidden_size_for_flashinfer_trtllm"]
    *padded, hidden_size = pad(*original)
    assert hidden_size == 2816
    loader = SimpleNamespace(
        use_flashinfer_trtllm_moe=True, quant_method=SimpleNamespace(use_mxfp8=True)
    )
    narrow = namespace["_narrow_mxfp8_hidden_padding_for_load"]
    for source, target, shard_id in zip(original, padded, ("w1", "w1", "w2", "w2")):
        pointer = target.data_ptr()
        for value in (2, 3):
            loaded = torch.full_like(source[0], value)
            view, loaded = narrow(loader, target[0], loaded, shard_id)
            view.copy_(loaded)
            assert target.data_ptr() == pointer
            torch.testing.assert_close(view, loaded, rtol=0, atol=0)
            padding = (
                target[0, :, source.shape[2] :]
                if shard_id == "w1"
                else target[0, source.shape[1] :, :]
            )
            assert torch.all(padding == (1 if source.dtype == torch.uint8 else 0))
        torch.testing.assert_close(
            target[1, : source.shape[1], : source.shape[2]], source[1], rtol=0, atol=0
        )
