# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import os
import tempfile
import time
from collections.abc import Iterator
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import ray
import torch
import torch.nn as nn

from nemo_rl.algorithms.utils import get_tokenizer
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import RayVirtualCluster
from nemo_rl.models.generation import configure_generation_config
from nemo_rl.models.policy.lm_policy import Policy
from tests.unit.models.policy.test_megatron_worker import create_megatron_test_config
from tests.unit.test_utils import SimpleLossFn

pytestmark = pytest.mark.mcore

_MODELOPT_AVAILABLE = False
try:
    import modelopt.torch.quantization as mtq  # noqa: F401

    _MODELOPT_AVAILABLE = True
except ImportError:
    pass

_WORKER_IMPORTABLE = False
if _MODELOPT_AVAILABLE:
    try:
        from modelopt.torch.quantization.nn.modules.quant_module import QuantModule
        from modelopt.torch.quantization.nn.modules.tensor_quantizer import (
            TensorQuantizer,
        )

        from nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker import (
            MegatronQuantPolicyWorker,
        )

        _WORKER_IMPORTABLE = True
    except ImportError:
        pass

_CUDA_AVAILABLE = torch.cuda.is_available()

requires_quant = pytest.mark.skipif(
    not (_CUDA_AVAILABLE and _MODELOPT_AVAILABLE),
    reason="Requires CUDA + modelopt for FP8 quantization",
)

requires_weight_folding = pytest.mark.skipif(
    not _WORKER_IMPORTABLE,
    reason="Requires modelopt + megatron deps for weight folding tests",
)

_VOCAB_SIZE = 32000
_BATCH_SIZE = 8
_NUM_GPUS = 2
_NVFP4_A16_RECIPE = (
    Path(__file__).resolve().parents[4]
    / "examples/modelopt/quant_configs/nvfp4_a16_mlp_only.yaml"
).as_posix()


class _FakeModelOptBridge:
    def __init__(self):
        self.calls = []
        self.plan = SimpleNamespace(
            conversion_tasks=["export-task"],
            quantization_config={"quant_method": "modelopt", "quant_algo": "FP8"},
        )

    def build_hf_modelopt_export_plan(self, *args, **kwargs):
        self.calls.append(("plan", args, kwargs))
        return self.plan

    def export_hf_weight_groups_modelopt(self, *args, **kwargs):
        self.calls.append(("export_groups", args, kwargs))
        yield (("model.layers.0.mlp.down_proj.weight", torch.ones(2, 2)),)


def _make_real_quant_worker():
    worker_cls = MegatronQuantPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.cfg = {
        "quant_cfg": _NVFP4_A16_RECIPE,
        "generation": {
            "backend": "vllm",
            "real_quant": True,
            "real_quant_export_cpu_offload": True,
            "real_quant_refit_sync_every": 1,
            "vllm_cfg": {"kv_cache_dtype": "auto"},
        },
    }
    worker.model = torch.nn.Module()
    worker.draft_model = None
    worker.refit_conversion_tasks = [
        SimpleNamespace(
            global_param_name="decoder.layers.0.mlp.linear_fc2.weight",
            mapping=SimpleNamespace(hf_param="model.layers.0.mlp.down_proj.weight"),
        )
    ]
    worker.megatron_bridge = _FakeModelOptBridge()
    worker.rank = 0
    worker._real_quant_refit_sync_group = None
    return worker


@requires_weight_folding
def test_modelopt_policy_worker_uses_real_quant_refit_timeout(monkeypatch):
    from nemo_rl.modelopt.models.policy.workers import megatron_quant_policy_worker

    events = []

    class FakeSocket:
        def setsockopt(self, option, value):
            events.append(("setsockopt", option, value))

        def bind(self, address):
            events.append(("bind", address))

    class FakeContext:
        def socket(self, socket_type):
            events.append(("socket", socket_type))
            return FakeSocket()

    worker_cls = MegatronQuantPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.cfg = {}
    worker._use_real_quant_refit = lambda: True
    worker.get_zmq_address = lambda: "ipc:///tmp/modelopt-test.sock"
    monkeypatch.setattr(megatron_quant_policy_worker.zmq, "Context", FakeContext)

    worker.maybe_init_zmq()

    timeout = megatron_quant_policy_worker.MODELOPT_REAL_QUANT_REFIT_TIMEOUT_MS
    assert events == [
        ("socket", megatron_quant_policy_worker.zmq.REQ),
        ("setsockopt", megatron_quant_policy_worker.zmq.SNDTIMEO, 120_000),
        ("setsockopt", megatron_quant_policy_worker.zmq.RCVTIMEO, 120_000),
        ("setsockopt", megatron_quant_policy_worker.zmq.LINGER, 0),
        ("bind", "ipc:///tmp/modelopt-test.sock"),
        ("setsockopt", megatron_quant_policy_worker.zmq.SNDTIMEO, timeout),
        ("setsockopt", megatron_quant_policy_worker.zmq.RCVTIMEO, timeout),
    ]


def create_quant_megatron_test_config(model_name, tp=1, pp=1, precision="float32"):
    """Wrap the base Megatron test config with quantization fields."""
    config = create_megatron_test_config(
        model_name=model_name, tp=tp, pp=pp, precision=precision
    )
    config["quant_cfg"] = "FP8_DEFAULT_CFG"
    config["quant_calib_size"] = 1
    config["quant_calib_data"] = "random"
    config["quant_batch_size"] = 1
    config["quant_sequence_length"] = 128
    return config


@requires_weight_folding
def test_modelopt_layer_spec_config_selects_layer_specs():
    from functools import partial

    from megatron.bridge.models.gpt_provider import transformer_engine_layer_spec
    from megatron.bridge.models.mamba.mamba_provider import (
        modelopt_mamba_stack_spec,
        transformer_engine_mamba_stack_spec,
    )
    from megatron.core.post_training.modelopt.gpt.model_specs import (
        get_gpt_modelopt_spec,
    )

    from nemo_rl.modelopt.models.policy.workers.utils import (
        get_quantization_layer_spec,
        get_quantization_mamba_stack_spec,
    )

    assert get_quantization_layer_spec(True) is transformer_engine_layer_spec
    assert (
        get_quantization_mamba_stack_spec(True) is transformer_engine_mamba_stack_spec
    )

    layer_spec = get_quantization_layer_spec(False)
    assert isinstance(layer_spec, partial)
    assert layer_spec.func is get_gpt_modelopt_spec
    assert get_quantization_mamba_stack_spec(False) is modelopt_mamba_stack_spec


@requires_weight_folding
def test_quantization_model_specs_support_hybrid_and_legacy_mamba_providers():
    from nemo_rl.modelopt.models.policy.workers.megatron_quant_policy_worker import (
        _set_quantization_model_specs,
    )
    from nemo_rl.modelopt.models.policy.workers.utils import (
        get_quantization_layer_spec,
        get_quantization_mamba_stack_spec,
    )

    hybrid_config = SimpleNamespace(hybrid_stack_spec=None)
    _set_quantization_model_specs(hybrid_config, True)
    assert hybrid_config.transformer_layer_spec is get_quantization_layer_spec(True)
    assert hybrid_config.hybrid_stack_spec is get_quantization_mamba_stack_spec(True)

    legacy_config = SimpleNamespace(mamba_stack_spec=None)
    _set_quantization_model_specs(legacy_config, False)
    assert (
        legacy_config.transformer_layer_spec.func
        is get_quantization_layer_spec(False).func
    )
    assert legacy_config.mamba_stack_spec is get_quantization_mamba_stack_spec(False)


@requires_weight_folding
def test_warns_when_other_quantized_startup_caches_exist(tmp_path, monkeypatch):
    from nemo_rl.modelopt.models.policy.workers import megatron_quant_policy_worker

    base_path = tmp_path / "model"
    selected_path = tmp_path / "model_modelopt_selected"
    old_hashed_path = tmp_path / "model_modelopt_old"
    legacy_path = tmp_path / "model_quantized"
    invalid_path = tmp_path / "model_modelopt_invalid"
    for cache_path in (old_hashed_path, legacy_path, invalid_path):
        (cache_path / "iter_0000000").mkdir(parents=True)

    monkeypatch.setattr(
        megatron_quant_policy_worker,
        "has_modelopt_state",
        lambda path: "invalid" not in path,
    )

    with pytest.warns(
        UserWarning,
        match=r"checkpointing\.checkpoint_dir",
    ) as warning_records:
        megatron_quant_policy_worker._warn_if_other_quant_checkpoint_caches(
            base_path.as_posix(),
            selected_path.as_posix(),
        )

    message = str(warning_records[0].message)
    assert old_hashed_path.as_posix() in message
    assert legacy_path.as_posix() in message
    assert invalid_path.as_posix() not in message


@requires_weight_folding
def test_real_quant_refit_detection_requires_vllm_and_flag():
    worker = _make_real_quant_worker()

    assert worker._use_real_quant_refit()

    worker.cfg["generation"]["real_quant"] = False
    assert not worker._use_real_quant_refit()

    worker.cfg["generation"]["real_quant"] = True
    worker.cfg["generation"]["backend"] = "megatron"
    assert not worker._use_real_quant_refit()


@requires_weight_folding
@pytest.mark.parametrize("generation", [{}, {"generation": None}])
def test_training_only_quant_worker_does_not_initialize_refit(
    monkeypatch: pytest.MonkeyPatch, generation: dict
) -> None:
    from nemo_rl.modelopt.models.policy.workers import megatron_quant_policy_worker

    worker_cls = MegatronQuantPolicyWorker.__ray_metadata__.modified_class
    config = {
        "quant_cfg": _NVFP4_A16_RECIPE,
        "megatron_cfg": {"gradient_accumulation_fusion": False},
        **generation,
    }
    monkeypatch.setenv("ENABLE_BRIDGE_QUANT_MAPPING", "1")
    monkeypatch.setattr(worker_cls, "_patch_validate_model_paths", lambda _self: None)
    monkeypatch.setattr(
        worker_cls, "_patch_setup_model_and_optimizer", lambda _self: None
    )
    monkeypatch.setattr(
        megatron_quant_policy_worker.MegatronPolicyWorkerImpl,
        "__init__",
        lambda self, config: setattr(self, "cfg", config),
    )
    monkeypatch.setattr(
        megatron_quant_policy_worker, "get_quantization_layer_spec", lambda _: None
    )
    monkeypatch.setattr(
        megatron_quant_policy_worker,
        "get_quantization_mamba_stack_spec",
        lambda _: None,
    )
    new_group = MagicMock()
    get_world_size = MagicMock()
    monkeypatch.setattr(torch.distributed, "new_group", new_group)
    monkeypatch.setattr(torch.distributed, "get_world_size", get_world_size)

    worker = worker_cls(config)

    assert not worker._use_real_quant_refit()
    assert worker._real_quant_refit_sync_group is None
    new_group.assert_not_called()
    get_world_size.assert_not_called()


def test_policy_requires_real_quant_config_agreement():
    policy = object.__new__(Policy)
    policy.run_all_workers_single_data = lambda _method: [
        {"quant_method": "modelopt", "quant_algo": "FP8"},
        {"quant_method": "modelopt", "quant_algo": "NVFP4"},
    ]

    with pytest.raises(RuntimeError, match="different real-quant configs"):
        policy.get_real_quantization_config()


@requires_weight_folding
def test_real_quant_config_and_stream_reuse_one_megatron_bridge_plan():
    worker = _make_real_quant_worker()
    assert (
        worker._build_refit_conversion_tasks()
        is worker.megatron_bridge.plan.conversion_tasks
    )

    config = worker.get_real_quantization_config()
    config["quant_algo"] = "modified"
    output = list(worker._iter_real_quant_refit_params())

    assert worker.get_real_quantization_config()["quant_algo"] == "FP8"
    assert output[0][0] == "model.layers.0.mlp.down_proj.weight"
    assert worker.megatron_bridge.calls[0] == (
        "plan",
        ([worker.model],),
        {},
    )
    _, args, kwargs = worker.megatron_bridge.calls[1]
    assert args == ([worker.model],)
    assert kwargs["cpu"] is True
    assert kwargs["show_progress"] is False
    assert kwargs["export_plan"] is worker.megatron_bridge.plan
    assert (
        len([call for call in worker.megatron_bridge.calls if call[0] == "plan"]) == 1
    )


@requires_weight_folding
@pytest.mark.parametrize("planning_error", [False, True])
def test_real_quant_plan_detaches_and_restores_draft(monkeypatch, planning_error):
    worker = _make_real_quant_worker()
    worker.model = nn.Linear(4, 4)
    draft = nn.Linear(4, 4)
    worker.model.draft_model = draft
    build_plan = worker.megatron_bridge.build_hf_modelopt_export_plan

    def plan_without_draft(model):
        assert not hasattr(model[0], "draft_model")
        if planning_error:
            raise ValueError("invalid quantization")
        return build_plan(model)

    monkeypatch.setattr(
        worker.megatron_bridge, "build_hf_modelopt_export_plan", plan_without_draft
    )
    if planning_error:
        with pytest.raises(ValueError, match="invalid quantization"):
            worker._build_refit_conversion_tasks()
        assert getattr(worker, "_modelopt_export_plan", None) is None
    else:
        assert (
            worker._build_refit_conversion_tasks()
            is worker.megatron_bridge.plan.conversion_tasks
        )
    assert worker.model.draft_model is draft


@requires_weight_folding
def test_fake_quant_refit_excludes_weight_quantizers_before_mapping_validation():
    from unittest.mock import MagicMock

    worker = _make_real_quant_worker()
    worker.cfg["generation"]["real_quant"] = False
    worker.fp8_cfg = None
    tasks = worker.refit_conversion_tasks
    worker.megatron_bridge.get_conversion_tasks = MagicMock(return_value=[None, *tasks])

    assert worker._build_refit_conversion_tasks() == tasks
    worker.megatron_bridge.get_conversion_tasks.assert_called_once_with(
        [worker.model], exclude_param_patterns=("*weight_quantizer*",)
    )
    assert not worker.megatron_bridge.calls


@requires_weight_folding
def test_iter_real_quant_refit_params_can_keep_export_on_gpu() -> None:
    worker = _make_real_quant_worker()
    worker.cfg["generation"]["real_quant_export_cpu_offload"] = False

    list(worker._iter_real_quant_refit_params())

    _, _, kwargs = worker.megatron_bridge.calls[-1]
    assert kwargs["cpu"] is False


@pytest.mark.parametrize("quant_mode", ["w4a16_nvfp4", "nvfp4"])
@requires_quant
@requires_weight_folding
def test_modelopt_real_quant_cpu_and_gpu_exports_are_byte_identical(
    quant_mode: str,
) -> None:
    # Megatron Bridge is an optional dependency needed only by this CUDA test.
    from megatron.bridge.models.conversion.model_bridge import HFWeightTuple
    from modelopt.torch.export import (
        capture_quantized_weight_export_state,
        export_quantized_weight_tensors,
    )

    generator = torch.Generator(device="cuda").manual_seed(42)
    source = torch.randn(
        (32, 32),
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    layer = torch.nn.Linear(32, 32, bias=False, device="cuda", dtype=torch.bfloat16)
    layer.weight.data.copy_(source)
    layer = mtq.quantize(
        layer,
        deepcopy(mtq.NVFP4_DEFAULT_CFG),
        lambda model: model(
            torch.full((1, 32), 2.0, device="cuda", dtype=torch.bfloat16)
        ),
    )
    if quant_mode == "w4a16_nvfp4":
        mtq.disable_quantizer(layer, "*input_quantizer")
    state = capture_quantized_weight_export_state(layer, cpu=False)

    def export_hook(
        name: str,
        tensor: torch.Tensor,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        prefix = name.removesuffix(".weight")
        for relative_name, exported_tensor in export_quantized_weight_tensors(
            tensor, state, tensor.dtype
        ).items():
            yield f"{prefix}.{relative_name}", exported_tensor

    weight = HFWeightTuple("model.layers.0.mlp.down_proj.weight", layer.weight)
    cpu_export = list(weight.iter_finalized(cpu=True, export_hook=export_hook))
    gpu_export = list(weight.iter_finalized(cpu=False, export_hook=export_hook))

    assert [name for name, _ in cpu_export] == [name for name, _ in gpu_export]
    expected = {"weight", "weight_scale", "weight_scale_2"}
    if quant_mode == "nvfp4":
        expected.add("input_scale")
    assert {name for name, _ in cpu_export} == {
        f"model.layers.0.mlp.down_proj.{suffix}" for suffix in expected
    }
    for (_, cpu_tensor), (_, gpu_tensor) in zip(cpu_export, gpu_export, strict=True):
        assert cpu_tensor.device.type == "cpu"
        assert gpu_tensor.device.type == "cuda"
        assert cpu_tensor.shape == gpu_tensor.shape
        assert cpu_tensor.dtype == gpu_tensor.dtype
        assert torch.equal(
            cpu_tensor.contiguous().reshape(-1).view(torch.uint8),
            gpu_tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu(),
        )


@requires_weight_folding
def test_real_quant_config_rejects_non_auto_kv_cache():
    worker = _make_real_quant_worker()
    worker.cfg["generation"]["vllm_cfg"]["kv_cache_dtype"] = "fp8"

    with pytest.raises(ValueError, match="kv_cache_dtype=auto"):
        worker.get_real_quantization_config()


@requires_weight_folding
def test_real_quant_config_rejects_quantizers_the_export_drops():
    from modelopt.torch.quantization.nn import TensorQuantizer

    worker = _make_real_quant_worker()
    worker.model.k_bmm_quantizer = TensorQuantizer()

    with pytest.raises(RuntimeError, match="k_bmm_quantizer"):
        worker.get_real_quantization_config()
    assert worker.megatron_bridge.calls == []


@requires_weight_folding
def test_real_quant_refit_rejects_kv_scales():
    worker = _make_real_quant_worker()

    with pytest.raises(ValueError, match="does not support KV-cache scale sync"):
        list(worker._iter_real_quant_refit_params({"scale": 1.0}))


@requires_weight_folding
def test_ddp_hook_iteration_hides_grouped_quantizer_containers() -> None:
    from megatron.core.distributed import DistributedDataParallel
    from modelopt.torch.quantization.nn import AnyQuantizer, GroupedQuantizer
    from modelopt.torch.quantization.nn.modules.tensor_quantizer import TensorQuantizer

    module = nn.Linear(4, 4)
    module.weight_quantizer = GroupedQuantizer(TensorQuantizer(), TensorQuantizer())
    ddp = object.__new__(DistributedDataParallel)
    nn.Module.__init__(ddp)
    ddp.module = module
    worker = _make_real_quant_worker()
    worker.model = ddp
    original = module.named_modules

    with worker.hide_quantizers():
        assert list(module.named_modules()) == [("", module)]

    assert module.named_modules == original
    assert any(isinstance(item, AnyQuantizer) for item in module.modules())


@requires_weight_folding
def test_iter_params_with_optional_kv_scales_uses_real_quant_export(monkeypatch):
    worker = _make_real_quant_worker()
    monkeypatch.setattr(
        worker,
        "_iter_real_quant_refit_params",
        lambda kv_scales=None, *, include_draft=True: iter(
            [("real.weight", torch.ones(1))]
        ),
    )

    with pytest.raises(NotImplementedError, match="filtered conversion tasks"):
        list(worker._iter_params_with_optional_kv_scales(conversion_tasks=[]))

    output = list(worker._iter_params_with_optional_kv_scales(include_draft=False))

    assert output[0][0] == "real.weight"
    torch.testing.assert_close(output[0][1], torch.ones(1))


@requires_weight_folding
def test_real_quant_refit_yields_draft_weights_last(monkeypatch):
    worker = _make_real_quant_worker()
    # Stub the export groups, not _iter_real_quant_refit_params: that helper is
    # the one that appends the draft, so it is the code under test.
    monkeypatch.setattr(
        worker,
        "_iter_real_quant_refit_groups",
        lambda kv_scales=None: iter(
            [(("real.weight", torch.ones(1)), ("k_scale", torch.ones(1)))]
        ),
    )
    monkeypatch.setattr(
        worker,
        "_draft_weights_for_refit",
        lambda metadata_only=False: iter([("draft.fc.weight", torch.zeros(1))]),
    )

    with_draft = [name for name, _ in worker._iter_params_with_optional_kv_scales()]
    without_draft = [
        name
        for name, _ in worker._iter_params_with_optional_kv_scales(include_draft=False)
    ]

    assert with_draft == ["real.weight", "k_scale", "draft.fc.weight"]
    assert without_draft == ["real.weight", "k_scale"]


@requires_weight_folding
def test_iter_params_with_optional_kv_scales_exports_input_amax(monkeypatch):
    from nemo_rl.modelopt.models.policy.workers import megatron_quant_policy_worker
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    class FakeTensorQuantizer:
        def __init__(self, amax):
            self.is_enabled = True
            self._amax = amax

    class FakeQuantModule:
        def __init__(self):
            self.input_quantizer = FakeTensorQuantizer(torch.tensor([3.0]))

    worker_cls = MegatronQuantPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.cfg = {"generation": {"backend": "vllm", "quant_cfg": "FP8_DEFAULT_CFG"}}
    worker.rank = 0
    worker.draft_model = None
    worker.refit_conversion_tasks = [
        SimpleNamespace(
            param_name="decoder.layers.0.mlp.linear_fc2.weight",
            global_param_name="decoder.layers.0.mlp.linear_fc2.weight",
            param_weight=torch.ones(2, 2),
            megatron_module=FakeQuantModule(),
            mapping=SimpleNamespace(
                hf_param="model.layers.0.mlp.down_proj.weight",
            ),
        )
    ]

    monkeypatch.setattr(
        megatron_quant_policy_worker,
        "TensorQuantizer",
        FakeTensorQuantizer,
    )
    selected_tasks = worker.refit_conversion_tasks.copy()
    worker.refit_conversion_tasks.append(
        SimpleNamespace(
            param_name="unselected.weight",
            global_param_name="unselected.weight",
            param_weight=torch.ones(2, 2),
            megatron_module=FakeQuantModule(),
            mapping=SimpleNamespace(hf_param="unselected.weight"),
        )
    )

    def export_selected(
        self, kv_scales=None, conversion_tasks=None, include_draft=True
    ):
        assert conversion_tasks == selected_tasks
        assert not include_draft
        assert len(self.refit_conversion_tasks) == 2
        return iter([("model.layers.0.mlp.down_proj.weight", torch.ones(2, 2))])

    monkeypatch.setattr(
        MegatronPolicyWorkerImpl,
        "_iter_params_with_optional_kv_scales",
        export_selected,
    )

    output = list(
        worker._iter_params_with_optional_kv_scales(
            conversion_tasks=selected_tasks, include_draft=False
        )
    )

    assert [name for name, _ in output] == [
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.mlp.down_proj.input_quantizer._amax",
    ]
    torch.testing.assert_close(output[1][1], torch.tensor([3.0]))

    # Draft weights follow the input amax params so the live order matches
    # the prepared refit metadata.
    monkeypatch.setattr(
        worker,
        "_draft_weights_for_refit",
        lambda metadata_only=False: iter([("draft.fc.weight", torch.zeros(1))]),
    )
    assert [
        name
        for name, _ in worker._iter_params_with_optional_kv_scales(
            conversion_tasks=selected_tasks
        )
    ] == [
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.mlp.down_proj.input_quantizer._amax",
        "draft.fc.weight",
    ]


@requires_weight_folding
def test_fake_quant_refit_stream_order_matches_prepared_metadata(monkeypatch):
    """Collective refit unpacks in metadata order, so the live stream must match it."""
    from nemo_rl.modelopt.models.policy.workers import megatron_quant_policy_worker
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    class FakeTensorQuantizer:
        def __init__(self, amax):
            self.is_enabled = True
            self._amax = amax

    class FakeQuantModule:
        def __init__(self):
            self.input_quantizer = FakeTensorQuantizer(torch.tensor([3.0]))

    worker_cls = MegatronQuantPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.cfg = {"generation": {"backend": "vllm", "quant_cfg": "FP8_DEFAULT_CFG"}}
    worker.rank = 0
    worker._refit_prequant_names = set()
    worker.refit_conversion_tasks = [
        SimpleNamespace(
            param_name="decoder.layers.0.mlp.linear_fc2.weight",
            global_param_name="decoder.layers.0.mlp.linear_fc2.weight",
            param_weight=torch.ones(2, 2),
            megatron_module=FakeQuantModule(),
            mapping=SimpleNamespace(hf_param="model.layers.0.mlp.down_proj.weight"),
        )
    ]
    monkeypatch.setattr(
        megatron_quant_policy_worker, "TensorQuantizer", FakeTensorQuantizer
    )
    monkeypatch.setattr(worker, "_calculate_refit_param_info", lambda: {})

    def export(self, kv_scales=None, conversion_tasks=None, include_draft=True):
        yield "model.layers.0.mlp.down_proj.weight", torch.ones(2, 2)
        if include_draft:
            yield from self._draft_weights_for_refit()

    monkeypatch.setattr(
        MegatronPolicyWorkerImpl, "_iter_params_with_optional_kv_scales", export
    )
    monkeypatch.setattr(
        worker,
        "_draft_weights_for_refit",
        lambda metadata_only=False: iter([("draft.fc.weight", torch.zeros(5))]),
    )

    metadata = list(worker._prepare_source_refit_info())
    live = [name for name, _ in worker._iter_params_with_optional_kv_scales()]

    assert live == metadata


@requires_weight_folding
def test_folded_quantizer_error_includes_parameter_name(monkeypatch):
    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    class FailingQuantizer:
        def __call__(self, _weight):
            raise ValueError("invalid quantizer state")

    worker_cls = MegatronQuantPolicyWorker.__ray_metadata__.modified_class
    worker = object.__new__(worker_cls)
    worker.cfg = {
        "generation": {
            "backend": "vllm",
            "quant_cfg": "FP8_DEFAULT_CFG",
            "real_quant": False,
        }
    }
    worker.rank = 0
    worker.draft_model = None
    task = SimpleNamespace(
        param_name="decoder.layers.0.mlp.linear_fc2.weight",
        global_param_name="decoder.layers.0.mlp.linear_fc2.weight",
        param_weight=torch.ones(2, 2),
        megatron_module=object(),
        mapping=SimpleNamespace(hf_param="model.layers.0.mlp.down_proj.weight"),
    )
    worker.refit_conversion_tasks = [task]

    monkeypatch.setattr(
        worker,
        "_find_weight_quantizer",
        lambda *_args: FailingQuantizer(),
    )

    def access_refit_task_weights(
        self, kv_scales=None, conversion_tasks=None, include_draft=True
    ):
        for refit_task in conversion_tasks:
            yield refit_task.param_name, refit_task.param_weight

    monkeypatch.setattr(
        MegatronPolicyWorkerImpl,
        "_iter_params_with_optional_kv_scales",
        access_refit_task_weights,
    )

    with pytest.raises(RuntimeError) as exc_info:
        list(worker._iter_params_with_optional_kv_scales())

    assert (
        "Failed to apply weight quantizer for param "
        "'decoder.layers.0.mlp.linear_fc2.weight'"
    ) in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert str(exc_info.value.__cause__) == "invalid quantizer state"
    assert worker.refit_conversion_tasks == [task]


@requires_weight_folding
def test_real_quant_refit_rendezvouses_between_materialized_groups(monkeypatch):
    from nemo_rl.modelopt.models.policy.workers import megatron_quant_policy_worker

    worker = _make_real_quant_worker()
    worker._real_quant_refit_sync_group = object()
    events = []

    monkeypatch.setattr(
        megatron_quant_policy_worker.torch.distributed,
        "monitored_barrier",
        lambda **kwargs: events.append(("barrier", kwargs)),
    )

    def export_groups(*args, **kwargs):
        events.append(("export", "group_0"))
        yield (
            ("model.layers.0.mlp.down_proj.weight", torch.ones(2, 2)),
            ("model.layers.0.mlp.down_proj.weight_scale", torch.ones(1)),
        )
        events.append(("export", "empty_group"))
        yield ()
        events.append(("export", "group_2"))
        yield (("model.layers.1.mlp.down_proj.weight", torch.ones(2, 2)),)

    worker.megatron_bridge.export_hf_weight_groups_modelopt = export_groups
    params = iter(worker._iter_real_quant_refit_params())

    assert next(params)[0] == "model.layers.0.mlp.down_proj.weight"
    events.append(("consumer_pause", None))
    assert next(params)[0] == "model.layers.0.mlp.down_proj.weight_scale"
    assert next(params)[0] == "model.layers.1.mlp.down_proj.weight"
    assert list(params) == []

    assert [event[0] for event in events] == [
        "barrier",
        "export",
        "consumer_pause",
        "barrier",
        "export",
        "barrier",
        "export",
        "barrier",
    ]
    barrier_kwargs = [event[1] for event in events if event[0] == "barrier"]
    assert (
        barrier_kwargs
        == [
            {
                "group": worker._real_quant_refit_sync_group,
                "timeout": megatron_quant_policy_worker.timedelta(
                    milliseconds=megatron_quant_policy_worker.MODELOPT_REAL_QUANT_REFIT_TIMEOUT_MS
                ),
                "wait_all_ranks": True,
            }
        ]
        * 4
    )


@requires_weight_folding
def test_real_quant_refit_sync_every_bounds_rendezvous(monkeypatch):
    from nemo_rl.modelopt.models.policy.workers import megatron_quant_policy_worker

    worker = _make_real_quant_worker()
    worker.cfg["generation"]["real_quant_refit_sync_every"] = 2
    worker._real_quant_refit_sync_group = object()
    events = []

    monkeypatch.setattr(
        megatron_quant_policy_worker.torch.distributed,
        "monitored_barrier",
        lambda **kwargs: events.append("barrier"),
    )

    def export_groups(*args, **kwargs):
        for i in range(3):
            events.append(f"export_{i}")
            yield ((f"model.layers.{i}.mlp.down_proj.weight", torch.ones(2, 2)),)

    worker.megatron_bridge.export_hf_weight_groups_modelopt = export_groups
    names = [name for name, _ in worker._iter_real_quant_refit_params()]

    assert names == [f"model.layers.{i}.mlp.down_proj.weight" for i in range(3)]
    # Requests 0 and 2 rendezvous; request 3 ends the stream and always does.
    assert events == [
        "barrier",
        "export_0",
        "export_1",
        "barrier",
        "export_2",
        "barrier",
    ]


@requires_weight_folding
def test_real_quant_refit_sync_every_aligned_end_syncs_once(monkeypatch):
    from nemo_rl.modelopt.models.policy.workers import megatron_quant_policy_worker

    worker = _make_real_quant_worker()
    worker.cfg["generation"]["real_quant_refit_sync_every"] = 2
    worker._real_quant_refit_sync_group = object()
    events = []

    monkeypatch.setattr(
        megatron_quant_policy_worker.torch.distributed,
        "monitored_barrier",
        lambda **kwargs: events.append("barrier"),
    )

    def export_groups(*args, **kwargs):
        for i in range(2):
            events.append(f"export_{i}")
            yield ((f"model.layers.{i}.mlp.down_proj.weight", torch.ones(2, 2)),)

    worker.megatron_bridge.export_hf_weight_groups_modelopt = export_groups
    list(worker._iter_real_quant_refit_params())

    assert events == ["barrier", "export_0", "export_1", "barrier"]


def _distributed_refit_group_rendezvous_worker(rank, world_size, init_file):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=10),
    )
    try:
        tp_groups = (
            torch.distributed.new_group(ranks=[0, 1], backend="gloo"),
            torch.distributed.new_group(ranks=[2, 3], backend="gloo"),
        )
        tp_group = tp_groups[rank // 2]
        timestamps = {}

        class DistributedFakeBridge(_FakeModelOptBridge):
            def export_hf_weight_groups_modelopt(self, *args, **kwargs):
                if rank == 2:
                    time.sleep(0.2)
                torch.distributed.barrier(group=tp_group)
                yield ((f"rank_{rank}.epoch_0", torch.ones(1)),)
                timestamps["epoch_1_enter"] = time.monotonic()
                torch.distributed.barrier(group=tp_group)
                yield ((f"rank_{rank}.epoch_1", torch.ones(1)),)

        worker = _make_real_quant_worker()
        worker.megatron_bridge = DistributedFakeBridge()
        worker._real_quant_refit_sync_group = torch.distributed.group.WORLD
        params = iter(worker._iter_real_quant_refit_params())

        assert next(params)[0] == f"rank_{rank}.epoch_0"
        if rank == 0:
            time.sleep(0.4)
        timestamps["epoch_0_drained"] = time.monotonic()
        assert next(params)[0] == f"rank_{rank}.epoch_1"
        assert list(params) == []

        gathered = [None] * world_size
        torch.distributed.all_gather_object(gathered, timestamps)
        if rank == 0:
            assert min(item["epoch_1_enter"] for item in gathered) >= max(
                item["epoch_0_drained"] for item in gathered
            )
    finally:
        torch.distributed.destroy_process_group()


@requires_weight_folding
@pytest.mark.timeout(60)
def test_four_rank_refit_group_rendezvous_blocks_cross_tp_skew(tmp_path):
    torch.multiprocessing.spawn(
        _distributed_refit_group_rendezvous_worker,
        args=(4, str(tmp_path / "refit-group-rendezvous")),
        nprocs=4,
        join=True,
    )


@requires_weight_folding
def test_stream_weights_via_ipc_zmq_does_not_move_without_real_quant(monkeypatch):
    from nemo_rl.models.policy import utils as policy_utils

    worker = _make_real_quant_worker()
    worker.cfg["generation"]["real_quant"] = False
    worker.zmq_socket = object()
    calls = []

    monkeypatch.setattr(worker, "maybe_init_zmq", lambda: calls.append("init_zmq"))

    def fail_move_model(*args, **kwargs):
        raise AssertionError("stream_weights_via_ipc_zmq should not move the model")

    monkeypatch.setattr(worker, "move_model", fail_move_model)
    monkeypatch.setattr(
        worker,
        "_iter_params_with_optional_kv_scales",
        lambda kv_scales=None: iter([("model.weight", torch.ones(1))]),
    )

    def fake_stream_weights_via_ipc_zmq_impl(**kwargs):
        calls.append(kwargs)
        params = list(kwargs["params_generator"])
        assert params[0][0] == "model.weight"
        torch.testing.assert_close(params[0][1], torch.ones(1))

    monkeypatch.setattr(
        policy_utils,
        "stream_weights_via_ipc_zmq_impl",
        fake_stream_weights_via_ipc_zmq_impl,
    )

    worker.stream_weights_via_ipc_zmq(buffer_size_bytes=123, kv_scales={"scale": 1.0})

    assert calls[0] == "init_zmq"
    assert calls[1]["buffer_size_bytes"] == 123
    assert calls[1]["zmq_socket"] is worker.zmq_socket
    assert calls[1]["rank"] == 0


@requires_weight_folding
def test_real_quant_ipc_stream_preserves_and_drains_export_groups(monkeypatch):
    from nemo_rl.models.policy import utils as policy_utils

    worker = _make_real_quant_worker()
    worker.zmq_socket = object()
    calls = []
    groups = (("model.weight", torch.ones(1)),)

    monkeypatch.setattr(worker, "maybe_init_zmq", lambda: calls.append("init_zmq"))

    def fail_move_model(*args, **kwargs):
        raise AssertionError("real-quant IPC refit should not move the model")

    monkeypatch.setattr(worker, "move_model", fail_move_model)
    monkeypatch.setattr(
        worker,
        "_iter_real_quant_refit_groups",
        lambda kv_scales=None: iter([groups]),
    )

    def fake_stream_weights_via_ipc_zmq_impl(**kwargs):
        calls.append(kwargs)
        assert list(kwargs["params_generator"]) == [groups]

    monkeypatch.setattr(
        policy_utils,
        "stream_weights_via_ipc_zmq_impl",
        fake_stream_weights_via_ipc_zmq_impl,
    )

    worker.stream_weights_via_ipc_zmq(buffer_size_bytes=123)

    assert calls[0] == "init_zmq"
    assert calls[1]["drain_between_groups"] is True
    assert calls[1]["buffer_size_bytes"] == 123
    assert calls[1]["zmq_socket"] is worker.zmq_socket
    assert calls[1]["rank"] == 0


def _make_cluster(name):
    return RayVirtualCluster(
        name=name,
        bundle_ct_per_node_list=[_NUM_GPUS],
        use_gpus=True,
        num_gpus_per_node=_NUM_GPUS,
        max_colocated_worker_groups=1,
    )


def _prepare_config(model_name, precision="float32"):
    config = create_quant_megatron_test_config(model_name, precision=precision)
    tokenizer = get_tokenizer(config["tokenizer"])
    config["generation"] = configure_generation_config(config["generation"], tokenizer)
    return config, tokenizer


@requires_quant
@pytest.mark.timeout(600)
@pytest.mark.hf_gated
def test_quant_megatron_training(tiny_llama_model_path):
    """Quantized Megatron policy training should converge (loss decreases, no NaN/Inf)."""
    cluster = _make_cluster("test-quant-train")
    config, tokenizer = _prepare_config(tiny_llama_model_path)

    policy = None
    try:
        policy = Policy(
            cluster=cluster,
            config=config,
            tokenizer=tokenizer,
            init_reference_model=False,
        )

        # Verify quantizers were calibrated during init
        stats_futures = policy.worker_group.run_all_workers_single_data(
            "get_quantizer_stats"
        )
        stats_list = ray.get(stats_futures)
        for rank, stats in enumerate(stats_list):
            print(f"Rank {rank} quantizer stats: {stats}")
            assert stats["enabled"] > 0, f"Rank {rank}: no enabled quantizers"
            assert stats["with_amax"] == stats["enabled"], (
                f"Rank {rank}: {stats['enabled'] - stats['with_amax']} enabled quantizers missing amax"
            )
            assert stats["positive_amax"] == stats["with_amax"], (
                f"Rank {rank}: {stats['with_amax'] - stats['positive_amax']} quantizers have non-positive amax"
            )

        torch.manual_seed(42)
        seq_len = 128
        data = BatchedDataDict(
            {
                "input_ids": torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, seq_len)),
                "input_lengths": torch.full((_BATCH_SIZE,), seq_len, dtype=torch.int32),
                "attention_mask": torch.ones(_BATCH_SIZE, seq_len),
                "labels": torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, seq_len)),
                "sample_mask": torch.ones(_BATCH_SIZE),
            }
        )

        loss_fn = SimpleLossFn()
        policy.prepare_for_training()

        losses = []
        for step in range(3):
            results = policy.train(data, loss_fn)
            loss_tensor = results["loss"]
            assert not torch.isnan(loss_tensor).any(), f"NaN loss at step {step}"
            assert not torch.isinf(loss_tensor).any(), f"Inf loss at step {step}"
            losses.append(loss_tensor[-1].item())
            print(f"Quant training step {step}: loss={losses[-1]:.6f}")

        policy.finish_training()

        assert losses[0] > losses[-1], (
            f"Loss should decrease: {losses[0]:.6f} -> {losses[-1]:.6f}"
        )
    finally:
        if policy:
            policy.shutdown()
        cluster.shutdown()


@requires_quant
@pytest.mark.timeout(600)
@pytest.mark.hf_gated
def test_quant_megatron_reference_policy(tiny_llama_model_path):
    """Reference model should remain unchanged after quantized training."""
    cluster = _make_cluster("test-quant-refpol")

    config, tokenizer = _prepare_config(tiny_llama_model_path)
    config["megatron_cfg"]["optimizer"]["lr"] = 1e-2
    config["megatron_cfg"]["optimizer"]["min_lr"] = 1e-3

    policy = None
    try:
        policy = Policy(
            cluster=cluster,
            config=config,
            tokenizer=tokenizer,
            init_reference_model=True,
        )

        torch.manual_seed(42)
        seq_len = 64
        input_ids = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, seq_len))
        input_lengths = torch.full((_BATCH_SIZE,), seq_len, dtype=torch.int32)
        attention_mask = torch.ones(_BATCH_SIZE, seq_len)

        infer_data = BatchedDataDict(
            {
                "input_ids": input_ids,
                "input_lengths": input_lengths,
                "attention_mask": attention_mask,
            }
        )

        policy.prepare_for_lp_inference()
        initial_logprobs = policy.get_logprobs(infer_data)["logprobs"]
        reference_logprobs = policy.get_reference_policy_logprobs(infer_data)[
            "reference_logprobs"
        ]

        # Logprobs contract checks
        assert initial_logprobs.dtype == torch.float32
        assert initial_logprobs.shape == input_ids.shape
        assert torch.all(initial_logprobs[:, 0] == 0), (
            "First token logprobs should be zero"
        )
        assert not torch.isnan(initial_logprobs).any(), "Active logprobs contain NaN"
        assert not torch.isinf(initial_logprobs).any(), "Active logprobs contain Inf"
        assert not torch.isnan(reference_logprobs).any(), (
            "Reference logprobs contain NaN"
        )

        # Quantized active model and unquantized reference model diverge even before training
        quant_gap = torch.max(torch.abs(initial_logprobs - reference_logprobs)).item()
        print(f"Pre-training quantization gap (active vs ref): {quant_gap:.6f}")

        train_data = BatchedDataDict(
            {
                "input_ids": input_ids,
                "input_lengths": input_lengths,
                "attention_mask": attention_mask,
                "labels": torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, seq_len)),
                "sample_mask": torch.ones(_BATCH_SIZE),
            }
        )

        loss_fn = SimpleLossFn()
        policy.prepare_for_training()

        losses = []
        for step in range(10):
            results = policy.train(train_data, loss_fn)
            losses.append(results["loss"][-1].item())
            print(f"Quant ref-pol training step {step}: loss={losses[-1]:.6f}")

        policy.finish_training()

        assert losses[0] > losses[-1], (
            f"Loss should decrease: {losses[0]:.6f} -> {losses[-1]:.6f}"
        )

        policy.prepare_for_lp_inference()
        post_train_logprobs = policy.get_logprobs(infer_data)["logprobs"]
        post_train_ref_logprobs = policy.get_reference_policy_logprobs(infer_data)[
            "reference_logprobs"
        ]

        torch.testing.assert_close(
            reference_logprobs, post_train_ref_logprobs, rtol=1e-4, atol=1e-4
        )

        logprobs_changed = not torch.allclose(
            initial_logprobs, post_train_logprobs, rtol=1e-2, atol=1e-2
        )
        max_diff = torch.max(torch.abs(initial_logprobs - post_train_logprobs)).item()
        assert logprobs_changed, (
            f"Active model logprobs should change after training "
            f"(max diff={max_diff:.6f})"
        )
    finally:
        if policy:
            policy.shutdown()
        cluster.shutdown()


@requires_quant
@pytest.mark.timeout(600)
@pytest.mark.hf_gated
def test_quant_megatron_checkpoint_save_restore(tiny_llama_model_path):
    """Quantized checkpoint round-trip: save -> kill -> restore -> logprobs match."""
    import gc

    with tempfile.TemporaryDirectory(prefix="quant_ckpt_") as temp_dir:
        checkpoint_dir = os.path.join(temp_dir, "quant_restore_test")

        config, tokenizer = _prepare_config(tiny_llama_model_path)

        torch.manual_seed(42)
        seq_len = 32
        input_ids = torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, seq_len))
        input_lengths = torch.full((_BATCH_SIZE,), seq_len, dtype=torch.int32)
        attention_mask = torch.ones(_BATCH_SIZE, seq_len)

        train_data = BatchedDataDict(
            {
                "input_ids": input_ids,
                "input_lengths": input_lengths,
                "attention_mask": attention_mask,
                "labels": torch.randint(0, _VOCAB_SIZE, (_BATCH_SIZE, seq_len)),
                "sample_mask": torch.ones(_BATCH_SIZE),
            }
        )

        sample_size = _BATCH_SIZE // 2
        sample_data = BatchedDataDict(
            {
                "input_ids": input_ids[:sample_size],
                "input_lengths": input_lengths[:sample_size],
                "attention_mask": attention_mask[:sample_size],
            }
        )

        # --- Phase 1: train & save ---
        cluster1 = _make_cluster("test-quant-ckpt-1")
        policy1 = None
        logprobs_before_save = None
        try:
            policy1 = Policy(cluster=cluster1, config=config, tokenizer=tokenizer)

            loss_fn = SimpleLossFn()
            policy1.prepare_for_training()
            for step in range(5):
                results = policy1.train(train_data, loss_fn)
                print(
                    f"Quant ckpt phase-1 step {step}: "
                    f"loss={results['loss'][-1].item():.6f}"
                )

            policy1.prepare_for_lp_inference()
            logprobs_before_save = policy1.get_logprobs(sample_data)["logprobs"]
            print(f"Logprobs before save (first vals): {logprobs_before_save[0, :5]}")

            policy1.save_checkpoint(
                weights_path=checkpoint_dir,
                optimizer_path=checkpoint_dir,
                is_final_checkpoint=False,
            )
            assert os.path.exists(checkpoint_dir), "Checkpoint dir not created"
        finally:
            if policy1:
                policy1.finish_training()
                policy1.shutdown()
            cluster1.shutdown()
            gc.collect()
            torch.cuda.empty_cache()

        # --- Phase 2: restore & compare ---
        cluster2 = _make_cluster("test-quant-ckpt-2")
        policy2 = None
        try:
            restore_config = deepcopy(config)
            policy2 = Policy(
                cluster=cluster2,
                config=restore_config,
                tokenizer=tokenizer,
                weights_path=checkpoint_dir,
                init_reference_model=False,
            )

            policy2.prepare_for_lp_inference()
            logprobs_restored = policy2.get_logprobs(sample_data)["logprobs"]
            print(f"Logprobs restored (first vals): {logprobs_restored[0, :5]}")

            max_diff = torch.max(
                torch.abs(logprobs_before_save - logprobs_restored)
            ).item()
            mean_diff = torch.mean(
                torch.abs(logprobs_before_save - logprobs_restored)
            ).item()
            print(f"Checkpoint restore diff -- max: {max_diff}, mean: {mean_diff}")

            assert torch.allclose(logprobs_before_save, logprobs_restored, atol=1e-4), (
                f"Restored logprobs should match saved (max_diff={max_diff})"
            )
        finally:
            if policy2:
                policy2.shutdown()
            cluster2.shutdown()


_find_wq = (
    MegatronQuantPolicyWorker._find_weight_quantizer if _WORKER_IMPORTABLE else None
)

if _WORKER_IMPORTABLE:

    class _SingleWeightQuantModule(QuantModule):
        """Minimal QuantModule with one GEMM weight and its quantizer."""

        def __init__(self, enable_quantizer=True):
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.randn(4, 4))
            self.weight_quantizer = TensorQuantizer()
            if not enable_quantizer:
                self.weight_quantizer.disable()

        def iter_weights_for_calibration(self):
            yield self.weight, self.weight_quantizer

    class _MultiWeightQuantModule(QuantModule):
        """QuantModule with multiple GEMM weights (e.g. MoE grouped GEMM)."""

        def __init__(self, num_weights=3):
            nn.Module.__init__(self)
            for i in range(num_weights):
                setattr(self, f"weight{i}", nn.Parameter(torch.randn(4, 4)))
            self.weight_quantizer = TensorQuantizer()
            self._num_weights = num_weights

        def iter_weights_for_calibration(self):
            for i in range(self._num_weights):
                yield getattr(self, f"weight{i}"), self.weight_quantizer


@requires_weight_folding
class TestFindWeightQuantizer:
    """Tests for MegatronQuantPolicyWorker._find_weight_quantizer."""

    def test_matches_gemm_weight(self):
        """GEMM weight should be matched to its enabled quantizer."""
        module = _SingleWeightQuantModule(enable_quantizer=True)
        result = _find_wq(module, module.weight)
        assert result is module.weight_quantizer

    def test_skips_non_weight_param(self):
        """A tensor that is NOT the module's weight must not be matched."""
        module = _SingleWeightQuantModule(enable_quantizer=True)
        bias = nn.Parameter(torch.randn(4))
        assert _find_wq(module, bias) is None

    def test_skips_different_tensor_same_shape(self):
        """A tensor with the same shape/values but different identity must not match."""
        module = _SingleWeightQuantModule(enable_quantizer=True)
        clone = module.weight.clone()
        assert _find_wq(module, clone) is None

    def test_skips_disabled_quantizer(self):
        """Disabled quantizer should not be returned even for the correct weight."""
        module = _SingleWeightQuantModule(enable_quantizer=False)
        assert _find_wq(module, module.weight) is None

    def test_non_quant_module(self):
        """Plain nn.Module (not a QuantModule) should always return None."""
        linear = nn.Linear(4, 4)
        assert _find_wq(linear, linear.weight) is None

    def test_none_module(self):
        """None module should return None."""
        tensor = torch.randn(4, 4)
        assert _find_wq(None, tensor) is None

    def test_none_param_weight(self):
        """None param_weight should return None."""
        module = _SingleWeightQuantModule(enable_quantizer=True)
        assert _find_wq(module, None) is None

    def test_multi_weight_matches_each(self):
        """Each weight in a multi-weight module should match the shared quantizer."""
        module = _MultiWeightQuantModule(num_weights=3)
        for i in range(3):
            w = getattr(module, f"weight{i}")
            result = _find_wq(module, w)
            assert result is module.weight_quantizer, (
                f"weight{i} should match the quantizer"
            )

    def test_multi_weight_folded_refit(self, monkeypatch):
        from nemo_rl.models.policy.workers.megatron_policy_worker import (
            MegatronPolicyWorkerImpl,
        )

        module = _MultiWeightQuantModule(num_weights=3)
        for index, (weight, _quantizer) in enumerate(
            module.iter_weights_for_calibration()
        ):
            weight.data.fill_(0.5 + index)
        module.weight_quantizer.amax = torch.tensor(4.0)
        worker = _make_real_quant_worker()
        worker.cfg["generation"]["real_quant"] = False
        tasks = [
            SimpleNamespace(
                param_name=f"weight{index}",
                global_param_name=f"experts.weight{index}",
                param_weight=getattr(module, f"weight{index}"),
                megatron_module=module,
            )
            for index in range(3)
        ]
        worker.refit_conversion_tasks = tasks

        def export_weights(
            self, kv_scales=None, conversion_tasks=None, include_draft=True
        ):
            for task in conversion_tasks:
                yield task.param_name, task.param_weight

        monkeypatch.setattr(
            MegatronPolicyWorkerImpl,
            "_iter_params_with_optional_kv_scales",
            export_weights,
        )
        exported = dict(worker._iter_params_with_optional_kv_scales())
        for index in range(3):
            weight = getattr(module, f"weight{index}")
            torch.testing.assert_close(
                exported[f"weight{index}"], module.weight_quantizer(weight)
            )
        assert worker.refit_conversion_tasks is tasks

    def test_multi_weight_rejects_unknown(self):
        """A tensor not in the multi-weight module should not match."""
        module = _MultiWeightQuantModule(num_weights=3)
        unknown = nn.Parameter(torch.randn(4, 4))
        assert _find_wq(module, unknown) is None


@requires_weight_folding
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_folded_refit_preserves_unquantized_output_rows(monkeypatch, dtype):
    from modelopt.torch.quantization.utils import apply_without_qdq

    from nemo_rl.models.policy.workers.megatron_policy_worker import (
        MegatronPolicyWorkerImpl,
    )

    module = _SingleWeightQuantModule().to(dtype=dtype)
    with torch.no_grad():
        module.weight.copy_(torch.linspace(-1.37, 1.43, 16).reshape(4, 4))
    module.weight_quantizer.amax = torch.tensor(2.0)
    module.weight_quantizer.pre_quant_scale = torch.tensor([[0.75, 1.25, 0.875, 1.125]])
    module._modelopt_unquantized_output_rows = slice(2, 4)
    original = module.weight.detach().clone()
    quantized = module.weight_quantizer(module.weight.float()).to(dtype)
    unquantized = apply_without_qdq(module.weight_quantizer, module.weight[2:]).to(
        dtype
    )
    worker = _make_real_quant_worker()
    worker.cfg["generation"]["real_quant"] = False
    worker.refit_conversion_tasks = [
        SimpleNamespace(
            param_name="in_proj.weight",
            global_param_name="in_proj.weight",
            param_weight=module.weight,
            megatron_module=module,
        )
    ]

    def export_weights(self, kv_scales=None, conversion_tasks=None, include_draft=True):
        for task in conversion_tasks:
            yield task.param_name, task.param_weight

    monkeypatch.setattr(
        MegatronPolicyWorkerImpl, "_iter_params_with_optional_kv_scales", export_weights
    )
    exported = dict(worker._iter_params_with_optional_kv_scales())["in_proj.weight"]
    torch.testing.assert_close(exported[:2], quantized[:2], rtol=0, atol=0)
    torch.testing.assert_close(exported[2:], unquantized, rtol=0, atol=0)
    assert not torch.equal(exported[2:], quantized[2:])
    torch.testing.assert_close(module.weight, original, rtol=0, atol=0)
    assert module.weight_quantizer.is_enabled
