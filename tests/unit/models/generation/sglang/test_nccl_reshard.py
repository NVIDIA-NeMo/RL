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

"""Dense SGLang destination layout and serving-lifecycle correctness."""

import json
import subprocess
import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch

from nemo_rl.models.generation.sglang.sglang_generation import SGLangGeneration
from nemo_rl.models.generation.sglang.sglang_worker import SGLangGenerationWorker
from nemo_rl.models.generation.sglang.utils.nccl_reshard import (
    SGLangNcclReshardReceiver,
    build_sglang_refit_param_map,
    load_nccl_reshard,
    serialize_nccl_reshard_command,
)
from nemo_rl.models.generation.sglang.utils.train_utils import MultiprocessingSerializer
from nemo_rl.weight_sync.factory import create_weight_synchronizer
from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks.cross_section import (
    check_cross_section,
)
from nemo_rl.config.validation.unsupported_checks.cross_section import (
    check_cross_section as check_cross_section_support,
)
from nemo_rl.weight_sync.nccl_reshard_utils import (
    sglang_nccl_reshard_model_violations,
)
from tests.unit.models.generation.config_validation import GenerationTestConfig
from nemo_rl.weight_sync.sglang_weight_synchronizer import (
    SGLangNcclReshardWeightSynchronizer,
)


def _model(*, tp_size: int, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    model = torch.nn.Module()
    model.add_module("model", torch.nn.Module())
    model.model.add_module("layers", torch.nn.ModuleList([torch.nn.Module()]))
    mlp = torch.nn.Module()
    model.model.layers[0].add_module("mlp", mlp)
    mlp.add_module("gate_up_proj", torch.nn.Linear(4, 16 // tp_size, bias=False))
    mlp.add_module("down_proj", torch.nn.Linear(8 // tp_size, 4, bias=False))
    return model.to(dtype=dtype)


def _metadata() -> dict:
    prefix = "model.layers.0.mlp"
    return {
        "layer_names": ["model.layers.0"],
        "per_layer_params": {
            "model.layers.0": [
                {
                    "name": f"{prefix}.{proj}.weight",
                    "global_shape": shape,
                    "dtype": "torch.bfloat16",
                }
                for proj, shape in (
                    ("gate_proj", [8, 4]),
                    ("up_proj", [8, 4]),
                    ("down_proj", [4, 8]),
                )
            ]
        },
    }


@pytest.mark.parametrize("tp_size", [1, 2, 4])
def test_bulk_destinations_match_independent_hf_shards(tp_size: int) -> None:
    full_gate = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    full_up = full_gate + 100
    full_down = full_gate.T.contiguous() + 200
    for rank in range(tp_size):
        model = _model(tp_size=tp_size)
        mapping = build_sglang_refit_param_map(model, _metadata(), tp_size=tp_size)
        for projection, full, dim in (
            ("gate_proj", full_gate, 0),
            ("up_proj", full_up, 0),
            ("down_proj", full_down, 1),
        ):
            shard = full.chunk(tp_size, dim=dim)[rank]
            mapping.specs[f"model.layers.0.mlp.{projection}.weight"].base.copy_(shard)
        mlp = model.model.layers[0].mlp
        torch.testing.assert_close(
            mlp.gate_up_proj.weight,
            torch.cat((full_gate.chunk(tp_size)[rank], full_up.chunk(tp_size)[rank])),
        )
        torch.testing.assert_close(
            mlp.down_proj.weight, full_down.chunk(tp_size, dim=1)[rank]
        )


def test_wrong_destination_dtype_rejected_before_transfer() -> None:
    with pytest.raises(ValueError, match="store BF16"):
        build_sglang_refit_param_map(
            _model(tp_size=2, dtype=torch.float32), _metadata(), tp_size=2
        )


def test_wrong_tp_layout_rejected_before_transfer() -> None:
    with pytest.raises(ValueError, match="expected contiguous"):
        build_sglang_refit_param_map(_model(tp_size=1), _metadata(), tp_size=2)


def test_receiver_rejects_native_source_when_destination_lacks_nccl_m2n(
    monkeypatch,
) -> None:
    monkeypatch.setattr("nemo_rl.weight_sync.xferdtensor._reshard", None)
    model = _model(tp_size=2)
    model.config = SimpleNamespace(model_type="qwen2")
    receiver = SGLangNcclReshardReceiver(model, tp_rank=0, tp_size=2)
    with pytest.raises(RuntimeError, match="this destination cannot"):
        receiver.prepare(
            refit_info={**_metadata(), "source_uses_real_reshard_op": True}
        )
    assert receiver.refit_info is None


def test_loader_joins_global_and_per_stage_groups_at_receiver_rank(monkeypatch) -> None:
    groups = [MagicMock() for _ in range(3)]
    create_group = MagicMock(side_effect=groups)
    monkeypatch.setitem(
        sys.modules,
        "nemo_rl.distributed.stateless_process_group",
        SimpleNamespace(StatelessProcessGroup=create_group),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.distributed",
        SimpleNamespace(
            get_tensor_model_parallel_rank=lambda: 1,
            get_tensor_model_parallel_world_size=lambda: 2,
        ),
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    model = _model(tp_size=2)

    def load(operation: str, **payload) -> None:
        encoded = serialize_nccl_reshard_command(operation, payload)
        load_nccl_reshard(model, MultiprocessingSerializer.deserialize(encoded))

    collective = dict(ip="trainer", port=1000, world_size=6, train_world_size=4)
    bulk = dict(
        pp_ips=["stage0", "stage1"],
        pp_ports=[1010, 1011],
        pp_size=2,
        train_ranks_per_stage=2,
        sub_world_size=4,
    )
    load("init_collective", **collective)
    load("init_bulk", **bulk)
    with pytest.raises(RuntimeError, match="already initialized"):
        load("init_collective", **collective)
    with pytest.raises(RuntimeError, match="already initialized"):
        load("init_bulk", **bulk)

    assert create_group.call_args_list == [
        call(master_address="trainer", port=1000, rank=5, world_size=6),
        call(master_address="stage0", port=1010, rank=3, world_size=4),
        call(master_address="stage1", port=1011, rank=3, world_size=4),
    ]
    for group in groups:
        group.init_nccl_communicator.assert_called_once_with(device=3)


def test_refit_receives_into_live_weights_before_loading_misc(monkeypatch) -> None:
    model = _model(tp_size=2)
    model.config = SimpleNamespace(model_type="qwen2")
    model.load_weights = MagicMock()
    receiver = SGLangNcclReshardReceiver(model, tp_rank=1, tp_size=2)
    receiver.model_update_group = MagicMock()
    receiver.pp_comm_groups = {0: MagicMock(), 1: MagicMock()}
    plan = _metadata()
    plan["source_uses_real_reshard_op"] = False
    plan["source_uses_golden"] = False
    plan["misc_buffer_bytes"] = 1024
    plan["misc_meta"] = {"norm.weight": {"shape": [4], "dtype": "torch.bfloat16"}}
    for info in plan["per_layer_params"]["model.layers.0"]:
        shard_dim = 1 if info["name"].endswith("down_proj.weight") else 0
        info.update(
            pp_stage=1,
            src_mesh_info={"mesh": [1]},
            src_placements=[{}],
            dst_mesh_info={"mesh": [2, 3]},
            dst_placements=[{"dim": shard_dim}],
        )
    monkeypatch.setattr("nemo_rl.weight_sync.xferdtensor._reshard", None)
    receiver.prepare(refit_info=plan)
    stream = MagicMock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    device_sync = MagicMock()
    monkeypatch.setattr(torch.cuda, "synchronize", device_sync)
    weights = iter([11, 22, 33])

    def receive(
        src,
        src_mesh,
        src_placements,
        dst,
        dst_mesh,
        dst_placements,
        group,
        active_stream,
    ) -> None:
        assert src is None
        assert src_mesh.mesh.tolist() == [1] and src_placements[0].is_replicate()
        assert dst_mesh.mesh.tolist() == [2, 3]
        assert group is receiver.pp_comm_groups[1] and active_stream is stream
        shard_dim = dst_placements[0].dim
        assert dst.shape[shard_dim] == 2 * dst._local_tensor.shape[shard_dim]
        dst._local_tensor.fill_(next(weights))

    norm = torch.ones(4, dtype=torch.bfloat16)

    def receive_misc(
        *, iterator, group, src, buffer_size_bytes, post_unpack_func
    ) -> None:
        # Batches are cut at the trainer's size from the plan, not this env's.
        assert buffer_size_bytes == 1024
        stream.synchronize.assert_called_once_with()
        device_sync.assert_not_called()
        assert list(iterator) == [("norm.weight", ((4,), torch.bfloat16))]
        assert group is receiver.model_update_group and src == 0
        post_unpack_func([("norm.weight", norm)])

    monkeypatch.setattr("nemo_rl.weight_sync.xferdtensor.xferdtensor", receive)
    monkeypatch.setattr(
        "nemo_rl.models.generation.sglang.utils.nccl_reshard.packed_broadcast_consumer",
        receive_misc,
    )
    receiver.refit(refit_timeout_s=None)

    mlp = model.model.layers[0].mlp
    gate, up = mlp.gate_up_proj.weight.chunk(2)
    assert torch.all(gate == 11) and torch.all(up == 22)
    assert torch.all(mlp.down_proj.weight == 33)
    model.load_weights.assert_called_once_with([("norm.weight", norm)])
    device_sync.assert_called_once_with()


def test_refit_deadline_aborts_bulk_and_misc_groups(monkeypatch) -> None:
    import threading

    from nemo_rl.distributed.refit_watchdog import RefitAborted

    model = _model(tp_size=2)
    model.config = SimpleNamespace(model_type="qwen2")
    receiver = SGLangNcclReshardReceiver(model, tp_rank=0, tp_size=2)
    aborted = threading.Event()
    receiver.model_update_group = MagicMock()
    receiver.pp_comm_groups = {0: MagicMock()}
    for group in (receiver.model_update_group, receiver.pp_comm_groups[0]):
        group.abort.side_effect = aborted.set
    plan = _metadata()
    plan["source_uses_real_reshard_op"] = False
    plan["source_uses_golden"] = False
    plan["misc_buffer_bytes"] = 1024
    plan["misc_meta"] = {}
    for info in plan["per_layer_params"]["model.layers.0"]:
        shard_dim = 1 if info["name"].endswith("down_proj.weight") else 0
        info.update(
            src_mesh_info={"mesh": [0]},
            src_placements=[{}],
            dst_mesh_info={"mesh": [1, 2]},
            dst_placements=[{"dim": shard_dim}],
        )
    monkeypatch.setattr("nemo_rl.weight_sync.xferdtensor._reshard", None)
    receiver.prepare(refit_info=plan)
    monkeypatch.setattr(torch.cuda, "current_stream", MagicMock)
    monkeypatch.setattr(torch.cuda, "synchronize", MagicMock())
    # A dead trainer peer: the transfer blocks until the watchdog aborts a group.
    monkeypatch.setattr(
        "nemo_rl.weight_sync.xferdtensor.xferdtensor",
        lambda *args: aborted.wait(timeout=10),
    )

    with pytest.raises(RefitAborted, match="refit deadline"):
        receiver.refit(refit_timeout_s=0.05)

    receiver.model_update_group.abort.assert_called_once_with()
    receiver.pp_comm_groups[0].abort.assert_called_once_with()


def _config() -> dict:
    return {
        "precision": "bfloat16",
        "offload_policy_before_refit": False,
        "megatron_cfg": {"enabled": True},
        "automodel_cfg": {"enabled": False},
        "generation": {
            "backend": "sglang",
            "refit_transport": "nccl_reshard",
            "colocated": {"enabled": False},
            "sglang_cfg": {
                "tp_size": 2,
                "pp_size": 1,
                "ep_size": 1,
                "dp_size": 1,
                "dtype": "bfloat16",
                "quantization": {"scheme": "bf16"},
                "sglang_fault_tolerance_config": {"use_fault_tolerance": False},
                "sglang_server_config": {
                    "num_gpus": 2,
                    "pause_generation_mode": "abort",
                    "needs_offload": False,
                },
            },
        },
    }


def _check_config(policy: dict) -> None:
    """Run the centralized config checks that own the SGLang nccl_reshard rules."""
    config = GenerationTestConfig(policy=policy)
    check_cross_section(config, entrypoint=EntryPoint.GRPO)
    check_cross_section_support(config, entrypoint=EntryPoint.GRPO)


def _check_model(policy: dict) -> None:
    violations = sglang_nccl_reshard_model_violations(policy, policy["generation"])
    if violations:
        raise ValueError("\n".join(violations))


def _synchronizer() -> tuple[SGLangNcclReshardWeightSynchronizer, MagicMock]:
    config = _config()
    policy = MagicMock(cfg=config)
    generation = MagicMock(
        cfg=config["generation"],
        num_gpus_per_engine=2,
        num_gpus_per_node=4,
        pause_generation_mode="abort",
    )
    inference_cluster = MagicMock()
    inference_cluster.world_size.return_value = 2
    sync = create_weight_synchronizer(
        policy,
        generation,
        generation_backend="sglang",
        colocated=False,
        train_cluster=MagicMock(),
        inference_cluster=inference_cluster,
        refit_timeout_s=30,
    )
    assert isinstance(sync, SGLangNcclReshardWeightSynchronizer)
    return sync, generation


@pytest.mark.parametrize(
    "offload_config", [{}, {"cpu_offload_gb": 0}], ids=["omitted", "zero"]
)
def test_setup_accepts_dense_bf16_sglang(offload_config: dict[str, int]) -> None:
    config = _config()
    config["generation"]["sglang_cfg"].update(offload_config)
    _check_config(config)


def test_setup_rejects_cpu_weight_offload() -> None:
    config = _config()
    config["generation"]["sglang_cfg"]["cpu_offload_gb"] = 2
    with pytest.raises(ValueError, match="cpu_offload_gb"):
        _check_config(config)


def test_setup_rejects_megatron_lora() -> None:
    config = _config()
    config["megatron_cfg"]["peft"] = {"enabled": True, "dim": 8}
    config["generation"]["lora_refit_mode"] = "merged"
    with pytest.raises(ValueError, match="PEFT/LoRA") as exc:
        _check_config(config)
    assert "refit_transport=null" in str(exc.value)


@pytest.mark.parametrize("peft", [None, {}, {"enabled": False}])
def test_setup_accepts_disabled_megatron_peft(peft: dict | None) -> None:
    config = _config()
    config["megatron_cfg"]["peft"] = peft
    _check_config(config)


@pytest.mark.parametrize("dtype", [None, "auto", "float16"])
def test_setup_requires_explicit_bf16_generation_dtype(dtype: str | None) -> None:
    config = _config()
    if dtype is None:
        del config["generation"]["sglang_cfg"]["dtype"]
    else:
        config["generation"]["sglang_cfg"]["dtype"] = dtype
    with pytest.raises(ValueError, match="sglang_cfg.dtype"):
        _check_config(config)


@pytest.mark.parametrize("key,value", [("pp_size", 2), ("ep_size", 2), ("dp_size", 2)])
def test_setup_rejects_unsupported_parallelism(key: str, value: int) -> None:
    config = _config()
    config["generation"]["sglang_cfg"][key] = value
    with pytest.raises(ValueError, match=f"sglang_cfg.{key}"):
        _check_config(config)


@pytest.mark.parametrize(
    "update,expected",
    [
        ({"precision": "float32"}, "non-BF16 or FP8 training"),
        (
            {"megatron_cfg": {"enabled": True, "fp8_cfg": {"enabled": True}}},
            "non-BF16 or FP8 training",
        ),
        ({"sglang_server_config": {"num_gpus": 4}}, "multiple SGLang engines"),
        (
            {"sglang_server_config": {"pause_generation_mode": "in_place"}},
            "pause_generation_mode=in_place",
        ),
        ({"sglang_server_config": {"needs_offload": True}}, "memory offload"),
        (
            {"sglang_fault_tolerance_config": {"use_fault_tolerance": True}},
            "SGLang fault tolerance",
        ),
    ],
)
def test_setup_rejects_unsupported_sglang_reshard_settings(
    update: dict, expected: str
) -> None:
    config = _config()
    sglang = config["generation"]["sglang_cfg"]
    for key, value in update.items():
        if key == "sglang_server_config":
            sglang[key].update(value)
        elif key == "sglang_fault_tolerance_config":
            sglang[key] = value
        else:
            config[key] = value
    with pytest.raises(ValueError, match=expected):
        _check_config(config)


def test_sglang_lifecycle_reuses_shared_transport_and_connects_once() -> None:
    sync, generation = _synchronizer()
    events = []
    generation.begin_weight_update.side_effect = lambda: events.append("begin")
    generation.end_weight_update.side_effect = lambda: events.append("end")
    generation.continue_generation.side_effect = lambda: events.append("resume")
    with patch.object(sync, "_transport") as transport:
        transport.init_communicator.side_effect = lambda: events.append("connect")
        transport.sync_weights.side_effect = lambda **kwargs: events.append("transfer")
        sync.sync_weights()
        sync.sync_weights()
        transport.init_communicator.assert_called_once()
    assert events == [
        "begin",
        "connect",
        "transfer",
        "end",
        "resume",
        "begin",
        "transfer",
        "end",
        "resume",
    ]
    assert not sync.is_stale


def test_failed_transfer_keeps_serving_paused_and_latches_failure() -> None:
    sync, generation = _synchronizer()
    with patch.object(sync, "_transport") as transport:
        transport.sync_weights.side_effect = RuntimeError("injected transfer failure")
        with pytest.raises(RuntimeError, match="injected transfer failure"):
            sync.sync_weights()
        with pytest.raises(RuntimeError, match="restart the run"):
            sync.sync_weights()
        transport.sync_weights.assert_called_once()
    generation.continue_generation.assert_not_called()
    generation.end_weight_update.assert_not_called()
    assert sync.is_stale


def test_control_payload_can_be_consumed_by_independent_tp_processes() -> None:
    worker_class = SGLangGenerationWorker.__ray_metadata__.modified_class
    worker = worker_class.__new__(worker_class)
    worker.sglang_cfg = {"sglang_cfg": {"tp_size": 2}}
    worker._make_request = MagicMock(return_value={"success": True})
    payload = {"refit_timeout_s": 30}
    assert worker.nccl_reshard_command("refit", payload)
    body = worker._make_request.call_args.args[1]
    serialized = body["serialized_named_tensors"]
    assert len(serialized) == 2
    for encoded in serialized:
        [(operation, control)] = MultiprocessingSerializer.deserialize(encoded)
        assert operation == "refit"
        assert json.loads(bytes(control.tolist())) == payload
        receiver = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                "import base64, json, multiprocessing, pickle, sys; "
                "multiprocessing.current_process().authkey = b'independent-sglang'; "
                "[(operation, control)] = pickle.loads(base64.b64decode(sys.stdin.read())); "
                "assert operation == 'refit'; "
                "assert json.loads(bytes(control.tolist())) == {'refit_timeout_s': 30}",
            ],
            input=encoded,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert receiver.returncode == 0, receiver.stderr


def test_shared_mover_uses_sglang_mesh_without_a_ray_worker_group() -> None:
    sync, generation = _synchronizer()
    mover = sync._transport
    mover._train_cluster.world_size.return_value = 1
    mover._train_cluster.num_gpus_per_node = 1
    mover._train_cluster.get_master_address_and_port.return_value = ("127.0.0.1", 1500)
    mover._train_cluster.get_available_address_and_port.return_value = (
        "127.0.0.1",
        1501,
    )
    mover._policy.init_collective.return_value = []
    mover._policy.init_nccl_reshard_comm_group.return_value = []
    mover._policy.prepare_nccl_reshard_refit_info.return_value = _metadata()
    generation.rebuild_collective.return_value = []
    generation.set_refit_membership.side_effect = partial(
        SGLangGeneration.set_refit_membership, generation
    )
    generation.rebuild_nccl_reshard_comm_group.side_effect = partial(
        SGLangGeneration.rebuild_nccl_reshard_comm_group, generation
    )
    generation.prepare_nccl_reshard_refit_info.side_effect = partial(
        SGLangGeneration.prepare_nccl_reshard_refit_info, generation
    )
    generation._dispatch_nccl_reshard.return_value = []
    del generation.worker_group
    with patch("nemo_rl.weight_sync.nccl_reshard_weight_synchronizer.ray.get"):
        mover.init_communicator()
    mover._policy.prepare_nccl_reshard_refit_info.assert_called_once_with(
        {"tp_size": 1, "ep_size": 1, "etp_size": 1, "pp_size": 1},
        {"tp_size": 2, "ep_size": 1, "etp_size": 2, "pp_size": 1},
        1,
        2,
        layout_index=0,
    )
    assert generation._dispatch_nccl_reshard.call_count == 2
    operation, payload = generation._dispatch_nccl_reshard.call_args_list[0].args
    assert operation == "init_bulk" and payload["sub_world_size"] == 3
    generation._dispatch_nccl_reshard.assert_called_with(
        "prepare", {"refit_info": _metadata()}
    )
    membership = generation.set_refit_membership.call_args.args[0]
    assert membership.world_size == 3
    assert membership.workers_per_shard == 2
    assert membership.shard_prefixes == {0: 0}


def test_sender_payloads_bind_to_receiver_signatures(monkeypatch) -> None:
    import inspect

    sent = {}
    gen = MagicMock()
    gen._dispatch_nccl_reshard.side_effect = lambda op, payload: (
        sent.__setitem__(op, payload) or []
    )
    membership = gen._refit_membership = MagicMock()
    monkeypatch.setattr("ray.get", lambda refs: [])
    SGLangGeneration.rebuild_collective(gen, membership, "ip", 1)
    SGLangGeneration.rebuild_nccl_reshard_comm_group(
        gen,
        membership,
        pp_ips=["a"],
        pp_ports=[1],
        pp_size=1,
        train_ranks_per_stage=1,
        sub_world_size=3,
    )
    SGLangGeneration.prepare_nccl_reshard_refit_info(gen, [{"layer_names": []}])
    SGLangGeneration.nccl_reshard_refit(gen, 30.0)
    assert set(sent) == {"init_collective", "init_bulk", "prepare", "refit"}
    for operation, payload in sent.items():
        inspect.signature(getattr(SGLangNcclReshardReceiver, operation)).bind(
            None, **payload
        )


@pytest.mark.parametrize("kv_cache_dtype", [None, "auto", "bf16", "bfloat16"])
def test_setup_accepts_unquantized_kv_cache_dtypes(kv_cache_dtype: str | None) -> None:
    config = _config()
    if kv_cache_dtype is not None:
        config["generation"]["sglang_cfg"]["kv_cache_dtype"] = kv_cache_dtype
    _check_config(config)


def test_setup_rejects_quantized_kv_cache_dtype() -> None:
    config = _config()
    config["generation"]["sglang_cfg"]["kv_cache_dtype"] = "fp8_e4m3"
    with pytest.raises(ValueError, match="quantized KV cache"):
        _check_config(config)


def test_setup_validates_qwen2_model_type_from_policy_sglang_and_overrides(
    monkeypatch,
) -> None:
    model_types = {
        "qwen2-ckpt": "qwen2",
        "llama-ckpt": "llama",
    }

    def fake_from_pretrained(source, trust_remote_code=True, **overrides):
        assert trust_remote_code is True
        return SimpleNamespace(
            model_type=overrides.get("model_type", model_types[source])
        )

    monkeypatch.setattr("transformers.AutoConfig.from_pretrained", fake_from_pretrained)

    # Valid Qwen2 policy passes.
    valid = _config()
    valid["model_name"] = "qwen2-ckpt"
    _check_model(valid)

    # Non-Qwen2 policy.model_name rejected at setup before any engine call.
    bad_policy = _config()
    bad_policy["model_name"] = "llama-ckpt"
    with pytest.raises(ValueError, match="dense Qwen2 only"):
        _check_model(bad_policy)

    # Non-Qwen2 sglang_cfg.model_path rejected even when policy.model_name is Qwen2.
    bad_sglang_path = _config()
    bad_sglang_path["model_name"] = "qwen2-ckpt"
    bad_sglang_path["generation"]["sglang_cfg"]["model_path"] = "llama-ckpt"
    with pytest.raises(ValueError, match="sglang_cfg.model_path"):
        _check_model(bad_sglang_path)

    # Non-Qwen2 hf_config_overrides rejected at setup.
    bad_override = _config()
    bad_override["model_name"] = "qwen2-ckpt"
    bad_override["hf_config_overrides"] = {"model_type": "llama"}
    with pytest.raises(ValueError, match="dense Qwen2 only"):
        _check_model(bad_override)


def test_single_controller_allows_refit_deadline_only_for_nccl_reshard() -> None:
    from nemo_rl.config.validation.unsupported_checks.generation import _check_sglang

    def _master(refit_transport: str | None, refit_timeout_s: float | None):
        cfg = _config()
        cfg["generation"]["refit_transport"] = refit_transport
        return SimpleNamespace(
            policy=cfg,
            async_rl=SimpleNamespace(
                generation_fleet_health=SimpleNamespace(
                    enabled=False, refit_timeout_s=refit_timeout_s
                )
            ),
        )

    _check_sglang(
        _master("nccl_reshard", 300.0), entrypoint=EntryPoint.SINGLE_CONTROLLER
    )
    _check_sglang(_master(None, None), entrypoint=EntryPoint.SINGLE_CONTROLLER)
    with pytest.raises(ValueError, match="refit_timeout_s"):
        _check_sglang(_master(None, 300.0), entrypoint=EntryPoint.SINGLE_CONTROLLER)


@pytest.mark.parametrize(
    "source_golden,local_golden",
    [(False, False), (True, True), (True, False), (False, True)],
)
def test_receiver_requires_matching_golden_selection(
    monkeypatch, source_golden: bool, local_golden: bool
) -> None:
    monkeypatch.setattr("nemo_rl.weight_sync.xferdtensor._reshard", None)
    monkeypatch.delenv("NRL_XFERDTENSOR_PYTHON", raising=False)
    monkeypatch.delenv("NRL_XFERDTENSOR_NCCL", raising=False)
    if local_golden:
        monkeypatch.setenv("NRL_XFERDTENSOR_GOLDEN", "1")
    else:
        monkeypatch.delenv("NRL_XFERDTENSOR_GOLDEN", raising=False)
    model = _model(tp_size=2)
    model.config = SimpleNamespace(model_type="qwen2")
    receiver = SGLangNcclReshardReceiver(model, tp_rank=0, tp_size=2)
    plan = {
        **_metadata(),
        "source_uses_real_reshard_op": False,
        "source_uses_golden": source_golden,
        "misc_buffer_bytes": 1024,
    }
    for info in plan["per_layer_params"]["model.layers.0"]:
        shard_dim = 1 if info["name"].endswith("down_proj.weight") else 0
        info.update(
            src_mesh_info={"mesh": [0]},
            src_placements=[{}],
            dst_mesh_info={"mesh": [1, 2]},
            dst_placements=[{"dim": shard_dim}],
        )
    if source_golden == local_golden:
        receiver.prepare(refit_info=plan)
        assert receiver.refit_info is not None
    else:
        with pytest.raises(ValueError, match="NRL_XFERDTENSOR_GOLDEN"):
            receiver.prepare(refit_info=plan)
        assert receiver.refit_info is None


def test_uses_golden_follows_env(monkeypatch) -> None:
    from nemo_rl.weight_sync.xferdtensor import uses_golden

    monkeypatch.delenv("NRL_XFERDTENSOR_GOLDEN", raising=False)
    monkeypatch.setenv("NRL_XFERDTENSOR_PYTHON", "1")
    assert not uses_golden()
    monkeypatch.setenv("NRL_XFERDTENSOR_GOLDEN", "1")
    assert uses_golden()


def test_armed_stream_wait_exits_with_refit_aborted_when_watchdog_fires() -> None:
    import threading
    import time

    from nemo_rl.distributed.refit_watchdog import RefitAborted
    from nemo_rl.models.generation.sglang.utils.nccl_reshard import _wait_for_stream

    stream = MagicMock()
    stream.record_event.return_value.query.return_value = False
    guard = SimpleNamespace(armed=True, fired=False)
    threading.Timer(0.1, lambda: setattr(guard, "fired", True)).start()

    start = time.monotonic()
    with pytest.raises(RefitAborted, match="refit deadline"):
        _wait_for_stream(stream, guard)
    assert time.monotonic() - start < 2.0
    stream.synchronize.assert_not_called()
    stream.record_event.assert_called_once_with()


def test_unarmed_stream_wait_keeps_blocking_synchronize() -> None:
    from nemo_rl.models.generation.sglang.utils.nccl_reshard import _wait_for_stream

    stream = MagicMock()
    _wait_for_stream(stream, SimpleNamespace(armed=False, fired=False))
    stream.synchronize.assert_called_once_with()
    stream.record_event.assert_not_called()


def test_engine_shutdown_kills_stuck_actor_after_grace(monkeypatch) -> None:
    from nemo_rl.models.generation.sglang import sglang_generation

    healthy, stuck = MagicMock(), MagicMock()
    healthy_ref, stuck_ref = object(), object()
    healthy.shutdown.remote.return_value = healthy_ref
    stuck.shutdown.remote.return_value = stuck_ref
    fake_ray = MagicMock()
    fake_ray.wait.return_value = ([healthy_ref], [stuck_ref])
    monkeypatch.setattr(sglang_generation, "ray", fake_ray)

    assert not sglang_generation._shutdown_engines([healthy, stuck], grace_s=1.5)

    fake_ray.wait.assert_called_once_with(
        [healthy_ref, stuck_ref], num_returns=2, timeout=1.5
    )
    fake_ray.get.assert_called_once_with(healthy_ref)
    fake_ray.kill.assert_called_once_with(stuck, no_restart=True)


def test_engine_shutdown_succeeds_when_all_engines_finish(monkeypatch) -> None:
    from nemo_rl.models.generation.sglang import sglang_generation

    engine = MagicMock()
    ref = engine.shutdown.remote.return_value
    fake_ray = MagicMock()
    fake_ray.wait.return_value = ([ref], [])
    monkeypatch.setattr(sglang_generation, "ray", fake_ray)

    assert sglang_generation._shutdown_engines([engine], grace_s=1.0)
    fake_ray.kill.assert_not_called()


def test_stuck_engine_actor_shutdown_is_bounded() -> None:
    """A real actor blocked in a refit call is killed after the grace period."""
    import time

    import ray

    from nemo_rl.models.generation.sglang.sglang_generation import _shutdown_engines

    @ray.remote(num_cpus=0)
    class _StuckEngine:
        def refit(self) -> None:
            time.sleep(600)

        def shutdown(self) -> None:
            return None

    if not ray.is_initialized():
        pytest.skip("requires the shared Ray cluster")
    engine = _StuckEngine.remote()
    engine.refit.remote()
    start = time.monotonic()
    assert not _shutdown_engines([engine], grace_s=1.0)
    assert time.monotonic() - start < 30
    with pytest.raises(ray.exceptions.RayActorError):
        ray.get(engine.shutdown.remote(), timeout=30)


@pytest.mark.parametrize(
    "operation,payload,expected",
    [
        ("refit", {"refit_timeout_s": 30}, 90.0),
        ("refit", {"refit_timeout_s": None}, None),
        ("prepare", {"refit_info": {}}, None),
    ],
)
def test_reshard_http_timeout_follows_refit_deadline(
    operation: str, payload: dict, expected: float | None
) -> None:
    worker_class = SGLangGenerationWorker.__ray_metadata__.modified_class
    worker = worker_class.__new__(worker_class)
    worker.sglang_cfg = {"sglang_cfg": {"tp_size": 1}}
    worker._make_request = MagicMock(return_value={"success": True})
    assert worker.nccl_reshard_command(operation, payload)
    assert worker._make_request.call_args.kwargs["timeout"] == expected


def _prepared_plan(**overrides) -> dict:
    plan = {
        **_metadata(),
        "source_uses_real_reshard_op": False,
        "source_uses_golden": False,
        "misc_buffer_bytes": 1024,
        **overrides,
    }
    for info in plan["per_layer_params"]["model.layers.0"]:
        shard_dim = 1 if info["name"].endswith("down_proj.weight") else 0
        info.update(
            src_mesh_info={"mesh": [0]},
            src_placements=[{}],
            dst_mesh_info={"mesh": [1, 2]},
            dst_placements=[{"dim": shard_dim}],
        )
    return plan


@pytest.mark.parametrize("misc_buffer_bytes", [0, -1, 1.5, None])
def test_receiver_rejects_invalid_misc_buffer_bytes(
    monkeypatch, misc_buffer_bytes
) -> None:
    monkeypatch.setattr("nemo_rl.weight_sync.xferdtensor._reshard", None)
    monkeypatch.delenv("NRL_XFERDTENSOR_GOLDEN", raising=False)
    model = _model(tp_size=2)
    model.config = SimpleNamespace(model_type="qwen2")
    receiver = SGLangNcclReshardReceiver(model, tp_rank=0, tp_size=2)
    with pytest.raises(ValueError, match="misc_buffer_bytes"):
        receiver.prepare(refit_info=_prepared_plan(misc_buffer_bytes=misc_buffer_bytes))
    assert receiver.refit_info is None


def test_trainer_misc_buffer_sizes_must_agree() -> None:
    from nemo_rl.weight_sync.nccl_reshard_utils import check_misc_buffer_bytes_agree

    assert (
        check_misc_buffer_bytes_agree(
            [{"misc_buffer_bytes": 4096}, None, {"misc_buffer_bytes": 4096}]
        )
        == 4096
    )
    with pytest.raises(ValueError, match="NRL_REFIT_BUFFER_MEMORY_RATIO"):
        check_misc_buffer_bytes_agree(
            [{"misc_buffer_bytes": 4096}, {"misc_buffer_bytes": 8192}]
        )
    with pytest.raises(ValueError, match="positive int"):
        check_misc_buffer_bytes_agree([{"misc_buffer_bytes": 0}])


def test_mismatched_trainer_buffer_ratios_are_rejected(monkeypatch) -> None:
    """Two trainers with different NRL_REFIT_BUFFER_MEMORY_RATIO cannot refit."""
    from nemo_rl.utils import packed_tensor
    from nemo_rl.weight_sync.nccl_reshard_utils import check_misc_buffer_bytes_agree

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=10 * 1024**3),
    )
    plans = []
    for ratio in ("0.02", "0.04"):
        monkeypatch.setenv("NRL_REFIT_BUFFER_MEMORY_RATIO", ratio)
        packed_tensor.get_target_packed_tensor_size.cache_clear()
        plans.append(
            {"misc_buffer_bytes": packed_tensor.get_target_packed_tensor_size()}
        )
    packed_tensor.get_target_packed_tensor_size.cache_clear()
    assert plans[0] != plans[1]
    with pytest.raises(ValueError, match="disagree"):
        check_misc_buffer_bytes_agree(plans)


def test_policy_rejects_disagreeing_trainer_plans(monkeypatch) -> None:
    from nemo_rl.models.policy import lm_policy

    policy = lm_policy.Policy.__new__(lm_policy.Policy)
    policy.worker_group = MagicMock()
    plans = [{"misc_buffer_bytes": 4096}, {"misc_buffer_bytes": 8192}]
    monkeypatch.setattr(lm_policy.ray, "get", lambda _futures: plans)
    with pytest.raises(ValueError, match="disagree"):
        policy.prepare_nccl_reshard_refit_info({}, {}, 1, 2)
    plans[1] = {"misc_buffer_bytes": 4096}
    assert policy.prepare_nccl_reshard_refit_info({}, {}, 1, 2) is plans[0]


def _tie_config(monkeypatch, tied_by_source: dict[str, bool], **policy_updates) -> dict:
    def fake_from_pretrained(source, trust_remote_code=True, **overrides):
        return SimpleNamespace(
            model_type=overrides.get("model_type", "qwen2"),
            tie_word_embeddings=tied_by_source[source],
        )

    monkeypatch.setattr("transformers.AutoConfig.from_pretrained", fake_from_pretrained)
    config = _config()
    config["model_name"] = "policy-ckpt"
    config.update(policy_updates)
    return config


@pytest.mark.parametrize("tied", [True, False])
def test_setup_accepts_matching_tied_embeddings(monkeypatch, tied: bool) -> None:
    config = _tie_config(monkeypatch, {"policy-ckpt": tied, "serve-ckpt": tied})
    config["generation"]["sglang_cfg"]["model_path"] = "serve-ckpt"
    _check_model(config)


@pytest.mark.parametrize("train_tied", [True, False])
def test_setup_rejects_tied_embedding_mismatch(monkeypatch, train_tied: bool) -> None:
    config = _tie_config(
        monkeypatch, {"policy-ckpt": train_tied, "serve-ckpt": not train_tied}
    )
    config["generation"]["sglang_cfg"]["model_path"] = "serve-ckpt"
    with pytest.raises(ValueError, match="tied embeddings"):
        _check_model(config)


def test_setup_uses_trainer_tie_override_over_checkpoint(monkeypatch) -> None:
    """A model override that unties the trainer conflicts with a tied checkpoint."""
    config = _tie_config(monkeypatch, {"policy-ckpt": True})
    config["megatron_cfg"]["model_overrides"] = {
        "share_embeddings_and_output_weights": False
    }
    with pytest.raises(ValueError, match="model_overrides"):
        _check_model(config)

    config["megatron_cfg"]["model_overrides"] = {
        "share_embeddings_and_output_weights": True
    }
    _check_model(config)


def test_setup_uses_hf_tie_override_over_checkpoint(monkeypatch) -> None:
    config = _tie_config(
        monkeypatch,
        {"policy-ckpt": False},
        hf_config_overrides={"tie_word_embeddings": True},
    )
    with pytest.raises(ValueError, match="hf_config_overrides"):
        _check_model(config)
