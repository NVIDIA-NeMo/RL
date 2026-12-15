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
"""TRACE under SingleController: rows ride the routed-experts column."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from nemo_rl.quantization.trace import layout as L
from tests.unit.quantization.trace_reference import (
    encode_fc1,
    encode_fc2,
    fp4_lsb_from_packed,
)

NUM_LAYERS, TOPK, HIDDEN, INTER = 6, 8, 64, 32
GUIDED = (3, 5)


@pytest.fixture
def lay(monkeypatch):
    from nemo_rl.models.megatron import trace_apply

    monkeypatch.setenv(L.LAYERS_ENV, ":".join(str(i) for i in GUIDED))
    monkeypatch.delenv(trace_apply.QAT_LAYERS_ENV, raising=False)
    monkeypatch.setattr(trace_apply, "_LAYOUT", None)
    return L.layout_from_env(topk=TOPK, hidden_size=HIDDEN, moe_intermediate_size=INTER)


def _request(lay, tokens: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    routes = torch.stack(
        [torch.randperm(128, generator=g)[:TOPK] for _ in range(tokens * NUM_LAYERS)]
    ).view(tokens, NUM_LAYERS, TOPK)
    routes = routes.to(torch.int8)
    routes[-1] = -1
    n = tokens - 1
    codes = torch.randint(0, 256, (n, HIDDEN // 2), dtype=torch.uint8, generator=g)
    sf = torch.randint(0, 256, (n, HIDDEN // 16), dtype=torch.uint8, generator=g)
    tok = torch.rand(n, generator=g) + 0.5
    slots = torch.randint(
        0, 256, (n, TOPK * lay.fc2_slot_bytes), dtype=torch.uint8, generator=g
    )
    rows = torch.zeros((n, lay.extra_rows, TOPK), dtype=torch.uint8)
    for layer in GUIDED:
        r1, r2 = lay.fc1_records[layer], lay.fc2_records[layer]
        rows[:, r1.row_offset : r1.row_offset + r1.rows] = encode_fc1(
            lay, r1, codes, sf, tok
        )
        rows[:, r2.row_offset : r2.row_offset + r2.rows] = encode_fc2(lay, r2, slots)
    return routes, rows.numpy(), (codes, sf, tok, slots)


def test_rows_survive_carrier_padding_and_split(lay, monkeypatch):
    from nemo_rl.data_plane.schema import MICROBATCH_PADDED_FIELDS
    from nemo_rl.models.generation.vllm.quantization.trace_async import (
        append_trace_rows,
    )
    from nemo_rl.models.megatron import trace_apply

    lengths = (7, 4)
    carried, truth = [], []
    for i, tokens in enumerate(lengths):
        routes, rows, parts = _request(lay, tokens, seed=i)
        carried.append(append_trace_rows(routes, rows))
        truth.append((routes, parts))
    assert all(c.shape[1] == NUM_LAYERS + lay.extra_rows for c in carried)

    seq = max(lengths)
    pad = MICROBATCH_PADDED_FIELDS["routed_experts"]
    batch = torch.full(
        (len(lengths), seq, *carried[0].shape[1:]), pad, dtype=torch.int8
    )
    for i, c in enumerate(carried):
        batch[i, : c.shape[0]] = c
    flat = batch.transpose(0, 1).reshape(-1, *batch.shape[2:])

    cfg = SimpleNamespace(
        num_layers=NUM_LAYERS,
        moe_router_topk=TOPK,
        hidden_size=HIDDEN,
        moe_ffn_hidden_size=INTER,
    )
    fake_layers = [
        SimpleNamespace(_nrl_trace_replay=trace_apply.TraceReplay(layer))
        for layer in GUIDED
    ]
    monkeypatch.setattr(
        trace_apply, "_iter_non_mtp_moe_layers", lambda _model: iter(fake_layers)
    )
    out = trace_apply.split_trace_rows(object(), cfg, flat, lambda _cfg, t: t)

    assert out.shape == (flat.shape[0], NUM_LAYERS, TOPK)
    rows_local, _ = fake_layers[0]._nrl_trace_replay.target_entry
    got_rows = rows_local.reshape(seq, len(lengths), lay.extra_rows, TOPK)
    got_routes = out.reshape(seq, len(lengths), NUM_LAYERS, TOPK)
    for i, (tokens, (routes, (codes, sf, tok, slots))) in enumerate(
        zip(lengths, truth)
    ):
        assert torch.equal(got_routes[:tokens, i], routes)
        mine = got_rows[:, i]
        for layer in GUIDED:
            d1 = L.decode_fc1(lay, mine, layer)
            d2 = L.decode_fc2(lay, mine, layer)
            n = tokens - 1
            expect = torch.arange(seq) < n
            assert torch.equal(d1.valid, expect) and torch.equal(d2.valid, expect)
            assert torch.equal(d1.lsb[:n], fp4_lsb_from_packed(codes))
            assert torch.equal(d1.token_scale[:n], tok)
            assert torch.equal(d1.block_scale[:n].view(torch.uint8), sf)
            assert torch.equal(d2.slots[:n].reshape(n, -1), slots)


@pytest.mark.parametrize(
    ("dtype", "expert"),
    [(torch.int8, 127), (torch.int16, 128), (torch.int16, 32767), (torch.int32, 32768)],
)
def test_fc2_matches_experts_after_dispatch_and_rescales_by_probability(
    monkeypatch, dtype, expert
):
    from nemo_rl.models.megatron import trace_apply

    layout = L.TraceLayout(2, 32, 16, (1,))
    monkeypatch.setattr(trace_apply, "_LAYOUT", layout)
    slots = torch.zeros(2, layout.fc2_slot_bytes, dtype=torch.uint8)
    slots[:, 0] = torch.tensor([17, 42])
    offset = layout.fc2_code_bytes
    slots[:, offset : offset + 4] = torch.tensor([[2.0], [8.0]]).view(torch.uint8)
    rows = torch.zeros(1, layout.extra_rows, 2, dtype=torch.uint8)
    rec = layout.fc2_records[1]
    rows[:, rec.row_offset :] = encode_fc2(layout, rec, slots.view(1, -1))
    tr = trace_apply.TraceReplay(1)
    tr.active_entry = (rows, torch.tensor([[expert, 0]], dtype=dtype))
    payload = trace_apply._build_fc2_side_payload(tr, 1, 1, 32, torch.bfloat16)
    selected, valid = trace_apply._decode_fc2_side_rows(
        payload.expand(3, -1), torch.tensor([0, expert, 7]), id_dtype=dtype
    )
    tr.active_entry = (rows, torch.tensor([[expert, -1]], dtype=dtype))
    missing = trace_apply._build_fc2_side_payload(tr, 1, 1, 32, torch.bfloat16)
    _, has_match = trace_apply._decode_fc2_side_rows(
        missing, torch.tensor([0]), id_dtype=dtype
    )
    assert not has_match.item()
    tr.fc2_guide = (selected, valid, [1, 1, 1])
    tr.fc2_probs = torch.tensor([0.25, 0.75, 1.0])

    quantize = Mock()
    monkeypatch.setattr(trace_apply, "_fake_quant", quantize)
    trace_apply._fc2(tr, 1, torch.zeros(3, 16), [1, 1, 1])
    _, lsb, valid, token_scale, _ = quantize.call_args.args
    assert valid.tolist() == [True, True, False]
    assert lsb[:2, 0].tolist() == [42, 17]
    assert token_scale[:2].tolist() == [2.0, 1.5]


def test_routes_without_rows_pass_through(lay, monkeypatch):
    from nemo_rl.models.megatron import trace_apply

    cfg = SimpleNamespace(
        num_layers=NUM_LAYERS,
        moe_router_topk=TOPK,
        hidden_size=HIDDEN,
        moe_ffn_hidden_size=INTER,
    )
    fake_layer = SimpleNamespace(_nrl_trace_replay=trace_apply.TraceReplay(GUIDED[0]))
    fake_layer._nrl_trace_replay.set_target((torch.empty(0), torch.empty(0)))
    monkeypatch.setattr(
        trace_apply, "_iter_non_mtp_moe_layers", lambda _model: iter([fake_layer])
    )
    routes = torch.zeros((5, NUM_LAYERS, TOPK), dtype=torch.int8)
    assert (
        trace_apply.split_trace_rows(object(), cfg, routes, lambda _c, t: t) is routes
    )
    assert fake_layer._nrl_trace_replay.target_entry is None
    with pytest.raises(ValueError, match="extra_rows"):
        trace_apply.split_trace_rows(
            None, cfg, torch.zeros((5, NUM_LAYERS + 1, TOPK), dtype=torch.int8), None
        )


def _policy_config(**vllm_cfg):
    return {
        "model_name": "dummy-moe",
        "router_replay": {"enabled": True},
        "generation": {
            "backend": "vllm",
            "nvfp4_pertoken_rollout": {"enabled": True, "trace": {"enabled": True}},
            "vllm_cfg": {"async_engine": True, **vllm_cfg},
        },
        "megatron_cfg": {"first_last_layers_bf16": False, "env_vars": {"A": "1"}},
    }


@pytest.fixture
def vllm_config(monkeypatch):
    pytest.importorskip("transformers")
    from nemo_rl.models.generation.vllm import config

    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda *_a, **_k: SimpleNamespace(num_hidden_layers=8),
    )
    return config


@pytest.mark.parametrize("kwargs", [{}, {"async_scheduling": None}])
def test_single_controller_exports_trace_env_to_both_workers(vllm_config, kwargs):
    policy = _policy_config(expose_http_server=True)
    policy["generation"]["vllm_kwargs"] = kwargs.copy()
    vllm_config.normalize_nvfp4_pertoken_policy_config(
        policy, entry_point="single_controller"
    )
    env = {"NRL_TRACE_LAYERS": "4:5:6:7", "NRL_TRACE_QAT_LAYERS": "0:1:2:3:4:5:6:7"}
    assert policy["generation"]["vllm_cfg"]["env_vars"] == env
    assert policy["megatron_cfg"]["env_vars"] == {"A": "1", **env}
    assert policy["generation"]["vllm_kwargs"]["async_scheduling"] is False


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda p: p["generation"]["vllm_cfg"].update(async_engine=False),
            "async_engine",
        ),
        (
            lambda p: p["generation"]["vllm_cfg"].update(http_api_server_count=2),
            "http_api_server_count",
        ),
        (
            lambda p: p["generation"]
            .setdefault("vllm_kwargs", {})
            .update(data_parallel_size=2),
            "data_parallel_size",
        ),
        (
            lambda p: p["generation"]
            .setdefault("vllm_kwargs", {})
            .update(async_scheduling=True),
            "async_scheduling",
        ),
        (lambda p: p["router_replay"].update(enabled=False), "router replay"),
        (
            lambda p: p["generation"]["vllm_cfg"].update(tensor_parallel_size=2),
            "expert_parallel_size",
        ),
    ],
)
def test_trace_rejects_unsupported_rollout_settings(vllm_config, change, match):
    policy = _policy_config()
    change(policy)
    with pytest.raises(ValueError, match=match):
        vllm_config.normalize_nvfp4_pertoken_policy_config(
            policy, entry_point="single_controller"
        )


def test_nvfp4_pertoken_accepts_expert_parallel_over_tp(vllm_config):
    gen = {
        "backend": "vllm",
        "nvfp4_pertoken_rollout": {"enabled": True, "trace": {"enabled": True}},
        "vllm_cfg": {
            "pipeline_parallel_size": 1,
            "tensor_parallel_size": 2,
            "expert_parallel_size": 2,
            "kv_cache_dtype": "auto",
            "precision": "bfloat16",
        },
    }
    assert (
        vllm_config.validate_nvfp4_pertoken_generation(gen, is_eval=False) is not None
    )
    gen["refit_transport"] = "nccl_reshard"
    assert (
        vllm_config.validate_nvfp4_pertoken_generation(gen, is_eval=False) is not None
    )
    gen["refit_transport"] = None
    gen["vllm_cfg"]["expert_parallel_size"] = 4
    with pytest.raises(ValueError, match="EP=1 or EP=TP"):
        vllm_config.validate_nvfp4_pertoken_generation(gen, is_eval=False)


def test_trace_rejects_entry_points_that_drop_the_rows(vllm_config):
    with pytest.raises(ValueError, match="single_controller"):
        vllm_config.normalize_nvfp4_pertoken_policy_config(
            _policy_config(), entry_point="grpo"
        )
    policy = _policy_config()
    policy["generation"]["nvfp4_pertoken_rollout"]["trace"]["enabled"] = False
    vllm_config.normalize_nvfp4_pertoken_policy_config(policy, entry_point="grpo")
    assert "env_vars" not in policy["generation"]["vllm_cfg"]


@pytest.mark.mcore
def test_qat_precision_recipe_keeps_routed_experts_bf16():
    pytest.importorskip("megatron.core")
    pytest.importorskip("megatron.bridge")
    from pathlib import Path

    from nemo_rl.models.megatron.setup import (
        _validate_nvfp4_pertoken_precision_recipe,
        load_quantization_recipe,
    )

    root = Path(__file__).resolve().parents[3] / "examples/te_precision"
    qat = load_quantization_recipe(str(root / "all_bf16_trace_qat.yaml"))
    _validate_nvfp4_pertoken_precision_recipe(qat, layer=0, trace=True)
    with pytest.raises(ValueError, match="experts.linear_fc1"):
        _validate_nvfp4_pertoken_precision_recipe(qat, layer=0, trace=False)
    nvfp4 = load_quantization_recipe(str(root / "attn_bf16_mlp_nvfp4.yaml"))
    with pytest.raises(ValueError, match="all_bf16_trace_qat.yaml.*experts.linear_fc1"):
        _validate_nvfp4_pertoken_precision_recipe(nvfp4, layer=0, trace=True)


@pytest.mark.parametrize(
    "experts,dtype", [(128, torch.int8), (129, torch.int16), (32769, torch.int32)]
)
def test_trace_jagged_group_matches_padded_routes(experts, dtype):
    from nemo_rl.experience.rollout_reassembler import RolloutReassembler
    from nemo_rl.models.generation.interfaces import resolve_routed_experts_dtype

    assert resolve_routed_experts_dtype(experts) == dtype
    worker = RolloutReassembler(
        None,
        partition_id="train",
        staging_partition="stage",
        pad_token_id=0,
        max_seq_len=16,
        router_replay_enabled=True,
        route_dtype=str(dtype).split(".")[-1],
    )
    routes = torch.full((4, 5, 2), -1, dtype=dtype)
    routes[0, 0, 0] = experts - 1
    routes[1, 1, 1] = 10
    rows = [
        SimpleNamespace(valid=True, token_ids=list(range(4)), routed_experts=routes),
        SimpleNamespace(valid=False, token_ids=[], routed_experts=None),
        SimpleNamespace(valid=True, token_ids=[1, 2], routed_experts=None),
    ]
    metrics = {}
    packed = worker._build_routed_experts_tensor(
        rows, seq_lens=[4, 3, 2], metrics=metrics
    )
    assert packed.dtype == dtype and packed.offsets().tolist() == [0, 4, 7, 9]
    assert torch.equal(packed.values()[:4], routes)
    assert (packed.values()[4:] == -1).all()
    assert metrics["finalize/routed_experts_row_coverage"] == 0.5
    assert metrics["finalize/routed_experts_sentinel_token_fraction"] == pytest.approx(
        2 / 6
    )
