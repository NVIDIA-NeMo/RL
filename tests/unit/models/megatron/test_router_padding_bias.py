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

"""CPU regressions for padding-independent expert-bias updates."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.mcore


@pytest.mark.parametrize(
    "overrides,rejected",
    [
        ({}, False),
        ({"moe_router_bias_update_rate": 0.001}, False),
        ({"moe_expert_capacity_factor": 1.0}, True),
        ({"moe_expert_rank_capacity_factor": 1.0}, True),
        ({"moe_pad_experts_for_cuda_graph_inference": True}, True),
        ({"moe_token_dropping": True}, True),
        (
            {
                "moe_router_load_balancing_type": "seq_aux_loss",
                "moe_aux_loss_coeff": 0.01,
            },
            True,
        ),
        ({"moe_router_load_balancing_type": "seq_aux_loss"}, False),
        ({"routing_type": "sinkhorn"}, True),
        ({"routing_type": "sinkhorn", "frozen_expert_bias": True}, True),
        ({"routing_type": "quantile_balancing"}, True),
        (
            {
                "routing_type": "quantile_balancing",
                "qb_estimation_scope": "global_batch",
            },
            True,
        ),
        (
            {"routing_type": "quantile_balancing", "frozen_expert_bias": True},
            True,
        ),
        (
            {
                "routing_type": "quantile_balancing",
                "qb_estimation_scope": "global_batch",
                "frozen_expert_bias": True,
            },
            False,
        ),
        (
            {
                "routing_type": "quantile_balancing",
                "qb_estimation_scope": "global_batch",
                "frozen_expert_bias": True,
                "moe_token_dropping": True,
            },
            True,
        ),
    ],
)
def test_forest_allows_bias_updates_but_keeps_other_router_guards(
    monkeypatch, overrides, rejected
):
    from nemo_rl.models.megatron import common
    from nemo_rl.models.policy.workers import megatron_policy_worker as module

    class Router:
        pass

    class TopKRouter(Router):
        pass

    config = SimpleNamespace(
        moe_expert_capacity_factor=None,
        moe_expert_rank_capacity_factor=None,
        moe_pad_experts_for_cuda_graph_inference=False,
        moe_token_dropping=False,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_bias_update_rate=0.0,
    )
    router_keys = ("routing_type", "qb_estimation_scope", "frozen_expert_bias")
    router = TopKRouter()
    router.config = config
    router.routing_type = overrides.get("routing_type", "none")
    router.qb_estimation_scope = overrides.get("qb_estimation_scope", "micro_batch")
    router.enable_expert_bias = True
    router.frozen_expert_bias = overrides.get("frozen_expert_bias", False)
    for key, value in overrides.items():
        if key not in router_keys:
            setattr(config, key, value)
    monkeypatch.setattr(common, "Router", Router)
    monkeypatch.setattr(common, "TopKRouter", TopKRouter)
    monkeypatch.setattr(
        common,
        "_unwrapped_chunks",
        lambda _: [SimpleNamespace(modules=lambda: [router], config=config)],
    )
    worker = SimpleNamespace(
        model=object(), cfg={"sequence_packing": {"enabled": False}}
    )
    validate = module.MegatronPolicyWorkerImpl.configure_forest_router_padding
    if rejected:
        with pytest.raises(ValueError, match="dropless per-token MoE routing"):
            validate(worker)
    else:
        validate(worker)
    assert config.moe_router_bias_update_rate == overrides.get(
        "moe_router_bias_update_rate", 0.0
    )


def _unmaskable(*_args, **_kwargs):
    raise ValueError(
        "Expert-bias padding masks are unsupported for "
        "HybridBlock chunkwise context parallelism."
    )


@pytest.mark.parametrize("critic", [False, True])
def test_forest_rejects_model_that_cannot_mask_router_padding(monkeypatch, critic):
    """A policy or critic with live expert-bias updates that cannot take a padding
    mask (e.g. chunkwise CP) fails Forest setup."""
    from nemo_rl.models.megatron import common
    from nemo_rl.models.policy.workers import megatron_policy_worker as policy
    from nemo_rl.models.value.workers import megatron_value_worker as value

    monkeypatch.setattr(common, "model_needs_router_padding_mask", _unmaskable)
    monkeypatch.setattr(common, "_unwrapped_chunks", lambda _model: [])
    packing = {"sequence_packing": {"enabled": True}}
    if critic:
        worker = SimpleNamespace(
            model=object(),
            _policy_like_cfg=packing,
            _forest_router_padding_mask=False,
        )
        validate = value.MegatronValueWorkerImpl.configure_forest_router_padding
    else:
        worker = SimpleNamespace(model=object(), cfg=packing)
        validate = policy.MegatronPolicyWorkerImpl.configure_forest_router_padding

    with pytest.raises(ValueError, match="Forest training needs a router padding mask"):
        validate(worker)
    if critic:
        assert worker._forest_router_padding_mask is False


@pytest.mark.parametrize("needs_mask", [False, True])
def test_forest_critic_masks_router_padding_when_needed(monkeypatch, needs_mask):
    from nemo_rl.models.megatron import common
    from nemo_rl.models.value.workers import megatron_value_worker as value

    monkeypatch.setattr(
        common, "model_needs_router_padding_mask", lambda *_a, **_k: needs_mask
    )
    monkeypatch.setattr(common, "_unwrapped_chunks", lambda _model: [])
    worker = SimpleNamespace(
        model=object(),
        _policy_like_cfg={"sequence_packing": {"enabled": False}},
        _forest_router_padding_mask=False,
    )

    value.MegatronValueWorkerImpl.configure_forest_router_padding(worker)

    assert worker._forest_router_padding_mask is needs_mask


def _processed(monkeypatch, multiple, enabled=True, lengths=True):
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.megatron import data as module

    monkeypatch.setattr(module, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_context_parallel_world_size", lambda: 1)
    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4]]),
        "token_mask": torch.tensor([[0, 0, 1, 1]]),
    }
    if lengths:
        batch["input_lengths"] = torch.tensor([4])
    return module.process_microbatch(
        BatchedDataDict(batch),
        pack_sequences=False,
        pad_individual_seqs_to_multiple_of=multiple,
        create_nonpacked_router_padding_mask=enabled,
    )


def test_nonpacked_padding_does_not_change_expert_bias(monkeypatch):
    from megatron.core.transformer.moe.moe_utils import get_updated_expert_bias
    from megatron.core.transformer.moe.router import TopKRouter

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    results = []
    for multiple in (4, 8):
        processed = _processed(monkeypatch, multiple)
        router = TopKRouter.__new__(TopKRouter)
        torch.nn.Module.__init__(router)
        router.enable_expert_bias = True
        router.local_tokens_per_expert = torch.zeros(4, dtype=torch.long)
        # Four real tokens balance the experts; padding alone favors expert0.
        routes = torch.zeros((multiple, 4), dtype=torch.bool)
        routes[:4] = torch.eye(4, dtype=torch.bool)
        routes[4:, 0] = True
        router._apply_expert_bias(routes, padding_mask=processed.padding_mask)
        assert router.local_tokens_per_expert.tolist() == [1, 1, 1, 1]
        results.append(
            get_updated_expert_bias(
                router.local_tokens_per_expert,
                torch.zeros(4),
                0.001,
                tp_dp_cp_group=object(),
            )
        )
        # The first two real tokens have no policy loss but must still count.
        assert not processed.padding_mask[0, :4].any()
    assert torch.equal(results[0], results[1])
    assert torch.count_nonzero(results[0]) == 0


def test_nonpacked_router_mask_is_opt_in(monkeypatch):
    assert _processed(monkeypatch, 8, enabled=False).padding_mask is None


def test_nonpacked_router_mask_requires_lengths(monkeypatch):
    with pytest.raises(ValueError, match="require input lengths"):
        _processed(monkeypatch, 8, lengths=False)


@pytest.mark.parametrize(
    "enabled,rate,frozen,has_bias,expected",
    [
        (False, 0.001, False, True, False),
        (True, 0.0, False, True, False),
        (True, 0.001, True, True, False),
        (True, 0.001, False, False, False),
        (True, 0.001, False, True, True),
    ],
)
def test_router_mask_uses_effective_update_config(
    enabled, rate, frozen, has_bias, expected
):
    from nemo_rl.models.megatron.common import model_needs_router_padding_mask

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                moe_router_enable_expert_bias=enabled, moe_router_bias_update_rate=rate
            )
            self.expert_bias = torch.zeros(4) if has_bias else None
            self.frozen_expert_bias = frozen

        def forward(self, input_ids, padding_mask=None):
            return input_ids

    assert model_needs_router_padding_mask(Model()) is expected


@pytest.mark.parametrize("chunkwise", [False, True])
def test_router_mask_rejects_unsupported_model(chunkwise):
    from nemo_rl.models.megatron.common import model_needs_router_padding_mask

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                moe_router_enable_expert_bias=True, moe_router_bias_update_rate=0.001
            )
            self.expert_bias = torch.zeros(4)
            self.decoder = SimpleNamespace(
                _has_linear_layer_with_chunkwise_cp=chunkwise
            )

        def forward(self, input_ids):
            return input_ids

    class MaskModel(Model):
        def forward(self, input_ids, padding_mask=None):
            return input_ids

    with pytest.raises(ValueError, match="padding_mask|context parallelism"):
        model_needs_router_padding_mask(MaskModel() if chunkwise else Model())


def test_nonpacked_router_mask_preserves_unequal_row_lengths(monkeypatch):
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.megatron import data as module

    monkeypatch.setattr(module, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_context_parallel_world_size", lambda: 1)
    processed = module.process_microbatch(
        BatchedDataDict(
            {
                "input_ids": torch.tensor([[1, 2, 0, 0], [3, 4, 5, 6]]),
                "input_lengths": torch.tensor([2, 4]),
                "token_mask": torch.tensor([[0, 1, 0, 0], [0, 0, 1, 1]]),
            }
        ),
        pack_sequences=False,
        pad_individual_seqs_to_multiple_of=8,
        create_nonpacked_router_padding_mask=True,
    )
    assert processed.padding_mask.tolist() == [
        [False, False, True, True, True, True, True, True],
        [False, False, False, False, True, True, True, True],
    ]


def _packed_batch():
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    # Real token ids are nonzero, so they identify every non-padding position.
    return BatchedDataDict(
        {
            "input_ids": torch.tensor([[11, 12, 13, 0, 0], [21, 22, 23, 24, 25]]),
            "input_lengths": torch.tensor([3, 5]),
            "token_mask": torch.tensor([[0, 1, 1, 0, 0], [0, 0, 1, 1, 1]]),
        }
    )


@pytest.mark.parametrize("multiple", [4, 8])
def test_packed_padding_does_not_change_expert_bias(monkeypatch, multiple):
    from megatron.core.transformer.moe.router import TopKRouter

    from nemo_rl.models.megatron import data as module

    monkeypatch.setattr(module, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_context_parallel_world_size", lambda: 1)
    processed = module.process_microbatch(
        _packed_batch(),
        seq_length_key="input_lengths",
        pack_sequences=True,
        pad_individual_seqs_to_multiple_of=multiple,
        create_packed_seq_padding_mask=True,
    )
    real = processed.input_ids[0] != 0
    assert processed.padding_mask is not None
    # Exactly the per-sequence alignment padding is masked.
    assert torch.equal(processed.padding_mask.reshape(-1), ~real)

    router = TopKRouter.__new__(TopKRouter)
    torch.nn.Module.__init__(router)
    router.enable_expert_bias = True
    router.local_tokens_per_expert = torch.zeros(4, dtype=torch.long)
    # Real tokens cycle over the experts; padding alone favors expert0.
    routes = torch.zeros((real.numel(), 4), dtype=torch.bool)
    routes[real.nonzero().squeeze(1), torch.arange(int(real.sum())) % 4] = True
    routes[~real, 0] = True
    router._apply_expert_bias(routes, padding_mask=processed.padding_mask)
    assert router.local_tokens_per_expert.tolist() == [2, 2, 2, 2]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("model_slices_cp", [False, True])
def test_packed_router_mask_with_alltoall_dispatcher(
    monkeypatch, enabled, model_slices_cp
):
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.megatron import data as module

    # Keep the iterator's device move on CPU for this regression.
    monkeypatch.setattr(BatchedDataDict, "to", lambda self, device: self)
    monkeypatch.setattr(module, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_context_parallel_world_size", lambda: 1)
    batch = _packed_batch()
    batch.micro_batch_indices = [[[0, 2]]]
    batch.micro_batch_lengths = [[8]]
    cfg = {
        "megatron_cfg": {
            "tensor_model_parallel_size": 2,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1,
            "sequence_parallel": True,
            "moe_token_dispatcher_type": "alltoall",
            "moe_hybridep_prepad_packed_inputs": True,
        },
        "sequence_packing": {"enabled": True},
        "dynamic_batching": {"enabled": False},
        "make_sequence_length_divisible_by": 4,
    }
    iterator, *_ = module.get_microbatch_iterator(
        batch,
        cfg,
        mbs=1,
        straggler_timer=None,
        seq_length_key="input_lengths",
        create_router_padding_mask=enabled,
        model_slices_context_parallel_inputs=model_slices_cp,
    )
    processed = next(iterator)
    if enabled:
        real = processed.input_ids[0] != 0
        assert torch.equal(processed.padding_mask.reshape(-1), ~real)
        # Lengths 3 and 5 align to 4 and 8; HybridEP prepadding adds nothing.
        assert processed.input_ids.shape[1] == 12
    else:
        assert processed.padding_mask is None


@pytest.mark.parametrize("chunkwise", [False, True])
def test_nested_language_decoder_router_mask(chunkwise):
    from nemo_rl.models.megatron.common import model_needs_router_padding_mask

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                moe_router_enable_expert_bias=True, moe_router_bias_update_rate=0.001
            )
            self.expert_bias = torch.zeros(4)
            self.language_model = SimpleNamespace(
                decoder=SimpleNamespace(_has_linear_layer_with_chunkwise_cp=chunkwise)
            )

        def forward(self, input_ids, padding_mask=None):
            return input_ids

    if chunkwise:
        with pytest.raises(ValueError, match="chunkwise context parallelism"):
            model_needs_router_padding_mask(Model())
    else:
        assert model_needs_router_padding_mask(Model())


@pytest.mark.parametrize("packing", [False, True])
def test_self_packing_expert_bias_rejected_at_setup(packing):
    from nemo_rl.models.megatron.common import model_needs_router_padding_mask

    class Model(torch.nn.Module):
        model_owns_packing = True

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                moe_router_enable_expert_bias=True, moe_router_bias_update_rate=0.001
            )
            self.expert_bias = torch.zeros(4)

        def forward(self, input_ids, padding_mask=None):
            return input_ids

    if packing:
        with pytest.raises(ValueError, match="model-owned sequence packing"):
            model_needs_router_padding_mask(Model(), pack_sequences=packing)
    else:
        assert model_needs_router_padding_mask(Model(), pack_sequences=packing)


def test_delegated_packing_cannot_silently_drop_router_mask(monkeypatch):
    from nemo_rl.models.megatron import data as module

    monkeypatch.setattr(module, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_context_parallel_world_size", lambda: 1)
    with pytest.raises(NotImplementedError, match="real-token validity"):
        module.process_microbatch(
            _packed_batch(),
            seq_length_key="input_lengths",
            pack_sequences=True,
            delegate_pack_to_model=True,
            pad_individual_seqs_to_multiple_of=4,
            create_packed_seq_padding_mask=True,
        )


@pytest.mark.parametrize("bias_updates", [False, True])
def test_hybridep_self_packing_requests_mask_only_for_bias_updates(
    monkeypatch, bias_updates
):
    """HybridEP with model-owned packing (e.g. Qwen3.5) and expert-bias updates off.

    The iterator must not request a router padding mask the self-packing model
    cannot carry; an expert-bias request is still rejected.
    """
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.megatron import data as module

    monkeypatch.setattr(BatchedDataDict, "to", lambda self, device: self)
    monkeypatch.setattr(module, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_context_parallel_world_size", lambda: 1)
    batch = _packed_batch()
    batch.micro_batch_indices = [[[0, 2]]]
    batch.micro_batch_lengths = [[8]]
    cfg = {
        "megatron_cfg": {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 1,
            "sequence_parallel": False,
            "moe_token_dispatcher_type": "flex",
            "moe_flex_dispatcher_backend": "hybridep",
        },
        "sequence_packing": {"enabled": True},
        "dynamic_batching": {"enabled": False},
        "make_sequence_length_divisible_by": 4,
    }
    iterator, *_ = module.get_microbatch_iterator(
        batch,
        cfg,
        mbs=1,
        straggler_timer=None,
        seq_length_key="input_lengths",
        delegate_pack_to_model=True,
        create_router_padding_mask=bias_updates,
    )
    if bias_updates:
        with pytest.raises(NotImplementedError, match="real-token validity"):
            next(iterator)
    else:
        processed = next(iterator)
        # The model still receives unpacked rows to pack itself, with no mask.
        assert processed.padding_mask is None
        assert processed.input_ids_cp_sharded.shape == (2, 8)


@pytest.mark.parametrize("chunkwise", [False, True])
def test_prepacked_hybridep_chunkwise_fallback(monkeypatch, caplog, chunkwise):
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.megatron import data as module
    from nemo_rl.models.megatron.common import model_needs_router_padding_mask

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                moe_router_enable_expert_bias=True, moe_router_bias_update_rate=0.001
            )
            self.expert_bias = torch.zeros(4)
            self.language_model = SimpleNamespace(
                decoder=SimpleNamespace(_has_linear_layer_with_chunkwise_cp=chunkwise)
            )

        def forward(self, input_ids, padding_mask=None):
            if chunkwise:
                assert padding_mask is None
            else:
                assert padding_mask is not None
            return input_ids

    model = Model()
    create_mask = model_needs_router_padding_mask(
        model, pack_sequences=True, allow_unmasked_chunkwise_cp=chunkwise
    )
    assert len(caplog.records) == int(chunkwise)
    if chunkwise:
        assert "Padding tokens will contribute" in caplog.text
    monkeypatch.setattr(BatchedDataDict, "to", lambda self, device: self)
    monkeypatch.setattr(module, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        module, "get_context_parallel_world_size", lambda: 2 if chunkwise else 1
    )
    cfg = {
        "megatron_cfg": {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 2 if chunkwise else 1,
            "sequence_parallel": False,
            "moe_token_dispatcher_type": "flex",
            "moe_flex_dispatcher_backend": "hybridep",
            "moe_router_enable_expert_bias": True,
        },
        "sequence_packing": {"enabled": True, "fuse_loss": True},
        "dynamic_batching": {"enabled": False},
        "make_sequence_length_divisible_by": 4,
    }
    batch = BatchedDataDict(
        {
            "input_ids": torch.tensor([[11, 12, 13, 0, 21, 22, 23, 24, 25, 0, 0, 0]]),
            "input_lengths": torch.tensor([12]),
            "cu_seqlens": [torch.tensor([0, 3, 8], dtype=torch.int32)],
            "cu_seqlens_padded": [torch.tensor([0, 4, 12], dtype=torch.int32)],
        }
    )
    iterator, *_ = module.get_microbatch_iterator(
        batch,
        cfg,
        mbs=1,
        straggler_timer=None,
        create_router_padding_mask=create_mask,
        allow_unmasked_chunkwise_cp=chunkwise,
        model_slices_context_parallel_inputs=True,
    )
    processed = next(iterator)
    model(processed.input_ids_cp_sharded, padding_mask=processed.padding_mask)
    assert model.config.moe_router_enable_expert_bias
    assert model.config.moe_router_bias_update_rate == 0.001
    assert cfg["megatron_cfg"]["moe_flex_dispatcher_backend"] == "hybridep"
    assert len(caplog.records) == int(chunkwise)


@pytest.mark.parametrize(
    "excluded,expected",
    [
        ([True, False], [21, 22, 23, 24, 25]),
        # A later excluded row must not shift the earlier rows' packed offsets.
        ([False, True], [11, 12, 13]),
        ([True, True], []),
    ],
)
@pytest.mark.parametrize("pack", [False, True])
def test_forest_excluded_rows_never_reach_expert_bias(
    monkeypatch, pack, excluded, expected
):
    from nemo_rl.data_plane.schema import ROUTER_EXCLUDED_ROWS
    from nemo_rl.models.megatron import data as module

    monkeypatch.setattr(module, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(module, "get_context_parallel_world_size", lambda: 1)
    batch = _packed_batch()
    # Excluded rows are Forest padding: real-looking tokens that must not vote.
    batch[ROUTER_EXCLUDED_ROWS] = torch.tensor(excluded)
    kwargs = (
        dict(
            seq_length_key="input_lengths",
            pack_sequences=True,
            pad_individual_seqs_to_multiple_of=4,
            create_packed_seq_padding_mask=True,
        )
        if pack
        else dict(
            pack_sequences=False,
            pad_individual_seqs_to_multiple_of=1,
            create_nonpacked_router_padding_mask=True,
        )
    )
    processed = module.process_microbatch(batch, **kwargs)
    counted = ~processed.padding_mask.reshape(-1)
    tokens = processed.input_ids.reshape(-1)[counted]
    assert tokens.tolist() == expected


def test_router_cu_seqlens_collapses_excluded_rows_in_place():
    from nemo_rl.data_plane.schema import ROUTER_EXCLUDED_ROWS
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.megatron.data import _router_cu_seqlens

    cu_seqlens = torch.tensor([0, 3, 8, 10], dtype=torch.int32)
    assert _router_cu_seqlens(cu_seqlens, BatchedDataDict({})) is cu_seqlens
    batch = BatchedDataDict({ROUTER_EXCLUDED_ROWS: torch.tensor([False, True, False])})
    result = _router_cu_seqlens(cu_seqlens, batch)
    assert result.dtype == torch.int32
    assert result.tolist() == [0, 3, 3, 5]


def test_router_valid_lengths_needs_one_flag_per_row():
    from nemo_rl.data_plane.schema import ROUTER_EXCLUDED_ROWS
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.models.megatron.data import _router_valid_lengths

    lengths = torch.tensor([3, 5])
    assert _router_valid_lengths(lengths, BatchedDataDict({})) is lengths
    batch = BatchedDataDict({ROUTER_EXCLUDED_ROWS: torch.tensor([True, False, False])})
    with pytest.raises(ValueError, match="one flag per row"):
        _router_valid_lengths(lengths, batch)


def test_forest_router_check_allows_bias_updates_but_not_capacity():
    from megatron.core.transformer.moe.router import TopKRouter

    from nemo_rl.models.megatron.common import validate_forest_routers

    router = TopKRouter.__new__(TopKRouter)
    torch.nn.Module.__init__(router)
    router.routing_type = "none"
    router.enable_expert_bias = True
    router.frozen_expert_bias = False
    router.config = SimpleNamespace(
        moe_expert_capacity_factor=None,
        moe_expert_rank_capacity_factor=None,
        moe_pad_experts_for_cuda_graph_inference=False,
        moe_token_dropping=False,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_bias_update_rate=0.001,
    )
    model = torch.nn.Sequential(router)
    model.config = router.config
    validate_forest_routers(model, pack_sequences=False)
    router.config.moe_expert_capacity_factor = 1.0
    with pytest.raises(ValueError, match="dropless"):
        validate_forest_routers(model, pack_sequences=False)
