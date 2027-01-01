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

# NOTE: vllm_backend imports `vllm` eagerly at module top, so it is only imported
# inside the test bodies (which are marked @pytest.mark.vllm). This keeps the
# module collectable in the non-vllm unit lane, where these tests are deselected.

import contextlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
import torch
from safetensors.torch import save_file


def _patch_native_mxfp8_kernel(
    monkeypatch: pytest.MonkeyPatch, kernel_type: type
) -> None:
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.mxfp8.flashinfer.FlashInferTrtllmMxfp8LinearKernel",
        kernel_type,
        raising=False,
    )


def _make_collective_update_extension(backend, *, extension_cls: type | None = None):
    extension_cls = extension_cls or backend.VllmInternalWorkerExtension
    ext = extension_cls.__new__(extension_cls)
    state_info = object()
    ext.state_dict_info = {"model.weight": state_info}
    ext.model_update_group = object()
    ext.model_runner = SimpleNamespace(
        model=torch.nn.Module(),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(architectures=[]),
            quant_config=None,
            speculative_config=None,
        ),
        drafter=None,
    )
    ext.model_runner.get_model = lambda: ext.model_runner.model
    ext.model_config = object()
    ext.device = object()
    return ext, state_info


@pytest.mark.vllm
@pytest.mark.parametrize("speculator_type", ["eagle3", "dflash", "dspark"])
def test_prepare_refit_info_builds_common_speculator_manifest(
    monkeypatch, speculator_type
):
    from nemo_rl.models.generation.vllm import vllm_backend

    draft_model = object()
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=torch.nn.Module(),
        get_draft_model=lambda: draft_model,
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(method=speculator_type)
        ),
    )
    monkeypatch.setattr(
        vllm_backend,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    state_dict_info = {
        "model.weight": ((2,), torch.float32),
        "draft.model.weight": ((2,), torch.float32),
    }

    ext.prepare_refit_info(state_dict_info)

    assert ext._draft_runtime_adapter is not None
    assert ext._draft_runtime_adapter.model is draft_model
    assert ext._model_update_manifest is not None
    assert ext._model_update_manifest.target.ordered_names == ("model.weight",)
    assert ext._model_update_manifest.draft is not None
    assert ext._model_update_manifest.draft.ordered_names == ("draft.model.weight",)


@pytest.mark.vllm
@pytest.mark.parametrize("include_draft", [True, False])
def test_prepare_nccl_reshard_refit_info_builds_manifest(
    monkeypatch, include_draft: bool
) -> None:
    from nemo_rl.models.generation.vllm import vllm_backend

    draft_model = object()
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        get_draft_model=lambda: draft_model,
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(method="dflash")
        ),
    )
    ext.pp_comm_groups = {}
    ext._uses_unquantized_flashinfer_trtllm = lambda: False
    ext._validate_native_layerwise_refit = MagicMock()
    ext.build_hf_to_local_param_map = MagicMock(return_value={})
    monkeypatch.setattr(
        vllm_backend,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )

    monkeypatch.setattr(
        "nemo_rl.weight_sync.xferdtensor.follow_source_reshard_path",
        lambda source_uses_real_op: None,
    )
    bulk = {
        "name": "model.layers.0.weight",
        "src_placements": [],
        "dst_placements": [],
    }
    meta = {"shape": [2], "dtype": "torch.float32"}
    misc_meta = {"model.norm.weight": meta}
    if include_draft:
        misc_meta["draft.model.weight"] = meta
    ext.prepare_nccl_reshard_refit_info(
        {
            "layer_names": ["model.layers.0"],
            "per_layer_params": {"model.layers.0": [bulk]},
            "source_uses_real_reshard_op": False,
            "misc_meta": misc_meta,
        }
    )

    assert ext._draft_runtime_adapter is not None
    assert ext._draft_runtime_adapter.model is draft_model
    manifest = ext._model_update_manifest
    assert manifest is not None
    assert manifest.target.ordered_names == (bulk["name"], "model.norm.weight")
    if include_draft:
        assert manifest.draft is not None
        assert manifest.draft.ordered_names == ("draft.model.weight",)
    else:
        assert manifest.draft is None
        process = MagicMock()
        ext._maybe_process_draft_after_loading(process)
        process.assert_not_called()
    ext._validate_native_layerwise_refit.assert_called_once_with("nccl_reshard")


@pytest.mark.vllm
def test_reshard_context_parallel_defaults() -> None:
    from dataclasses import fields

    from vllm.engine.arg_utils import EngineArgs

    from nemo_rl.config.utils import VLLM_RESHARD_CP_KEYS

    defaults = {field.name: field.default for field in fields(EngineArgs)}
    assert [defaults[key] for key in VLLM_RESHARD_CP_KEYS] == [1, 1]


@pytest.mark.vllm
@pytest.mark.parametrize(
    "owns_draft,refits_draft", [(True, False), (False, False), (True, True)]
)
def test_reshard_refreshes_derived_weights_only_on_static_draft_owner(
    monkeypatch: pytest.MonkeyPatch, owns_draft: bool, refits_draft: bool
) -> None:
    from nemo_rl.models.generation.vllm.vllm_backend import VllmInternalWorkerExtension

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    ext.pp_comm_groups = {}
    ext.nccl_reshard_refit_info = {"layer_names": []}
    ext._receive_and_load_misc_params = MagicMock()
    ext._draft_runtime_adapter = SimpleNamespace(is_owner=owns_draft)
    ext._model_update_manifest = SimpleNamespace(
        draft=object() if refits_draft else None
    )
    published = []
    refreshed = []
    ext.model_runner = SimpleNamespace(
        on_target_weights_replaced=lambda: refreshed.append(published[-1])
    )
    for name in ("Stream", "synchronize", "empty_cache"):
        monkeypatch.setattr(torch.cuda, name, MagicMock())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)

    for version in (1, 2):
        assert ext._nccl_reshard_refit_impl(lambda: published.append(version))
    # A failed finalization must never publish a partial target to the drafter.
    with pytest.raises(RuntimeError, match="finalize failed"):
        ext._nccl_reshard_refit_impl(
            MagicMock(side_effect=RuntimeError("finalize failed"))
        )
    assert refreshed == ([1, 2] if owns_draft and not refits_draft else [])


@pytest.mark.vllm
def test_prepare_refit_info_rejects_trtllm_moe_draft_before_first_refit(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    draft_model = object()
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        get_draft_model=lambda: draft_model,
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(method="dflash")
        ),
    )
    monkeypatch.setattr(
        vllm_backend,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )
    monkeypatch.setattr(
        vllm_backend,
        "_model_uses_unquantized_flashinfer_trtllm",
        lambda model: model is draft_model,
    )
    monkeypatch.setattr(ext, "_uses_unquantized_flashinfer_trtllm", lambda: True)
    monkeypatch.setattr(ext, "_mtp_drafter_refit_enabled", lambda: False)

    with pytest.raises(RuntimeError, match="draft model with TRTLLM MoE layers"):
        ext.prepare_refit_info(
            {
                "model.weight": ((2,), torch.float32),
                "draft.model.weight": ((2,), torch.float32),
            }
        )
    assert not hasattr(ext, "state_dict_info")


@pytest.mark.vllm
@pytest.mark.parametrize("transport", ["ipc", "collective", "nccl_reshard"])
def test_native_refit_validation_accepts_dense_draft(monkeypatch, transport):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=torch.nn.Module())
    ext._model_update_manifest = _draft_manifest()
    ext._draft_runtime_adapter = _draft_adapter(model=torch.nn.Linear(2, 2))
    monkeypatch.setattr(ext, "_uses_unquantized_flashinfer_trtllm", lambda: True)
    monkeypatch.setattr(ext, "_uses_fp8_kv_cache", lambda: False)
    monkeypatch.setattr(ext, "_mtp_drafter_refit_enabled", lambda: False)

    ext._validate_native_layerwise_refit(transport)


def _draft_manifest(*, draft_owner_ranks=(0,)):
    from nemo_rl.models.generation.vllm.speculator_runtime import ModelUpdateManifest

    return ModelUpdateManifest.from_names(
        {
            "model.weight": ((2,), torch.float32),
            "draft.model.weight": ((2,), torch.float32),
        },
        target_owner_ranks=(0,),
        draft_owner_ranks=draft_owner_ranks,
    )


def _draft_adapter(*, model, pp_rank=0, pp_size=1):
    from nemo_rl.models.generation.vllm.speculator_runtime import DraftRuntimeAdapter

    return DraftRuntimeAdapter(
        model=model,
        pp_size=pp_size,
        is_owner=pp_rank == pp_size - 1,
    )


@pytest.mark.vllm
def test_prepare_refit_info_rejects_draft_keys_for_unsupported_speculator(
    monkeypatch,
):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.speculator_runtime import (
        SpeculatorRuntimeError,
    )

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(speculative_config=SimpleNamespace(method="bogus"))
    )
    monkeypatch.setattr(
        vllm_backend,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )

    with pytest.raises(
        SpeculatorRuntimeError, match="^draft weights require a supported speculator"
    ):
        ext.prepare_refit_info(
            {
                "model.weight": ((2,), torch.float32),
                "draft.model.weight": ((2,), torch.float32),
            }
        )


@pytest.mark.vllm
def test_load_draft_weights_raises_when_owner_model_is_missing():
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.speculator_runtime import (
        SpeculatorRuntimeError,
    )

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )

    with pytest.raises(
        SpeculatorRuntimeError, match="owning vLLM speculative model is unavailable$"
    ):
        ext._load_draft_weights(
            [("draft.model.weight", torch.ones(2))],
            runtime_adapter=_draft_adapter(model=None),
        )


@pytest.mark.vllm
def test_load_weights_records_draft_owner_skip_on_non_owner_rank(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.speculator_runtime import ModelUpdateCoverage

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=None,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(architectures=[]), speculative_config=None
        ),
    )
    ext._draft_runtime_adapter = _draft_adapter(model=None, pp_rank=0, pp_size=2)
    ext._load_hf_weights = MagicMock()
    ext._maybe_refit_mtp_drafter = MagicMock()
    monkeypatch.setattr(vllm_backend, "_tied_embedding_aliases", lambda _: {})
    coverage = ModelUpdateCoverage(_draft_manifest(draft_owner_ranks=(1,)), rank=0)

    ext._load_weights(
        [("model.weight", torch.ones(2)), ("draft.model.weight", torch.ones(2))],
        coverage=coverage,
    )

    coverage.require_complete()
    loaded = ext._load_hf_weights.call_args.args[0]
    assert [name for name, _ in loaded] == ["model.weight"]


def _make_incomplete_coverage_collective_extension(monkeypatch, vllm_backend):
    ext, _ = _make_collective_update_extension(vllm_backend)
    ext._model_update_manifest = _draft_manifest()
    finalize = MagicMock()

    @contextlib.contextmanager
    def lifecycle(_transport):
        yield finalize

    ext._weight_update_lifecycle = lifecycle
    ext._load_weights = lambda weights, coverage=None: coverage.record_loaded(
        [name for name, _ in weights]
    )
    monkeypatch.setattr(
        vllm_backend,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )

    def consume(*, iterator, group, src, post_unpack_func, num_buffers=None):
        post_unpack_func([("model.weight", torch.ones(2))])

    monkeypatch.setattr(vllm_backend, "packed_broadcast_consumer", consume)
    return ext, finalize


@pytest.mark.vllm
def test_collective_refit_raises_on_incomplete_speculator_coverage(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.speculator_runtime import (
        SpeculatorRuntimeError,
    )

    ext, finalize = _make_incomplete_coverage_collective_extension(
        monkeypatch, vllm_backend
    )

    # The structured error reaches the caller instead of a bare False.
    with pytest.raises(
        SpeculatorRuntimeError, match=r"^missing keys \(1\): \['draft.model.weight'\]$"
    ):
        ext.update_weights_from_collective()
    finalize.assert_not_called()


@pytest.mark.vllm
def test_collective_refit_reports_abort_before_incomplete_coverage(monkeypatch):
    from nemo_rl.distributed import refit_watchdog
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.speculator_runtime import (
        SpeculatorRuntimeError,
    )

    class FiredWatchdog:
        fired = True

        def __init__(self, *_args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc_info):
            return None

    monkeypatch.setattr(refit_watchdog, "RefitAbortWatchdog", FiredWatchdog)
    ext, finalize = _make_incomplete_coverage_collective_extension(
        monkeypatch, vllm_backend
    )

    # An aborted broadcast leaves missing keys; the abort stays recoverable.
    with pytest.raises(refit_watchdog.RefitAborted) as exc_info:
        ext.update_weights_from_collective()
    assert isinstance(exc_info.value.__cause__, SpeculatorRuntimeError)
    finalize.assert_not_called()


@pytest.mark.vllm
def test_ipc_refit_acks_and_raises_on_incomplete_speculator_coverage(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.speculator_runtime import (
        SpeculatorRuntimeError,
    )
    from nemo_rl.models.policy.utils import IPCProtocol

    class FakeSocket:
        def __init__(self):
            self.sent = []

        def recv_pyobj(self):
            return IPCProtocol.COMPLETE

        def send(self, payload):
            self.sent.append(payload)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    # Empty IPC manifest: only the speculator coverage is incomplete.
    ext.state_dict_info = {}
    ext.zmq_socket = FakeSocket()
    ext.maybe_init_zmq = lambda: None
    ext._model_update_manifest = _draft_manifest()
    finalize = MagicMock()

    @contextlib.contextmanager
    def lifecycle(_transport):
        yield finalize

    ext._weight_update_lifecycle = lifecycle
    monkeypatch.setattr(
        vllm_backend,
        "get_pp_group",
        lambda: SimpleNamespace(rank_in_group=0, world_size=1),
    )

    with pytest.raises(SpeculatorRuntimeError, match="^missing keys"):
        ext.update_weights_via_ipc_zmq()

    finalize.assert_not_called()
    assert ext.zmq_socket.sent == [IPCProtocol.ACK.value.encode()]


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("has_manifest", "has_draft", "has_adapter", "is_owner", "expect_call"),
    [
        (False, False, True, True, False),
        (True, False, True, True, False),
        (True, True, False, True, False),
        (True, True, True, False, False),
        (True, True, True, True, True),
    ],
    ids=["no-manifest", "no-draft", "no-adapter", "non-owner", "owner"],
)
def test_maybe_process_draft_after_loading(
    has_manifest, has_draft, has_adapter, is_owner, expect_call
):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.speculator_runtime import ModelUpdateManifest

    draft_model = object()
    draft_config = object()
    device = object()
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.device = device
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=draft_config)
        )
    )
    ext._model_update_manifest = None
    if has_manifest:
        ext._model_update_manifest = (
            _draft_manifest()
            if has_draft
            else ModelUpdateManifest.from_names(
                {"model.weight": ((2,), torch.float32)},
                target_owner_ranks=(0,),
                draft_owner_ranks=(),
            )
        )
    ext._draft_runtime_adapter = (
        _draft_adapter(
            model=draft_model,
            pp_size=1 if is_owner else 2,
        )
        if has_adapter
        else None
    )
    process = MagicMock()

    ext._maybe_process_draft_after_loading(process)

    if expect_call:
        process.assert_called_once_with(draft_model, draft_config, device)
    else:
        process.assert_not_called()


@pytest.mark.vllm
def test_native_refit_transports_reject_cotrained_draft_manifest():
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtensionWithCheckpointEngine.__new__(
        vllm_backend.VllmInternalWorkerExtensionWithCheckpointEngine
    )
    ext._uses_unquantized_flashinfer_trtllm = lambda: False
    ext._uses_deepseek_v4_fp8_refit = lambda: False
    ext._model_update_manifest = _draft_manifest()

    with pytest.raises(
        RuntimeError, match="^checkpoint-engine refit does not support co-trained draft"
    ):
        ext._validate_checkpoint_engine_weight_update()
    with pytest.raises(
        RuntimeError, match="^sparse-delta refit does not support co-trained draft"
    ):
        ext.prepare_sparse_delta_refit_info({})


@pytest.mark.vllm
@pytest.mark.parametrize("speculator_type", ["dflash", "dspark"])
def test_common_speculator_refit_drops_tied_alias_then_finalizes_target_and_draft(
    monkeypatch, speculator_type
):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8
    from nemo_rl.models.generation.vllm.speculator_runtime import (
        DraftRuntimeAdapter,
        ModelUpdateCoverage,
        ModelUpdateManifest,
    )

    call_order = []
    target_model = SimpleNamespace(
        load_weights=MagicMock(
            side_effect=lambda **_: call_order.append("load_target")
        ),
        modules=lambda: (),
    )
    draft_model = SimpleNamespace(
        load_weights=MagicMock(side_effect=lambda **_: call_order.append("load_draft")),
        named_modules=lambda: (),
    )
    target_config = object()
    draft_config = object()
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(architectures=[]),
        speculative_config=SimpleNamespace(
            method=speculator_type, draft_model_config=draft_config
        ),
    )
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.device = torch.device("cpu")
    ext.model_config = target_config
    ext.model_runner = SimpleNamespace(model=target_model, vllm_config=vllm_config)
    ext._draft_runtime_adapter = DraftRuntimeAdapter.resolve(
        SimpleNamespace(get_draft_model=lambda: draft_model),
        speculator_type=speculator_type,
        vllm_version="0.27.1",
        pp_rank=0,
        pp_size=1,
    )
    ext._model_update_manifest = ModelUpdateManifest.from_names(
        {
            "model.weight": ((2,), torch.float32),
            "lm_head.weight": ((2,), torch.float32),
            "draft.model.weight": ((2,), torch.float32),
        },
        target_owner_ranks=(0,),
        draft_owner_ranks=(0,),
    )
    coverage = ModelUpdateCoverage(ext._model_update_manifest, rank=0)
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _: False)
    monkeypatch.setattr(
        vllm_backend,
        "_tied_embedding_aliases",
        lambda _: {"lm_head.weight": "model.weight"},
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )

    finalize_configs = {}

    def process_weights_after_loading(model, model_config, _device):
        label = "finalize_draft" if model is draft_model else "finalize_target"
        call_order.append(label)
        finalize_configs[label] = model_config

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        process_weights_after_loading,
    )

    weights = [
        ("model.weight", torch.ones(2)),
        ("lm_head.weight", torch.ones(2)),
        ("draft.model.weight", torch.ones(2)),
    ]
    with ext._weight_update_lifecycle("collective") as finalize:
        ext._load_weights(weights, coverage=coverage)
        coverage.require_complete()
        finalize()

    assert call_order == [
        "load_target",
        "load_draft",
        "finalize_target",
        "finalize_draft",
    ]
    assert [
        name for name, _ in target_model.load_weights.call_args.kwargs["weights"]
    ] == ["model.weight"]
    draft_model.load_weights.assert_called_once()
    assert draft_model.load_weights.call_args.kwargs["weights"][0][0] == "model.weight"
    assert finalize_configs["finalize_target"] is target_config
    assert finalize_configs["finalize_draft"] is draft_config


@pytest.mark.vllm
def test_nccl_reshard_refit_failure_is_fail_closed_and_nonfatal(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=torch.nn.Module(),
        vllm_config=SimpleNamespace(speculative_config=None),
    )
    ext.model_config = object()
    ext.device = object()

    class _ExplodingInfo:
        def __getitem__(self, key):
            raise RuntimeError("bulk receive failed")

        def get(self, key, default=None):
            raise RuntimeError("bulk receive failed")

    ext.nccl_reshard_refit_info = _ExplodingInfo()
    ext.hf_to_local_param_map = {}
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )

    # A failure inside the bulk receive must not propagate (nonfatal contract,
    # matching ipc/collective) but must mark the worker as holding partial weights.
    assert ext.nccl_reshard_refit() is False
    assert ext._refit_unusable_reason is not None
    assert "bulk receive failed" in ext._refit_unusable_reason

    # A retry that fails again keeps the mark and still reports failure.
    assert ext.nccl_reshard_refit() is False
    assert "bulk receive failed" in ext._refit_unusable_reason

    # Paths that cannot recover in place keep the fatal contract.
    monkeypatch.setattr(ext, "_weight_update_errors_are_fatal", lambda: True)
    with pytest.raises(RuntimeError, match="^bulk receive failed$"):
        ext.nccl_reshard_refit()


@pytest.mark.vllm
@pytest.mark.parametrize("deliver_draft", [True, False])
def test_nccl_reshard_misc_stream_requires_draft_coverage(monkeypatch, deliver_draft):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.speculator_runtime import (
        ModelUpdateManifest,
        SpeculatorRuntimeError,
    )

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    misc_meta = {
        "model.norm.weight": {"shape": [2], "dtype": str(torch.float32)},
        "draft.fc.weight": {"shape": [2], "dtype": str(torch.float32)},
    }
    ext.nccl_reshard_refit_info = {"misc_meta": misc_meta}
    ext.model_update_group = object()
    ext._model_update_manifest = ModelUpdateManifest.from_names(
        {
            "model.layers.0.weight": ((2,), torch.float32),
            "model.norm.weight": ((2,), torch.float32),
            "draft.fc.weight": ((2,), torch.float32),
        },
        target_owner_ranks=(0,),
        draft_owner_ranks=(0,),
    )
    monkeypatch.setattr(
        vllm_backend, "get_pp_group", lambda: SimpleNamespace(rank_in_group=0)
    )

    def load_weights(weights, *, coverage):
        coverage.record_loaded(tuple(name for name, _ in weights))

    monkeypatch.setattr(ext, "_load_weights", load_weights)

    def consumer(*, iterator, post_unpack_func, **_kwargs):
        names = [name for name, _ in iterator]
        if not deliver_draft:
            names.remove("draft.fc.weight")
        post_unpack_func([(name, torch.zeros(2)) for name in names])

    monkeypatch.setattr(vllm_backend, "packed_broadcast_consumer", consumer)

    # Bulk target names are absent from this stream, so only misc names count.
    if deliver_draft:
        ext._receive_and_load_misc_params()
    else:
        with pytest.raises(SpeculatorRuntimeError, match="draft.fc.weight"):
            ext._receive_and_load_misc_params()


@pytest.mark.vllm
def test_nccl_reshard_refit_watchdog_abort_raises_refit_aborted(monkeypatch):
    from nemo_rl.distributed import refit_watchdog
    from nemo_rl.models.generation.vllm import vllm_backend

    class _FiredWatchdog:
        fired = True

        def __init__(self, groups, timeout_s):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=torch.nn.Module(), vllm_config=SimpleNamespace(speculative_config=None)
    )
    ext.model_config = object()
    ext.device = object()
    ext.nccl_reshard_refit_info = {"layer_names": []}
    ext.hf_to_local_param_map = {}
    ext.model_update_group = object()
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(refit_watchdog, "RefitAbortWatchdog", _FiredWatchdog)

    def aborted_receive(_finalize):
        raise RuntimeError("communicator aborted")

    monkeypatch.setattr(ext, "_nccl_reshard_refit_impl", aborted_receive)

    # An abort by the watchdog is fatal even when weight update errors are not.
    monkeypatch.setattr(ext, "_weight_update_errors_are_fatal", lambda: False)
    with pytest.raises(refit_watchdog.RefitAborted) as excinfo:
        ext.nccl_reshard_refit(refit_timeout_s=1.0)
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert "communicator aborted" in str(excinfo.value.__cause__)


@pytest.mark.vllm
def test_postprocess_failure_is_recovered_by_next_refit(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=torch.nn.Module(),
        vllm_config=SimpleNamespace(speculative_config=None),
    )
    ext.model_config = object()
    ext.device = object()
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    process_weights = MagicMock(
        side_effect=[RuntimeError("weight post-processing failed"), None]
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        process_weights,
    )

    with pytest.raises(RuntimeError, match="^weight post-processing failed$"):
        with ext._weight_update_lifecycle("collective") as finalize:
            finalize()
    assert "weight post-processing failed" in ext._refit_unusable_reason

    with ext._weight_update_lifecycle("collective") as finalize:
        finalize()
    assert ext._refit_unusable_reason is None
    assert process_weights.call_count == 2


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("cache_dtype", "expected"),
    [
        ("fp8", True),
        ("fp8_e4m3", True),
        ("fp8_ds_mla", False),
        ("fp8_per_token_head", False),
        ("auto", False),
    ],
)
def test_uses_fp8_kv_cache_excludes_deepseek_mla(cache_dtype, expected):
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype=cache_dtype)
        )
    )

    assert ext._uses_fp8_kv_cache() is expected


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("cache_dtype", "expected"),
    [
        ("fp8", True),
        ("fp8_e4m3", True),
        ("fp8_ds_mla", False),
        ("fp8_per_token_head", False),
        ("auto", False),
    ],
)
def test_generation_kv_scale_sync_excludes_dynamic_cache(cache_dtype, expected):
    from nemo_rl.models.generation.vllm.vllm_generation import VllmGeneration

    generation = VllmGeneration.__new__(VllmGeneration)
    generation.cfg = {
        "vllm_cfg": {
            "kv_cache_dtype": cache_dtype,
        }
    }
    generation.weight_synchronizer = None
    generation.worker_group = SimpleNamespace(shutdown=lambda **_kwargs: True)

    assert generation.requires_kv_scale_sync is expected


def _write_sharded_checkpoint(model_dir, shards):
    """Write safetensors shards plus a model.safetensors.index.json.

    Args:
        model_dir: Directory (pathlib.Path) to write the checkpoint into.
        shards: Mapping of shard filename -> {weight_name: tensor}.
    """
    model_dir.mkdir(parents=True, exist_ok=True)
    weight_map = {}
    for shard_name, tensors in shards.items():
        save_file(tensors, str(model_dir / shard_name))
        for name in tensors:
            weight_map[name] = shard_name
    with open(model_dir / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)


def _make_extension_with_drafter(mtp_start_layer_idx, num_mtp_layers):
    """Build a VllmInternalWorkerExtension with a mocked drafter and stubbed refit."""
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    ext.device = torch.device("cpu")
    predictor = SimpleNamespace(
        mtp_start_layer_idx=mtp_start_layer_idx, num_mtp_layers=num_mtp_layers
    )
    ext.model_runner = MagicMock()
    ext.model_runner.get_draft_model = None
    draft_model = torch.nn.Module()
    setattr(draft_model, "model", predictor)
    ext.model_runner.drafter.model = draft_model
    # Isolate this test from _load_draft_weights internals.
    ext._load_draft_weights = MagicMock()
    return ext


def _patch_vllm_postload(monkeypatch):
    """Stub the vLLM post-load helpers imported inside load_mtp_weights_from_disk."""
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda cfg: contextlib.nullcontext()
    )
    process_weights = MagicMock()
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        process_weights,
    )
    return process_weights


def _make_mtp_refit_extension(
    *,
    method="mtp",
    from_disk=False,
    has_drafter=True,
    draft_model_config=None,
    runner="legacy",
):
    """Build an extension for exercising the MTP-refit drafter gating.

    The drafter here is fed from the refit stream (co-trained MTP layer), as
    opposed to the disk-load path built by ``_make_extension_with_drafter``.
    ``runner`` picks where the fake model runner hangs the proposer: the legacy
    GPUModelRunner's ``drafter`` or the v2 model runner's ``speculator``
    (vLLM >= 0.29 default); the other attribute is absent, as on the real runner.

    Returns:
        (ext, drafter_model): drafter_model is None when has_drafter is False.
    """
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    ext.device = torch.device("cpu")
    ext._mtp_drafter_weights_from_refit = not from_disk

    spec_config = (
        None
        if method is None
        else SimpleNamespace(method=method, draft_model_config=draft_model_config)
    )
    drafter_model = SimpleNamespace(load_weights=MagicMock()) if has_drafter else None
    assert runner in ("legacy", "v2")
    owner_attr = "drafter" if runner == "legacy" else "speculator"
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(speculative_config=spec_config),
        **{owner_attr: SimpleNamespace(model=drafter_model) if has_drafter else None},
    )
    return ext, drafter_model


class _RecordingGroup:
    """Stands in for StatelessProcessGroup so no port is bound and no CUDA is touched."""

    instances: list["_RecordingGroup"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.aborts = 0
        _RecordingGroup.instances.append(self)

    def init_nccl_communicator(self, device):
        del device

    def abort(self):
        self.aborts += 1


@pytest.fixture
def recording_group(monkeypatch):
    import nemo_rl.distributed.stateless_process_group as spg_module

    _RecordingGroup.instances = []
    monkeypatch.setattr(spg_module, "StatelessProcessGroup", _RecordingGroup)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    # init_collective derives its rank via resolve_rollout_rank, which reads the default
    # torch.distributed group. There is none in a unit test, so stand in for the worker's
    # local rank rather than initialising a real process group.
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    return _RecordingGroup


@pytest.mark.vllm
def test_init_collective_releases_the_previous_group(recording_group):
    """Elastic recovery rebuilds this group, so it runs more than once per job.

    A rebuild that only overwrites the attribute strands the old NCCL communicator and
    its TCPStore. Invisible in a one-shot job -- which is why it survived until
    membership became dynamic -- and unbounded once recovery can repeat.
    """
    from nemo_rl.models.generation.vllm import vllm_backend

    worker = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    worker.device = 0

    worker.init_collective(
        rank_prefix=0, ip="10.0.0.1", port=5000, world_size=4, train_world_size=2
    )
    worker.init_collective(
        rank_prefix=0, ip="10.0.0.1", port=5001, world_size=3, train_world_size=2
    )

    first, second = recording_group.instances
    assert first.aborts == 1, "first group was not released on rebuild"
    assert second.aborts == 0
    assert worker.model_update_group is second
    # The rebuild must carry the new membership, not resurrect the old world size.
    assert second.kwargs["world_size"] == 3


@pytest.mark.vllm
def test_init_collective_keeps_generation_ranks_after_the_training_ranks(
    recording_group,
):
    """The rank offset is what keeps trainer rank 0 the broadcast root across a rebuild."""
    from nemo_rl.models.generation.vllm import vllm_backend

    worker = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    worker.device = 0
    worker.init_collective(
        rank_prefix=0, ip="10.0.0.1", port=5000, world_size=6, train_world_size=4
    )

    assert recording_group.instances[0].kwargs["rank"] == 4


def _make_unquantized_moe_model(
    moe_backend: str, expert_placement_strategy: str = "linear"
) -> torch.nn.Module:
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    quant_method = UnquantizedFusedMoEMethod.__new__(UnquantizedFusedMoEMethod)
    quant_method.unquantized_backend = UnquantizedMoeBackend(moe_backend)
    model = torch.nn.Module()
    module = torch.nn.Module()
    module.__dict__["quant_method"] = quant_method
    module.expert_map_manager = SimpleNamespace(
        placement_strategy=expert_placement_strategy
    )
    model.add_module("moe", module)
    return model


@pytest.mark.vllm
def test_refresh_hpc_modules_after_layerwise_reload(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    class FakeHpcModule:
        def __init__(self):
            self.process_weights_after_loading = MagicMock()

    hpc_module = FakeHpcModule()
    other_module = object()
    model = SimpleNamespace(modules=lambda: [other_module, hpc_module])
    monkeypatch.setattr("vllm.model_executor.layers.hpc.HpcModule", FakeHpcModule)

    vllm_backend._refresh_hpc_modules_after_layerwise_reload(model)

    hpc_module.process_weights_after_loading.assert_called_once_with(model)


class _DeferredReloadLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Parameter(torch.zeros(2))
        self.second = torch.nn.Parameter(torch.zeros(2))


class _DeferredReloadModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = _DeferredReloadLayer()

    def load_weights(self, weights: list[tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())
        for name, loaded_weight in weights:
            param = params[name]
            weight_loader = getattr(param, "weight_loader", None)
            assert callable(weight_loader)
            weight_loader(param, loaded_weight)


@pytest.mark.vllm
def test_unquantized_weight_update_uses_layerwise_reload(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    call_order = []
    model = _make_unquantized_moe_model("FlashInfer TRTLLM")
    moe_module = vllm_backend._unquantized_flashinfer_trtllm_modules(model)[0]
    model_config = object()
    vllm_config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="auto"), quant_config=None
    )

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model, vllm_config=vllm_config)
    ext.model_config = model_config
    ext.device = torch.device("cpu")
    ext._maybe_process_mtp_drafter_after_loading = lambda: call_order.append("mtp")
    ext._maybe_process_fp8_kv_cache = MagicMock()

    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    @contextlib.contextmanager
    def set_current_vllm_config(config):
        assert config is vllm_config
        call_order.append("config_enter")
        try:
            yield
        finally:
            call_order.append("config_exit")

    monkeypatch.setattr("vllm.config.set_current_vllm_config", set_current_vllm_config)
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        lambda reload_model: call_order.append(("initialize", reload_model)),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload",
        lambda reload_model, config: call_order.append(
            ("finalize", reload_model, config)
        ),
    )
    monkeypatch.setattr(
        vllm_backend,
        "_refresh_hpc_modules_after_layerwise_reload",
        lambda reload_model: call_order.append(("hpc", reload_model)),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        lambda *_args: pytest.fail(
            "unquantized refit must use vLLM's native layerwise reload lifecycle"
        ),
    )

    for _ in range(2):
        with ext._weight_update_lifecycle("collective") as finalize:
            call_order.append("load")
            finalize()
        assert ext._nrl_layerwise_reload_active is False

    expected_cycle = [
        "config_enter",
        ("initialize", moe_module),
        "load",
        ("finalize", model, model_config),
        ("hpc", model),
        "mtp",
        "config_exit",
    ]
    assert call_order == expected_cycle * 2
    ext._maybe_process_fp8_kv_cache.assert_not_called()


@pytest.mark.vllm
@pytest.mark.parametrize("transport", ["ipc", "collective"])
def test_unquantized_native_refit_processes_dense_draft(monkeypatch, transport):
    """Native refit reloads target experts and post-processes only the drafter."""
    from nemo_rl.models.generation.vllm import vllm_backend

    call_order = []
    model = _make_unquantized_moe_model("FlashInfer TRTLLM")
    moe_module = vllm_backend._unquantized_flashinfer_trtllm_modules(model)[0]
    draft_model = torch.nn.Linear(2, 2)
    model_config = object()
    draft_model_config = object()
    vllm_config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="auto"),
        quant_config=None,
        speculative_config=SimpleNamespace(draft_model_config=draft_model_config),
    )

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model, vllm_config=vllm_config)
    ext.model_config = model_config
    ext.device = torch.device("cpu")
    ext._model_update_manifest = _draft_manifest()
    ext._draft_runtime_adapter = _draft_adapter(model=draft_model)
    ext._mtp_drafter_refit_enabled = lambda: False
    ext._maybe_process_mtp_drafter_after_loading = lambda: call_order.append("mtp")
    ext._maybe_process_fp8_kv_cache = MagicMock()

    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    @contextlib.contextmanager
    def set_current_vllm_config(config):
        assert config is vllm_config
        call_order.append("config_enter")
        try:
            yield
        finally:
            call_order.append("config_exit")

    monkeypatch.setattr("vllm.config.set_current_vllm_config", set_current_vllm_config)
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        lambda reload_model: call_order.append(("initialize", reload_model)),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload",
        lambda reload_model, config: call_order.append(
            ("finalize", reload_model, config)
        ),
    )
    monkeypatch.setattr(
        vllm_backend,
        "_refresh_hpc_modules_after_layerwise_reload",
        lambda reload_model: call_order.append(("hpc", reload_model)),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        lambda reload_model, config, device: call_order.append(
            ("process", reload_model, config, device)
        ),
    )

    with ext._weight_update_lifecycle(transport) as finalize:
        call_order.append("load")
        finalize()

    assert call_order == [
        "config_enter",
        ("initialize", moe_module),
        "load",
        ("finalize", model, model_config),
        ("hpc", model),
        ("process", draft_model, draft_model_config, ext.device),
        "mtp",
        "config_exit",
    ]


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("transport", "native_linear"),
    [
        ("ipc", True),
        ("collective", True),
        ("nccl_reshard", False),
    ],
)
def test_mixed_mxfp8_native_refit_processes_each_module_once(
    monkeypatch, transport, native_linear
):
    """Mixed refits reload BF16 experts and rebuild each MXFP8 layout once."""
    from vllm.model_executor.layers.quantization.modelopt import (
        ModelOptLinearMethod,
        ModelOptMxFp8FusedMoE,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Static,
    )

    from nemo_rl.models.generation.vllm import vllm_backend

    call_order = []
    model = torch.nn.Module()
    first_bf16_moe = torch.nn.Module()
    first_bf16_moe.expert_map_manager = SimpleNamespace(placement_strategy="linear")
    mxfp8_moe = torch.nn.Module()
    mxfp8_moe.quant_method = ModelOptMxFp8FusedMoE.__new__(ModelOptMxFp8FusedMoE)
    mxfp8_qkv = torch.nn.Module()
    mxfp8_qkv.quant_method = ModelOptLinearMethod.__new__(ModelOptLinearMethod)
    mxfp8_qkv.quant_method.spec = SimpleNamespace(weight=kMxfp8Static)
    last_bf16_moe = torch.nn.Module()
    last_bf16_moe.expert_map_manager = SimpleNamespace(placement_strategy="linear")
    model.add_module("first_bf16_moe", first_bf16_moe)
    model.add_module("middle_mxfp8_moe", mxfp8_moe)
    model.add_module("middle_mxfp8_qkv", mxfp8_qkv)
    model.add_module("last_bf16_moe", last_bf16_moe)

    model_config = object()
    vllm_config = SimpleNamespace(quant_config=object())
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model, vllm_config=vllm_config)
    ext.model_config = model_config
    ext.device = torch.device("cpu")
    ext._mtp_drafter_refit_enabled = lambda: False
    ext._maybe_process_mtp_drafter_after_loading = lambda: call_order.append("mtp")
    linear_roots = (mxfp8_qkv,) if native_linear else ()
    ext._get_mxfp8_linear_reload_roots = lambda: linear_roots

    monkeypatch.setattr(
        vllm_backend,
        "_unquantized_flashinfer_trtllm_modules",
        lambda _model: [first_bf16_moe, last_bf16_moe],
    )

    def process_mxfp8(_self, module):
        call_order.append(("process_mxfp8", module))

    monkeypatch.setattr(
        ModelOptMxFp8FusedMoE, "process_weights_after_loading", process_mxfp8
    )
    monkeypatch.setattr(
        ModelOptLinearMethod, "process_weights_after_loading", process_mxfp8
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    @contextlib.contextmanager
    def set_current_vllm_config(config):
        assert config is vllm_config
        call_order.append("config_enter")
        try:
            yield
        finally:
            call_order.append("config_exit")

    monkeypatch.setattr("vllm.config.set_current_vllm_config", set_current_vllm_config)
    initialized_targets = []

    def initialize(module):
        initialized_targets.append(module)
        call_order.append(("initialize", module))

    def finalize(reload_model, config):
        call_order.append(("finalize", reload_model, config))
        for target in initialized_targets:
            for module in target.modules():
                quant_method = getattr(module, "quant_method", None)
                if isinstance(
                    quant_method, (ModelOptMxFp8FusedMoE, ModelOptLinearMethod)
                ):
                    quant_method.process_weights_after_loading(module)

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        initialize,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload", finalize
    )
    monkeypatch.setattr(
        vllm_backend,
        "_refresh_hpc_modules_after_layerwise_reload",
        lambda reload_model: call_order.append(("hpc", reload_model)),
    )

    with ext._weight_update_lifecycle(transport) as finalize:
        call_order.append("transfer")
        finalize()

    if native_linear:
        expected_order = [
            "config_enter",
            ("initialize", first_bf16_moe),
            ("initialize", last_bf16_moe),
            ("initialize", mxfp8_qkv),
            "transfer",
            ("finalize", model, model_config),
            ("process_mxfp8", mxfp8_qkv),
            ("process_mxfp8", mxfp8_moe),
            ("hpc", model),
            "mtp",
            "config_exit",
        ]
    else:
        expected_order = [
            "config_enter",
            ("initialize", first_bf16_moe),
            ("initialize", last_bf16_moe),
            "transfer",
            ("finalize", model, model_config),
            ("process_mxfp8", mxfp8_moe),
            ("process_mxfp8", mxfp8_qkv),
            ("hpc", model),
            "mtp",
            "config_exit",
        ]
    assert call_order == expected_order


@pytest.mark.vllm
@pytest.mark.parametrize("transport", ["ipc", "collective"])
def test_mixed_native_refit_preserves_post_load_mxfp8_scale(monkeypatch, transport):
    """Native reload must not restore MXFP8 linears to pre-load metadata."""
    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading

    from nemo_rl.models.generation.vllm import vllm_backend

    model = torch.nn.Module()
    bf16_moe = torch.nn.Module()
    bf16_moe.register_parameter(
        "weight", torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    )
    mxfp8_qkv = torch.nn.Module()
    mxfp8_qkv.register_parameter(
        "weight", torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    )
    model.add_module("first_bf16_moe", bf16_moe)
    model.add_module("middle_mxfp8_qkv", mxfp8_qkv)
    record_metadata_for_reloading(model)

    mxfp8_qkv.register_parameter(
        "weight_scale_from_checkpoint",
        torch.nn.Parameter(torch.ones(2), requires_grad=False),
    )

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=model, vllm_config=SimpleNamespace(quant_config=object())
    )
    ext.model_config = object()
    ext.device = torch.device("cpu")
    ext._maybe_process_fp8_kv_cache = MagicMock()

    monkeypatch.setattr(
        vllm_backend,
        "_unquantized_flashinfer_trtllm_modules",
        lambda _model: [bf16_moe],
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with ext._weight_update_lifecycle(transport):
        assert hasattr(mxfp8_qkv, "weight_scale_from_checkpoint")


@pytest.mark.vllm
def test_fp8_load_uses_buffer_safe_model_loader(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=object(), vllm_config=SimpleNamespace(quant_config=object())
    )
    weights = [("model.weight", torch.ones(2))]
    load_weights = MagicMock()

    monkeypatch.setattr(fp8, "is_fp8_model", lambda _config: True)
    monkeypatch.setattr(fp8, "load_weights", load_weights)

    ext._load_hf_weights(weights)

    args = load_weights.call_args.args
    assert args == (weights, ext.model_runner)
    model_load_weights = load_weights.call_args.kwargs["model_load_weights"]
    assert model_load_weights.__self__ is ext
    assert model_load_weights.__func__ is ext._load_full_hf_weights.__func__


@pytest.mark.vllm
@pytest.mark.parametrize("native_reload", [False, True])
def test_fp8_layerwise_reload_passes_entire_quantized_generator(
    monkeypatch, native_reload
):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    received_weights = []
    produced_weights = 0

    def model_load_weights(*, weights):
        assert produced_weights == 0
        received_weights.extend(weights)
        return {name for name, _ in received_weights}

    model = torch.nn.Module()
    model.load_weights = model_load_weights
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=model, vllm_config=SimpleNamespace(quant_config=object())
    )
    ext._nrl_layerwise_reload_active = native_reload
    source_weights = [("model.weight", torch.ones(2))]
    quantized_weights = [
        ("model.weight", torch.ones(2, dtype=torch.float8_e4m3fn)),
        ("model.weight_scale", torch.ones(1)),
    ]

    def get_quantized_weight_iterator(weights, model_runner, *, refit_with_reload_api):
        nonlocal produced_weights
        assert weights is source_weights
        assert model_runner is ext.model_runner
        assert refit_with_reload_api is False
        for weight in quantized_weights:
            produced_weights += 1
            yield weight

    monkeypatch.setattr(fp8, "is_fp8_model", lambda _config: True)
    monkeypatch.setattr(
        fp8, "get_quantized_weight_iterator", get_quantized_weight_iterator
    )
    monkeypatch.setattr(
        vllm_backend, "_detach_pending_layerwise_weights", lambda *_args: None
    )

    ext._load_hf_weights(source_weights)

    assert received_weights == quantized_weights


@pytest.mark.vllm
def test_layerwise_reload_preserves_deferred_weight_across_buffer_reuse(monkeypatch):
    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading

    from nemo_rl.models.generation.vllm import vllm_backend

    model = _DeferredReloadModel()
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model, vllm_config=object())
    ext.model_config = None
    ext.device = torch.device("cpu")
    ext._uses_unquantized_flashinfer_trtllm = lambda: True
    ext._validate_native_layerwise_refit = lambda _transport=None: None
    ext._maybe_process_mtp_drafter_after_loading = MagicMock()
    monkeypatch.setattr(
        vllm_backend,
        "_unquantized_flashinfer_trtllm_modules",
        lambda _model: [model.layer],
    )

    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    transport_buffer = torch.empty(2)
    record_metadata_for_reloading(model)

    with ext._weight_update_lifecycle("collective") as finalize:
        transport_buffer.copy_(torch.tensor([1.0, 2.0]))
        ext._load_full_hf_weights([("layer.first", transport_buffer)])

        transport_buffer.copy_(torch.tensor([7.0, 8.0]))
        ext._load_full_hf_weights([("layer.second", transport_buffer)])
        finalize()

    torch.testing.assert_close(model.layer.first, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(model.layer.second, torch.tensor([7.0, 8.0]))


@pytest.mark.vllm
def test_layerwise_reload_detaches_deferred_transport_weights(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    source = torch.ones(4)
    unrelated = torch.full((2,), 7.0)
    source_args = SimpleNamespace(arguments={"loaded_weight": source[:2]})
    unrelated_args = SimpleNamespace(arguments={"loaded_weight": unrelated})
    model = SimpleNamespace(modules=lambda: [object()])
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.layerwise.get_layerwise_info",
        lambda _module: SimpleNamespace(
            loaded_weights=[("source", source_args), ("other", unrelated_args)]
        ),
    )

    vllm_backend._detach_pending_layerwise_weights(
        model, {source.untyped_storage().data_ptr()}
    )

    detached = source_args.arguments["loaded_weight"]
    assert detached.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()
    assert unrelated_args.arguments["loaded_weight"] is unrelated
    source.zero_()
    torch.testing.assert_close(detached, torch.ones(2))


@pytest.mark.vllm
def test_layerwise_reload_preserves_weight_load_error(monkeypatch, caplog):
    from nemo_rl.models.generation.vllm import vllm_backend

    load_error = RuntimeError("load failed")
    model = SimpleNamespace(load_weights=MagicMock(side_effect=load_error))
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model)
    ext._nrl_layerwise_reload_active = True
    monkeypatch.setattr(
        vllm_backend,
        "_detach_pending_layerwise_weights",
        MagicMock(side_effect=RuntimeError("detach failed")),
    )

    with pytest.raises(RuntimeError, match="load failed") as exc_info:
        ext._load_full_hf_weights([("model.weight", torch.ones(1))])

    assert exc_info.value is load_error
    assert "Failed to detach deferred weights" in caplog.text


@pytest.mark.vllm
def test_layerwise_reload_propagates_detach_error_after_successful_load(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    detach_error = RuntimeError("detach failed")
    model = SimpleNamespace(load_weights=MagicMock())
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model)
    ext._nrl_layerwise_reload_active = True
    monkeypatch.setattr(
        vllm_backend,
        "_detach_pending_layerwise_weights",
        MagicMock(side_effect=detach_error),
    )

    with pytest.raises(RuntimeError, match="detach failed") as exc_info:
        ext._load_full_hf_weights([("model.weight", torch.ones(1))])

    assert exc_info.value is detach_error
    model.load_weights.assert_called_once()


@pytest.mark.vllm
def test_fp8_flashinfer_trtllm_keeps_existing_refit_lifecycle(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    model = SimpleNamespace(modules=lambda: [])
    model_config = object()
    vllm_config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
        quant_config=object(),
    )
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model, vllm_config=vllm_config)
    ext.model_config = model_config
    ext.device = torch.device("cpu")
    ext._maybe_process_mtp_drafter_after_loading = MagicMock()
    ext._maybe_process_fp8_kv_cache = MagicMock()

    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    process = MagicMock()
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        process,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        lambda _: pytest.fail("FP8 must not use the unquantized reload lifecycle"),
    )

    with ext._weight_update_lifecycle("collective") as finalize:
        finalize()

    process.assert_called_once_with(model, model_config, ext.device)
    ext._maybe_process_mtp_drafter_after_loading.assert_called_once_with()
    ext._maybe_process_fp8_kv_cache.assert_not_called()


@pytest.mark.vllm
def test_extension_capability_can_disable_unquantized_reload():
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=object(),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
            quant_config=None,
        ),
    )
    ext._supports_unquantized_flashinfer_trtllm_refit = lambda: False

    assert ext._uses_unquantized_flashinfer_trtllm() is False


@pytest.mark.vllm
def test_realized_moe_backend_controls_native_refit_lifecycle():
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model("TRITON"),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
            quant_config=None,
        ),
    )

    assert ext._uses_unquantized_flashinfer_trtllm() is False

    ext.model_runner.model = _make_unquantized_moe_model("FlashInfer TRTLLM")
    ext.model_runner.vllm_config.kernel_config.moe_backend = "auto"

    assert ext._uses_unquantized_flashinfer_trtllm() is True


@pytest.mark.vllm
def test_quantized_model_uses_native_refit_for_realized_bf16_trtllm_modules():
    """A globally quantized model may still contain ignored BF16 MoE layers."""
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model("FlashInfer TRTLLM"),
        vllm_config=SimpleNamespace(quant_config=object()),
    )

    assert ext._uses_unquantized_flashinfer_trtllm() is True


@pytest.mark.vllm
@pytest.mark.parametrize("transport", ["ipc", "collective", "nccl_reshard"])
def test_mixed_native_refit_rejects_fp8_kv_cache(transport):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model("FlashInfer TRTLLM")
    )
    ext._uses_fp8_kv_cache = lambda: True
    ext._mtp_drafter_refit_enabled = lambda: False

    with pytest.raises(RuntimeError, match="FP8 KV cache"):
        ext._validate_native_layerwise_refit(transport)


@pytest.mark.vllm
@pytest.mark.parametrize("transport", ["ipc", "collective", "nccl_reshard"])
def test_native_mxfp8_linear_refit_rejects_fp8_kv_cache(monkeypatch, transport):
    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linear = torch.nn.Linear(1, 1)
    linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.Module()
    model.add_module("linear", linear)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model)
    ext._uses_fp8_kv_cache = lambda: True
    ext._mtp_drafter_refit_enabled = lambda: False

    with pytest.raises(RuntimeError, match="FP8 KV cache"):
        ext._validate_native_layerwise_refit(transport)


@pytest.mark.vllm
def test_native_mxfp8_linear_refit_rejects_nccl_reshard_without_component_adapter(
    monkeypatch,
):
    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linear = torch.nn.Linear(1, 1)
    linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.Module()
    model.add_module("linear", linear)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model)
    ext._uses_fp8_kv_cache = lambda: False

    with pytest.raises(RuntimeError, match="component-aware NCCL Reshard"):
        ext._validate_native_layerwise_refit("nccl_reshard")


@pytest.mark.vllm
def test_unquantized_trtllm_param_ids_are_scoped_to_realized_modules(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    bf16_experts = torch.nn.Module()
    bf16_experts.register_parameter(
        "w13_weight", torch.nn.Parameter(torch.empty(2, 4, 8), requires_grad=False)
    )
    bf16_experts.register_parameter(
        "w2_weight", torch.nn.Parameter(torch.empty(2, 8, 2), requires_grad=False)
    )
    mxfp8_experts = torch.nn.Module()
    mxfp8_experts.register_parameter(
        "w13_weight",
        torch.nn.Parameter(
            torch.empty(2, 4, 8, dtype=torch.float8_e4m3fn), requires_grad=False
        ),
    )
    model = torch.nn.Module()
    model.add_module("bf16_experts", bf16_experts)
    model.add_module("mxfp8_experts", mxfp8_experts)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model)
    monkeypatch.setattr(
        vllm_backend,
        "_unquantized_flashinfer_trtllm_modules",
        lambda _model: [bf16_experts],
    )

    assert ext._unquantized_flashinfer_trtllm_param_ids() == {
        id(bf16_experts.w13_weight),
        id(bf16_experts.w2_weight),
    }


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("moe_backend", "quant_config", "expected"),
    [
        ("FlashInfer TRTLLM", None, True),
        ("TRITON", None, False),
        ("FlashInfer TRTLLM", object(), True),
    ],
)
def test_weight_update_errors_are_fatal_only_for_native_trtllm_refit(
    moe_backend, quant_config, expected
):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model(moe_backend),
        vllm_config=SimpleNamespace(quant_config=quant_config),
    )

    assert ext._weight_update_errors_are_fatal() is expected


@pytest.mark.vllm
def test_weight_update_errors_are_fatal_for_native_mxfp8_linear_refit(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linear = torch.nn.Linear(1, 1)
    linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.Module()
    model.add_module("linear", linear)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=model, vllm_config=SimpleNamespace(quant_config=object())
    )

    assert ext._weight_update_errors_are_fatal() is True


@pytest.mark.vllm
def test_unquantized_reload_rejects_cotrained_mtp_during_prepare():
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model("FlashInfer TRTLLM"),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
            quant_config=None,
        ),
    )
    ext._mtp_drafter_refit_enabled = lambda: True

    with pytest.raises(RuntimeError, match="co-trained MTP drafter"):
        ext.prepare_refit_info({"model.weight": object()})

    assert not hasattr(ext, "state_dict_info")


@pytest.mark.vllm
def test_native_mxfp8_linear_refit_rejects_cotrained_mtp(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linear = torch.nn.Linear(1, 1)
    linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.Module()
    model.add_module("linear", linear)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model)
    ext._uses_fp8_kv_cache = lambda: False
    ext._mtp_drafter_refit_enabled = lambda: True

    with pytest.raises(RuntimeError, match="co-trained MTP drafter"):
        ext._validate_native_layerwise_refit("collective")


@pytest.mark.vllm
def test_native_refit_rejects_round_robin_expert_placement_for_nccl_only():
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model(
            "FlashInfer TRTLLM", expert_placement_strategy="round_robin"
        ),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
            quant_config=None,
        ),
    )
    ext._mtp_drafter_refit_enabled = lambda: False

    # Placement only constrains the nccl_reshard staging path.
    ext._validate_native_layerwise_refit("collective")

    with pytest.raises(RuntimeError, match="linear expert placement"):
        ext._validate_native_layerwise_refit("nccl_reshard")


@pytest.mark.vllm
def test_native_refit_uses_realized_expert_placement():
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    # The realized per-module placement (linear) wins over a conflicting
    # parallel_config setting; validation must consult the modules.
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model(
            "FlashInfer TRTLLM", expert_placement_strategy="linear"
        ),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
            parallel_config=SimpleNamespace(expert_placement_strategy="round_robin"),
            quant_config=None,
        ),
    )
    ext._mtp_drafter_refit_enabled = lambda: False

    ext._validate_native_layerwise_refit("nccl_reshard")


@pytest.mark.vllm
def test_native_refit_rejects_undeterminable_expert_placement():
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
    )
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    from nemo_rl.models.generation.vllm import vllm_backend

    quant_method = UnquantizedFusedMoEMethod.__new__(UnquantizedFusedMoEMethod)
    quant_method.unquantized_backend = UnquantizedMoeBackend("FlashInfer TRTLLM")
    module = SimpleNamespace(quant_method=quant_method)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: [module]),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
            quant_config=None,
        ),
    )
    ext._mtp_drafter_refit_enabled = lambda: False

    with pytest.raises(RuntimeError, match="could not determine"):
        ext._validate_native_layerwise_refit("nccl_reshard")


@pytest.mark.vllm
def test_failed_unquantized_reload_marks_worker_unusable(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model("FlashInfer TRTLLM"),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
            quant_config=None,
        ),
    )
    ext.model_config = object()
    ext.device = torch.device("cpu")
    ext._mtp_drafter_refit_enabled = lambda: False
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        lambda _: None,
    )

    failure = RuntimeError("load failed")
    with pytest.raises(RuntimeError, match="load failed"):
        with ext._weight_update_lifecycle("collective"):
            raise failure

    assert ext._nrl_layerwise_reload_failure is failure
    with pytest.raises(RuntimeError, match="worker is unusable"):
        with ext._weight_update_lifecycle("collective"):
            pass


@pytest.mark.vllm
def test_update_weights_from_collective_reraises_on_fatal_native_refit(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model("FlashInfer TRTLLM"),
        vllm_config=SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="flashinfer_trtllm"),
            quant_config=None,
        ),
    )
    ext.model_config = object()
    ext.device = torch.device("cpu")
    ext.state_dict_info = {"model.weight": ((1,), torch.float32)}
    ext.model_update_group = object()
    ext._mtp_drafter_refit_enabled = lambda: False
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        lambda _: None,
    )

    def failing_consumer(**_kwargs):
        raise RuntimeError("transport load failed")

    monkeypatch.setattr(vllm_backend, "packed_broadcast_consumer", failing_consumer)

    # The fatal-native path must re-raise instead of swallowing into False.
    with pytest.raises(RuntimeError, match="transport load failed"):
        ext.update_weights_from_collective()

    assert ext._nrl_layerwise_reload_failure is not None
    with pytest.raises(RuntimeError, match="worker is unusable"):
        ext.update_weights_from_collective()


@pytest.mark.vllm
def test_native_collective_refit_uses_one_transport_buffer(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_collective_update_extension(vllm_backend)
    ext._uses_unquantized_flashinfer_trtllm = lambda: True

    @contextlib.contextmanager
    def lifecycle(_transport):
        yield lambda: None

    ext._weight_update_lifecycle = lifecycle
    observed_num_buffers = None

    def consume(*, iterator, group, src, post_unpack_func, num_buffers=None):
        nonlocal observed_num_buffers
        observed_num_buffers = num_buffers

    monkeypatch.setattr(vllm_backend, "packed_broadcast_consumer", consume)
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: None)
    monkeypatch.setattr(vllm_backend.torch.cuda, "empty_cache", lambda: None)

    assert ext.update_weights_from_collective() is True
    assert observed_num_buffers == 1


class _RecordingPreparer:
    def __init__(self, fail_on: str | None = None) -> None:
        self.fail_on = fail_on
        self.events: list[str] = []

    def reset(self) -> None:
        self.events.append("reset")

    def process(self, weights):
        for name, _ in weights:
            if name == self.fail_on:
                raise RuntimeError("preparer failed")
            self.events.append(name)
        return [(f"prepared.{name}", weight.clone()) for name, weight in weights]

    def finish(self) -> None:
        self.events.append("finish")


def _make_collective_reload_extension(monkeypatch, vllm_backend, preparer):
    ext, _ = _make_collective_update_extension(vllm_backend)
    ext.state_dict_info = {name: object() for name in ("model.a", "model.b", "model.c")}
    ext._get_reload_weight_preparer = lambda: preparer
    ext._weight_update_errors_are_fatal = lambda: True
    received: list[str] = []
    consumer_kwargs: dict = {}

    def consume(*, iterator, group, src, post_unpack_func, **kwargs):
        consumer_kwargs.update(kwargs)

        def weights():
            for name, _ in iterator:
                received.append(name)
                yield name, torch.ones(2)

        return weights()

    monkeypatch.setattr(vllm_backend, "packed_broadcast_consumer", consume)
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: None)
    monkeypatch.setattr(vllm_backend.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(vllm_backend.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )
    return ext, received, consumer_kwargs


@pytest.mark.vllm
def test_collective_refit_with_preparer_uses_native_reload(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    preparer = _RecordingPreparer()
    ext, received, consumer_kwargs = _make_collective_reload_extension(
        monkeypatch, vllm_backend, preparer
    )
    loaded: list[str] = []

    def reload_weights(*, weights_iterator, is_checkpoint_format):
        assert is_checkpoint_format is True
        loaded.extend(name for name, _ in weights_iterator)

    ext.model_runner.reload_weights = reload_weights

    assert ext.update_weights_from_collective() is True
    assert consumer_kwargs == {"return_iterator": True, "num_buffers": 1}
    assert preparer.events == ["reset", "model.a", "model.b", "model.c", "finish"]
    assert loaded == ["prepared.model.a", "prepared.model.b", "prepared.model.c"]


@pytest.mark.vllm
def test_collective_refit_with_preparer_drains_sender_on_failure(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    preparer = _RecordingPreparer(fail_on="model.b")
    ext, received, _ = _make_collective_reload_extension(
        monkeypatch, vllm_backend, preparer
    )
    ext.model_runner.reload_weights = lambda *, weights_iterator, **_: list(
        weights_iterator
    )

    with pytest.raises(RuntimeError, match="preparer failed"):
        ext.update_weights_from_collective()

    # Every broadcast is still received, so the sender is not left blocked.
    assert received == ["model.a", "model.b", "model.c"]
    assert "finish" not in preparer.events


@pytest.mark.vllm
def test_collective_refit_with_preparer_rejects_partial_reload(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    preparer = _RecordingPreparer()
    ext, received, _ = _make_collective_reload_extension(
        monkeypatch, vllm_backend, preparer
    )
    ext.model_runner.reload_weights = lambda *, weights_iterator, **_: next(
        iter(weights_iterator)
    )

    with pytest.raises(RuntimeError, match="before exhausting"):
        ext.update_weights_from_collective()
    assert received == ["model.a", "model.b", "model.c"]


@pytest.mark.vllm
def test_collective_refit_with_preparer_retry_after_failed_reload(monkeypatch):
    """A refit retried on the same worker must not reuse half-loaded layers."""
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    from vllm.model_executor.model_loader.reload.layerwise import (
        finalize_layerwise_reload,
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    from nemo_rl.models.generation.vllm import vllm_backend

    class _TimesTen(QuantizeMethodBase):
        """Kernel format differs from checkpoint format, like a real quant method."""

        def create_weights(self, layer, *args, **kwargs):
            raise NotImplementedError

        def apply(self, layer, *args, **kwargs):
            raise NotImplementedError

        def process_weights_after_loading(self, layer):
            for param in layer.parameters():
                param.data.mul_(10)

    model = torch.nn.Module()
    for layer_name in ("a", "b"):
        layer = torch.nn.Module()
        for index in range(2):
            layer.register_parameter(
                f"p{index}", torch.nn.Parameter(torch.zeros(2), requires_grad=False)
            )
        layer.quant_method = _TimesTen()
        model.add_module(layer_name, layer)
    record_metadata_for_reloading(model)
    names = [name for name, _ in model.named_parameters()]

    def reload_weights(*, weights_iterator, is_checkpoint_format):
        # The checkpoint-format body of vLLM's reload_weights.
        assert is_checkpoint_format is True
        initialize_layerwise_reload(model)
        for name, tensor in weights_iterator:
            param = model.get_parameter(name.removeprefix("prepared."))
            getattr(param, "weight_loader", default_weight_loader)(param, tensor)
        finalize_layerwise_reload(model, None)

    failing = _RecordingPreparer(fail_on=names[1])
    ext, _, _ = _make_collective_reload_extension(monkeypatch, vllm_backend, failing)
    ext.state_dict_info = {name: object() for name in names}
    ext.model_runner.model = model
    ext.model_runner.reload_weights = reload_weights

    with pytest.raises(RuntimeError, match="preparer failed"):
        ext.update_weights_from_collective()

    ext._get_reload_weight_preparer = lambda: _RecordingPreparer()
    assert ext.update_weights_from_collective() is True

    # Every tensor in the stream is ones(2); the quant method scales it once.
    for name, param in model.named_parameters():
        assert torch.equal(param, torch.full((2,), 10.0)), name


@pytest.mark.vllm
def test_collective_refit_preparer_wins_over_reload_api_flag(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    preparer = _RecordingPreparer()
    ext, _, _ = _make_collective_reload_extension(monkeypatch, vllm_backend, preparer)
    loaded: list[str] = []
    ext.model_runner.reload_weights = lambda *, weights_iterator, **_: loaded.extend(
        name for name, _ in weights_iterator
    )

    assert ext.update_weights_from_collective(refit_with_reload_api=True) is True
    assert loaded == ["prepared.model.a", "prepared.model.b", "prepared.model.c"]


@pytest.mark.vllm
def test_sparse_delta_refit_rejected_for_native_trtllm_backend():
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=_make_unquantized_moe_model("FlashInfer TRTLLM"),
        vllm_config=SimpleNamespace(quant_config=None),
    )

    with pytest.raises(RuntimeError, match="sparse-delta refit does not support"):
        ext.prepare_sparse_delta_refit_info({})
    with pytest.raises(RuntimeError, match="sparse-delta refit does not support"):
        ext.update_weights_from_decoded_sparse_payload(b"")


@pytest.mark.vllm
def test_sparse_delta_refit_rejected_for_native_mxfp8_linear(
    monkeypatch: pytest.MonkeyPatch,
):
    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linear = torch.nn.Linear(1, 1)
    linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.Module()
    model.add_module("linear", linear)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(model=model)

    with pytest.raises(RuntimeError, match="native MXFP8 linear kernels"):
        ext.prepare_sparse_delta_refit_info({})
    with pytest.raises(RuntimeError, match="native MXFP8 linear kernels"):
        ext.update_weights_from_decoded_sparse_payload(b"")


@pytest.mark.vllm
@pytest.mark.parametrize("enabled", [False, True])
def test_prepare_refit_info_reports_only_fp8_weights(monkeypatch, enabled):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    model = torch.nn.Module()
    config = object()
    ext.model_runner = SimpleNamespace(model=model, vllm_config=config)
    state_dict_info = {
        "model.linear.weight": ((2, 2), torch.bfloat16),
        "model.norm.weight": ((2,), torch.bfloat16),
    }
    is_fp8_model = MagicMock(return_value=True)
    checked_names = []

    def is_fp8_weight(name, candidate_model):
        assert candidate_model is model
        checked_names.append(name)
        return name == "model.linear.weight"

    source_config = fp8.FP8Config(
        is_mx=True,
        refit_prequantize=enabled,
        use_fp8_weights=True,
    )
    monkeypatch.setattr(fp8, "global_fp8_config", source_config)
    serialized_config = fp8.serialize_fp8_config()
    monkeypatch.setattr(fp8, "global_fp8_config", None)
    monkeypatch.setattr(fp8, "is_fp8_model", is_fp8_model)
    monkeypatch.setattr(fp8, "_is_fp8_weight", is_fp8_weight)
    _patch_pp_group(monkeypatch, vllm_backend)

    result = ext.prepare_refit_info(state_dict_info, serialized_config)

    assert ext.state_dict_info is state_dict_info
    assert fp8.global_fp8_config == source_config
    if enabled:
        assert result == ["model.linear.weight"]
        is_fp8_model.assert_called_once_with(config)
        assert checked_names == list(state_dict_info)
    else:
        assert result is None
        is_fp8_model.assert_not_called()
        assert checked_names == []


@pytest.mark.vllm
def test_sync_prepare_refit_info_unions_worker_names(monkeypatch):
    from nemo_rl.models.generation.vllm.quantization import fp8
    from nemo_rl.models.generation.vllm.vllm_worker import (
        VllmGenerationWorkerImpl,
    )

    worker = VllmGenerationWorkerImpl.__new__(VllmGenerationWorkerImpl)
    state_dict_info = {"model.weight": ((2, 2), torch.bfloat16)}
    serialized_config = {"is_mx": True, "refit_prequantize": True}
    monkeypatch.setattr(fp8, "serialize_fp8_config", lambda: serialized_config)
    worker.llm = SimpleNamespace(
        collective_rpc=MagicMock(
            return_value=[
                None,
                ["model.b.weight", "model.a.weight"],
                ["model.a.weight"],
            ]
        )
    )

    assert worker.prepare_refit_info(state_dict_info) == [
        "model.a.weight",
        "model.b.weight",
    ]
    worker.llm.collective_rpc.assert_called_once_with(
        "prepare_refit_info",
        args=(state_dict_info, serialized_config),
    )


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_async_prepare_refit_info_unions_worker_names(monkeypatch):
    from nemo_rl.models.generation.vllm.quantization import fp8
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    state_dict_info = {"model.weight": ((2, 2), torch.bfloat16)}
    serialized_config = {"is_mx": True, "refit_prequantize": True}
    monkeypatch.setattr(fp8, "serialize_fp8_config", lambda: serialized_config)
    worker.llm = SimpleNamespace(
        collective_rpc=AsyncMock(
            return_value=[None, ["model.b.weight"], ["model.a.weight"]]
        )
    )

    assert await worker.prepare_refit_info_async(state_dict_info) == [
        "model.a.weight",
        "model.b.weight",
    ]
    worker.llm.collective_rpc.assert_awaited_once_with(
        "prepare_refit_info",
        args=(state_dict_info, serialized_config),
    )


@pytest.mark.vllm
def test_update_weights_from_collective_uses_legacy_loader_by_default(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    call_order = []
    ext, expected_state_info = _make_collective_update_extension(vllm_backend)

    @contextlib.contextmanager
    def lifecycle(transport):
        assert transport == "collective"
        call_order.append("lifecycle")
        yield lambda: call_order.append("finalize")

    def load_weights(weights):
        call_order.append("load")
        assert weights == [("model.weight", "weight-value")]

    def packed_broadcast_consumer(
        iterator, group, src, post_unpack_func, num_buffers=None
    ):
        call_order.append("broadcast")
        assert list(iterator) == [("model.weight", expected_state_info)]
        assert group is ext.model_update_group
        assert src == 0
        assert num_buffers is None
        post_unpack_func([("model.weight", "weight-value")])

    ext._weight_update_lifecycle = lifecycle
    ext._load_weights = load_weights
    monkeypatch.setattr(
        vllm_backend, "packed_broadcast_consumer", packed_broadcast_consumer
    )
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: call_order.append("gc"))
    monkeypatch.setattr(
        vllm_backend.torch.cuda,
        "empty_cache",
        lambda: call_order.append("empty_cache"),
    )

    assert ext.update_weights_from_collective(refit_with_reload_api=False) is True
    assert call_order == [
        "lifecycle",
        "broadcast",
        "load",
        "finalize",
        "gc",
        "empty_cache",
    ]


@pytest.mark.vllm
def test_update_weights_from_collective_uses_native_reload_when_enabled(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    call_order = []
    ext, expected_state_info = _make_collective_update_extension(vllm_backend)

    def packed_broadcast_consumer(
        iterator,
        group,
        src,
        post_unpack_func,
        return_iterator=False,
        *,
        num_buffers=None,
    ):
        call_order.append("broadcast")
        assert list(iterator) == [("model.weight", expected_state_info)]
        assert group is ext.model_update_group
        assert src == 0
        assert post_unpack_func is None
        assert return_iterator is True
        assert num_buffers is None
        return iter([("model.weight", "weight-value")])

    def reload_weights(*, weights_iterator):
        call_order.append("reload")
        assert list(weights_iterator) == [("model.weight", "weight-value")]

    ext.model_runner.reload_weights = reload_weights
    config_context = MagicMock()
    config_context.__enter__.side_effect = lambda: call_order.append("config_enter")
    config_context.__exit__.side_effect = lambda *_args: call_order.append(
        "config_exit"
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: config_context
    )
    monkeypatch.setattr(
        vllm_backend, "packed_broadcast_consumer", packed_broadcast_consumer
    )
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: call_order.append("gc"))
    monkeypatch.setattr(
        vllm_backend.torch.cuda,
        "empty_cache",
        lambda: call_order.append("empty_cache"),
    )

    assert ext.update_weights_from_collective(refit_with_reload_api=True) is True
    assert call_order == [
        "broadcast",
        "config_enter",
        "reload",
        "config_exit",
        "gc",
        "empty_cache",
    ]


@pytest.mark.vllm
@pytest.mark.parametrize("reload_raises", [False, True])
def test_collective_reload_uses_runner_config_and_restores_previous_context(
    monkeypatch: pytest.MonkeyPatch, reload_raises: bool
):
    from vllm.config import get_current_vllm_config_or_none, set_current_vllm_config

    from nemo_rl.models.generation.vllm import vllm_backend

    ext, expected_state_info = _make_collective_update_extension(vllm_backend)
    ext.model_runner.vllm_config.kernel_config = SimpleNamespace(
        linear_backend="flashinfer_trtllm"
    )
    previous_config = SimpleNamespace(
        kernel_config=SimpleNamespace(linear_backend="auto")
    )

    def packed_broadcast_consumer(
        iterator, group, src, post_unpack_func, return_iterator=False, num_buffers=None
    ):
        # Only native layerwise refit forces a single receive buffer.
        assert num_buffers is None
        assert list(iterator) == [("model.weight", expected_state_info)]
        assert group is ext.model_update_group
        assert src == 0
        assert post_unpack_func is None
        assert return_iterator is True
        return iter([("model.weight", "updated-weight")])

    def reload_weights(*, weights_iterator):
        current_config = get_current_vllm_config_or_none()
        assert current_config is ext.model_runner.vllm_config
        assert current_config.kernel_config.linear_backend == "flashinfer_trtllm"
        assert list(weights_iterator) == [("model.weight", "updated-weight")]
        if reload_raises:
            raise RuntimeError("reload failed")

    ext.model_runner.reload_weights = reload_weights
    monkeypatch.setattr(
        vllm_backend, "packed_broadcast_consumer", packed_broadcast_consumer
    )
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: None)
    monkeypatch.setattr(vllm_backend.torch.cuda, "empty_cache", lambda: None)

    original_config = get_current_vllm_config_or_none()
    with set_current_vllm_config(previous_config):
        assert (
            ext._update_weights_from_collective(refit_with_reload_api=True)
            is not reload_raises
        )
        assert get_current_vllm_config_or_none() is previous_config
    assert get_current_vllm_config_or_none() is original_config


@pytest.mark.vllm
def test_update_weights_from_collective_reload_closes_abandoned_iterator(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    call_order = []
    ext, expected_state_info = _make_collective_update_extension(vllm_backend)

    class CloseableIterator:
        def __init__(self):
            self.weights = iter(
                [
                    ("model.weight", "weight-value"),
                    ("model.unused_weight", "unused-value"),
                ]
            )
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.weights)

        def close(self):
            call_order.append("close")
            self.closed = True

    weight_iterator = CloseableIterator()

    def packed_broadcast_consumer(
        iterator,
        group,
        src,
        post_unpack_func,
        return_iterator=False,
        *,
        num_buffers=None,
    ):
        call_order.append("broadcast")
        assert list(iterator) == [("model.weight", expected_state_info)]
        assert group is ext.model_update_group
        assert src == 0
        assert post_unpack_func is None
        assert return_iterator is True
        assert num_buffers is None
        return weight_iterator

    def reload_weights(*, weights_iterator):
        call_order.append("reload")
        assert next(weights_iterator) == ("model.weight", "weight-value")

    ext.model_runner.reload_weights = reload_weights
    monkeypatch.setattr(
        vllm_backend, "packed_broadcast_consumer", packed_broadcast_consumer
    )
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: call_order.append("gc"))
    monkeypatch.setattr(
        vllm_backend.torch.cuda,
        "empty_cache",
        lambda: call_order.append("empty_cache"),
    )

    assert ext.update_weights_from_collective(refit_with_reload_api=True) is True
    assert weight_iterator.closed is True
    assert call_order == ["broadcast", "reload", "close", "gc", "empty_cache"]


@pytest.mark.vllm
def test_collective_fp8_uses_native_reload_iterator(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    ext, _ = _make_collective_update_extension(vllm_backend)
    ext.model_runner.vllm_config.quant_config = object()
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _config: True)
    source_weights = iter([("model.weight", "weight-value")])
    quantized_weights = iter(
        [("model.weight", "quantized"), ("model.weight_scale", "scale")]
    )

    def get_quantized_weight_iterator(weights, model_runner, *, refit_with_reload_api):
        assert weights is source_weights
        assert model_runner is ext.model_runner
        assert refit_with_reload_api is True
        return quantized_weights

    monkeypatch.setattr(
        fp8, "get_quantized_weight_iterator", get_quantized_weight_iterator
    )

    assert ext._prepare_reload_weight_iterator(source_weights) is quantized_weights


@pytest.mark.vllm
def test_real_quant_mxfp8_collective_reload_preserves_canonical_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("modelopt.torch.quantization")
    from vllm.model_executor.layers.quantization.modelopt import ModelOptMxFp8Config

    from nemo_rl.modelopt.models.generation.vllm_quant_backend import (
        VllmQuantInternalWorkerExtension,
    )
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    ext, _ = _make_collective_update_extension(
        vllm_backend, extension_cls=VllmQuantInternalWorkerExtension
    )
    ext._is_real_quant_model = lambda: True
    ext.model_runner.vllm_config.model_config.quantization = "modelopt_mxfp8"
    ext.model_runner.vllm_config.quant_config = ModelOptMxFp8Config.from_config(
        {"quant_method": "modelopt", "quant_algo": "MXFP8", "ignore": []}
    )
    assert fp8.is_fp8_model(ext.model_runner.vllm_config)
    monkeypatch.setattr(fp8, "global_fp8_config", None)
    legacy_converter = MagicMock(side_effect=AssertionError("legacy FP8 conversion"))
    monkeypatch.setattr(fp8, "get_quantized_weight_iterator", legacy_converter)
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    loaded_batches = []
    receiver_buffer_counts = []
    ext.model_runner.reload_weights = lambda *, weights_iterator: loaded_batches.append(
        list(weights_iterator)
    )

    for value in (1.0, 2.0):
        weights = [
            (
                "model.layers.0.mlp.down_proj.weight",
                torch.full((2, 32), value).to(torch.float8_e4m3fn),
            ),
            (
                "model.layers.0.mlp.down_proj.weight_scale",
                torch.full((2, 1), 127, dtype=torch.uint8),
            ),
        ]
        ext.state_dict_info = {
            name: (tuple(tensor.shape), tensor.dtype) for name, tensor in weights
        }
        expected_values = [tensor.float().clone() for _, tensor in weights]

        def consume(
            iterator, group, src, post_unpack_func, return_iterator, *, num_buffers=None
        ):
            assert dict(iterator) == ext.state_dict_info
            assert group is ext.model_update_group
            assert src == 0
            assert post_unpack_func is None
            assert return_iterator is True
            receiver_buffer_counts.append(num_buffers)
            return iter(weights)

        monkeypatch.setattr(vllm_backend, "packed_broadcast_consumer", consume)

        assert ext.update_weights_from_collective(refit_with_reload_api=True) is True
        assert len(loaded_batches) == int(value)
        for (name, loaded), (expected_name, expected), expected_value in zip(
            loaded_batches[-1], weights, expected_values, strict=True
        ):
            assert name == expected_name
            assert loaded is expected
            assert loaded.dtype == expected.dtype
            torch.testing.assert_close(loaded.float(), expected_value)

    assert receiver_buffer_counts == [1, 1]
    legacy_converter.assert_not_called()
    assert fp8.global_fp8_config is None


@pytest.mark.vllm
def test_fake_quant_reload_retains_legacy_fp8_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("modelopt.torch.quantization")
    from nemo_rl.modelopt.models.generation.vllm_quant_backend import (
        VllmQuantInternalWorkerExtension,
    )
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    ext, _ = _make_collective_update_extension(
        vllm_backend, extension_cls=VllmQuantInternalWorkerExtension
    )
    ext.model_runner.vllm_config.model_config.quantization = None
    ext.model_runner.vllm_config.quant_config = object()
    source_weights = iter([("model.weight", object())])
    converted_weights = iter([("model.weight", object())])
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _: True)
    converter = MagicMock(return_value=converted_weights)
    monkeypatch.setattr(fp8, "get_quantized_weight_iterator", converter)

    assert ext._prepare_reload_weight_iterator(source_weights) is converted_weights
    converter.assert_called_once_with(
        source_weights, ext.model_runner, refit_with_reload_api=True
    )


@pytest.mark.vllm
@pytest.mark.parametrize("skip_fp8_conversion", [False, True])
def test_prepare_reload_weight_iterator_fixes_gemma3_vision_names(
    monkeypatch, skip_fp8_conversion: bool
):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    ext, _ = _make_collective_update_extension(vllm_backend)
    ext.model_runner.vllm_config.model_config.architectures = [
        "Gemma3ForConditionalGeneration"
    ]
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _config: False)

    result = list(
        ext._prepare_reload_weight_iterator(
            [("vision_tower.patch_embed.w", "w")],
            skip_fp8_conversion=skip_fp8_conversion,
        )
    )

    assert result == [("vision_tower.vision_model.patch_embed.w", "w")]


@pytest.mark.vllm
def test_weight_update_lifecycle_uses_native_reload_for_dsv4(monkeypatch):
    from vllm.model_executor.model_loader import reload as layerwise_reload
    from vllm.model_executor.model_loader.reload import meta

    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import deepseek_v4_fp8, fp8

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="deepseek_v4")
    ext.model_runner = SimpleNamespace(model=model, vllm_config=object())
    ext.model_config = object()
    ext.device = torch.device("cpu")
    call_order = []

    monkeypatch.setattr(fp8, "is_fp8_model", lambda _config: True)
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config",
        lambda _config: contextlib.nullcontext(),
    )
    monkeypatch.setattr(
        layerwise_reload,
        "initialize_layerwise_reload",
        lambda loaded_model: call_order.append(("initialize", loaded_model)),
    )
    monkeypatch.setattr(
        layerwise_reload,
        "finalize_layerwise_reload",
        lambda loaded_model, config: call_order.append(
            ("finalize", loaded_model, config)
        ),
    )
    monkeypatch.setattr(meta, "SKIP_TENSORS", set())

    def prepare_refit(loaded_model):
        call_order.append(("prepare_experts", loaded_model))
        meta.SKIP_TENSORS.add("attn_sink")
        return {"attn_sink"}

    def restore_refit(added, model=None):
        call_order.append(("restore_experts", added))
        meta.SKIP_TENSORS.difference_update(added)

    monkeypatch.setattr(deepseek_v4_fp8, "prepare_refit", prepare_refit)
    monkeypatch.setattr(deepseek_v4_fp8, "restore_refit", restore_refit)
    monkeypatch.setattr(
        deepseek_v4_fp8,
        "finalize_refit",
        lambda loaded_model: call_order.append(("finalize_experts", loaded_model)),
    )
    ext._maybe_process_mtp_drafter_after_loading = lambda: call_order.append(
        ("mtp", None)
    )
    monkeypatch.setattr(
        vllm_backend,
        "_refresh_hpc_modules_after_layerwise_reload",
        lambda loaded_model: call_order.append(("hpc", loaded_model)),
    )
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda: call_order.append(("sync", None))
    )

    with ext._weight_update_lifecycle("collective") as finalize:
        call_order.append(("stream", None))
        finalize()

    assert meta.SKIP_TENSORS == set()
    assert call_order == [
        ("prepare_experts", model),
        ("initialize", model),
        ("stream", None),
        ("finalize", model, ext.model_config),
        ("finalize_experts", model),
        ("hpc", model),
        ("mtp", None),
        ("sync", None),
        ("restore_experts", {"attn_sink"}),
    ]


@pytest.mark.vllm
def test_update_weights_from_collective_preserves_mtp_batched_loading(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    call_order = []
    process_calls = []
    draft_model = torch.nn.Module()
    draft_model_config = object()

    def process_weights_after_loading(model, model_config, device):
        call_order.append("process_mtp" if model is draft_model else "process_main")
        process_calls.append((model, model_config, device))

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        process_weights_after_loading,
    )
    ext, expected_state_info = _make_collective_update_extension(vllm_backend)
    ext._mtp_drafter_weights_from_refit = True
    ext.model_runner.drafter = SimpleNamespace(model=draft_model)
    ext.model_runner.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="mtp", draft_model_config=draft_model_config
        )
    )

    @contextlib.contextmanager
    def set_current_vllm_config(config):
        assert config is ext.model_runner.vllm_config
        call_order.append("config_enter")
        try:
            yield
        finally:
            call_order.append("config_exit")

    monkeypatch.setattr("vllm.config.set_current_vllm_config", set_current_vllm_config)

    def load_weights(weights):
        call_order.append("load")
        assert weights == [("model.weight", "weight-value")]

    def packed_broadcast_consumer(
        iterator, group, src, post_unpack_func, num_buffers=None
    ):
        call_order.append("broadcast")
        assert list(iterator) == [("model.weight", expected_state_info)]
        assert group is ext.model_update_group
        assert src == 0
        post_unpack_func([("model.weight", "weight-value")])

    ext._load_weights = load_weights
    monkeypatch.setattr(
        vllm_backend, "packed_broadcast_consumer", packed_broadcast_consumer
    )
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: call_order.append("gc"))
    monkeypatch.setattr(
        vllm_backend.torch.cuda,
        "empty_cache",
        lambda: call_order.append("empty_cache"),
    )

    assert ext.update_weights_from_collective(refit_with_reload_api=False) is True

    expected_process_calls = [(ext.model_runner.model, ext.model_config, ext.device)]
    expected_call_order = [
        "broadcast",
        "load",
        "config_enter",
        "process_main",
        "config_exit",
        "config_enter",
        "process_mtp",
        "config_exit",
        "gc",
        "empty_cache",
    ]
    expected_process_calls.append((draft_model, draft_model_config, ext.device))

    assert process_calls == expected_process_calls
    assert call_order == expected_call_order


@pytest.mark.vllm
def test_mxfp8_native_linear_refit_uses_vllm_layerwise_reload(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linear = torch.nn.Linear(1, 1)
    linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.Module()
    model.add_module("linear", linear)

    extension = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    extension.model_runner = SimpleNamespace(
        model=model,
        vllm_config=object(),
        reset_encoder_cache=lambda: calls.append("reset_encoder_cache"),
        reset_mm_cache=lambda: calls.append("reset_mm_cache"),
    )
    extension.model_config = object()
    extension.device = torch.device("cpu")
    calls = []

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        lambda root: calls.append(("initialize", root)),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload",
        lambda root, config: calls.append(("finalize", root, config)),
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with extension._weight_update_lifecycle("collective") as finish:
        calls.append("load")
        finish()

    assert calls == [
        ("initialize", linear),
        "load",
        ("finalize", model, extension.model_config),
    ]


@pytest.mark.vllm
@pytest.mark.parametrize("failure_type", [RuntimeError, KeyboardInterrupt])
def test_mxfp8_native_linear_refit_restores_roots_after_initialize_failure(
    monkeypatch, failure_type
):
    from vllm.model_executor.model_loader.reload import (
        initialize_layerwise_reload,
        record_metadata_for_reloading,
    )

    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linears = [torch.nn.Linear(1, 1) for _ in range(2)]
    for linear in linears:
        linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.ModuleList(linears)

    extension = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    extension.model_runner = SimpleNamespace(model=model, vllm_config=object())
    extension.model_config = object()
    extension.device = torch.device("cpu")
    calls = []
    failure = failure_type("initialize failed")
    runtime_parameters = [(linear.weight, linear.bias) for linear in linears]
    record_metadata_for_reloading(model)

    def initialize(root):
        calls.append(("initialize", root))
        initialize_layerwise_reload(root)
        if root is linears[1]:
            raise failure

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        initialize,
    )
    finalize = MagicMock()
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload", finalize
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with pytest.raises(failure_type, match="initialize failed"):
        with extension._weight_update_lifecycle("collective"):
            pytest.fail("weight transfer must not start after initialization fails")

    assert calls == [
        ("initialize", linears[0]),
        ("initialize", linears[1]),
    ]
    finalize.assert_not_called()
    assert extension._nrl_layerwise_reload_failure is failure
    for linear, (weight, bias) in zip(linears, runtime_parameters, strict=True):
        assert linear.weight is weight
        assert linear.bias is bias


@pytest.mark.vllm
def test_mxfp8_native_linear_refit_aborts_partial_weight_load(monkeypatch):
    from vllm.model_executor.model_loader.reload import record_metadata_for_reloading

    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linear = torch.nn.Linear(2, 2)
    linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.Module()
    model.add_module("linear", linear)
    record_metadata_for_reloading(model)

    extension = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    extension.model_runner = SimpleNamespace(model=model, vllm_config=object())
    extension.model_config = object()
    extension.device = torch.device("cpu")
    runtime_weight = linear.weight
    runtime_bias = linear.bias
    original_weight = runtime_weight.detach().clone()
    original_bias = runtime_bias.detach().clone()
    weight_ptr = runtime_weight.data_ptr()
    bias_ptr = runtime_bias.data_ptr()

    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with pytest.raises(RuntimeError, match="transfer failed"):
        with extension._weight_update_lifecycle("collective"):
            linear.weight.weight_loader(
                linear.weight, torch.full_like(original_weight, 42)
            )
            raise RuntimeError("transfer failed")

    assert linear.weight is runtime_weight
    assert linear.bias is runtime_bias
    assert linear.weight.data_ptr() == weight_ptr
    assert linear.bias.data_ptr() == bias_ptr
    assert torch.equal(linear.weight, original_weight)
    assert torch.equal(linear.bias, original_bias)


@pytest.mark.vllm
def test_mxfp8_native_linear_refit_aborts_each_root_after_finalize_failure(
    monkeypatch,
):
    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linears = [torch.nn.Linear(1, 1) for _ in range(2)]
    for linear in linears:
        linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.ModuleList(linears)

    extension = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    extension.model_runner = SimpleNamespace(model=model, vllm_config=object())
    extension.model_config = object()
    extension.device = torch.device("cpu")
    initialized = []
    finalized = []
    aborted = []

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        initialized.append,
    )

    def finalize(root, _config):
        finalized.append(root)
        raise RuntimeError("finalize failed")

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload", finalize
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )
    monkeypatch.setattr(vllm_backend, "_abort_layerwise_reload", aborted.append)

    with pytest.raises(RuntimeError, match="finalize failed"):
        with extension._weight_update_lifecycle("collective") as finish:
            finish()

    assert initialized == linears
    assert finalized == [model]
    assert aborted == list(reversed(linears))


@pytest.mark.vllm
def test_checkpoint_engine_lifecycle_processes_weights_once(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _state_info = _make_collective_update_extension(vllm_backend)
    process_weights = MagicMock()
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        process_weights,
    )
    ext._maybe_process_mtp_drafter_after_loading = MagicMock()

    with ext._weight_update_lifecycle("checkpoint_engine") as finalize:
        finalize()

    process_weights.assert_called_once_with(
        ext.model_runner.model, ext.model_config, ext.device
    )
    ext._maybe_process_mtp_drafter_after_loading.assert_called_once_with()


@pytest.mark.vllm
def test_checkpoint_engine_lifecycle_rejects_native_mxfp8_linear(monkeypatch):
    """The lifecycle re-checks native MXFP8 so an MRO-bypassed validator cannot skip it."""
    from nemo_rl.models.generation.vllm import vllm_backend

    kernel_type = type("FlashInferTrtllmMxfp8LinearKernel", (), {})
    _patch_native_mxfp8_kernel(monkeypatch, kernel_type)
    linear = torch.nn.Linear(1, 1)
    linear.quant_method = SimpleNamespace(kernel=kernel_type())
    model = torch.nn.Module()
    model.add_module("linear", linear)

    extension = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    extension.model_runner = SimpleNamespace(model=model, vllm_config=object())
    extension.model_config = object()
    extension.device = torch.device("cpu")
    extension._maybe_process_mtp_drafter_after_loading = MagicMock()
    initialize = MagicMock()
    finalize = MagicMock()
    process_weights = MagicMock()

    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        initialize,
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload", finalize
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        process_weights,
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with pytest.raises(
        RuntimeError,
        match="checkpoint-engine refit does not support native MXFP8 linear kernels",
    ):
        with extension._weight_update_lifecycle("checkpoint_engine") as finish:
            finish()

    initialize.assert_not_called()
    finalize.assert_not_called()
    process_weights.assert_not_called()
    extension._maybe_process_mtp_drafter_after_loading.assert_not_called()


@pytest.mark.vllm
def test_native_lora_collective_clones_buffers_and_installs_adapter(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.lora_utils import NATIVE_LORA_CONFIG_KEY

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.state_dict_info = {
        "model.layer.lora_A.weight": (torch.Size([2, 4]), torch.bfloat16),
        "model.layer.lora_B.weight": (torch.Size([4, 2]), torch.bfloat16),
    }
    ext.model_update_group = object()
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={NATIVE_LORA_CONFIG_KEY: {"rank": 2, "alpha": 8}}
        )
    )
    source_a = torch.randn(2, 4, dtype=torch.bfloat16)
    source_b = torch.randn(4, 2, dtype=torch.bfloat16)
    installed = {}

    def packed_broadcast_consumer(*, post_unpack_func, **_kwargs):
        post_unpack_func(
            [
                ("model.layer.lora_A.weight", source_a),
                ("model.layer.lora_B.weight", source_b),
            ]
        )

    ext._install_native_lora = lambda tensors: installed.update(tensors)
    monkeypatch.setattr(
        vllm_backend, "packed_broadcast_consumer", packed_broadcast_consumer
    )
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: None)
    monkeypatch.setattr(vllm_backend.torch.cuda, "empty_cache", lambda: None)

    assert ext._update_weights_from_collective(refit_with_reload_api=False) is True
    assert set(installed) == set(ext.state_dict_info)
    torch.testing.assert_close(installed["model.layer.lora_A.weight"], source_a)
    torch.testing.assert_close(installed["model.layer.lora_B.weight"], source_b)
    assert installed["model.layer.lora_A.weight"].data_ptr() != source_a.data_ptr()
    assert installed["model.layer.lora_B.weight"].data_ptr() != source_b.data_ptr()


@pytest.mark.vllm
def test_install_native_lora_replaces_and_activates_stable_adapter(monkeypatch):
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.peft_helper import PEFTHelper

    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.lora_utils import (
        NATIVE_LORA_ADAPTER_ID,
        NATIVE_LORA_CONFIG_KEY,
    )

    rename_mapper = object()
    weights_mapper = MagicMock()
    weights_mapper.get_rename_mapper.return_value = rename_mapper
    model = SimpleNamespace(hf_to_vllm_mapper=weights_mapper)
    adapter_manager = MagicMock()
    adapter_manager.model = model
    adapter_manager.modules = {
        "model.experts": object(),
        "model.layer": object(),
    }
    adapter_manager.packed_modules = {}
    adapter_manager.is_pooling_model = False
    adapter_manager.add_adapter.return_value = True
    lora_manager = SimpleNamespace(
        _adapter_manager=adapter_manager,
        lora_config=SimpleNamespace(lora_dtype=torch.bfloat16),
        vocab_size=128,
    )
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.device = torch.device("cpu")
    ext.model_runner = SimpleNamespace(
        lora_manager=lora_manager,
        vllm_config=SimpleNamespace(
            additional_config={NATIVE_LORA_CONFIG_KEY: {"rank": 2, "alpha": 8}}
        ),
    )
    peft_helper = MagicMock()
    lora = SimpleNamespace(
        loras={
            "model.experts.base_layer": SimpleNamespace(
                lora_a=torch.ones(2, 4), lora_b=torch.ones(4, 2)
            ),
            "model.layer": SimpleNamespace(
                lora_a=torch.ones(2, 4), lora_b=torch.ones(4, 2)
            ),
        }
    )
    from_dict = MagicMock(return_value=peft_helper)
    from_lora_tensors = MagicMock(return_value=lora)
    monkeypatch.setattr(PEFTHelper, "from_dict", from_dict)
    monkeypatch.setattr(LoRAModel, "from_lora_tensors", from_lora_tensors)
    synchronize = MagicMock()
    monkeypatch.setattr(vllm_backend.torch.cuda, "synchronize", synchronize)
    tensors = {
        "model.experts.base_layer.lora_A.weight": torch.ones(2, 4),
        "model.experts.base_layer.lora_B.weight": torch.ones(4, 2),
        "model.layer.lora_A.weight": torch.ones(2, 4),
        "model.layer.lora_B.weight": torch.ones(4, 2),
    }

    ext._install_native_lora(tensors)

    from_dict.assert_called_once_with({"r": 2, "lora_alpha": 8, "target_modules": []})
    peft_helper.validate_legal.assert_called_once_with(lora_manager.lora_config)
    from_lora_tensors.assert_called_once()
    assert from_lora_tensors.call_args.kwargs["device"] == "cpu"
    assert from_lora_tensors.call_args.kwargs["weights_mapper"] is rename_mapper
    weights_mapper.get_rename_mapper.assert_called_once_with()
    adapter_manager.remove_adapter.assert_called_once_with(NATIVE_LORA_ADAPTER_ID)
    adapter_manager.add_adapter.assert_called_once_with(lora)
    adapter_manager.activate_adapter.assert_called_once_with(NATIVE_LORA_ADAPTER_ID)
    synchronize.assert_called_once_with(ext.device)


@pytest.mark.vllm
def test_install_native_lora_rejects_unapplied_runtime_module(monkeypatch):
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.peft_helper import PEFTHelper

    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.lora_utils import NATIVE_LORA_CONFIG_KEY

    adapter_manager = MagicMock()
    adapter_manager.model = SimpleNamespace(hf_to_vllm_mapper=None)
    adapter_manager.modules = {"model.layer": object()}
    adapter_manager.packed_modules = {}
    adapter_manager.is_pooling_model = False
    lora_manager = SimpleNamespace(
        _adapter_manager=adapter_manager,
        lora_config=SimpleNamespace(lora_dtype=torch.bfloat16),
        vocab_size=128,
    )
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.device = torch.device("cpu")
    ext.model_runner = SimpleNamespace(
        lora_manager=lora_manager,
        vllm_config=SimpleNamespace(
            additional_config={NATIVE_LORA_CONFIG_KEY: {"rank": 2, "alpha": 8}}
        ),
    )
    peft_helper = MagicMock()
    monkeypatch.setattr(PEFTHelper, "from_dict", MagicMock(return_value=peft_helper))
    monkeypatch.setattr(
        LoRAModel,
        "from_lora_tensors",
        MagicMock(
            return_value=SimpleNamespace(
                loras={
                    "model.typo": SimpleNamespace(
                        lora_a=torch.ones(2, 4), lora_b=torch.ones(4, 2)
                    )
                }
            )
        ),
    )
    tensors = {
        "model.typo.lora_A.weight": torch.ones(2, 4),
        "model.typo.lora_B.weight": torch.ones(4, 2),
    }

    with pytest.raises(RuntimeError, match="vLLM cannot apply") as exc_info:
        ext._install_native_lora(tensors)

    assert "match_all_linear: false" in str(exc_info.value)
    assert 'exclude_modules: ["*lm_head*"]' in str(exc_info.value)
    assert "policy.generation.lora_refit_mode: merged" in str(exc_info.value)
    adapter_manager.add_adapter.assert_not_called()


@pytest.mark.vllm
def test_install_native_lora_rejects_trainable_skipped_module(monkeypatch):
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.peft_helper import PEFTHelper

    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.lora_utils import NATIVE_LORA_CONFIG_KEY

    adapter_manager = MagicMock()
    adapter_manager.model = SimpleNamespace(
        hf_to_vllm_mapper=None,
        lora_skip_prefixes=["mtp."],
    )
    adapter_manager.modules = {"model.layer": object()}
    adapter_manager.packed_modules = {}
    adapter_manager.is_pooling_model = False
    lora_manager = SimpleNamespace(
        _adapter_manager=adapter_manager,
        lora_config=SimpleNamespace(lora_dtype=torch.bfloat16),
        vocab_size=128,
    )
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.device = torch.device("cpu")
    ext.model_runner = SimpleNamespace(
        lora_manager=lora_manager,
        vllm_config=SimpleNamespace(
            additional_config={NATIVE_LORA_CONFIG_KEY: {"rank": 2, "alpha": 8}}
        ),
    )
    from_lora_tensors = MagicMock()
    monkeypatch.setattr(PEFTHelper, "from_dict", MagicMock())
    monkeypatch.setattr(LoRAModel, "from_lora_tensors", from_lora_tensors)
    tensors = {
        "base_model.model.mtp.layer.lora_A.weight": torch.ones(2, 4),
        "base_model.model.mtp.layer.lora_B.weight": torch.ones(4, 2),
    }

    with pytest.raises(RuntimeError, match="configured to skip"):
        ext._install_native_lora(tensors)

    from_lora_tensors.assert_not_called()
    adapter_manager.remove_adapter.assert_not_called()


@pytest.mark.vllm
@pytest.mark.parametrize("load_after_ack", [False, True])
def test_native_lora_ipc_clones_buffers_and_installs_adapter(
    monkeypatch, load_after_ack
):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.lora_utils import NATIVE_LORA_CONFIG_KEY
    from nemo_rl.models.policy.utils import IPCProtocol, calculate_aligned_size

    tensor_names = ["model.layer.lora_A.weight", "model.layer.lora_B.weight"]
    state_dict_info = {
        tensor_names[0]: (torch.Size([2, 4]), torch.bfloat16),
        tensor_names[1]: (torch.Size([4, 2]), torch.bfloat16),
    }
    used_bytes = calculate_aligned_size(
        torch.bfloat16.itemsize * torch.Size([2, 4]).numel()
    )
    backing_storage = torch.zeros(used_bytes, dtype=torch.uint8)
    backing_values = backing_storage[: 2 * 4 * torch.bfloat16.itemsize].view(
        dtype=torch.bfloat16
    )
    backing_values.fill_(1)
    events = []

    class FakeSocket:
        def __init__(self):
            self.payload_index = 0
            self.sent = []

        def recv_pyobj(self):
            if self.payload_index == 0:
                payload = (object(), [tensor_names[0]], used_bytes)
            elif self.payload_index == 1:
                # Simulate producer reuse immediately after the first data ACK.
                backing_values.fill_(2)
                payload = (object(), [tensor_names[1]], used_bytes)
            else:
                payload = IPCProtocol.COMPLETE
            self.payload_index += 1
            return payload

        def send(self, payload):
            events.append("ack")
            self.sent.append(payload)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.state_dict_info = state_dict_info
    ext.zmq_socket = FakeSocket()
    ext.maybe_init_zmq = lambda: None
    ext.device = SimpleNamespace(index=0)
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config={NATIVE_LORA_CONFIG_KEY: {"rank": 2, "alpha": 8}}
        )
    )
    installed = {}

    def install_native_lora(tensors):
        events.append("install")
        installed.update(tensors)

    ext._install_native_lora = install_native_lora
    ext._can_load_ipc_weights_after_ack = lambda: load_after_ack
    ext._synchronize_before_ipc_data_ack = lambda: events.append("sync")
    monkeypatch.setattr(
        vllm_backend,
        "rebuild_cuda_tensor_from_ipc",
        lambda _handle, _device: backing_storage,
    )
    monkeypatch.setattr(vllm_backend.gc, "collect", lambda: None)
    monkeypatch.setattr(vllm_backend.torch.cuda, "empty_cache", lambda: None)

    assert ext.update_weights_via_ipc_zmq() is True
    assert set(installed) == set(state_dict_info)
    torch.testing.assert_close(
        installed[tensor_names[0]], torch.ones(2, 4, dtype=torch.bfloat16)
    )
    torch.testing.assert_close(
        installed[tensor_names[1]], torch.full((4, 2), 2, dtype=torch.bfloat16)
    )
    assert all(
        tensor.data_ptr() != backing_storage.data_ptr() for tensor in installed.values()
    )
    assert ext.zmq_socket.sent == [IPCProtocol.ACK.value.encode()] * 3
    assert events == ["sync", "ack", "sync", "ack", "install", "ack"]


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("method_name", "expected_rpc_args"),
    [
        ("update_weights_via_ipc_zmq", tuple()),
        ("update_weights_from_collective", (None, True)),
    ],
)
@pytest.mark.parametrize(
    "worker_results, expected", [([True, True], True), ([True, False], False)]
)
def test_sync_weight_updates_check_every_internal_worker(
    method_name, expected_rpc_args, worker_results, expected
):
    """A failure on a later PP rank must not be hidden by rank zero success."""
    from nemo_rl.models.generation.vllm.vllm_worker import VllmGenerationWorkerImpl

    worker = VllmGenerationWorkerImpl.__new__(VllmGenerationWorkerImpl)
    worker.cfg = {"vllm_cfg": {"async_engine": False, "refit_with_reload_api": True}}
    worker.llm = SimpleNamespace(collective_rpc=MagicMock(return_value=worker_results))

    assert getattr(worker, method_name)() is expected
    worker.llm.collective_rpc.assert_called_once_with(
        method_name,
        args=expected_rpc_args,
    )


@pytest.mark.vllm
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method_name", "expected_rpc_method", "expected_rpc_args"),
    [
        ("update_weights_via_ipc_zmq_async", "update_weights_via_ipc_zmq", tuple()),
        (
            "update_weights_from_collective_async",
            "update_weights_from_collective",
            (None, True),
        ),
    ],
)
@pytest.mark.parametrize(
    "worker_results, expected", [([True, True], True), ([True, False], False)]
)
async def test_async_weight_updates_check_every_internal_worker(
    method_name, expected_rpc_method, expected_rpc_args, worker_results, expected
):
    """Async refit also reports failures from every internal PP rank."""
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "vllm_cfg": {
            "async_engine": True,
            "refit_with_reload_api": True,
            "reset_encoder_cache_after_weight_update": True,
        }
    }
    worker.llm = SimpleNamespace(
        collective_rpc=AsyncMock(return_value=worker_results),
        reset_encoder_cache=AsyncMock(),
    )

    assert await getattr(worker, method_name)() is expected
    worker.llm.collective_rpc.assert_awaited_once_with(
        expected_rpc_method,
        args=expected_rpc_args,
    )
    if expected:
        worker.llm.reset_encoder_cache.assert_awaited_once_with()
    else:
        worker.llm.reset_encoder_cache.assert_not_awaited()


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_async_weight_update_skips_encoder_cache_reset_when_disabled():
    """Text-only and in-flight refit users retain the existing cache behavior."""
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {"vllm_cfg": {"async_engine": True}}
    worker.llm = SimpleNamespace(
        collective_rpc=AsyncMock(return_value=[True]),
        reset_encoder_cache=AsyncMock(),
    )

    assert await worker.update_weights_from_collective_async() is True
    worker.llm.reset_encoder_cache.assert_not_awaited()


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_async_weight_update_fails_when_encoder_cache_reset_fails():
    """A successful refit must not resume with stale multimodal encoder outputs."""
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "vllm_cfg": {
            "async_engine": True,
            "reset_encoder_cache_after_weight_update": True,
        }
    }
    worker.llm = SimpleNamespace(
        collective_rpc=AsyncMock(return_value=[True]),
        reset_encoder_cache=AsyncMock(side_effect=RuntimeError("reset failed")),
    )

    assert await worker.update_weights_from_collective_async() is False


@pytest.mark.vllm
def test_worker_prepare_refit_info_forwards_state_dict_info(monkeypatch):
    from nemo_rl.models.generation.vllm.quantization import fp8
    from nemo_rl.models.generation.vllm.vllm_worker import VllmGenerationWorkerImpl

    worker = VllmGenerationWorkerImpl.__new__(VllmGenerationWorkerImpl)
    worker.llm = SimpleNamespace(collective_rpc=MagicMock())
    state_dict_info = {"model.weight": object()}
    serialized_config = {"is_mx": True}
    monkeypatch.setattr(fp8, "serialize_fp8_config", lambda: serialized_config)

    worker.prepare_refit_info(state_dict_info)

    assert worker.llm.collective_rpc.call_args_list == [
        call("prepare_refit_info", args=(state_dict_info, serialized_config)),
    ]


@pytest.mark.vllm
@pytest.mark.parametrize("refit_with_reload_api", [False, True])
def test_generation_prepare_refit_info_allows_mxfp8_grouped_moe(
    monkeypatch,
    refit_with_reload_api,
):
    from nemo_rl.models.generation.vllm import vllm_generation

    generation = vllm_generation.VllmGeneration.__new__(vllm_generation.VllmGeneration)
    generation.cfg = {
        "vllm_cfg": {
            "async_engine": False,
            "refit_with_reload_api": refit_with_reload_api,
            "precision": "fp8",
            "is_mx": True,
        }
    }
    # Same per-leader dispatch as the test below. Asserting on the old whole-group call
    # would pass whatever the code did, since nothing calls it any more.
    leader = MagicMock()
    generation.worker_group = SimpleNamespace(workers=[leader])
    generation.dp_size = 1
    generation._refit_membership = None
    monkeypatch.setattr(vllm_generation.ray, "get", MagicMock(return_value=[None]))

    state_dict_info = {"model.layers.0.mlp.experts.gate_up_proj": object()}
    assert generation.prepare_refit_info(state_dict_info) is None

    leader.prepare_refit_info.remote.assert_called_once_with(
        state_dict_info=state_dict_info
    )
    leader.prepare_refit_info_async.remote.assert_not_called()


@pytest.mark.vllm
def test_generation_prepare_refit_info_rejects_empty_prequant_selection(
    monkeypatch,
):
    from nemo_rl.models.generation.vllm import vllm_generation

    generation = vllm_generation.VllmGeneration.__new__(vllm_generation.VllmGeneration)
    generation.cfg = {
        "vllm_cfg": {
            "async_engine": False,
            "precision": "fp8",
            "is_mx": True,
            "refit_prequantize": True,
        }
    }
    leader = MagicMock()
    generation.worker_group = SimpleNamespace(workers=[leader])
    generation.dp_size = 1
    generation._refit_membership = None
    monkeypatch.setattr(vllm_generation.ray, "get", MagicMock(return_value=[None]))
    state_dict_info = {"model.layers.0.mlp.experts.gate_up_proj": object()}

    with pytest.raises(RuntimeError, match="reported no FP8-eligible parameters"):
        generation.prepare_refit_info(state_dict_info)
    leader.prepare_refit_info.remote.assert_called_once_with(
        state_dict_info=state_dict_info
    )


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_async_worker_prepare_refit_info_forwards_state_dict_info(monkeypatch):
    from nemo_rl.models.generation.vllm.quantization import fp8
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.llm = SimpleNamespace(collective_rpc=AsyncMock())
    state_dict_info = {"model.weight": object()}
    serialized_config = {"is_mx": True}
    monkeypatch.setattr(fp8, "serialize_fp8_config", lambda: serialized_config)

    await worker.prepare_refit_info_async(state_dict_info)

    assert worker.llm.collective_rpc.await_args_list == [
        call("prepare_refit_info", args=(state_dict_info, serialized_config)),
    ]


@pytest.mark.vllm
@pytest.mark.asyncio
async def test_nccl_reshard_refit_resets_encoder_cache():
    """NCCL-reshard refits invalidate encoder outputs just like other transports."""
    from nemo_rl.models.generation.vllm.vllm_worker_async import (
        VllmAsyncGenerationWorkerImpl,
    )

    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "vllm_cfg": {
            "async_engine": True,
            "reset_encoder_cache_after_weight_update": True,
        }
    }
    worker.llm = SimpleNamespace(
        collective_rpc=AsyncMock(return_value=[True]),
        reset_encoder_cache=AsyncMock(),
    )

    assert await worker.nccl_reshard_refit_async() is True
    worker.llm.reset_encoder_cache.assert_awaited_once_with()


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("async_engine", "expected_method"),
    [(False, "prepare_refit_info"), (True, "prepare_refit_info_async")],
)
def test_generation_prepare_refit_info_keeps_reload_flag_out_of_rpc(
    monkeypatch, async_engine, expected_method
):
    from nemo_rl.models.generation.vllm import vllm_generation

    generation = vllm_generation.VllmGeneration.__new__(vllm_generation.VllmGeneration)
    generation.cfg = {
        "vllm_cfg": {
            "async_engine": async_engine,
            "refit_with_reload_api": True,
        }
    }
    # Addressed per surviving DP leader rather than through the worker group: the
    # whole-group fan-out reaches a dead actor once a shard is lost, which is exactly
    # the state prepare_refit_info runs in on the recovery path. _refit_leader_workers
    # with no recorded membership is every leader, so one shard is one worker here.
    leader = MagicMock()
    generation.worker_group = SimpleNamespace(workers=[leader])
    generation.dp_size = 1
    generation._refit_membership = None
    ray_get = MagicMock()
    monkeypatch.setattr(vllm_generation.ray, "get", ray_get)
    state_dict_info = {"model.weight": object()}

    generation.prepare_refit_info(state_dict_info)

    # The point of the test: state_dict_info and nothing else. refit_with_reload_api is
    # a local engine setting and must not travel in the RPC.
    remote = getattr(leader, expected_method).remote
    remote.assert_called_once_with(state_dict_info=state_dict_info)
    ray_get.assert_called_once_with([remote.return_value])


@pytest.mark.vllm
def test_update_weights_via_ipc_acks_manifest_error_and_returns_false(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.policy.utils import IPCProtocol

    class FakeSocket:
        def __init__(self):
            self.sent = []

        def recv_pyobj(self):
            return IPCProtocol.COMPLETE

        def send(self, payload):
            self.sent.append(payload)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.state_dict_info = {"model.weight": (torch.Size([1]), torch.float32)}
    ext.zmq_socket = FakeSocket()
    ext.maybe_init_zmq = lambda: None

    @contextlib.contextmanager
    def lifecycle(_transport):
        yield lambda: pytest.fail("an incomplete transfer must not be finalized")

    ext._weight_update_lifecycle = lifecycle

    assert ext.update_weights_via_ipc_zmq() is False
    assert ext.zmq_socket.sent == [IPCProtocol.ACK.value.encode()]


@pytest.mark.vllm
def test_native_ipc_reload_drains_sender_after_loader_failure(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.policy.utils import IPCProtocol, calculate_aligned_size

    source = torch.tensor([1.0], dtype=torch.float32)
    source_buffer = source.view(torch.uint8)
    used_bytes = calculate_aligned_size(source.nbytes)
    payloads = [
        ("handle-a", ["model.a"], used_bytes),
        ("handle-b", ["model.b"], used_bytes),
        IPCProtocol.COMPLETE,
    ]

    class FakeSocket:
        def __init__(self):
            self.payloads = iter(payloads)
            self.sent = []

        def recv_pyobj(self):
            return next(self.payloads)

        def send(self, payload):
            self.sent.append(payload)

    class OwnedPreparer:
        def __init__(self):
            self.reset_calls = 0
            self.process_calls = 0
            self.finish_calls = 0

        def reset(self):
            self.reset_calls += 1

        def process(self, weights):
            self.process_calls += 1
            return [(name, weight.clone()) for name, weight in weights]

        def finish(self):
            self.finish_calls += 1

    preparer = OwnedPreparer()

    def reload_weights(*, weights_iterator, is_checkpoint_format):
        assert is_checkpoint_format is True
        next(iter(weights_iterator))
        raise RuntimeError("loader failed")

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.state_dict_info = {
        "model.a": (source.shape, source.dtype),
        "model.b": (source.shape, source.dtype),
    }
    ext.device = torch.device("cuda:0")
    ext.zmq_socket = FakeSocket()
    ext.model_runner = SimpleNamespace(
        reload_weights=reload_weights, vllm_config=object()
    )
    ext.maybe_init_zmq = lambda: None
    ext._get_reload_weight_preparer = lambda: preparer
    ext._can_load_ipc_weights_after_ack = lambda: pytest.fail(
        "canonical preparers must dispatch before the legacy scheduling opt-in"
    )
    ext._weight_update_errors_are_fatal = lambda: True
    ext._synchronize_before_ipc_data_ack = lambda: None

    monkeypatch.setattr(
        vllm_backend,
        "rebuild_cuda_tensor_from_ipc",
        lambda _handle, _device_index: source_buffer,
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with pytest.raises(RuntimeError, match="loader failed"):
        ext.update_weights_via_ipc_zmq()

    assert ext.zmq_socket.sent == [IPCProtocol.ACK.value.encode()] * len(payloads)
    assert preparer.reset_calls == 1
    assert preparer.process_calls == 1
    assert preparer.finish_calls == 0


@pytest.mark.vllm
def test_native_ipc_reload_acks_complete_after_preparer_finish_failure(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.policy.utils import IPCProtocol, calculate_aligned_size

    source = torch.tensor([1.0], dtype=torch.float32)
    source_buffer = source.view(torch.uint8)
    used_bytes = calculate_aligned_size(source.nbytes)

    class FakeSocket:
        def __init__(self):
            self.payloads = iter(
                [
                    ("handle", ["model.weight"], used_bytes),
                    IPCProtocol.COMPLETE,
                ]
            )
            self.sent = []

        def recv_pyobj(self):
            return next(self.payloads)

        def send(self, payload):
            self.sent.append(payload)

    class FailingPreparer:
        def reset(self):
            pass

        def process(self, weights):
            return [(name, weight.clone()) for name, weight in weights]

        def finish(self):
            raise RuntimeError("unpaired projection")

    def reload_weights(*, weights_iterator, is_checkpoint_format):
        assert is_checkpoint_format is True
        list(weights_iterator)

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.state_dict_info = {
        "model.weight": (source.shape, source.dtype),
    }
    ext.device = torch.device("cuda:0")
    ext.zmq_socket = FakeSocket()
    ext.model_runner = SimpleNamespace(
        reload_weights=reload_weights, vllm_config=object()
    )
    ext.maybe_init_zmq = lambda: None
    ext._get_reload_weight_preparer = lambda: FailingPreparer()
    ext._weight_update_errors_are_fatal = lambda: True
    ext._synchronize_before_ipc_data_ack = lambda: None

    monkeypatch.setattr(
        vllm_backend,
        "rebuild_cuda_tensor_from_ipc",
        lambda _handle, _device_index: source_buffer,
    )
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with pytest.raises(RuntimeError, match="unpaired projection"):
        ext.update_weights_via_ipc_zmq()

    assert ext.zmq_socket.sent == [IPCProtocol.ACK.value.encode()] * 2


@pytest.mark.vllm
def test_native_ipc_reload_acks_incomplete_manifest_error(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.policy.utils import IPCProtocol

    class FakeSocket:
        def __init__(self):
            self.sent = []

        def recv_pyobj(self):
            return IPCProtocol.COMPLETE

        def send(self, payload):
            self.sent.append(payload)

    preparer = MagicMock()
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.state_dict_info = {"model.weight": (torch.Size([1]), torch.float32)}
    ext.device = torch.device("cuda:0")
    ext.zmq_socket = FakeSocket()
    ext.model_runner = SimpleNamespace(
        reload_weights=lambda **kwargs: list(kwargs["weights_iterator"]),
        vllm_config=object(),
    )
    ext.maybe_init_zmq = lambda: None
    ext._get_reload_weight_preparer = lambda: preparer
    ext._weight_update_errors_are_fatal = lambda: True
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with pytest.raises(vllm_backend.IPCWeightManifestError, match="missing keys"):
        ext.update_weights_via_ipc_zmq()

    preparer.finish.assert_not_called()
    assert ext.zmq_socket.sent == [IPCProtocol.ACK.value.encode()]


@pytest.mark.vllm
def test_native_ipc_reload_drains_sender_when_loader_returns_early(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.policy.utils import IPCProtocol

    payloads = [
        ("handle-a", ["model.a"], 4),
        ("handle-b", ["model.b"], 4),
        IPCProtocol.COMPLETE,
    ]

    class FakeSocket:
        def __init__(self):
            self.payloads = iter(payloads)
            self.sent = []

        def recv_pyobj(self):
            return next(self.payloads)

        def send(self, payload):
            self.sent.append(payload)

    preparer = MagicMock()
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.state_dict_info = {
        "model.a": (torch.Size([1]), torch.float32),
        "model.b": (torch.Size([1]), torch.float32),
    }
    ext.device = torch.device("cuda:0")
    ext.zmq_socket = FakeSocket()
    ext.model_runner = SimpleNamespace(
        reload_weights=lambda **_kwargs: None, vllm_config=object()
    )
    ext.maybe_init_zmq = lambda: None
    ext._get_reload_weight_preparer = lambda: preparer
    ext._weight_update_errors_are_fatal = lambda: True
    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _config: contextlib.nullcontext()
    )

    with pytest.raises(RuntimeError, match="before exhausting"):
        ext.update_weights_via_ipc_zmq()

    preparer.reset.assert_called_once_with()
    preparer.process.assert_not_called()
    preparer.finish.assert_not_called()
    assert ext.zmq_socket.sent == [IPCProtocol.ACK.value.encode()] * len(payloads)


@pytest.mark.vllm
def test_read_mtp_layer_weights_from_checkpoint_filters_and_reads(tmp_path):
    """Only the requested MTP layer tensors are read, across the shards holding them."""
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _read_mtp_layer_weights_from_checkpoint,
    )

    model_dir = tmp_path / "ckpt"
    mtp_block = torch.randn(4, 4)
    mtp_head = torch.randn(2, 4)
    other_layer = torch.randn(4, 4)
    embed = torch.randn(8, 4)
    # MTP layer index is 2; layer 0 and the top-level embed must be ignored.
    _write_sharded_checkpoint(
        model_dir,
        {
            "model-00001-of-00002.safetensors": {
                "model.layers.2.mlp.up_proj.weight": mtp_block,  # MTP, shard 1
                "model.layers.0.mlp.up_proj.weight": other_layer,  # non-MTP, same shard
            },
            "model-00002-of-00002.safetensors": {
                "model.layers.2.shared_head.head.weight": mtp_head,  # MTP, shard 2
                "model.embed_tokens.weight": embed,  # non-MTP, no layer index
            },
        },
    )

    weights = _read_mtp_layer_weights_from_checkpoint(str(model_dir), {2})

    by_name = dict(weights)
    assert set(by_name) == {
        "model.layers.2.mlp.up_proj.weight",
        "model.layers.2.shared_head.head.weight",
    }
    assert torch.equal(by_name["model.layers.2.mlp.up_proj.weight"], mtp_block)
    assert torch.equal(by_name["model.layers.2.shared_head.head.weight"], mtp_head)


@pytest.mark.vllm
def test_read_mtp_layer_weights_from_checkpoint_reads_local_mtp_namespace(tmp_path):
    """Read locally numbered MTP layers and their top-level tensors."""
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _read_mtp_layer_weights_from_checkpoint,
    )

    model_dir = tmp_path / "ckpt"
    local_layer = torch.randn(4, 4)
    projection = torch.randn(4, 4)
    norm = torch.randn(4)
    base_layer = torch.randn(4, 4)
    _write_sharded_checkpoint(
        model_dir,
        {
            "model-00001-of-00002.safetensors": {
                "model.mtp.layers.0.mlp.experts.up_proj.weight": local_layer,
                "model.mtp.fc.weight": projection,
                "model.layers.0.mlp.experts.up_proj.weight": base_layer,
            },
            "model-00002-of-00002.safetensors": {
                "language_model.mtp.norm.weight": norm,
            },
        },
    )

    weights = _read_mtp_layer_weights_from_checkpoint(str(model_dir), {52})

    by_name = dict(weights)
    assert set(by_name) == {
        "model.mtp.layers.0.mlp.experts.up_proj.weight",
        "model.mtp.fc.weight",
        "language_model.mtp.norm.weight",
    }
    assert torch.equal(
        by_name["model.mtp.layers.0.mlp.experts.up_proj.weight"], local_layer
    )
    assert torch.equal(by_name["model.mtp.fc.weight"], projection)
    assert torch.equal(by_name["language_model.mtp.norm.weight"], norm)


@pytest.mark.vllm
def test_load_mtp_weights_from_disk_loads_only_mtp_layer(tmp_path, monkeypatch):
    """Success path: only MTP-layer weights are handed to the drafter, then post-loaded."""
    model_dir = tmp_path / "ckpt"
    _write_sharded_checkpoint(
        model_dir,
        {
            "model-00001-of-00001.safetensors": {
                "model.layers.2.mlp.up_proj.weight": torch.randn(4, 4),  # MTP
                "model.layers.2.embed_tokens.weight": torch.randn(8, 4),  # MTP
                "model.layers.0.mlp.up_proj.weight": torch.randn(4, 4),  # non-MTP
                "model.embed_tokens.weight": torch.randn(8, 4),  # non-MTP
            }
        },
    )
    ext = _make_extension_with_drafter(mtp_start_layer_idx=2, num_mtp_layers=1)
    process_weights = _patch_vllm_postload(monkeypatch)

    result = ext.load_mtp_weights_from_disk(str(model_dir))

    assert result is True
    ext._load_draft_weights.assert_called_once()
    loaded_names = {name for name, _ in ext._load_draft_weights.call_args[0][0]}
    assert loaded_names == {
        "model.layers.2.mlp.up_proj.weight",
        "model.layers.2.embed_tokens.weight",
    }
    process_weights.assert_called_once()


@pytest.mark.vllm
def test_load_mtp_weights_from_disk_uses_layerwise_reload_for_trtllm(
    tmp_path, monkeypatch
):
    """TRTLLM draft weights reload into their preserved runtime storage."""
    from nemo_rl.models.generation.vllm import vllm_backend

    model_dir = tmp_path / "ckpt"
    _write_sharded_checkpoint(
        model_dir,
        {
            "model-00001-of-00001.safetensors": {
                "model.layers.2.mlp.up_proj.weight": torch.randn(4, 4),
            }
        },
    )
    ext = _make_extension_with_drafter(mtp_start_layer_idx=2, num_mtp_layers=1)
    draft_model = ext._get_drafter_model()
    draft_model.modules = _make_unquantized_moe_model("FlashInfer TRTLLM").modules
    call_order = []

    monkeypatch.setattr(
        "vllm.config.set_current_vllm_config", lambda _: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.initialize_layerwise_reload",
        lambda model: call_order.append(("initialize", model)),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.reload.finalize_layerwise_reload",
        lambda model, config: call_order.append(("finalize", model, config)),
    )
    monkeypatch.setattr(
        vllm_backend,
        "_refresh_hpc_modules_after_layerwise_reload",
        lambda model: call_order.append(("hpc", model)),
    )
    monkeypatch.setattr(
        "vllm.model_executor.model_loader.utils.process_weights_after_loading",
        lambda *_: pytest.fail("TRTLLM draft reload must use the layerwise path"),
    )
    ext._load_draft_weights.side_effect = lambda _: call_order.append("load")

    assert ext.load_mtp_weights_from_disk(str(model_dir)) is True
    assert call_order == [
        ("initialize", draft_model),
        "load",
        (
            "finalize",
            draft_model,
            ext.model_runner.vllm_config.speculative_config.draft_model_config,
        ),
        ("hpc", draft_model),
    ]


@pytest.mark.vllm
@pytest.mark.parametrize("is_last_rank", [False, True])
def test_load_mtp_weights_from_disk_without_drafter(
    tmp_path, monkeypatch, is_last_rank
):
    """Only the pipeline stage that owns the drafter requires it to exist."""
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    ext.device = torch.device("cpu")
    ext.model_runner = MagicMock()
    ext.model_runner.get_draft_model = None
    # A runner without a drafter has neither proposer attribute; MagicMock would
    # otherwise conjure a `speculator.model` for the v2-runner lookup.
    ext.model_runner.drafter = None
    ext.model_runner.speculator = None
    ext._load_draft_weights = MagicMock()
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.vllm_backend.get_pp_group",
        lambda: SimpleNamespace(is_last_rank=is_last_rank),
    )

    if is_last_rank:
        with pytest.raises(RuntimeError, match="drafter model is unavailable"):
            ext.load_mtp_weights_from_disk(str(tmp_path))
    else:
        assert ext.load_mtp_weights_from_disk(str(tmp_path)) is False
    ext._load_draft_weights.assert_not_called()


@pytest.mark.vllm
def test_load_mtp_weights_from_disk_raises_when_mtp_weights_missing(
    tmp_path, monkeypatch
):
    """A checkpoint without the MTP layer(s) fails loudly instead of silently."""
    model_dir = tmp_path / "ckpt"
    _write_sharded_checkpoint(
        model_dir,
        {
            "model-00001-of-00001.safetensors": {
                "model.layers.0.mlp.up_proj.weight": torch.randn(4, 4),
                "model.embed_tokens.weight": torch.randn(8, 4),
            }
        },
    )
    ext = _make_extension_with_drafter(mtp_start_layer_idx=2, num_mtp_layers=1)
    _patch_vllm_postload(monkeypatch)

    with pytest.raises(ValueError, match="No MTP layer weights"):
        ext.load_mtp_weights_from_disk(str(model_dir))
    ext._load_draft_weights.assert_not_called()


@pytest.mark.vllm
def test_load_weights_routes_only_policy_weights_to_mtp_drafter(monkeypatch):
    """The MTP path receives policy weights, while Eagle gets draft-prefixed ones."""
    from nemo_rl.models.generation.vllm.quantization import fp8
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    main_model = SimpleNamespace(load_weights=MagicMock())
    ext.model_runner = SimpleNamespace(
        model=main_model,
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(architectures=[])),
    )
    ext._load_draft_weights = MagicMock()
    ext._maybe_refit_mtp_drafter = MagicMock()
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _: False)

    policy_weights = [("model.weight", "policy-value")]
    draft_weights = [("weight", "draft-value")]
    ext._load_weights(policy_weights + [("draft.weight", "draft-value")])

    main_model.load_weights.assert_called_once_with(weights=policy_weights)
    ext._load_draft_weights.assert_called_once_with(draft_weights)
    ext._maybe_refit_mtp_drafter.assert_called_once_with(policy_weights)


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("architecture", "language_model_only", "expected_keys"),
    [
        (
            "Gemma4UnifiedForConditionalGeneration",
            True,
            ["model.language_model.layers.0.self_attn.q_proj.weight"],
        ),
        (
            "Gemma4UnifiedForConditionalGeneration",
            False,
            [
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.embed_vision.pos_embedding",
                "model.vision_embedder.patch_ln1.weight",
                "model.embed_audio.embedding_projection.weight",
            ],
        ),
        (
            "Gemma4ForConditionalGeneration",
            True,
            [
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.embed_vision.pos_embedding",
                "model.vision_embedder.patch_ln1.weight",
                "model.embed_audio.embedding_projection.weight",
            ],
        ),
    ],
)
def test_gemma4_refit_drops_multimodal_weights_only_for_unified_text_generation(
    monkeypatch, architecture, language_model_only, expected_keys
):
    from nemo_rl.models.generation.vllm.quantization import fp8
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    loaded = []
    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    ext.model_runner = SimpleNamespace(
        model=SimpleNamespace(load_weights=lambda *, weights: loaded.extend(weights)),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=[architecture],
                multimodal_config=SimpleNamespace(
                    language_model_only=language_model_only
                ),
            )
        ),
    )
    ext._load_draft_weights = MagicMock()
    ext._maybe_refit_mtp_drafter = MagicMock()
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _: False)
    weights = [
        ("model.language_model.layers.0.self_attn.q_proj.weight", "language"),
        ("model.embed_vision.pos_embedding", "vision"),
        ("model.vision_embedder.patch_ln1.weight", "vision"),
        ("model.embed_audio.embedding_projection.weight", "audio"),
    ]

    ext._load_weights(weights)

    assert [key for key, _ in loaded] == expected_keys


@pytest.mark.vllm
@pytest.mark.parametrize(
    ("architecture", "language_model_only", "expected_keys"),
    [
        (
            "Gemma4UnifiedForConditionalGeneration",
            True,
            ["model.language_model.layers.0.self_attn.q_proj.weight"],
        ),
        (
            "Gemma4UnifiedForConditionalGeneration",
            False,
            [
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.embed_vision.pos_embedding",
                "model.vision_embedder.patch_ln1.weight",
                "model.embed_audio.embedding_projection.weight",
            ],
        ),
        (
            "Gemma4ForConditionalGeneration",
            True,
            [
                "model.language_model.layers.0.self_attn.q_proj.weight",
                "model.embed_vision.pos_embedding",
                "model.vision_embedder.patch_ln1.weight",
                "model.embed_audio.embedding_projection.weight",
            ],
        ),
    ],
)
def test_prepare_reload_weight_iterator_filters_only_unified_text_generation(
    monkeypatch, architecture, language_model_only, expected_keys
):
    from nemo_rl.models.generation.vllm.quantization import fp8
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=[architecture],
                multimodal_config=SimpleNamespace(
                    language_model_only=language_model_only
                ),
            )
        )
    )
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _: False)
    weights = iter(
        [
            ("model.language_model.layers.0.self_attn.q_proj.weight", "language"),
            ("model.embed_vision.pos_embedding", "vision"),
            ("model.vision_embedder.patch_ln1.weight", "vision"),
            ("model.embed_audio.embedding_projection.weight", "audio"),
        ]
    )

    result = list(ext._prepare_reload_weight_iterator(weights))

    assert [key for key, _ in result] == expected_keys


@pytest.mark.vllm
def test_gemma4_unified_refit_logs_dropped_weights_once(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(
                architectures=["Gemma4UnifiedForConditionalGeneration"],
                multimodal_config=SimpleNamespace(language_model_only=True),
            )
        )
    )
    ext._load_hf_weights = MagicMock()
    ext._load_draft_weights = MagicMock()
    ext._maybe_refit_mtp_drafter = MagicMock()
    log_info = MagicMock()
    monkeypatch.setattr(vllm_backend.logger, "info", log_info)
    weights = [
        ("model.language_model.layers.0.self_attn.q_proj.weight", "language"),
        ("model.embed_vision.pos_embedding", "vision"),
        ("model.vision_embedder.patch_ln1.weight", "vision"),
        ("model.embed_audio.embedding_projection.weight", "audio"),
    ]

    ext._load_weights(weights)
    ext._load_weights(weights)

    log_info.assert_called_once_with(
        "Gemma4 Unified text-only refit dropped %d frozen vision/audio weights", 3
    )


@pytest.mark.vllm
@pytest.mark.parametrize(
    "method, from_disk, has_drafter, expected",
    [
        ("mtp", False, True, True),  # co-trained MTP drafter refit from policy stream
        ("deepseek_mtp", False, True, True),  # same, DeepSeek naming
        ("mtp", True, True, False),  # served once from disk -> leave static weights
        ("eagle3", False, True, False),  # non-MTP drafter uses the draft. prefix path
        (None, False, True, False),  # speculative decoding disabled
        ("mtp", False, False, False),  # vLLM built no drafter
    ],
)
def test_mtp_drafter_refit_enabled(method, from_disk, has_drafter, expected):
    """The refit-into-drafter path only fires for a co-trained MTP drafter."""
    ext, _ = _make_mtp_refit_extension(
        method=method, from_disk=from_disk, has_drafter=has_drafter
    )
    assert ext._mtp_drafter_refit_enabled() is expected


@pytest.mark.vllm
@pytest.mark.parametrize("runner", ["legacy", "v2"])
@pytest.mark.parametrize("has_drafter", [True, False])
def test_get_drafter_model_reads_either_runner(runner, has_drafter):
    """The drafter is found under legacy ``drafter`` and v2 ``speculator`` alike.

    vLLM 0.29 made the v2 model runner the default and it keeps the proposer as
    ``speculator``; reading only ``drafter`` left the co-trained MTP head on its
    dummy load-time weights (0% acceptance on nemotron3-super).
    """
    ext, drafter_model = _make_mtp_refit_extension(
        method="mtp", from_disk=False, has_drafter=has_drafter, runner=runner
    )

    assert ext._get_drafter_model() is drafter_model
    assert ext._mtp_drafter_refit_enabled() is has_drafter


@pytest.mark.vllm
def test_mtp_drafter_refit_enabled_warns_once_without_drafter(caplog):
    """A co-trained MTP head with no drafter to feed is reported, once per worker."""
    ext, _ = _make_mtp_refit_extension(method="mtp", from_disk=False, has_drafter=False)

    with caplog.at_level(
        "WARNING", logger="nemo_rl.models.generation.vllm.vllm_backend"
    ):
        assert ext._mtp_drafter_refit_enabled() is False
        assert ext._mtp_drafter_refit_enabled() is False

    warnings = [
        r for r in caplog.records if "exposes no drafter model" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "model_runner.drafter / model_runner.speculator" in warnings[0].getMessage()


@pytest.mark.vllm
def test_installed_vllm_runners_keep_the_drafter_under_a_known_attribute():
    """Trip-wire: the installed vLLM model runner assigns the proposer under a name
    ``_get_drafter_model`` looks at, so a future rename fails here, not as 0% MTP
    acceptance in a nightly. vLLM 0.35 removed the legacy runner, so only the v2
    runner is left to check."""
    import inspect

    from nemo_rl.models.generation.vllm.speculator_runtime import (
        DRAFTER_OWNER_ATTRS,
    )

    pytest.importorskip("vllm")
    from vllm.v1.worker.gpu import model_runner as v2_runner_module

    known = tuple(attr for attr, _ in DRAFTER_OWNER_ATTRS)
    for module in (v2_runner_module,):
        source = inspect.getsource(module.GPUModelRunner)
        assigned = {
            attr for attr in ("drafter", "speculator") if f"self.{attr} = " in source
        }
        assert assigned, (
            f"{module.__name__}.GPUModelRunner assigns no proposer attribute"
        )
        assert assigned <= set(known), (
            f"{module.__name__}.GPUModelRunner keeps the proposer under {assigned}, "
            f"which _get_drafter_model does not read ({known})"
        )


@pytest.mark.vllm
@pytest.mark.parametrize("weights_from_refit", [False, True])
def test_configure_mtp_drafter_weight_source(weights_from_refit):
    """Checkpoint-loaded MTP stays static for both dummy and auto model loads."""
    ext, _ = _make_mtp_refit_extension(method="mtp", from_disk=False)

    ext.configure_mtp_drafter_weight_source(weights_from_refit)

    assert ext._mtp_drafter_weights_from_refit is weights_from_refit
    assert ext._mtp_drafter_refit_enabled() is weights_from_refit


@pytest.mark.vllm
def test_maybe_refit_mtp_drafter_loads_when_enabled():
    """A co-trained MTP drafter is fed the (vocab-trimmed) policy weights on refit."""
    ext, drafter_model = _make_mtp_refit_extension(method="mtp", from_disk=False)
    weights = [("mtp.layers.0.weight", "w0")]
    trimmed = [("mtp.layers.0.weight", "trimmed")]
    # Isolate from _trim_vocab_padding, which needs a real vLLM module tree.
    ext._trim_vocab_padding = MagicMock(return_value=trimmed)

    ext._maybe_refit_mtp_drafter(weights)

    ext._trim_vocab_padding.assert_called_once_with(drafter_model, weights)
    drafter_model.load_weights.assert_called_once_with(weights=trimmed)


@pytest.mark.vllm
@pytest.mark.parametrize(
    "method, from_disk",
    [
        ("mtp", True),  # disk-served MTP drafter must not be reloaded on refit
        ("eagle3", False),  # non-MTP drafter is handled elsewhere
    ],
)
def test_maybe_refit_mtp_drafter_noop_when_gated(method, from_disk):
    """The drafter is left untouched for the disk-load path and non-MTP drafters."""
    ext, drafter_model = _make_mtp_refit_extension(method=method, from_disk=from_disk)
    ext._trim_vocab_padding = MagicMock()

    ext._maybe_refit_mtp_drafter([("mtp.layers.0.weight", "w0")])

    ext._trim_vocab_padding.assert_not_called()
    drafter_model.load_weights.assert_not_called()


@pytest.mark.vllm
def test_maybe_process_mtp_drafter_after_loading_when_enabled(monkeypatch):
    """The refit MTP drafter is finalized against its own draft_model_config."""
    draft_model_config = object()
    ext, drafter_model = _make_mtp_refit_extension(
        method="mtp", from_disk=False, draft_model_config=draft_model_config
    )
    process_weights = _patch_vllm_postload(monkeypatch)

    ext._maybe_process_mtp_drafter_after_loading()

    process_weights.assert_called_once_with(
        drafter_model, draft_model_config, ext.device
    )


@pytest.mark.vllm
def test_maybe_process_mtp_drafter_after_loading_noop_when_disk_loaded(monkeypatch):
    """The disk-load path already finalized its weights, so refit skips reprocessing."""
    ext, _ = _make_mtp_refit_extension(method="mtp", from_disk=True)
    process_weights = _patch_vllm_postload(monkeypatch)

    ext._maybe_process_mtp_drafter_after_loading()

    process_weights.assert_not_called()


def _patch_pp_group(monkeypatch, vllm_backend, *, is_last_rank=True):
    # vllm_backend binds get_pp_group at import; draft_utils resolves it per call.
    # A non-last rank is stage 0 of a two-stage pipeline.
    group = SimpleNamespace(
        is_last_rank=is_last_rank,
        rank_in_group=0,
        world_size=1 if is_last_rank else 2,
    )
    monkeypatch.setattr("vllm.distributed.parallel_state.get_pp_group", lambda: group)
    monkeypatch.setattr(vllm_backend, "get_pp_group", lambda: group)


def _make_dspark_refit_extension(
    vllm_backend, *, has_speculator=True, drafter_param_names=None, method="dspark"
):
    """Extension wired for co-trained-draft refit-manifest tests.

    The default fake drafter mimics the pinned vLLM Qwen3DSparkForCausalLM
    layout: fused qkv/gate_up parameters, a mask_embedding placeholder, and an
    owned lm_head. Ownership is controlled via
    _patch_pp_group in tests.
    """
    if drafter_param_names is None:
        drafter_param_names = [
            "model.embed_tokens.weight",
            "model.layers.0.self_attn.qkv_proj.weight",
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.mlp.gate_up_proj.weight",
            "model.fc.weight",
            "model.hidden_norm.weight",
            "model.norm.weight",
            "model.markov_head.markov_w1.weight",
            "model.markov_head.markov_w2.weight",
            "model.mask_embedding",
            "lm_head.weight",
        ]
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    drafter_model = None
    if has_speculator:
        drafter_model = SimpleNamespace(
            named_parameters=lambda: [(n, None) for n in drafter_param_names],
            load_weights=MagicMock(),
        )
    ext.model_runner = SimpleNamespace(
        model=torch.nn.Module(),
        vllm_config=SimpleNamespace(speculative_config=SimpleNamespace(method=method)),
        speculator=SimpleNamespace(model=drafter_model) if has_speculator else None,
    )
    return ext, drafter_model


# The pinned vLLM Eagle3Qwen3ForCausalLM layout: single fused decoder layer,
# aux-feature fc, d2t exposed as the draft_id_to_target_id parameter.
_EAGLE3_DRAFTER_PARAM_NAMES = [
    "model.embed_tokens.weight",
    "model.layers.0.self_attn.qkv_proj.weight",
    "model.layers.0.self_attn.o_proj.weight",
    "model.layers.0.self_attn.q_norm.weight",
    "model.layers.0.self_attn.k_norm.weight",
    "model.layers.0.hidden_norm.weight",
    "model.layers.0.input_layernorm.weight",
    "model.layers.0.post_attention_layernorm.weight",
    "model.layers.0.mlp.gate_up_proj.weight",
    "model.layers.0.mlp.down_proj.weight",
    "model.fc.weight",
    "model.norm.weight",
    "lm_head.weight",
    "draft_id_to_target_id",
]


def _complete_eagle3_draft_info():
    keys = [
        "draft.embed_tokens.weight",
        "draft.layers.0.self_attn.q_proj.weight",
        "draft.layers.0.self_attn.k_proj.weight",
        "draft.layers.0.self_attn.v_proj.weight",
        "draft.layers.0.self_attn.o_proj.weight",
        "draft.layers.0.self_attn.q_norm.weight",
        "draft.layers.0.self_attn.k_norm.weight",
        "draft.layers.0.hidden_norm.weight",
        "draft.layers.0.input_layernorm.weight",
        "draft.layers.0.post_attention_layernorm.weight",
        "draft.layers.0.mlp.gate_proj.weight",
        "draft.layers.0.mlp.up_proj.weight",
        "draft.layers.0.mlp.down_proj.weight",
        "draft.fc.weight",
        "draft.norm.weight",
        "draft.lm_head.weight",
        "draft.d2t",
    ]
    info = {key: ((4, 4), torch.bfloat16) for key in keys}
    info["model.weight"] = ((4, 4), torch.bfloat16)
    return info


def _complete_dspark_draft_info():
    keys = [
        "draft.embed_tokens.weight",
        "draft.layers.0.self_attn.q_proj.weight",
        "draft.layers.0.self_attn.k_proj.weight",
        "draft.layers.0.self_attn.v_proj.weight",
        "draft.layers.0.self_attn.q_norm.weight",
        "draft.layers.0.mlp.gate_proj.weight",
        "draft.layers.0.mlp.up_proj.weight",
        "draft.fc.weight",
        "draft.hidden_norm.weight",
        "draft.norm.weight",
        "draft.markov_head.markov_w1.weight",
        "draft.markov_head.markov_w2.weight",
        "draft.lm_head.weight",
    ]
    info = {key: ((4, 4), torch.bfloat16) for key in keys}
    info["model.weight"] = ((4, 4), torch.bfloat16)
    return info


@pytest.mark.vllm
def test_dspark_owner_accepts_complete_draft_manifest(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(vllm_backend)
    _patch_pp_group(monkeypatch, vllm_backend)
    info = _complete_dspark_draft_info()
    # Keys the drafter's loader intentionally skips are tolerated as extras.
    info["draft.confidence_head.proj.weight"] = ((4,), torch.bfloat16)
    ext.prepare_refit_info(info)
    assert ext.state_dict_info is info


@pytest.mark.vllm
@pytest.mark.parametrize(
    "dropped_key",
    ["draft.embed_tokens.weight", "draft.lm_head.weight"],
)
def test_dspark_owner_rejects_missing_draft_keys(monkeypatch, dropped_key):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(vllm_backend)
    _patch_pp_group(monkeypatch, vllm_backend)
    info = _complete_dspark_draft_info()
    del info[dropped_key]
    with pytest.raises(RuntimeError, match="missing draft keys"):
        ext.prepare_refit_info(info)


@pytest.mark.vllm
@pytest.mark.parametrize("method", ["dspark", "dflash"])
def test_owner_accepts_stream_without_target_shared_draft_keys(monkeypatch, method):
    # vLLM aliases the target's embed_tokens/lm_head into a drafter whose
    # checkpoint has none, so the Megatron stream leaves them out.
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, drafter_model = _make_dspark_refit_extension(vllm_backend, method=method)
    target_model = torch.nn.Module()
    target_model.embed_tokens = torch.nn.Embedding(4, 4)
    target_model.lm_head = torch.nn.Linear(4, 4, bias=False)
    ext.model_runner.model = target_model
    shared = {
        "model.embed_tokens.weight": target_model.embed_tokens.weight,
        "lm_head.weight": target_model.lm_head.weight,
    }
    names = [name for name, _ in drafter_model.named_parameters()]
    drafter_model.named_parameters = lambda: [(n, shared.get(n)) for n in names]
    _patch_pp_group(monkeypatch, vllm_backend)
    info = _complete_dspark_draft_info()
    del info["draft.embed_tokens.weight"]
    del info["draft.lm_head.weight"]
    ext.prepare_refit_info(info)
    assert ext.state_dict_info is info


@pytest.mark.vllm
def test_dspark_owner_rejects_unexpected_draft_keys(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(vllm_backend)
    _patch_pp_group(monkeypatch, vllm_backend)
    info = _complete_dspark_draft_info()
    info["draft.renamed_bogus.weight"] = ((4, 4), torch.bfloat16)
    with pytest.raises(RuntimeError, match="unexpected draft keys"):
        ext.prepare_refit_info(info)


@pytest.mark.vllm
def test_eagle3_non_owner_skips_draft_payloads(monkeypatch):
    # DFlash/DSpark run only at PP=1, so eagle3 is the speculator with
    # non-owning stages.
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(
        vllm_backend, has_speculator=False, method="eagle3"
    )
    _patch_pp_group(monkeypatch, vllm_backend, is_last_rank=False)
    # Non-owning ranks neither validate the draft manifest nor require a
    # drafter for draft payloads.
    ext.prepare_refit_info(_complete_eagle3_draft_info())
    assert not ext._load_draft_weights(
        [("draft.embed_tokens.weight", torch.zeros(1))],
        runtime_adapter=ext._draft_runtime_adapter,
    )


@pytest.mark.vllm
def test_dspark_owner_without_speculator_raises(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(vllm_backend, has_speculator=False)
    _patch_pp_group(monkeypatch, vllm_backend)
    with pytest.raises(RuntimeError, match="no drafter"):
        ext._load_draft_weights([("embed_tokens.weight", torch.zeros(1))])


@pytest.mark.vllm
def test_dspark_static_drafter_manifest_without_draft_keys_passes(monkeypatch):
    """policy.draft.enabled=false: drafter loads from disk, refits carry only
    policy weights, and the manifest legitimately has zero draft.* keys."""
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(vllm_backend)
    _patch_pp_group(monkeypatch, vllm_backend)
    info = {"model.weight": ((4, 4), torch.bfloat16)}
    ext.prepare_refit_info(info)
    assert ext.state_dict_info is info


@pytest.mark.vllm
def test_dspark_alias_guard_rejects_target_shared_modules():
    from nemo_rl.models.generation.vllm import draft_utils

    shared_embed = SimpleNamespace(weight=torch.zeros(4, 2))
    shared_head = SimpleNamespace(weight=torch.zeros(4, 2))
    model_runner = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(embed_tokens=shared_embed), lm_head=shared_head
        )
    )
    draft_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=shared_embed), lm_head=shared_head
    )
    weights = [
        ("model.embed_tokens.weight", torch.zeros(4, 2)),
        ("lm_head.weight", torch.zeros(4, 2)),
    ]
    with pytest.raises(RuntimeError, match="share storage"):
        draft_utils._assert_drafter_owns_modules(model_runner, draft_model, weights)


@pytest.mark.vllm
def test_dspark_alias_guard_accepts_drafter_owned_modules():
    from nemo_rl.models.generation.vllm import draft_utils

    model_runner = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(
                embed_tokens=SimpleNamespace(weight=torch.zeros(4, 2))
            ),
            lm_head=SimpleNamespace(weight=torch.zeros(4, 2)),
        )
    )
    draft_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.zeros(4, 2))),
        lm_head=SimpleNamespace(weight=torch.zeros(4, 2)),
    )
    weights = [
        ("model.embed_tokens.weight", torch.zeros(4, 2)),
        ("lm_head.weight", torch.zeros(4, 2)),
    ]
    draft_utils._assert_drafter_owns_modules(model_runner, draft_model, weights)


@pytest.mark.vllm
def test_dspark_alias_guard_ignores_shared_modules_not_in_refit():
    from nemo_rl.models.generation.vllm import draft_utils

    shared_embed = SimpleNamespace(weight=torch.zeros(4, 2))
    shared_head = SimpleNamespace(weight=torch.zeros(4, 2))
    model_runner = SimpleNamespace(
        model=SimpleNamespace(
            model=SimpleNamespace(embed_tokens=shared_embed), lm_head=shared_head
        )
    )
    draft_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=shared_embed), lm_head=shared_head
    )
    # A static-drafter-style refit without embed/lm_head keys may keep sharing.
    weights = [("model.fc.weight", torch.zeros(4, 2))]
    draft_utils._assert_drafter_owns_modules(model_runner, draft_model, weights)


@pytest.mark.vllm
def test_dflash_owner_accepts_dspark_shaped_manifest_without_markov(monkeypatch):
    """The dflash drafter layout is the dspark layout minus the markov head."""
    from nemo_rl.models.generation.vllm import vllm_backend

    param_names = [
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.qkv_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.mlp.gate_up_proj.weight",
        "model.fc.weight",
        "model.hidden_norm.weight",
        "model.norm.weight",
        "model.mask_embedding",
        "lm_head.weight",
    ]
    ext, _ = _make_dspark_refit_extension(
        vllm_backend, drafter_param_names=param_names, method="dflash"
    )
    _patch_pp_group(monkeypatch, vllm_backend)
    info = _complete_dspark_draft_info()
    del info["draft.markov_head.markov_w1.weight"]
    del info["draft.markov_head.markov_w2.weight"]
    ext.prepare_refit_info(info)
    assert ext.state_dict_info is info


@pytest.mark.vllm
def test_dflash_owner_rejects_markov_keys(monkeypatch):
    """dflash drafts must not stream markov-head weights."""
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(
        vllm_backend,
        drafter_param_names=[
            "model.embed_tokens.weight",
            "model.fc.weight",
            "lm_head.weight",
        ],
        method="dflash",
    )
    _patch_pp_group(monkeypatch, vllm_backend)
    info = {
        "draft.embed_tokens.weight": ((4, 4), torch.bfloat16),
        "draft.fc.weight": ((4, 4), torch.bfloat16),
        "draft.lm_head.weight": ((4, 4), torch.bfloat16),
        "draft.markov_head.markov_w1.weight": ((4, 4), torch.bfloat16),
    }
    with pytest.raises(RuntimeError, match="unexpected draft keys"):
        ext.prepare_refit_info(info)


@pytest.mark.vllm
def test_eagle3_owner_accepts_complete_draft_manifest(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(
        vllm_backend,
        drafter_param_names=_EAGLE3_DRAFTER_PARAM_NAMES,
        method="eagle3",
    )
    _patch_pp_group(monkeypatch, vllm_backend)
    info = _complete_eagle3_draft_info()
    # t2d is training-only and tolerated as an extra.
    info["draft.t2d"] = ((4,), torch.bool)
    ext.prepare_refit_info(info)
    assert ext.state_dict_info is info


@pytest.mark.vllm
@pytest.mark.parametrize(
    "dropped_key",
    ["draft.fc.weight", "draft.d2t", "draft.lm_head.weight"],
)
def test_eagle3_owner_rejects_missing_draft_keys(monkeypatch, dropped_key):
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(
        vllm_backend,
        drafter_param_names=_EAGLE3_DRAFTER_PARAM_NAMES,
        method="eagle3",
    )
    _patch_pp_group(monkeypatch, vllm_backend)
    info = _complete_eagle3_draft_info()
    del info[dropped_key]
    with pytest.raises(RuntimeError, match="missing draft keys"):
        ext.prepare_refit_info(info)


@pytest.mark.vllm
def test_eagle3_owner_rejects_dspark_only_extras(monkeypatch):
    """mask_embedding/confidence_head are tolerated for dspark, not eagle3."""
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(
        vllm_backend,
        drafter_param_names=_EAGLE3_DRAFTER_PARAM_NAMES,
        method="eagle3",
    )
    _patch_pp_group(monkeypatch, vllm_backend)
    info = _complete_eagle3_draft_info()
    info["draft.mask_embedding"] = ((4,), torch.bfloat16)
    with pytest.raises(RuntimeError, match="unexpected draft keys"):
        ext.prepare_refit_info(info)


@pytest.mark.vllm
def test_eagle3_megatron_partial_manifest_requires_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The megatron eagle3 exporter streams a PARTIAL drafter (midlayer.*
    alias, no embed_tokens) and relies on drafter module sharing; exact-key
    validation must only apply to the Automodel full stream."""
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(
        vllm_backend,
        drafter_param_names=_EAGLE3_DRAFTER_PARAM_NAMES,
        method="eagle3",
    )
    _patch_pp_group(monkeypatch, vllm_backend)
    info = {
        "model.weight": ((4, 4), torch.bfloat16),
        "draft.fc.weight": ((4, 4), torch.bfloat16),
        "draft.midlayer.self_attn.q_proj.weight": ((4, 4), torch.bfloat16),
        "draft.norm.weight": ((4,), torch.bfloat16),
        "draft.lm_head.weight": ((4, 4), torch.bfloat16),
        "draft.d2t": ((4,), torch.int64),
    }
    monkeypatch.setenv(vllm_backend.DRAFT_DISABLE_MODULE_SHARING_ENV, "lm_head")
    with pytest.raises(RuntimeError, match=r"requires draft\.lm_head\.weight"):
        ext.prepare_refit_info(
            {k: v for k, v in info.items() if k != "draft.lm_head.weight"}
        )
    ext.prepare_refit_info(info)
    assert ext.state_dict_info is info


@pytest.mark.vllm
def test_eagle3_megatron_partial_manifest_without_drafter_hard_fails_at_prepare(
    monkeypatch,
):
    """An owning rank with a non-empty (even partial) draft manifest but no
    drafter model must hard-fail in prepare_refit_info, when it resolves the
    draft runtime, not defer to _load_draft_weights's warn-and-skip path."""
    from nemo_rl.models.generation.vllm import vllm_backend

    ext, _ = _make_dspark_refit_extension(
        vllm_backend,
        has_speculator=False,
        method="eagle3",
    )
    _patch_pp_group(monkeypatch, vllm_backend)
    info = {
        "model.weight": ((4, 4), torch.bfloat16),
        "draft.fc.weight": ((4, 4), torch.bfloat16),
        "draft.midlayer.self_attn.q_proj.weight": ((4, 4), torch.bfloat16),
    }
    with pytest.raises(RuntimeError, match="owner draft model is unavailable"):
        ext.prepare_refit_info(info)


@pytest.mark.vllm
@pytest.mark.parametrize("shared", [False, True])
def test_eagle3_partial_refit_preserves_the_policy_head(shared: bool) -> None:
    from nemo_rl.models.generation.vllm.vllm_backend import VllmInternalWorkerExtension

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    target_head = SimpleNamespace(weight=torch.ones(4, 2))
    draft_head = target_head if shared else SimpleNamespace(weight=torch.zeros(4, 2))

    def load_weights(weights: list[tuple[str, torch.Tensor]]) -> None:
        [(name, tensor)] = weights
        assert name == "lm_head.weight"
        draft_head.weight.copy_(tensor)

    drafter = SimpleNamespace(
        lm_head=draft_head,
        named_parameters=lambda: [],
        named_modules=lambda: [],
        load_weights=load_weights,
    )
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(method="eagle3")
        ),
        speculator=SimpleNamespace(model=drafter),
        model=SimpleNamespace(lm_head=target_head),
    )
    weights = [("lm_head.weight", torch.full((4, 2), 3.0))]
    if shared:
        with pytest.raises(RuntimeError, match="lm_head.*share storage"):
            ext._load_draft_weights(weights)
    else:
        assert ext._load_draft_weights(weights)
        torch.testing.assert_close(draft_head.weight, weights[0][1])
    torch.testing.assert_close(target_head.weight, torch.ones(4, 2))


@pytest.mark.vllm
def test_eagle3_partial_refit_keeps_embedding_sharing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    from nemo_rl.models.generation.vllm.draft_utils import disable_draft_module_sharing

    monkeypatch.setattr(eagle_utils, "_should_share", eagle_utils._should_share)
    disable_draft_module_sharing(head_only=True)
    eagle = SimpleNamespace(has_own_lm_head=False, has_own_embed_tokens=False)
    assert not eagle_utils._should_share(eagle, "has_own_lm_head", None, None)
    assert eagle_utils._should_share(eagle, "has_own_embed_tokens", None, None)
    eagle.has_own_embed_tokens = True
    assert not eagle_utils._should_share(eagle, "has_own_embed_tokens", None, None)


@pytest.mark.vllm
def test_eagle3_full_stream_alias_guard_still_fires():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    shared_embed = SimpleNamespace(weight=torch.zeros(4, 2))
    drafter = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=shared_embed),
        lm_head=SimpleNamespace(weight=torch.zeros(4, 2)),
        named_parameters=lambda: [],
        load_weights=MagicMock(),
    )
    ext.model_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(method="eagle3")
        ),
        speculator=SimpleNamespace(model=drafter),
        model=SimpleNamespace(
            model=SimpleNamespace(embed_tokens=shared_embed),
            lm_head=SimpleNamespace(weight=torch.zeros(4, 2)),
        ),
    )
    weights = [("embed_tokens.weight", torch.zeros(4, 2))]
    with pytest.raises(RuntimeError, match="share storage"):
        ext._load_draft_weights(weights)


@pytest.mark.vllm
def test_disable_draft_module_sharing_forces_ownership(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.dflash import utils as dflash_utils
    from vllm.v1.worker.gpu.spec_decode.dspark import utils as dspark_utils
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    from nemo_rl.models.generation.vllm.vllm_backend import (
        disable_draft_module_sharing,
    )

    # The dspark loader shares through eagle's helpers, which read
    # eagle_utils._should_share. If dspark gets its own copy, it needs patching.
    assert not hasattr(dspark_utils, "_should_share")
    for module in (eagle_utils, dflash_utils):
        # setattr with the current value so monkeypatch restores it afterwards.
        monkeypatch.setattr(module, "_should_share", module._should_share)

    disable_draft_module_sharing()
    for module in (eagle_utils, dflash_utils):
        assert module._should_share(None, "has_own_embed_tokens", None, None) is False


class _FakeHfToVllmMapper:
    """Stands in for vLLM's WeightsMapper: only `_map_name` is consulted."""

    def __init__(self, renames: dict[str, str | None]) -> None:
        self._renames = renames

    def _map_name(self, key: str) -> str | None:
        return self._renames.get(key, key)


@pytest.mark.vllm
def test_drop_tied_embedding_aliases_removes_only_aliases_without_mapper():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _drop_tied_embedding_aliases,
    )

    weights = [
        ("model.embed_tokens.weight", "embed"),
        ("lm_head.weight", "head"),
        ("model.layers.0.mlp.up_proj.weight", "mlp"),
    ]
    kept = list(
        _drop_tied_embedding_aliases(
            weights, {"lm_head.weight": "model.embed_tokens.weight"}, mapper=None
        )
    )
    assert kept == [weights[0], weights[2]]


@pytest.mark.vllm
def test_drop_tied_embedding_aliases_matches_on_vllm_names_via_mapper():
    """Gemma-style models alias `language_model.lm_head.weight` in vLLM names."""
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _drop_tied_embedding_aliases,
    )

    mapper = _FakeHfToVllmMapper(
        {
            "lm_head.weight": "language_model.lm_head.weight",
            "unused.weight": None,  # a mapper may drop a weight entirely
        }
    )
    weights = [
        ("lm_head.weight", "head"),
        ("unused.weight", "x"),
        ("model.embed_tokens.weight", "embed"),
    ]
    kept = list(
        _drop_tied_embedding_aliases(
            weights,
            {
                "language_model.lm_head.weight": "language_model.model.embed_tokens.weight"
            },
            mapper,
        )
    )
    assert [name for name, _ in kept] == ["unused.weight", "model.embed_tokens.weight"]


@pytest.mark.vllm
def test_drop_tied_embedding_aliases_is_passthrough_without_aliases():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        _drop_tied_embedding_aliases,
    )

    weights = [("lm_head.weight", "head")]
    assert list(_drop_tied_embedding_aliases(weights, {}, mapper=None)) == weights


@pytest.mark.vllm
def test_load_weights_drops_tied_lm_head_before_vllm_load(monkeypatch):
    """The alias never reaches load_weights; the MTP drafter still sees it."""
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    loaded = []
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=SimpleNamespace(load_weights=lambda *, weights: loaded.extend(weights)),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(architectures=["Qwen2ForCausalLM"])
        ),
    )
    ext._load_draft_weights = MagicMock()
    ext._maybe_refit_mtp_drafter = MagicMock()
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _: False)
    monkeypatch.setattr(
        vllm_backend,
        "_tied_embedding_aliases",
        lambda model: {"lm_head.weight": "model.embed_tokens.weight"},
    )
    weights = [
        ("model.layers.0.mlp.up_proj.weight", "mlp"),
        ("lm_head.weight", "head"),
    ]

    ext._load_weights(weights)

    assert [key for key, _ in loaded] == ["model.layers.0.mlp.up_proj.weight"]
    ext._maybe_refit_mtp_drafter.assert_called_once_with(weights)


@pytest.mark.vllm
def test_load_weights_keeps_everything_when_vllm_reports_no_aliases(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    loaded = []
    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=SimpleNamespace(load_weights=lambda *, weights: loaded.extend(weights)),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(architectures=["Qwen2ForCausalLM"])
        ),
    )
    ext._load_draft_weights = MagicMock()
    ext._maybe_refit_mtp_drafter = MagicMock()
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _: False)
    monkeypatch.setattr(vllm_backend, "_tied_embedding_aliases", lambda model: {})
    weights = [("lm_head.weight", "head"), ("model.embed_tokens.weight", "embed")]

    ext._load_weights(weights)

    assert loaded == weights


@pytest.mark.vllm
@pytest.mark.parametrize("skip_fp8_conversion", [False, True])
def test_prepare_reload_weight_iterator_drops_tied_aliases(
    monkeypatch, skip_fp8_conversion: bool
):
    from nemo_rl.models.generation.vllm import vllm_backend
    from nemo_rl.models.generation.vllm.quantization import fp8

    ext = vllm_backend.VllmInternalWorkerExtension.__new__(
        vllm_backend.VllmInternalWorkerExtension
    )
    ext.model_runner = SimpleNamespace(
        model=SimpleNamespace(),
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(architectures=["Qwen2ForCausalLM"])
        ),
    )
    monkeypatch.setattr(fp8, "is_fp8_model", lambda _: False)
    monkeypatch.setattr(
        vllm_backend,
        "_tied_embedding_aliases",
        lambda model: {"lm_head.weight": "model.embed_tokens.weight"},
    )
    weights = iter([("lm_head.weight", "head"), ("model.norm.weight", "norm")])

    kept = list(
        ext._prepare_reload_weight_iterator(
            weights, skip_fp8_conversion=skip_fp8_conversion
        )
    )

    assert kept == [("model.norm.weight", "norm")]


@pytest.mark.vllm
def test_vllm_exposes_the_tied_embedding_detector_the_refit_filter_relies_on():
    """If upstream renames it, `_tied_embedding_aliases` silently returns {} and
    tied-embedding refits regress to the 0.29 alias assertion.

    vLLM 0.35 removed the alias assertion itself (``_check_skipped_aliases``)
    but still skips aliases through the same detector, which is what the refit
    filter must match.
    """
    import inspect

    from vllm.model_executor.models.utils import (  # noqa: F401
        AutoWeightsLoader,
        _get_tied_embedding_params,
    )

    assert "_get_tied_embedding_params(" in inspect.getsource(AutoWeightsLoader)
