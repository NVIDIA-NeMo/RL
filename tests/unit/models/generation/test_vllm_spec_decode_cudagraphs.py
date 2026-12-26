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

"""Speculative engines report the CUDA-graph mode their target and drafter run in."""

import logging
from enum import Enum
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest

from nemo_rl.models.generation.vllm.spec_decode_cudagraphs import (
    log_spec_decode_cudagraph_modes,
    logger,
    report_cudagraph_modes,
    speculative_decoding_configured,
)
from nemo_rl.models.generation.vllm.vllm_worker import VllmGenerationWorkerImpl
from nemo_rl.models.generation.vllm.vllm_worker_async import (
    VllmAsyncGenerationWorkerImpl,
)


class FakeCUDAGraphMode(Enum):
    """The members of vLLM's CUDAGraphMode these tests use."""

    NONE = 0
    PIECEWISE = 1
    FULL_DECODE_ONLY = 2
    FULL_AND_PIECEWISE = 3


def _manager(mode):
    return SimpleNamespace(cudagraph_mode=mode)


def _eager_vllm_config():
    return SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=FakeCUDAGraphMode.NONE)
    )


DFLASH_KWARGS = {
    "speculative_config": {"method": "dflash", "num_speculative_tokens": 15}
}


def test_reports_target_and_dflash_query_graph_modes():
    runner = SimpleNamespace(
        cudagraph_manager=_manager(FakeCUDAGraphMode.FULL_AND_PIECEWISE),
        speculator=SimpleNamespace(
            model=object(),
            query_cudagraph_manager=_manager(FakeCUDAGraphMode.FULL_DECODE_ONLY),
        ),
    )
    assert report_cudagraph_modes(runner) == {
        "target": "FULL_AND_PIECEWISE",
        "speculator.query_cudagraph_manager": "FULL_DECODE_ONLY",
    }


def test_reports_every_autoregressive_drafter_graph_manager():
    runner = SimpleNamespace(
        cudagraph_manager=_manager(FakeCUDAGraphMode.FULL_AND_PIECEWISE),
        speculator=SimpleNamespace(
            prefill_cudagraph_manager=_manager(FakeCUDAGraphMode.PIECEWISE),
            decode_cudagraph_manager=_manager(FakeCUDAGraphMode.FULL_DECODE_ONLY),
            unset_cudagraph_manager=None,
        ),
    )
    assert report_cudagraph_modes(runner) == {
        "target": "FULL_AND_PIECEWISE",
        "speculator.decode_cudagraph_manager": "FULL_DECODE_ONLY",
        "speculator.prefill_cudagraph_manager": "PIECEWISE",
    }


def test_reports_the_legacy_runner_drafter():
    runner = SimpleNamespace(
        cudagraph_manager=_manager(FakeCUDAGraphMode.NONE),
        drafter=SimpleNamespace(cudagraph_manager=_manager(FakeCUDAGraphMode.NONE)),
    )
    assert report_cudagraph_modes(runner) == {
        "target": "NONE",
        "drafter.cudagraph_manager": "NONE",
    }


def test_target_mode_falls_back_to_the_compilation_config():
    runner = SimpleNamespace(
        cudagraph_manager=None, vllm_config=_eager_vllm_config(), speculator=None
    )
    assert report_cudagraph_modes(runner) == {"target": "NONE"}


@pytest.mark.parametrize(
    ("vllm_kwargs", "expected"),
    [
        (None, False),
        ({}, False),
        ({"speculative_config": None}, False),
        ({"speculative_config": {}}, False),
        (
            {"speculative_config": {"method": "dflash", "num_speculative_tokens": 0}},
            False,
        ),
        (DFLASH_KWARGS, True),
    ],
)
def test_speculative_decoding_configured(vllm_kwargs, expected):
    assert speculative_decoding_configured(vllm_kwargs) is expected


def test_graph_modes_are_logged_once_when_ranks_agree(caplog):
    modes = {
        "target": "FULL_AND_PIECEWISE",
        "speculator.query_cudagraph_manager": "NONE",
    }
    with caplog.at_level(logging.INFO, logger=logger.name):
        log_spec_decode_cudagraph_modes([modes, dict(modes)])
    assert caplog.text.count("target=FULL_AND_PIECEWISE") == 1
    assert "speculator.query_cudagraph_manager=NONE" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_eager_target_warns(caplog):
    with caplog.at_level(logging.INFO, logger=logger.name):
        log_spec_decode_cudagraph_modes([{"target": "NONE"}, None])
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "policy.generation.vllm_cfg.enforce_eager" in warnings[0].getMessage()


def _sync_worker(cfg, modes):
    worker = VllmGenerationWorkerImpl.__new__(VllmGenerationWorkerImpl)
    worker.cfg = cfg
    worker._sparse_refit_receiver = None
    worker._mtp_load_from_disk = False
    worker._mtp_speculative_enabled = False
    worker._mtp_weights_from_refit = False
    worker.report_device_id = MagicMock(return_value=["0"])
    worker.llm = MagicMock()
    worker.llm.collective_rpc = MagicMock(
        side_effect=lambda method, args: (
            modes if method == "report_cudagraph_modes" else None
        )
    )
    return worker


def test_sync_post_init_reports_graph_modes_of_a_speculative_engine(caplog):
    worker = _sync_worker(
        {"vllm_cfg": {"enforce_eager": True}, "vllm_kwargs": DFLASH_KWARGS},
        [{"target": "NONE"}],
    )
    with caplog.at_level(logging.WARNING, logger=logger.name):
        worker.post_init()
    assert worker.llm.collective_rpc.call_args_list == [
        call("bind_numa", args=()),
        call("report_cudagraph_modes", args=()),
    ]
    assert "enforce_eager" in caplog.text


def test_sync_post_init_skips_the_report_without_speculative_decoding():
    worker = _sync_worker(
        {"vllm_cfg": {"enforce_eager": True}, "vllm_kwargs": {}}, [{"target": "NONE"}]
    )
    worker.post_init()
    assert worker.llm.collective_rpc.call_args_list == [call("bind_numa", args=())]


@pytest.mark.asyncio
async def test_async_post_init_reports_graph_modes_of_a_speculative_engine(caplog):
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "vllm_cfg": {"enforce_eager": False, "expose_http_server": False},
        "vllm_kwargs": DFLASH_KWARGS,
    }
    worker._sparse_refit_receiver = None
    worker._mtp_load_from_disk = False
    worker._mtp_speculative_enabled = False
    worker._mtp_weights_from_refit = False
    worker.report_device_id_async = AsyncMock(return_value=["0"])
    worker.llm = MagicMock()
    worker.llm.collective_rpc = AsyncMock(
        side_effect=lambda method, args: (
            [{"target": "FULL_AND_PIECEWISE"}]
            if method == "report_cudagraph_modes"
            else None
        )
    )
    with caplog.at_level(logging.INFO, logger=logger.name):
        await worker.post_init_async()
    assert worker.llm.collective_rpc.await_args_list == [
        call("bind_numa", args=()),
        call("report_cudagraph_modes", args=()),
    ]
    assert "target=FULL_AND_PIECEWISE" in caplog.text


@pytest.mark.asyncio
async def test_async_post_init_skips_the_report_without_speculative_decoding():
    worker = VllmAsyncGenerationWorkerImpl.__new__(VllmAsyncGenerationWorkerImpl)
    worker.cfg = {
        "vllm_cfg": {"enforce_eager": True, "expose_http_server": False},
        "vllm_kwargs": {},
    }
    worker._sparse_refit_receiver = None
    worker._mtp_load_from_disk = False
    worker._mtp_speculative_enabled = False
    worker._mtp_weights_from_refit = False
    worker.report_device_id_async = AsyncMock(return_value=["0"])
    worker.llm = MagicMock()
    worker.llm.collective_rpc = AsyncMock(return_value=[{"target": "NONE"}])
    await worker.post_init_async()
    assert worker.llm.collective_rpc.await_args_list == [call("bind_numa", args=())]


@pytest.mark.vllm
def test_vllm_eager_mode_is_reported_as_none():
    from vllm.config import CUDAGraphMode

    runner = SimpleNamespace(
        cudagraph_manager=None,
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.NONE)
        ),
    )
    assert report_cudagraph_modes(runner) == {"target": "NONE"}


@pytest.mark.vllm
def test_worker_extension_rpc_reports_its_model_runner_graph_modes():
    from nemo_rl.models.generation.vllm.vllm_backend import (
        VllmInternalWorkerExtension,
    )

    ext = VllmInternalWorkerExtension.__new__(VllmInternalWorkerExtension)
    ext.model_runner = SimpleNamespace(
        cudagraph_manager=_manager(FakeCUDAGraphMode.FULL_AND_PIECEWISE),
        speculator=SimpleNamespace(
            query_cudagraph_manager=_manager(FakeCUDAGraphMode.FULL_DECODE_ONLY)
        ),
    )
    assert ext.report_cudagraph_modes() == {
        "target": "FULL_AND_PIECEWISE",
        "speculator.query_cudagraph_manager": "FULL_DECODE_ONLY",
    }
