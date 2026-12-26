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

"""CUDA allocator samples shared by the policy workers (``NRL_LOG_LEVEL=DEBUG``)."""

import logging
from unittest.mock import Mock

import pytest
import torch

from nemo_rl.models.policy.workers.base_policy_worker import AbstractPolicyWorker

LOGGER = "nemo_rl.models.policy.workers.base_policy_worker"
GIB = 1024**3


@pytest.fixture
def cuda(monkeypatch):
    """Stand in for one GPU's allocator counters so the sample runs on CPU."""
    fake = {
        "is_available": Mock(return_value=True),
        "current_device": Mock(return_value=0),
        "mem_get_info": Mock(return_value=(3 * GIB, 8 * GIB)),
        "memory_allocated": Mock(return_value=1 * GIB),
        "max_memory_allocated": Mock(return_value=2 * GIB),
        "memory_reserved": Mock(return_value=3 * GIB),
        "max_memory_reserved": Mock(return_value=4 * GIB),
        "memory_stats": Mock(return_value={"num_alloc_retries": 2, "num_ooms": 1}),
        "reset_peak_memory_stats": Mock(),
    }
    for name, mock in fake.items():
        monkeypatch.setattr(torch.cuda, name, mock)
    return fake


def _sample(caplog, rank, tag):
    worker = object.__new__(AbstractPolicyWorker)
    worker.rank = rank
    worker._log_gpu_mem(tag)
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


def test_sample_reports_interval_peaks_and_allocator_failures(cuda, caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    calls = Mock()
    for name, mock in cuda.items():
        calls.attach_mock(mock, name)

    lines = _sample(caplog, rank=3, tag="chunk_enter")

    assert lines == [
        "[gpumem] tag=chunk_enter rank=3 alloc=1.00 max_alloc=2.00 reserved=3.00 "
        "max_reserved=4.00 driver_used=5.00 total=8.00 retries=2 ooms=1"
    ]
    # Peaks restart after they are read, so the next line covers only the next interval.
    cuda["reset_peak_memory_stats"].assert_called_once_with(0)
    assert calls.mock_calls[-1] == ("reset_peak_memory_stats", (0,), {})


def test_sample_reads_nothing_below_debug(cuda, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)

    assert _sample(caplog, rank=0, tag="chunk_enter") == []
    for mock in cuda.values():
        mock.assert_not_called()
