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

import importlib.util
import pathlib
import sys
import types
from unittest.mock import MagicMock


def _load_tool_module(fake_wandb):
    tool_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "tools"
        / "wandb_to_perf_numbers.py"
    )
    prev = sys.modules.get("wandb")
    sys.modules["wandb"] = fake_wandb
    try:
        spec = importlib.util.spec_from_file_location("wandb_to_perf_numbers", tool_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        if prev is None:
            sys.modules.pop("wandb", None)
        else:
            sys.modules["wandb"] = prev


def test_main_uses_unsampled_scan_history_for_exact_step_and_window(monkeypatch, capsys):
    """Regression test for NVIDIA-NeMo/RL#5483."""
    full_rows = []
    for step in range(1001):
        row = {
            "_step": step * 2,
            "nemo_rl/step": step,
            "performance/tokens_per_sec_per_gpu": 100.0 if step == 5 else 0.0,
        }
        # Sparsely logged optional metric (only logged on step 5)
        if step == 5:
            row["timing/train/checkpointing"] = 12.0
        full_rows.append(row)

    scan_calls = []

    class FakeRun:
        def history(self, *args, **kwargs):
            raise AssertionError("run.history() must not be called; use run.scan_history()")

        def scan_history(self, *args, **kwargs):
            scan_calls.append((args, kwargs))
            return iter(full_rows)

    fake_api = MagicMock()
    fake_api.run.return_value = FakeRun()
    fake_wandb = types.SimpleNamespace(Api=lambda: fake_api)

    mod = _load_tool_module(fake_wandb)
    monkeypatch.setenv("WANDB_API_KEY", "dummy-key")

    # Case 1: --at-step 5 --average-steps 5 (step 5 would be dropped by sampled history)
    monkeypatch.setattr(
        sys,
        "argv",
        ["wandb_to_perf_numbers.py", "--uid", "test-uid", "--at-step", "5", "--average-steps", "5"],
    )
    mod.main()
    out1 = capsys.readouterr().out
    assert "20.0" in out1
    assert "100.0" in out1
    assert "12.0" in out1

    # Case 2: --at-step 6 --average-steps 5 (steps 4..8 average to 20.0, not 0.0)
    monkeypatch.setattr(
        sys,
        "argv",
        ["wandb_to_perf_numbers.py", "--uid", "test-uid", "--at-step", "6", "--average-steps", "5"],
    )
    mod.main()
    out2 = capsys.readouterr().out
    assert "20.0" in out2

    # Verify scan_history() was called without a restrictive keys list
    assert len(scan_calls) == 2
    for args, kwargs in scan_calls:
        assert args == ()
        assert "keys" not in kwargs or kwargs["keys"] is None
