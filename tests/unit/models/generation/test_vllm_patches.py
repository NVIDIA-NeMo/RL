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

"""Tests for the vLLM helpers that stay in nemo_rl/models/generation/vllm/patches.py.

NeMo RL's changes to vLLM live in its vLLM plugin and are tested in
tests/unit/nemo_rl_vllm_plugin/. This module covers the rest: the
``VLLM_RAY_EXTRA_ENV_VARS_TO_COPY`` merge is what carries
``RAY_ENABLE_UV_RUN_RUNTIME_ENV`` and every user ``extra_env_vars`` to the Ray
workers. It must add to what the caller set, not replace it, and it is plain
string handling, so it is cheap to pin.
"""

import gc
import os
import sys
import types
import weakref
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nemo_rl.models.generation.score_centering import (
    extract_output_score_centering_samples,
    extract_score_centering_slice,
)
from nemo_rl.models.generation.vllm import patches
from nemo_rl.models.generation.vllm.packed_logprobs import PackedSelectedLogprobs
from nemo_rl.models.generation.vllm.utils import extract_generation_logprobs


def test_vllm_worker_forwards_extra_env_vars_to_vllm_patches(monkeypatch):
    from nemo_rl.models.generation.vllm import vllm_worker

    patch_calls = []
    monkeypatch.setattr(
        vllm_worker,
        "_apply_vllm_patches",
        lambda *, extra_env_vars: patch_calls.append(extra_env_vars),
    )

    vllm_worker.BaseVllmGenerationWorker(
        {
            "model_name": "model",
            "vllm_kwargs": {},
            "vllm_cfg": {
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "expert_parallel_size": 1,
                "gpu_memory_utilization": 0.6,
                "precision": "bfloat16",
                "env_vars": {"USER_VAR": "value"},
            },
        },
        extra_env_vars=["EXPLICIT_VAR"],
    )

    assert patch_calls == [["EXPLICIT_VAR"]]


@pytest.mark.parametrize(
    "existing,extra,expected",
    [
        (None, None, "RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        ("", ["MY_VAR"], "MY_VAR,RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        # A value the caller already set must survive, not be clobbered.
        ("PRESET", ["MY_VAR"], "MY_VAR,PRESET,RAY_ENABLE_UV_RUN_RUNTIME_ENV"),
        # Duplicates collapse and surrounding whitespace is stripped.
        (
            " PRESET , MY_VAR ",
            ["MY_VAR"],
            "MY_VAR,PRESET,RAY_ENABLE_UV_RUN_RUNTIME_ENV",
        ),
    ],
)
def test_ray_extra_env_vars_merge_is_additive(monkeypatch, existing, extra, expected):
    """vLLM 0.25 replaced the ADDITIONAL_ENV_VARS source patch with this hook.

    It must add to whatever the caller already set rather than overwrite it --
    otherwise user ``extra_env_vars`` silently stop reaching the Ray workers.
    """
    if existing is None:
        monkeypatch.delenv("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", raising=False)
    else:
        monkeypatch.setenv("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", existing)

    patches._forward_env_vars_to_ray_workers(extra)

    assert os.environ["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] == expected


@dataclass
class _PackedLogprob:
    logprob: float
    rank: int
    decoded_token: str | None


def _installed_vllm(monkeypatch: pytest.MonkeyPatch, version: str = "0.33.0") -> None:
    monkeypatch.setattr(
        "nemo_rl.models.generation.vllm.patches.importlib.metadata.version",
        lambda name: version,
    )


@pytest.mark.parametrize(
    "eligible",
    ["yes", "topk", "uncaptured", "not_flat", "all_vocab", "prompt", "stream"],
)
def test_hook_only_changes_eligible_requests(
    monkeypatch: pytest.MonkeyPatch, eligible: str
) -> None:
    class FlatLogprobs(list):
        pass

    logprob_module = types.ModuleType("vllm.logprobs")
    logprob_module.FlatLogprobs = FlatLogprobs
    logprob_module.Logprob = _PackedLogprob
    params = types.ModuleType("vllm.sampling_params")
    params.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final")
    monkeypatch.setitem(sys.modules, "vllm.logprobs", logprob_module)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", params)
    _installed_vllm(monkeypatch)

    class Processor:
        def __init__(self) -> None:
            self.logprobs = [] if eligible == "not_flat" else FlatLogprobs()
            self.num_logprobs = {"topk": 1, "all_vocab": -1}.get(eligible, 0)
            self.num_prompt_logprobs = 1 if eligible == "prompt" else None
            self.cumulative_logprob = 0.0

        def _update_sample_logprobs(self, lists: object) -> None:
            raise AssertionError("Original updater must remain unused in this test")

    lp = Processor()
    original_update = lp._update_sample_logprobs
    state = SimpleNamespace(
        logprobs_processor=lp, output_kind="stream" if eligible == "stream" else "final"
    )
    marker = object()
    processor = SimpleNamespace(
        request_states={"call": state}, add_request=lambda request: marker
    )
    original_add = processor.add_request
    hook = patches.PackedCaptureLogprobs(
        processor,
        lambda: eligible != "uncaptured",
        history_factory=PackedSelectedLogprobs,
    )
    assert processor.add_request(SimpleNamespace(request_id="call")) is marker
    enabled = eligible in ("yes", "topk")
    assert isinstance(lp.logprobs, PackedSelectedLogprobs) is enabled
    assert (lp._update_sample_logprobs != original_update) is enabled
    if enabled:
        # Padded to the step's widest top-k; the sampled token is also the top-1.
        lp._update_sample_logprobs(
            (
                np.array([[7, 7, 4]]),
                np.array([[-0.125, -0.125, -2.0]]),
                np.array([2]),
                None,
            )
        )
        assert lp.logprobs.width == lp.num_logprobs + 1
        assert lp.logprobs.selected_values([7], start=0, stop=1, floor=-1000.0) == [
            -0.125
        ]
        assert lp.cumulative_logprob == -0.125
        # Native vLLM keeps the sampled token's key and the top-k entry's rank.
        rank = 1 if eligible == "topk" else 2
        assert list(lp.logprobs) == [{7: _PackedLogprob(-0.125, rank, None)}]
    hook.close()
    assert processor.add_request is original_add
    reference = weakref.ref(lp)
    del state, lp, original_update
    processor.request_states.clear()
    gc.collect()
    assert reference() is None


@pytest.mark.vllm
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
# A width of 3 is a step shared with a top-2 request: vLLM pads every row to it.
@pytest.mark.parametrize("width", [1, 3])
def test_packed_capture_matches_installed_vllm_selected_logprobs(
    dtype: object, width: int
) -> None:
    from vllm.logprobs import FlatLogprobs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.logprobs import LogprobsProcessor

    def new_processor() -> LogprobsProcessor:
        return LogprobsProcessor(
            tokenizer=None,
            logprobs=FlatLogprobs(),
            prompt_logprobs=None,
            cumulative_logprob=0.0,
            num_logprobs=0,
            num_prompt_logprobs=None,
        )

    native = new_processor()
    packed = new_processor()
    processor = SimpleNamespace(
        request_states={
            "call": SimpleNamespace(
                logprobs_processor=packed, output_kind=RequestOutputKind.FINAL_ONLY
            )
        },
        add_request=lambda request: None,
    )
    hook = patches.PackedCaptureLogprobs(
        processor, lambda: True, history_factory=PackedSelectedLogprobs
    )
    try:
        processor.add_request(SimpleNamespace(request_id="call"))
        assert isinstance(packed.logprobs, PackedSelectedLogprobs)
        for count in (1, 16, 0, 257):
            arrays = (
                np.arange(count * width, dtype=np.int64).reshape(count, width),
                np.linspace(-100.0, -0.001, count * width, dtype=dtype).reshape(
                    count, width
                ),
                np.arange(count, dtype=np.int64) + 1,
                None,
            )
            native._update_sample_logprobs(arrays)
            packed._update_sample_logprobs(arrays)
            assert packed.cumulative_logprob == native.cumulative_logprob
            assert list(packed.logprobs) == list(native.logprobs)
    finally:
        hook.close()


@pytest.mark.vllm
# A padding of 2 is a step shared with a request asking for 2 more candidates.
@pytest.mark.parametrize("padding", [0, 2])
def test_packed_topk_capture_matches_installed_vllm(padding: int) -> None:
    from vllm.logprobs import FlatLogprobs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.logprobs import LogprobsProcessor

    top_k = 3

    def new_processor() -> LogprobsProcessor:
        return LogprobsProcessor(
            tokenizer=None,
            logprobs=FlatLogprobs(),
            prompt_logprobs=None,
            cumulative_logprob=0.0,
            num_logprobs=top_k,
            num_prompt_logprobs=None,
        )

    native = new_processor()
    packed = new_processor()
    processor = SimpleNamespace(
        request_states={
            "call": SimpleNamespace(
                logprobs_processor=packed, output_kind=RequestOutputKind.FINAL_ONLY
            )
        },
        add_request=lambda request: None,
    )
    hook = patches.PackedCaptureLogprobs(
        processor, lambda: True, history_factory=PackedSelectedLogprobs
    )
    rng = np.random.default_rng(0)
    width = top_k + 1 + padding
    tokens: list[int] = []
    try:
        processor.add_request(SimpleNamespace(request_id="call"))
        for count in (1, 5, 0, 9):
            # Distinct candidates by falling logprob. Every other sampled token
            # is the top-1 candidate, which vLLM then reports twice.
            head_ids = np.array(
                [rng.choice(1000, size=width - 1, replace=False) for _ in range(count)],
                dtype=np.int64,
            ).reshape(count, width - 1)
            head_values = -np.sort(rng.uniform(1.5, 6.0, (count, width - 1)), axis=1)
            in_head = np.arange(count) % 2 == 0
            sampled_ids = np.where(in_head, head_ids[:, 0], 5000 + np.arange(count))
            sampled_values = np.where(in_head, head_values[:, 0], -7.0)
            arrays = (
                np.column_stack([sampled_ids, head_ids]),
                np.column_stack([sampled_values, head_values]).astype(np.float32),
                np.where(in_head, 1, top_k + 4),
                None,
            )
            native._update_sample_logprobs(arrays)
            packed._update_sample_logprobs(arrays)
            tokens.extend(int(token_id) for token_id in sampled_ids)
            assert packed.cumulative_logprob == native.cumulative_logprob
            assert list(packed.logprobs) == list(native.logprobs)
        assert extract_generation_logprobs(
            tokens, packed.logprobs, start=0
        ) == extract_generation_logprobs(tokens, native.logprobs, start=0)
        samples = {
            name: extract_output_score_centering_samples(
                SimpleNamespace(index=0, token_ids=tokens, logprobs=logprobs),
                num_candidates=top_k,
            )
            for name, logprobs in (
                ("native", native.logprobs),
                ("packed", packed.logprobs),
            )
        }
        assert torch.equal(samples["packed"][0], samples["native"][0])
        assert torch.equal(samples["packed"][1], samples["native"][1])
        # A prefix cut stages the candidates of the tokens after the last cut.
        cut = 6
        native_tail = extract_score_centering_slice(
            tokens[cut:], native.logprobs, start=cut, num_candidates=top_k
        )
        packed_tail = extract_score_centering_slice(
            tokens[cut:], packed.logprobs, start=cut, num_candidates=top_k
        )
        assert torch.equal(packed_tail[0], native_tail[0])
        assert torch.equal(packed_tail[1], native_tail[1])
        assert torch.equal(packed_tail[0], samples["packed"][0][cut:])
    finally:
        hook.close()


def test_packed_capture_close_preserves_later_installer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = types.ModuleType("vllm.logprobs")
    module.FlatLogprobs = list
    module.Logprob = _PackedLogprob
    params = types.ModuleType("vllm.sampling_params")
    params.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final")
    monkeypatch.setitem(sys.modules, "vllm.logprobs", module)
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", params)
    _installed_vllm(monkeypatch)
    processor = SimpleNamespace(add_request=lambda request: None)
    hook = patches.PackedCaptureLogprobs(
        processor, lambda: False, history_factory=PackedSelectedLogprobs
    )
    later = lambda request: None
    processor.add_request = later
    hook.close()
    hook.close()
    assert processor.add_request is later


@pytest.mark.parametrize("version", ["0.32.1", "0.34.0"])
def test_packed_capture_refuses_an_unchecked_vllm(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    _installed_vllm(monkeypatch, version)
    original_add = lambda request: None
    processor = SimpleNamespace(add_request=original_add)
    with pytest.raises(RuntimeError, match=f"vLLM {version} is installed"):
        patches.PackedCaptureLogprobs(
            processor, lambda: True, history_factory=PackedSelectedLogprobs
        )
    assert processor.add_request is original_add
