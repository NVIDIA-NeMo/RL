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

"""A speculative engine's max_num_seqs follows its per-engine rollout count."""

import logging
import sys
from copy import deepcopy
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from nemo_rl.models.generation.vllm import VllmGeneration, vllm_worker
from nemo_rl.models.generation.vllm.spec_decode_max_num_seqs import (
    draft_logits_cache_gib,
    logger,
    rollouts_per_engine,
    spec_decode_max_num_seqs,
)
from tests.unit.models.generation.test_vllm_generation import basic_vllm_test_config

# Qwen3.5-9B's vocabulary; the tests pair it with a 15-token DFlash drafter.
HF_CONFIG = SimpleNamespace(get_text_config=lambda: SimpleNamespace(vocab_size=248_320))


def _unreadable_text_config():
    raise AssertionError("the HF config is read only to size a warning")


# An HF config the helper must not read outside its warnings.
UNREAD_HF_CONFIG = SimpleNamespace(get_text_config=_unreadable_text_config)


def _vllm_kwargs(**overrides):
    return {
        "speculative_config": {
            "method": "dflash",
            "num_speculative_tokens": 15,
            "draft_sample_method": "probabilistic",
        },
        "hf_overrides": {},
        **overrides,
    }


@pytest.mark.parametrize(
    ("per_engine", "expected"), [(1, 8), (8, 8), (60, 64), (64, 64), (65, 72)]
)
def test_derives_max_num_seqs_on_the_cuda_graph_grid(per_engine, expected):
    assert spec_decode_max_num_seqs(
        _vllm_kwargs(), rollouts_per_engine=per_engine, hf_config=UNREAD_HF_CONFIG
    ) == {"max_num_seqs": expected}


def test_derived_value_is_logged(caplog):
    with caplog.at_level(logging.INFO, logger=logger.name):
        spec_decode_max_num_seqs(
            _vllm_kwargs(), rollouts_per_engine=60, hf_config=UNREAD_HF_CONFIG
        )
    assert "max_num_seqs=64" in caplog.text


@pytest.mark.parametrize("explicit", [{}, {"max_num_seqs": 1024}])
@pytest.mark.parametrize("speculative_config", [None, {}])
def test_engine_without_speculative_decoding_is_untouched(
    speculative_config, explicit, caplog
):
    vllm_kwargs = {"speculative_config": speculative_config, **explicit}
    with caplog.at_level(logging.INFO, logger=logger.name):
        assert (
            spec_decode_max_num_seqs(
                vllm_kwargs, rollouts_per_engine=60, hf_config=UNREAD_HF_CONFIG
            )
            == {}
        )
    assert caplog.text == ""


def test_explicit_max_num_seqs_within_twice_the_rollouts_is_kept_silently(caplog):
    with caplog.at_level(logging.WARNING, logger=logger.name):
        assert (
            spec_decode_max_num_seqs(
                _vllm_kwargs(max_num_seqs=128),
                rollouts_per_engine=60,
                hf_config=UNREAD_HF_CONFIG,
            )
            == {}
        )
    assert caplog.text == ""


def test_explicit_null_max_num_seqs_keeps_vllm_default_with_a_warning(caplog):
    # The worker merges vllm_kwargs after this helper, so the key must not repeat.
    with caplog.at_level(logging.WARNING, logger=logger.name):
        assert (
            spec_decode_max_num_seqs(
                _vllm_kwargs(max_num_seqs=None),
                rollouts_per_engine=60,
                hf_config=HF_CONFIG,
            )
            == {}
        )
    assert "7.10 GiB" in caplog.text


def test_explicit_max_num_seqs_far_above_the_rollouts_is_kept_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger=logger.name):
        assert (
            spec_decode_max_num_seqs(
                _vllm_kwargs(max_num_seqs=1024),
                rollouts_per_engine=60,
                hf_config=HF_CONFIG,
            )
            == {}
        )
    assert "max_num_seqs=1024" in caplog.text
    assert "7.10 GiB" in caplog.text


def test_warning_uses_the_fp32_head_size(caplog):
    vllm_kwargs = _vllm_kwargs(
        max_num_seqs=1024, hf_overrides={"head_dtype": "float32"}
    )
    with caplog.at_level(logging.WARNING, logger=logger.name):
        spec_decode_max_num_seqs(
            vllm_kwargs, rollouts_per_engine=60, hf_config=HF_CONFIG
        )
    assert "14.21 GiB" in caplog.text


def test_greedy_drafts_keep_no_logits_cache_and_do_not_warn(caplog):
    vllm_kwargs = _vllm_kwargs(max_num_seqs=1024)
    vllm_kwargs["speculative_config"]["draft_sample_method"] = "greedy"
    with caplog.at_level(logging.WARNING, logger=logger.name):
        assert (
            spec_decode_max_num_seqs(
                vllm_kwargs, rollouts_per_engine=60, hf_config=UNREAD_HF_CONFIG
            )
            == {}
        )
    assert caplog.text == ""


def test_unknown_concurrency_leaves_vllm_default_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger=logger.name):
        assert (
            spec_decode_max_num_seqs(
                _vllm_kwargs(), rollouts_per_engine=None, hf_config=HF_CONFIG
            )
            == {}
        )
    assert "max_num_seqs" in caplog.text
    assert "7.10 GiB" in caplog.text


def test_warning_without_a_vocab_size_omits_the_cache_size(caplog):
    hf_config = SimpleNamespace(get_text_config=lambda: SimpleNamespace())
    with caplog.at_level(logging.WARNING, logger=logger.name):
        spec_decode_max_num_seqs(
            _vllm_kwargs(), rollouts_per_engine=None, hf_config=hf_config
        )
    assert "max_num_seqs" in caplog.text
    assert "GiB of draft logits" not in caplog.text


def test_unknown_concurrency_with_explicit_value_is_silent(caplog):
    with caplog.at_level(logging.WARNING, logger=logger.name):
        assert (
            spec_decode_max_num_seqs(
                _vllm_kwargs(max_num_seqs=64),
                rollouts_per_engine=None,
                hf_config=UNREAD_HF_CONFIG,
            )
            == {}
        )
    assert caplog.text == ""


@pytest.mark.parametrize(
    ("max_num_seqs", "num_speculative_tokens", "vocab_size", "head_bytes", "gib"),
    [
        # vLLM's H100 default with a 15-token drafter on a 248,320-token vocab.
        (1024, 15, 248_320, 2, 7.1045),
        # The same cache at 64 slots.
        (64, 15, 248_320, 2, 0.4440),
        # Qwen3-8B with a 7-token drafter.
        (1024, 7, 151_936, 2, 2.0286),
    ],
)
def test_draft_logits_cache_gib(
    max_num_seqs, num_speculative_tokens, vocab_size, head_bytes, gib
):
    assert draft_logits_cache_gib(
        max_num_seqs,
        num_speculative_tokens=num_speculative_tokens,
        vocab_size=vocab_size,
        head_dtype_bytes=head_bytes,
    ) == pytest.approx(gib, abs=1e-4)


@pytest.mark.parametrize(
    ("rollouts_per_generate_call", "num_engines", "async_engine", "expected"),
    [
        (512, 16, False, 32),
        (960, 16, False, 60),
        # Uneven shards: the largest one sets the count.
        (10, 4, False, 3),
        # The async engine takes requests as they arrive.
        (512, 16, True, None),
        # Entrypoints that do not report a per-call count.
        (None, 16, False, None),
    ],
)
def test_rollouts_per_engine(
    rollouts_per_generate_call, num_engines, async_engine, expected
):
    assert (
        rollouts_per_engine(
            rollouts_per_generate_call,
            num_engines=num_engines,
            async_engine=async_engine,
        )
        == expected
    )


class _StopAtWorkerGroup(Exception):
    pass


def _worker_config(config):
    """Build VllmGeneration on 32 GPUs up to its worker group; return its workers' config."""
    cluster = MagicMock()
    cluster.world_size.return_value = 32
    cluster.num_gpus_per_node = 8
    with (
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerBuilder"
        ) as worker_builder,
        patch(
            "nemo_rl.models.generation.vllm.vllm_generation.RayWorkerGroup",
            side_effect=_StopAtWorkerGroup,
        ),
        patch.object(VllmGeneration, "_get_tied_worker_bundle_indices"),
        pytest.raises(_StopAtWorkerGroup),
    ):
        VllmGeneration(cluster, config, defer_model_load=True)
    return worker_builder.call_args.args[1]


@pytest.mark.parametrize(
    ("tensor_parallel_size", "async_engine", "expected"),
    [(1, False, 30), (2, False, 60), (1, True, None)],
)
def test_vllm_generation_gives_workers_their_rollouts_per_engine(
    tensor_parallel_size, async_engine, expected
):
    config = deepcopy(basic_vllm_test_config)
    config["vllm_cfg"].update(
        tensor_parallel_size=tensor_parallel_size, async_engine=async_engine
    )
    config["_rollouts_per_generate_call"] = 960
    assert _worker_config(config).get("_rollouts_per_engine") == expected


def test_async_vllm_generation_from_a_reused_config_gets_no_rollout_count():
    config = deepcopy(basic_vllm_test_config)
    config["_rollouts_per_generate_call"] = 960
    _worker_config(config)
    config["vllm_cfg"]["async_engine"] = True
    assert "_rollouts_per_engine" not in _worker_config(config)


@pytest.mark.parametrize(
    ("explicit", "expected"),
    [({}, 32), ({"max_num_seqs": None}, None), ({"max_num_seqs": 128}, 128)],
)
def test_load_model_passes_max_num_seqs_to_the_engine(monkeypatch, explicit, expected):
    cfg = deepcopy(basic_vllm_test_config)
    # Set, so the worker does not probe the CUDA capability.
    cfg["vllm_cfg"]["enable_prefix_caching"] = True
    cfg["vllm_kwargs"] = _vllm_kwargs(**explicit)
    cfg["_rollouts_per_engine"] = 30
    vllm = ModuleType("vllm")
    vllm.SamplingParams = object
    vllm_logger = ModuleType("vllm.logger")
    vllm_logger.init_logger = logging.getLogger
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.logger", vllm_logger)
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained", lambda *args, **kwargs: HF_CONFIG
    )
    monkeypatch.setattr(
        vllm_worker, "log_gpu_memory_diagnostics", lambda **kwargs: None
    )
    monkeypatch.setattr(
        vllm_worker, "get_nsight_config_if_pattern_matches", lambda pattern: []
    )
    # _load_model sets these for the whole process; restore them afterwards.
    monkeypatch.setenv("VLLM_USE_V1", "1")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    engines = []
    worker = SimpleNamespace(
        cfg=cfg,
        model_name="test-model",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        expert_parallel_size=1,
        enable_expert_parallel=False,
        gpu_memory_utilization=0.7,
        precision="bfloat16",
        _create_engine=engines.append,
    )

    vllm_worker.BaseVllmGenerationWorker._load_model(worker, bundle_indices=[], seed=42)

    assert engines[0]["max_num_seqs"] == expected
