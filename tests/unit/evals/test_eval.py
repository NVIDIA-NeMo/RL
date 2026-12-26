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


import asyncio
import itertools
import random
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from nemo_rl.config import EntryPoint
from nemo_rl.config.validation.incompatible_checks import check_incompatible_config
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.evals.eval import (
    EvalConfig,
    MasterConfig,
    _run_env_eval_impl,
    eval_cons_k,
    eval_pass_k,
    run_env_eval,
)


def test_eval_requires_generation_backend():
    config = MasterConfig.model_construct(generation={})
    with pytest.raises(ValueError, match=r"^generation\.backend is required"):
        check_incompatible_config(config, entrypoint=EntryPoint.EVAL)


def test_eval_pass_k_basic():
    """Test basic pass@k evaluation."""
    # Test case: 3 samples, 2 correct, k=1
    rewards = torch.tensor([1.0, 0.0, 1.0])
    num_tests_per_prompt = 3
    score = eval_pass_k(rewards, num_tests_per_prompt=num_tests_per_prompt, k=1)
    group_size = len(rewards) / num_tests_per_prompt
    average_score = score / group_size
    expected = 2 / 3
    assert isinstance(average_score, float)
    assert average_score == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize(
    ("generation_config", "expected_use_async"),
    [
        ({"backend": "sglang"}, False),
        ({"backend": "sglang", "use_async_rollouts": False}, False),
        ({"backend": "sglang", "use_async_rollouts": True}, True),
        ({"backend": "vllm", "vllm_cfg": {"async_engine": False}}, False),
        ({"backend": "vllm", "vllm_cfg": {"async_engine": True}}, True),
    ],
)
def test_run_env_eval_selects_backend_specific_async_path(
    monkeypatch, generation_config, expected_use_async
):
    captured = {}

    async def fake_run_env_eval_impl(
        vllm_generation, dataloader, env, master_config, use_async=False
    ):
        captured["use_async"] = use_async

    monkeypatch.setattr("nemo_rl.evals.eval._run_env_eval_impl", fake_run_env_eval_impl)

    run_env_eval(
        vllm_generation=object(),
        dataloader=object(),
        env=object(),
        master_config=SimpleNamespace(generation=generation_config),
    )

    assert captured["use_async"] is expected_use_async


def test_eval_pass_k_all_correct():
    """Test pass@k when all samples are correct."""
    rewards = torch.tensor([1.0, 1.0, 1.0])
    num_tests_per_prompt = 3
    score = eval_pass_k(rewards, num_tests_per_prompt=num_tests_per_prompt, k=1)
    group_size = len(rewards) / num_tests_per_prompt
    average_score = score / group_size
    expected = 1.0
    assert isinstance(average_score, float)
    assert average_score == pytest.approx(expected, rel=1e-6)


def test_eval_pass_k_none_correct():
    """Test pass@k when no samples are correct."""
    rewards = torch.tensor([0.0, 0.0, 0.0])
    num_tests_per_prompt = 3
    score = eval_pass_k(rewards, num_tests_per_prompt=num_tests_per_prompt, k=1)
    average_score = score / (len(rewards) / num_tests_per_prompt)
    expected = 0.0
    assert isinstance(average_score, float)
    assert average_score == pytest.approx(expected, rel=1e-6)


def test_eval_pass_k_multiple_groups():
    """Test pass@k with multiple groups."""
    # Two groups: [1,0,1] and [0,1,0]
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    num_tests_per_prompt = 3
    score = eval_pass_k(rewards, num_tests_per_prompt=num_tests_per_prompt, k=1)
    average_score = score / (len(rewards) / num_tests_per_prompt)
    expected = 0.5
    assert isinstance(average_score, float)
    assert average_score == pytest.approx(expected, rel=1e-6)


def test_eval_cons_k_basic():
    """Test basic cons@k evaluation."""
    rewards = torch.tensor([1.0, 0.0, 1.0])
    extracted_answers = ["A", "B", "A"]
    num_tests_per_prompt = 3
    group_size = len(rewards) / num_tests_per_prompt
    score = eval_cons_k(
        rewards,
        num_tests_per_prompt=num_tests_per_prompt,
        k=1,
        extracted_answers=extracted_answers,
    )
    average_score = score / group_size
    expected = 2 / 3
    assert isinstance(average_score, float)
    assert average_score == pytest.approx(expected, rel=1e-6)


def test_eval_cons_k_multiple_groups():
    """Test cons@k with multiple groups."""
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    num_tests_per_prompt = 5
    extracted_answers = [
        "Correct",
        "Wrong1",
        "Correct",
        "Wrong2",
        "Correct",
        "Wrong3",
        "Correct",
        "Wrong4",
        "Correct",
        "Wrong4",
    ]
    group_size = len(rewards) / num_tests_per_prompt
    score = eval_cons_k(
        rewards,
        num_tests_per_prompt=num_tests_per_prompt,
        k=3,
        extracted_answers=extracted_answers,
    )
    average_score = score / group_size

    """
    Group 1 [Correct, Wrong1, Correct, Wrong2, Correct]: of the C(5, 3) = 10 subsets,
    7 hold Correct at least twice and 3 are a three-way tie worth 1/3 each, so 8/10.
    Group 2 [Wrong3, Correct, Wrong4, Correct, Wrong4]: 3 subsets hold Correct twice,
    4 are a three-way tie worth 1/3 each and 3 hold Wrong4 twice, so 13/30.
    The mean over the 2 groups is (8/10 + 13/30) / 2 = 37/60.
    """
    expected = 37 / 60
    assert isinstance(average_score, float)
    assert average_score == pytest.approx(expected, rel=1e-6)


def test_eval_cons_k_tie_does_not_depend_on_order():
    """A tie gives each tied answer equal credit, whichever came first."""
    first = eval_cons_k(torch.tensor([0.0, 1.0]), 2, 2, ["Wrong", "Correct"])
    second = eval_cons_k(torch.tensor([1.0, 0.0]), 2, 2, ["Correct", "Wrong"])
    assert first == pytest.approx(0.5)
    assert second == pytest.approx(0.5)


def test_eval_cons_k_failed_extractions_do_not_vote():
    """None answers abstain; a subset with no valid answer scores 0, as in pass@k."""
    rewards = torch.tensor([0.0, 0.0, 1.0])
    assert eval_cons_k(rewards, 3, 3, [None, None, "Correct"]) == pytest.approx(1.0)
    assert eval_cons_k(rewards, 3, 1, [None, None, "Correct"]) == pytest.approx(1 / 3)


def test_eval_cons_k_matches_enumerating_every_subset():
    """The count-based score equals the mean over all C(n, k) subsets."""

    def enumerated(answers, correct, k):
        total = 0.0
        subsets = list(itertools.combinations(range(len(answers)), k))
        for subset in subsets:
            votes = Counter(answers[i] for i in subset if answers[i] is not None)
            if votes:
                top = max(votes.values())
                tied = [answer for answer, count in votes.items() if count == top]
                total += sum(answer in correct for answer in tied) / len(tied)
        return total / len(subsets)

    rng = random.Random(0)
    for n in range(1, 8):
        for k in range(1, n + 1):
            for _ in range(20):
                answers = [rng.choice(["A", "B", "C", None]) for _ in range(n)]
                correct = {a for a in ("A", "B", "C") if rng.random() < 0.5}
                rewards = torch.tensor([float(a in correct) for a in answers])
                score = eval_cons_k(rewards, n, k, answers)
                assert score == pytest.approx(
                    enumerated(answers, correct, k), abs=1e-12
                )


def test_run_env_eval_impl_builds_vllm_multi_modal_prompts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The eval prompt loop must forward per-row ``multi_modal_data`` to vLLM.

    Row 0 is a VLM row: ``vlm_hf_data_processor`` leaves ``content`` as a list of
    typed parts, so anything that unconditionally joins it raises ``TypeError``.
    Row 1 is text-only and must fall back to the joined message_log text.
    Rows 2 and 3 cover placeholder-style and truncated VLM prompts.
    """
    image = "test-image"
    truncated_content = [{"type": "image", "image": image}]
    batch = BatchedDataDict(
        {
            "message_log": [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": "describe the image"},
                        ],
                    }
                ],
                [{"role": "user", "content": "plain"}],
                [
                    {"role": "system", "content": "describe", "token_ids": [7, 8]},
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": image}],
                        "token_ids": torch.tensor([9, 10]),
                    },
                ],
                [
                    {
                        "role": "user",
                        "content": truncated_content,
                        "token_ids": torch.tensor([1, 2]),
                    }
                ],
            ],
            "extra_env_info": [{"ground_truth": answer} for answer in "abcd"],
            "vllm_content": ["<image> describe the image", None, None, None],
            "vllm_multi_modal_data": [{"image": image}, {}, {"image": image}, {}],
        }
    )

    captured = {}

    async def fake_generate_texts(vllm_generation, inputs, use_async):
        captured["prompts"] = list(inputs["prompts"])
        return [f"out-{i}" for i in range(4)]

    monkeypatch.setattr("nemo_rl.evals.eval._generate_texts", fake_generate_texts)
    monkeypatch.setattr("nemo_rl.evals.eval._print_results", lambda *a, **k: None)
    monkeypatch.setattr("nemo_rl.evals.eval.ray.get", lambda value: value)

    env = SimpleNamespace(
        step=SimpleNamespace(
            remote=lambda *args: SimpleNamespace(
                rewards=torch.tensor([1.0, 0.0, 1.0, 0.0])
            )
        ),
        shutdown=SimpleNamespace(remote=lambda: None),
    )
    master_config = SimpleNamespace(
        generation={"backend": "vllm"},
        eval=EvalConfig(
            metric="pass@k",
            num_tests_per_prompt=1,
            k_value=1,
            save_path=None,
        ),
    )

    class _SingleBatchDataloader(list):
        dataset = [0, 1, 2, 3]

    asyncio.run(
        _run_env_eval_impl(
            vllm_generation=SimpleNamespace(shutdown=lambda: None),
            dataloader=_SingleBatchDataloader([batch]),
            env=env,
            master_config=master_config,
        )
    )

    prompts = captured["prompts"]
    assert prompts[0] == {
        "prompt": "<image> describe the image",
        "multi_modal_data": {"image": image},
    }
    assert prompts[1] == "plain"
    assert prompts[2] == {
        "prompt_token_ids": [7, 8, 9, 10],
        "multi_modal_data": {"image": image},
    }
    assert prompts[3] == str(truncated_content)


def test_eval_config_rejects_fewer_tests_than_k():
    config = MasterConfig.model_construct(
        eval=EvalConfig(num_tests_per_prompt=1, k_value=2),
        generation={"backend": "vllm", "vllm_cfg": {}},
    )
    with pytest.raises(
        ValueError,
        match="num_tests_per_prompt must be greater than or equal to k_value",
    ):
        check_incompatible_config(config, entrypoint=EntryPoint.EVAL)


@pytest.mark.parametrize("temperature, top_k", [(0.0, -1), (1.0, 1)])
def test_eval_requires_sampling_for_multiple_tests(temperature, top_k):
    config = MasterConfig.model_construct(
        eval=EvalConfig(num_tests_per_prompt=2),
        generation={
            "backend": "vllm",
            "vllm_cfg": {},
            "temperature": temperature,
            "top_k": top_k,
        },
    )
    with pytest.raises(ValueError, match="required for multiple samples"):
        check_incompatible_config(config, entrypoint=EntryPoint.EVAL)
