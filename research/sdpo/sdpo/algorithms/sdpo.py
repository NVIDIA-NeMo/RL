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
"""Self-Distillation Policy Optimization (SDPO).

Reference: Hübotter et al. (2026) "Reinforcement Learning via Self-Distillation"
           arXiv:2601.20802

Each training step:
- Roll out the policy and score the responses, as in GRPO.
- Build a teacher input for every rollout: the original prompt extended with
  feedback (another successful rollout of the same group, or the
  environment's textual output), followed by the rollout's own response. A
  rollout without feedback gets no teacher and is excluded from the loss.
- Before every optimizer update, take the student's top-k token ids at each
  response position and evaluate the teacher's log-probs at those ids.
- Train with the logit-level divergence of SDPOLossFn over the k ids plus one
  remainder bucket: the token mean per rollout, averaged over the rollouts.
"""

import os
import re
from typing import Any, Literal, NotRequired, Optional, TypedDict, TypeVar

import numpy as np
import torch
from pydantic import BaseModel
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from nemo_rl.algorithms.grpo import (
    GRPOConfig,
    RewardPenaltyConfig,
    refit_policy_generation,
    validate,
)
from nemo_rl.algorithms.loss import ClippedPGLossConfig
from nemo_rl.algorithms.loss.interfaces import LossFunction
from nemo_rl.data import DataConfig
from nemo_rl.data.datasets import AllTaskProcessedDataset
from nemo_rl.data.interfaces import DatumSpec
from nemo_rl.data.llm_message_utils import (
    batched_message_log_to_flat_message,
)
from nemo_rl.data.utils import save_dataloader_state
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.distributed.virtual_cluster import ClusterConfig
from nemo_rl.environments.interfaces import EnvironmentInterface
from nemo_rl.experience.rollouts import (
    run_async_multi_turn_rollout,
    run_multi_turn_rollout,
)
from nemo_rl.models.generation.interfaces import (
    GenerationInterface,
    should_use_async_rollouts,
)
from nemo_rl.models.policy import PolicyConfig
from nemo_rl.models.policy.interfaces import ColocatablePolicyInterface
from nemo_rl.utils.checkpoint import CheckpointingConfig, CheckpointManager
from nemo_rl.utils.logger import (
    Logger,
    LoggerConfig,
)
from nemo_rl.utils.nsys import maybe_gpu_profile_step
from nemo_rl.utils.timer import TimeoutChecker, Timer
from sdpo.algorithms.loss import SDPOLossConfig, SDPOLossFn

# ============================================================================
# Configuration
# ============================================================================

TokenizerType = TypeVar("TokenizerType", bound=PreTrainedTokenizerBase)

_DEFAULT_REPROMPT_TEMPLATE = (
    "{prompt}\n\n"
    "Here is a correct solution for reference:\n\n"
    "{solution}\n\n"
    "Now solve the original problem."
)

# Env-feedback teacher template. The teacher conditions on the model's
# *failed* attempt plus the environment's
# textual feedback (test failures, runtime errors), and is asked to solve the
# problem again. Placeholders: {prompt}, {environment_output}.
_DEFAULT_ENV_FEEDBACK_TEMPLATE = (
    "{prompt}\n\n"
    "The following is feedback from your unsuccessful earlier attempt:\n\n"
    "{environment_output}\n\n"
    "Correctly solve the original question."
)

# Teacher template of "combined" mode when the group has a successful rollout.
# Placeholders: {prompt}, {solution}.
_DEFAULT_COMBINED_SUCCESS_TEMPLATE = (
    "{prompt}\n\n"
    "Correct solution:\n\n{solution}\n\n"
    "Correctly solve the original question."
)


class SDPOConfig(BaseModel, extra="allow"):
    """Top-level SDPO training configuration."""

    num_prompts_per_step: int
    num_generations_per_prompt: int
    max_rollout_turns: int
    max_num_epochs: int
    max_num_steps: int
    val_period: int
    val_batch_size: int
    val_at_start: bool
    val_at_end: bool
    max_val_samples: int
    seed: int
    # Rollouts per validation prompt; val:accuracy averages over all of them.
    val_num_generations_per_prompt: int = 1
    # SDPO-specific
    success_reward_threshold: float  # reward >= this counts as "successful"
    max_reprompt_len: int  # max tokens in teacher prompt
    topk_logits_k: int  # K in top-k logit distillation
    # Teacher regularization.
    # "none": the teacher is the current policy conditioned on feedback; the
    #   paper's ablation shows that this eventually diverges.
    # "trust_region": the teacher's log-probs at the distillation ids are
    #   blended with those of the frozen initial policy:
    #   (1 - teacher_mix_coef) * log p_init + teacher_mix_coef * log p_teacher.
    teacher_regularization: Literal["none", "trust_region"] = "none"
    # Weight of the current policy in the blend. Only read with
    # teacher_regularization="trust_region".
    teacher_mix_coef: float = 0.01
    # Placeholders: {prompt}, {solution}.
    reprompt_template: str = _DEFAULT_REPROMPT_TEMPLATE
    remove_thinking_from_demo: bool = False  # strip <think>…</think> from demos
    # What the teacher is shown. A rollout is never shown its own response.
    # "peer_rollout": another successful rollout of the same group.
    # "env_feedback": the environment's feedback on the failed attempt.
    # "combined": another successful rollout when the group has one,
    #   otherwise the environment's feedback (failed rollouts only).
    feedback_source: Literal["peer_rollout", "env_feedback", "combined"] = (
        "peer_rollout"
    )
    # Placeholders: {prompt}, {environment_output}.
    env_feedback_template: str = _DEFAULT_ENV_FEEDBACK_TEMPLATE
    # Placeholders: {prompt}, {solution}.
    combined_success_template: str = _DEFAULT_COMBINED_SUCCESS_TEMPLATE
    # Print one failed and one successful rollout with its teacher prompt
    # every N steps (0 = never), each text cut to log_sample_max_chars
    # characters.
    log_sample_every_n_steps: int = 1
    log_sample_max_chars: int = 2000


class SDPOSaveState(TypedDict):
    consumed_samples: int
    current_step: int
    current_epoch: int
    total_steps: int
    total_valid_tokens: int
    val_reward: NotRequired[float]


def _default_sdpo_save_state() -> SDPOSaveState:
    return {
        "consumed_samples": 0,
        "current_step": 0,
        "current_epoch": 0,
        "total_steps": 0,
        "total_valid_tokens": 0,
        "val_reward": -99999999.0,
    }


class MasterConfig(BaseModel, extra="allow"):
    policy: PolicyConfig
    loss_fn: SDPOLossConfig
    env: dict[str, Any]
    data: DataConfig
    sdpo: SDPOConfig
    logger: LoggerConfig
    cluster: ClusterConfig
    checkpointing: CheckpointingConfig


# ============================================================================
# Teacher-input construction
# ============================================================================


def _strip_thinking(text: str) -> str:
    """Remove <think>…</think> blocks from a response string."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _extract_last_assistant_content(msg_log: list) -> str:
    """Return the most recent assistant message content (or empty string)."""
    for m in reversed(msg_log):
        if m.get("role") == "assistant":
            return str(m.get("content", ""))
    return ""


def _find_peer_demo(
    group_logs: list,
    success_indices: list[int],
    sample_index: int,
    remove_thinking_from_demo: bool,
) -> Optional[str]:
    """Response of the first other successful rollout in the group.

    ``success_indices`` and ``sample_index`` are positions within the group.
    The rollout's own response is never used: a teacher that sees it copies
    it, which only sharpens the student onto its own sample. A group's only
    success therefore gets no demonstration.
    """
    for demo_idx in success_indices:
        if demo_idx == sample_index:
            continue
        for m in reversed(group_logs[demo_idx]):
            if m["role"] == "assistant":
                demo = str(m.get("content", ""))
                return _strip_thinking(demo) if remove_thinking_from_demo else demo
    return None


def _select_teacher_template(
    *,
    sample_failed: bool,
    feedback_source: str,
    reprompt_template: str,
    env_feedback_template: str,
    combined_success_template: str,
    peer_demo: Optional[str],
    env_feedback: Optional[str],
) -> tuple[Optional[str], dict[str, str]]:
    """Pick the teacher template and its fields; (None, {}) means no teacher."""
    if feedback_source == "peer_rollout":
        if peer_demo is not None:
            return reprompt_template, {"solution": peer_demo}
    elif feedback_source == "env_feedback":
        if env_feedback is not None:
            return env_feedback_template, {"environment_output": env_feedback}
    elif feedback_source == "combined":
        if not sample_failed:
            if peer_demo is not None:
                return combined_success_template, {"solution": peer_demo}
        elif peer_demo is not None and env_feedback is not None:
            # The environment's feedback is used only when there is no solution.
            return combined_success_template, {"solution": peer_demo}
        elif env_feedback is not None:
            return env_feedback_template, {"environment_output": env_feedback}
        elif peer_demo is not None:
            return reprompt_template, {"solution": peer_demo}
    return None, {}


def _print_teacher_samples(
    *,
    step: int,
    message_logs: list,
    rewards: torch.Tensor,
    success_threshold: float,
    teacher_data: BatchedDataDict[Any],
    sdpo_mask: torch.Tensor,
    tokenizer: TokenizerType,
    max_chars: int,
) -> None:
    """Print one failed and one successful rollout with its teacher prompt.

    The teacher prompt is decoded from the teacher input itself, so it is
    exactly what the teacher forward will see.
    """

    def clip(text: str) -> str:
        if len(text) <= max_chars:
            return text
        return text[:max_chars] + f"\n...[truncated {len(text) - max_chars} chars]"

    solved = (rewards >= success_threshold).tolist()
    for kind, wanted in (("fail", False), ("pass", True)):
        if wanted not in solved:
            continue
        idx = solved.index(wanted)
        if sdpo_mask[idx]:
            # Prompt tokens precede the response tokens (token_mask == 1).
            prompt_len = int(teacher_data["token_mask"][idx].argmax())
            teacher_prompt = tokenizer.decode(
                teacher_data["input_ids"][idx, :prompt_len]
            )
        else:
            teacher_prompt = "<no teacher for this rollout>"
        env_feedback = _extract_environment_output(message_logs[idx])
        print(
            f"\n========== SDPO SAMPLE step={step} kind={kind} idx={idx} "
            f"reward={rewards[idx].item():.2f} ==========\n"
            f"--- MODEL RESPONSE ---\n{clip(_extract_last_assistant_content(message_logs[idx]))}\n"
            f"--- ENV FEEDBACK ---\n{clip(env_feedback or '<no env feedback>')}\n"
            f"--- TEACHER PROMPT ---\n{clip(teacher_prompt)}\n" + "=" * 70,
            flush=True,
        )


def _extract_environment_output(msg_log: list) -> Optional[str]:
    """Pull the most recent env-role observation out of a rollout message log.

    The rollout machinery appends env observations as messages with
    role == "environment" (see nemo_rl.experience.rollouts). We take the last
    such message — it carries the test-failure / runtime-error feedback for
    SDPO's env-feedback teacher.
    """
    for m in reversed(msg_log):
        if m.get("role") == "environment":
            content = m.get("content", "")
            if content:
                return str(content)
    return None


_GEN_SUFFIX_SENTINEL = "<<SDPO_PROMPT_SENTINEL>>"


def _generation_prompt_suffix(tokenizer: TokenizerType) -> Optional[str]:
    """Text the chat template appends after the last user turn's content.

    For ChatML this is the end-of-turn marker plus the assistant header. Used to detect
    message logs whose user ``content`` is already chat-templated (the
    convention of ``math_hf_data_processor`` and ``multichoice_qa_processor``)
    so the teacher prompt is not templated a second time. Returns None when
    the suffix cannot be determined (no generation prompt, or a tokenizer that
    does not render to text).
    """
    try:
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": _GEN_SUFFIX_SENTINEL}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return None
    if not isinstance(rendered, str) or _GEN_SUFFIX_SENTINEL not in rendered:
        return None
    suffix = rendered.rsplit(_GEN_SUFFIX_SENTINEL, 1)[1]
    return suffix or None


def _reprompt_rendered_prompt(
    msg_log: list,
    tpl: str,
    tpl_kwargs: dict[str, str],
    tokenizer: TokenizerType,
    gen_suffix: Optional[str],
    max_reprompt_len: int,
) -> Optional[torch.Tensor]:
    """Teacher prompt token ids for a message log whose prompt is pre-rendered.

    ``math_data_processor``, ``math_hf_data_processor``,
    ``livecodebench_processor`` and ``multichoice_qa_processor`` store the chat-templated prompt (system
    prompt and generation prompt included) as the single user turn's content;
    ``eval.py`` sends that content to generation as-is. Applying the chat
    template to it again nests the chat markers and puts the feedback after an
    assistant marker. Here the feedback is inserted into the rendered prompt,
    before the end-of-user-turn suffix, which also keeps the system prompt.

    Returns None when the prompt is not pre-rendered (raw user text); the
    caller then applies the chat template.
    """
    prompt_msgs = [m for m in msg_log if m["role"] not in ("assistant", "environment")]
    if gen_suffix is None or len(prompt_msgs) != 1 or prompt_msgs[0]["role"] != "user":
        return None
    content = prompt_msgs[0].get("content", "")
    if not isinstance(content, str) or not content.endswith(gen_suffix):
        return None
    if not tpl.startswith("{prompt}"):
        raise ValueError(
            "SDPO: the user prompt in the message log is already "
            "chat-templated, so the teacher template must start "
            f"with '{{prompt}}'; got {tpl[:40]!r}."
        )
    teacher_text = (
        tpl.format(prompt=content[: -len(gen_suffix)], **tpl_kwargs) + gen_suffix
    )
    return tokenizer(
        teacher_text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_reprompt_len,
    )["input_ids"][0]


def _flat_student_sequence(msg_log: list) -> tuple[torch.Tensor, torch.Tensor]:
    """The rollout as the student saw it, with a response-token mask (no teacher)."""
    tokens = torch.cat([m["token_ids"] for m in msg_log], dim=0)
    mask = torch.cat(
        [
            (
                torch.ones_like(m["token_ids"])
                if m["role"] == "assistant"
                else torch.zeros_like(m["token_ids"])
            )
            for m in msg_log
        ],
        dim=0,
    )
    return tokens, mask


def build_sdpo_teacher_data(
    message_logs: list,
    rewards: torch.Tensor,
    num_generations: int,
    tokenizer: TokenizerType,
    *,
    success_reward_threshold: float,
    reprompt_template: str,
    remove_thinking_from_demo: bool,
    max_reprompt_len: int,
    pad_token_id: int,
    make_seq_len_divisible_by: int,
    feedback_source: str,
    env_feedback_template: str,
    combined_success_template: str,
    max_total_sequence_length: Optional[int],
) -> tuple[BatchedDataDict, torch.Tensor]:
    """Build teacher-input sequences for SDPO self-distillation.

    Three modes (selected by ``feedback_source``):

    - ``"peer_rollout"`` (default): for each prompt group, find a successful
      peer rollout (reward >= threshold) and use its response as the teacher's
      conditioning demonstration. The reprompted prompt is built from
      ``reprompt_template`` with ``{prompt}`` and ``{solution}`` placeholders.

    - ``"env_feedback"``: for each *failed* rollout (reward < threshold), pull
      the environment's textual feedback from the last "environment" role
      message in the log and condition the teacher on it via
      ``env_feedback_template`` (placeholders ``{prompt}``,
      ``{environment_output}``). Successful rollouts get no signal in this
      mode.

    - ``"combined"``: every rollout whose group has another successful
      rollout gets a teacher conditioned on that rollout's response
      (``combined_success_template``). A failed rollout whose group has no
      success gets a teacher conditioned on its own environment feedback
      (``env_feedback_template``).

    The demonstration is always another rollout's response; a group's only
    successful rollout has no demonstration and gets no teacher.

    All modes build the teacher input as
    ``[reprompted_prompt_tokens | original_response_tokens]``, so teacher and
    student response tokens align positionally for the top-k KL.

    Returns:
        teacher_data: BatchedDataDict with keys input_ids, input_lengths,
                      token_mask, sample_mask.
        sdpo_mask: bool tensor of shape [B], True for samples that have a
                   demonstration and will receive a distillation signal.

    A teacher sequence (reprompted prompt + response) longer than
    ``max_total_sequence_length`` cannot go through the policy forward, so
    that sample gets no teacher (``sdpo_mask`` False) and is flagged in
    ``teacher_data["teacher_too_long"]``.
    """
    B = len(message_logs)
    P = B // num_generations

    teacher_input_ids_list: list[torch.Tensor] = []
    teacher_token_mask_list: list[torch.Tensor] = []
    sdpo_mask = torch.zeros(B, dtype=torch.bool)
    teacher_too_long = torch.zeros(B, dtype=torch.bool)
    gen_suffix = _generation_prompt_suffix(tokenizer)

    def _fits(prompt_ids: torch.Tensor, response_tokens: torch.Tensor) -> bool:
        return (
            max_total_sequence_length is None
            or len(prompt_ids) + len(response_tokens) <= max_total_sequence_length
        )

    for p in range(P):
        start = p * num_generations
        end = start + num_generations
        group_rewards = rewards[start:end]
        group_logs = message_logs[start:end]

        # Identify successful samples within this group
        success_indices = [
            i
            for i in range(num_generations)
            if group_rewards[i].item() >= success_reward_threshold
        ]

        # Per-sample: default = use original (no self-distillation signal)
        for i in range(num_generations):
            msg_log = group_logs[i]

            # Extract original assistant response tokens (last assistant turn)
            response_tokens: Optional[torch.Tensor] = None
            for m in reversed(msg_log):
                if m["role"] == "assistant":
                    response_tokens = m["token_ids"]
                    break

            if response_tokens is None:
                # No assistant message found — append empty; no signal
                flat_tokens = torch.cat([m["token_ids"] for m in msg_log], dim=0)
                flat_mask = torch.cat(
                    [
                        (
                            torch.ones_like(m["token_ids"])
                            if m["role"] == "assistant"
                            else torch.zeros_like(m["token_ids"])
                        )
                        for m in msg_log
                    ],
                    dim=0,
                )
                teacher_input_ids_list.append(flat_tokens)
                teacher_token_mask_list.append(flat_mask)
                continue

            # Resolve the inputs each mode needs: a peer rollout's successful
            # response (for peer_rollout / combined) and this attempt's env
            # feedback (for env_feedback / combined).
            peer_demo: Optional[str] = None
            env_feedback: Optional[str] = None
            sample_failed = group_rewards[i].item() < success_reward_threshold

            if feedback_source in ("peer_rollout", "combined"):
                peer_demo = _find_peer_demo(
                    group_logs,
                    success_indices,
                    i,
                    remove_thinking_from_demo,
                )

            if feedback_source in ("env_feedback", "combined") and sample_failed:
                env_feedback = _extract_environment_output(msg_log)

            tpl, tpl_kwargs = _select_teacher_template(
                sample_failed=sample_failed,
                feedback_source=feedback_source,
                reprompt_template=reprompt_template,
                env_feedback_template=env_feedback_template,
                combined_success_template=combined_success_template,
                peer_demo=peer_demo,
                env_feedback=env_feedback,
            )

            if tpl is None:
                # No usable teacher signal — flat fallback (no distillation).
                flat_tokens = torch.cat([m["token_ids"] for m in msg_log], dim=0)
                flat_mask = torch.cat(
                    [
                        (
                            torch.ones_like(m["token_ids"])
                            if m["role"] == "assistant"
                            else torch.zeros_like(m["token_ids"])
                        )
                        for m in msg_log
                    ],
                    dim=0,
                )
                teacher_input_ids_list.append(flat_tokens)
                teacher_token_mask_list.append(flat_mask)
                continue

            sdpo_mask[start + i] = True

            # Prompt already chat-templated by the data processor: insert the
            # feedback into it instead of templating it a second time.
            prompt_ids = _reprompt_rendered_prompt(
                msg_log, tpl, tpl_kwargs, tokenizer, gen_suffix, max_reprompt_len
            )
            if prompt_ids is not None and not _fits(prompt_ids, response_tokens):
                sdpo_mask[start + i] = False
                teacher_too_long[start + i] = True
                flat_tokens, flat_mask = _flat_student_sequence(msg_log)
                teacher_input_ids_list.append(flat_tokens)
                teacher_token_mask_list.append(flat_mask)
                continue
            if prompt_ids is not None:
                teacher_input_ids_list.append(
                    torch.cat([prompt_ids.cpu(), response_tokens.cpu()])
                )
                teacher_token_mask_list.append(
                    torch.cat(
                        [
                            torch.zeros(len(prompt_ids), dtype=torch.long),
                            torch.ones(len(response_tokens), dtype=torch.long),
                        ]
                    )
                )
                continue

            # Build the reprompted prompt messages (keep all non-assistant turns,
            # modify last user turn to include the demonstration). Drop env-role
            # turns so they don't leak the feedback into the prompt twice.
            teacher_messages = []
            user_turn_count = 0
            total_user_turns = sum(1 for m in msg_log if m["role"] == "user")
            for m in msg_log:
                if m["role"] == "assistant" or m["role"] == "environment":
                    continue  # skip — response is appended separately; env feedback goes into the template
                if m["role"] == "user":
                    user_turn_count += 1
                    if user_turn_count == total_user_turns:
                        original_content = m.get("content", "")
                        reprompted_content = tpl.format(
                            prompt=original_content, **tpl_kwargs
                        )
                        teacher_messages.append(
                            {"role": "user", "content": reprompted_content}
                        )
                    else:
                        teacher_messages.append(
                            {"role": "user", "content": m.get("content", "")}
                        )
                else:
                    teacher_messages.append(
                        {"role": m["role"], "content": m.get("content", "")}
                    )

            # Tokenize reprompted prompt
            try:
                teacher_prompt = tokenizer.apply_chat_template(
                    teacher_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                    truncation=True,
                    max_length=max_reprompt_len,
                    padding=False,
                )
                prompt_ids = teacher_prompt["input_ids"][0]  # [prompt_len]
            except Exception:
                # Tokenisation failed — fall back to original
                sdpo_mask[start + i] = False
                flat_tokens = torch.cat([m["token_ids"] for m in msg_log], dim=0)
                flat_mask = torch.cat(
                    [
                        (
                            torch.ones_like(m["token_ids"])
                            if m["role"] == "assistant"
                            else torch.zeros_like(m["token_ids"])
                        )
                        for m in msg_log
                    ],
                    dim=0,
                )
                teacher_input_ids_list.append(flat_tokens)
                teacher_token_mask_list.append(flat_mask)
                continue

            if not _fits(prompt_ids, response_tokens):
                sdpo_mask[start + i] = False
                teacher_too_long[start + i] = True
                flat_tokens, flat_mask = _flat_student_sequence(msg_log)
                teacher_input_ids_list.append(flat_tokens)
                teacher_token_mask_list.append(flat_mask)
                continue

            # Teacher sequence = reprompted prompt + original response
            teacher_seq = torch.cat([prompt_ids.cpu(), response_tokens.cpu()])
            prompt_mask = torch.zeros(len(prompt_ids), dtype=torch.long)
            resp_mask = torch.ones(len(response_tokens), dtype=torch.long)
            teacher_mask_seq = torch.cat([prompt_mask, resp_mask])

            teacher_input_ids_list.append(teacher_seq)
            teacher_token_mask_list.append(teacher_mask_seq)

    # Pad all sequences to the same length
    max_len = max(t.shape[0] for t in teacher_input_ids_list)
    if make_seq_len_divisible_by > 1:
        max_len = (
            (max_len + make_seq_len_divisible_by - 1)
            // make_seq_len_divisible_by
            * make_seq_len_divisible_by
        )

    teacher_input_ids = torch.stack(
        [
            torch.nn.functional.pad(t, (0, max_len - t.shape[0]), value=pad_token_id)
            for t in teacher_input_ids_list
        ]
    )
    teacher_token_mask = torch.stack(
        [
            torch.nn.functional.pad(m.long(), (0, max_len - m.shape[0]), value=0)
            for m in teacher_token_mask_list
        ]
    )
    teacher_input_lengths = torch.tensor(
        [t.shape[0] for t in teacher_input_ids_list], dtype=torch.long
    )

    teacher_data: BatchedDataDict = BatchedDataDict(
        {
            "input_ids": teacher_input_ids,
            "input_lengths": teacher_input_lengths,
            "token_mask": teacher_token_mask,
            "sample_mask": torch.ones(B, dtype=torch.float32),
            "teacher_too_long": teacher_too_long,
        }
    )

    return teacher_data, sdpo_mask


def align_teacher_topk(
    teacher_topk_logits: torch.Tensor,  # [B, max_teacher_len, K]
    teacher_topk_indices: torch.Tensor,  # [B, max_teacher_len, K]
    teacher_token_mask: torch.Tensor,  # [B, max_teacher_len]  1 = response token
    student_seq_len: int,  # target width
    student_token_mask: torch.Tensor,  # [B, student_seq_len]  1 = response token
) -> tuple[torch.Tensor, torch.Tensor]:
    """Re-index teacher top-k logits to align response-token predictions.

    Maps teacher's response-token PREDICTIONS to student's response-token
    PREDICTIONS (not response-token positions themselves).

    Causal LM: logits at position p predict token at position p+1. So the
    prediction OF the j-th response token (at sequence position resp_start+j)
    is produced by logits at position resp_start+j-1. We map teacher's logits
    at T_prompt+j-1 to student's frame position S_prompt+j-1, so the downstream
    loss (which masks via ``token_mask[:, 1:]`` = shifted_mask, where
    shifted_mask[k]=1 iff k+1 is a response position) finds teacher signal at
    every loss-active position — including the prediction of the FIRST
    response token (the most important position for setting the response
    trajectory).

    Padding strategy:
        - logits at non-(response-prediction) positions: zeros (masked
          downstream by token_mask)
        - indices at non-(response-prediction) positions: zero (a valid vocab
          index; gather remains well-defined and the masked positions are
          ignored by the loss)
    """
    B, _, K = teacher_topk_logits.shape
    aligned_logits = torch.zeros(
        B,
        student_seq_len,
        K,
        device=teacher_topk_logits.device,
        dtype=teacher_topk_logits.dtype,
    )
    aligned_indices = torch.zeros(
        B,
        student_seq_len,
        K,
        device=teacher_topk_indices.device,
        dtype=teacher_topk_indices.dtype,
    )

    for i in range(B):
        teacher_resp_pos = teacher_token_mask[i].bool().nonzero(as_tuple=True)[0]
        student_resp_pos = student_token_mask[i].bool().nonzero(as_tuple=True)[0]

        n = min(len(teacher_resp_pos), len(student_resp_pos))
        if n == 0:
            continue

        # Shift -1: write teacher signal at the LOGIT positions whose predictions
        # are the response tokens, not at the response token positions themselves.
        # This aligns with the loss's `token_mask[:, 1:]` shifted-mask semantics.
        teacher_pred_pos = teacher_resp_pos[:n] - 1
        student_pred_pos = student_resp_pos[:n] - 1

        # Guard against responses that start at position 0 (no prompt; very rare).
        # Drop the leading entry in that edge case.
        if (teacher_pred_pos < 0).any() or (student_pred_pos < 0).any():
            keep = (teacher_pred_pos >= 0) & (student_pred_pos >= 0)
            teacher_pred_pos = teacher_pred_pos[keep]
            student_pred_pos = student_pred_pos[keep]
            if len(student_pred_pos) == 0:
                continue

        aligned_logits[i, student_pred_pos] = teacher_topk_logits[i, teacher_pred_pos]
        aligned_indices[i, student_pred_pos] = teacher_topk_indices[i, teacher_pred_pos]

    return aligned_logits, aligned_indices


def project_student_topk_to_teacher(
    *,
    student_topk_indices: torch.Tensor,  # [B, student_seq_len, K]
    student_token_mask: torch.Tensor,  # [B, student_seq_len]  1 = response token
    teacher_token_mask: torch.Tensor,  # [B, teacher_seq_len]  1 = response token
) -> torch.Tensor:
    """Scatter student-frame top-k vocab indices into the teacher's frame.

    Inverse position mapping of ``align_teacher_topk``: the prediction OF the
    j-th response token is produced by logits at ``resp_start + j - 1`` in
    each frame, so student prediction position ``S_prompt + j - 1`` pairs with
    teacher prediction position ``T_prompt + j - 1``. The teacher's logits are
    then evaluated at these ids (``Policy.get_logits_at_indices``), i.e. at the
    student's top-k, and ``align_teacher_topk`` maps the gathered
    logits back to student positions.

    Positions that are not response-token predictions are filled with vocab
    index 0 (a valid id, so the gather stays well-defined); the teacher logits
    gathered there are dropped by the alignment step and masked by the loss.
    """
    B, _, K = student_topk_indices.shape
    teacher_seq_len = teacher_token_mask.shape[1]
    gather_indices = torch.zeros(
        B,
        teacher_seq_len,
        K,
        device=student_topk_indices.device,
        dtype=student_topk_indices.dtype,
    )

    for i in range(B):
        teacher_resp_pos = teacher_token_mask[i].bool().nonzero(as_tuple=True)[0]
        student_resp_pos = student_token_mask[i].bool().nonzero(as_tuple=True)[0]

        n = min(len(teacher_resp_pos), len(student_resp_pos))
        if n == 0:
            continue

        teacher_pred_pos = teacher_resp_pos[:n] - 1
        student_pred_pos = student_resp_pos[:n] - 1

        # Same edge-case guard as align_teacher_topk: a response starting at
        # position 0 has no prediction position for its first token.
        if (teacher_pred_pos < 0).any() or (student_pred_pos < 0).any():
            keep = (teacher_pred_pos >= 0) & (student_pred_pos >= 0)
            teacher_pred_pos = teacher_pred_pos[keep]
            student_pred_pos = student_pred_pos[keep]
            if len(student_pred_pos) == 0:
                continue

        gather_indices[i, teacher_pred_pos] = student_topk_indices[i, student_pred_pos]

    return gather_indices


# ============================================================================
# Validation
# ============================================================================


def compute_teacher_targets(
    policy: ColocatablePolicyInterface,
    train_data: BatchedDataDict[Any],
    teacher_data: BatchedDataDict[Any],
    *,
    topk_logits_k: int,
    teacher_regularization: str,
    teacher_mix_coef: float,
    timer: Timer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distillation targets for ``train_data`` under the policy's current weights.

    The ids are the student's top-k at every position. The targets are the
    teacher's log-probs over the full vocabulary at those ids, optionally
    blended with the frozen initial policy's, and aligned to student
    positions. The policy must be in logprob-inference mode.

    Returns:
        (teacher_topk_logits, teacher_topk_indices), aligned to the student
        sequence positions of ``train_data``. The first holds log-probs.
    """
    teacher_inputs = BatchedDataDict(
        {
            "input_ids": teacher_data["input_ids"],
            "input_lengths": teacher_data["input_lengths"],
        }
    )

    print("Computing student top-k indices...", flush=True)
    with timer.time("student_topk_indices"):
        student_topk = policy.get_topk_logits(
            BatchedDataDict(
                {
                    "input_ids": train_data["input_ids"],
                    "input_lengths": train_data["input_lengths"],
                }
            ),
            k=topk_logits_k,
            timer=timer,
        )
        teacher_indices = project_student_topk_to_teacher(
            student_topk_indices=student_topk["topk_indices"].to(torch.long).cpu(),
            student_token_mask=train_data["token_mask"].cpu(),
            teacher_token_mask=teacher_data["token_mask"].cpu(),
        )
        del student_topk

    print("Computing teacher log-probs at the student's top-k...", flush=True)
    with timer.time("teacher_logits_at_indices"):
        teacher_values = _full_vocab_logprobs(
            policy.get_logits_at_indices(
                teacher_inputs, teacher_indices, timer=timer, return_logsumexp=True
            )
        )

    # Trust-region teacher (paper §2.3): blend the frozen initial policy,
    # evaluated at the same ids, into the target, so that the teacher cannot
    # follow the student into self-amplifying drift. The blend of log-probs is
    # Eq. 10's unnormalized geometric mixture; its missing normalizer Z <= 1
    # ends up in the loss's remainder bucket.
    if teacher_regularization == "trust_region":
        print("Computing trust-region reference log-probs...", flush=True)
        with timer.time("teacher_trust_region_ref_logits"):
            reference_values = _full_vocab_logprobs(
                policy.get_reference_policy_logits_at_indices(
                    teacher_inputs, teacher_indices, timer=timer, return_logsumexp=True
                )
            )
            teacher_values = torch.lerp(
                reference_values, teacher_values, teacher_mix_coef
            )
            del reference_values

    # Align teacher top-k tensors to student sequence positions
    with timer.time("teacher_topk_alignment"):
        student_seq_len = train_data["input_ids"].shape[1]
        teacher_topk_logits_aligned, teacher_topk_indices_aligned = align_teacher_topk(
            teacher_topk_logits=teacher_values.cpu(),
            teacher_topk_indices=teacher_indices.cpu(),
            teacher_token_mask=teacher_data["token_mask"].cpu(),
            student_seq_len=student_seq_len,
            student_token_mask=train_data["token_mask"].cpu(),
        )
    return teacher_topk_logits_aligned, teacher_topk_indices_aligned


def _full_vocab_logprobs(logits_at_indices: BatchedDataDict[Any]) -> torch.Tensor:
    """Log-probs over the full vocabulary: logits minus the logsumexp, float32."""
    logits = logits_at_indices["logits"].to(torch.float32)
    return logits - logits_at_indices["logsumexp"].to(torch.float32).unsqueeze(-1)


def _run_validation(
    policy_generation: GenerationInterface,
    val_dataloader: Optional[StatefulDataLoader],
    tokenizer: TokenizerType,
    val_task_to_env: Optional[dict[str, EnvironmentInterface]],
    step: int,
    master_config: MasterConfig,
) -> dict[str, Any]:
    """Run grpo.validate() for SDPO and return its bare-key metrics.

    grpo.validate() reads ``master_config.grpo``; SDPO has no such block, so a
    shim carrying the validation keys is injected. grpo.validate() applies the
    validation sampling profile (generation.val_temperature / val_top_p /
    val_top_k) itself.
    """
    sdpo_cfg = master_config.sdpo
    # Must be a GRPOConfig model, not a dict: validate() reads .grpo by
    # attribute (val_period, max_val_samples, val_batch_size,
    # val_num_generations_per_prompt, max_rollout_turns) — defaults cover the
    # keys not set here.
    validate_cfg = master_config.model_copy(
        update={
            "grpo": GRPOConfig(
                max_val_samples=sdpo_cfg.max_val_samples,
                val_batch_size=sdpo_cfg.val_batch_size,
                max_rollout_turns=sdpo_cfg.max_rollout_turns,
                val_num_generations_per_prompt=sdpo_cfg.val_num_generations_per_prompt,
            ),
        }
    )
    val_metrics, _ = validate(
        policy_generation,
        val_dataloader,
        tokenizer,
        val_task_to_env,
        step,
        validate_cfg,
    )
    return val_metrics


# ============================================================================
# Setup
# ============================================================================


def setup(
    master_config: MasterConfig,
    tokenizer: TokenizerType,
    dataset: AllTaskProcessedDataset,
    val_dataset: Optional[AllTaskProcessedDataset],
) -> tuple:
    """Set up SDPO training artefacts by delegating to grpo.setup.

    Builds a minimal GRPO-compatible config from the SDPO config so that all
    cluster/policy/generation initialisation is handled by the single source of
    truth in grpo.setup.  The GRPO loss function returned by grpo.setup is then
    replaced with SDPOLossFn before returning.

    Returns:
        (policy, policy_generation, cluster, dataloader, val_dataloader,
         loss_fn, logger, checkpointer, sdpo_save_state, master_config)
    """
    from nemo_rl.algorithms.grpo import setup as grpo_setup

    sdpo_config = master_config.sdpo
    loss_config = master_config.loss_fn

    # get_logits_at_indices is Automodel-only and has no context parallelism,
    # and the teacher is aligned to the last assistant turn only.
    automodel_cfg = master_config.policy["automodel_cfg"]
    if not automodel_cfg["enabled"]:
        raise NotImplementedError("SDPO needs the Automodel backend.")
    if automodel_cfg["context_parallel_size"] != 1:
        raise NotImplementedError("SDPO does not support context parallelism.")
    if sdpo_config.max_rollout_turns != 1:
        raise NotImplementedError("SDPO aligns the teacher to a single assistant turn.")
    # The update loop trains whole train_global_batch_size chunks only; a
    # remainder would be silently skipped.
    num_rollouts = (
        sdpo_config.num_prompts_per_step * sdpo_config.num_generations_per_prompt
    )
    update_size = master_config.policy["train_global_batch_size"]
    if num_rollouts % update_size != 0:
        raise ValueError(
            f"policy.train_global_batch_size ({update_size}) must divide "
            f"num_prompts_per_step * num_generations_per_prompt ({num_rollouts})."
        )

    # Build a GRPO-compatible master config by mapping shared fields.
    # grpo.setup only reads grpo_config for: num_prompts_per_step,
    # num_generations_per_prompt, max_num_steps, max_num_epochs, seed,
    # val_period, val_batch_size, val_at_start, val_at_end, max_val_samples,
    # max_rollout_turns, and a handful of optional flags.
    grpo_config_stub = {
        "num_prompts_per_step": sdpo_config.num_prompts_per_step,
        "num_generations_per_prompt": sdpo_config.num_generations_per_prompt,
        "max_rollout_turns": sdpo_config.max_rollout_turns,
        "max_num_epochs": sdpo_config.max_num_epochs,
        "max_num_steps": sdpo_config.max_num_steps,
        "val_period": sdpo_config.val_period,
        "val_batch_size": sdpo_config.val_batch_size,
        "val_at_start": sdpo_config.val_at_start,
        "val_at_end": sdpo_config.val_at_end,
        "max_val_samples": sdpo_config.max_val_samples,
        "val_num_generations_per_prompt": sdpo_config.val_num_generations_per_prompt,
        "seed": sdpo_config.seed,
        # GRPO-specific flags that SDPO doesn't use — set safe defaults
        "normalize_rewards": False,
        "use_leave_one_out_baseline": False,
        "use_dynamic_sampling": False,
        "overlong_filtering": False,
        "skip_reference_policy_logprobs_calculation": True,
        "seq_logprob_error_threshold": None,
        "reward_shaping": {"enabled": False},
        "reward_scaling": {"enabled": False},
        "adv_estimator": {
            "name": "grpo",
            "normalize_rewards": False,
            "use_leave_one_out_baseline": False,
            "minus_baseline": False,
        },
        "async_grpo": {
            "enabled": False,
            "max_trajectory_age_steps": 1,
            "in_flight_weight_updates": False,
            "recompute_kv_cache_after_weight_updates": False,
        },
        "batch_multiplier": 1,
    }

    # GRPO loss_fn stub. grpo.setup builds ClippedPGLossFn from it (which is
    # discarded), and loads the frozen reference model iff the stub's
    # reference_policy_kl_penalty is positive. The trust-region teacher needs
    # that model, so the stub carries a tiny penalty that nothing else reads.
    needs_reference_model = sdpo_config.teacher_regularization == "trust_region"
    _ref_kl_penalty = 1e-12 if needs_reference_model else 0.0
    # grpo.setup asserts that skip_reference_policy_logprobs_calculation=True
    # is only combined with penalty == 0. The flag only gates grpo's own train
    # loop, which SDPO never runs.
    grpo_config_stub[
        "skip_reference_policy_logprobs_calculation"
    ] = not needs_reference_model
    grpo_loss_fn_stub = {
        "reference_policy_kl_penalty": _ref_kl_penalty,
        "reference_policy_kl_type": "k3",
        "kl_input_clamp_value": 20.0,
        "kl_output_clamp_value": 10.0,
        "ratio_clip_min": 0.2,
        "ratio_clip_max": 0.2,
        "ratio_clip_c": None,
        "use_on_policy_kl_approximation": False,
        "use_importance_sampling_correction": False,
        "truncated_importance_sampling_ratio": None,
        "truncated_importance_sampling_ratio_min": None,
        "truncated_importance_sampling_type": None,
        "sequence_level_importance_ratios": False,
        "force_on_policy_ratio": False,
        "use_kl_in_reward": False,
    }

    # grpo.setup reads the config by attribute, so the stubs must be the
    # pydantic models it expects, not dicts (model_copy does not validate or
    # coerce). reward_penalties, data_plane, on_policy_distillation and
    # telemetry are GRPO-only fields that grpo.setup reads and the SDPO
    # MasterConfig does not have; a new such field in grpo.setup must be added
    # here.
    grpo_master_config = master_config.model_copy(
        update={
            "grpo": GRPOConfig(**grpo_config_stub),
            "loss_fn": ClippedPGLossConfig(**grpo_loss_fn_stub),
            "reward_penalties": RewardPenaltyConfig(),
            "data_plane": None,
            "on_policy_distillation": None,
            "telemetry": None,
        }
    )

    (
        policy,
        policy_generation,
        _nemo_gym,  # discard: SDPO uses task_to_env, not NeMo-Gym
        cluster,
        dataloader,
        val_dataloader,
        _grpo_loss_fn,  # discard
        logger,
        checkpointer,
        grpo_save_state,
        _,
        _teacher_worker_groups,  # discard: SDPO configures no distillation teachers
        _alias_to_group_alias,  # discard: companion alias map for the above
    ) = grpo_setup(grpo_master_config, tokenizer, dataset, val_dataset)

    # Replace the GRPO loss with the SDPO loss.
    loss_fn: LossFunction = SDPOLossFn(loss_config)

    # Convert the GRPO save state to the SDPO one (same fields). val_reward may
    # be absent when no validation metrics exist.
    sdpo_save_state: SDPOSaveState = {
        "consumed_samples": grpo_save_state.consumed_samples,
        "current_step": grpo_save_state.current_step,
        "current_epoch": grpo_save_state.current_epoch,
        "total_steps": grpo_save_state.total_steps,
        "total_valid_tokens": grpo_save_state.total_valid_tokens,
        "val_reward": getattr(grpo_save_state, "val_reward", -99999999.0),
    }

    return (
        policy,
        policy_generation,
        cluster,
        dataloader,
        val_dataloader,
        loss_fn,
        logger,
        checkpointer,
        sdpo_save_state,
        master_config,
    )


# ============================================================================
# Training loop
# ============================================================================


def _aggregate_loss_metrics(mb_metrics: dict[str, Any]) -> dict[str, float]:
    """Reduce the SDPO loss metrics returned by policy.train().

    The worker divides every per-microbatch metric by num_global_batches and
    sums microbatches within a global batch. That suits additive metrics (loss
    shares): their sum over all entries is the mean over global batches. Token
    averages are logged as "<name>/num" and "<name>/den" pairs and divided
    here, since a per-microbatch mean would be inflated by the number of
    microbatches.
    """
    out: dict[str, float] = {}
    for k, v in mb_metrics.items():
        if "sdpo" not in k:
            continue
        if k.endswith("/den"):
            continue
        if k.endswith("/num"):
            name = k[: -len("/num")]
            den = float(np.sum(mb_metrics[name + "/den"]))
            out[name] = float(np.sum(v)) / den if den > 0 else float("nan")
        elif "_min" in k:
            out[k] = float(np.min(v))
        elif "_max" in k:
            out[k] = float(np.max(v))
        else:
            out[k] = float(np.sum(v))
    return out


def sdpo_train(
    policy: ColocatablePolicyInterface,
    policy_generation: Optional[GenerationInterface],
    dataloader: StatefulDataLoader,
    val_dataloader: Optional[StatefulDataLoader],
    tokenizer: TokenizerType,
    loss_fn: LossFunction,
    task_to_env: dict[str, EnvironmentInterface],
    val_task_to_env: Optional[dict[str, EnvironmentInterface]],
    logger: Logger,
    checkpointer: CheckpointManager,
    sdpo_save_state: SDPOSaveState,
    master_config: MasterConfig,
) -> None:
    """Run SDPO training algorithm."""
    timer = Timer()
    timeout = TimeoutChecker(
        timeout=master_config.checkpointing.checkpoint_must_save_by,
        fit_last_save_time=True,
    )
    timeout.start_iterations()

    NEED_REFIT = True
    if policy_generation is None:
        policy_generation = policy  # type: ignore
        NEED_REFIT = False
    POLICY_GENERATION_STALE = True
    assert policy_generation is not None

    sdpo_cfg = master_config.sdpo
    policy_cfg = master_config.policy

    current_step = sdpo_save_state["current_step"]
    total_steps = sdpo_save_state["total_steps"]
    current_epoch = sdpo_save_state["current_epoch"]
    max_num_steps = sdpo_cfg.max_num_steps
    max_num_epochs = sdpo_cfg.max_num_epochs
    consumed_samples = sdpo_save_state["consumed_samples"]
    total_valid_tokens = sdpo_save_state.get("total_valid_tokens", 0)
    val_at_start = sdpo_cfg.val_at_start
    val_at_end = sdpo_cfg.val_at_end
    val_period = sdpo_cfg.val_period
    colocated_inference = policy_cfg["generation"]["colocated"]["enabled"]

    num_generations = sdpo_cfg.num_generations_per_prompt
    success_threshold = sdpo_cfg.success_reward_threshold
    max_reprompt_len = sdpo_cfg.max_reprompt_len
    topk_logits_k = sdpo_cfg.topk_logits_k
    reprompt_template = sdpo_cfg.reprompt_template
    remove_thinking = sdpo_cfg.remove_thinking_from_demo
    feedback_source = sdpo_cfg.feedback_source
    env_feedback_template = sdpo_cfg.env_feedback_template
    combined_success_template = sdpo_cfg.combined_success_template
    make_div_by = policy_cfg["make_sequence_length_divisible_by"]

    teacher_regularization = sdpo_cfg.teacher_regularization
    teacher_mix_coef = sdpo_cfg.teacher_mix_coef
    if teacher_regularization == "trust_region" and not (0.0 <= teacher_mix_coef < 1.0):
        raise ValueError(
            f"sdpo.teacher_mix_coef must be in [0, 1) for the trust-region teacher "
            f"(1.0 would be the unregularized teacher), got {teacher_mix_coef}"
        )
    if teacher_regularization == "trust_region":
        print(
            f"  ✓ Trust-region teacher: log-probs = lerp(ref, current, {teacher_mix_coef})",
            flush=True,
        )

    # Run initial validation if requested
    if val_at_start and current_step == 0:
        print("\nRunning initial validation...", flush=True)
        if NEED_REFIT and POLICY_GENERATION_STALE:
            refit_policy_generation(policy, policy_generation, colocated_inference)
            POLICY_GENERATION_STALE = False
        else:
            policy_generation.prepare_for_generation()
        val_metrics = _run_validation(
            policy_generation,
            val_dataloader,
            tokenizer,
            val_task_to_env,
            total_steps,
            master_config,
        )
        # Put the generation engine to sleep / reset its prefix cache, as grpo_train
        # does. Without this the engine keeps prompt KV entries computed with
        # earlier weights and reuses them after the next weight refit.
        policy_generation.finish_generation()
        # validate() returns bare keys ("accuracy", "pass_k", ...); log them
        # under the val: prefix that dashboards and checkpointing.metric_name
        # ("val:accuracy") reference.
        logger.log_metrics(
            {f"val:{k}": v for k, v in val_metrics.items()}, step=total_steps
        )

    while current_epoch < max_num_epochs and total_steps < max_num_steps:
        print(f"\n{'=' * 25} Epoch {current_epoch + 1}/{max_num_epochs} {'=' * 25}")

        for batch in dataloader:
            metrics: dict[str, Any] = {}

            print(
                f"\n{'=' * 25} Step {current_step + 1} {'=' * 25}",
                flush=True,
            )
            maybe_gpu_profile_step(policy, total_steps + 1)
            val_metrics = None

            with timer.time("total_step_time"):
                # ── Prepare batch ────────────────────────────────────────────
                print("Preparing batch...", flush=True)
                with timer.time("data_processing"):
                    repeated_batch: BatchedDataDict[DatumSpec] = (
                        batch.repeat_interleave(num_generations)
                    )

                # ── Generate responses ───────────────────────────────────────
                print(
                    f"Generating responses (batch size {repeated_batch.size})...",
                    flush=True,
                )
                with timer.time("prepare_for_generation/total"):
                    if NEED_REFIT and POLICY_GENERATION_STALE:
                        refit_policy_generation(
                            policy, policy_generation, colocated_inference
                        )
                        POLICY_GENERATION_STALE = False
                    else:
                        if colocated_inference:
                            policy.offload_after_refit()
                        policy_generation.prepare_for_generation()

                with timer.time("generation"):
                    if should_use_async_rollouts(master_config.policy["generation"]):
                        repeated_batch, rollout_metrics = run_async_multi_turn_rollout(
                            policy_generation=policy_generation,
                            input_batch=repeated_batch,
                            tokenizer=tokenizer,
                            task_to_env=task_to_env,
                            max_seq_len=policy_cfg["max_total_sequence_length"],
                            max_rollout_turns=sdpo_cfg.max_rollout_turns,
                            greedy=False,
                        )
                    else:
                        repeated_batch, rollout_metrics = run_multi_turn_rollout(
                            policy_generation=policy_generation,
                            input_batch=repeated_batch,
                            tokenizer=tokenizer,
                            task_to_env=task_to_env,
                            max_seq_len=policy_cfg["max_total_sequence_length"],
                            max_rollout_turns=sdpo_cfg.max_rollout_turns,
                            greedy=False,
                        )

                # Put the generation engine to sleep / reset its prefix cache, as grpo_train
                # does. Without this the engine keeps prompt KV entries computed with
                # earlier weights and reuses them after the next weight refit.
                policy_generation.finish_generation()

                metrics.update(rollout_metrics)

                # ── Evaluate rewards ─────────────────────────────────────────
                rewards = repeated_batch["total_reward"]  # [B]

                # ── Build training data (student) ────────────────────────────
                with timer.time("data_processing"):
                    for i, message_log in enumerate(repeated_batch["message_log"]):
                        for j, message in enumerate(message_log):
                            if message["role"] == "assistant":
                                message["token_loss_mask"] = torch.ones_like(
                                    message["token_ids"]
                                )
                            else:
                                message["token_loss_mask"] = torch.zeros_like(
                                    message["token_ids"]
                                )
                            if "generation_logprobs" not in message:
                                message["generation_logprobs"] = torch.zeros_like(
                                    message["token_ids"], dtype=torch.float32
                                )

                    flat_messages, input_lengths = batched_message_log_to_flat_message(
                        repeated_batch["message_log"],
                        pad_value_dict={"token_ids": tokenizer.pad_token_id},
                        make_sequence_length_divisible_by=make_div_by,
                    )

                    train_data = BatchedDataDict(
                        {
                            "input_ids": flat_messages["token_ids"],
                            "input_lengths": input_lengths,
                            "generation_logprobs": flat_messages["generation_logprobs"],
                            "token_mask": flat_messages["token_loss_mask"],
                            "sample_mask": torch.ones(
                                repeated_batch.size, dtype=torch.float32
                            ),
                        }
                    )
                    train_data.to("cpu")

                # ── Build teacher inputs ─────────────────────────────────────
                print("Building SDPO teacher inputs...", flush=True)
                with timer.time("teacher_input_construction"):
                    teacher_data, sdpo_mask = build_sdpo_teacher_data(
                        message_logs=repeated_batch["message_log"],
                        rewards=rewards,
                        num_generations=num_generations,
                        tokenizer=tokenizer,
                        success_reward_threshold=success_threshold,
                        reprompt_template=reprompt_template,
                        remove_thinking_from_demo=remove_thinking,
                        max_reprompt_len=max_reprompt_len,
                        pad_token_id=tokenizer.pad_token_id,
                        make_seq_len_divisible_by=make_div_by,
                        feedback_source=feedback_source,
                        env_feedback_template=env_feedback_template,
                        combined_success_template=combined_success_template,
                        max_total_sequence_length=policy_cfg[
                            "max_total_sequence_length"
                        ],
                    )
                    teacher_data.to("cpu")
                    # Not a model input: keep it out of the teacher forward.
                    teacher_too_long = teacher_data.pop("teacher_too_long")

                frac_with_demo = sdpo_mask.float().mean().item()
                metrics["sdpo/frac_with_demo_pre_train"] = frac_with_demo
                metrics["sdpo/frac_teacher_too_long"] = (
                    teacher_too_long.float().mean().item()
                )
                if teacher_too_long.any():
                    print(
                        f"  SDPO: {int(teacher_too_long.sum())} teacher sequences exceed "
                        f"max_total_sequence_length "
                        f"({policy_cfg['max_total_sequence_length']}); those samples "
                        "get no distillation signal this step.",
                        flush=True,
                    )
                print(
                    f"  SDPO: {sdpo_mask.sum().item()}/{len(sdpo_mask)} samples "
                    f"have demonstrations ({100 * frac_with_demo:.1f}%)",
                    flush=True,
                )

                # ── Print sample rollouts with their teacher prompts ──────────
                log_every = sdpo_cfg.log_sample_every_n_steps
                if log_every > 0 and ((total_steps + 1) % log_every == 0):
                    _print_teacher_samples(
                        step=total_steps + 1,
                        message_logs=repeated_batch["message_log"],
                        rewards=rewards,
                        success_threshold=success_threshold,
                        teacher_data=teacher_data,
                        sdpo_mask=sdpo_mask,
                        tokenizer=tokenizer,
                        max_chars=sdpo_cfg.log_sample_max_chars,
                    )

                train_data["sdpo_mask"] = sdpo_mask.float()

                # Shuffle the step's rollouts, so that each optimizer update
                # mixes rollouts of several questions.
                shuffle_gen = torch.Generator().manual_seed(
                    int(sdpo_cfg.seed) + total_steps
                )
                shuffle_perm = torch.randperm(
                    train_data["input_ids"].shape[0], generator=shuffle_gen
                )
                train_data = train_data.select_indices(shuffle_perm)
                teacher_data = teacher_data.select_indices(shuffle_perm)

                # ── Train ────────────────────────────────────────────────────
                # One policy.train() call per optimizer update. Before each,
                # the student's top-k ids and the teacher targets are
                # recomputed from the weights the previous update left.
                print("Training policy (SDPO)...", flush=True)
                POLICY_GENERATION_STALE = True
                update_size = policy_cfg["train_global_batch_size"]
                num_rollouts = train_data["input_ids"].shape[0]
                train_results = {"loss": [], "grad_norm": [], "all_mb_metrics": {}}
                for start in range(0, num_rollouts - update_size + 1, update_size):
                    chunk = train_data.slice(start, start + update_size)
                    teacher_chunk = teacher_data.slice(start, start + update_size)
                    with timer.time("teacher_targets"):
                        policy.prepare_for_lp_inference(keep_train_buffers=start > 0)
                        (
                            chunk["teacher_topk_logits"],
                            chunk["teacher_topk_indices"],
                        ) = compute_teacher_targets(
                            policy,
                            chunk,
                            teacher_chunk,
                            topk_logits_k=topk_logits_k,
                            teacher_regularization=teacher_regularization,
                            teacher_mix_coef=teacher_mix_coef,
                            timer=timer,
                        )
                        policy.prepare_for_training()
                    with timer.time("policy_training"):
                        chunk_results = policy.train(chunk, loss_fn, timer=timer)
                    for key in ("loss", "grad_norm"):
                        train_results[key].extend(
                            torch.as_tensor(chunk_results[key]).reshape(-1).tolist()
                        )
                    for key, values in chunk_results["all_mb_metrics"].items():
                        train_results["all_mb_metrics"].setdefault(key, []).extend(
                            values
                        )
                    del chunk, teacher_chunk
                del teacher_data

                # ── Metrics & logging ────────────────────────────────────────
                # train_results["loss"] / ["grad_norm"] are per-GLOBAL-BATCH
                # tensors (one entry per optimizer step; 32 entries with
                # train_global_batch_size=8). W&B renders a list-valued metric
                # as NaN in charts, so reduce to the mean scalar.
                def _to_scalar(v: Any) -> float:
                    if v is None:
                        return float("nan")
                    t = torch.as_tensor(v, dtype=torch.float32)
                    return t.float().mean().item()

                metrics["train/loss"] = _to_scalar(train_results.get("loss"))
                metrics["train/grad_norm"] = _to_scalar(train_results.get("grad_norm"))
                metrics["train/mean_reward"] = rewards.mean().item()
                metrics["train/success_fraction"] = (
                    (rewards >= success_threshold).float().mean().item()
                )

                metrics.update(
                    _aggregate_loss_metrics(train_results.get("all_mb_metrics", {}))
                )

                num_valid_tokens = int(
                    (train_data["token_mask"] * train_data["sample_mask"].unsqueeze(-1))
                    .sum()
                    .item()
                )
                total_valid_tokens += num_valid_tokens
                metrics["train/num_valid_tokens"] = num_valid_tokens
                metrics["train/total_valid_tokens"] = total_valid_tokens
                consumed_samples += repeated_batch.size
                metrics["train/consumed_samples"] = consumed_samples

                # ── Validation ───────────────────────────────────────────────
                is_last_step = (total_steps + 1 >= max_num_steps) or (
                    (current_epoch + 1 == max_num_epochs)
                    and (current_step + 1 == len(dataloader))
                )

                if (val_period > 0 and (total_steps + 1) % val_period == 0) or (
                    val_at_end and is_last_step
                ):
                    if NEED_REFIT and POLICY_GENERATION_STALE:
                        refit_policy_generation(
                            policy, policy_generation, colocated_inference
                        )
                        POLICY_GENERATION_STALE = False
                    val_metrics = _run_validation(
                        policy_generation,
                        val_dataloader,
                        tokenizer,
                        val_task_to_env,
                        total_steps,
                        master_config,
                    )
                    # Put the generation engine to sleep / reset its prefix cache, as grpo_train
                    # does. Without this the engine keeps prompt KV entries computed with
                    # earlier weights and reuses them after the next weight refit.
                    policy_generation.finish_generation()
                    # validate() returns bare keys ("accuracy", "pass_k", ...).
                    # Keep val_metrics bare for the checkpoint metric lookup
                    # below (it splits "val:accuracy" and looks up "accuracy"),
                    # but log under the val: prefix that dashboards reference.
                    metrics.update({f"val:{k}": v for k, v in val_metrics.items()})

                    # Update best val reward in save state
                    if "accuracy" in val_metrics:
                        sdpo_save_state["val_reward"] = max(
                            sdpo_save_state.get("val_reward", -1e9),
                            val_metrics["accuracy"],
                        )

                # Log
                logger.log_metrics(metrics, step=total_steps + 1)

                # ── Checkpoint ───────────────────────────────────────────────
                current_step += 1
                total_steps += 1
                sdpo_save_state.update(
                    {
                        "current_step": current_step,
                        "total_steps": total_steps,
                        "current_epoch": current_epoch,
                        "consumed_samples": consumed_samples,
                        "total_valid_tokens": total_valid_tokens,
                    }
                )

                timeout.mark_iteration()
                should_save_by_step = (
                    is_last_step
                    or total_steps % master_config.checkpointing.save_period == 0
                )
                should_save_by_timeout = timeout.check_save()

                if master_config.checkpointing.enabled and (
                    should_save_by_step or should_save_by_timeout
                ):
                    policy.prepare_for_training()

                    # Track metric for top-k checkpointing
                    full_metric_name = master_config.checkpointing.metric_name
                    if ":" in full_metric_name:
                        prefix, metric_name = full_metric_name.split(":", 1)
                        metrics_source = metrics if prefix == "train" else val_metrics
                        if metrics_source and metric_name in metrics_source:
                            sdpo_save_state[full_metric_name] = metrics_source[
                                metric_name
                            ]

                    print(f"Saving checkpoint for step {total_steps}...", flush=True)
                    checkpoint_path = checkpointer.init_tmp_checkpoint(
                        total_steps, sdpo_save_state, master_config
                    )
                    policy.save_checkpoint(
                        weights_path=os.path.join(checkpoint_path, "policy", "weights"),
                        optimizer_path=(
                            os.path.join(checkpoint_path, "policy", "optimizer")
                            if checkpointer.save_optimizer
                            else None
                        ),
                        tokenizer_path=os.path.join(
                            checkpoint_path, "policy", "tokenizer"
                        ),
                        is_final_checkpoint=is_last_step or should_save_by_timeout,
                    )
                    save_dataloader_state(dataloader.state_dict(), checkpoint_path)
                    # Synchronous finalize: wait for any async weight write
                    # (Megatron async_save) before the directory rename.
                    policy.finalize_async_save()
                    checkpointer.finalize_checkpoint(checkpoint_path)

                if should_save_by_timeout:
                    print("Timeout reached, stopping training early.", flush=True)
                    return

                if total_steps >= max_num_steps:
                    break

        current_epoch += 1
        current_step = 0
        sdpo_save_state["current_epoch"] = current_epoch
        sdpo_save_state["current_step"] = 0

    print("SDPO training complete.", flush=True)
