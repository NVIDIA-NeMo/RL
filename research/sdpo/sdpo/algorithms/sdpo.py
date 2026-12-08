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
"""Self-Distilled Policy Optimization (SDPO).

Reference: Hübotter et al. (2026) "Reinforcement Learning via Self-Distillation"
           arXiv:2601.20802

This module implements SDPO on NeMo-RL.  The key idea is:
 - Roll out the policy (same as GRPO).
 - For each prompt group find successful responses (reward >= threshold).
 - For every sample build a "teacher" input: original prompt prepended with a
   successful demonstration.  If no demonstration is available the sample is
   excluded from the distillation loss.
 - Compute teacher top-k logits (current model, enriched context) and align
   them to the student sequence positions.
 - Train with logit-level KL distillation (SDPOLossFn) summed
   over the response tokens, with an optional tail-correction term for vocab
   outside the top-k.
"""

import os
import re
from typing import Any, NotRequired, Optional, TypedDict, TypeVar, Union

import numpy as np
import torch
from pydantic import BaseModel
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from nemo_rl.algorithms.advantage_estimator import (
    AdvEstimatorConfig,
    GRPOAdvantageEstimator,
)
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
from sdpo.algorithms.loss import (
    SDPOHybridLossConfig,
    SDPOHybridLossFn,
    SDPOLossConfig,
    SDPOLossFn,
)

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

# Combined teacher template for failed code rollouts:
# peer-rollout demo AND env feedback. Placeholders: {prompt}, {solution},
# {environment_output}.
_DEFAULT_COMBINED_TEMPLATE = (
    "{prompt}\n\n"
    "Correct solution:\n\n{solution}\n\n"
    "The following is feedback from your unsuccessful earlier attempt:\n\n"
    "{environment_output}\n\n"
    "Correctly solve the original question."
)

# Combined teacher template for *successful* rollouts: peer demo only, no env
# feedback line (the attempt didn't fail). Placeholders: {prompt}, {solution}.
_DEFAULT_COMBINED_SUCCESS_TEMPLATE = (
    "{prompt}\n\n"
    "Correct solution:\n\n{solution}\n\n"
    "Correctly solve the original question."
)


class SDPOConfig(TypedDict):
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
    # Rollouts per validation prompt (paper Table 12 §4 uses 4); val:accuracy
    # averages over all of them. Default 1.
    val_num_generations_per_prompt: NotRequired[int]
    # SDPO-specific
    success_reward_threshold: float  # reward >= this counts as "successful"
    max_reprompt_len: int  # max tokens in teacher prompt
    topk_logits_k: int  # K in top-k logit distillation
    # Teacher regularization (paper §2.3; reference repo's TrustRegionTeacher).
    # "none" (default): teacher = current policy conditioned on feedback —
    #   paper Table 4 shows this eventually diverges.
    # "trust_region": teacher logits = lerp(ref, current, teacher_mix_coef)
    #   at the distillation top-k indices (see topk_source), where ref is the
    #   frozen init policy. Blending the target toward init denies
    #   self-amplifying drift a self-consistent teacher without penalizing
    #   genuine improvement.
    teacher_regularization: NotRequired[str]
    # Paper A.2 Eq. 10's alpha: weight of the CURRENT policy in the lerp
    # (0 = pure init teacher, 1 = unregularized). Paper Table 4 uses 0.01
    # (the default). Lerping raw logits instead of Eq. 10's log-probs is
    # equivalent: the difference is a per-position additive constant that
    # cancels under the loss's top-k log_softmax renormalization.
    # Only read when teacher_regularization="trust_region".
    teacher_mix_coef: NotRequired[float]
    # Which distribution's top-k defines the K distillation indices.
    # "teacher" (default): the teacher's own top-k, computed in the teacher
    #   forward. For reverse KL this drops exactly the tokens where the
    #   student keeps mass the teacher wants suppressed.
    # "student" (paper §2.2): the current policy's top-k on the STUDENT input;
    #   the teacher (and trust-region reference) logits are gathered at those
    #   indices via the gather-at-indices mode. Costs one extra no-grad
    #   student forward per rollout step; requires the Automodel backend.
    topk_source: NotRequired[str]
    reprompt_template: NotRequired[str]  # uses {prompt} and {solution} placeholders
    remove_thinking_from_demo: NotRequired[bool]  # strip <think>…</think> from demos
    # "peer_rollout" (default): teacher conditions on a successful peer rollout.
    # "env_feedback": teacher conditions on the failed attempt's env feedback.
    # "combined": peer rollout + env feedback together
    #   (failed rollouts) and peer rollout alone (successful rollouts).
    feedback_source: NotRequired[str]
    env_feedback_template: NotRequired[
        str
    ]  # placeholders: {prompt}, {environment_output}
    combined_template: NotRequired[
        str
    ]  # placeholders: {prompt}, {solution}, {environment_output}
    combined_success_template: NotRequired[str]  # placeholders: {prompt}, {solution}
    # True (default; reference `dont_reprompt_on_self_success`): a successful
    # rollout is never shown its own response as the demonstration. It gets
    # another successful rollout of its group, or no teacher when it is the
    # only success. A teacher that sees the rollout's own answer copies it,
    # which only sharpens the student onto its own sample.
    dont_reprompt_on_self_success: NotRequired[bool]
    # "combined" mode only. True (reference
    # `environment_feedback_only_without_solution`): a failed rollout gets the
    # environment output only when its group has no successful rollout;
    # otherwise the teacher sees the solution alone. False (default): solution
    # and environment output together (the paper's template text).
    env_feedback_only_without_solution: NotRequired[bool]
    # True: shuffle the step's rollouts before they are split into
    # mini-batches, so each optimizer update mixes rollouts of several
    # questions (the reference implementation's balance_batch has this
    # effect). False (default): each update holds the rollouts of one question.
    shuffle_rollouts_across_prompts: NotRequired[bool]
    # True: recompute the student top-k indices and the teacher targets before
    # every optimizer update, from the weights at that point (the reference
    # implementation runs the teacher forward inside each update). False
    # (default): compute them once per rollout step, before the first update.
    refresh_teacher_every_update: NotRequired[bool]
    # Trust-region anchor to the frozen-init policy: adds
    # beta * KL(student || ref) to the loss summed over response positions.
    # 0 disables (no ref-policy forward pass; ref model is not initialized).
    reference_policy_kl_penalty: NotRequired[float]  # beta; default 0.0
    reference_policy_kl_type: NotRequired[
        str
    ]  # "k1" | "k2" | "k3" (Schulman); default "k3"
    # Per-step env-feedback sample logging.
    # 0 = never log samples; 1 = every step; N = every N steps.
    log_sample_every_n_steps: NotRequired[int]
    log_sample_max_chars: NotRequired[int]
    # Advantage estimator config for the SDPO+GRPO hybrid. Only
    # used when loss_fn carries grpo_weight. Keys: name ("grpo"),
    # use_leave_one_out_baseline (bool), normalize_rewards (bool). Defaults to a
    # leave-one-out, reward-normalized GRPO estimator.
    adv_estimator: NotRequired[dict[str, Any]]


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
    # SDPOLossConfig for pure SDPO; SDPOHybridLossConfig (carrying grpo_weight,
    # nested sdpo/grpo blocks) for the SDPO+GRPO hybrid. The two are disambiguated
    # by their required fields (success_reward_threshold vs grpo_weight).
    loss_fn: Union[SDPOLossConfig, SDPOHybridLossConfig]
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
    dont_reprompt_on_self_success: bool,
    remove_thinking_from_demo: bool,
) -> Optional[str]:
    """Response of the first successful rollout in the group usable as a demo.

    ``success_indices`` and ``sample_index`` are positions within the group.
    With ``dont_reprompt_on_self_success`` the rollout's own response is
    skipped, so a group's only success gets no demonstration.
    """
    for demo_idx in success_indices:
        if dont_reprompt_on_self_success and demo_idx == sample_index:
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
    combined_template: str,
    combined_success_template: str,
    peer_demo: Optional[str],
    env_feedback: Optional[str],
    env_feedback_only_without_solution: bool,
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
            if env_feedback_only_without_solution:
                return combined_success_template, {"solution": peer_demo}
            return combined_template, {
                "solution": peer_demo,
                "environment_output": env_feedback,
            }
        elif env_feedback is not None:
            return env_feedback_template, {"environment_output": env_feedback}
        elif peer_demo is not None:
            return reprompt_template, {"solution": peer_demo}
    return None, {}


def _render_teacher_prompt_for_logging(
    msg_log: list,
    tpl: Optional[str],
    tpl_kwargs: dict[str, str],
) -> str:
    """Render the teacher template `build_sdpo_teacher_data` used, for logging."""
    original_prompt = ""
    for m in msg_log:
        if m.get("role") == "user":
            original_prompt = str(m.get("content", ""))
            break

    if tpl is None:
        return "<no teacher signal for this sample>"
    return tpl.format(prompt=original_prompt, **tpl_kwargs)


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + f"\n...[truncated {len(text) - max_chars} chars]"


def _log_env_feedback_sample(
    *,
    step: int,
    message_logs: list,
    rewards: torch.Tensor,
    success_threshold: float,
    num_generations: int,
    feedback_source: str,
    reprompt_template: str,
    env_feedback_template: str,
    combined_template: str,
    combined_success_template: str,
    max_chars: int,
    metrics: dict,
    dont_reprompt_on_self_success: bool = True,
    env_feedback_only_without_solution: bool = False,
    remove_thinking_from_demo: bool = False,
) -> None:
    """Pick one fail + one pass sample and dump response/env-feedback/teacher-prompt.

    Writes a greppable block to stdout and (when wandb is available) attaches a
    wandb.Table to ``metrics["sdpo/samples"]`` so the dump is browsable per step
    in the W&B UI.
    """
    B = len(message_logs)
    fail_idx: Optional[int] = None
    pass_idx: Optional[int] = None
    for i in range(B):
        r = rewards[i].item()
        if r >= success_threshold and pass_idx is None:
            pass_idx = i
        elif r < success_threshold and fail_idx is None:
            fail_idx = i
        if pass_idx is not None and fail_idx is not None:
            break

    rows: list[list] = []
    for kind, idx in [("fail", fail_idx), ("pass", pass_idx)]:
        if idx is None:
            continue
        msg_log = message_logs[idx]
        reward = rewards[idx].item()
        sample_failed = reward < success_threshold
        response = _extract_last_assistant_content(msg_log)
        env_feedback = _extract_environment_output(msg_log)

        # Same demo and template choice as build_sdpo_teacher_data.
        group_start = (idx // num_generations) * num_generations
        success_indices = [
            g
            for g in range(num_generations)
            if rewards[group_start + g].item() >= success_threshold
        ]
        peer_demo: Optional[str] = None
        if feedback_source in ("peer_rollout", "combined"):
            peer_demo = _find_peer_demo(
                message_logs[group_start : group_start + num_generations],
                success_indices,
                idx - group_start,
                dont_reprompt_on_self_success,
                remove_thinking_from_demo,
            )
        tpl, tpl_kwargs = _select_teacher_template(
            sample_failed=sample_failed,
            feedback_source=feedback_source,
            reprompt_template=reprompt_template,
            env_feedback_template=env_feedback_template,
            combined_template=combined_template,
            combined_success_template=combined_success_template,
            peer_demo=peer_demo,
            env_feedback=env_feedback if sample_failed else None,
            env_feedback_only_without_solution=env_feedback_only_without_solution,
        )
        teacher_prompt = _render_teacher_prompt_for_logging(msg_log, tpl, tpl_kwargs)

        resp_t = _truncate(response, max_chars)
        fb_t = _truncate(env_feedback or "<no env feedback>", max_chars)
        tp_t = _truncate(teacher_prompt, max_chars)

        print(
            f"\n========== SDPO SAMPLE step={step} kind={kind} idx={idx} reward={reward:.2f} ==========",
            flush=True,
        )
        print(f"--- MODEL RESPONSE ---\n{resp_t}", flush=True)
        print(f"--- ENV FEEDBACK ---\n{fb_t}", flush=True)
        print(f"--- TEACHER PROMPT ---\n{tp_t}", flush=True)
        print("=" * 70, flush=True)

        rows.append([step, kind, reward, resp_t, fb_t, tp_t])

    if rows:
        try:
            import wandb

            metrics["sdpo/samples"] = wandb.Table(
                columns=[
                    "step",
                    "kind",
                    "reward",
                    "response",
                    "env_feedback",
                    "teacher_prompt",
                ],
                data=rows,
            )
        except ImportError:
            pass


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

    ``math_data_processor``, ``math_hf_data_processor`` and
    ``multichoice_qa_processor`` store the chat-templated prompt (system
    prompt and generation prompt included) as the single user turn's content;
    ``eval.py`` sends that content to generation as-is. Applying the chat
    template to it again nests the chat markers and puts the feedback after an
    assistant marker. Here the feedback is inserted into the rendered prompt,
    before the end-of-user-turn suffix, which also keeps the system prompt.

    Returns None when the prompt is not pre-rendered (raw user text, as from
    ``livecodebench_processor``); the caller then applies the chat template.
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
    success_reward_threshold: float = 1.0,
    reprompt_template: str = _DEFAULT_REPROMPT_TEMPLATE,
    remove_thinking_from_demo: bool = False,
    max_reprompt_len: int = 8192,
    pad_token_id: int = 0,
    make_seq_len_divisible_by: int = 1,
    feedback_source: str = "peer_rollout",
    env_feedback_template: str = _DEFAULT_ENV_FEEDBACK_TEMPLATE,
    combined_template: str = _DEFAULT_COMBINED_TEMPLATE,
    combined_success_template: str = _DEFAULT_COMBINED_SUCCESS_TEMPLATE,
    max_total_sequence_length: Optional[int] = None,
    dont_reprompt_on_self_success: bool = True,
    env_feedback_only_without_solution: bool = False,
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

    - ``"combined"``: Failed rollouts get a teacher
      conditioned on BOTH a successful peer rollout AND this attempt's env
      feedback (``combined_template``). Successful rollouts get a teacher
      conditioned on a successful peer rollout alone
      (``combined_success_template``). Falls back to env-only or peer-only
      when one piece is missing. With
      ``env_feedback_only_without_solution`` a failed rollout whose group
      has a success gets the solution alone.

    With ``dont_reprompt_on_self_success`` (default) the demonstration is
    always another rollout's response; a group's only successful rollout
    then has no demonstration and gets no teacher.

    Both modes build the teacher input as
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
                    dont_reprompt_on_self_success,
                    remove_thinking_from_demo,
                )

            if feedback_source in ("env_feedback", "combined") and sample_failed:
                env_feedback = _extract_environment_output(msg_log)

            tpl, tpl_kwargs = _select_teacher_template(
                sample_failed=sample_failed,
                feedback_source=feedback_source,
                reprompt_template=reprompt_template,
                env_feedback_template=env_feedback_template,
                combined_template=combined_template,
                combined_success_template=combined_success_template,
                peer_demo=peer_demo,
                env_feedback=env_feedback,
                env_feedback_only_without_solution=env_feedback_only_without_solution,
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
    student's top-k (paper §2.2), and ``align_teacher_topk`` maps the gathered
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
    topk_source: str,
    topk_logits_k: int,
    tail_buckets: bool,
    teacher_regularization: str,
    teacher_mix_coef: float,
    timer: Timer,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distillation targets for ``train_data`` under the policy's current weights.

    Runs the student top-k forward (when ``topk_source == "student"``), the
    teacher forward, the trust-region blend with the frozen init policy, and
    the alignment to student positions. The policy must be in logprob-inference
    mode.

    Returns:
        (teacher_topk_logits, teacher_topk_indices), aligned to the student
        sequence positions of ``train_data``.
    """
    teacher_inputs = BatchedDataDict(
        {
            "input_ids": teacher_data["input_ids"],
            "input_lengths": teacher_data["input_lengths"],
        }
    )

    # ── Token ids to distil over ─────────────────────────────────
    # Paper §2.2: "only computing the top-K logits of the student and the
    # corresponding logits of the teacher". With reverse KL the student's
    # top-k is exactly where the student has mass, which is where the
    # gradient needs the teacher. "teacher" keeps the teacher's own top-k.
    teacher_values: Optional[torch.Tensor] = None
    if topk_source == "student":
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
    else:
        print("Computing teacher top-k logits...", flush=True)
        with timer.time("teacher_topk_logits"):
            teacher_topk = policy.get_topk_logits(
                teacher_data, k=topk_logits_k, timer=timer
            )
            teacher_indices = teacher_topk["topk_indices"].to(torch.long)
            teacher_values = teacher_topk["topk_logits"].to(torch.float32)

    # ── Teacher values at those ids ──────────────────────────────
    # K+1 tail buckets need full-vocabulary log-probs, so that the remainder
    # bucket 1 - sum(p) is meaningful downstream. get_topk_logits returns no
    # logsumexp, so teacher-selected ids with tail buckets cost one more
    # teacher forward.
    if teacher_values is None or tail_buckets:
        print("Computing teacher logits at the distillation indices...", flush=True)
        with timer.time("teacher_logits_at_indices"):
            teacher_values = _distillation_values(
                policy.get_logits_at_indices(
                    teacher_inputs,
                    teacher_indices,
                    timer=timer,
                    return_logsumexp=tail_buckets,
                ),
                full_vocab_logprobs=tail_buckets,
            )

    # ── Trust-region teacher (paper §2.3; reference repo's
    # TrustRegionTeacher). Blend the frozen init policy, evaluated at the
    # same ids, into the distillation target so the teacher cannot follow
    # the student into self-amplifying drift.
    # Legacy tail: lerp raw logits (equivalent to Eq. 10 under the loss's
    # top-k renormalization). K+1 buckets: lerp log-probs, exactly Eq. 10's
    # unnormalized geometric mixture; its missing normalizer Z <= 1 lands in
    # the teacher's remainder bucket, keeping a valid categorical.
    if teacher_regularization == "trust_region":
        print("Computing trust-region reference teacher logits...", flush=True)
        with timer.time("teacher_trust_region_ref_logits"):
            reference_values = _distillation_values(
                policy.get_reference_policy_logits_at_indices(
                    teacher_inputs,
                    teacher_indices,
                    timer=timer,
                    return_logsumexp=tail_buckets,
                ),
                full_vocab_logprobs=tail_buckets,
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


def _distillation_values(
    logits_at_indices: BatchedDataDict[Any], *, full_vocab_logprobs: bool
) -> torch.Tensor:
    """The values a distillation target is built from, as float32.

    Raw logits at the ids, or with ``full_vocab_logprobs`` log-probabilities
    over the full vocabulary (logits minus the full-vocabulary logsumexp).
    """
    values = logits_at_indices["logits"].to(torch.float32)
    if full_vocab_logprobs:
        values = values - logits_at_indices["logsumexp"].to(torch.float32).unsqueeze(-1)
    return values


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
                max_val_samples=sdpo_cfg["max_val_samples"],
                val_batch_size=sdpo_cfg["val_batch_size"],
                max_rollout_turns=sdpo_cfg["max_rollout_turns"],
                val_num_generations_per_prompt=sdpo_cfg.get(
                    "val_num_generations_per_prompt", 1
                ),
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

    # Build a GRPO-compatible master config by mapping shared fields.
    # grpo.setup only reads grpo_config for: num_prompts_per_step,
    # num_generations_per_prompt, max_num_steps, max_num_epochs, seed,
    # val_period, val_batch_size, val_at_start, val_at_end, max_val_samples,
    # max_rollout_turns, and a handful of optional flags.
    grpo_config_stub = {
        "num_prompts_per_step": sdpo_config["num_prompts_per_step"],
        "num_generations_per_prompt": sdpo_config["num_generations_per_prompt"],
        "max_rollout_turns": sdpo_config["max_rollout_turns"],
        "max_num_epochs": sdpo_config["max_num_epochs"],
        "max_num_steps": sdpo_config["max_num_steps"],
        "val_period": sdpo_config["val_period"],
        "val_batch_size": sdpo_config["val_batch_size"],
        "val_at_start": sdpo_config["val_at_start"],
        "val_at_end": sdpo_config["val_at_end"],
        "max_val_samples": sdpo_config["max_val_samples"],
        "val_num_generations_per_prompt": sdpo_config.get(
            "val_num_generations_per_prompt", 1
        ),
        "seed": sdpo_config["seed"],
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

    # GRPO loss_fn stub. grpo.setup builds ClippedPGLossFn from it (which we
    # discard) — but since the main merge it ALSO derives
    # init_reference_model from this stub's reference_policy_kl_penalty
    # (grpo.py: `init_reference_model = loss_config.reference_policy_kl_penalty
    # > 0`). Hard-coding 0.0 meant the worker never snapshotted reference
    # weights, and any SDPO run with its own KL anchor died at
    # get_reference_policy_logprobs with reference_model_state_dict=None.
    # Derive the effective penalty from the ACTUAL loss config so the worker
    # loads the reference model iff some leg needs it.
    if isinstance(loss_config, SDPOHybridLossConfig):
        _ref_kl_penalty = max(
            float(getattr(loss_config.sdpo, "reference_policy_kl_penalty", 0.0) or 0.0),
            float(getattr(loss_config.grpo, "reference_policy_kl_penalty", 0.0) or 0.0),
        )
    else:
        _ref_kl_penalty = float(
            getattr(loss_config, "reference_policy_kl_penalty", 0.0) or 0.0
        )
    # The trust-region teacher needs the frozen reference weights snapshotted
    # even when no ref-KL penalty is configured. grpo.setup loads the
    # reference model iff this stub's penalty > 0, so nudge it with an
    # epsilon nothing else reads: sdpo_train derives need_ref_logprobs from
    # the ACTUAL loss config, not this stub.
    if (
        sdpo_config.get("teacher_regularization", "none") == "trust_region"
        and _ref_kl_penalty == 0.0
    ):
        _ref_kl_penalty = 1e-12
    # grpo.setup asserts that skip_reference_policy_logprobs_calculation=True
    # is only combined with penalty == 0, so keep the stub flag consistent.
    # The flag only gates grpo's OWN train loop, which SDPO never runs —
    # sdpo_train computes prev/reference logprobs itself.
    grpo_config_stub["skip_reference_policy_logprobs_calculation"] = (
        _ref_kl_penalty == 0.0
    )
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

    # grpo.setup reads everything by attribute (master_config.policy, .loss_fn,
    # .grpo, ...) and calls master_config.model_dump(), so it needs a Pydantic
    # model, not a dict. model_copy gives a MasterConfig carrying the original
    # policy/env/data/logger/cluster/checkpointing plus the injected GRPO blocks.
    # The grpo block must be a GRPOConfig model: since the main merge, grpo.setup
    # reads it by attribute too (e.g. grpo_config.val_num_generations_per_prompt,
    # grpo_config.adv_estimator.name) — model_copy(update=...) does NOT validate
    # or coerce, so passing the raw stub dict crashes there. Constructing
    # GRPOConfig also coerces the nested async_grpo/reward_*/adv_estimator dicts
    # into their models and fills new-required fields from defaults. loss_fn must
    # be a ClippedPGLossConfig model because grpo.setup reads
    # loss_config.force_on_policy_ratio / ClippedPGLossFn(cfg).
    # grpo.setup's complete attribute surface on master_config (grep-verified:
    # `master_config\.[a-z_]+` over grpo.py) is: policy, loss_fn, env, data,
    # grpo, logger, cluster, checkpointing, reward_penalties, data_plane,
    # on_policy_distillation, telemetry. The
    # SDPO MasterConfig carries the first eight; the last two are grpo-only
    # fields with defaults, injected here so attribute access doesn't die on
    # the duck-typed copy. If a future main merge adds another
    # `master_config.<field>` read to grpo.setup, extend this update dict.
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

    # Replace GRPO loss with SDPO loss (or the SDPO+GRPO hybrid when the
    # loss_fn config is the hybrid variant carrying grpo_weight).
    if isinstance(loss_config, SDPOHybridLossConfig):
        loss_fn: LossFunction = SDPOHybridLossFn(loss_config)
    else:
        loss_fn = SDPOLossFn(loss_config)

    # Convert grpo save state to sdpo save state (same fields). GRPOSaveState
    # is a dataclass since the main merge (was a TypedDict), so read by
    # attribute; getattr keeps the old .get() default for val_reward, which
    # the class comment says may be absent when no validation metrics exist.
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
    """Reduce the SDPO / hybrid / GRPO loss metrics returned by policy.train().

    The worker divides every per-microbatch metric by num_global_batches and
    sums microbatches within a global batch. That suits additive metrics (loss
    shares): their sum over all entries is the mean over global batches. Token
    averages are logged as "<name>/num" and "<name>/den" pairs and divided
    here, since a per-microbatch mean would be inflated by the number of
    microbatches.
    """
    out: dict[str, float] = {}
    for k, v in mb_metrics.items():
        if not ("sdpo" in k or "hybrid" in k or k.startswith("grpo/")):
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
    max_num_steps = sdpo_cfg["max_num_steps"]
    max_num_epochs = sdpo_cfg["max_num_epochs"]
    consumed_samples = sdpo_save_state["consumed_samples"]
    total_valid_tokens = sdpo_save_state.get("total_valid_tokens", 0)
    val_at_start = sdpo_cfg["val_at_start"]
    val_at_end = sdpo_cfg["val_at_end"]
    val_period = sdpo_cfg["val_period"]
    colocated_inference = policy_cfg["generation"]["colocated"]["enabled"]

    num_generations = sdpo_cfg["num_generations_per_prompt"]
    success_threshold = sdpo_cfg["success_reward_threshold"]
    max_reprompt_len = sdpo_cfg["max_reprompt_len"]
    topk_logits_k = sdpo_cfg["topk_logits_k"]
    reprompt_template = sdpo_cfg.get("reprompt_template", _DEFAULT_REPROMPT_TEMPLATE)
    remove_thinking = sdpo_cfg.get("remove_thinking_from_demo", False)
    feedback_source = sdpo_cfg.get("feedback_source", "peer_rollout")
    env_feedback_template = sdpo_cfg.get(
        "env_feedback_template", _DEFAULT_ENV_FEEDBACK_TEMPLATE
    )
    combined_template = sdpo_cfg.get("combined_template", _DEFAULT_COMBINED_TEMPLATE)
    combined_success_template = sdpo_cfg.get(
        "combined_success_template", _DEFAULT_COMBINED_SUCCESS_TEMPLATE
    )
    make_div_by = policy_cfg.get("make_sequence_length_divisible_by", 1)
    dont_reprompt_on_self_success = sdpo_cfg.get("dont_reprompt_on_self_success", True)
    env_feedback_only_without_solution = sdpo_cfg.get(
        "env_feedback_only_without_solution", False
    )

    teacher_regularization = sdpo_cfg.get("teacher_regularization", "none")
    teacher_mix_coef = float(
        sdpo_cfg.get("teacher_mix_coef", 0.01)
    )  # paper Table 4: alpha = 0.01
    if teacher_regularization not in ("none", "trust_region"):
        raise ValueError(
            f"sdpo.teacher_regularization must be 'none' or 'trust_region', got {teacher_regularization!r}"
        )
    if teacher_regularization == "trust_region" and not (0.0 <= teacher_mix_coef < 1.0):
        raise ValueError(
            f"sdpo.teacher_mix_coef must be in [0, 1) for the trust-region teacher "
            f"(1.0 would be the unregularized teacher), got {teacher_mix_coef}"
        )
    if teacher_regularization == "trust_region":
        print(
            f"  ✓ Trust-region teacher: logits = lerp(ref, current, {teacher_mix_coef})",
            flush=True,
        )

    topk_source = sdpo_cfg.get("topk_source", "teacher")
    refresh_teacher_every_update = bool(
        sdpo_cfg.get("refresh_teacher_every_update", False)
    )
    if topk_source not in ("teacher", "student"):
        raise ValueError(
            f"sdpo.topk_source must be 'teacher' or 'student', got {topk_source!r}"
        )
    if topk_source == "student":
        print(
            "  ✓ Student-selected top-k distillation indices (paper §2.2)",
            flush=True,
        )

    # K+1 tail buckets (paper A.3): the teacher tensor shipped to the loss
    # must hold full-vocabulary log-probs, so the teacher forwards also return
    # the logsumexp and the trust-region mix happens in log-prob space
    # (Eq. 10's geometric mixture; its missing normalizer lands in the tail
    # bucket). Read from the loss fn so config validation lives in one place.
    _sdpo_leg = loss_fn.sdpo_loss if isinstance(loss_fn, SDPOHybridLossFn) else loss_fn
    tail_buckets = _sdpo_leg.full_vocab_topk_logprobs
    if tail_buckets:
        print(
            "  ✓ K+1 tail buckets (paper A.3): teacher shipped as true log-probs",
            flush=True,
        )

    # SDPO+GRPO hybrid: build the GRPO advantage estimator used by
    # the policy-gradient term. Only active when loss_fn is the hybrid.
    is_hybrid = isinstance(loss_fn, SDPOHybridLossFn)
    adv_estimator: Optional[GRPOAdvantageEstimator] = None
    if is_hybrid:
        adv_cfg = dict(sdpo_cfg.get("adv_estimator", {}))
        adv_cfg.setdefault("name", "grpo")
        adv_cfg.setdefault("use_leave_one_out_baseline", True)
        adv_cfg.setdefault("normalize_rewards", True)
        if adv_cfg["name"] != "grpo":
            raise ValueError(
                f"SDPO+GRPO hybrid only supports adv_estimator name 'grpo', "
                f"got {adv_cfg['name']!r}."
            )
        # GRPOAdvantageEstimator reads the config by attribute since the main
        # merge — wrap the raw sdpo.adv_estimator dict in the pydantic model.
        adv_estimator = GRPOAdvantageEstimator(
            AdvEstimatorConfig(**adv_cfg), master_config.loss_fn
        )
        print(
            f"  ✓ SDPO+GRPO hybrid: grpo_weight={loss_fn.grpo_weight}, "
            f"adv_estimator=grpo (loo={adv_cfg['use_leave_one_out_baseline']}, "
            f"normalize={adv_cfg['normalize_rewards']})",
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
        # validate() returns bare keys ("accuracy", "pass_k", ...) since the
        # main merge; log them under the val: prefix that dashboards and
        # checkpointing.metric_name ("val:accuracy") reference.
        logger.log_metrics(
            {f"val:{k}": v for k, v in val_metrics.items()}, step=total_steps
        )

    while current_epoch < max_num_epochs and total_steps < max_num_steps:
        print(f"\n{'=' * 25} Epoch {current_epoch + 1}/{max_num_epochs} {'=' * 25}")

        for batch in dataloader:
            metrics: dict[str, Any] = {}
            metrics_logging_data: dict[str, Any] = {}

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
                    batched_flat, input_lengths = batched_message_log_to_flat_message(
                        repeated_batch["message_log"],
                        pad_value_dict={"token_ids": tokenizer.pad_token_id},
                    )
                    input_ids = batched_flat["token_ids"]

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
                            max_rollout_turns=sdpo_cfg["max_rollout_turns"],
                            greedy=False,
                        )
                    else:
                        repeated_batch, rollout_metrics = run_multi_turn_rollout(
                            policy_generation=policy_generation,
                            input_batch=repeated_batch,
                            tokenizer=tokenizer,
                            task_to_env=task_to_env,
                            max_seq_len=policy_cfg["max_total_sequence_length"],
                            max_rollout_turns=sdpo_cfg["max_rollout_turns"],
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
                        combined_template=combined_template,
                        combined_success_template=combined_success_template,
                        max_total_sequence_length=policy_cfg[
                            "max_total_sequence_length"
                        ],
                        dont_reprompt_on_self_success=dont_reprompt_on_self_success,
                        env_feedback_only_without_solution=env_feedback_only_without_solution,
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

                # ── Sample logging for format verification ─────────
                log_every = sdpo_cfg.get("log_sample_every_n_steps", 1)
                if log_every > 0 and ((total_steps + 1) % log_every == 0):
                    _log_env_feedback_sample(
                        step=total_steps + 1,
                        message_logs=repeated_batch["message_log"],
                        rewards=rewards,
                        success_threshold=success_threshold,
                        num_generations=num_generations,
                        feedback_source=feedback_source,
                        reprompt_template=reprompt_template,
                        env_feedback_template=env_feedback_template,
                        combined_template=combined_template,
                        combined_success_template=combined_success_template,
                        max_chars=sdpo_cfg.get("log_sample_max_chars", 2000),
                        metrics=metrics,
                        dont_reprompt_on_self_success=dont_reprompt_on_self_success,
                        env_feedback_only_without_solution=env_feedback_only_without_solution,
                        remove_thinking_from_demo=remove_thinking,
                    )

                # ── Compute teacher top-k logits ──────────────────────────────
                print("Preparing for logprob inference...", flush=True)
                with timer.time("logprob_inference_prep"):
                    policy.prepare_for_lp_inference()

                teacher_target_kwargs: dict[str, Any] = dict(
                    topk_source=topk_source,
                    topk_logits_k=topk_logits_k,
                    tail_buckets=tail_buckets,
                    teacher_regularization=teacher_regularization,
                    teacher_mix_coef=teacher_mix_coef,
                    timer=timer,
                )
                if not refresh_teacher_every_update:
                    (
                        train_data["teacher_topk_logits"],
                        train_data["teacher_topk_indices"],
                    ) = compute_teacher_targets(
                        policy, train_data, teacher_data, **teacher_target_kwargs
                    )
                train_data["sdpo_mask"] = sdpo_mask.float()

                # ── prev / reference logprobs ─────────────────────────────────
                # Two consumers need these:
                #  • SDPO trust-region anchor to the frozen-init policy:
                #    the SDPO term adds beta*KL(student||ref) when its
                #    reference_policy_kl_penalty > 0. Its student side comes
                #    from the grad-carrying training forward (see
                #    prepare_loss_input), so only reference logprobs are
                #    needed here.
                #  • GRPO policy-gradient term (hybrid): always needs
                #    prev_logprobs; needs reference logprobs when GRPO's KL
                #    penalty is on.
                if is_hybrid:
                    sdpo_ref_penalty = loss_fn.sdpo_loss.reference_policy_kl_penalty
                    grpo_ref_penalty = loss_fn.grpo_loss.reference_policy_kl_penalty
                else:
                    sdpo_ref_penalty = getattr(
                        loss_fn, "reference_policy_kl_penalty", 0.0
                    )
                    grpo_ref_penalty = 0.0

                need_prev_logprobs = is_hybrid
                need_ref_logprobs = (sdpo_ref_penalty > 0.0) or (grpo_ref_penalty > 0.0)

                if need_prev_logprobs or need_ref_logprobs:
                    print("Computing prev + reference logprobs...", flush=True)
                    logprob_data = BatchedDataDict(
                        {
                            "input_ids": train_data["input_ids"],
                            "input_lengths": train_data["input_lengths"],
                            "token_mask": train_data["token_mask"],
                            "sample_mask": train_data["sample_mask"],
                        }
                    )
                    if need_prev_logprobs:
                        with timer.time("prev_logprobs"):
                            train_data["prev_logprobs"] = policy.get_logprobs(
                                logprob_data, timer=timer
                            )["logprobs"]
                    if need_ref_logprobs:
                        with timer.time("reference_policy_logprobs"):
                            train_data["reference_policy_logprobs"] = (
                                policy.get_reference_policy_logprobs(
                                    logprob_data, timer=timer
                                )["reference_logprobs"]
                            )
                    del logprob_data

                # ── GRPO advantages (hybrid) ──────────────────────
                # Samples are prompt-major (repeat_interleave(num_generations)),
                # so a synthetic per-group index groups the G rollouts of each
                # prompt together. calculate_baseline_and_std_per_prompt expects
                # a 2-D (b, s) tensor (it groups via torch.unique(dim=0) and
                # reduces with .all(1)), so the index is shaped [B, 1].
                if is_hybrid:
                    assert adv_estimator is not None
                    with timer.time("advantage_calculation"):
                        batch_size = train_data["input_ids"].shape[0]
                        num_prompts = batch_size // num_generations
                        prompt_ids = (
                            torch.arange(num_prompts)
                            .repeat_interleave(num_generations)
                            .unsqueeze(-1)
                        )
                        adv_mask = train_data["token_mask"] * train_data[
                            "sample_mask"
                        ].unsqueeze(-1)
                        train_data["advantages"] = adv_estimator.compute_advantage(
                            prompt_ids=prompt_ids,
                            rewards=rewards,
                            mask=adv_mask,
                        )
                    metrics["hybrid/grpo_weight"] = loss_fn.grpo_weight
                    if adv_mask.bool().any():
                        metrics["train/advantages_mean"] = (
                            train_data["advantages"][adv_mask.bool()].mean().item()
                        )

                if sdpo_cfg.get("shuffle_rollouts_across_prompts", False):
                    shuffle_gen = torch.Generator().manual_seed(
                        int(sdpo_cfg["seed"]) + total_steps
                    )
                    shuffle_perm = torch.randperm(
                        train_data["input_ids"].shape[0], generator=shuffle_gen
                    )
                    train_data = train_data.select_indices(shuffle_perm)
                    teacher_data = teacher_data.select_indices(shuffle_perm)

                # ── Train ────────────────────────────────────────────────────
                print("Preparing for training...", flush=True)
                with timer.time("training_prep"):
                    policy.prepare_for_training()
                    POLICY_GENERATION_STALE = True

                print("Training policy (SDPO)...", flush=True)
                if not refresh_teacher_every_update:
                    with timer.time("policy_training"):
                        train_results = policy.train(
                            train_data,
                            loss_fn,
                            timer=timer,
                        )
                else:
                    # One policy.train() call per optimizer update, each with
                    # targets recomputed from the weights left by the previous
                    # update.
                    update_size = policy_cfg["train_global_batch_size"]
                    num_rollouts = train_data["input_ids"].shape[0]
                    train_results = {"loss": [], "grad_norm": [], "all_mb_metrics": {}}
                    for start in range(0, num_rollouts - update_size + 1, update_size):
                        chunk = train_data.slice(start, start + update_size)
                        teacher_chunk = teacher_data.slice(start, start + update_size)
                        with timer.time("teacher_refresh"):
                            policy.prepare_for_lp_inference(keep_train_buffers=True)
                            (
                                chunk["teacher_topk_logits"],
                                chunk["teacher_topk_indices"],
                            ) = compute_teacher_targets(
                                policy, chunk, teacher_chunk, **teacher_target_kwargs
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
                    # validate() returns bare keys ("accuracy", "pass_k", ...)
                    # since the main merge; keep val_metrics bare for the
                    # checkpoint metric lookup below (it splits "val:accuracy"
                    # and looks up "accuracy"), but log under the val: prefix
                    # that dashboards reference.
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
