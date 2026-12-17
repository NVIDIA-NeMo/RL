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

import copy
import math
import random
import re
import warnings
from collections.abc import Callable
from functools import partial, wraps
from typing import TYPE_CHECKING, Any, Optional, Self, cast

import numpy as np
import torch
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)

from nemo_rl.algorithms.metric_utils import (
    TOTAL_FLOPS_KEY,
    TRAIN_FLOPS_PER_GPU_KEY,
    TRAIN_FP_UTILIZATION_KEY,
)
from nemo_rl.data.chat_templates import COMMON_CHAT_TEMPLATES
from nemo_rl.data.deepseek_v4_tokenizer import (
    get_deepseek_v4_tokenizer,
    should_use_deepseek_v4_chat_template,
)
from nemo_rl.data.multimodal_utils import uses_image_placeholder
from nemo_rl.experience.dynamic_sampling import rewards_carry_no_signal
from nemo_rl.models.policy import TokenizerConfig
from nemo_rl.telemetry.vocabulary import (
    EFFICIENCY_PCT_KEY,
    EFFICIENCY_PCT_PER_STEP_KEY,
    RUN_WINDOW_WALL_CLOCK_CATEGORIES,
)
from nemo_rl.utils.fastokens import check_fastokens_applied, maybe_patch_fastokens
from nemo_rl.utils.logger import Logger

if TYPE_CHECKING:
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict


def get_gdpo_reward_component_keys(batch) -> list[str]:
    """Return batch keys that are named reward components (e.g. reward/correctness) in sorted order."""
    return sorted(
        k for k in batch.keys() if isinstance(k, str) and k.startswith("reward/")
    )


def fill_missing_reward_components(batches: list["BatchedDataDict"]) -> None:
    """Add each named reward component of ``batches`` to the batches without it, as zeros.

    A prompt group carries only the components its own samples report, and
    ``BatchedDataDict.from_batches`` rejects batches whose keys differ. Zero is what a
    sample without a component gets when its rows are built as one batch.
    """
    templates: dict[str, torch.Tensor] = {}
    for batch in batches:
        for key in get_gdpo_reward_component_keys(batch):
            templates.setdefault(key, batch[key])
    for batch in batches:
        for key, template in templates.items():
            if key not in batch:
                batch[key] = torch.zeros(batch.size, dtype=template.dtype)


def calculate_kl(
    logprobs: torch.Tensor,
    logprobs_reference: torch.Tensor,
    kl_type: str = "k3",
    input_clamp_value: float | None = 20.0,
    output_clamp_value: float | None = 10.0,
    importance_sampling_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Calculates a per-token estimate of the KL Divergence between two logprobs.

    From Schulman 2020, http://joschu.net/blog/kl-approx.html.

    Args:
        logprobs: torch.Tensor (b, s)
        logprobs_reference: torch.Tensor (b, s)
        kl_type: Type of KL approximation to use. Valid values: "k1", "k2", "k3".
        input_clamp_value: Optional clamping value for logr to prevent numerical instability.
                           If None, no clamping is applied.
        output_clamp_value: Optional clamping value for kl to prevent numerical instability.
                           If None, no clamping is applied.
        importance_sampling_weights: Optional per-token importance weights. When
                                     provided, weights are multiplied into the KL
                                     before output clamping. If input clamping
                                     applies to a token, the corresponding weight
                                     is detached so the clamp suppresses both KL
                                     and sampling-weight gradients.

    Returns:
        torch.Tensor: Per-token KL penalty values (b, s)
    """
    logr = logprobs_reference - logprobs
    if input_clamp_value is not None:
        logr_clamped = logr.clamp(min=-input_clamp_value, max=input_clamp_value)
        if importance_sampling_weights is not None:
            importance_sampling_weights = torch.where(
                logr == logr_clamped,
                importance_sampling_weights,
                importance_sampling_weights.detach(),
            )
        logr = logr_clamped

    if kl_type == "k1":
        kl = -logr

    elif kl_type == "k2":
        kl = torch.square(logr) / 2

    elif kl_type == "k3":
        kl = torch.exp(logr) - 1 - logr

    else:
        raise ValueError(f"Invalid KL type: {kl_type}")

    if importance_sampling_weights is not None:
        kl = importance_sampling_weights * kl

    if output_clamp_value is not None:
        kl = kl.clamp(min=-output_clamp_value, max=output_clamp_value)

    return kl


def calculate_baseline_and_std_per_prompt(
    prompts: torch.Tensor,
    rewards: torch.Tensor,
    valid_mask: torch.Tensor,
    leave_one_out_baseline: bool = True,
    std_rewards: torch.Tensor | None = None,
    full_group_std: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Function to compute a baseline for each (prompt, response) pair in the batch.

    The same baseline is calculated for each prompt. Samples set to 0 in 'valid_mask'
    are not included in the baseline calculation.

    prompts:    tensor (b, k)     Row equality keys defining prompt groups. GRPO uses
                                  explicit rollout-group ids with shape (b, 1), not
                                  prompt tokens. May be on any device.
    rewards:    tensor (b,)       Float-valued rewards. May be on any device
    valid_mask: tensor (b,)       Vector of 0/1, where 0 is to ignore and 1 is to keep
    leave_one_out_baseline: bool  Compute an unbiased baseline by leaving out the sample that
                                  the baseline is for (from RLOO https://arxiv.org/abs/2402.14740)
    std_rewards: tensor (b,)      Optional separate reward tensor used only for the std
                                  calculation. Defaults to `rewards`. Useful for DAPO,
                                  which needs std on the raw task metric for dynamic
                                  sampling filtering while keeping baseline on the
                                  shaped reward.
    full_group_std: bool          Use the sample std (correction=1) of all valid rewards
                                  in the group for every row, independently of the
                                  leave-one-out baseline. False keeps the per-row std.

    Returns:
    tensor (b,), tensor (b,), bool tensor (b,) of baselines, std, and a per-sample
    boolean that is True if the sample group distribution associated with the sample
    is trivial, i.e. all the rewards are a single value.

    Any non-zero std computed from a trivial distribution is float32 rounding noise
    which can create explosive advantages during normalization that should not be
    used for GRPO training.
    """
    if std_rewards is None:
        std_rewards = rewards
    unique_prompts = torch.unique(prompts, dim=0)

    baseline = torch.zeros_like(rewards)
    sq_baseline = torch.zeros_like(rewards)
    std = torch.zeros_like(rewards)
    is_trivial_distribution = torch.ones_like(rewards, dtype=torch.bool)
    device_ordinal = rewards.get_device()
    if device_ordinal == -1:
        reward_device = torch.device("cpu")
    else:
        reward_device = torch.device(f"cuda:{device_ordinal}")

    for i in range(len(unique_prompts)):
        is_matching_prompt = (prompts == unique_prompts[i]).all(1)
        prompt_idx = torch.arange(len(prompts), device=reward_device)[
            is_matching_prompt
        ]

        if leave_one_out_baseline:
            baseline_mask_matrix = (1 - torch.eye(len(prompt_idx))).to(reward_device)
        else:
            baseline_mask_matrix = torch.ones((len(prompt_idx), len(prompt_idx))).to(
                reward_device
            )

        if valid_mask[prompt_idx].sum() <= 1:
            # Ignore sample: there are no valid responses, so set baseline equal to reward
            # to ignore it in the loss computation
            baseline[prompt_idx] = rewards[prompt_idx]
        else:
            num_valid = valid_mask[prompt_idx].float().sum() - int(
                leave_one_out_baseline
            )
            prompt_baseline = (
                torch.matmul(
                    baseline_mask_matrix, rewards[prompt_idx] * valid_mask[prompt_idx]
                )
                / num_valid
            )
            std_prompt_baseline = (
                prompt_baseline
                if std_rewards is rewards
                else torch.matmul(
                    baseline_mask_matrix,
                    std_rewards[prompt_idx] * valid_mask[prompt_idx],
                )
                / num_valid
            )
            std_prompt_baseline_square = (
                torch.matmul(
                    baseline_mask_matrix,
                    torch.pow(std_rewards[prompt_idx], 2) * valid_mask[prompt_idx],
                )
                / num_valid
            )
            comparison_mask = baseline_mask_matrix.bool() & valid_mask[
                prompt_idx
            ].bool().unsqueeze(0)
            comparison_rewards = (
                std_rewards[prompt_idx].unsqueeze(0).expand(len(prompt_idx), -1)
            )
            comparison_min = comparison_rewards.masked_fill(
                ~comparison_mask, torch.inf
            ).amin(dim=1)
            comparison_max = comparison_rewards.masked_fill(
                ~comparison_mask, -torch.inf
            ).amax(dim=1)

            baseline[prompt_idx] = prompt_baseline
            sq_baseline[prompt_idx] = std_prompt_baseline_square
            is_trivial_distribution[prompt_idx] = comparison_min == comparison_max
            std[prompt_idx] = (
                (
                    (std_prompt_baseline_square - std_prompt_baseline.square())
                    * (num_valid / (num_valid - 1))
                )
                .sqrt()
                .nan_to_num(0)
            )

            if full_group_std:
                valid_rewards = std_rewards[prompt_idx][valid_mask[prompt_idx].bool()]
                trivial = valid_rewards.amin() == valid_rewards.amax()
                std[prompt_idx] = torch.where(
                    trivial,
                    torch.zeros((), dtype=std.dtype, device=std.device),
                    valid_rewards.std(correction=1),
                )
                is_trivial_distribution[prompt_idx] = trivial

    return baseline, std, is_trivial_distribution


def calculate_trivial_reward_distributions(
    prompts: torch.Tensor,
    rewards: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Return an all-or-nothing exact-equality mask for each prompt group.

    Unlike the per-sample mask returned by
    ``calculate_baseline_and_std_per_prompt``, this always compares the full
    valid reward group. It is therefore independent of leave-one-out baseline
    semantics and safe to use for prompt-level dynamic sampling.
    """
    is_trivial_prompt_distribution = torch.ones_like(rewards, dtype=torch.bool)
    for prompt in torch.unique(prompts, dim=0):
        prompt_mask = (prompts == prompt).all(1)
        valid_rewards = rewards[prompt_mask & valid_mask.bool()]
        is_trivial = rewards_carry_no_signal(valid_rewards.tolist())
        is_trivial_prompt_distribution[prompt_mask] = is_trivial

    return is_trivial_prompt_distribution


def surpress_user_warnings(f):  # type: ignore
    @wraps(f)
    def wrapper(*args, **kwargs):  # type: ignore
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            output = f(*args, **kwargs)
        return output

    return wrapper


@torch.no_grad()
def compute_seq_logprob_errors(
    *,
    policy_logprobs: torch.Tensor,
    generation_logprobs: torch.Tensor,
    token_mask: torch.Tensor,
    sample_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean multiplicative absolute error and validity per sequence.

    Inputs must already be aligned to predicted tokens (without the first
    input token). Padding and previously masked samples do not participate.
    Nonfinite errors on valid tokens fail any finite threshold.
    """
    mask = token_mask * sample_mask.unsqueeze(-1)
    counts = mask.sum(dim=-1)
    valid = counts > 0
    error = torch.where(mask.bool(), (generation_logprobs - policy_logprobs).abs(), 0.0)
    errors = (torch.exp(error * mask) * mask).sum(dim=-1) / counts.clamp(min=1)
    return errors, valid


def mask_filtered_logprobs_outside_tokens(
    logprobs: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Zero top-k/top-p filtered log probabilities outside ``mask``.

    Prompt and padding tokens are often outside the filtered support and would
    otherwise carry -inf (or NaN after multiplying by a mask) to every consumer.
    Valid tokens keep -inf so the actor loss can exclude policy support
    mismatches instead of treating them as log-probability zero.

    Args:
        logprobs: Filtered log probabilities.
        mask: Valid-token mask (token_mask * sample_mask).

    Returns:
        Log probabilities with zeros outside ``mask``.
    """
    return torch.where(mask.bool(), logprobs, 0.0)


def set_seed(seed: int) -> None:
    """Sets the seed for python, numpy, and pytorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _restore_hf_tokenizer(
    tokenizer: PreTrainedTokenizerBase,
    state: dict[str, Any],
    chat_template_kwargs: dict[str, Any] | None,
) -> PreTrainedTokenizerBase:
    """Restore the configured tokenizer in a process without Megatron-Core."""
    tokenizer = copy.copy(tokenizer)
    tokenizer.__dict__.update(state)
    if chat_template_kwargs is not None:
        tokenizer.apply_chat_template = partial(
            tokenizer.apply_chat_template, **chat_template_kwargs
        )
    return tokenizer


def _wrap_gigatoken(
    tokenizer: PreTrainedTokenizerBase, chat_template_kwargs: dict[str, Any] | None
) -> PreTrainedTokenizerBase:
    if check_fastokens_applied(tokenizer).startswith("fastokens."):
        raise ValueError("Disable fastokens before enabling use_gigatoken.")
    if not tokenizer.is_fast:
        raise ValueError("use_gigatoken requires a fast Hugging Face BPE tokenizer.")

    # Megatron-Core is optional for callers that leave Gigatoken disabled.
    try:
        from megatron.core.tokenizers.text.libraries.huggingface_tokenizer import (
            _GigatokenTokenizer,
        )
    except ModuleNotFoundError as error:
        if error.name not in ("megatron", "megatron.core"):
            raise
        raise ModuleNotFoundError(
            "use_gigatoken requires the NeMo RL mcore extra in the driver environment."
        ) from error

    class DriverGigatokenTokenizer(_GigatokenTokenizer):
        def __copy__(self) -> Self:
            # The DeepSeek chat renderer makes a local shallow copy.
            tokenizer_copy = object.__new__(type(self))
            tokenizer_copy.__dict__.update(self.__dict__)
            return tokenizer_copy

        def __reduce__(
            self,
        ) -> tuple[Callable[..., PreTrainedTokenizerBase], tuple[Any, ...]]:
            # Ray actors can have environments that cannot import Megatron-Core.
            _, (hf_tokenizer,), state = cast(
                tuple[
                    type[PreTrainedTokenizerBase],
                    tuple[PreTrainedTokenizerBase],
                    dict[str, Any],
                ],
                super().__reduce__(),
            )
            del state["_hf_tokenizer"]
            if chat_template_kwargs is not None:
                state.pop("apply_chat_template", None)
            return _restore_hf_tokenizer, (hf_tokenizer, state, chat_template_kwargs)

    return DriverGigatokenTokenizer(tokenizer)


def get_tokenizer(
    tokenizer_config: TokenizerConfig, get_processor: bool = False
) -> PreTrainedTokenizerBase:
    """Get the tokenizer and set pad token to eos token if it is not already set.

    This function initializes a tokenizer from the Hugging Face transformers library
    and configures it with appropriate chat templates and padding tokens.

    Args:
        tokenizer_config: A dictionary containing tokenizer configuration.
            Required keys:
                - name: The name or path of the pretrained tokenizer
            Optional keys:
                - chat_template: The chat template to use. Can be:
                    - None: Uses a passthrough template that just returns message content
                    - "default": Uses the tokenizer's default template
                    - A custom jinja2 template string
                    If not specified, the tokenizer's default template will be used.
                - tokenizer_kwargs: Extra keyword arguments forwarded to tokenizer
                  loading, e.g. {"fix_mistral_regex": False}. When
                  get_processor=True, these are passed through
                  AutoProcessor.from_pretrained().
                - use_gigatoken: Enable Gigatoken for text tokenization with the mcore extra.
        get_processor: Whether to return a processor (via AutoProcessor) instead of a tokenizer.

    Returns:
        PreTrainedTokenizerBase: The configured tokenizer instance

    Examples:
        ```{doctest}
        >>> from transformers import AutoTokenizer
        >>> from nemo_rl.algorithms.utils import get_tokenizer
        >>> # not specifying a chat template uses the tokenizer's default
        >>> config = {"name": "meta-llama/Llama-3.2-1B-Instruct"}
        >>> tokenizer = get_tokenizer(config)
        No chat template provided, using tokenizer's default
        >>> messages = [
        ...     {"role": "system", "content": "You are a helpful AI assistant."},
        ...     {"role": "user", "content": "Hello!"}
        ... ]
        >>> formatted = tokenizer.apply_chat_template(messages, tokenize=False)
        >>> assert formatted == AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct").apply_chat_template(messages, tokenize=False)

        >>> # Using a passthrough template
        >>> config = {
        ...     "name": "meta-llama/Llama-3.2-1B-Instruct",
        ...     "chat_template": None
        ... }
        >>> tokenizer = get_tokenizer(config)
        Using passthrough chat template
        >>> formatted = tokenizer.apply_chat_template(messages, tokenize=False)
        >>> assert formatted == "".join(msg["content"] for msg in messages)

        >>> # Using a custom template
        >>> config = {
        ...     "name": "meta-llama/Llama-3.2-1B-Instruct",
        ...     "chat_template": "{% for message in messages %}{{ ' START: ' + message['content'] + ' END.' }}{% endfor %}"
        ... }
        >>> tokenizer = get_tokenizer(config)
        Using custom chat template
        >>> formatted = tokenizer.apply_chat_template(messages, tokenize=False)
        >>> assert formatted == " START: You are a helpful AI assistant. END. START: Hello! END."

        >>> # Requesting a processor (for multimodal models like Qwen-VL)
        >>> config = {"name": "Qwen/Qwen2.5-VL-3B-Instruct"}
        >>> processor = get_tokenizer(config, get_processor=True)
        No chat template provided, using tokenizer's default
        >>> messages = [
        ...     {"role": "system", "content": "You are a helpful AI assistant."},
        ...     {"role": "user", "content": "Hello!"}
        ... ]
        >>> formatted = processor.tokenizer.apply_chat_template(messages, tokenize=False)
        >>> assert formatted == AutoTokenizer.from_pretrained(
        ...     "Qwen/Qwen2.5-VL-3B-Instruct", trust_remote_code=True
        ... ).apply_chat_template(messages, tokenize=False)
        >>> assert processor.pad_token_id == processor.tokenizer.pad_token_id
        >>>
        ```
    """
    use_gigatoken = tokenizer_config.get("use_gigatoken")
    if use_gigatoken and get_processor:
        raise ValueError("use_gigatoken is supported only for text tokenizers.")
    maybe_patch_fastokens(bool(tokenizer_config.get("use_fastokens")))

    processor = None
    tokenizer_kwargs = dict(tokenizer_config.get("tokenizer_kwargs") or {})

    if get_processor:
        processor = AutoProcessor.from_pretrained(
            tokenizer_config["name"],
            trust_remote_code=True,
            use_fast=tokenizer_kwargs.pop("use_fast", True),
            **tokenizer_kwargs,
        )
        tokenizer = processor.tokenizer
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_config["name"],
            trust_remote_code=True,
            **tokenizer_kwargs,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def set_chat_template(chat_template: str) -> None:
        """Keep placeholder-style processors synchronized with their tokenizer."""
        tokenizer.chat_template = chat_template
        if processor is not None and uses_image_placeholder(processor):
            processor.chat_template = chat_template

    use_deepseek_v4_tokenizer = should_use_deepseek_v4_chat_template(tokenizer_config)
    chat_template_kwargs = tokenizer_config.get("chat_template_kwargs")
    if chat_template_kwargs is not None:
        assert isinstance(chat_template_kwargs, dict), (
            "chat_template_kwargs should be a dictionary"
        )
    if use_gigatoken:
        tokenizer = _wrap_gigatoken(
            tokenizer, None if use_deepseek_v4_tokenizer else chat_template_kwargs
        )
    if use_deepseek_v4_tokenizer:
        print("Using vLLM 0.25.1's DeepSeek V4 chat renderer")
        tokenizer = get_deepseek_v4_tokenizer(tokenizer, chat_template_kwargs)
        if processor is not None:
            processor.tokenizer = tokenizer
    elif "chat_template" in tokenizer_config:
        if tokenizer_config["chat_template"] is None:
            print("Using passthrough chat template")
            set_chat_template(COMMON_CHAT_TEMPLATES.passthrough_prompt_response)
        elif tokenizer_config["chat_template"].lower() == "default":
            print("Using tokenizer's default chat template")
        elif tokenizer_config["chat_template"].endswith(".jinja"):
            # Load template from file
            template_path = tokenizer_config["chat_template"]
            print(f"Loading chat template from file: {template_path}")
            with open(template_path, "r") as f:
                set_chat_template(f.read())
        else:
            print("Using custom chat template")
            set_chat_template(tokenizer_config["chat_template"])
    else:
        print("No chat template provided, using tokenizer's default")

    if chat_template_kwargs is not None and not use_deepseek_v4_tokenizer:
        tokenizer.apply_chat_template = partial(
            tokenizer.apply_chat_template, **chat_template_kwargs
        )

    # The "tokenizer" is passed to the policy workers only to use the pad/eos/bos tokens for extra padding and processing of the tokenized messages. That is the only reason it is needed.
    # However, the dataloader needs the processor for multimodal data preprocessing, so the processor is needed for the dataloader (only tokenizer is NOT enough).
    # Inheriting special keys from the tokenizer is a minimal change that doesn't disturb the rest of the SFT pipeline
    if processor is not None:
        processor.pad_token = tokenizer.pad_token
        processor.eos_token = tokenizer.eos_token
        processor.bos_token = tokenizer.bos_token
        processor.pad_token_id = tokenizer.pad_token_id
        processor.eos_token_id = tokenizer.eos_token_id
        processor.bos_token_id = tokenizer.bos_token_id
        # copy name_or_path from tokenizer to processor for logging
        processor.name_or_path = tokenizer.name_or_path
        # copy chat_template so processor.apply_chat_template() works for
        # models whose processor doesn't ship its own template (e.g. Qwen3.5)
        if not getattr(processor, "chat_template", None) and getattr(
            tokenizer, "chat_template", None
        ):
            processor.chat_template = tokenizer.chat_template
        if hasattr(processor, "feature_extractor") and "audio" in tokenizer_config:
            if (
                "sampling_rate" in tokenizer_config["audio"]
                and tokenizer_config["audio"]["sampling_rate"]
                != processor.feature_extractor.sampling_rate
            ):
                new_sampling_rate = tokenizer_config["audio"]["sampling_rate"]
                warnings.warn(
                    f"Overriding audio sampling rate from {processor.feature_extractor.sampling_rate} to {new_sampling_rate}"
                )
                processor.feature_extractor.sampling_rate = new_sampling_rate
        if hasattr(processor, "video_processor") and "video" in tokenizer_config:
            if (
                "fps" in tokenizer_config["video"]
                and tokenizer_config["video"]["fps"] != processor.video_processor.fps
            ):
                # override the video loading fps
                new_fps = tokenizer_config["video"]["fps"]
                warnings.warn(
                    f"Overriding video fps from {processor.video_processor.fps} to {new_fps}"
                )
                processor.video_processor.fps = new_fps
            # fps and num_frames cannot co-exist, but let it crash later
            if (
                "num_frames" in tokenizer_config["video"]
                and tokenizer_config["video"]["num_frames"]
                != processor.video_processor.num_frames
            ):
                new_num_frames = tokenizer_config["video"]["num_frames"]
                warnings.warn(
                    f"Overriding video num_frames from {processor.video_processor.num_frames} to {new_num_frames}"
                )
                processor.video_processor.num_frames = new_num_frames

    return tokenizer if processor is None else processor


def maybe_pad_last_batch(
    batch: "BatchedDataDict[Any]", dp_size: int, mbs: int
) -> "BatchedDataDict[Any]":
    """Pads the given batch so that its size is divisible by (mbs * dp_size).

    Args:
        batch (dict): The batch to pad.
        dp_size (int): Data parallel size.
        mbs (int): Micro batch size.

    Returns:
        dict: The padded batch.
    """
    min_padding = (math.ceil(batch.size / (mbs * dp_size)) * mbs * dp_size) - batch.size
    if min_padding > 0:
        print(f"Padding last validation batch with {min_padding} padding samples")
        from nemo_rl.distributed.batched_data_dict import BatchedDataDict

        if "pair_index" in batch and "is_chosen" in batch:
            if min_padding % 2 != 0:
                raise ValueError(
                    "Preference validation batches must be padded by complete pairs."
                )
            # Padding runs before sequence packing, while preference rows are
            # still interleaved. Duplicate complete media-bearing pairs so all
            # batch-aligned fields remain consistent.
            pair_repeats = min_padding // 2
            padding_indices = [batch.size - 2, batch.size - 1] * pair_repeats
        else:
            padding_indices = [batch.size - 1] * min_padding

        padding_batch = batch.select_indices(padding_indices)
        padding_batch["sample_mask"] = torch.zeros_like(padding_batch["sample_mask"])

        if "pair_index" in padding_batch and "is_chosen" in padding_batch:
            first_padding_pair = int(batch["pair_index"].max().item()) + 1
            padding_batch["pair_index"] = torch.arange(
                first_padding_pair,
                first_padding_pair + min_padding // 2,
                dtype=batch["pair_index"].dtype,
                device=batch["pair_index"].device,
            ).repeat_interleave(2)
            padding_batch["is_chosen"] = torch.tensor(
                [True, False],
                dtype=batch["is_chosen"].dtype,
                device=batch["is_chosen"].device,
            ).repeat(min_padding // 2)

        batch = BatchedDataDict.from_batches([batch, padding_batch])
    return batch


def print_performance_metrics(
    train_results: dict[str, float],
    metrics: dict[str, Any],
    timing_metrics: dict[str, float],
    master_config: dict,
    *,
    num_prompts_per_step: int,
    num_generations_per_prompt: int,
    is_async_rl: bool,
) -> dict[str, float]:
    """Print performance metrics for an RL training step."""

    # =====================================================
    # Generate Token Imbalance Visualization
    # =====================================================
    def visualize_per_worker_load(
        per_worker_token_counts: dict[int, int],
    ) -> Optional[float]:
        per_worker_token_counts_list = [
            v for k, v in sorted(per_worker_token_counts.items())
        ]
        print("  • Visualizing Token Imbalance per Generation Worker:")
        if not per_worker_token_counts_list:
            print("    - No per-worker generation load data available.")
            return None

        max_token_count = max(per_worker_token_counts_list)
        if max_token_count <= 0:
            print("    - No generated tokens recorded per worker.")
            return None

        per_worker_load_ratio = [
            v / max_token_count for v in per_worker_token_counts_list
        ]
        max_rows_to_print = 1000
        bar_length = 20
        for i in range(min(len(per_worker_token_counts_list), max_rows_to_print)):
            print(
                f"    - Generated Tokens from Worker {i:3.0f}:"
                f"{'■' * int(per_worker_load_ratio[i] * bar_length)}"
                f"{'□' * (bar_length - int(per_worker_load_ratio[i] * bar_length))}"
                f" Count: {per_worker_token_counts_list[i] / 1000:.1f}K"
            )
        estimated_idle_ratio = 1 - sum(per_worker_load_ratio) / len(
            per_worker_load_ratio
        )
        print(f"  • Average Token Imbalance: {100 * estimated_idle_ratio:.2f}%")
        return estimated_idle_ratio

    print("\n🔍 Performance Metrics:")
    performance_metrics = {}

    if "per_worker_token_counts" in metrics:
        # Can be a list of each trajectory
        if isinstance(metrics["per_worker_token_counts"], list):
            per_worker_token_counts = {}
            for trajectory_metrics in metrics["per_worker_token_counts"]:
                for worker_idx, token_count in trajectory_metrics.items():
                    per_worker_token_counts[worker_idx] = (
                        per_worker_token_counts.get(worker_idx, 0) + token_count
                    )
        elif isinstance(metrics["per_worker_token_counts"], dict):
            per_worker_token_counts = metrics["per_worker_token_counts"]
        else:
            per_worker_token_counts = None

        if per_worker_token_counts is not None:
            average_token_imbalance = visualize_per_worker_load(per_worker_token_counts)
            if average_token_imbalance is not None:
                performance_metrics["average_token_imbalance"] = average_token_imbalance

    if "mean_total_tokens_per_sample" in metrics:
        print(
            f"  • Mean Total Tokens per Sample: {metrics['mean_total_tokens_per_sample']:.2f}"
        )

    # =====================================================
    # vLLM Logger Metrics (inflight batch sizes, num pending samples, etc.)
    # =====================================================
    def resize_timeline(data, new_size):
        old_size = len(data)
        x_old = np.linspace(0, 1, old_size)
        x_new = np.linspace(0, 1, new_size)
        return np.interp(x_new, x_old, data)

    def get_min_idle_time(
        metric_dict: dict[int, list[int]], timeline_interval: float
    ) -> float:
        min_idle_time = float("inf")
        for _, metric_values in metric_dict.items():
            count_zeros = lambda x: sum(v == 0 for v in x)
            idle_time = count_zeros(metric_values) * timeline_interval
            min_idle_time = min(min_idle_time, idle_time)
        return min_idle_time

    def visualize_per_worker_timeline(
        metric_dict: dict[int, list[int]],
        metric_name: str,
        timeline_interval: float | None,
    ) -> None:
        dp_ranks = list(metric_dict.keys())
        max_rows_to_print = 1000
        max_timeline_length = 50
        marker = {0: "▃", 1: "▅", 2: "▆", 3: "▉"}
        zero_marker = "▁"

        max_value = max((max(v) if v else 0) for v in metric_dict.values())
        bin_width = (max_value + 1) / len(marker)

        print(f"  - {metric_name}:")
        print(f"    - Max value: {max_value}")
        if timeline_interval is not None:
            print(
                f"    - Min idle time: {get_min_idle_time(metric_dict, timeline_interval)} s"
            )
        print(
            f"    - Timeline (0: {zero_marker}, {', '.join(f'{1.0 if k == 0 else k * (max_value / len(marker))}-{(k + 1) * (max_value / len(marker))}: {marker[k]}' for k in marker.keys())}):"
        )
        for dp_idx, metric_values in metric_dict.items():
            if dp_idx > max_rows_to_print:
                break
            timeline = []
            length = len(metric_values)
            if length > max_timeline_length:
                resized_metric_values = resize_timeline(
                    metric_values, max_timeline_length
                )
            else:
                resized_metric_values = metric_values

            for i, value in enumerate(resized_metric_values):
                m = (
                    zero_marker
                    if value == 0
                    else marker[min(int(value // bin_width), len(marker) - 1)]
                )
                timeline.append(m)
            if timeline_interval is not None:
                count_zeros = lambda x: sum(v == 0 for v in x)
                idle = count_zeros(metric_values) * timeline_interval
                active = length * timeline_interval - idle
                print(
                    f"    - Generation Worker {dp_idx:3.0f}: {''.join(timeline)} (Active: {active:.2f} s, Idle: {idle:.2f} s)"
                )
            else:
                print(f"    - Generation Worker {dp_idx:3.0f}: {''.join(timeline)}")

    is_vllm_metrics_logger_enabled = master_config.policy["generation"].get(
        "vllm_cfg", {}
    ).get("enable_vllm_metrics_logger", False) and master_config.policy[
        "generation"
    ].get("vllm_cfg", {}).get("async_engine", False)
    generation_logger_metrics = metrics.get("generation_logger_metrics", {})
    if is_vllm_metrics_logger_enabled and generation_logger_metrics:
        vllm_logger_metrics = generation_logger_metrics
        # vllm_logger_metrics: dict[str (metric_name), dict[int (dp_idx), list[int] (metric_values)]]
        # metric_name: "inflight_batch_sizes" or "num_pending_samples"

        assert "inflight_batch_sizes" in vllm_logger_metrics, (
            "inflight_batch_sizes not found in vllm_logger_metrics"
        )
        assert "num_pending_samples" in vllm_logger_metrics, (
            "num_pending_samples not found in vllm_logger_metrics"
        )
        assert isinstance(vllm_logger_metrics["inflight_batch_sizes"], dict), (
            "inflight_batch_sizes must be a dictionary"
        )
        assert isinstance(vllm_logger_metrics["num_pending_samples"], dict), (
            "num_pending_samples must be a dictionary"
        )

        vllm_metrics_logger_interval = master_config.policy["generation"]["vllm_cfg"][
            "vllm_metrics_logger_interval"
        ]
        print("  • vLLM Logger Metrics:")
        # Visualize the inflight batch sizes timeline
        if len(vllm_logger_metrics["inflight_batch_sizes"].values()) > 0:
            visualize_per_worker_timeline(
                vllm_logger_metrics["inflight_batch_sizes"],
                "Inflight Batch Sizes",
                vllm_metrics_logger_interval,
            )
        if len(vllm_logger_metrics["num_pending_samples"].values()) > 0:
            max_num_pending_samples = max(
                (max(v) if v else 0)
                for v in vllm_logger_metrics["num_pending_samples"].values()
            )
            # If there is at least one pending sample, visualize the timeline
            if max_num_pending_samples > 0:
                visualize_per_worker_timeline(
                    vllm_logger_metrics["num_pending_samples"],
                    "Num Pending Samples",
                    None,
                )

    # =====================================================
    # Throughputs
    # =====================================================

    policy_and_reference_logprobs_time = timing_metrics.get(
        "policy_and_reference_logprobs", 0
    )
    policy_training_time = timing_metrics.get("policy_training", 0)
    total_time = timing_metrics["total_step_time"]
    refit_time = (
        timing_metrics["weight_sync"]
        if "weight_sync" in timing_metrics
        else timing_metrics.get("prepare_for_generation/total", 0)
    )
    if "generation" in timing_metrics:  # Sync
        generation_time = timing_metrics["generation"]
    else:  # Async
        # If the training time is greater than the generation time, we include the idle time caused by training as part of the generation time.
        # if training time > generation time, generation time = training time
        # if training time < generation time, generation time = training time + exposed generation time
        generation_time = (
            timing_metrics.get("exposed_generation", 0)
            + policy_and_reference_logprobs_time
            + policy_training_time
        )

    num_nodes = master_config.cluster.num_nodes
    gpus_per_node = master_config.cluster.gpus_per_node
    total_num_gpus = num_nodes * gpus_per_node
    colocated_inference = master_config.policy["generation"]["colocated"]["enabled"]

    # Idle time from the training worker in async RL.
    if (
        "exposed_generation" in timing_metrics
        and is_async_rl
        and not colocated_inference
    ):
        exposed_generation_time = timing_metrics["exposed_generation"]
        training_worker_idle_time_ratio = (
            0
            if exposed_generation_time < 0.1
            else exposed_generation_time
            / (
                policy_training_time
                + policy_and_reference_logprobs_time
                + exposed_generation_time
                + refit_time
            )
        )
        print(
            f"  • Training Worker Idle Time Ratio: {100 * training_worker_idle_time_ratio:.2f}%"
        )
        performance_metrics["training_worker_idle_time_ratio"] = (
            training_worker_idle_time_ratio
        )

    number_of_samples_per_step = num_prompts_per_step * num_generations_per_prompt

    if colocated_inference:
        training_num_gpus = total_num_gpus
        generation_num_gpus = total_num_gpus
    else:
        generation_num_nodes = (
            master_config.policy["generation"]["colocated"]["resources"]["num_nodes"]
            or 1
        )
        generation_num_gpus = (
            master_config.policy["generation"]["colocated"]["resources"][
                "gpus_per_node"
            ]
            * generation_num_nodes
        )
        training_num_gpus = total_num_gpus - generation_num_gpus

    total_num_tokens = metrics.get("total_num_tokens", 0)

    e2e_samples_per_sec_per_gpu = (
        number_of_samples_per_step / total_time / total_num_gpus
        if total_time > 0
        else 0
    )

    e2e_tokens_per_sec_per_gpu = (
        total_num_tokens / total_time / total_num_gpus if total_time > 0 else 0
    )
    policy_training_tokens_per_sec_per_gpu = (
        total_num_tokens / policy_training_time / training_num_gpus
        if policy_training_time > 0
        else 0
    )
    policy_and_reference_logprobs_tokens_per_sec_per_gpu = (
        total_num_tokens / policy_and_reference_logprobs_time / training_num_gpus
        if policy_and_reference_logprobs_time > 0
        else 0
    )
    training_worker_group_time = (
        policy_training_time + policy_and_reference_logprobs_time
    )
    training_worker_group_tokens_per_sec_per_gpu = (
        total_num_tokens / training_worker_group_time / training_num_gpus
        if training_worker_group_time > 0
        else 0
    )
    generation_tokens_per_sec_per_gpu = (
        total_num_tokens / generation_time / generation_num_gpus
        if generation_time > 0
        else 0
    )

    print("  • Throughputs (per GPU):")
    print(f"    - E2E (Samples/sec/gpu): {e2e_samples_per_sec_per_gpu:.2f}")
    print(f"    - E2E (Tokens/sec/gpu): {e2e_tokens_per_sec_per_gpu:.2f}")
    print(
        f"    - Policy Training (Tokens/sec/gpu): {policy_training_tokens_per_sec_per_gpu:.2f}"
    )
    print(
        f"    - Policy and Reference Logprobs (Tokens/sec/gpu): {policy_and_reference_logprobs_tokens_per_sec_per_gpu:.2f}"
    )
    print(
        f"    - Training Worker Group (Tokens/sec/gpu): {training_worker_group_tokens_per_sec_per_gpu:.2f}"
    )
    print(
        f"    - Generation Worker Group (Tokens/sec/gpu): {generation_tokens_per_sec_per_gpu:.2f}"
    )

    print("  • Throughputs (per Group):")
    print(
        f"    - E2E (Samples/sec): {(e2e_samples_per_sec_per_gpu * total_num_gpus):.2f}"
    )
    print(
        f"    - E2E (Tokens/sec): {(e2e_tokens_per_sec_per_gpu * total_num_gpus):.2f}"
    )
    print(
        f"    - Training Worker Group (Tokens/sec): {(training_worker_group_tokens_per_sec_per_gpu * training_num_gpus):.2f}"
    )
    print(
        f"    - Generation Worker Group (Tokens/sec): {(generation_tokens_per_sec_per_gpu * generation_num_gpus):.2f}"
    )

    # =====================================================
    # FLOPS
    # =====================================================

    packing_enabled = master_config.policy.get("sequence_packing", {}).get(
        "enabled", False
    )
    if TOTAL_FLOPS_KEY in train_results and not packing_enabled:
        # Prefer the worker's CUDA-synchronized elapsed time: the driver-side
        # policy_training timer also bills dispatch, collection and the slowest rank.
        train_elapsed_seconds = train_results.get(
            "train_elapsed_seconds", timing_metrics["policy_training"]
        )
        total_tflops = train_results[TOTAL_FLOPS_KEY] / train_elapsed_seconds / 1e12
        num_ranks = train_results["num_ranks"]
        print(
            f"  • Training FLOPS: {total_tflops:.2f} TFLOPS ({total_tflops / num_ranks:.2f} TFLOPS per rank)",
            flush=True,
        )
        performance_metrics[TRAIN_FLOPS_PER_GPU_KEY] = total_tflops / num_ranks
        if "theoretical_tflops" in train_results:
            theoretical_tflops = train_results["theoretical_tflops"]
            print(
                f"  • Training Model Floating Point Utilization: {100 * total_tflops / theoretical_tflops:.2f}%",
                flush=True,
            )
            performance_metrics[TRAIN_FP_UTILIZATION_KEY] = (
                total_tflops / theoretical_tflops
            )

    # =====================================================
    # Clean up metrics
    # =====================================================

    # Clean up metrics to avoid wandb logging errors
    # Dict structures cannot be logged to wandb
    if "per_worker_token_counts" in metrics:
        del metrics["per_worker_token_counts"]

    # =====================================================
    # Logging
    # =====================================================

    performance_metrics.update(
        {
            "samples_per_sec": e2e_samples_per_sec_per_gpu * total_num_gpus,
            "tokens_per_sec": e2e_tokens_per_sec_per_gpu * total_num_gpus,
            "samples_per_sec_per_gpu": e2e_samples_per_sec_per_gpu,
            "tokens_per_sec_per_gpu": e2e_tokens_per_sec_per_gpu,
            "policy_training_tokens_per_sec_per_gpu": policy_training_tokens_per_sec_per_gpu,
            "policy_and_reference_logprobs_tokens_per_sec_per_gpu": policy_and_reference_logprobs_tokens_per_sec_per_gpu,
            "training_worker_group_tokens_per_sec_per_gpu": training_worker_group_tokens_per_sec_per_gpu,
            "generation_tokens_per_sec_per_gpu": generation_tokens_per_sec_per_gpu,
            "training_worker_group_tokens_per_sec": training_worker_group_tokens_per_sec_per_gpu
            * training_num_gpus,
            "generation_tokens_per_sec": generation_tokens_per_sec_per_gpu
            * generation_num_gpus,
        }
    )

    return performance_metrics


def log_generation_metrics(
    generation_logger_metrics: dict[str, dict[int, list[Any]]],
    step: int,
    timeline_interval: float,
    logger: Logger,
) -> None:
    """Log generation metric timelines to every configured logger backend.

    Args:
        generation_logger_metrics: Dictionary of generation logger metrics
        step: Global step value
        timeline_interval: Interval between timeline points (in seconds)
        logger: Logger instance
    """
    for generation_metric in generation_logger_metrics.keys():
        logger.log_plot_per_worker_timeline_metrics(
            generation_logger_metrics[generation_metric],
            step=step,
            prefix="generation_metrics",
            name=generation_metric,
            timeline_interval=timeline_interval,
        )
    engine_idle = engine_idle_metrics(
        generation_logger_metrics.get("inflight_batch_sizes"), timeline_interval
    )
    if engine_idle:
        logger.log_metrics(engine_idle, step, prefix="generation_metrics")


def engine_idle_metrics(
    inflight_batch_sizes: Optional[dict[int, list[int]]],
    timeline_interval: float,
) -> dict[str, float]:
    """Seconds each generation engine had no request running, averaged over engines.

    ``inflight_batch_sizes`` holds each engine's running-request count, sampled
    every ``timeline_interval`` seconds since the generation logger metrics were
    last cleared (each refit). ``engine_window_s`` is the time those samples cover.
    """
    if not inflight_batch_sizes:
        return {}
    samples = list(inflight_batch_sizes.values())
    idle = [
        sum(count == 0 for count in counts) * timeline_interval for counts in samples
    ]
    window = [len(counts) * timeline_interval for counts in samples]
    return {
        "engine_idle_s": sum(idle) / len(idle),
        "engine_window_s": sum(window) / len(window),
    }


WALL_CLOCK_EFFICIENCY_CATEGORIES = [
    # Spelled out rather than INIT_TOTAL_CATEGORY: this list is the canonical
    # declaration, and the telemetry suite parses it as string literals to keep
    # the constants that restate it honest.
    "init/total",
    "idle/buffer_starvation",
    "idle/refit_bubble",
    "idle/validation",
    "idle/train_data_log_wait",
]

THREAD_ACCUMULATED_EFFICIENCY_CATEGORIES = [
    "idle/buffer_full_backoff",
    "idle/generation_limit_pause",
    "idle/refit_event_wait",
    "idle/no_generation_in_flight",
    "wasted/failed_trajectory",
]

# One clock across the collector's batches rather than time on any thread. It
# contains the collector's loop waits, so the thread-seconds total leaves it out.
GENERATION_IDLE_CATEGORY = "idle/no_generation_in_flight"

EFFICIENCY_CATEGORIES = (
    WALL_CLOCK_EFFICIENCY_CATEGORIES + THREAD_ACCUMULATED_EFFICIENCY_CATEGORIES
)

STEP_WINDOW_WALL_CLOCK_CATEGORIES = [
    category
    for category in WALL_CLOCK_EFFICIENCY_CATEGORIES
    if category not in RUN_WINDOW_WALL_CLOCK_CATEGORIES
]


def print_efficiency_summary(
    efficiency_metrics: dict[str, float],
    total_wall_time_s: float,
    step: int,
    step_wall_time_s: Optional[float] = None,
) -> dict[str, float]:
    """Print a summary table of efficiency metrics and return loggable dict.

    Driver-side wall-clock categories drive the efficiency percentage.
    Collector-side categories are summed across concurrent threads and reported
    separately as thread-seconds so they are not compared directly against a
    single wall-clock denominator.

    The efficiency percentage is a *per-step* ratio, because the numerator is:
    the driver resets its Timer every step, so its idle categories are per-step
    deltas. Dividing them by the cumulative ``total_wall_time_s`` would make the
    run look monotonically more efficient the longer it ran, whatever the idle
    time actually did. ``init/total`` is excluded from that numerator for the
    same reason in reverse -- it is a run-long constant (see
    :data:`RUN_WINDOW_WALL_CLOCK_CATEGORIES`) and would otherwise add the whole
    startup cost to every single step's waste.

    Args:
        efficiency_metrics: Dict mapping category labels to total seconds spent.
        total_wall_time_s: Total wall-clock time in seconds since training began.
            Used for the per-category ``% of Wall`` column.
        step: Current training step number.
        step_wall_time_s: Wall-clock seconds in the step being reported, the
            denominator of the efficiency percentage. Defaults to
            ``total_wall_time_s`` for callers with no per-step measurement.

    Returns:
        Dict of metrics suitable for logging to WandB/TensorBoard, including
        per-category seconds and percentages, total waste, and efficiency_pct.
    """
    # Captured before the fallback below, because it decides which window the
    # efficiency percentage actually covers.
    pct_is_per_step = step_wall_time_s is not None
    if step_wall_time_s is None:
        step_wall_time_s = total_wall_time_s
    print(f"\n📊 Efficiency Summary (Step {step}):")
    print(f"  {'Category':<35} {'Time (s)':>10} {'% of Wall':>10}")
    print(f"  {'─' * 57}")

    loggable: dict[str, float] = {}

    for category in WALL_CLOCK_EFFICIENCY_CATEGORIES:
        duration = efficiency_metrics.get(category, 0.0)
        pct = (duration / total_wall_time_s * 100) if total_wall_time_s > 0 else 0.0
        print(f"  {category:<35} {duration:>10.2f} {pct:>9.2f}%")
        loggable[f"efficiency/{category}_s"] = duration
        loggable[f"efficiency/{category}_pct"] = pct

    thread_seconds_total = 0.0
    for category in THREAD_ACCUMULATED_EFFICIENCY_CATEGORIES:
        duration = efficiency_metrics.get(category, 0.0)
        loggable[f"efficiency/{category}_s"] = duration
        if category == GENERATION_IDLE_CATEGORY:
            print(f"  {category + ' (collector)':<35} {duration:>10.2f} {'n/a':>10}")
            continue
        thread_seconds_total += duration
        print(f"  {category + ' (thread-s)':<35} {duration:>10.2f} {'n/a':>10}")

    wall_waste = sum(
        efficiency_metrics.get(cat, 0.0) for cat in STEP_WINDOW_WALL_CLOCK_CATEGORIES
    )
    if step_wall_time_s > 0 and wall_waste > step_wall_time_s:
        wall_waste = step_wall_time_s

    productive = max(0.0, step_wall_time_s - wall_waste)
    efficiency_pct = (
        (productive / step_wall_time_s * 100) if step_wall_time_s > 0 else 100.0
    )
    efficiency_pct = min(100.0, max(0.0, efficiency_pct))
    waste_pct = (wall_waste / step_wall_time_s * 100) if step_wall_time_s > 0 else 0.0
    waste_pct = min(100.0, max(0.0, waste_pct))

    print(f"  {'─' * 57}")
    print(
        f"  {'Collector thread-seconds (info)':<35} "
        f"{thread_seconds_total:>10.2f} {'n/a':>10}"
    )
    # Labelled "this step" because the denominator is the step's wall time, not
    # the run's -- the column header above it is a share of the run.
    print(
        f"  {'Wall-clock waste (this step)':<35} {wall_waste:>10.2f} {waste_pct:>9.2f}%"
    )
    print(
        f"  {'Productive time (this step)':<35} {productive:>10.2f} {efficiency_pct:>9.2f}%"
    )
    print(f"  {'Efficiency (this step)':<35} {'':>10} {efficiency_pct:>9.2f}%")

    loggable["efficiency/thread_seconds_total_s"] = thread_seconds_total
    loggable["efficiency/total_waste_s"] = wall_waste
    loggable["efficiency/productive_time_s"] = productive
    loggable[EFFICIENCY_PCT_KEY] = efficiency_pct
    loggable["efficiency/total_wall_time_s"] = total_wall_time_s
    # Carries the window of the ratio above to the OTel tee, which tags it. A
    # caller that supplies no per-step denominator gets a run-cumulative ratio,
    # and publishing that as per-step would state the opposite of what it is.
    # A float, not the string it represents, because everything in this dict is
    # also logged to WandB/TensorBoard as a scalar.
    loggable[EFFICIENCY_PCT_PER_STEP_KEY] = float(pct_is_per_step)

    return loggable


_DRAFT_RATIO_NUM_RE = re.compile(r"^(draft_.*)_num(@\d+)?$")


def finalize_draft_ratio_metrics(metrics: dict[str, Any]) -> None:
    """Turn summed ``draft_*_num``/``draft_*_den`` metric pairs back into ratios, in place.

    DSparkRuntime/Eagle3Runtime (``nemo_rl/models/automodel/draft/runtime.py``)
    emit per-microbatch accuracy/rate metrics as raw num/den pairs instead of
    pre-divided ratios, because the training loop's default per-key metric
    reduction sums every metric not on its small mean-reduction allowlist
    across all microbatches and DP ranks -- summing a pre-divided
    per-microbatch ratio would produce a meaningless value (e.g. a
    "draft_full_acc@0" of 240 instead of a rate in [0, 1]). Call this AFTER
    that per-key reduction has summed the raw num/den pairs into global
    totals, so the ratio it computes is the correct token-weighted global
    rate. Deliberately dependency-free (no nemo_automodel import) so the
    driver process can call it unconditionally.
    """
    for key in list(metrics.keys()):
        match = _DRAFT_RATIO_NUM_RE.match(key)
        if match is None:
            continue
        base, suffix = match.group(1), match.group(2) or ""
        den_key = f"{base}_den{suffix}"
        if den_key not in metrics:
            continue
        num = metrics.pop(key)
        den = metrics.pop(den_key)
        metrics[f"{base}{suffix}"] = num / den if den > 0 else 0.0
