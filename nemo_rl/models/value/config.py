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

from typing import Any, NotRequired, TypedDict

from nemo_rl.models.policy import (
    DTensorConfig,
    DTensorConfigDisabled,
    DynamicBatchingConfig,
    DynamicBatchingConfigDisabled,
    MegatronConfig,
    MegatronConfigDisabled,
    PytorchOptimizerConfig,
    RewardModelConfig,
    SchedulerMilestones,
    SequencePackingConfig,
    SequencePackingConfigDisabled,
    SinglePytorchMilestonesConfig,
    SinglePytorchSchedulerConfig,
    TokenizerConfig,
)


class ValueConfig(TypedDict):
    """Configuration for Value models in PPO.

    Value models use a subset of PolicyConfig fields, excluding generation-specific
    and reference policy settings.
    """

    model_name: str
    tokenizer: TokenizerConfig

    # Training batch sizes
    train_global_batch_size: int
    train_micro_batch_size: int
    logprob_batch_size: NotRequired[int]  # Used for value inference batch size

    # Precision
    precision: str

    # Reward model config (value models use regression head)
    reward_model_cfg: RewardModelConfig

    # Backend configuration - DTensor or Megatron
    dtensor_cfg: DTensorConfig | DTensorConfigDisabled
    megatron_cfg: NotRequired[MegatronConfig | MegatronConfigDisabled]

    # HuggingFace config overrides
    hf_config_overrides: NotRequired[dict[str, Any]]

    # Batching strategies
    dynamic_batching: DynamicBatchingConfig | DynamicBatchingConfigDisabled
    sequence_packing: NotRequired[SequencePackingConfig | SequencePackingConfigDisabled]

    # Sequence length settings
    make_sequence_length_divisible_by: int
    max_total_sequence_length: int

    # SWE privileged critic: prefix the critic's input with a reference block
    # (accepted fix + grading tests). Schema: SwePrivilegedCriticConfig in
    # nemo_rl.algorithms.swe_privileged_critic. max_total_sequence_length and the
    # packing token budgets must then cover policy length + the block budget.
    swe_privileged_critic: NotRequired[dict[str, Any]]

    # Output head: scalar (MSE, the default) or HL-Gauss bins trained by cross-entropy.
    # Schema: ValueHeadConfig in nemo_rl.algorithms.value_head (Megatron critic only).
    head: NotRequired[dict[str, Any]]

    # Optional Megatron critic checkpoint (.../value/weights) for backbone-only
    # initialization. Finetune loading skips output_layer.*, retaining the fresh
    # value head. Omit/None to use model_name. Full warm start/resume takes priority.
    backbone_checkpoint: NotRequired[str | None]

    # Gradient clipping
    max_grad_norm: NotRequired[float | int | None]

    # Checkpoint loading
    dequantize_base_checkpoint: NotRequired[bool]

    # Optimizer and scheduler
    optimizer: NotRequired[PytorchOptimizerConfig | None]
    scheduler: NotRequired[
        list[SinglePytorchSchedulerConfig | SinglePytorchMilestonesConfig]
        | SchedulerMilestones
        | None
    ]
