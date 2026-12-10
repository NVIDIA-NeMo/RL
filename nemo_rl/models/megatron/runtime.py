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

"""NeMo RL worker lifecycle using Megatron-LM's native training components."""

import os
import random
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import numpy as np
import torch
import yaml
from megatron.core import dist_checkpointing, tensor_parallel
from megatron.core.distributed import DistributedDataParallel
from megatron.core.distributed.distributed_data_parallel_config import (
    DistributedDataParallelConfig,
)
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
    FullyShardedDataParallelV1,
    FullyShardedDataParallelV2,
)
from megatron.core.optimizer import (
    get_megatron_optimizer,
    get_standard_config_overrides,
    get_mup_config_overrides,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import (
    StragglerDetector,
    get_attr_wrapped_model,
    get_model_config,
)
from megatron.training.checkpointing import (
    load_checkpoint,
    checkpoint_exists as root_checkpoint_exists,
    get_load_checkpoint_path,
)
from megatron.training.config import PretrainConfigContainer
from megatron.training.global_vars import get_train_state
from megatron.training.models.base import ModelConfig
from megatron.training.peft.utils import checkpoint_kwargs as peft_checkpoint_kwargs
from megatron.training.state import TrainState
from megatron.training.training import get_optimizer_param_scheduler


@dataclass
class MegatronWorkerState:
    """Worker-owned config and the native progress object used by checkpointing."""

    cfg: PretrainConfigContainer
    train_state: TrainState
    start_time: float
    straggler_timer: StragglerDetector

    @classmethod
    def from_initialized_runtime(
        cls, cfg: PretrainConfigContainer
    ) -> "MegatronWorkerState":
        return cls(cfg, get_train_state(), time.time(), StragglerDetector())


def get_pg_collection(
    model: MegatronModule | list[MegatronModule],
) -> ProcessGroupCollection:
    """Read the model's explicit communication groups through its wrappers."""
    chunk = model[0] if isinstance(model, list) else model
    return get_attr_wrapped_model(chunk, "pg_collection", allow_none=False)


def build_model(
    model_config: ModelConfig,
    ddp_config: DistributedDataParallelConfig,
    *,
    pg_collection: ProcessGroupCollection,
    pre_wrap_hook: list[Callable] | None = None,
    mixed_precision_wrapper: Callable = Float16Module,
    wrap_with_ddp: bool = True,
    use_torch_fsdp2: bool = False,
    overlap_param_gather_with_optimizer_step: bool = False,
    data_parallel_random_init: bool = False,
) -> list[MegatronModule]:
    """Build stages without attaching worker hooks to serialized model metadata."""
    config = replace(
        model_config,
        pre_wrap_hooks=[*model_config.pre_wrap_hooks, *(pre_wrap_hook or [])],
    )
    from megatron.bridge.conversion.model_builder import build_distributed_models

    return build_distributed_models(
        config,
        pg_collection=pg_collection,
        ddp_config=ddp_config,
        use_megatron_fsdp=ddp_config.use_megatron_fsdp,
        use_torch_fsdp2=use_torch_fsdp2,
        overlap_param_gather_with_optimizer_step=overlap_param_gather_with_optimizer_step,
        data_parallel_random_init=data_parallel_random_init,
        mixed_precision_wrapper=mixed_precision_wrapper,
        wrap_with_ddp=wrap_with_ddp,
    )


def setup_optimizer(
    cfg: PretrainConfigContainer, model: list[MegatronModule], override_provider: Any
) -> tuple[Any, Any]:
    """Construct Core parameter groups and MLM's sample-count scheduler."""
    overrides = get_standard_config_overrides(cfg.optimizer)
    if override_provider is not None:
        overrides = override_provider.build_config_overrides(cfg.optimizer)
    model_config = get_model_config(model[0])
    if model_config.use_mup:
        overrides = {
            **(overrides or {}),
            **(
                get_mup_config_overrides(
                    config=cfg.optimizer,
                    mup_width_mult=model_config.mup_width_mult,
                    optimizer_type=cfg.optimizer.optimizer,
                )
                or {}
            ),
        }
    optimizer = get_megatron_optimizer(
        cfg.optimizer,
        model,
        config_overrides=overrides,
        use_gloo_process_groups=cfg.dist.use_gloo_process_groups,
    )
    return optimizer, get_optimizer_param_scheduler(optimizer)


def load_worker_checkpoint(
    state: MegatronWorkerState,
    model: list[MegatronModule],
    optimizer: Any,
    scheduler: Any,
    *,
    checkpointing_context: dict,
    restore_training_state: bool,
    skip_load_to_model_and_opt: bool = False,
) -> None:
    """Select policy resume or an auxiliary weights-only load explicitly."""
    checkpoint = state.cfg.checkpoint
    resume = checkpoint_exists(checkpoint.load)
    selected = checkpoint.load if resume else checkpoint.pretrained_checkpoint
    if selected is None:
        raise FileNotFoundError("No checkpoint selected for this worker load")
    if resume:
        require_native_checkpoint_metadata(selected)
        if (
            restore_training_state
            and checkpoint.load_optim
            and state.cfg.scheduler.override_opt_param_scheduler
            and optimizer is not None
        ):
            if any(
                not group.get("is_decoupled_lr", False)
                and (
                    group.get("max_lr", state.cfg.optimizer.lr)
                    != state.cfg.optimizer.lr
                    or group.get("min_lr", state.cfg.optimizer.min_lr)
                    != state.cfg.optimizer.min_lr
                )
                for group in optimizer.param_groups
            ):
                raise NotImplementedError(
                    "Native MLM scheduler override on resume overwrites draft parameter-group "
                    "learning rates; disable override_opt_param_scheduler for this resume."
                )
    root, step = checkpoint_load_selector(
        selected, checkpoint.ckpt_step if resume else None
    )
    load_checkpoint(
        model,
        optimizer,
        scheduler,
        checkpointing_context=checkpointing_context,
        skip_load_to_model_and_opt=skip_load_to_model_and_opt,
        load_dir=root,
        pretrained_checkpoint=None,
        ckpt_step=step,
        non_persistent_ckpt_type=None,
        finetune=checkpoint.finetune or not resume,
        load_optim=checkpoint.load_optim and restore_training_state,
        load_rng=checkpoint.load_rng and restore_training_state,
        restore_training_state=restore_training_state,
        record_finetune=restore_training_state,
        **peft_checkpoint_kwargs(model, state.cfg),
    )


def checkpoint_exists(path: str | None) -> bool:
    """Recognize the roots and concrete torch_dist directories accepted by RL."""
    return path is not None and (
        root_checkpoint_exists(path)
        or dist_checkpointing.check_is_distributed_checkpoint(path)
    )


def checkpoint_load_selector(path: str, step: int | None) -> tuple[str, int | None]:
    """Translate a concrete iteration directory into MLM's root/step selector."""
    if not dist_checkpointing.check_is_distributed_checkpoint(path):
        return path, step
    root, name = os.path.split(path.rstrip("/"))
    match = re.fullmatch(r"iter_(\d+)", name)
    if match is None:
        raise NotImplementedError(
            "MLM training loads require a checkpoint root or an iter_N directory; "
            f"direct checkpoint {path!r} has no native iteration selector."
        )
    iteration = int(match.group(1))
    if step is not None and step != iteration:
        raise ValueError("Checkpoint path and ckpt_step select different iterations")
    # The pinned native selector tests ckpt_step by truthiness; never let step zero
    # accidentally select a newer tracker or a missing root.
    if iteration == 0:
        from megatron.training.config import CheckpointConfig

        selected = get_load_checkpoint_path(root, CheckpointConfig())
        if os.path.normpath(selected) != os.path.normpath(path):
            raise NotImplementedError(
                "Pinned MLM cannot explicitly select iteration zero unless the root tracker "
                "also selects zero. An upstream checkpoint selector fix is required."
            )
    return root, iteration


def checkpoint_directory(path: str) -> str:
    """Resolve a root for metadata reads, preserving explicit iteration paths."""
    if dist_checkpointing.check_is_distributed_checkpoint(path):
        return path
    from megatron.training.config import CheckpointConfig

    return get_load_checkpoint_path(path, CheckpointConfig())


def require_native_checkpoint_metadata(path: str) -> None:
    """Reject legacy training resumes before MLM can reinterpret their progress."""
    from nemo_rl.utils.path_utils import open_path

    metadata_path = os.path.join(checkpoint_directory(path), "run_config.yaml")
    with open_path(metadata_path, "r") as metadata_file:
        metadata = yaml.safe_load(metadata_file)
    model = metadata.get("model", {}) if isinstance(metadata, dict) else {}
    if not isinstance(model, dict) or "_builder_" not in model:
        raise NotImplementedError(
            "Legacy standalone Bridge resumes require an upstream model metadata "
            "and scheduler-progress migration. Use a native MLM checkpoint. "
            f"Checkpoint: {path}"
        )


def configure_model_gradients(
    model: list[MegatronModule], cfg: PretrainConfigContainer, optimizer: Any
) -> None:
    """Bind schedule callbacks while leaving RL responsible for loss normalization."""
    config = get_model_config(model[0])
    wrapper = model[0]

    def callbacks(name):
        functions = [getattr(chunk, name) for chunk in model]
        return functions[0] if len(functions) == 1 else functions

    if isinstance(wrapper, FullyShardedDataParallelV2) or (
        isinstance(wrapper, (DistributedDataParallel, FullyShardedDataParallelV1))
        and cfg.ddp.overlap_grad_reduce
    ):
        config.no_sync_func = callbacks("no_sync")
        if cfg.dist.align_grad_reduce:
            config.grad_sync_func = callbacks("start_grad_sync")
    if cfg.optimizer.overlap_param_gather and cfg.ddp.align_param_gather:
        config.param_sync_func = callbacks("start_param_sync")
    if optimizer is not None:
        config.grad_scale_func = optimizer.scale_loss
        if config.finalize_model_grads_func is None:
            config.finalize_model_grads_func = partial(
                finalize_model_grads, pg_collection=get_pg_collection(model)
            )


@contextmanager
def preserve_rng_state() -> Iterator[None]:
    """Keep disposable RL warmups from advancing any training random stream."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    tracker = tensor_parallel.get_cuda_rng_tracker()
    graph_safe = tensor_parallel.is_graph_safe_cuda_rng_tracker(tracker)
    states = {
        name: tensor_parallel.convert_cuda_rng_state(value).clone()
        for name, value in tracker.get_states().items()
    }
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            tracker.set_states(
                {
                    name: tensor_parallel.convert_cuda_rng_state(
                        value, to_graphable=graph_safe
                    )
                    for name, value in states.items()
                }
            )
