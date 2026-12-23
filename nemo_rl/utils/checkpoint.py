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
"""Checkpoint management utilities for the rl algorithm loop.

It handles logic at the algorithm level. Each RL Actor is expected to have its
own checkpoint saving function (called by the algorithm loop).
"""

import json
import os
import re
import threading
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import (
    Any,
    Callable,
    Iterator,
    Literal,
    Mapping,
    Optional,
    TypedDict,
    Union,
)

import numpy as np
import torch
import yaml
from hydra.utils import get_method
from pydantic import BaseModel, Field, model_validator

from nemo_rl.telemetry.instrumentation import (
    checkpoint_finalize_span,
    current_trace_carrier,
    remote_trace_context,
)
from nemo_rl.utils.checkpoint_storage import (
    CheckpointStorage,
    _parse_step,
    make_storage,
)
from nemo_rl.utils.path_utils import (
    as_path,
    is_msc_path,
    maybe_enable_msc,
    open_path,
    rmtree,
)

PathLike = Union[str, "os.PathLike[Any]"]


@contextmanager
def _finalize_telemetry(
    carrier: Mapping[str, str], step: Optional[int]
) -> Iterator[None]:
    """Open ``rl.checkpoint.finalize``, or carry on without it if that fails.

    Guarded because the block it wraps performs the rename that makes a
    checkpoint resumable, and nothing in this package lets observability decide
    whether that happens -- the same stance :meth:`_warn_on_delete_failure`
    takes for pruning. Unguarded, a lens incompatibility would surface as a
    failed save: the exception reaches ``finalize_pending`` as
    ``_finalize_error``, so the run dies reporting a checkpoint failure *and*
    skips the rename.

    Only entering is guarded. A failure inside the block is the checkpoint's
    own and must still reach both the span and the caller.
    """
    stack = ExitStack()
    try:
        stack.enter_context(remote_trace_context(carrier))
        stack.enter_context(checkpoint_finalize_span(step))
    # Deliberately broad: the point is that no failure from the telemetry stack,
    # whatever it is, reaches the caller from here.
    except Exception as e:
        stack.close()
        warnings.warn(
            f"Could not open the checkpoint finalization span: {e!r}. "
            "Finalization continues untraced; the checkpoint is unaffected.",
            stacklevel=2,
        )
    # Yielded outside the except block so that a rename which then also fails is
    # not reported as having happened "during handling" of the telemetry error,
    # which points the reader at observability instead of at the rename. A
    # closed ExitStack re-enters as an empty one, so this covers both paths.
    with stack:
        yield


def _load_megatron_common_state_dict(iteration_dir: Path) -> dict[str, Any]:
    """Load common state from either legacy or current MCore checkpoints."""
    # Keep the optional MCore dependency out of the Automodel imports.
    try:
        from megatron.core.dist_checkpointing import load_common_state_dict
    except ImportError as error:
        raise RuntimeError(
            "Megatron-Core is required to inspect optimizer state in the distributed "
            f"checkpoint at {iteration_dir}. Install NeMo-RL with the `mcore` extra."
        ) from error

    # MCore accepts Path today but deprecates it in favor of str.
    return load_common_state_dict(str(iteration_dir))


def _load_megatron_sharded_metadata_keys(iteration_dir: Path) -> set[str]:
    """Load the keys of tensors and objects stored in a torch_dist checkpoint."""
    try:
        from megatron.core.dist_checkpointing.serialization import (
            load_sharded_metadata,
        )
    except ImportError as error:
        raise RuntimeError(
            "Megatron-Core is required to inspect optimizer state in the distributed "
            f"checkpoint at {iteration_dir}. Install NeMo-RL with the `mcore` extra."
        ) from error

    return {str(key) for key in load_sharded_metadata(str(iteration_dir))}


def _is_megatron_optimizer_key(key: str) -> bool:
    """Return whether a flattened Megatron checkpoint key belongs to the optimizer."""
    # ChainedOptimizer prefixes every sharded key when a model has multiple
    # sub-optimizers (for example, dense and expert parameters in MoE models).
    key = re.sub(r"^chained_\d+\.", "", key)
    return key == "optimizer" or key.startswith(("optimizer.", "optimizer/"))


def validate_warm_start_checkpoint(
    warm_start: PathLike, model_component: str = "value"
) -> None:
    """Reject a warm-start checkpoint whose model subtree does not exist.

    This is the one checkpoint path that comes straight from user config, and
    get_resume_paths never stats it -- an unresolvable path would train a cold
    model behind a line claiming a warm start. Callers must gate this on a fresh
    run, since a resume ignores the warm start entirely.

    Args:
        warm_start: step_<n> directory the user pointed the warm start at. A Hydra
            override written as ``key=`` with an unset variable arrives as "".
        model_component: Subtree the seed must carry, matching get_resume_paths.
    """
    if not str(warm_start).strip():
        raise ValueError(
            "warm_start_value_checkpoint is empty. A Hydra override written as "
            "`ppo.warm_start_value_checkpoint=` with an unset variable produces "
            "this; point it at a step_<n> directory or drop the override."
        )
    if not (as_path(warm_start) / model_component / "weights").exists():
        raise ValueError(
            f"warm_start_value_checkpoint={str(warm_start)!r} has no "
            f"{model_component}/weights subtree, so the {model_component} model "
            "would silently start cold. Point it at a step_<n> directory from a "
            "critic-pretrain or PPO run."
        )


class PretrainedCheckpointConfig(TypedDict):
    """Configuration for restoring initial weights from a pre-existing Megatron checkpoint.

    When set, the policy will restore its initial weights from this checkpoint
    instead of loading them from ``model_name``. Supported by the Megatron backend
    only; the Automodel backend continues to use HuggingFace weights via ``model_name``.

    Attributes:
        path: Filesystem path or ``msc://profile/path`` URL to load.
            MSC profiles and a node-local cache are configured through ``MSC_CONFIG``.

            * For ``"megatron_bridge"`` format: may be either a **specific
              iteration directory** that contains a ``run_config.yaml`` file
              (e.g. ``/checkpoints/iter_0005000/``) or a **checkpoint root
              directory** that contains ``iter_*`` subdirectories.  When a
              root directory is given the latest ``iter_*`` subdirectory is
              used automatically.
            * For ``"megatron_lm"`` format: may be the checkpoint root directory
              (containing ``iter_*`` subdirectories and a
              ``latest_checkpointed_iteration.txt`` tracker file) or a specific
              iteration directory (e.g. ``/mlm_checkpoints/iter_0005000/``).
              The checkpoint must use the ``torch_dist`` format (i.e. contain a
              ``metadata.json`` file); the legacy ``torch`` format is not
              supported.

        format: Checkpoint format.  Use ``"megatron_bridge"`` for checkpoints
            saved by megatron-bridge (e.g. produced by a prior NeMo-RL run) and
            ``"megatron_lm"`` for checkpoints saved by upstream Megatron-LM.

    """

    path: str
    format: Literal["megatron_bridge", "megatron_lm"]


class CheckpointSaveConfig(BaseModel, extra="allow"):
    """When and what to save.

    Attributes:
        enabled (bool): Whether checkpoints are saved.
        metric_name (str | None): Name of the metric to use for determining best checkpoints.
            Must be of the form "val:<metric_name>" or "train:<metric_name>" to indicate whether
            the metric should be taken from the validation or training metrics. Required
            when enabled.
        higher_is_better (bool): Whether higher values of the metric indicate better performance.
            Only read when metric_name is set. Required when enabled.
        save_period (int): How often to save a checkpoint, in steps.
        keep_top_k (Optional[int]): Number of best checkpoints to keep. If None, all checkpoints are kept.
        ft_keep_latest_k (Optional[int]): Number of most recent checkpoints to keep for crash recovery.
        ft_save_period (Optional[int]): How often to save fault-tolerance checkpoints, in steps.
            When set, a checkpoint is saved every ft_save_period steps for crash recovery.
            Requires ft_keep_latest_k to control how many of these are retained.
        checkpoint_must_save_by (Optional[str]): Deadline in DD:HH:MM:SS, measured from job start,
            by which a checkpoint is saved. None disables it.
        save_optimizer (bool): Whether to save optimizer state with checkpoints.
        save_data_plane (bool): Whether SingleController checkpoints include the
            native TQ snapshot and replay-buffer metadata. Supported by the simple
            and mooncake_cpu backends; no backend-specific checkpoint switch is needed.
        publish_hooks (list[str]): Dotted paths of callables notified once a
            checkpoint is published (see ``CheckpointManager`` for the contract).
    """

    enabled: bool
    # Defaulted so that `save: {enabled: false}` is a complete section; the
    # validator below keeps both required when saving is on.
    metric_name: str | None = None
    higher_is_better: bool = True
    save_period: int = 10
    keep_top_k: Optional[int] = None
    ft_keep_latest_k: Optional[int] = None
    ft_save_period: Optional[int] = None
    checkpoint_must_save_by: Optional[str] = None
    save_optimizer: bool = True
    save_data_plane: bool = False
    publish_hooks: list[str] = []

    @model_validator(mode="after")
    def _require_metric_when_enabled(self) -> "CheckpointSaveConfig":
        missing = sorted({"metric_name", "higher_is_better"} - self.model_fields_set)
        if self.enabled and missing:
            raise ValueError(
                f"checkpointing.save is missing {missing}; they are required when "
                "checkpointing.save.enabled is true."
            )
        return self


class CheckpointLoadConfig(BaseModel, extra="allow"):
    """What to load at startup.

    Attributes:
        load_replay_buffer (bool): Whether async GRPO or SingleController restores
            replay-buffer state when resuming from a checkpoint. When False, a
            frontier-aligned async resume or a single-dataloader SingleController
            native TQ resume regenerates the buffered prompt groups on the current
            policy instead of reusing completed groups. Checkpointed SingleController
            runs with multiple dataloaders require both save.save_data_plane and
            load_replay_buffer to be True.
        pretrained_checkpoint (Optional[PretrainedCheckpointConfig]): Megatron checkpoint overriding
            policy.pretrained_checkpoint for the initial weights when nothing is resumed.
            None leaves the policy setting unchanged; model_name supplies the weights when
            neither setting specifies a checkpoint.
    """

    load_replay_buffer: bool = True
    pretrained_checkpoint: Optional[PretrainedCheckpointConfig] = None


# The section that each key of the flat pre-split checkpointing layout moved into.
FLAT_CHECKPOINTING_KEY_SECTIONS: dict[str, str] = {
    **dict.fromkeys(CheckpointSaveConfig.model_fields, "save"),
    **dict.fromkeys(CheckpointLoadConfig.model_fields, "load"),
}


def nest_flat_checkpointing_keys(data: Mapping[str, Any]) -> dict[str, Any]:
    """Move the flat keys of a checkpointing block into its save and load sections.

    A flat key wins over the nested value. Keys that belong to neither section
    stay where they are.

    Args:
        data: A checkpointing block in the flat layout, the nested one, or both.

    Returns:
        A copy of data in the nested layout.
    """
    data = dict(data)
    flat: dict[str, dict[str, Any]] = {}
    for key, section in FLAT_CHECKPOINTING_KEY_SECTIONS.items():
        if key in data:
            flat.setdefault(section, {})[key] = data.pop(key)
    for section, values in flat.items():
        nested = data.get(section) or {}
        if isinstance(nested, BaseModel):
            nested = nested.model_dump(exclude_unset=True)
        data[section] = {**nested, **values}
    return data


class CheckpointingConfig(BaseModel, extra="allow"):
    """Configuration for checkpoint management.

    The flat layout from before the save/load split still loads: its keys are
    moved into ``save`` and ``load``, and a flat key wins over the nested value.
    ``parse_hydra_overrides`` applies the same move before the CLI overrides, so
    ``checkpointing.<key>=...`` overrides set the nested key.

    Attributes:
        checkpoint_dir (PathLike): Directory where checkpoints are saved and resumed from.
        save (CheckpointSaveConfig): When and what to save.
        load (CheckpointLoadConfig): What to load at startup.
    """

    checkpoint_dir: PathLike
    save: CheckpointSaveConfig
    load: CheckpointLoadConfig = Field(default_factory=CheckpointLoadConfig)

    @model_validator(mode="before")
    @classmethod
    def _nest_flat_keys(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        return nest_flat_checkpointing_keys(data)


_AUTOMODEL_ONLY_CHECKPOINT_FIELDS = frozenset(
    {
        "model_save_format",
        "save_consolidated",
        "single_rank_consolidation",
        "consolidation_timeout_minutes",
        "model_cache_dir",
        "model_repo_id",
        "is_peft",
        "peft_config",
        "is_async",
    }
)


@dataclass(frozen=True)
class PublishedCheckpoint:
    """A checkpoint that has just been published, as passed to publish hooks.

    Attributes:
        step (int): Training step the checkpoint was saved at.
        path (str): Published ``step_N`` directory; may be a URI such as
            ``msc://profile/run/step_N``.
        is_periodic (bool): Whether ``step`` is a multiple of ``save_period``.
            Fault-tolerance, time-limit, early-stop and last-step saves are
            periodic only when their step is a multiple of ``save_period``,
            so a hook that skips non-periodic saves can miss the final model.
            Retention keeps periodic checkpoints (limited by ``keep_top_k``
            when that is set). It keeps a non-periodic one only while it is
            the latest or among the latest ``ft_keep_latest_k``. When neither
            is set, retention deletes nothing.
    """

    step: int
    path: str
    is_periodic: bool


class CheckpointManager:
    """Manages model checkpoints during training.

    This class handles creating checkpoint dirs, saving training info, and
    configurations. It also provides utilities for keeping just the top-k checkpoints.
    The checkpointing structure looks like this:
    ```
    checkpoint_dir/
        step_0/
            training_info.json
            config.yaml
            policy.py (up to the algorithm loop to save here)
            policy_optimizer.py (up to the algorithm loop to save here)
            ...
        step_1/
            ...
    ```

    Publish hooks (``checkpointing.save.publish_hooks``) are called as
    ``hook(checkpoint: PublishedCheckpoint)`` once a checkpoint is published, in
    config order on the thread that publishes it (the background finalization
    thread for ``begin_finalization``). Hooks are not called when the write or the
    publication fails. A hook that raises is reported as a warning and not
    retried; the checkpoint stays published. Hooks delay the next
    finalization and ``shutdown()``, so they should be bounded. A published
    checkpoint may still be removed later by the retention settings.

    Attributes: Derived from the CheckpointingConfig.
    """

    def __init__(self, config: CheckpointingConfig):
        """Initialize the checkpoint manager.

        Args:
            config (CheckpointingConfig)
        """
        # These fields no longer exist on the schema, so legacy keys arrive via
        # extra="allow" — check model_extra rather than the field set.
        automodel_only_fields = sorted(
            _AUTOMODEL_ONLY_CHECKPOINT_FIELDS.intersection(config.model_extra or {})
        )
        if automodel_only_fields:
            raise ValueError(
                "Automodel-only fields are not supported under the top-level "
                f"checkpointing config: {', '.join(automodel_only_fields)}. "
                "Configure model_save_format, save_consolidated, "
                "single_rank_consolidation, and consolidation_timeout_minutes "
                "under policy.automodel_cfg (and value.automodel_cfg for value "
                "models); remove the remaining fields because they are managed "
                "internally."
            )

        save = config.save
        self.checkpoint_dir = as_path(config.checkpoint_dir)
        self._storage = make_storage(config.checkpoint_dir)
        self.metric_name: str | None = save.metric_name
        self.higher_is_better = save.higher_is_better
        self.keep_top_k = save.keep_top_k
        self.save_period: int = save.save_period
        self.ft_keep_latest_k: int | None = save.ft_keep_latest_k
        self.save_optimizer = save.save_optimizer
        self._publish_hooks: list[Callable[[PublishedCheckpoint], None]] = [
            get_method(name) for name in save.publish_hooks
        ]

        # Async finalization state
        self._finalize_thread: Optional[threading.Thread] = None
        self._pending_checkpoint_path: Optional[PathLike] = None
        self._finalize_error: Optional[Exception] = None
        self._delete_executor = ThreadPoolExecutor(max_workers=1)

    @staticmethod
    def get_resume_paths(
        last_checkpoint_path: Optional[PathLike],
        *,
        model_component: Literal["policy", "value"] = "policy",
    ) -> tuple[Optional[Path], Optional[Path]]:
        """Get weights and optimizer paths for resuming from a checkpoint.

        Args:
            last_checkpoint_path: Path to the last checkpoint, or None if starting fresh.
            model_component: Model subtree to resolve. Policy is the default for
                backward compatibility with algorithms that only checkpoint a policy.

        Returns:
            Tuple of (weights_path, optimizer_path). Both are None if no checkpoint.
            optimizer_path is None if checkpoint exists but optimizer state was not saved.
        """
        if last_checkpoint_path:
            component_path = as_path(last_checkpoint_path) / model_component
            weights_path = component_path / "weights"
            optimizer_path = component_path / "optimizer"

            # Automodel path
            if optimizer_path.exists():
                return weights_path, optimizer_path

            # Megatron path. MCore's public loader supports both legacy checkpoints,
            # which store common state in common.pt, and current torch_dist
            # checkpoints, which embed it as a common_state ShardedObject.
            iteration_dir = weights_path / "iter_0000000"
            is_megatron_checkpoint = (iteration_dir / "common.pt").exists() or (
                iteration_dir / "metadata.json"
            ).exists()
            if is_megatron_checkpoint:
                maybe_enable_msc(iteration_dir)
                common_state_dict = _load_megatron_common_state_dict(iteration_dir)
                if "optimizer" in common_state_dict:
                    # In Megatron, optimizer_path is only a flag to indicate that the optimizer
                    # state is embedded in the weights_path. We will actually load the optimizer
                    # state from the weights_path.
                    return weights_path, optimizer_path

                # Modern torch_dist checkpoints shard optimizer tensors separately
                # from the common state. Inspect stored keys rather than trusting
                # run_config.save_optim, which only records configuration intent.
                if (iteration_dir / "metadata.json").exists():
                    sharded_keys = _load_megatron_sharded_metadata_keys(iteration_dir)
                    if any(_is_megatron_optimizer_key(key) for key in sharded_keys):
                        return weights_path, optimizer_path

            warnings.warn(
                f"Optimizer state not found at {optimizer_path} (Automodel path), and no embedded "
                f"optimizer state detected under {weights_path} (Megatron path). "
                "Optimizer will be freshly initialized.",
                stacklevel=2,
            )
            optimizer_path = None
            return weights_path, optimizer_path
        return None, None

    def init_tmp_checkpoint(
        self,
        step: int,
        training_info: Mapping[str, Any],
        run_config: Optional[BaseModel] = None,
    ) -> PathLike:
        """Initialize a temporary checkpoint directory.

        Creates a temporary directory for a new checkpoint and saves training info
        and configuration. The directory is named 'tmp_step_{step}' and will be renamed
        to 'step_{step}' when the checkpoint is completed. MSC writes directly to
        a fresh step prefix and publishes an ``_SUCCESS`` object on completion.
        We do it this way to allow the algorithm loop to save any files it wants to save
        in a safe, temporary directory.

        Args:
            step (int): The training step number.
            training_info (dict[str, Any]): Dictionary containing training metrics and info.
            run_config (Optional[BaseModel]): Optional configuration for the training run.

        Returns:
            PathLike: Path to the temporary checkpoint directory.
        """
        save_dir = self._storage.begin(step)
        save_path = as_path(save_dir)

        # save training info
        with open_path(save_path / "training_info.json", "w") as f:
            # make any numpy items serializable
            serializable_training_info = dict(training_info)
            for k, v in serializable_training_info.items():
                if isinstance(v, torch.Tensor) or isinstance(v, np.ndarray):
                    serializable_training_info[k] = v.item()
            json.dump(serializable_training_info, f)

        # save config
        if run_config is not None:
            with open_path(save_path / "config.yaml", "w") as f:
                # JSON mode converts enums and other Pydantic-supported scalar
                # types to the primitive values expected by safe YAML.
                yaml.safe_dump(run_config.model_dump(mode="json"), f)

        return save_dir

    def finalize_checkpoint(self, checkpoint_path: PathLike) -> None:
        """Complete a checkpoint synchronously (rename + delete old).

        This is the original synchronous API, preserved for backward
        compatibility. For async-aware usage, prefer begin_finalization() +
        finalize_pending().

        Args:
            checkpoint_path (PathLike): Path to the temporary checkpoint directory.
        """
        self._run_publish_hooks(self._storage.publish(checkpoint_path))
        self.remove_old_checkpoints()

    def _run_publish_hooks(self, published: str) -> None:
        step = _parse_step(Path(published).name)
        if step is None:
            return
        checkpoint = PublishedCheckpoint(step, published, step % self.save_period == 0)
        for hook in self._publish_hooks:
            try:
                hook(checkpoint)
            except Exception as e:
                warnings.warn(
                    f"Checkpoint publish hook {hook!r} failed for step {step}: {e!r}",
                    stacklevel=2,
                )

    def begin_finalization(
        self,
        checkpoint_path: PathLike,
        wait_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        """Start background finalization of a checkpoint.

        Spawns a daemon thread that calls wait_fn (blocks until async writers
        finish), renames tmp_step_N to step_N, then queues old-checkpoint
        deletion. All writes to checkpoint_path must be complete before calling
        this. If a previous finalization is still active, blocks until it
        completes.

        Args:
            checkpoint_path: Path to tmp_step_N directory from init_tmp_checkpoint().
            wait_fn: Callable that blocks until all async writes are complete.
                For Megatron async save: policy.finalize_async_save.
                For sync saves: None (rename immediately).
        """
        self.finalize_pending()
        self._pending_checkpoint_path = as_path(checkpoint_path)
        self._finalize_error = None
        # The step is only in the staging dir name (tmp_step_<n>); None if it
        # does not parse, since this only labels a span.
        try:
            step = int(Path(checkpoint_path).name.split("_")[2])
        except (IndexError, ValueError):
            step = None
        # Captured here because a bare Thread starts with an empty context: read
        # it on the worker instead and the finalize span re-roots into a trace of
        # its own, detached from the run that produced the checkpoint.
        carrier = current_trace_carrier()

        def _finalize():
            # The work is inside the span so a failed wait or rename is recorded
            # on it, and the span is entered through a guard so the reverse
            # cannot happen: telemetry must not be what skips the rename.
            try:
                with _finalize_telemetry(carrier, step):
                    if wait_fn is not None:
                        wait_fn()
                    published = self._storage.publish(checkpoint_path)
                    self._run_publish_hooks(published)
                    # Prune old checkpoints off the critical path. Surface any
                    # failure via a done-callback so a broken delete is not
                    # silently swallowed (the discarded Future would otherwise
                    # hide it).
                    delete_future = self._delete_executor.submit(
                        self.remove_old_checkpoints
                    )
                    delete_future.add_done_callback(self._warn_on_delete_failure)
            except Exception as e:
                self._finalize_error = e
            finally:
                self._pending_checkpoint_path = None

        self._finalize_thread = threading.Thread(target=_finalize, daemon=True)
        self._finalize_thread.start()

    def finalize_pending(self) -> None:
        """Block until the in-flight rename completes. Does NOT wait for deletion.

        Re-raises any exception that occurred in the background thread.
        No-op if nothing is pending. Safe to call multiple times.
        """
        if self._finalize_thread is not None:
            self._finalize_thread.join()
            self._finalize_thread = None
        if self._finalize_error is not None:
            err = self._finalize_error
            self._finalize_error = None
            raise RuntimeError("Background checkpoint finalization failed") from err

    def shutdown(self) -> None:
        """Block until rename + all queued deletions complete. Call at training exit.

        Safe to call multiple times.
        """
        self.finalize_pending()
        self._delete_executor.shutdown(wait=True)
        self._delete_executor = ThreadPoolExecutor(max_workers=1)

    @staticmethod
    def _warn_on_delete_failure(future: "Future[None]") -> None:
        """Surface background old-checkpoint deletion errors as warnings.

        Deletion is best-effort cleanup that runs off the critical path, so a
        failure should not abort training — but it must not be silent either.
        """
        exc = future.exception()
        if exc is not None:
            warnings.warn(
                f"Failed to prune old checkpoints in the background: {exc!r}. "
                "Training is unaffected, but stale checkpoints may remain on disk.",
                stacklevel=2,
            )

    def __enter__(self) -> "CheckpointManager":
        """Enter a context that guarantees shutdown() flushes on exit."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        """Flush pending finalizations when leaving the context.

        If an exception is already propagating out of the ``with`` block, the
        flush is best-effort and never masks the original exception. On a normal
        exit, finalization errors propagate so a failed final checkpoint is not
        silently dropped. Always returns ``False`` so exceptions are re-raised.
        """
        if exc_type is not None:
            try:
                self.shutdown()
            except Exception:
                warnings.warn(
                    "Checkpoint finalization failed while handling an exception; "
                    "the original exception will be re-raised.",
                    stacklevel=2,
                )
            return False
        self.shutdown()
        return False

    @property
    def has_pending_finalization(self) -> bool:
        """Whether a background finalization is in-flight."""
        return self._pending_checkpoint_path is not None

    def remove_old_checkpoints(self, exclude_latest: bool = True) -> None:
        """Remove checkpoints that exceed the configured retention limits.

        Retention rules are applied as a union — a checkpoint survives if any
        rule retains it:

        Periodic retention: save_period-aligned checkpoints (step % save_period == 0)
        are always retained. If keep_top_k is set, only the top-k best among them
        are kept; otherwise all periodic checkpoints survive indefinitely.

        keep_top_k: limits periodic checkpoint retention to the top-k best.
        The "best" are determined by:
        - If a metric is provided: the metric value and the higher_is_better setting.
          When multiple checkpoints share the same metric value, more recent
          checkpoints (higher step numbers) are preferred.
        - If no metric is provided: recency. The most recent k are kept.

        ft_keep_latest_k: retains the most recent k checkpoints for crash recovery.
        Applied to all checkpoints regardless of save_period alignment.
        Purely recency-based — metrics are not considered.

        Args:
            exclude_latest (bool): Whether to protect the most recent checkpoint
                from deletion.
        """
        checkpoint_history = _load_checkpoint_history(self._storage)
        if not checkpoint_history:
            return
        if self.keep_top_k is None and self.ft_keep_latest_k is None:
            return

        latest_step = max(step for step, _, _ in checkpoint_history)
        protected_steps: set[int] = set()

        if exclude_latest:
            protected_steps.add(latest_step)

        periodic_history = [
            (s, p, m) for s, p, m in checkpoint_history if s % self.save_period == 0
        ]

        if self.keep_top_k is not None:
            # keep_top_k limits which periodic checkpoints survive
            if self.metric_name is None:
                periodic_history.sort(key=lambda x: x[0], reverse=True)
            else:
                # sort by metric value first, then by step number (for equal metrics, prefer more recent)
                if self.higher_is_better:
                    # For higher_is_better=True: higher metric values first, then higher step numbers
                    periodic_history.sort(
                        key=lambda x: (x[2].get(self.metric_name, -float("inf")), x[0]),
                        reverse=True,
                    )
                else:
                    # For higher_is_better=False: lower metric values first, then higher step numbers for equal values
                    periodic_history.sort(
                        key=lambda x: (x[2].get(self.metric_name, float("inf")), -x[0]),
                    )
            protected_steps.update(s for s, _, _ in periodic_history[: self.keep_top_k])
        else:
            # Without keep_top_k, all periodic checkpoints are retained
            protected_steps.update(s for s, _, _ in periodic_history)

        # ft_keep_latest_k: retain the most recent k checkpoints for crash recovery
        if self.ft_keep_latest_k is not None:
            by_step = sorted(checkpoint_history, key=lambda x: x[0], reverse=True)
            protected_steps.update(s for s, _, _ in by_step[: self.ft_keep_latest_k])

        for step, path, _ in checkpoint_history:
            if step not in protected_steps:
                print(f"Removing checkpoint {path} (step {step})")
                rmtree(path)

    def get_best_checkpoint_path(self) -> Optional[str]:
        """Get the path to the best checkpoint based on the metric.

        Returns the path to the checkpoint with the best metric value. If no checkpoints
        exist, returns None. If some checkpoints are missing the metric, they are filtered
        out with a warning. If no checkpoints have the metric, returns the latest checkpoint.

        Returns:
            Optional[str]: Path to the best checkpoint, or None if no checkpoints exist.
        """
        checkpoint_history = _load_checkpoint_history(self._storage)
        if len(checkpoint_history) == 0:
            return None

        # Filter checkpoints that have the metric
        valid_checkpoints = [c for c in checkpoint_history if self.metric_name in c[2]]
        ignored_count = len(checkpoint_history) - len(valid_checkpoints)

        if ignored_count > 0:
            ignored_steps = [
                c[0] for c in checkpoint_history if self.metric_name not in c[2]
            ]
            warnings.warn(
                f"Ignoring {ignored_count} checkpoint(s) at step(s) {ignored_steps} that do not have "
                f"metric '{self.metric_name}'. Consider enabling val_at_end or adjusting val_period "
                f"to align with max_steps."
            )

        if len(valid_checkpoints) == 0:
            warnings.warn(
                f"No checkpoints contain metric '{self.metric_name}'. Returning latest checkpoint. "
                f"Consider enabling val_at_end or adjusting val_period to align with max_steps."
            )
            return self.get_latest_checkpoint_path()

        # Sort by metric value first, then by step number so that when multiple
        # checkpoints share the best metric value the most recent one (highest step)
        # is returned. This matches the tie-breaking used by remove_old_checkpoints,
        # which keeps the more recent checkpoint on equal metrics.
        if self.higher_is_better:
            valid_checkpoints.sort(
                key=lambda x: (x[2][self.metric_name], x[0]), reverse=True
            )
        else:
            valid_checkpoints.sort(key=lambda x: (x[2][self.metric_name], -x[0]))
        return str(valid_checkpoints[0][1])

    def get_latest_checkpoint_path(self) -> Optional[str]:
        """Get the path to the latest checkpoint.

        Returns the path to the checkpoint with the highest step number.

        Returns:
            Optional[str]: Path to the latest checkpoint, or None if no checkpoints exist.
        """
        steps = self._storage.published_steps()
        return steps[-1][1] if steps else None

    def load_training_info(
        self, checkpoint_path: Optional[PathLike] = None
    ) -> Optional[dict[str, Any]]:
        """Load the training info from a checkpoint.

        Args:
            checkpoint_path (Optional[PathLike]): Path to the checkpoint. If None,
                returns None.

        Returns:
            Optional[dict[str, Any]]: Dictionary containing the training info, or None if
                checkpoint_path is None.
        """
        if checkpoint_path is None:
            return None
        with open_path(str(checkpoint_path) + "/training_info.json") as f:
            return json.load(f)

    def update_published_training_info(
        self, step: int, updates: Mapping[str, Any]
    ) -> bool:
        """Update a published step's metrics without replacing its checkpoint data."""
        published = dict(self._storage.published_steps()).get(step)
        if published is None:
            return False
        info = self.load_training_info(published)
        assert info is not None
        info.update(updates)
        metadata_path = as_path(published) / "training_info.json"
        if is_msc_path(metadata_path):
            with open_path(metadata_path, "w") as f:
                json.dump(info, f)
        else:
            with NamedTemporaryFile(
                mode="w", dir=metadata_path.parent, delete=False
            ) as f:
                temp_path = Path(f.name)
                try:
                    json.dump(info, f)
                    f.close()
                    temp_path.chmod(metadata_path.stat().st_mode & 0o777)
                    temp_path.replace(metadata_path)
                finally:
                    temp_path.unlink(missing_ok=True)
        return True


def _load_checkpoint_history(
    storage: CheckpointStorage,
) -> list[tuple[int, PathLike, dict[str, Any]]]:
    """Load the history of checkpoints and their metrics.

    Args:
        storage (CheckpointStorage): Storage holding the checkpoints.

    Returns:
        list[tuple[int, PathLike, dict[str, Any]]]: List of tuples containing
            (step_number, checkpoint_path, info) for each checkpoint.
    """
    steps = storage.published_steps()

    def read_info(step_dir: str) -> Optional[dict[str, Any]]:
        try:
            with open_path(step_dir + "/training_info.json") as f:
                return json.load(f)
        except FileNotFoundError:
            return None

    # One GET per step on object storage; read them concurrently instead of one by one.
    with ThreadPoolExecutor(max_workers=8) as pool:
        infos = list(pool.map(read_info, [step_dir for _, step_dir in steps]))
    return [
        (step, step_dir, info)
        for (step, step_dir), info in zip(steps, infos)
        if info is not None
    ]
