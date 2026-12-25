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

"""Keep vLLM drafter weights derived from the target's in step with a refit.

vLLM can serve a drafter that shares the target's lm_head with a quantized copy
of that head (``speculative_config.draft_lm_head_quantization``), and some
drafters precompute weights from the target's (``refresh_derived_weights``).
Both are derived state. vLLM re-derives them when its own reload or weight
transfer replaces the target's weights (``on_target_weights_replaced``), and
swaps the copies out for their source heads while weights load
(``share_source_lm_heads`` / ``restore_quantized_lm_heads``), so that a
post-load pass never re-quantizes an already quantized copy.

A NeMo RL refit loads weights through the worker extension instead of vLLM's
weight-transfer API, so ``_weight_update_lifecycle`` does the same with these
helpers. With a vLLM that has neither, they do nothing. Imports vLLM lazily.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

SwapFns = tuple[Callable[[Any], None], Callable[..., None]]


def _lm_head_copy_swap_fns() -> SwapFns | None:
    """Return vLLM's ``(share_source_lm_heads, restore_quantized_lm_heads)``.

    None when the installed vLLM has no quantized lm_head copies.
    """
    try:
        from vllm.model_executor.layers.quantization.online.lm_head import (
            restore_quantized_lm_heads,
            share_source_lm_heads,
        )
    except ImportError:
        return None
    return share_source_lm_heads, restore_quantized_lm_heads


class QuantizedLmHeadSwap:
    """Give a drafter its quantized lm_head copies' source heads for one refit.

    While swapped out, the drafter loads and post-processes weights like a
    drafter that shares the unquantized target head: no refit weight loads into
    a copy, and ``process_weights_after_loading`` never re-runs on one.
    ``restore`` puts the copies back without re-deriving them, since the source
    heads may still be mid-update; ``refresh_target_derived_draft_weights``
    re-derives them once the target's weights are final.
    """

    def __init__(self) -> None:
        self._draft_model: Any = None
        self._restore_fn: Callable[..., None] | None = None

    @property
    def active(self) -> bool:
        return self._restore_fn is not None

    def start(self, draft_model: Any) -> bool:
        """Swap the copies in `draft_model` out (None: no drafter).

        Returns whether a swap is active.
        """
        if self.active:
            raise RuntimeError("QuantizedLmHeadSwap.start called twice")
        if draft_model is None:
            return False
        fns = _lm_head_copy_swap_fns()
        if fns is None:
            return False
        share, restore = fns
        # Set first, so that restore() also undoes a swap that failed midway.
        self._draft_model, self._restore_fn = draft_model, restore
        share(draft_model)
        return True

    def restore(self) -> None:
        """Swap the copies back in, without re-deriving them. Idempotent."""
        restore, self._restore_fn = self._restore_fn, None
        draft_model, self._draft_model = self._draft_model, None
        if restore is not None:
            restore(draft_model, refresh=False)


def refresh_target_derived_draft_weights(model_runner: Any) -> bool:
    """Re-derive draft weights computed from the target's, after a refit.

    Calls vLLM's ``GPUModelRunner.on_target_weights_replaced``, which refreshes
    quantized lm_head copies in place (CUDA graphs keep their pointers) and
    calls the drafter's ``refresh_derived_weights``, if any. Returns whether
    the runner has the hook.
    """
    hook = getattr(model_runner, "on_target_weights_replaced", None)
    if not callable(hook):
        return False
    hook()
    return True
