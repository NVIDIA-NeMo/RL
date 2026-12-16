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
"""Policy update for rows that share a prompt, with a selectable prompt-side backward pass.

The loss sits on response tokens only, so the parameter gradient is the sum of a
response-side term (the prompt's attention keys and values held constant) and a
prompt-side term (the path through the prompt's own computation). One update runs

1. the shared prompt once without a graph and keeps its keys and values (prefill);
2. every row's remaining tokens against those keys and values, with a graph (replay).
   Its backward pass gives the response-side term and the gradient of the loss with
   respect to every prompt key and value;
3. optionally the prompt again with a graph, feeding the gradients of step 2 into its
   keys and values (prompt backward). On all prompt positions this adds the exact
   prompt-side term. On selected positions it adds the part of that term that flows
   through them, at a cost in proportion to their number.

The model is a Hugging Face Qwen2 or Qwen3 causal LM with an attention implementation
registered in transformers' `ALL_ATTENTION_FUNCTIONS` ("sdpa", the default, or a
flash-attention one; not "eager").
"""

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal, Optional, Self

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field, model_validator
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

# Model types whose forward takes the already prepared attention-mask mapping that
# `SharedPromptUpdate` passes, and on which the update is tested.
SUPPORTED_MODEL_TYPES = ("qwen2", "qwen3")
# Bytes of attention weights that one piece of the selected-position attention may hold.
SELECTED_ATTENTION_WEIGHT_BYTES = 8 << 30


class PromptGradientConfig(BaseModel, extra="forbid"):
    """Which prompt positions get a backward pass (`policy.prompt_gradient`).

    Attributes:
        mode: "exact" runs the backward pass on every prompt position and gives the
            gradient of the ordinary update. "detached" runs none, which drops the
            prompt-side term. "sparse" runs it on the positions that the fields
            below select.
        num_leading_positions: Sparse mode: number of first prompt positions selected.
        num_trailing_positions: Sparse mode: number of last prompt positions selected.
        block_fraction: Sparse mode: fraction of the prompt's blocks selected, taking
            the blocks with the largest squared key and value gradient first.
        block_size: Number of positions in a block.
    """

    mode: Literal["exact", "detached", "sparse"]
    num_leading_positions: int = Field(default=0, ge=0)
    num_trailing_positions: int = Field(default=0, ge=0)
    block_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    block_size: int = Field(default=256, gt=0)

    @model_validator(mode="after")
    def _check_selection_matches_mode(self) -> Self:
        selects_positions = bool(
            self.num_leading_positions
            or self.num_trailing_positions
            or self.block_fraction
        )
        if self.mode == "sparse" and not selects_positions:
            raise ValueError(
                "prompt_gradient.mode 'sparse' selects no position: set "
                "num_leading_positions, num_trailing_positions or block_fraction."
            )
        if self.mode != "sparse" and selects_positions:
            raise ValueError(
                "num_leading_positions, num_trailing_positions and block_fraction "
                f"apply to prompt_gradient.mode 'sparse', not '{self.mode}'."
            )
        return self


def causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: Optional[float],
) -> torch.Tensor:
    """Causal attention with the mask aligned to the last key.

    Args:
        query: Queries of shape (batch, heads, Q, dim).
        key: Keys of shape (batch, key heads, S, dim) with S >= Q.
        value: Values of the shape of `key`.
        scale: Factor on the attention scores, or None for dim ** -0.5.

    Returns:
        Attention output of shape (batch, Q, heads, dim). Query i attends to keys
        0 .. S - Q + i.
    """
    num_queries, num_keys = query.shape[2], key.shape[2]
    dtype = query.dtype
    if torch.is_autocast_enabled(query.device.type):
        # The rotary embedding leaves queries and keys in full precision under
        # autocast; PyTorch's kernel casts them itself, the branch below must know.
        dtype = torch.get_autocast_dtype(query.device.type)
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
    if num_queries != num_keys:
        # The fused kernel is square: zero queries in front, their rows are dropped.
        query = F.pad(query, (0, 0, num_keys - num_queries, 0))
    if dtype in (torch.bfloat16, torch.float16):
        output = F.scaled_dot_product_attention(
            query, key, value, is_causal=True, scale=scale, enable_gqa=True
        )
    else:
        # In full precision the fused kernel does not take grouped queries
        # (`enable_gqa` builds the heads x S x S weights): repeat the key heads.
        repeat = query.shape[1] // key.shape[1]
        output = F.scaled_dot_product_attention(
            query,
            key.repeat_interleave(repeat, dim=1),
            value.repeat_interleave(repeat, dim=1),
            is_causal=True,
            scale=scale,
        )
    return output[:, :, num_keys - num_queries :].transpose(1, 2)


def _attention_weights_form(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: Optional[float],
) -> torch.Tensor:
    """`causal_attention` through explicit weights: memory heads x Q x S, cost Q * S."""
    num_queries, num_keys = query.shape[2], key.shape[2]
    repeat = query.shape[1] // key.shape[1]
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    last_key = torch.arange(num_keys - num_queries, num_keys, device=query.device)
    is_future = torch.arange(num_keys, device=query.device)[None] > last_key[:, None]
    outputs = []
    for group in range(key.shape[1]):
        heads = slice(group * repeat, (group + 1) * repeat)
        weights = torch.matmul(
            query[:, heads], key[:, group : group + 1].transpose(2, 3)
        )
        weights = (weights * scale).masked_fill_(is_future, float("-inf"))
        outputs.append(
            torch.matmul(weights.softmax(dim=-1), value[:, group : group + 1])
        )
    return torch.cat(outputs, dim=1).transpose(1, 2)


def selected_position_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: Optional[float],
) -> torch.Tensor:
    """`causal_attention` for few queries against many keys, at a cost of Q * S.

    Runs outside autocast in at least single precision and in pieces that hold at
    most SELECTED_ATTENTION_WEIGHT_BYTES of attention weights.
    """
    num_queries, num_keys = query.shape[2], key.shape[2]
    dtype = (
        query.dtype if query.dtype in (torch.float32, torch.float64) else torch.float32
    )
    bytes_per_query = query.shape[1] * num_keys * torch.finfo(dtype).bits // 8
    queries_per_piece = max(SELECTED_ATTENTION_WEIGHT_BYTES // bytes_per_query, 1)
    with torch.autocast(query.device.type, enabled=False):
        query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
        outputs = []
        for start in range(0, num_queries, queries_per_piece):
            stop = min(start + queries_per_piece, num_queries)
            num_visible_keys = num_keys - num_queries + stop
            outputs.append(
                _attention_weights_form(
                    query[:, :, start:stop],
                    key[:, :, :num_visible_keys],
                    value[:, :, :num_visible_keys],
                    scale,
                )
            )
    return torch.cat(outputs, dim=1)


class _PrefillPass:
    """The shared prompt without a graph: keeps the keys and values of every layer."""

    def __init__(self, num_layers: int):
        self.keys: list[Optional[torch.Tensor]] = [None] * num_layers
        self.values: list[Optional[torch.Tensor]] = [None] * num_layers

    def attend(
        self,
        layer: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: Optional[float],
    ) -> torch.Tensor:
        self.keys[layer] = key.detach()
        self.values[layer] = value.detach()
        return causal_attention(query, key, value, scale)


class _BlockOutputPass:
    """The shared prompt without a graph: keeps the block outputs of some positions.

    A block is a layer's attention module ("attention") or the whole layer ("layer").
    """

    def __init__(self, num_layers: int, positions: torch.Tensor):
        self.positions = positions
        self.block_outputs: dict[str, list[Optional[torch.Tensor]]] = {
            "attention": [None] * num_layers,
            "layer": [None] * num_layers,
        }

    def attend(
        self,
        layer: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: Optional[float],
    ) -> torch.Tensor:
        return causal_attention(query, key, value, scale)


class _ReplayPass:
    """Rows after the shared prompt, attending to its kept keys and values."""

    def __init__(self, keys: list[torch.Tensor], values: list[torch.Tensor]):
        self.keys = keys
        self.values = values

    def attend(
        self,
        layer: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: Optional[float],
    ) -> torch.Tensor:
        rows = key.shape[0]
        prompt_keys = self.keys[layer].to(key.dtype).expand(rows, -1, -1, -1)
        prompt_values = self.values[layer].to(value.dtype).expand(rows, -1, -1, -1)
        return causal_attention(
            query,
            torch.cat([prompt_keys, key], dim=2),
            torch.cat([prompt_values, value], dim=2),
            scale,
        )


class _PrefillValue(torch.autograd.Function):
    """The value that the prefill computed, with the derivative of the recomputation."""

    @staticmethod
    def forward(ctx, recomputed: torch.Tensor, prefilled: torch.Tensor) -> torch.Tensor:
        return prefilled.to(recomputed.dtype, copy=True)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return grad_output, None


class _PromptPass:
    """The shared prompt with a graph, driven by the key and value gradients of the replay.

    With `positions` only those positions are recomputed, as queries against the
    kept keys and values of everything before them.
    """

    def __init__(
        self,
        *,
        key_grads: list[torch.Tensor],
        value_grads: list[torch.Tensor],
        positions: Optional[torch.Tensor],
        keys: Optional[list[torch.Tensor]],
        values: Optional[list[torch.Tensor]],
        block_outputs: Optional[dict[str, list[Optional[torch.Tensor]]]],
    ):
        self.key_grads = key_grads
        self.value_grads = value_grads
        self.positions = positions
        self.keys = keys
        self.values = values
        self.block_outputs = block_outputs
        self.position_runs = [] if positions is None else _contiguous_runs(positions)

    def attend(
        self,
        layer: int,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: Optional[float],
    ) -> torch.Tensor:
        # False in the graph-free first run of a gradient-checkpointed layer.
        if key.requires_grad:
            key_grad, value_grad = self.key_grads[layer], self.value_grads[layer]
            if self.positions is not None:
                key_grad = key_grad[:, :, self.positions]
                value_grad = value_grad[:, :, self.positions]
            key.register_hook(lambda grad: grad + key_grad.to(grad.dtype))
            value.register_hook(lambda grad: grad + value_grad.to(grad.dtype))
        if self.positions is None:
            return causal_attention(query, key, value, scale)
        keys = self.keys[layer].to(key.dtype).index_copy(2, self.positions, key)
        values = self.values[layer].to(value.dtype).index_copy(2, self.positions, value)
        outputs = [
            selected_position_attention(
                query[:, :, start:stop],
                keys[:, :, :num_visible_keys],
                values[:, :, :num_visible_keys],
                scale,
            )
            for start, stop, num_visible_keys in self.position_runs
        ]
        return torch.cat(outputs, dim=1).to(query.dtype)


def _contiguous_runs(positions: torch.Tensor) -> list[tuple[int, int, int]]:
    """Runs of consecutive values in sorted `positions` as (start, stop, last value + 1)."""
    breaks = (torch.nonzero(positions[1:] != positions[:-1] + 1).flatten() + 1).tolist()
    starts = [0] + breaks
    stops = breaks + [positions.numel()]
    return [
        (start, stop, int(positions[stop - 1]) + 1)
        for start, stop in zip(starts, stops)
    ]


_AttentionPass = _PrefillPass | _BlockOutputPass | _ReplayPass | _PromptPass
# The pass in progress. The attention wrapper and the block-output hooks read it, also
# when a gradient-checkpointed layer runs its forward again during a backward pass.
G_ACTIVE_PASS: Optional[_AttentionPass] = None
G_ATTENTION_IS_ROUTED = False


@contextmanager
def _active_pass(attention_pass: _AttentionPass) -> Iterator[None]:
    """Route the model's attention through `attention_pass` inside the block."""
    global G_ACTIVE_PASS
    G_ACTIVE_PASS = attention_pass
    try:
        yield
    finally:
        G_ACTIVE_PASS = None


def _route_attention_functions() -> None:
    """Wrap transformers' attention functions once; a no-op while no pass is active."""
    global G_ATTENTION_IS_ROUTED
    if G_ATTENTION_IS_ROUTED:
        return

    def routed(original):
        def attention(module, query, key, value, attention_mask, *args, **kwargs):
            if G_ACTIVE_PASS is None:
                return original(
                    module, query, key, value, attention_mask, *args, **kwargs
                )
            output = G_ACTIVE_PASS.attend(
                module.layer_idx, query, key, value, kwargs.get("scaling")
            )
            return output, None

        return attention

    for name in list(ALL_ATTENTION_FUNCTIONS.keys()):
        ALL_ATTENTION_FUNCTIONS[name] = routed(ALL_ATTENTION_FUNCTIONS[name])
    G_ATTENTION_IS_ROUTED = True


def _block_output_hook(block: str):
    """Forward hook of a decoder layer ("layer") or its attention module ("attention")."""

    def hook(module: nn.Module, inputs, output):
        active = G_ACTIVE_PASS
        layer = module.layer_idx if block == "attention" else module.self_attn.layer_idx
        hidden = output[0] if isinstance(output, tuple) else output
        if isinstance(active, _BlockOutputPass):
            active.block_outputs[block][layer] = hidden[0, active.positions]
            return None
        if isinstance(active, _PromptPass) and active.block_outputs is not None:
            # Every block starts from the state of the prefill, so the key and value
            # gradients act on the state they were taken at and rounding differences
            # between the two attention kernels do not build up over the layers.
            hidden = _PrefillValue.apply(
                hidden, active.block_outputs[block][layer][None]
            )
            return (hidden, *output[1:]) if isinstance(output, tuple) else hidden
        return None

    return hook


def select_positions(
    config: PromptGradientConfig, key_value_grad_square: torch.Tensor
) -> torch.Tensor:
    """Sorted prompt positions that get a backward pass in sparse mode.

    Args:
        config: Selection settings.
        key_value_grad_square: Per prompt position, the squared gradient of the loss
            with respect to its keys and values, summed over layers.
    """
    num_positions = key_value_grad_square.numel()
    selected = torch.zeros(
        num_positions, dtype=torch.bool, device=key_value_grad_square.device
    )
    selected[: config.num_leading_positions] = True
    if config.num_trailing_positions:
        selected[max(num_positions - config.num_trailing_positions, 0) :] = True
    num_blocks = math.ceil(num_positions / config.block_size)
    num_selected_blocks = math.ceil(config.block_fraction * num_blocks)
    if num_selected_blocks:
        padding = num_blocks * config.block_size - num_positions
        block_grad_square = (
            F.pad(key_value_grad_square, (0, padding))
            .view(num_blocks, config.block_size)
            .sum(dim=1)
        )
        for block in torch.topk(
            block_grad_square, num_selected_blocks
        ).indices.tolist():
            selected[block * config.block_size : (block + 1) * config.block_size] = True
    return torch.nonzero(selected).flatten()


def shared_prefix_length(
    input_ids: torch.Tensor, trained_token_mask: torch.Tensor
) -> int:
    """Number of leading tokens that all rows share and that need no logits.

    Args:
        input_ids: Tokens of shape (batch, sequence).
        trained_token_mask: Non-zero where a token contributes to the loss.

    Raises:
        ValueError: The rows share no leading token.
    """
    differs = (input_ids != input_ids[:1]).any(dim=0)
    # The logits of position t - 1 score token t, and token 0 is never scored.
    scores_trained_token = trained_token_mask[:, 1:].bool().any(dim=0)
    is_replayed = differs.clone()
    is_replayed[:-1] |= scores_trained_token
    is_replayed[-1] = True
    prefix_length = int(torch.nonzero(is_replayed)[0])
    if prefix_length == 0:
        raise ValueError(
            "The rows of this microbatch share no leading token before the first "
            "trained token, so there is no prompt to prefill once. Put the "
            "responses of one prompt in one microbatch."
        )
    return prefix_length


@dataclass
class SharedPromptForward:
    """State of one microbatch between `forward` and `backward` of the update.

    Attributes:
        logits: Logits of positions `prefix_length` onwards, (batch, positions, vocab).
        prefix_length: Number of leading tokens that were prefilled once.
        prefix_ids: Those tokens.
        keys: Their keys per layer, each (1, key heads, prefix_length, dim).
        values: Their values per layer.
    """

    logits: torch.Tensor
    prefix_length: int
    prefix_ids: torch.Tensor
    keys: list[torch.Tensor]
    values: list[torch.Tensor]


class SharedPromptUpdate:
    """Forward and backward of microbatches whose rows share a prompt."""

    def __init__(self, model: nn.Module, config: PromptGradientConfig):
        """Route the attention of `model` and hook its decoder layers.

        Args:
            model: Hugging Face causal LM of one of SUPPORTED_MODEL_TYPES.
            config: Which prompt positions get a backward pass.
        """
        if model.config.model_type not in SUPPORTED_MODEL_TYPES:
            raise NotImplementedError(
                f"The shared-prompt update supports model types {SUPPORTED_MODEL_TYPES}, "
                f"not '{model.config.model_type}'."
            )
        _route_attention_functions()
        for module in model.modules():
            if hasattr(module, "self_attn") and hasattr(module, "mlp"):
                module.self_attn.register_forward_hook(_block_output_hook("attention"))
                module.register_forward_hook(_block_output_hook("layer"))
        self.model = model
        self.config = config
        self.num_layers = model.config.num_hidden_layers
        # Given as an already prepared mapping, so that the model builds no mask:
        # the passes mask by themselves and a built mask is quadratic in the length.
        layer_types = getattr(model.config, "layer_types", None) or ["full_attention"]
        self.prepared_attention_mask: dict[str, None] = {
            layer_type: None for layer_type in set(layer_types)
        }

    def _logits(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor, *, last_only: bool
    ) -> torch.Tensor:
        """Logits of `input_ids` (batch, positions) at `position_ids` (positions,)."""
        return self.model(
            input_ids=input_ids,
            position_ids=position_ids[None].expand(input_ids.shape[0], -1),
            attention_mask=self.prepared_attention_mask,
            use_cache=False,
            logits_to_keep=1 if last_only else 0,
        ).logits

    def forward(
        self, input_ids: torch.Tensor, trained_token_mask: torch.Tensor
    ) -> SharedPromptForward:
        """Prefill the shared prompt once and replay every row's remaining tokens.

        Args:
            input_ids: Right-padded tokens of shape (batch, sequence).
            trained_token_mask: Non-zero where a token contributes to the loss.

        Returns:
            The logits of the replayed positions and the state that `backward` needs.
        """
        prefix_length = shared_prefix_length(input_ids, trained_token_mask)
        prefix_ids = input_ids[0, :prefix_length]
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        prefill = _PrefillPass(self.num_layers)
        with torch.no_grad(), _active_pass(prefill):
            self._logits(prefix_ids[None], positions[:prefix_length], last_only=True)
        if any(key is None for key in prefill.keys):
            raise RuntimeError(
                "The model's attention did not go through transformers' "
                "ALL_ATTENTION_FUNCTIONS, which the shared-prompt update routes. "
                "Use the 'sdpa' or a flash-attention implementation, not 'eager'."
            )
        if self.config.mode != "detached":
            for tensor in prefill.keys + prefill.values:
                tensor.requires_grad_(True)
        with _active_pass(_ReplayPass(prefill.keys, prefill.values)):
            logits = self._logits(
                input_ids[:, prefix_length:], positions[prefix_length:], last_only=False
            )
        return SharedPromptForward(
            logits=logits,
            prefix_length=prefix_length,
            prefix_ids=prefix_ids,
            keys=prefill.keys,
            values=prefill.values,
        )

    def backward(self, shared: SharedPromptForward, loss: torch.Tensor) -> None:
        """Accumulate the gradient of `loss`, computed from `shared.logits`.

        Runs the backward pass of the replay and then, unless the mode is "detached",
        the prompt backward on all or on the selected prompt positions.
        """
        # A gradient-checkpointed layer runs its forward again during this backward.
        with _active_pass(_ReplayPass(shared.keys, shared.values)):
            loss.backward()
        if self.config.mode == "detached":
            return
        key_grads = [key.grad for key in shared.keys]
        value_grads = [value.grad for value in shared.values]
        for tensor in shared.keys + shared.values:
            tensor.requires_grad_(False)
            tensor.grad = None
        positions = torch.arange(shared.prefix_length, device=shared.prefix_ids.device)
        if self.config.mode == "exact":
            prompt_pass = _PromptPass(
                key_grads=key_grads,
                value_grads=value_grads,
                positions=None,
                keys=None,
                values=None,
                block_outputs=None,
            )
        else:
            key_value_grad_square = sum(
                key_grad.float().pow(2).sum(dim=(0, 1, 3))
                + value_grad.float().pow(2).sum(dim=(0, 1, 3))
                for key_grad, value_grad in zip(key_grads, value_grads)
            )
            positions = select_positions(self.config, key_value_grad_square)
            block_output_pass = _BlockOutputPass(self.num_layers, positions)
            with torch.no_grad(), _active_pass(block_output_pass):
                self._logits(
                    shared.prefix_ids[None],
                    torch.arange(shared.prefix_length, device=positions.device),
                    last_only=True,
                )
            prompt_pass = _PromptPass(
                key_grads=key_grads,
                value_grads=value_grads,
                positions=positions,
                keys=shared.keys,
                values=shared.values,
                block_outputs=block_output_pass.block_outputs,
            )
        with _active_pass(prompt_pass):
            logits = self._logits(
                shared.prefix_ids[positions][None], positions, last_only=True
            )
            # No loss sits on the prompt: the key and value gradients that the pass
            # adds in every layer drive this backward pass.
            (logits.float().sum() * 0.0).backward()
