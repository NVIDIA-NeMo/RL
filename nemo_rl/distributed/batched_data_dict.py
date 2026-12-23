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
from collections import UserDict
from copy import deepcopy
from typing import (
    Any,
    Generic,
    Iterator,
    Literal,
    Mapping,
    NotRequired,
    Optional,
    Sequence,
    Type,
    TypedDict,
    TypeVar,
    Union,
)

import torch
from typing_extensions import Self

from nemo_rl.data.multimodal_utils import (
    MULTIMODAL_CONTENT_TYPES,
    PACKED_MULTIMODAL_FIELDS,
    PER_TOKEN_MULTIMODAL_FIELDS,
    VLLM_PROMPT_KEYS,
    PackedTensor,
)
from nemo_rl.data.packing import get_packer
from nemo_rl.data_plane.schema import (
    OPD_FULL_FIELDS,
    PREFIX_BLOCK,
    PREFIX_BLOCKS_TAG,
    PROMPT_DIGEST_TAG,
    PROMPT_LENGTH_TAG,
    SHARED_PREFIX,
    SHARED_PREFIX_PARENT,
)
from nemo_rl.distributed.collectives import (
    gather_jagged_object_lists,
    rebalance_nd_tensor,
)

DictT = TypeVar("DictT", bound=Mapping[str, Any])

_COUPLED_MULTIMODAL_KEYS = (
    ("pixel_values", "image_grid_thw"),
    ("pixel_values", "imgs_sizes"),
    ("pixel_values", "num_frames"),
    ("pixel_values_videos", "video_grid_thw"),
)


def _prepare_multimodal_sharing(
    value: Any,
    *,
    media_context: bool = False,
) -> dict[int, Any]:
    """Enable PackedTensor provenance and return deepcopy memo entries.

    PackedTensor is an explicit multimodal type. Raw vLLM-ready payloads are
    shared only under named media keys or typed content parts. Containers are
    still deep-copied so rollout rows may diverge safely.
    """
    shared_leaves: dict[int, Any] = {}

    def visit(item: Any, in_media_context: bool = False) -> None:
        if isinstance(item, PackedTensor):
            item.enable_deduplication()
            return
        if isinstance(item, dict):
            content_type = item.get("type")
            # "type" is not always a content-type string: text rows carry tool
            # / JSON-schema dicts where item["type"] is itself a dict, which is
            # unhashable and would crash the set-membership test.
            typed_media = (
                isinstance(content_type, str)
                and content_type in MULTIMODAL_CONTENT_TYPES
            )
            for key, child in item.items():
                visit(
                    child,
                    in_media_context or typed_media or key in VLLM_PROMPT_KEYS,
                )
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child, in_media_context)
            return
        if in_media_context:
            shared_leaves[id(item)] = item

    visit(value, media_context)
    return shared_leaves


class SequencePackingArgs(TypedDict):
    """Configuration settings for sequence packing.

    Pass this to 'shard_by_batch_size()' to preprocess batches for sequence packing.
    """

    max_tokens_per_microbatch: int
    input_key: str
    input_lengths_key: str
    algorithm: str
    # Omit to preserve the packer's execution order.
    microbatch_order: NotRequired[Literal["packer", "largest_first"]]
    sequence_length_pad_multiple: (
        int  # pad each sequence to a multiple of this value (for CP/TP alignment)
    )
    pair_grouping_key: NotRequired[str]
    max_sequences_per_bin: NotRequired[int]
    # Store each prompt once per microbatch; rows that leave theirs to another
    # row keep its last shared_prefix_halo tokens. Needs the two prompt columns.
    # With the prefix_blocks column, a row leaves its longest common prefix with
    # an earlier row of the microbatch, not only an equal prompt.
    shared_prefix_halo: NotRequired[int]
    # With prefix_blocks: a microbatch that saves less than this fraction of its
    # tokens stores them all (pack_common_prefixes min_saving).
    shared_prefix_min_saving: NotRequired[float]
    # With prefix_blocks: at most this many tokens per microbatch counted before
    # sharing, the keys its attention reads (pack_common_prefixes max_reads).
    shared_prefix_max_reads: NotRequired[int]
    # With prefix_blocks: above 1, a row may read from a row that reads from another,
    # up to this many levels (pack_prefix_trie max_depth), and each row gets the
    # position of that row in its microbatch. 1 (the default) is pack_common_prefixes.
    shared_prefix_max_depth: NotRequired[int]


class DynamicBatchingArgs(TypedDict):
    """Configuration settings for dynamic batching.

    Pass this to 'shard_by_batch_size()' to preprocess batches for dynamic batching.
    """

    max_tokens_per_microbatch: int  # Each microbatch contains at most this many tokens
    sequence_length_round: (
        int  # Round each microbatch's sequence length to this multiple
    )
    input_key: str  # The key in the data dict that specifics the input ids
    input_lengths_key: (
        str  # The key in the data dict that specifies the sequence length per datum
    )


def _select_nested_rows(
    tensor: torch.Tensor, indices: Union[range, list[int], torch.Tensor]
) -> torch.Tensor:
    if len(indices) == 0:
        indices = range(0)
    if isinstance(indices, range):
        offsets = tensor.offsets()[indices.start : indices.stop + 1]
        return torch.nested.nested_tensor_from_jagged(
            tensor.values()[offsets[0] : offsets[-1]], offsets - offsets[0]
        )
    rows = tensor.unbind()
    return torch.nested.as_nested_tensor(
        [rows[i] for i in indices], layout=torch.jagged
    )


class BatchedDataDict(UserDict, Generic[DictT]):
    _PIXEL_DTYPE_CAST_KEYS = frozenset({"pixel_values", "pixel_values_videos"})

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.micro_batch_indices = None
        self.micro_batch_lengths = None
        self.elem_counts_per_gb = None

    def get_multimodal_dict(
        self,
        as_tensors: bool = False,
        device: Optional[torch.device] = None,
        pixel_dtype: Optional[torch.dtype] = None,
        pixel_preprocess_mode: Optional[str] = None,
    ) -> dict[str, Any]:
        """Return the multimodal fields as a dict.

        Four cases per (k, v):
          * ``PackedTensor`` — in-memory form, keep as-is.
          * ``k`` in ``PACKED_MULTIMODAL_FIELDS`` — data-plane wire form,
            which cannot be rebuilt here: raises. ``codec.materialize``
            reassembles it earlier via ``reassemble_packed_multimodal``.
          * ``k`` in ``PER_TOKEN_MULTIMODAL_FIELDS`` — plain per-token
            tensor, keep as-is.
          * anything else — not multimodal, skip.

        ``pixel_dtype`` converts pixel tensors without materializing repeated
        logical segments. This is used to reduce policy-bound Ray payloads.
        """
        if as_tensors:
            for value_key, metadata_key in _COUPLED_MULTIMODAL_KEYS:
                value = self.data.get(value_key)
                metadata = self.data.get(metadata_key)
                if not isinstance(value, PackedTensor) or not isinstance(
                    metadata, PackedTensor
                ):
                    continue
                # Legacy values have no logical indirection to validate. Keep
                # the per-row scan off the flag-off policy hot path.
                if not (
                    value.deduplication_enabled
                    or value._row_offsets is not None
                    or metadata.deduplication_enabled
                    or metadata._row_offsets is not None
                ):
                    continue
                value_counts = value.logical_segment_counts_by_row()
                metadata_counts = metadata.logical_segment_counts_by_row()
                if value_counts != metadata_counts:
                    raise ValueError(
                        "Coupled multimodal keys must have the same ordered "
                        f"per-row segment counts, but {value_key!r} has "
                        f"{value_counts} and {metadata_key!r} has "
                        f"{metadata_counts}."
                    )

        result: dict[str, Any] = {}
        for k, v in self.data.items():
            if isinstance(v, PackedTensor):
                # In-memory PackedTensor (or a per-token field a caller
                # happened to wrap; matches the pre-refactor behavior of
                # unwrapping via as_tensor).
                if pixel_dtype is not None and k in self._PIXEL_DTYPE_CAST_KEYS:
                    v = v.to_dtype(pixel_dtype)
                preprocess_mode = pixel_preprocess_mode if k == "pixel_values" else None
                result[k] = v.as_tensor(device, preprocess_mode) if as_tensors else v
            elif k in PER_TOKEN_MULTIMODAL_FIELDS:
                # Plain per-token tensor: emit as-is.
                result[k] = v
            elif k in PACKED_MULTIMODAL_FIELDS:
                # Data-plane wire form: a value that reached here without
                # ``codec.materialize`` reassembling it. Purely a fail-loud
                # guard -- never a reconstruction path, because neither case is
                # recoverable from here. A *nested* value still needs the
                # per-segment shapes, which live only on ``KVBatchMeta.tags``;
                # taking its flat rows as-is would emit 1-D pixels and train
                # image-blind. A *dense* value means the field was padded and
                # the row boundaries are already gone.
                raise ValueError(
                    f"{k!r} is still in data-plane wire form "
                    f"({'nested' if getattr(v, 'is_nested', False) else 'dense'}). "
                    "Packed multimodal fields must be rebuilt by "
                    "multimodal_utils.reassemble_packed_multimodal (which "
                    "codec.materialize calls) before get_multimodal_dict."
                )
            # else: not a multimodal field, silently skip.
        return result

    @classmethod
    def from_batches(
        cls: Type[Self],
        batches: Sequence[Mapping[Any, Any]],
        pad_value_dict: Optional[dict[str, int | float]] = None,
        *,
        allow_missing_packed_tensors: bool = False,
    ) -> Self:
        """Given a list of batches, stack the tensors/lists within and put them in a single dictionary.

        Pad sequences to the max length in the batch using either 0(default) or a non-default value for a given key provided in pad_value_dict.

        Args:
            batches (list[Dict]): A list of dictionaries, each containing a batch of data.
            pad_value_dict (Optional[dict[str, int]]): An optional dict mapping keys to non-default(0) padding values.
            allow_missing_packed_tensors: Represent missing ``PackedTensor``
                media keys as empty logical rows. This is opt-in so ordinary
                flag-off concatenation retains its strict key checks.

        Returns:
            BatchedDataDict: A new BatchedDataDict containing the stacked data.
        """
        stacked_dict: Self = cls()
        pad_value_dict = pad_value_dict or {}
        if not batches:
            return stacked_dict

        def batch_size(item: Mapping[Any, Any]) -> int:
            if not item:
                return 0

            if not allow_missing_packed_tensors:
                # Preserve the legacy shared primitive exactly unless sparse
                # PackedTensor normalization was explicitly requested.
                return len(next(iter(item.values())))

            sizes = set()
            for value in item.values():
                if isinstance(value, PackedTensor):
                    sizes.add(len(value))
                elif isinstance(value, torch.Tensor):
                    sizes.add(value.shape[0])
                else:
                    sizes.add(len(value))
            if len(sizes) != 1:
                raise ValueError(
                    "Source batch has inconsistent logical row counts: "
                    f"{sorted(sizes)}."
                )
            return next(iter(sizes))

        keys = sorted({key for item in batches for key in item})
        for k in keys:
            missing_nonempty_batches = [
                idx
                for idx, item in enumerate(batches)
                if k not in item and batch_size(item)
            ]
            if missing_nonempty_batches:
                present_values = [item[k] for item in batches if k in item]
                if not (
                    allow_missing_packed_tensors
                    and present_values
                    and all(isinstance(value, PackedTensor) for value in present_values)
                ):
                    raise KeyError(
                        f"Key {k!r} is missing from non-empty batches "
                        f"{missing_nonempty_batches}."
                    )

                template = present_values[0]
                assert isinstance(template, PackedTensor)
                list_of_tensors = [
                    (
                        item[k]
                        if k in item
                        else PackedTensor.empty_rows_like(template, batch_size(item))
                    )
                    for item in batches
                    if k in item or batch_size(item)
                ]
            else:
                list_of_tensors = [item[k] for item in batches if k in item]

            if allow_missing_packed_tensors and isinstance(
                list_of_tensors[0], PackedTensor
            ):
                source_batches = [
                    item for item in batches if k in item or batch_size(item)
                ]
                for batch_index, (item, packed_tensor) in enumerate(
                    zip(source_batches, list_of_tensors)
                ):
                    expected_rows = batch_size(item)
                    if len(packed_tensor) != expected_rows:
                        raise ValueError(
                            f"PackedTensor key {k!r} has {len(packed_tensor)} "
                            f"logical rows in source batch {batch_index}, "
                            f"expected {expected_rows}."
                        )

            if isinstance(list_of_tensors[0], list):
                tensor_or_list: list[Any] | torch.Tensor = [
                    item for sublist in list_of_tensors for item in sublist
                ]
            elif isinstance(list_of_tensors[0], PackedTensor):
                tensor_or_list = PackedTensor.concat(list_of_tensors)
            elif torch.is_tensor(list_of_tensors[0]) and list_of_tensors[0].is_nested:
                tensor_or_list = torch.nested.as_nested_tensor(
                    [row for tensor in list_of_tensors for row in tensor.unbind()],
                    layout=torch.jagged,
                )
            elif all(x.ndim == 1 for x in list_of_tensors):
                tensor_or_list = torch.cat(list_of_tensors)
            elif isinstance(list_of_tensors[0], torch.Tensor):
                pad_value = pad_value_dict.get(k, 0)
                # Preserve structured per-token fields such as teacher top-k data
                # [B, S, K] and routed experts [B, S, L, topk].
                if list_of_tensors[0].ndim >= 3:
                    max_seq_len = max(tensor.shape[1] for tensor in list_of_tensors)
                    padded_tensors = []
                    for tensor in list_of_tensors:
                        pad_length = max_seq_len - tensor.shape[1]
                        padded = torch.nn.functional.pad(
                            tensor,
                            (0, 0) * (tensor.ndim - 2) + (0, pad_length),
                            mode="constant",
                            value=pad_value,
                        )
                        padded_tensors.append(padded)
                    tensor_or_list = torch.cat(
                        padded_tensors, dim=0
                    )  # concatenate along the batch dimension
                else:
                    list_of_tensors = [
                        row.flatten() for tensor in list_of_tensors for row in tensor
                    ]
                    # TODO: can we avoid padding locally then padding globally?
                    tensor_or_list = torch.nn.utils.rnn.pad_sequence(
                        list_of_tensors, batch_first=True, padding_value=pad_value
                    )
            else:
                raise NotImplementedError(
                    (
                        f"Attempted to stack for unsupported type {type(list_of_tensors[0])} with key {k}."
                        "Please provide either a tensor or a list of picklable objects."
                    )
                )
            stacked_dict[k] = tensor_or_list

        return stacked_dict

    def all_gather(self, group: torch.distributed.ProcessGroup) -> Self:
        """Gathers batches with possibly jagged leading dimensions across the DP ranks.

        If using reshard, it will treat PP as DP ranks.
        Works with data that is either tensors or string lists.
        """
        global_rollout_batch: Self = type(self)()

        for k, value in self.data.items():
            if isinstance(value, torch.Tensor):
                value = rebalance_nd_tensor(value, group=group)
                global_rollout_batch[k] = value
            elif isinstance(value, list):
                value = gather_jagged_object_lists(value, group=group)
                global_rollout_batch[k] = value
            else:
                raise NotImplementedError(
                    (
                        f"Attempted to gather_and_balance_globally for unsupported type {type(value)} with key {k}."
                        "Please provide either a tensor or a list of picklable objects."
                    )
                )

        return global_rollout_batch

    def chunk(self, rank: int, chunks: int) -> "SlicedDataDict":
        """Chunks a global batch into 'chunks' splits and returns the 'rank'th split batch=[A A A B B B D D E], rank=2, chunks=3 -> [D D E].

        Requires all leading dimensions of tensors and lengths of lists to be the same over the batch
        and the chunks must divide batch size.
        """
        chunked_batch = SlicedDataDict()

        batch_set = set()
        for val in self.data.values():
            if isinstance(val, torch.Tensor):
                batch_set.add(val.size(0))
            else:
                batch_set.add(len(val))

        assert len(batch_set) == 1, (
            "batch sizes are not the same across the rollout batch"
        )
        B = batch_set.pop()
        assert B % chunks == 0, (
            f"batch size ({B}) is not a multiple of chunks ({chunks})"
        )
        assert B // chunks > rank, (
            f"index OOB: not enough splits for this rank. rollout_batch_size: {B}, chunks ({chunks}), rank_idx ({rank})"
        )

        indices = torch.arange(B).tensor_split(chunks)[rank]

        for k in self.data:
            if torch.is_tensor(self.data[k]) and self.data[k].is_nested:
                chunked_batch[k] = _select_nested_rows(self.data[k], indices.tolist())
            elif torch.is_tensor(self.data[k]):
                chunked_batch[k] = self.data[k][indices].clone()
            elif isinstance(self.data[k], PackedTensor):
                chunked_batch[k] = self.data[k].slice(indices)
            else:
                chunked_batch[k] = [self.data[k][i] for i in indices]

        return chunked_batch

    def reorder_data(self, reorded_indices: list[int]):
        """Reorders the data along the batch dimension by the given indices."""
        batch_sizes = set()
        for val in self.data.values():
            if isinstance(val, torch.Tensor):
                batch_sizes.add(val.size(0))
            else:
                batch_sizes.add(len(val))

        assert len(batch_sizes) == 1, (
            "Batch sizes are not the same across the rollout batch"
        )
        total_batch_size = batch_sizes.pop()

        indices = range(total_batch_size)
        reordered = sorted(zip(reorded_indices, indices), key=lambda pair: pair[0])
        reordered_indices = [idx[1] for idx in reordered]

        for k, v in self.data.items():
            sorted_v: torch.Tensor | list[Any]
            if torch.is_tensor(v) and v.is_nested:
                sorted_v = _select_nested_rows(v, reordered_indices)
            elif torch.is_tensor(v):
                sorted_v = v.index_select(
                    dim=0, index=torch.IntTensor(reordered_indices)
                )
            elif isinstance(v, PackedTensor):
                sorted_v = v.slice(reordered_indices)
            else:
                sorted_v = [v[i] for i in reordered_indices]
            self.data[k] = sorted_v

    def shard_by_batch_size(
        self,
        shards: int,
        batch_size: Optional[int] = None,
        allow_uneven_shards: bool = False,
        dynamic_batching_args: Optional[DynamicBatchingArgs] = None,
        sequence_packing_args: Optional[SequencePackingArgs] = None,
    ) -> list["SlicedDataDict"] | tuple[list["SlicedDataDict"], list[int]]:
        """Shards a batch by first dividing it into chunks of size batch_size, then further dividing each chunk into shards equal parts. Finally aggregates the sub-shards by their position.

        If batch_size is None, there will be no chunking beforehand (will default to the total batch size).

        For example, with data [A A B B C C D D], batch_size=2, shards=2:
        - Element 0: [A B C D] (first elements from each chunk)
        - Element 1: [A B C D] (second elements from each chunk)

        Args:
            shards (int): The number of shards to divide each batch_size chunk into.
            batch_size (int): The size of each initial chunk.
            allow_uneven_shards (bool): Whether to allow shards to be unevenly sized.
                                        If True, the last shard may be smaller than the others.
            dynamic_batching_args (dict): If passed, preprocess batch for dynamic batching. This
                                            dict requires four keys:
                                            1. max_tokens_per_microbatch (int): the maximum
                                                number of tokens in a microbatch
                                            2. sequence_length_round (int): round each all
                                                sequence lengths to this multiple
                                            3. input_key (str): the key in the batch
                                                which holds input ids.
                                            4. input_lengths_key (str): the key in the batch
                                                which holds the sequence length per value.
                                                The sequence dim index is assumed to be 1.
                                          Cannot be passed with sequence_packing_args.

            sequence_packing_args (dict): If passed, preprocess batch for sequence packing. This
                                            dict requires five keys:
                                            1. max_tokens_per_microbatch (int): the maximum
                                                number of tokens in a microbatch
                                            2. input_key (str): the key in the batch
                                                which holds input ids.
                                            3. input_lengths_key (str): the key in the batch
                                                which holds the sequence length per value.
                                                The sequence dim index is assumed to be 1.
                                            4. algorithm (str): the algorithm to use for sequence packing.
                                            5. sequence_length_pad_multiple (int): the multiple to pad each sequence to.
                                               With CP enabled, this should be set to a multiple of 2*CP and SP.
                                          Cannot be passed with dynamic_batching_args.

        Returns:
            list[BatchedDataDict]: A list of BatchedDataDicts, length equal to shards.
            If dynamic_batching_args is passed, returns a tuple of the list of BatchedDataDicts and the sorted indices.

        Examples:
        ```{doctest}
        >>> from nemo_rl.distributed.batched_data_dict import BatchedDataDict
        >>> # Create a batch of two message logs with different lengths
        >>> batch = BatchedDataDict({
        ...     'problem_id': [0, 0, 1, 1, 2, 2, 3, 3],
        ...     'arbitrary_data': [1, 2, 3, 4, 5, 6, 7, 8]
        ... })
        >>> shards = batch.shard_by_batch_size(shards=2)
        >>> shards
        [{'problem_id': [0, 0, 1, 1], 'arbitrary_data': [1, 2, 3, 4]}, {'problem_id': [2, 2, 3, 3], 'arbitrary_data': [5, 6, 7, 8]}]
        >>> # Now say that I'm training with a GBS of 4 and I want to take gradients steps on problems 0 and 1 before 2 and 3 (problems are repeated because GRPO)
        >>> # In the current case, problems 0 and 2 will be trained on first since they're the first elements in each DP rank's batch.
        >>> # So, we'll use the batch_size argument to split the batch into chunks of size 4 first.
        >>> shards = batch.shard_by_batch_size(shards=2, batch_size=4)
        >>> shards
        [{'problem_id': [0, 0, 2, 2], 'arbitrary_data': [1, 2, 5, 6]}, {'problem_id': [1, 1, 3, 3], 'arbitrary_data': [3, 4, 7, 8]}]
        >>> # Now, the ranks have 0 and 1 first so when they split their batches into microbatches (of size 2 since GBS=4 and DP=2), they'll train on 0 and 1 first.
        >>> # Another way to use this function is with the 'allow_uneven_shards' flag, which allows the last shard to be smaller than the others when necessary.
        >>> # This is necessary in multi-turn rollouts when some sequences terminate early, leaving unclean batch sizes.
        >>> batch = BatchedDataDict({
        ...     'problem_id': [0, 1, 2, 3, 4],
        ...     'arbitrary_data': [10, 11, 12, 13, 14]
        ... })
        >>> shards = batch.shard_by_batch_size(shards=2, allow_uneven_shards=True)
        >>> shards
        [{'problem_id': [0, 1, 2], 'arbitrary_data': [10, 11, 12]}, {'problem_id': [3, 4], 'arbitrary_data': [13, 14]}]
        >>> # This is incompatible with the batch_size argument
        ```
        """
        if allow_uneven_shards:
            assert batch_size is None, (
                "batch_size must be None if allow_uneven_shards is True"
            )
        assert dynamic_batching_args is None or sequence_packing_args is None, (
            "dynamic_batching_args and sequence_packing_args cannot be passed together"
        )

        # Get the total batch size
        batch_sizes = set()
        for val in self.data.values():
            if isinstance(val, torch.Tensor):
                batch_sizes.add(val.size(0))
            else:
                batch_sizes.add(len(val))

        assert len(batch_sizes) == 1, (
            "Batch sizes are not the same across the rollout batch, found sizes: "
            + f"[{','.join(str(size) for size in batch_sizes)}]"
        )
        total_batch_size = batch_sizes.pop()
        if batch_size is None:
            batch_size = total_batch_size

        # Validate that our batch size parameters are compatible with the data dimensions
        assert total_batch_size % batch_size == 0, (
            f"Total batch size ({total_batch_size}) is not a multiple of batch_size ({batch_size})"
        )
        if not allow_uneven_shards:
            assert batch_size % shards == 0, (
                f"Batch size ({batch_size}) is not a multiple of shards ({shards})"
            )

        num_chunks = total_batch_size // batch_size
        # Calculate shard size, rounding up if not evenly divisible
        shard_size = (
            (batch_size + shards - 1) // shards
            if allow_uneven_shards
            else batch_size // shards
        )

        # if using dynamic microbatching, preprocess the data by sorting the data
        # by the sequence lengths. This ensures each DP rank receives samples of about
        # equal sequence lengths which improves load balancing
        if dynamic_batching_args is not None:
            data = {}
            batch_sorted_indices = []
            for chunk_idx in range(num_chunks):
                chunk_start = chunk_idx * batch_size
                chunk_end = (chunk_idx + 1) * batch_size
                chunk_seqlens = self.data[dynamic_batching_args["input_lengths_key"]][
                    chunk_start:chunk_end
                ]
                # sort the indices by sequence lengths
                chunk_idx_indices = sorted(
                    range(batch_size), key=lambda i: chunk_seqlens[i]
                )
                chunk_idx_indices = [i + chunk_start for i in chunk_idx_indices]
                # stride the sorted sequence lengths along the shards
                chunk_idx_indices = [
                    chunk_idx_indices[i::shards] for i in range(shards)
                ]
                chunk_idx_indices = sum(chunk_idx_indices, [])
                # append the sorted sequence lengths for the chunk
                batch_sorted_indices.extend(chunk_idx_indices)

            # finally reorder the data along the sorted sequence len indices
            for k, v in self.data.items():
                sorted_v: torch.Tensor | list[Any] | PackedTensor
                if torch.is_tensor(v) and v.is_nested:
                    sorted_v = _select_nested_rows(v, batch_sorted_indices)
                elif torch.is_tensor(v):
                    sorted_v = v.index_select(
                        dim=0, index=torch.IntTensor(batch_sorted_indices)
                    )
                elif isinstance(v, PackedTensor):
                    sorted_v = v.slice(batch_sorted_indices)
                else:
                    sorted_v = [v[i] for i in batch_sorted_indices]
                data[k] = sorted_v

        elif sequence_packing_args is not None:
            microbatch_order = sequence_packing_args.get("microbatch_order")
            if microbatch_order not in {None, "packer", "largest_first"}:
                raise ValueError(
                    "sequence packing microbatch_order must be 'packer' or "
                    f"'largest_first', got {microbatch_order!r}"
                )
            bin_packer = get_packer(
                algorithm=sequence_packing_args["algorithm"],
                bin_capacity=sequence_packing_args["max_tokens_per_microbatch"],
                collect_metrics=False,  # TODO(ahmadki): make configurable
                min_bin_count=shards,
                bin_count_multiple=shards,
                max_sequences_per_bin=sequence_packing_args.get(
                    "max_sequences_per_bin"
                ),
            )

            input_lengths_key = sequence_packing_args["input_lengths_key"]
            input_lens = self.data[input_lengths_key]
            if not isinstance(input_lens, torch.Tensor):
                input_lens = torch.tensor(input_lens)

            pad_multiple = sequence_packing_args["sequence_length_pad_multiple"]

            def _get_padded_seqlen(seqlen: int) -> int:
                return (seqlen + pad_multiple - 1) // pad_multiple * pad_multiple

            grouping_key = sequence_packing_args.get("pair_grouping_key")
            grouping_values = None
            if grouping_key is not None:
                if grouping_key not in self.data:
                    raise KeyError(
                        f"sequence_packing pair_grouping_key={grouping_key!r} "
                        "is not present in the batch"
                    )
                grouping_values = self.data[grouping_key]
                if not isinstance(grouping_values, torch.Tensor):
                    grouping_values = torch.as_tensor(grouping_values)

            shared_prefix_halo = sequence_packing_args.get("shared_prefix_halo")
            shared_prefix_max_depth = sequence_packing_args.get(
                "shared_prefix_max_depth", 1
            )
            shared_prefix: list[int] = []
            shared_prefix_parent: list[int] = []

            # Store bin assignments for each chunk to reuse later
            all_chunk_bin_assignments = []
            all_chunk_padded_seqlens = []

            # Process each chunk separately to respect chunk boundaries
            for chunk_idx in range(num_chunks):
                chunk_start = chunk_idx * batch_size
                chunk_end = (chunk_idx + 1) * batch_size

                # Get sequence lengths for this chunk
                chunk_seqlens = input_lens[chunk_start:chunk_end]
                chunk_padded_seqlens_list = [
                    _get_padded_seqlen(seq_len.item()) for seq_len in chunk_seqlens
                ]

                if shared_prefix_halo and PREFIX_BLOCKS_TAG in self.data:
                    chunk = slice(chunk_start, chunk_end)
                    common_prefix_args: dict[str, Any] = dict(
                        sequence_lengths=chunk_seqlens.tolist(),
                        prompt_lengths=self.data[PROMPT_LENGTH_TAG][chunk].tolist(),
                        prefix_blocks=list(self.data[PREFIX_BLOCKS_TAG][chunk]),
                        block=PREFIX_BLOCK,
                        halo=shared_prefix_halo,
                        pad_multiple=pad_multiple,
                        min_saving=sequence_packing_args.get(
                            "shared_prefix_min_saving", 0.0
                        ),
                        max_reads=sequence_packing_args.get("shared_prefix_max_reads"),
                    )
                    if shared_prefix_max_depth > 1:
                        chunk_bin_assignments, held, parent = (
                            bin_packer.pack_prefix_trie(
                                **common_prefix_args, max_depth=shared_prefix_max_depth
                            )
                        )
                        # The worker finds a parent by its position in the microbatch,
                        # the bin's rows in order.
                        position = {
                            row: index
                            for bin_indices in chunk_bin_assignments
                            for index, row in enumerate(bin_indices)
                        }
                        shared_prefix_parent.extend(
                            position[row] if row >= 0 else -1 for row in parent
                        )
                    else:
                        chunk_bin_assignments, held = bin_packer.pack_common_prefixes(
                            **common_prefix_args
                        )
                    chunk_padded_seqlens_list = [
                        _get_padded_seqlen(length - left)
                        for length, left in zip(chunk_seqlens.tolist(), held)
                    ]
                    shared_prefix.extend(held)
                elif shared_prefix_halo and PROMPT_DIGEST_TAG in self.data:
                    chunk = slice(chunk_start, chunk_end)
                    chunk_bin_assignments, held = bin_packer.pack_shared_prefixes(
                        sequence_lengths=chunk_seqlens.tolist(),
                        prompts=list(
                            zip(
                                self.data[PROMPT_LENGTH_TAG][chunk].tolist(),
                                self.data[PROMPT_DIGEST_TAG][chunk].tolist(),
                            )
                        ),
                        halo=shared_prefix_halo,
                        pad_multiple=pad_multiple,
                    )
                    chunk_padded_seqlens_list = [
                        _get_padded_seqlen(length - left)
                        for length, left in zip(chunk_seqlens.tolist(), held)
                    ]
                    shared_prefix.extend(held)
                elif grouping_values is None:
                    chunk_bin_assignments = bin_packer.pack(
                        sequence_lengths=chunk_padded_seqlens_list,
                    )
                else:
                    # Treat every preference pair as one atomic virtual item.
                    # The packer sees the pair's combined padded length and the
                    # resulting bins are expanded back to sequence-row indices.
                    chunk_groups = grouping_values[chunk_start:chunk_end]
                    group_to_members: dict[int, list[int]] = {}
                    for local_idx, group_id in enumerate(chunk_groups.tolist()):
                        group_to_members.setdefault(int(group_id), []).append(local_idx)
                    sorted_group_ids = sorted(group_to_members)
                    group_lengths = [
                        sum(
                            chunk_padded_seqlens_list[member]
                            for member in group_to_members[group_id]
                        )
                        for group_id in sorted_group_ids
                    ]
                    bin_capacity = sequence_packing_args["max_tokens_per_microbatch"]
                    for group_id, group_length in zip(sorted_group_ids, group_lengths):
                        if group_length > bin_capacity:
                            raise ValueError(
                                f"sequence_packing pair group {group_id} requires "
                                f"{group_length} tokens but "
                                f"max_tokens_per_microbatch={bin_capacity}"
                            )
                    group_bins = bin_packer.pack(sequence_lengths=group_lengths)
                    chunk_bin_assignments = [
                        [
                            member
                            for group_position in group_bin
                            for member in group_to_members[
                                sorted_group_ids[group_position]
                            ]
                        ]
                        for group_bin in group_bins
                    ]
                all_chunk_bin_assignments.append(chunk_bin_assignments)
                all_chunk_padded_seqlens.append(chunk_padded_seqlens_list)
            if shared_prefix:
                self.data[SHARED_PREFIX] = torch.tensor(shared_prefix)
            if shared_prefix_parent:
                self.data[SHARED_PREFIX_PARENT] = torch.tensor(shared_prefix_parent)
            # Exclude ragged block digests from shards without leaving self.data mutated.
            saved_prefix_blocks = self.data.pop(PREFIX_BLOCKS_TAG, None)
            try:
                # create shards with the packed bins
                sharded_data: list[list[dict]] = [[] for _ in range(shards)]
                sharded_micro_indices: list = [[] for _ in range(shards)]
                sharded_micro_lengths: list = [[] for _ in range(shards)]
                sharded_elem_counts_per_gb: list = [[] for _ in range(shards)]
                global_indices_per_shard: list[list[int]] = [[] for _ in range(shards)]
                for chunk_idx in range(num_chunks):
                    chunk_sharded_micro_indices: list[list[list[int]]] = [
                        [] for _ in range(shards)
                    ]
                    chunk_sharded_micro_lengths: list[list[int]] = [
                        [] for _ in range(shards)
                    ]

                    chunk_start = chunk_idx * batch_size
                    chunk_padded_seqlens = all_chunk_padded_seqlens[chunk_idx]
                    for shard_idx in range(shards):
                        # Keep the packer's round-robin bin-to-rank assignment.
                        # Only execution order within each rank is configurable.
                        shard_bin_assignments = all_chunk_bin_assignments[chunk_idx][
                            shard_idx::shards
                        ]
                        if microbatch_order == "largest_first":
                            # Establish the largest token-scaled allocations first so
                            # smaller microbatches can reuse their cached segments.
                            shard_bin_assignments = sorted(
                                shard_bin_assignments,
                                key=lambda bin_indices: sum(
                                    chunk_padded_seqlens[i] for i in bin_indices
                                ),
                                reverse=True,
                            )

                        for bin_indices in shard_bin_assignments:
                            global_bin_indices = [i + chunk_start for i in bin_indices]
                            sharded_data[shard_idx].append(
                                self.select_indices(global_bin_indices)
                            )
                            global_indices_per_shard[shard_idx].extend(
                                global_bin_indices
                            )
                            bin_seqlen = sum(
                                chunk_padded_seqlens[i] for i in bin_indices
                            )

                            if chunk_sharded_micro_indices[shard_idx] == []:
                                chunk_sharded_micro_indices[shard_idx].append(
                                    [0, len(bin_indices)]
                                )
                            else:
                                prev_bin_end = chunk_sharded_micro_indices[shard_idx][
                                    -1
                                ][1]
                                chunk_sharded_micro_indices[shard_idx].append(
                                    [prev_bin_end, prev_bin_end + len(bin_indices)]
                                )
                            chunk_sharded_micro_lengths[shard_idx].append(bin_seqlen)

                    for shard_idx in range(shards):
                        sharded_micro_indices[shard_idx].append(
                            chunk_sharded_micro_indices[shard_idx]
                        )
                        sharded_micro_lengths[shard_idx].append(
                            chunk_sharded_micro_lengths[shard_idx]
                        )
                        sharded_elem_counts_per_gb[shard_idx].append(
                            chunk_sharded_micro_indices[shard_idx][-1][1]
                        )
            finally:
                if saved_prefix_blocks is not None:
                    self.data[PREFIX_BLOCKS_TAG] = saved_prefix_blocks

            # flatten global_indices_per_shard
            batch_sorted_indices = []
            for shard_idx in range(shards):
                batch_sorted_indices.extend(global_indices_per_shard[shard_idx])

            aggregated_shards = []
            for shard_idx in range(shards):
                shard = SlicedDataDict.from_batches(sharded_data[shard_idx])
                shard.micro_batch_indices = sharded_micro_indices[shard_idx]
                shard.micro_batch_lengths = sharded_micro_lengths[shard_idx]
                shard.elem_counts_per_gb = sharded_elem_counts_per_gb[shard_idx]
                aggregated_shards.append(shard)

            return aggregated_shards, batch_sorted_indices

        else:
            data = self.data

        aggregated_shards = [SlicedDataDict() for _ in range(shards)]

        # Group data by shard position across all chunks
        for shard_idx in range(shards):
            shard_ranges: list[tuple[int, int]] = []
            for chunk_idx in range(num_chunks):
                # Calculate indices for this particular sub-shard within the chunk
                chunk_start = chunk_idx * batch_size
                shard_start = chunk_start + shard_idx * shard_size
                shard_end = chunk_start + (shard_idx + 1) * shard_size
                if allow_uneven_shards:
                    # Cap the end index at the total batch size for the last shard
                    # or if shard_end calculation goes beyond total_batch_size
                    shard_start = min(shard_start, total_batch_size)
                    shard_end = min(shard_end, total_batch_size)

                if shard_start < shard_end:
                    shard_ranges.append((shard_start, shard_end))

            for k, v in data.items():
                if torch.is_tensor(v):
                    # Pre-allocate and copy each chunk once
                    rows = sum(end - start for start, end in shard_ranges)
                    shard_tensor = torch.empty(
                        (rows, *v.shape[1:]),
                        dtype=v.dtype,
                        device=v.device,
                    )
                    offset = 0
                    for start, end in shard_ranges:
                        span = end - start
                        shard_tensor[offset : offset + span].copy_(v[start:end])
                        offset += span

                    aggregated_shards[shard_idx][k] = shard_tensor
                elif isinstance(v, PackedTensor):
                    # PackedTensor is collected per chunk then concatenated once
                    packed_slices = [
                        v.slice(list(range(start, end))) for start, end in shard_ranges
                    ]

                    aggregated_shards[shard_idx][k] = (
                        PackedTensor.concat(packed_slices)
                        if packed_slices
                        else PackedTensor.empty_rows_like(v, 0)
                    )
                else:
                    shard_values = []
                    for start, end in shard_ranges:
                        shard_values.extend([v[i] for i in range(start, end)])

                    aggregated_shards[shard_idx][k] = shard_values

        # map inputs to microbatches such that the total number tokens in
        # a microbatch is as close to (including padding tokens) 'max_tokens_per_microbatch'
        if dynamic_batching_args is not None:
            max_tokens_per_microbatch = dynamic_batching_args[
                "max_tokens_per_microbatch"
            ]
            micro_batch_indices = []
            micro_batch_lengths = []
            # loop through each chunk, dividing the chunk into microbatches
            for chunk_idx in range(num_chunks):
                chunk_micro_batch_indices = [[0, 0]]
                chunk_micro_batch_lengths = [0]
                max_seqlen_this_mb = 0
                # for each indice in the shard, map it to an microbatch
                for shard_indice in range(shard_size):
                    # use the max seqlen of all shards to calculate the total number of tokens in the mb
                    # this ensures each DP rank has the same batch size each iteration which is
                    # required for Automodel and megatron policies.
                    max_seqlen_this_shard_indice = 0
                    chunk_start = chunk_idx * shard_size
                    chunk_end = (chunk_idx + 1) * shard_size
                    for shard in aggregated_shards:
                        input_lengths = shard[
                            dynamic_batching_args["input_lengths_key"]
                        ]
                        seq_len = input_lengths[chunk_start:chunk_end][
                            shard_indice
                        ].item()
                        max_seqlen_this_shard_indice = max(
                            max_seqlen_this_shard_indice, seq_len
                        )

                    # pad to nearest multiple specified
                    sequence_length_round = dynamic_batching_args[
                        "sequence_length_round"
                    ]
                    unpadded_seqlen = data[dynamic_batching_args["input_key"]].shape[1]

                    padded_seqlen = (
                        (max_seqlen_this_shard_indice + sequence_length_round - 1)
                        // sequence_length_round
                    ) * sequence_length_round
                    max_seqlen_this_shard_indice = min(padded_seqlen, unpadded_seqlen)
                    assert max_seqlen_this_shard_indice <= max_tokens_per_microbatch, (
                        f"got an input of padded ({sequence_length_round}) sequence length of {max_seqlen_this_shard_indice}, however max microbatch size is {max_tokens_per_microbatch} tokens"
                    )
                    # check if the sample at shard_indice may be added to the current mbs for all shards
                    # the total tokens of a mbs = number of indices in the mbs * the max sequence length in the mbs
                    curr_mbs_size = (
                        chunk_micro_batch_indices[-1][1]
                        - chunk_micro_batch_indices[-1][0]
                        + 1
                    )
                    max_seqlen_this_mb = max(
                        max_seqlen_this_mb, max_seqlen_this_shard_indice
                    )
                    total_tokens_in_mbs = curr_mbs_size * max_seqlen_this_mb
                    # if the current mbs can accomodate this indice, add it
                    if total_tokens_in_mbs <= max_tokens_per_microbatch:
                        chunk_micro_batch_indices[-1][-1] += 1
                        chunk_micro_batch_lengths[-1] = max_seqlen_this_mb
                    # otherwise start a new mbs
                    else:
                        chunk_micro_batch_indices.append(
                            [shard_indice, shard_indice + 1]
                        )
                        max_seqlen_this_mb = max_seqlen_this_shard_indice
                        chunk_micro_batch_lengths.append(max_seqlen_this_mb)

                micro_batch_indices.append(chunk_micro_batch_indices)
                micro_batch_lengths.append(chunk_micro_batch_lengths)

            for shard in aggregated_shards:
                shard.micro_batch_indices = micro_batch_indices
                shard.micro_batch_lengths = micro_batch_lengths
            return aggregated_shards, batch_sorted_indices

        return aggregated_shards

    def get_batch(self, batch_idx, batch_size=None) -> "SlicedDataDict":
        """Slices a subbatch from the batch.

        Args:
            batch_idx: the batch index to slice
            batch_size: the size of the batch to be sliced

        Returns:
            BatchedDataDict: A new BatchedDataDict containing the sliced data
        """
        if self.elem_counts_per_gb is not None:
            assert self.micro_batch_indices is not None, (
                "micro_batch_indices must be provided if sequence_packing is True"
            )
            elem_count = self.elem_counts_per_gb[batch_idx]
            cum_elem_count = [0]
            for i in range(len(self.elem_counts_per_gb)):
                cum_elem_count.append(cum_elem_count[i] + self.elem_counts_per_gb[i])

            batch = self.slice(cum_elem_count[batch_idx], cum_elem_count[batch_idx + 1])
            batch.micro_batch_indices = [self.micro_batch_indices[batch_idx]]
            batch.micro_batch_lengths = [self.micro_batch_lengths[batch_idx]]  # type: ignore # This exists if idxs do
            batch.elem_counts_per_gb = [elem_count]
            return batch

        start = batch_size * batch_idx
        end = batch_size * (batch_idx + 1)
        batch = self.slice(start, end)
        if self.micro_batch_indices is not None:
            batch.micro_batch_indices = [self.micro_batch_indices[batch_idx]]
            batch.micro_batch_lengths = [self.micro_batch_lengths[batch_idx]]  # type: ignore # This exists if idxs do

        return batch

    def slice(self, start: int, end: int) -> "SlicedDataDict":
        """Slices the batch from start to end.

        Args:
            start: Starting index (inclusive)
            end: Ending index (exclusive)

        Returns:
            BatchedDataDict: A new BatchedDataDict containing the sliced data
        """
        sliced_batch = SlicedDataDict()
        for k in self.data:
            if isinstance(self.data[k], PackedTensor):
                sliced_batch[k] = self.data[k].slice(list(range(start, end)))
                continue

            if isinstance(self.data[k], torch.Tensor):
                assert end <= self.data[k].shape[0], (
                    f"end: {end} is greater than the shape of the tensor: {self.data[k].shape[0]} for key: {k}"
                )
            v = self.data[k]
            sliced_batch[k] = (
                _select_nested_rows(v, range(start, end))
                if isinstance(v, torch.Tensor) and v.is_nested
                else v[start:end]
            )
        return sliced_batch

    def repeat_interleave(
        self,
        num_repeats: int,
        *,
        share_immutable_media: bool = False,
    ) -> Self:
        """Repeats the batch num_repeats times.

        For each element in the batch, repeat each value num_repeats times.
        i.e:
        {"key": torch.tensor([1, 2, 3]), "other_key": [1, 2, 3]} -> {"key": torch.tensor([1, 1, 2, 2, 3, 3]), "other_key": [1, 1, 2, 2, 3, 3]}

        When ``share_immutable_media`` is enabled, only explicit multimodal
        leaves share storage. Every surrounding row/message/content container
        remains independent.
        """
        repeated_batch: Self = type(self)()
        for k, v in self.data.items():
            if torch.is_tensor(v):
                # For tensors, use repeat_interleave to repeat each element
                repeated_batch[k] = v.repeat_interleave(num_repeats, dim=0)
            elif isinstance(v, PackedTensor):
                raise NotImplementedError(
                    "PackedTensor does not currently support repeat_interleave"
                )
            else:
                # For lists or other sequences, use a list comprehension to repeat each element
                repeated_items = []
                for item in v:
                    shared_leaves = (
                        _prepare_multimodal_sharing(
                            item,
                            media_context=k in VLLM_PROMPT_KEYS,
                        )
                        if share_immutable_media
                        else {}
                    )
                    repeated_items.extend(
                        deepcopy(item, dict(shared_leaves)) for _ in range(num_repeats)
                    )
                repeated_batch[k] = repeated_items
        return repeated_batch

    def truncate_tensors(self, dim: int, truncated_len: int):
        """Truncates tensors in this dict of a given dim to a given length."""
        for k, v in self.items():
            # Packed multimodal fields are not sequence-aligned — their
            # dim 1 is patch/image count — so narrowing them to the token
            # seqlen silently corrupts images (or raises when the patch
            # count is smaller than the seqlen). The in-memory
            # ``PackedTensor`` form is skipped by ``torch.is_tensor``
            # below, but the data-plane wire form is a nested tensor, so
            # name it here.
            if k in PACKED_MULTIMODAL_FIELDS:
                continue
            if torch.is_tensor(v) and v.is_nested:
                continue
            if torch.is_tensor(v) and len(v.shape) >= dim + 1:
                length = truncated_len
                if k in OPD_FULL_FIELDS:
                    # materialize() leaves the payload at its natural width,
                    # which can already be shorter than this microbatch's seqlen.
                    length = min(truncated_len, int(v.shape[dim]))
                self.data[k] = torch.narrow(v, dim=dim, start=0, length=length)

    def make_microbatch_iterator_with_dynamic_shapes(
        self,
        sequence_dim: int = 1,
    ) -> Iterator["SlicedDataDict"]:
        """Makes an iterator that yields microbatchs of dynamic batch and sequence sizes.

        Args:
            sequence_dim: the index of the sequence dim for all tensors in the data dict

        Returns:
            Iterator["SlicedDataDict"]: An iterator that yield dynamic microbatches
        """
        assert (
            self.micro_batch_indices is not None
            and len(self.micro_batch_indices) == 1
            and self.micro_batch_lengths is not None
        )

        for seqlen, (start_idx, end_idx) in zip(
            self.micro_batch_lengths[0], self.micro_batch_indices[0]
        ):
            mb = self.slice(start_idx, end_idx)
            mb.truncate_tensors(dim=sequence_dim, truncated_len=seqlen)
            yield mb

    def get_microbatch_iterator_dynamic_shapes_len(self) -> int:
        """Get the length of the microbatch iterator for dynamic shapes."""
        return len(self.micro_batch_indices[0])

    def make_microbatch_iterator_for_packable_sequences(
        self,
    ) -> Iterator["SlicedDataDict"]:
        """Make an iterator over the batch that yields microbatches that can be packed into a given max_tokens_per_microbatch."""
        assert (
            self.micro_batch_indices is not None
            and len(self.micro_batch_indices) == 1
            and self.micro_batch_lengths is not None
        )

        for seqlen, (start_idx, end_idx) in zip(
            self.micro_batch_lengths[0], self.micro_batch_indices[0]
        ):
            mb = self.slice(start_idx, end_idx)
            yield mb

    def get_microbatch_iterator_for_packable_sequences_len(self) -> tuple[int, int]:
        """Get the length of the microbatch iterator for sequence packing and the max packed seqlen."""
        return len(self.micro_batch_indices[0]), max(self.micro_batch_lengths[0])

    def make_microbatch_iterator(
        self, microbatch_size: int
    ) -> Iterator["SlicedDataDict"]:
        """Make an iterator over the batch that yields microbatches of size microbatch_size."""
        bsize = self.size
        assert bsize % microbatch_size == 0, (
            f"Data dict size ({bsize}) is not a multiple of the provided microbatch size ({microbatch_size})"
        )
        for i in range(0, bsize, microbatch_size):
            yield self.slice(i, i + microbatch_size)

    @property
    def size(self) -> int:
        """Get the batch size of the batch."""
        # Get the first key and use its size as the batch size
        # This assumes all keys have the same batch size
        if not self.data:
            return 0
        key = next(iter(self.data))
        if not torch.is_tensor(self.data[key]):
            return len(self.data[key])
        return self.data[key].shape[0]  # type: ignore # it's a tensor here

    def to(self, device: str | torch.device) -> Self:
        """Move tensors in batched dict to device."""
        for k, v in self.data.items():
            if torch.is_tensor(v):
                self.data[k] = v.to(device)
            elif isinstance(v, PackedTensor):
                self.data[k] = v.to(device)
        return self

    def select_indices(self, indices: Union[list[int], torch.Tensor]) -> Self:
        """Selects specific rows from the batch based on indices.

        Args:
            indices: A list or tensor of integer indices to select.

        Returns:
            BatchedDataDict: A new BatchedDataDict containing only the selected rows.
        """
        selected_batch: Self = type(self)()
        for k, v in self.data.items():
            if torch.is_tensor(v) and v.is_nested:
                selected_batch[k] = _select_nested_rows(v, indices)
            elif torch.is_tensor(v):
                selected_batch[k] = v[indices]
            elif isinstance(v, PackedTensor):
                selected_batch[k] = v.slice(indices)
            elif isinstance(v, list):
                selected_batch[k] = [v[i] for i in indices]
            else:
                # Handle other potential types if necessary, or raise error
                raise TypeError(
                    f"Unsupported type {type(v)} for index selection in BatchedDataDict"
                )
        return selected_batch

    def get_dict(self) -> dict[Any, Any]:
        """Get the underlying data dictionary."""
        return self.data


class SlicedDataDict(BatchedDataDict):
    """A specialized subclass of BatchedDataDict that represents a slice or shard of a larger batch.

    This class provides a distinct type to differentiate between full batches and sliced/sharded batches, which can be helpful for
    type checking.
    """

    pass
