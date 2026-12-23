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

"""Sequence packing algorithms for efficient batching of variable-length sequences."""

import enum
import heapq
import math
import random
from abc import ABC, abstractmethod
from bisect import bisect, bisect_right
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union


class PackingAlgorithm(enum.Enum):
    """Enum for supported sequence packing algorithms."""

    CONCATENATIVE = "concatenative"
    FIRST_FIT_DECREASING = "first_fit_decreasing"
    FIRST_FIT_SHUFFLE = "first_fit_shuffle"
    MODIFIED_FIRST_FIT_DECREASING = "modified_first_fit_decreasing"
    GREEDY_KNAPSACK = "greedy_knapsack"
    BALANCED_GREEDY_KNAPSACK = "balanced_greedy_knapsack"


class SequencePacker(ABC):
    """Abstract base class for sequence packing algorithms.

    Sequence packing is the process of efficiently arranging sequences of different
    lengths into fixed-capacity bins (batches) to maximize computational efficiency.
    """

    def __init__(
        self,
        bin_capacity: int,
        collect_metrics: bool = False,
        min_bin_count: Optional[int] = None,
        bin_count_multiple: Optional[int] = None,
        max_sequences_per_bin: Optional[int] = None,
    ):
        """Initialize the sequence packer.

        Args:
            bin_capacity: The maximum capacity of each bin.
            collect_metrics: Whether to collect metrics across multiple packing operations.
            min_bin_count: Minimum number of bins to create, even if fewer would suffice.
                          If None, no minimum is enforced.
            bin_count_multiple: The total number of bins must be a multiple of this value.
                               If None, no multiple constraint is enforced.
            max_sequences_per_bin: Optional cap on the number of atomic
                sequence/group entries placed in one bin.

        Raises:
            ValueError: If min_bin_count or bin_count_multiple are invalid.
        """
        self.bin_capacity = bin_capacity
        self.collect_metrics = collect_metrics
        self.min_bin_count = min_bin_count
        self.bin_count_multiple = bin_count_multiple
        self.max_sequences_per_bin = max_sequences_per_bin
        self.metrics = None

        # Validate parameters
        if min_bin_count is not None and min_bin_count < 0:
            raise ValueError("min_bin_count must be nonnegative")
        if bin_count_multiple is not None and bin_count_multiple < 1:
            raise ValueError("bin_count_multiple must be positive")
        if max_sequences_per_bin is not None and max_sequences_per_bin < 1:
            raise ValueError(
                "max_sequences_per_bin must be >= 1 (or None for unlimited)"
            )

        if collect_metrics:
            from nemo_rl.data.packing.metrics import PackingMetrics

            self.metrics = PackingMetrics()

    @abstractmethod
    def _pack_implementation(self, sequence_lengths: List[int]) -> List[List[int]]:
        """Implementation of the packing algorithm.

        Args:
            sequence_lengths: A list of sequence lengths to pack.

        Returns:
            A list of bins, where each bin is a list of indices into the original
            sequence_lengths list.
        """
        pass

    def _adjust_bin_count(self, bins: List[List[int]]) -> List[List[int]]:
        """Adjust the number of bins to meet minimum and multiple constraints.

        This method preserves the existing bin packing as much as possible and only
        moves sequences one at a time to create additional bins when needed.

        Args:
            bins: The original bins from the packing algorithm.

        Returns:
            Adjusted bins with minimal changes to meet constraints.

        Raises:
            ValueError: If there aren't enough sequences to fill the required number of bins.
        """
        current_bin_count = len(bins)
        target_bin_count = current_bin_count

        if self.min_bin_count is not None:
            target_bin_count = max(target_bin_count, self.min_bin_count)

        if self.bin_count_multiple is not None:
            remainder = target_bin_count % self.bin_count_multiple
            if remainder != 0:
                target_bin_count += self.bin_count_multiple - remainder

        if target_bin_count == current_bin_count:
            return bins

        # Count total sequences
        total_sequences = sum(len(bin_contents) for bin_contents in bins)
        if total_sequences < target_bin_count:
            raise ValueError(
                f"Cannot create {target_bin_count} bins with only {total_sequences} sequences. "
                f"Each bin must contain at least one sequence. "
                f"Either reduce min_bin_count/bin_count_multiple or provide more sequences."
            )

        adjusted_bins = [bin_contents.copy() for bin_contents in bins]
        additional_bins_needed = target_bin_count - current_bin_count
        for _ in range(additional_bins_needed):
            adjusted_bins.append([])

        # Move sequences from existing bins to new bins
        bin_sizes = [
            (len(bin_contents), i)
            for i, bin_contents in enumerate(adjusted_bins[:current_bin_count])
        ]
        bin_sizes.sort(reverse=True)  # Sort by size, largest first

        source_bin_idx = 0

        for new_bin_idx in range(current_bin_count, target_bin_count):
            # Find a bin with at least 2 sequences (so we can move one and leave at least one)
            while source_bin_idx < len(bin_sizes):
                bin_size, original_bin_idx = bin_sizes[source_bin_idx]
                current_size = len(adjusted_bins[original_bin_idx])

                if current_size > 1:
                    # Move one sequence from this bin to the new bin
                    sequence_to_move = adjusted_bins[original_bin_idx].pop()
                    adjusted_bins[new_bin_idx].append(sequence_to_move)
                    break
                else:
                    # This bin only has one sequence, try the next one
                    source_bin_idx += 1
            else:
                # If we get here, we couldn't find any bin with more than 1 sequence
                # This should not happen given our earlier validation, but let's handle it
                raise ValueError(
                    f"Cannot create additional bins: insufficient sequences to redistribute. "
                    f"Need {additional_bins_needed} additional bins but cannot find enough "
                    f"bins with multiple sequences to redistribute from."
                    f"WARNING: Triggering this section of code is a bug. Please report it."
                )

        return adjusted_bins

    def pack(self, sequence_lengths: List[int]) -> List[List[int]]:
        """Pack sequences into bins and update metrics if enabled.

        Args:
            sequence_lengths: A list of sequence lengths to pack.

        Returns:
            A list of bins, where each bin is a list of indices into the original
            sequence_lengths list. The number of bins will satisfy min_bin_count
            and bin_count_multiple constraints if specified.
        """
        # Call the implementation
        bins = self._pack_implementation(sequence_lengths)

        # Adjust bin count to meet constraints
        bins = self._adjust_bin_count(bins)

        # Update metrics if collection is enabled
        if self.collect_metrics and self.metrics:
            self.metrics.update(sequence_lengths, bins, self.bin_capacity)

        return bins

    def pack_shared_prefixes(
        self,
        sequence_lengths: List[int],
        prompts: List[Tuple[int, int]],
        halo: int,
        pad_multiple: int,
        max_reads: Optional[int] = None,
    ) -> Tuple[List[List[int]], List[int]]:
        """Pack next-fit, storing each prompt once per bin.

        The first sequence with a prompt in a bin stores it whole,
        while the rest only store its last `halo` tokens.

        Args:
            sequence_lengths: Unpadded length of each sequence.
            prompts: Per sequence, its prompt length and a key that equal prompts share.
            halo: Prompt tokens a sequence stores even when another one holds its prompt.
            pad_multiple: Each stored sequence is padded to a multiple of this value.
            max_reads: Optional per-bin cap on total unshared (read) padded tokens.

        Returns:
            The bins, as from ``pack``, and per sequence the prompt tokens it leaves
            to the first sequence of its bin with the same prompt.
        """
        leaves = [max(length - halo, 0) for length, _ in prompts]

        def stored(index: int, held: bool) -> int:
            length = sequence_lengths[index] - (leaves[index] if held else 0)
            return -(-length // pad_multiple) * pad_multiple

        self._validate_sequence_lengths([stored(i, False) for i in range(len(prompts))])
        read_limit = max_reads if max_reads is not None else float("inf")
        assert read_limit >= self.bin_capacity
        bins: List[List[int]] = []
        here: set[Tuple[int, int]] = set()
        room = -1
        read_room: float = -1
        for index in sorted(range(len(prompts)), key=prompts.__getitem__):
            cost = stored(index, prompts[index] in here)
            read_cost = stored(index, False)
            if (
                cost > room
                or read_cost > read_room
                or len(bins[-1]) == self.max_sequences_per_bin
            ):
                bins.append([])
                here, room, read_room, cost = (
                    set(),
                    self.bin_capacity,
                    read_limit,
                    read_cost,
                )
            bins[-1].append(index)
            here.add(prompts[index])
            room -= cost
            read_room -= read_cost
        # A sequence moved to a bin of its own stores its prompt whole there.
        bins = self._adjust_bin_count(bins)
        held = [0] * len(prompts)
        for bin_indices in bins:
            first: Dict[Tuple[int, int], int] = {}
            for index in bin_indices:
                if first.setdefault(prompts[index], index) != index:
                    held[index] = leaves[index]
        return bins, held

    def pack_common_prefixes(
        self,
        sequence_lengths: List[int],
        prompt_lengths: List[int],
        prefix_blocks: List[List[int]],
        block: int,
        halo: int,
        pad_multiple: int,
        window: int = 64,
        min_saving: float = 0.0,
        max_reads: Optional[int] = None,
    ) -> Tuple[List[List[int]], List[int]]:
        """Pack rows so that a row reads its longest common prefix with another row.

        A forest rollout writes one row per captured call chain, and a harness that
        rewrites its history starts a new chain at a call whose prompt shares a long
        prefix with earlier rows. Megatron-LM shares one level: a dependent row reads
        its leading tokens from one holder row of its microbatch, and a holder reads
        from no row. A dependent leaves at most its prompt minus ``halo`` tokens,
        because it scores every token after its prompt itself, and the holder keeps
        ``halo`` tokens after the ones it holds, the same tokens as the dependent's
        (an MTP depth of a head row reads them). Sharing is in whole blocks.

        The rows are put into stars, one holder and its dependents. Candidate pairs
        come from the lexicographic order of the block digests, where rows with a
        long common prefix are close: each row is paired with the ``window`` rows on
        each side. Holders are chosen greedily, each time the row that adds the most
        left tokens, and every other row leaves its tokens to the holder it shares
        the most with. Stars are then packed first-fit decreasing, and a star over
        the budget is split and its rest packed again in the same way.

        Args:
            sequence_lengths: Unpadded length of each sequence.
            prompt_lengths: Per sequence, its leading tokens that carry no loss.
            prefix_blocks: Per sequence, the digests of its first ``k * block``
                tokens for k = 1, 2, ... (empty: the row never shares).
            block: Tokens per digest.
            halo: Prompt tokens a sequence stores even when another one holds them.
            pad_multiple: Each stored sequence is padded to a multiple of this value.
            window: Rows on each side, in digest order, that a row is paired with.
            min_saving: A star, and then a bin, that leaves less than this fraction
                of its tokens stores them all (a bin only if they fit): a microbatch
                with a dependent row costs a fixed share more to run.
            max_reads: At most this many tokens per bin, counted before sharing (the
                keys its attention reads, as a flat bin of the same rows would
                store them), None for no bound. A bin stores far fewer tokens than
                it reads when it shares, and its attention time follows the reads.

        Returns:
            The bins, as from ``pack``, with each holder followed by its dependents,
            and per sequence the tokens it leaves to the nearest earlier holder.
        """

        def padded(length: int) -> int:
            return -(-length // pad_multiple) * pad_multiple

        self._validate_sequence_lengths([padded(length) for length in sequence_lengths])
        if max_reads is None:
            max_reads = 1 << 62
        assert max_reads >= self.bin_capacity, (max_reads, self.bin_capacity)
        held = [0] * len(sequence_lengths)

        def stars(rows: List[int]) -> List[List[int]]:
            """Group rows into stars: [holder, dependent, ...], setting ``held``."""
            order = sorted(rows, key=prefix_blocks.__getitem__)
            adjacent = [
                _common_blocks(prefix_blocks[a], prefix_blocks[b]) * block
                for a, b in zip(order, order[1:])
            ]
            # leaves[h][d]: tokens that row d leaves when row h holds them.
            leaves: Dict[int, Dict[int, int]] = {}
            for x in range(len(order)):
                for step in (1, -1):
                    shared, y = 1 << 62, x
                    for _ in range(window):
                        y += step
                        if not 0 <= y < len(order):
                            break
                        shared = min(shared, adjacent[min(y, y - step)])
                        # The dependent stores halo tokens before its first loss, and
                        # the holder keeps halo tokens after the head (Megatron-LM). An
                        # MTP depth of a head row reads tokens after it, so the halo
                        # after the head is common to both rows too.
                        left = min(shared, prompt_lengths[order[x]]) - halo
                        if left < block:
                            break
                        left = min(left, sequence_lengths[order[y]] - halo)
                        left -= left % block
                        if left >= block:
                            leaves.setdefault(order[y], {})[order[x]] = left
            # Greedy holder choice: take the row that adds the most left tokens as a
            # holder, until none adds any. A new holder stops leaving its own tokens,
            # and a row moves to a new holder that it leaves more to. Gains only fall
            # as holders are added, so a stale gain is an upper bound (lazy greedy).
            best = {row: 0 for row in rows}
            holder_of = {row: row for row in rows}
            holders: set = set()

            def gain(h: int) -> int:
                total = -best[h]
                for d, left in leaves[h].items():
                    if d not in holders and left > best[d]:
                        total += left - best[d]
                return total

            heap = [(-gain(h), h) for h in leaves]
            heapq.heapify(heap)
            while heap:
                _, h = heapq.heappop(heap)
                current = gain(h)
                if current <= 0:
                    continue
                if heap and current < -heap[0][0]:
                    heapq.heappush(heap, (-current, h))
                    continue
                holders.add(h)
                best[h], holder_of[h] = 0, h
                for d, left in leaves[h].items():
                    if d not in holders and left > best[d]:
                        best[d], holder_of[d] = left, h
            # A holder whose dependents all moved to other holders may leave its own.
            kept = {holder_of[row] for row in rows if holder_of[row] != row}
            for h in sorted(holders - kept):
                offers = [(leaves[g][h], g) for g in kept if h in leaves.get(g, {})]
                if offers:
                    best[h], holder_of[h] = max(offers)
                    holders.discard(h)
            grouped: Dict[int, List[int]] = {}
            for row in order:
                held[row] = best[row]
                grouped.setdefault(holder_of[row], []).append(row)
            return [
                [holder] + [row for row in members if row != holder]
                for holder, members in grouped.items()
            ]

        def size(star: List[int]) -> int:
            return sum(padded(sequence_lengths[row] - held[row]) for row in star)

        def reads(star: List[int]) -> int:
            return sum(padded(sequence_lengths[row]) for row in star)

        def worth(rows: List[int]) -> List[List[int]]:
            """Return stars of ``rows``, splitting any star below ``min_saving`` into unshared rows."""
            kept = []
            for star in stars(rows):
                whole = reads(star)
                if whole - size(star) >= min_saving * whole:
                    kept.append(star)
                    continue
                for row in star:
                    held[row] = 0
                    kept.append([row])
            return kept

        pending = worth(list(range(len(sequence_lengths))))
        fitting: List[List[int]] = []
        while pending:
            star = pending.pop()
            if (
                size(star) <= self.bin_capacity
                and reads(star) <= max_reads
                and (
                    self.max_sequences_per_bin is None
                    or len(star) <= self.max_sequences_per_bin
                )
            ):
                fitting.append(star)
                continue
            # Keep the holder and the dependents that leave the most, regroup the rest.
            kept, room = (
                [star[0]],
                self.bin_capacity - padded(sequence_lengths[star[0]]),
            )
            read_room = max_reads - padded(sequence_lengths[star[0]])
            rest = []
            for row in sorted(star[1:], key=lambda r: -held[r]):
                cost = padded(sequence_lengths[row] - held[row])
                if (
                    cost <= room
                    and reads([row]) <= read_room
                    and (
                        self.max_sequences_per_bin is None
                        or len(kept) < self.max_sequences_per_bin
                    )
                ):
                    kept.append(row)
                    room -= cost
                    read_room -= reads([row])
                else:
                    rest.append(row)
            for row in rest:
                held[row] = 0
            fitting.append(kept)
            pending.extend(worth(rest))
        bins = self._first_fit_decreasing(fitting, size, reads, max_reads)
        # Moving rows keeps the rest valid: each bin loses its last rows, and a row
        # moved to a bin of its own stores all of its tokens.
        bins = self._adjust_bin_count(bins)
        for bin_indices in bins:
            if bin_indices and held[bin_indices[0]]:
                held[bin_indices[0]] = 0
            whole = reads(bin_indices)
            stored = size(bin_indices)
            if (
                any(held[r] > 0 for r in bin_indices)
                and whole - stored < min_saving * whole
                and whole <= self.bin_capacity
            ):
                for row in bin_indices:
                    held[row] = 0
        return bins, held

    def pack_prefix_trie(
        self,
        sequence_lengths: List[int],
        prompt_lengths: List[int],
        prefix_blocks: List[List[int]],
        block: int,
        halo: int,
        pad_multiple: int,
        min_saving: float = 0.0,
        max_reads: Optional[int] = None,
        max_depth: int = 32,
    ) -> Tuple[List[List[int]], List[int], List[int]]:
        """Pack rows so that a row reads its longest common prefix from any earlier row.

        The multi-level form of ``pack_common_prefixes``: the row that a dependent
        row reads from, its parent, may read from a row itself. In forest training
        the calls of one trajectory extend each other, and each row of such a chain
        stores little more than the tokens it adds to its parent. The full sequence
        of a row is the first ``held`` tokens of its parent's full sequence, then
        its own tokens.

        The packer builds a compressed trie over the block digests and visits the
        smallest prompt subtrees first so shorter prefixes can serve as parents for
        longer siblings. It links each row to the valid ancestor it holds the most
        from, carves oversize trees bottom-up (relinking small detached siblings so
        only one root pays re-materialization), compresses depth per part to
        ``max_depth``, and packs parts with 2D best-fit decreasing plus bin
        compaction via cheapest internal subtree cuts. Trees and bins saving less
        than ``min_saving`` of their tokens store them all.

        Args:
            sequence_lengths: Unpadded length of each sequence.
            prompt_lengths: Per sequence, its leading tokens that carry no loss.
            prefix_blocks: Per sequence, the digests of its first ``k * block``
                tokens for k = 1, 2, ... (empty: the row never shares).
            block: Tokens per digest.
            halo: Tokens that a row and its parent have in common after the ones the
                row holds (an MTP depth of the parent's last held row reads them).
            pad_multiple: Each stored sequence is padded to a multiple of this value.
            min_saving: As in ``pack_common_prefixes``, per tree and then per bin.
            max_reads: As in ``pack_common_prefixes``: the tokens of a bin's rows
                before sharing, None for no bound.
            max_depth: At most this many parents on the chain above a row. With 1
                every parent stores all its tokens, the one-level contract.

        Returns:
            The bins, as from ``pack``, a parent earlier in its bin than each row that
            reads it. Per sequence, the tokens it leaves to its parent. Per sequence,
            its parent as an index into ``sequence_lengths``, -1 for none.
        """

        def padded(length: int) -> int:
            return -(-length // pad_multiple) * pad_multiple

        self._validate_sequence_lengths([padded(length) for length in sequence_lengths])
        if max_reads is None:
            max_reads = 1 << 62
        assert max_reads >= self.bin_capacity, (max_reads, self.bin_capacity)
        assert max_depth >= 1, max_depth

        count = len(sequence_lengths)
        cap = self.bin_capacity
        max_seq = self.max_sequences_per_bin or (1 << 62)
        held, parent, common = [0] * count, [-1] * count, [0] * count

        def preorder(start: int, children: Any) -> List[int]:
            order_out: List[int] = []
            stack = [start]
            while stack:
                node = stack.pop()
                order_out.append(node)
                stack.extend(child for child in reversed(children[node]) if child >= 0)
            return order_out

        # 1. Compressed prefix trie DFS visiting smallest prompt_len subtrees first.
        # Row leaves are stored as bitwise-not (~row) to distinguish from trie nodes.
        lex = sorted(range(count), key=prefix_blocks.__getitem__)
        lcp = [0] + [
            _common_blocks(prefix_blocks[a], prefix_blocks[b])
            for a, b in zip(lex, lex[1:])
        ]
        node_depth: List[int] = [0]
        trie_children: List[List[int]] = [[]]
        stack = [0]
        for i, row in enumerate(lex):
            last = -1
            while len(stack) > 1 and node_depth[stack[-1]] > lcp[i]:
                last = stack.pop()
            if node_depth[stack[-1]] < lcp[i]:
                mid = len(node_depth)
                node_depth.append(lcp[i])
                trie_children.append([last])
                trie_children[stack[-1]][-1] = mid
                stack.append(mid)
            if node_depth[stack[-1]] < len(prefix_blocks[row]):
                leaf_parent = len(node_depth)
                trie_children[stack[-1]].append(leaf_parent)
                stack.append(leaf_parent)
                node_depth.append(len(prefix_blocks[row]))
                trie_children.append([])
            trie_children[stack[-1]].append(~row)
        subtree_key = [(1 << 62, 0)] * len(node_depth)
        for node in reversed(preorder(0, trie_children)):
            subtree_key[node] = min(
                (
                    (prompt_lengths[~child], -sequence_lengths[~child])
                    if child < 0
                    else subtree_key[child]
                    for child in trie_children[node]
                ),
                default=(1 << 62, 0),
            )
        rank, pos, walk = [0] * count, 0, [0]
        while walk:
            node = walk.pop()
            if node < 0:
                rank[~node] = pos
                pos += 1
            else:
                walk.extend(
                    sorted(
                        trie_children[node],
                        key=lambda child: (
                            (prompt_lengths[~child], -sequence_lengths[~child])
                            if child < 0
                            else subtree_key[child]
                        ),
                        reverse=True,
                    )
                )

        # 2. Link uncapped forest in trie order and carve oversize trees bottom-up.
        read_bounded = max_reads < (1 << 60)

        def carve(
            root: int,
            children: Dict[int, List[int]],
            out: List[List[int]],
            requeue: Optional[List[List[int]]],
        ) -> None:
            sub_size: Dict[int, int] = {}
            sub_reads: Dict[int, int] = {}
            sub_count: Dict[int, int] = {}
            for node in reversed(preorder(root, children)):
                size_attached = padded(sequence_lengths[node] - held[node])
                size_detached = padded(sequence_lengths[node])
                tot_detached = size_detached + sum(sub_size[c] for c in children[node])
                tot_reads = size_detached + sum(sub_reads[c] for c in children[node])
                tot_count = 1 + sum(sub_count[c] for c in children[node])
                # Carve read-bound trees to 75% of max_reads so low-compression parts can pair.
                if (
                    read_bounded
                    and tot_reads > max_reads
                    and tot_reads * cap > tot_detached * max_reads
                ):
                    read_cap = max(size_detached, int(0.75 * max_reads))
                else:
                    read_cap = max_reads
                if (
                    tot_detached <= cap
                    and tot_reads <= read_cap
                    and tot_count <= max_seq
                ):
                    sub_size[node] = size_attached + sum(
                        sub_size[c] for c in children[node]
                    )
                    sub_reads[node] = tot_reads
                    sub_count[node] = tot_count
                    continue
                room = cap - size_detached
                read_room = read_cap - size_detached
                seq_room = max_seq - 1
                kept: List[int] = []
                detached: List[int] = []
                for child in sorted(
                    children[node],
                    key=lambda c: (
                        -(
                            padded(sequence_lengths[c])
                            - padded(sequence_lengths[c] - held[c])
                        ),
                        -sub_size[c],
                    ),
                ):
                    if (
                        sub_size[child] <= room
                        and sub_reads[child] <= read_room
                        and sub_count[child] <= seq_room
                    ):
                        kept.append(child)
                        room -= sub_size[child]
                        read_room -= sub_reads[child]
                        seq_room -= sub_count[child]
                    else:
                        detached.append(child)
                children[node] = kept
                sub_size[node] = size_attached + sum(sub_size[c] for c in kept)
                sub_reads[node] = size_detached + sum(sub_reads[c] for c in kept)
                sub_count[node] = 1 + sum(sub_count[c] for c in kept)
                if requeue is not None and max_seq > 1:
                    small = [
                        c
                        for c in detached
                        if sub_size[c]
                        + padded(sequence_lengths[c])
                        - padded(sequence_lengths[c] - held[c])
                        < int(0.65 * cap)
                        and sub_reads[c] < int(0.65 * read_cap)
                    ]
                    if len(small) > 1:
                        requeue.append(
                            [x for c in small for x in preorder(c, children)]
                        )
                        small_set = set(small)
                        detached = [c for c in detached if c not in small_set]
                for child in detached:
                    held[child], parent[child], common[child] = 0, -1, 0
                    out.append(preorder(child, children))
            out.append(preorder(root, children))

        raw_parts: List[List[int]] = []
        requeue: List[List[int]] = [list(range(count))]
        while requeue:
            order = sorted(requeue.pop(), key=rank.__getitem__)
            adjacent = [0] + [
                _common_blocks(prefix_blocks[a], prefix_blocks[b])
                for a, b in zip(order, order[1:])
            ]
            children: Dict[int, List[int]] = {row: [] for row in order}
            roots: List[int] = []
            for i, row in enumerate(order):
                held[row], parent[row], common[row] = 0, -1, 0
                cand, shared = (order[i - 1], adjacent[i]) if i else (-1, 0)
                while cand != -1:
                    # The parent keeps halo tokens after the held ones (Megatron-LM).
                    left = (
                        (
                            min(
                                shared * block,
                                prompt_lengths[row],
                                sequence_lengths[cand],
                            )
                            - halo
                        )
                        // block
                    ) * block
                    if left >= block and left > held[cand] and left >= held[row]:
                        held[row], parent[row], common[row] = left, cand, shared
                    shared = min(shared, common[cand])
                    cand = parent[cand]
                if parent[row] == -1:
                    roots.append(row)
                else:
                    children[parent[row]].append(row)
            for root in roots:
                carve(root, children, raw_parts, requeue)

        # 3. Compress depth per bin-sized part so each bin keeps the full max_depth budget.
        parts: List[List[int]] = []
        for part in raw_parts:
            part_children: Dict[int, List[int]] = {row: [] for row in part}
            for row in part[1:]:
                part_children[parent[row]].append(row)
            orig_held = {row: held[row] for row in part}
            height: Dict[int, int] = {}
            max_desc_held: Dict[int, int] = {}
            for node in reversed(part):
                height[node] = max(
                    (height[c] + 1 for c in part_children[node]), default=0
                )
                max_desc_held[node] = max(
                    (max_desc_held[c] for c in part_children[node]),
                    default=orig_held[node],
                )
            if height[part[0]] > max_depth:
                new_children: Dict[int, List[int]] = {row: [] for row in part}
                work_stack = [
                    (c, part[0], 0, common[c]) for c in reversed(part_children[part[0]])
                ]
                while work_stack:
                    node, anc, anc_depth, shared = work_stack.pop()
                    parent[node] = anc
                    held[node] = (
                        (
                            min(
                                shared * block,
                                prompt_lengths[node],
                                sequence_lengths[anc],
                            )
                            - halo
                        )
                        // block
                    ) * block
                    common[node] = shared
                    new_children[anc].append(node)
                    remaining = max_depth - anc_depth
                    promote = (
                        remaining >= 2
                        and height[node] > 0
                        and (
                            height[node] + 1 <= remaining
                            or (orig_held[node] - orig_held[anc]) * remaining
                            >= max_desc_held[node] - orig_held[anc]
                        )
                    )
                    if promote:
                        next_anc, next_depth, next_shared = node, anc_depth + 1, 1 << 62
                    else:
                        next_anc, next_depth, next_shared = anc, anc_depth, shared
                    work_stack.extend(
                        (c, next_anc, next_depth, min(next_shared, common[c]))
                        for c in reversed(part_children[node])
                    )
                part_children = new_children
                part = preorder(part[0], new_children)
            if sum(padded(sequence_lengths[r] - held[r]) for r in part) > cap:
                carve(part[0], part_children, parts, None)
            else:
                parts.append(part)

        def size(rows: List[int]) -> int:
            return sum(padded(sequence_lengths[r] - held[r]) for r in rows)

        def reads(rows: List[int]) -> int:
            return sum(padded(sequence_lengths[r]) for r in rows)

        if min_saving > 0.0:
            filtered_parts: List[List[int]] = []
            for part in parts:
                part_reads, part_size = reads(part), size(part)
                if (
                    any(held[r] > 0 for r in part)
                    and part_reads - part_size < min_saving * part_reads
                ):
                    for row in part:
                        held[row], parent[row] = 0, -1
                        filtered_parts.append([row])
                else:
                    filtered_parts.append(part)
            parts = filtered_parts

        if not any(held):
            bins = self._first_fit_decreasing(
                [[r] for r in lex], size, reads, max_reads
            )
            return self._adjust_bin_count(bins), held, parent

        # 4. 2D Best-Fit Decreasing + compaction dissolving least-full bins via subtree cuts.
        bin_parts: List[List[List[int]]] = []
        bin_stats: List[List[int]] = []

        def best_bin(
            part_size: int,
            part_reads: int,
            part_count: int,
            stats: List[List[int]],
            skip: int = -1,
        ) -> int:
            best_idx = -1
            best_score = float("inf")
            for idx, (bs, br, bc) in enumerate(stats):
                if (
                    idx == skip
                    or bs + part_size > cap
                    or br + part_reads > max_reads
                    or bc + part_count > max_seq
                ):
                    continue
                if read_bounded:
                    size_fill = (bs + part_size) / cap
                    read_fill = (br + part_reads) / max_reads
                    score = abs(size_fill - read_fill) + 0.5 * (
                        1.0 - max(size_fill, read_fill)
                    )
                else:
                    score = float(cap - bs - part_size)
                if score < best_score:
                    best_score = score
                    best_idx = idx
            return best_idx

        for part in sorted(
            parts,
            key=lambda p: -max(size(p) / cap, reads(p) / max_reads),
        ):
            part_size, part_reads = size(part), reads(part)
            idx = best_bin(part_size, part_reads, len(part), bin_stats)
            if idx != -1:
                bin_parts[idx].append(part)
                bin_stats[idx][0] += part_size
                bin_stats[idx][1] += part_reads
                bin_stats[idx][2] += len(part)
            else:
                bin_parts.append([part])
                bin_stats.append([part_size, part_reads, len(part)])

        changed = True
        while changed and len(bin_parts) > 1:
            changed = False
            candidates = sorted(
                range(len(bin_parts)),
                key=lambda j: max(bin_stats[j][0] / cap, bin_stats[j][1] / max_reads),
            )[:16]
            for bi in candidates:
                if (
                    sum(cap - s[0] for j, s in enumerate(bin_stats) if j != bi)
                    < bin_stats[bi][0]
                ):
                    continue
                if (
                    read_bounded
                    and sum(
                        max_reads - s[1] for j, s in enumerate(bin_stats) if j != bi
                    )
                    < bin_stats[bi][1]
                ):
                    continue
                trial = [list(s) for s in bin_stats]
                work = list(bin_parts[bi])
                detached_roots: set = set()
                placements: List[Tuple[int, List[int], int, int]] = []
                extra_tokens = 0
                ok = True
                while work:
                    part = work.pop()
                    part_size = sum(
                        padded(sequence_lengths[r])
                        if r in detached_roots
                        else padded(sequence_lengths[r] - held[r])
                        for r in part
                    )
                    part_reads = reads(part)
                    idx = best_bin(part_size, part_reads, len(part), trial, skip=bi)
                    if idx != -1:
                        placements.append((idx, part, part_size, part_reads))
                        trial[idx][0] += part_size
                        trial[idx][1] += part_reads
                        trial[idx][2] += len(part)
                        continue
                    if len(part) < 2:
                        ok = False
                        break
                    max_size_hole = max(
                        cap - trial[k][0] for k in range(len(trial)) if k != bi
                    )
                    max_read_hole = max(
                        max_reads - trial[k][1] for k in range(len(trial)) if k != bi
                    )
                    local_kids: Dict[int, List[int]] = {row: [] for row in part}
                    for row in part[1:]:
                        local_kids[parent[row]].append(row)
                    sub_s: Dict[int, int] = {}
                    sub_r: Dict[int, int] = {}
                    sub_c: Dict[int, int] = {}
                    for row in reversed(part):
                        own_cost = (
                            padded(sequence_lengths[row])
                            if row in detached_roots
                            else padded(sequence_lengths[row] - held[row])
                        )
                        sub_s[row] = own_cost + sum(sub_s[c] for c in local_kids[row])
                        sub_r[row] = padded(sequence_lengths[row]) + sum(
                            sub_r[c] for c in local_kids[row]
                        )
                        sub_c[row] = 1 + sum(sub_c[c] for c in local_kids[row])
                    best_cut = -1
                    best_cut_score = (9, float("inf"))
                    best_cut_extra = 0
                    for node in part[1:]:
                        cut_extra = padded(sequence_lengths[node]) - padded(
                            sequence_lengths[node] - held[node]
                        )
                        if extra_tokens + cut_extra > int(0.40 * cap):
                            continue
                        cut_size = sub_s[node] + cut_extra
                        rem_size = part_size - sub_s[node]
                        fits_cut = (
                            cut_size <= max_size_hole
                            and sub_r[node] <= max_read_hole
                            and sub_c[node] <= max_seq
                        )
                        fits_rem = (
                            rem_size <= max_size_hole
                            and part_reads - sub_r[node] <= max_read_hole
                            and len(part) - sub_c[node] <= max_seq
                        )
                        if fits_cut and fits_rem:
                            cut_score = (0, float(cut_extra))
                        elif fits_cut or fits_rem:
                            cut_score = (
                                1,
                                cut_extra / max(cut_size if fits_cut else rem_size, 1),
                            )
                        else:
                            cut_score = (
                                2,
                                float(abs(cut_size - rem_size) + 4 * cut_extra),
                            )
                        if cut_score < best_cut_score:
                            best_cut_score = cut_score
                            best_cut = node
                            best_cut_extra = cut_extra
                    if best_cut == -1:
                        ok = False
                        break
                    sub_part = preorder(best_cut, local_kids)
                    sub_set = set(sub_part)
                    detached_roots.add(best_cut)
                    extra_tokens += best_cut_extra
                    work.append([row for row in part if row not in sub_set])
                    work.append(sub_part)
                if ok:
                    for row in detached_roots:
                        held[row], parent[row] = 0, -1
                    for idx, part, part_size, part_reads in placements:
                        bin_parts[idx].append(part)
                        bin_stats[idx][0] += part_size
                        bin_stats[idx][1] += part_reads
                        bin_stats[idx][2] += len(part)
                    del bin_parts[bi]
                    del bin_stats[bi]
                    changed = True
                    break

        bins = self._adjust_bin_count(
            [
                [row for part in parts_in_bin for row in part]
                for parts_in_bin in bin_parts
            ]
        )
        for bin_indices in bins:
            # _adjust_bin_count moves the last rows of a bin, each to a bin of its own.
            earlier = set()
            for row in bin_indices:
                if parent[row] not in earlier:
                    held[row], parent[row] = 0, -1
                earlier.add(row)
            whole = reads(bin_indices)
            stored = size(bin_indices)
            if (
                any(held[r] > 0 for r in bin_indices)
                and whole - stored < min_saving * whole
                and whole <= cap
            ):
                for row in bin_indices:
                    held[row], parent[row] = 0, -1
        return bins, held, parent

    def _first_fit_decreasing(
        self,
        groups: List[List[int]],
        size: Callable[[List[int]], int],
        reads: Callable[[List[int]], int],
        max_reads: int,
    ) -> List[List[int]]:
        """Pack whole groups of rows into bins, first-fit decreasing by ``size``.

        A group keeps the order of its rows. A bin holds at most the capacity of
        stored tokens, ``max_reads`` tokens read and ``max_sequences_per_bin`` rows.
        """
        bins: List[List[int]] = []
        rooms: List[int] = []
        read_rooms: List[int] = []
        for group in sorted(groups, key=size, reverse=True):
            cost = size(group)
            for index, room in enumerate(rooms):
                if (
                    cost <= room
                    and reads(group) <= read_rooms[index]
                    and (
                        self.max_sequences_per_bin is None
                        or len(bins[index]) + len(group) <= self.max_sequences_per_bin
                    )
                ):
                    bins[index].extend(group)
                    rooms[index] -= cost
                    read_rooms[index] -= reads(group)
                    break
            else:
                bins.append(list(group))
                rooms.append(self.bin_capacity - cost)
                read_rooms.append(max_reads - reads(group))
        return bins

    def reset_metrics(self) -> None:
        """Reset collected metrics."""
        if self.metrics:
            self.metrics.reset()

    def compute_metrics(
        self, sequence_lengths: List[int], bins: List[List[int]]
    ) -> Dict[str, float]:
        """Calculate metrics for a packing solution without updating the metrics tracker.

        Args:
            sequence_lengths: List of sequence lengths
            bins: List of bins, where each bin is a list of indices

        Returns:
            Dictionary of packing metrics
        """
        if self.metrics:
            return self.metrics.calculate_stats_only(
                sequence_lengths, bins, self.bin_capacity
            )
        else:
            # Create a temporary metrics object if not collecting
            from nemo_rl.data.packing.metrics import PackingMetrics

            temp_metrics = PackingMetrics()
            return temp_metrics.calculate_stats_only(
                sequence_lengths, bins, self.bin_capacity
            )

    def get_aggregated_metrics(self) -> Dict[str, float]:
        """Get aggregated metrics across all packing operations.

        Returns:
            Dictionary of aggregated metrics, or empty dict if not collecting
        """
        if self.metrics:
            return self.metrics.get_aggregated_stats()
        else:
            return {}

    def print_metrics(self) -> None:
        """Print the current metrics in a formatted way."""
        if not self.metrics:
            print(
                "Metrics collection is not enabled. Initialize with collect_metrics=True."
            )
            return

        self.metrics.print_aggregated_stats()

    def _validate_sequence_lengths(self, sequence_lengths: List[int]) -> None:
        """Validate that all sequence lengths are within bin capacity.

        Args:
            sequence_lengths: A list of sequence lengths to validate.

        Raises:
            ValueError: If any sequence length exceeds bin capacity.
        """
        for length in sequence_lengths:
            if length > self.bin_capacity:
                raise ValueError(
                    f"Sequence length {length} exceeds bin capacity {self.bin_capacity}"
                )

    def _create_indexed_lengths(
        self, sequence_lengths: List[int], reverse: bool = False
    ) -> List[Tuple[int, int]]:
        """Create a list of (length, index) pairs from sequence lengths.

        Args:
            sequence_lengths: A list of sequence lengths.
            reverse: Whether to sort in descending order (True) or ascending order (False).

        Returns:
            A list of (length, index) pairs, optionally sorted.
        """
        indexed_lengths = [(length, i) for i, length in enumerate(sequence_lengths)]
        if reverse:
            indexed_lengths.sort(reverse=True)  # Sort in descending order
        return indexed_lengths

    def _estimate_bins_needed(self, sequence_lengths: List[int]) -> int:
        """Estimate the number of bins needed based on total length.

        Args:
            sequence_lengths: A list of sequence lengths.

        Returns:
            Estimated number of bins needed.
        """
        total_length = sum(sequence_lengths)
        return max(1, math.ceil(total_length / self.bin_capacity))


class GreedyKnapsackPacker(SequencePacker):
    """Fill each bin with the largest remaining sequence that fits.

    Time complexity is O(n log n) for sorting and binary searches.
    """

    def _pack_implementation(self, sequence_lengths: List[int]) -> List[List[int]]:
        """Pack sequences greedily while preserving their original indices."""
        self._validate_sequence_lengths(sequence_lengths)
        remaining = sorted(
            (length, -index, index) for index, length in enumerate(sequence_lengths)
        )
        bins: List[List[int]] = []
        while remaining:
            current: List[int] = []
            capacity = self.bin_capacity
            while (
                self.max_sequences_per_bin is None
                or len(current) < self.max_sequences_per_bin
            ):
                fit = bisect_right(remaining, (capacity, 1, len(sequence_lengths)))
                if fit == 0:
                    break
                length, _, index = remaining.pop(fit - 1)
                capacity -= length
                current.append(index)
            bins.append(current)
        return bins


class BalancedGreedyKnapsackPacker(SequencePacker):
    """Place descending sequences into the least-full available bin."""

    def __init__(
        self,
        bin_capacity: int,
        collect_metrics: bool = False,
        min_bin_count: Optional[int] = None,
        bin_count_multiple: Optional[int] = None,
        max_sequences_per_bin: Optional[int] = None,
        balanced_knapsack_delta: int = 0,
    ) -> None:
        super().__init__(
            bin_capacity,
            collect_metrics,
            min_bin_count,
            bin_count_multiple,
            max_sequences_per_bin,
        )
        if balanced_knapsack_delta < 0:
            raise ValueError("balanced_knapsack_delta must be nonnegative")
        self.balanced_knapsack_delta = balanced_knapsack_delta

    def _pack_implementation(self, sequence_lengths: List[int]) -> List[List[int]]:
        self._validate_sequence_lengths(sequence_lengths)
        if not sequence_lengths:
            return []
        count = math.ceil(sum(sequence_lengths) / self.bin_capacity)
        bins: List[List[int]] = [
            [] for _ in range(count + self.balanced_knapsack_delta)
        ]
        loads = [0] * len(bins)
        for index in sorted(
            range(len(sequence_lengths)),
            key=sequence_lengths.__getitem__,
            reverse=True,
        ):
            candidates = [
                i
                for i, load in enumerate(loads)
                if load + sequence_lengths[index] <= self.bin_capacity
                and (
                    self.max_sequences_per_bin is None
                    or len(bins[i]) < self.max_sequences_per_bin
                )
            ]
            if not candidates:
                bins.append([])
                loads.append(0)
                candidates = [len(bins) - 1]
            target = min(candidates, key=loads.__getitem__)
            bins[target].append(index)
            loads[target] += sequence_lengths[index]
        return [bin_indexes for bin_indexes in bins if bin_indexes]


class ConcatenativePacker(SequencePacker):
    """Concatenative packing algorithm.

    This algorithm simply concatenates sequences in order until reaching the bin capacity,
    then starts a new bin. It doesn't try to optimize the packing in any way.

    Time complexity: O(n) where n is the number of sequences.

    Example:
    ```python
    >>> examples = {
    ...     "sequence_lengths": [4, 1, 3, 2, 1, 3, 4, 5]
    ... }
    >>> # If packed with seq_length=5:
    ... {"bins": [ [0, 1], [2, 3], [4, 5], [6], [7] ]}
    >>> # If packed with seq_length=8:
    ... {"bins": [ [0, 1, 2], [3, 4, 5], [6], [7] ]}
    """

    def _pack_implementation(self, sequence_lengths: List[int]) -> List[List[int]]:
        """Pack sequences using the Concatenative algorithm.

        Args:
            sequence_lengths: A list of sequence lengths to pack.

        Returns:
            A list of bins, where each bin is a list of indices into the original
            sequence_lengths list.
        """
        # Validate sequence lengths
        self._validate_sequence_lengths(sequence_lengths)

        bins = []  # List of bins, each bin is a list of sequence indices
        current_bin = []  # Current bin being filled
        current_length = 0  # Current length of sequences in the bin

        for i, length in enumerate(sequence_lengths):
            # Check if adding this sequence would exceed bin capacity or sequence limit
            exceeds_capacity = current_length + length > self.bin_capacity
            exceeds_sequence_limit = (
                self.max_sequences_per_bin is not None
                and len(current_bin) >= self.max_sequences_per_bin
            )

            # If adding this sequence would exceed constraints, start a new bin
            if exceeds_capacity or exceeds_sequence_limit:
                if current_bin:  # Only add the bin if it's not empty
                    bins.append(current_bin)
                current_bin = [i]
                current_length = length
            else:
                # Add the sequence to the current bin
                current_bin.append(i)
                current_length += length

        # Add the last bin if it's not empty
        if current_bin:
            bins.append(current_bin)

        return bins


class FirstFitPacker(SequencePacker):
    """Base class for First-Fit algorithms.

    First-Fit algorithms place each sequence into the first bin where it fits.
    If no bin can fit the sequence, a new bin is created.

    This is an abstract base class that provides the common implementation for
    First-Fit variants. Subclasses must implement the _prepare_sequences method
    to determine the order in which sequences are processed.
    """

    def _prepare_sequences(self, sequence_lengths: List[int]) -> List[Tuple[int, int]]:
        """Prepare sequences for packing.

        This method determines the order in which sequences are processed.
        Subclasses must override this method.

        Args:
            sequence_lengths: A list of sequence lengths to pack.

        Returns:
            A list of (length, index) pairs.
        """
        raise NotImplementedError("Subclasses must implement _prepare_sequences")

    def _pack_implementation(self, sequence_lengths: List[int]) -> List[List[int]]:
        """Pack sequences using the First-Fit algorithm.

        Args:
            sequence_lengths: A list of sequence lengths to pack.

        Returns:
            A list of bins, where each bin is a list of indices into the original
            sequence_lengths list.
        """
        # Prepare sequences for packing (order determined by subclass)
        indexed_lengths = self._prepare_sequences(sequence_lengths)

        bins = []  # List of bins, each bin is a list of sequence indices
        bin_remaining = []  # Remaining capacity for each bin

        for length, idx in indexed_lengths:
            # If the sequence is larger than the bin capacity, it cannot be packed
            if length > self.bin_capacity:
                raise ValueError(
                    f"Sequence length {length} exceeds bin capacity {self.bin_capacity}"
                )

            # Try to find a bin where the sequence fits
            bin_found = False
            for i, remaining in enumerate(bin_remaining):
                has_sequence_room = (
                    self.max_sequences_per_bin is None
                    or len(bins[i]) < self.max_sequences_per_bin
                )
                if remaining >= length and has_sequence_room:
                    # Add the sequence to this bin
                    bins[i].append(idx)
                    bin_remaining[i] -= length
                    bin_found = True
                    break

            # If no suitable bin was found, create a new one
            if not bin_found:
                bins.append([idx])
                bin_remaining.append(self.bin_capacity - length)

        return bins


class FirstFitDecreasingPacker(FirstFitPacker):
    """First-Fit Decreasing (FFD) algorithm for sequence packing.

    This algorithm sorts sequences by length in descending order and then
    places each sequence into the first bin where it fits.

    Time complexity: O(n log n) for sorting + O(n * m) for packing,
    where n is the number of sequences and m is the number of bins.
    """

    def _prepare_sequences(self, sequence_lengths: List[int]) -> List[Tuple[int, int]]:
        """Prepare sequences for packing by sorting them in descending order.

        Args:
            sequence_lengths: A list of sequence lengths to pack.

        Returns:
            A list of (length, index) pairs sorted by length in descending order.
        """
        # Create a list of (length, index) pairs
        indexed_lengths = [(length, i) for i, length in enumerate(sequence_lengths)]

        # Sort by length in descending order
        indexed_lengths.sort(reverse=True)

        return indexed_lengths


class FirstFitShufflePacker(FirstFitPacker):
    """First-Fit Shuffle algorithm for sequence packing.

    This algorithm randomly shuffles the sequences and then places each
    sequence into the first bin where it fits.

    Time complexity: O(n * m) for packing, where n is the number of sequences
    and m is the number of bins.
    """

    def _prepare_sequences(self, sequence_lengths: List[int]) -> List[Tuple[int, int]]:
        """Prepare sequences for packing by randomly shuffling them.

        Args:
            sequence_lengths: A list of sequence lengths to pack.

        Returns:
            A list of (length, index) pairs in random order.
        """
        # Create a list of (length, index) pairs
        indexed_lengths = [(length, i) for i, length in enumerate(sequence_lengths)]

        # Shuffle the sequences
        random.shuffle(indexed_lengths)

        return indexed_lengths


class ModifiedFirstFitDecreasingPacker(SequencePacker):
    """Modified First-Fit Decreasing (MFFD) algorithm for sequence packing.

    This algorithm implements the Johnson & Garey (1985) Modified First-Fit-Decreasing
    heuristic. It classifies items into four categories (large, medium, small, tiny)
    and uses a sophisticated 5-phase packing strategy to achieve better bin utilization
    than standard First-Fit Decreasing.

    The algorithm phases:
    1. Classify items by size relative to bin capacity
    2. Create one bin per large item
    3. Add medium items to large bins (forward pass)
    4. Add pairs of small items to bins with medium items (backward pass)
    5. Greedily fit remaining items
    6. Apply FFD to any leftovers

    Time complexity: O(n log n) for sorting + O(n * m) for packing,
    where n is the number of sequences and m is the number of bins.
    """

    def _classify_items(
        self, items: List[Tuple[int, int]]
    ) -> Tuple[
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
        List[Tuple[int, int]],
    ]:
        """Split items into large / medium / small / tiny classes.

        Follows the classification used by Johnson & Garey:
            large   : (C/2, C]
            medium  : (C/3, C/2]
            small   : (C/6, C/3]
            tiny    : (0  , C/6]

        Args:
            items: List of (index, size) tuples

        Returns:
            Tuple of four lists (large, medium, small, tiny) without additional sorting.
        """
        large, medium, small, tiny = [], [], [], []
        for idx, size in items:
            if size > self.bin_capacity / 2:
                large.append((idx, size))
            elif size > self.bin_capacity / 3:
                medium.append((idx, size))
            elif size > self.bin_capacity / 6:
                small.append((idx, size))
            else:
                tiny.append((idx, size))
        return large, medium, small, tiny

    def _pack_implementation(self, sequence_lengths: List[int]) -> List[List[int]]:
        """Pack sequences using the Modified First-Fit Decreasing algorithm.

        Args:
            sequence_lengths: A list of sequence lengths to pack.

        Returns:
            A list of bins, where each bin is a list of indices into the original
            sequence_lengths list.
        """
        # Validate inputs
        if self.bin_capacity <= 0:
            raise ValueError("bin_capacity must be positive")
        if any(l <= 0 for l in sequence_lengths):
            raise ValueError("sequence lengths must be positive")

        # Validate sequence lengths don't exceed capacity
        self._validate_sequence_lengths(sequence_lengths)

        # MFFD's phases assume token capacity is the only bin constraint.
        # When an item-count cap is requested, use the cap-aware FFD path.
        if self.max_sequences_per_bin is not None:
            return FirstFitDecreasingPacker(
                bin_capacity=self.bin_capacity,
                max_sequences_per_bin=self.max_sequences_per_bin,
            )._pack_implementation(sequence_lengths)

        items: List[Tuple[int, int]] = [(i, l) for i, l in enumerate(sequence_lengths)]

        # Phase-0: classify
        large, medium, small, tiny = self._classify_items(items)

        # Sort according to the rules of MFFD
        large.sort(key=lambda x: x[1], reverse=True)  # descending size
        medium.sort(key=lambda x: x[1], reverse=True)
        small.sort(key=lambda x: x[1])  # ascending size
        tiny.sort(key=lambda x: x[1])

        # Phase-1: start one bin per large item
        bins: List[List[Tuple[int, int]]] = [[item] for item in large]

        # Phase-2: try to add one medium item to each large bin (forward pass)
        for b in bins:
            remaining = self.bin_capacity - sum(size for _, size in b)
            for i, (idx, size) in enumerate(medium):
                if size <= remaining:
                    b.append(medium.pop(i))
                    break

        # Phase-3: backward pass – fill with two small items where possible
        for b in reversed(bins):
            has_medium = any(
                self.bin_capacity / 3 < size <= self.bin_capacity / 2 for _, size in b
            )
            if has_medium or len(small) < 2:
                continue
            remaining = self.bin_capacity - sum(size for _, size in b)
            if small[0][1] + small[1][1] > remaining:
                continue
            first_small = small.pop(0)
            # pick the *largest* small that fits with first_small (so iterate from end)
            second_idx = None
            for j in range(len(small) - 1, -1, -1):
                if small[j][1] <= remaining - first_small[1]:
                    second_idx = j
                    break
            if second_idx is not None:
                second_small = small.pop(second_idx)
                b.extend([first_small, second_small])

        # Phase-4: forward greedy fit of remaining items
        remaining_items = sorted(
            medium + small + tiny, key=lambda x: x[1], reverse=True
        )
        for b in bins:
            while remaining_items:
                rem = self.bin_capacity - sum(size for _, size in b)
                # if even the smallest remaining doesn't fit we break
                if rem < remaining_items[-1][1]:
                    break

                # pick the first (largest) that fits
                chosen_idx = None
                for i, (_, size) in enumerate(remaining_items):
                    if size <= rem:
                        chosen_idx = i
                        break
                if chosen_idx is None:
                    break
                b.append(remaining_items.pop(chosen_idx))

        # Phase-5: FFD on leftovers
        leftovers = remaining_items  # renamed for clarity

        # Original O(n * m) implementation
        """
        ffd_bins: List[List[Tuple[int, int]]] = []
        for idx, size in sorted(leftovers, key=lambda x: x[1], reverse=True):
            placed = False
            for bin_ffd in ffd_bins:
                if size <= self.bin_capacity - sum(s for _, s in bin_ffd):
                    bin_ffd.append((idx, size))
                    placed = True
                    break
            if not placed:
                ffd_bins.append([(idx, size)])
        """

        # New O(n * logn) implementation
        ffd_bins: List[List[Tuple[int, int]]] = [[]]
        ffd_bin_sizes: List[int] = [0]
        for idx, size in sorted(leftovers, key=lambda x: x[1], reverse=True):
            # We only need to check the first bin since we guarantee the order of ffd_bin_sizes to be sorted from smallest to largest.
            if size <= (self.bin_capacity - ffd_bin_sizes[0]):
                new_bin = ffd_bins.pop(0)
                new_bin_size = ffd_bin_sizes.pop(0)
            else:
                new_bin = []
                new_bin_size = 0

            new_bin.append((idx, size))
            new_bin_size += size

            new_idx = bisect(ffd_bin_sizes, new_bin_size)
            ffd_bins.insert(new_idx, new_bin)
            ffd_bin_sizes.insert(new_idx, new_bin_size)

        bins.extend(ffd_bins)

        # Convert to list of index lists (discard sizes)
        return [[idx for idx, _ in b] for b in bins if b]


def get_packer(
    algorithm: Union[PackingAlgorithm, str],
    bin_capacity: int,
    collect_metrics: bool = False,
    min_bin_count: Optional[int] = None,
    bin_count_multiple: Optional[int] = None,
    max_sequences_per_bin: Optional[int] = None,
    balanced_knapsack_delta: Optional[int] = None,
) -> SequencePacker:
    """Factory function to get a sequence packer based on the algorithm.

    Args:
        algorithm: The packing algorithm to use. Can be either a PackingAlgorithm enum value
                  or a string (case-insensitive) matching one of the enum names.
        bin_capacity: The maximum capacity of each bin.
        collect_metrics: Whether to collect metrics across multiple packing operations.
        min_bin_count: Minimum number of bins to create, even if fewer would suffice.
                      If None, no minimum is enforced.
        bin_count_multiple: The total number of bins must be a multiple of this value.
                           If None, no multiple constraint is enforced.
        max_sequences_per_bin: Optional cap on atomic items per bin.
        balanced_knapsack_delta: Extra initial bins for balanced_greedy_knapsack.
            None uses zero. Only applies to balanced_greedy_knapsack.

    Returns:
        A SequencePacker instance for the specified algorithm.

    Raises:
        ValueError: If the algorithm is not recognized.
    """
    packers: Dict[PackingAlgorithm, Type[SequencePacker]] = {
        PackingAlgorithm.CONCATENATIVE: ConcatenativePacker,
        PackingAlgorithm.FIRST_FIT_DECREASING: FirstFitDecreasingPacker,
        PackingAlgorithm.FIRST_FIT_SHUFFLE: FirstFitShufflePacker,
        PackingAlgorithm.MODIFIED_FIRST_FIT_DECREASING: ModifiedFirstFitDecreasingPacker,
        PackingAlgorithm.GREEDY_KNAPSACK: GreedyKnapsackPacker,
        PackingAlgorithm.BALANCED_GREEDY_KNAPSACK: BalancedGreedyKnapsackPacker,
    }

    # Convert string to enum if needed
    if isinstance(algorithm, str):
        try:
            algorithm = PackingAlgorithm[algorithm.upper()]
        except KeyError:
            available_algorithms = ", ".join([alg.name for alg in PackingAlgorithm])
            raise ValueError(
                f"Unknown packing algorithm: {algorithm}. "
                f"Available algorithms: {available_algorithms}"
            )

    if algorithm not in packers:
        available_algorithms = ", ".join([alg.name for alg in PackingAlgorithm])
        raise ValueError(
            f"Unknown packing algorithm: {algorithm}. "
            f"Available algorithms: {available_algorithms}"
        )

    kwargs: dict[str, Any] = {
        "collect_metrics": collect_metrics,
        "min_bin_count": min_bin_count,
        "bin_count_multiple": bin_count_multiple,
        "max_sequences_per_bin": max_sequences_per_bin,
    }
    if algorithm == PackingAlgorithm.BALANCED_GREEDY_KNAPSACK:
        kwargs["balanced_knapsack_delta"] = balanced_knapsack_delta or 0

    return packers[algorithm](
        bin_capacity,
        **kwargs,
    )


def _common_blocks(a: List[int], b: List[int]) -> int:
    """Leading digests that two rows have in common."""
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count
