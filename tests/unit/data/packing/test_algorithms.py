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

"""Tests for sequence packing algorithms."""

import math
import random
from typing import Dict, List

import pytest

from nemo_rl.data.packing.algorithms import (
    BalancedGreedyKnapsackPacker,
    ConcatenativePacker,
    FirstFitShufflePacker,
    ModifiedFirstFitDecreasingPacker,
    PackingAlgorithm,
    SequencePacker,
    assign_bins_balanced_lpt,
    compute_bin_work_cost,
    get_packer,
)
from nemo_rl.data.packing.metrics import PackingMetrics, calculate_shard_balance_stats

ALL_ALGORITHMS = list(PackingAlgorithm)
DETERMINISTIC_ALGORITHMS = [
    algorithm
    for algorithm in ALL_ALGORITHMS
    if algorithm is not PackingAlgorithm.FIRST_FIT_SHUFFLE
]


def validate_solution(
    sequence_lengths: List[int], bins: List[List[int]], bin_capacity: int
) -> bool:
    """Validate that a packing solution is valid.

    Args:
        sequence_lengths: The original list of sequence lengths.
        bins: The packing solution, where each bin is a list of indices into sequence_lengths.
        bin_capacity: The maximum capacity of each bin.

    Returns:
        True if the packing is valid, False otherwise.
    """
    # Check that all sequences are packed
    all_indices = set()
    for bin_indices in bins:
        all_indices.update(bin_indices)

    if len(all_indices) != len(sequence_lengths):
        return False

    # Check that each bin doesn't exceed capacity
    for bin_indices in bins:
        bin_load = sum(sequence_lengths[idx] for idx in bin_indices)
        if bin_load > bin_capacity:
            return False

    return True


class TestSequencePacker:
    """Test suite for sequence packing algorithms."""

    @pytest.fixture
    def bin_capacity(self) -> int:
        """Fixture for bin capacity."""
        return 100

    @pytest.fixture
    def small_sequence_lengths(self) -> List[int]:
        """Fixture for a small list of sequence lengths."""
        return [10, 20, 30, 40, 50, 60, 70, 80, 90]

    @pytest.fixture
    def medium_sequence_lengths(self) -> List[int]:
        """Fixture for a medium-sized list of sequence lengths."""
        return [25, 35, 45, 55, 65, 75, 85, 95, 15, 25, 35, 45, 55, 65, 75, 85, 95]

    @pytest.fixture
    def large_sequence_lengths(self) -> List[int]:
        """Fixture for a large list of sequence lengths."""
        # Set a seed for reproducibility
        random.seed(42)
        return [random.randint(10, 90) for _ in range(100)]

    @pytest.fixture
    def edge_cases(self) -> Dict[str, List[int]]:
        """Fixture for edge cases."""
        return {
            "empty": [],
            "single_item": [50],
            "all_same_size": [30, 30, 30, 30, 30],
            "max_size": [100, 100, 100],
            "mixed_sizes": [10, 50, 100, 20, 80, 30, 70, 40, 60, 90],
        }

    @pytest.fixture
    def algorithms(self) -> List[PackingAlgorithm]:
        """Fixture for packing algorithms."""
        return ALL_ALGORITHMS

    def test_get_packer(self, bin_capacity: int, algorithms: List[PackingAlgorithm]):
        """Test the get_packer factory function."""
        # Test that each algorithm name returns the correct packer
        for algorithm in algorithms:
            packer = get_packer(algorithm, bin_capacity)
            assert isinstance(packer, SequencePacker)

        # Test with an invalid algorithm value
        with pytest.raises(ValueError):
            # Create a non-existent enum value by using an arbitrary object
            invalid_algorithm = object()
            get_packer(invalid_algorithm, bin_capacity)  # type: ignore

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    def test_small_sequences(
        self,
        bin_capacity: int,
        small_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test packing small sequences with all algorithms."""
        packer = get_packer(algorithm, bin_capacity)
        bins = packer.pack(small_sequence_lengths)

        # Validate the packing
        assert validate_solution(small_sequence_lengths, bins, bin_capacity)

        # Print the number of bins used (for information)
        print(f"{algorithm.name} used {len(bins)} bins for small sequences")

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    def test_medium_sequences(
        self,
        bin_capacity: int,
        medium_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test packing medium-sized sequences with all algorithms."""
        packer = get_packer(algorithm, bin_capacity)
        bins = packer.pack(medium_sequence_lengths)

        # Validate the packing
        assert validate_solution(medium_sequence_lengths, bins, bin_capacity)

        # Print the number of bins used (for information)
        print(f"{algorithm.name} used {len(bins)} bins for medium sequences")

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    def test_large_sequences(
        self,
        bin_capacity: int,
        large_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test packing large sequences with all algorithms."""
        packer = get_packer(algorithm, bin_capacity)
        bins = packer.pack(large_sequence_lengths)

        # Validate the packing
        assert validate_solution(large_sequence_lengths, bins, bin_capacity)

        # Print the number of bins used (for information)
        print(f"{algorithm.name} used {len(bins)} bins for large sequences")

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    @pytest.mark.parametrize(
        "case_name, sequence_lengths",
        [
            ("single_item", [50]),
            ("all_same_size", [30, 30, 30, 30, 30]),
            ("max_size", [100, 100, 100]),
            ("mixed_sizes", [10, 50, 100, 20, 80, 30, 70, 40, 60, 90]),
        ],
    )
    def test_edge_cases(
        self,
        bin_capacity: int,
        algorithm: PackingAlgorithm,
        case_name: str,
        sequence_lengths: List[int],
    ):
        """Test edge cases with all algorithms."""
        packer = get_packer(algorithm, bin_capacity)
        bins = packer.pack(sequence_lengths)

        # Validate the packing
        assert validate_solution(sequence_lengths, bins, bin_capacity)

        # For single item, check that only one bin is created
        if case_name == "single_item":
            assert len(bins) == 1

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    def test_empty_list(self, bin_capacity: int, algorithm: PackingAlgorithm):
        """Test empty list with algorithms that can handle it."""
        packer = get_packer(algorithm, bin_capacity)
        bins = packer.pack([])

        # For empty list, check that no bins are created
        assert len(bins) == 0

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    def test_error_cases(self, bin_capacity: int, algorithm: PackingAlgorithm):
        """Test error cases with all algorithms."""
        # Test with a sequence length that exceeds bin capacity
        sequence_lengths = [50, 150, 70]  # 150 > bin_capacity (100)

        packer = get_packer(algorithm, bin_capacity)
        with pytest.raises(ValueError):
            packer.pack(sequence_lengths)

    @pytest.mark.parametrize("algorithm", DETERMINISTIC_ALGORITHMS)
    def test_deterministic(
        self,
        bin_capacity: int,
        medium_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test that deterministic algorithms produce the same result on multiple runs."""
        packer = get_packer(algorithm, bin_capacity)

        # Run the algorithm twice and check that the results are the same
        bins1 = packer.pack(medium_sequence_lengths)
        bins2 = packer.pack(medium_sequence_lengths)

        # Convert to a format that can be compared (sort each bin and then sort the bins)
        sorted_bins1 = sorted([sorted(bin_indices) for bin_indices in bins1])
        sorted_bins2 = sorted([sorted(bin_indices) for bin_indices in bins2])

        assert sorted_bins1 == sorted_bins2

    @pytest.mark.parametrize(
        "algorithm",
        [
            PackingAlgorithm.FIRST_FIT_SHUFFLE,
        ],
    )
    def test_randomized(
        self,
        bin_capacity: int,
        medium_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test that randomized algorithms can produce different results on multiple runs."""
        # Note: This test might occasionally fail due to randomness

        # Set different seeds to ensure different random behavior
        random.seed(42)
        packer1 = get_packer(algorithm, bin_capacity)
        bins1 = packer1.pack(medium_sequence_lengths)

        random.seed(43)
        packer2 = get_packer(algorithm, bin_capacity)
        bins2 = packer2.pack(medium_sequence_lengths)

        # Convert to a format that can be compared
        sorted_bins1 = sorted([sorted(bin_indices) for bin_indices in bins1])
        sorted_bins2 = sorted([sorted(bin_indices) for bin_indices in bins2])

        # Check if the results are different
        # This is a weak test, as randomness might still produce the same result
        if sorted_bins1 == sorted_bins2:
            print(
                f"Warning: {algorithm.name} produced the same result with different seeds"
            )

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    def test_min_bin_count(
        self,
        bin_capacity: int,
        small_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test minimum bin count functionality."""
        # First get the natural packing
        packer_natural = get_packer(algorithm, bin_capacity)
        bins_natural = packer_natural.pack(small_sequence_lengths)
        natural_bin_count = len(bins_natural)

        # Test with min_bin_count equal to natural count (should be unchanged)
        packer_equal = get_packer(
            algorithm, bin_capacity, min_bin_count=natural_bin_count
        )
        bins_equal = packer_equal.pack(small_sequence_lengths)
        assert len(bins_equal) == natural_bin_count
        assert validate_solution(small_sequence_lengths, bins_equal, bin_capacity)

        # Test with min_bin_count greater than natural count
        min_bins = natural_bin_count + 2
        if min_bins <= len(small_sequence_lengths):  # Ensure we have enough sequences
            packer_more = get_packer(algorithm, bin_capacity, min_bin_count=min_bins)
            bins_more = packer_more.pack(small_sequence_lengths)
            assert len(bins_more) == min_bins
            assert validate_solution(small_sequence_lengths, bins_more, bin_capacity)

            # Verify no empty bins
            for bin_contents in bins_more:
                assert len(bin_contents) > 0, "Found empty bin"

    @pytest.mark.parametrize("algorithm", ALL_ALGORITHMS)
    def test_bin_count_multiple(
        self,
        bin_capacity: int,
        medium_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test bin count multiple functionality."""
        # Get natural packing
        packer_natural = get_packer(algorithm, bin_capacity)
        bins_natural = packer_natural.pack(medium_sequence_lengths)
        natural_bin_count = len(bins_natural)

        # Test with multiple that doesn't change the count
        if natural_bin_count % 2 == 0:
            multiple = 2
        else:
            multiple = natural_bin_count

        packer_multiple = get_packer(
            algorithm, bin_capacity, bin_count_multiple=multiple
        )
        bins_multiple = packer_multiple.pack(medium_sequence_lengths)
        assert len(bins_multiple) % multiple == 0
        assert validate_solution(medium_sequence_lengths, bins_multiple, bin_capacity)

        # Test with multiple that forces more bins
        multiple = 4
        expected_bins = ((natural_bin_count - 1) // multiple + 1) * multiple
        if expected_bins <= len(
            medium_sequence_lengths
        ):  # Ensure we have enough sequences
            packer_force = get_packer(
                algorithm, bin_capacity, bin_count_multiple=multiple
            )
            bins_force = packer_force.pack(medium_sequence_lengths)
            assert len(bins_force) == expected_bins
            assert len(bins_force) % multiple == 0
            assert validate_solution(medium_sequence_lengths, bins_force, bin_capacity)

            # Verify no empty bins
            for bin_contents in bins_force:
                assert len(bin_contents) > 0, "Found empty bin"

    @pytest.mark.parametrize("algorithm", DETERMINISTIC_ALGORITHMS)
    def test_combined_constraints(
        self,
        bin_capacity: int,
        small_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test combined min_bin_count and bin_count_multiple constraints."""
        # Get natural packing
        packer_natural = get_packer(algorithm, bin_capacity)
        bins_natural = packer_natural.pack(small_sequence_lengths)
        natural_bin_count = len(bins_natural)

        min_bins = natural_bin_count + 1
        multiple = 3
        expected_bins = ((min_bins - 1) // multiple + 1) * multiple

        if expected_bins <= len(
            small_sequence_lengths
        ):  # Ensure we have enough sequences
            packer_combined = get_packer(
                algorithm,
                bin_capacity,
                min_bin_count=min_bins,
                bin_count_multiple=multiple,
            )
            bins_combined = packer_combined.pack(small_sequence_lengths)

            assert len(bins_combined) == expected_bins
            assert len(bins_combined) >= min_bins
            assert len(bins_combined) % multiple == 0
            assert validate_solution(
                small_sequence_lengths, bins_combined, bin_capacity
            )

            # Verify no empty bins
            for bin_contents in bins_combined:
                assert len(bin_contents) > 0, "Found empty bin"

    def test_constraint_error_cases(self, bin_capacity: int):
        """Test error cases for bin count constraints."""
        # Test invalid min_bin_count
        with pytest.raises(ValueError):
            get_packer(PackingAlgorithm.CONCATENATIVE, bin_capacity, min_bin_count=-1)

        # Test invalid bin_count_multiple
        with pytest.raises(ValueError):
            get_packer(
                PackingAlgorithm.CONCATENATIVE, bin_capacity, bin_count_multiple=0
            )

        with pytest.raises(ValueError):
            get_packer(
                PackingAlgorithm.CONCATENATIVE, bin_capacity, bin_count_multiple=-5
            )

    def test_insufficient_sequences_for_constraints(self, bin_capacity: int):
        """Test error when there aren't enough sequences to meet constraints."""
        sequence_lengths = [50, 50]  # Only 2 sequences

        # Test min_bin_count constraint with insufficient sequences
        packer = get_packer(
            PackingAlgorithm.CONCATENATIVE, bin_capacity, min_bin_count=3
        )
        with pytest.raises(
            ValueError, match="Cannot create 3 bins with only 2 sequences"
        ):
            packer.pack(sequence_lengths)

        # Test bin_count_multiple constraint with insufficient sequences
        packer = get_packer(
            PackingAlgorithm.CONCATENATIVE, bin_capacity, bin_count_multiple=4
        )
        with pytest.raises(
            ValueError, match="Cannot create 4 bins with only 2 sequences"
        ):
            packer.pack(sequence_lengths)

    @pytest.mark.parametrize("algorithm", DETERMINISTIC_ALGORITHMS)
    def test_packing_preservation(
        self,
        bin_capacity: int,
        medium_sequence_lengths: List[int],
        algorithm: PackingAlgorithm,
    ):
        """Test that original packing efficiency is preserved when constraints are applied."""
        # Get natural packing and calculate utilization
        packer_natural = get_packer(algorithm, bin_capacity)
        bins_natural = packer_natural.pack(medium_sequence_lengths)

        def calculate_utilization(bins, sequence_lengths, bin_capacity):
            total_load = sum(sequence_lengths)
            total_capacity = len(bins) * bin_capacity
            return total_load / total_capacity if total_capacity > 0 else 0

        natural_utilization = calculate_utilization(
            bins_natural, medium_sequence_lengths, bin_capacity
        )

        # Force more bins and check that utilization doesn't degrade too much
        min_bins = len(bins_natural) + 1
        if min_bins <= len(medium_sequence_lengths):
            packer_constrained = get_packer(
                algorithm, bin_capacity, min_bin_count=min_bins
            )
            bins_constrained = packer_constrained.pack(medium_sequence_lengths)
            constrained_utilization = calculate_utilization(
                bins_constrained, medium_sequence_lengths, bin_capacity
            )

            # The utilization should decrease, but not dramatically
            # (since we're adding one bin, it should be roughly proportional)
            expected_utilization = (
                natural_utilization * len(bins_natural) / len(bins_constrained)
            )

            # Allow some tolerance due to redistribution effects
            assert constrained_utilization >= expected_utilization * 0.9, (
                f"Utilization degraded too much: {constrained_utilization} vs expected {expected_utilization}"
            )

    def test_factory_function_with_constraints(self, bin_capacity: int):
        """Test that the factory function properly passes constraint parameters."""
        # Test all parameter combinations
        packer1 = get_packer(
            PackingAlgorithm.CONCATENATIVE, bin_capacity, min_bin_count=5
        )
        assert packer1.min_bin_count == 5
        assert packer1.bin_count_multiple is None

        packer2 = get_packer(
            PackingAlgorithm.CONCATENATIVE, bin_capacity, bin_count_multiple=4
        )
        assert packer2.min_bin_count is None
        assert packer2.bin_count_multiple == 4

        packer3 = get_packer(
            PackingAlgorithm.CONCATENATIVE,
            bin_capacity,
            min_bin_count=3,
            bin_count_multiple=2,
        )
        assert packer3.min_bin_count == 3
        assert packer3.bin_count_multiple == 2

    def test_no_constraints_unchanged_behavior(
        self, bin_capacity: int, small_sequence_lengths: List[int]
    ):
        """Test that behavior is unchanged when no constraints are specified."""
        # Create packers with and without explicit None constraints
        packer1 = get_packer(PackingAlgorithm.CONCATENATIVE, bin_capacity)
        packer2 = get_packer(
            PackingAlgorithm.CONCATENATIVE,
            bin_capacity,
            min_bin_count=None,
            bin_count_multiple=None,
        )

        bins1 = packer1.pack(small_sequence_lengths)
        bins2 = packer2.pack(small_sequence_lengths)

        # Results should be identical
        assert bins1 == bins2

    def test_adjust_bin_count_backward_compatible_one_arg(self):
        """Calling _adjust_bin_count(bins) without sequence_lengths still works."""
        packer = get_packer(
            PackingAlgorithm.FIRST_FIT_DECREASING,
            bin_capacity=100,
            min_bin_count=4,
        )
        bins = [[0, 1, 2], [3, 4]]
        adjusted = packer._adjust_bin_count(bins)
        assert len(adjusted) == 4
        assert all(len(b) > 0 for b in adjusted)
        assert sorted(i for b in adjusted for i in b) == [0, 1, 2, 3, 4]

    @pytest.mark.parametrize(
        "algorithm",
        [
            PackingAlgorithm.MODIFIED_FIRST_FIT_DECREASING,
            PackingAlgorithm.FIRST_FIT_DECREASING,
            PackingAlgorithm.GREEDY_KNAPSACK,
            PackingAlgorithm.BALANCED_GREEDY_KNAPSACK,
        ],
    )
    def test_adjust_bin_count_eliminates_stub_bins(self, algorithm: PackingAlgorithm):
        """Load-aware bin adjustment eliminates single-short-sequence stub bins."""
        rng = random.Random(1)
        cot_lengths = [
            (
                (
                    rng.randint(6144, 8192)
                    if rng.random() < 0.12
                    else (
                        rng.randint(2048, 6143)
                        if rng.random() < 0.30
                        else rng.randint(256, 1024)
                    )
                )
                // 16
            )
            * 16
            for _ in range(128)
        ]
        cap = 8192
        dp_size = 8
        packer = get_packer(
            algorithm,
            bin_capacity=cap,
            min_bin_count=dp_size,
            bin_count_multiple=dp_size,
        )
        bins = packer.pack(cot_lengths)
        assert len(bins) % dp_size == 0
        assert validate_solution(cot_lengths, bins, cap)
        assert all(len(b) > 0 for b in bins)

        loads = [sum(cot_lengths[i] for i in b) for b in bins]
        stub_bins = [ld for b, ld in zip(bins, loads) if len(b) == 1 and ld < cap // 4]
        assert stub_bins == []
        stats = PackingMetrics().calculate_stats_only(cot_lengths, bins, cap)
        assert stats["bin_balance"] > 0.85

    def test_adjust_bin_count_respects_max_sequences_per_bin_and_fallback(self):
        """LPT rebalancing enforces max_sequences_per_bin and falls back cleanly."""
        seq_lengths = [60, 60, 40, 40, 30, 30, 20, 20]
        packer = get_packer(
            PackingAlgorithm.FIRST_FIT_DECREASING,
            bin_capacity=100,
            min_bin_count=5,
            max_sequences_per_bin=2,
        )
        bins = packer.pack(seq_lengths)
        assert len(bins) == 5
        assert validate_solution(seq_lengths, bins, 100)
        assert all(1 <= len(b) <= 2 for b in bins)

        # Verify explicit fallback when LPT cannot satisfy max_sequences_per_bin.
        infeasible = get_packer(
            PackingAlgorithm.FIRST_FIT_DECREASING,
            bin_capacity=100,
            min_bin_count=4,
            max_sequences_per_bin=1,
        )
        assert (
            infeasible._rebalance_to_target_bins([[0, 1], [2, 3], [4]], 4, [10] * 5)
            is None
        )
        fallback_bins = infeasible._adjust_bin_count([[0, 1], [2, 3], [4]], [10] * 5)
        assert len(fallback_bins) == 4
        assert sorted(i for b in fallback_bins for i in b) == [0, 1, 2, 3, 4]

    def test_concatenative_adjust_bin_count_preserves_order_and_balances_splits(self):
        """ConcatenativePacker splits heaviest bins internally while preserving order."""
        seq_lengths = [50, 45, 5, 40, 35, 25, 48, 42, 10]
        packer = ConcatenativePacker(
            bin_capacity=100,
            min_bin_count=6,
            max_sequences_per_bin=3,
        )
        bins = packer.pack(seq_lengths)
        assert len(bins) == 6
        assert validate_solution(seq_lengths, bins, 100)
        assert [idx for b in bins for idx in b] == list(range(len(seq_lengths)))
        assert all(1 <= len(b) <= 3 for b in bins)
        loads = [sum(seq_lengths[i] for i in b) for b in bins]
        # Balanced interior splits avoid tiny tail-pop stubs (5 or 10).
        assert min(loads) >= 40

    def test_balanced_greedy_knapsack_opens_target_bin_count(self):
        """BalancedGreedyKnapsackPacker opens target bins upfront for balanced loads."""
        seq_lengths = [7000, 6500, 6000, 5000, 3000, 2500, 2000, 1500, 1000, 500]
        packer = BalancedGreedyKnapsackPacker(
            bin_capacity=8192,
            min_bin_count=8,
            bin_count_multiple=8,
        )
        bins = packer.pack(seq_lengths)
        assert len(bins) == 8
        assert validate_solution(seq_lengths, bins, 8192)
        loads = [sum(seq_lengths[i] for i in b) for b in bins]
        assert min(loads) >= 2000

        with pytest.raises(
            ValueError, match="Cannot create 4 bins with only 2 sequences"
        ):
            BalancedGreedyKnapsackPacker(
                bin_capacity=100,
                bin_count_multiple=4,
            ).pack([50, 50])

    def test_balanced_greedy_knapsack_delta_with_bin_count_constraints(self):
        """balanced_knapsack_delta is applied before bin_count_multiple rounding."""
        # Regression: n=5, cap=100, mult=4, delta=1 must round up to 4 (not 5 -> 8).
        bins_small = BalancedGreedyKnapsackPacker(
            bin_capacity=100,
            min_bin_count=4,
            bin_count_multiple=4,
            balanced_knapsack_delta=1,
        ).pack([10] * 5)
        assert len(bins_small) == 4
        assert validate_solution([10] * 5, bins_small, 100)

        # Regression: n=12, cap=100, mult=8, delta=1 must stay at 8 bins (not 16).
        bins_med = BalancedGreedyKnapsackPacker(
            bin_capacity=100,
            min_bin_count=8,
            bin_count_multiple=8,
            balanced_knapsack_delta=1,
        ).pack([10] * 12)
        assert len(bins_med) == 8
        assert validate_solution([10] * 12, bins_med, 100)

        # Standalone delta behavior without multiple constraints is preserved.
        assert BalancedGreedyKnapsackPacker(
            bin_capacity=8,
            balanced_knapsack_delta=1,
        ).pack([4, 4, 4, 4]) == [[0, 3], [1], [2]]

    def test_first_fit_shuffle_preserves_seed_randomness_under_bin_count_multiple(self):
        """FirstFitShufflePacker preserves randomized grouping when expanding bins."""
        seq_lengths = [
            60,
            55,
            50,
            45,
            40,
            35,
            30,
            25,
            20,
            20,
            18,
            16,
            14,
            12,
            10,
            10,
        ]
        packer = FirstFitShufflePacker(bin_capacity=100, bin_count_multiple=8)

        random.seed(42)
        bins_seed_a = packer.pack(seq_lengths)
        random.seed(999)
        bins_seed_b = packer.pack(seq_lengths)

        assert len(bins_seed_a) == 8
        assert len(bins_seed_b) == 8
        assert validate_solution(seq_lengths, bins_seed_a, 100)
        assert validate_solution(seq_lengths, bins_seed_b, 100)
        assert bins_seed_a != bins_seed_b

    def test_mffd_phase5_heap_leftovers_correctness(self):
        """MFFD Phase 5 min-heap packs all-leftover inputs deterministically and validly."""
        rng = random.Random(99)
        leftover_lengths = [rng.randint(128, 2500) for _ in range(400)]
        packer = ModifiedFirstFitDecreasingPacker(bin_capacity=8192)
        bins1 = packer.pack(leftover_lengths)
        bins2 = packer.pack(leftover_lengths)
        assert bins1 == bins2
        assert validate_solution(leftover_lengths, bins1, 8192)
        assert all(len(b) > 0 for b in bins1)


class TestBalancedShardAssignment:
    """Tests for quadratic-aware bin cost, balanced LPT sharding, and shard metrics."""

    def test_compute_bin_work_cost_and_validation(self):
        """Hybrid cost captures quadratic attention disparity at equal token load."""
        seq_lengths = [8192] + [512] * 16
        long_bin_cost = compute_bin_work_cost([0], seq_lengths, bin_capacity=8192)
        short_bin_cost = compute_bin_work_cost(
            list(range(1, 17)), seq_lengths, bin_capacity=8192
        )
        assert long_bin_cost == pytest.approx(16384.0)
        assert short_bin_cost == pytest.approx(8704.0)
        assert compute_bin_work_cost([], seq_lengths, bin_capacity=8192) == 0.0

        for bad_cap in (0, -100, True, False):
            with pytest.raises(ValueError, match="bin_capacity"):
                compute_bin_work_cost([0], seq_lengths, bin_capacity=bad_cap)  # type: ignore[arg-type]

        for bad_idx in (-1, len(seq_lengths), True, False):
            with pytest.raises(ValueError, match="out of range"):
                compute_bin_work_cost([bad_idx], seq_lengths, bin_capacity=8192)  # type: ignore[list-item]

        with pytest.raises(ValueError, match="Duplicate"):
            compute_bin_work_cost([0, 0], seq_lengths, bin_capacity=8192)

        for bad_len in (-10, True):
            with pytest.raises(ValueError, match="non-negative"):
                compute_bin_work_cost([0], [bad_len], bin_capacity=8192)  # type: ignore[list-item]

    def test_assign_bins_balanced_lpt_balances_quadratic_cost_with_exact_cardinality(
        self,
    ):
        """Cardinality-constrained LPT eliminates round-robin quadratic attention skew."""
        # 4 equal-token (8192) bins: bins 0 and 2 are single 8192-token sequences,
        # bins 1 and 3 are sixteen 512-token sequences. Round-robin puts both heavy
        # 8192 bins on shard 0; balanced LPT gives each shard one heavy + one light bin.
        seq_lengths = [8192] + [512] * 16 + [8192] + [512] * 16
        bins = [
            [0],
            list(range(1, 17)),
            [17],
            list(range(18, 34)),
        ]
        rr_shards = [bins[0::2], bins[1::2]]
        lpt_shards = assign_bins_balanced_lpt(
            bins, seq_lengths, num_shards=2, bin_capacity=8192
        )

        assert len(lpt_shards) == 2
        assert [len(sb) for sb in lpt_shards] == [2, 2]
        assert sorted(b for sb in lpt_shards for b in sb) == sorted(bins)

        rr_stats = calculate_shard_balance_stats(seq_lengths, rr_shards, 8192)
        lpt_stats = calculate_shard_balance_stats(seq_lengths, lpt_shards, 8192)
        assert rr_stats["quadratic_max_to_min"] == pytest.approx(16.0)
        assert lpt_stats["quadratic_max_to_mean"] == pytest.approx(1.0)
        assert lpt_stats["quadratic_max_to_min"] == pytest.approx(1.0)
        assert lpt_stats["work_max_to_mean"] == pytest.approx(1.0)

    def test_assign_bins_balanced_lpt_edge_cases_and_validation(self):
        """Validate single shard, empty bins, and fail-closed parameter checks."""
        seq_lengths = [10, 20, 30, 40]
        bins = [[0, 1], [2, 3]]
        assert assign_bins_balanced_lpt(bins, seq_lengths, 1, 100) == [bins]
        assert assign_bins_balanced_lpt([], seq_lengths, 2, 100) == [[], []]

        for bad_shards in (0, -2, True, False):
            with pytest.raises(ValueError, match="num_shards"):
                assign_bins_balanced_lpt(bins, seq_lengths, bad_shards, 100)  # type: ignore[arg-type]

        for bad_cap in (0, -1, True, False):
            with pytest.raises(ValueError, match="bin_capacity"):
                assign_bins_balanced_lpt(bins, seq_lengths, 2, bad_cap)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="divisible"):
            assign_bins_balanced_lpt([[0], [1], [2]], seq_lengths, 2, 100)

        # Validate indices and lengths even on the num_shards == 1 fast path.
        for bad_bins in ([[-1], [0]], [[999], [0]], [[True], [0]]):
            with pytest.raises(ValueError, match="out of range"):
                assign_bins_balanced_lpt(bad_bins, seq_lengths, 2, 100)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="out of range"):
            assign_bins_balanced_lpt([[999]], seq_lengths, 1, 100)
        with pytest.raises(ValueError, match="non-negative"):
            assign_bins_balanced_lpt([[0]], [-5], 1, 100)
        for dup_bins in ([[0, 0], [1]], [[0], [0]]):
            with pytest.raises(ValueError, match="Duplicate"):
                assign_bins_balanced_lpt(dup_bins, seq_lengths, 2, 100)

    def test_calculate_shard_balance_stats_edge_cases(self):
        """Shard balance stats handle empty/zero inputs and validate inputs."""
        empty_stats = calculate_shard_balance_stats([], [], bin_capacity=100)
        assert empty_stats["token_max_to_mean"] == 1.0
        assert empty_stats["quadratic_max_to_min"] == 1.0

        mixed_stats = calculate_shard_balance_stats([10], [[[0]], []], bin_capacity=100)
        assert mixed_stats["token_max_to_min"] == math.inf
        assert mixed_stats["work_max_to_min"] == math.inf

        for bad_cap in (0, -5, True):
            with pytest.raises(ValueError, match="bin_capacity"):
                calculate_shard_balance_stats([10], [[[0]]], bin_capacity=bad_cap)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="non-negative"):
            calculate_shard_balance_stats([-10, 10], [[[0]], [[1]]], bin_capacity=100)

        with pytest.raises(ValueError, match="out of range"):
            calculate_shard_balance_stats([10], [[[-1]]], bin_capacity=100)

        with pytest.raises(ValueError, match="Duplicate"):
            calculate_shard_balance_stats([10], [[[0]], [[0]]], bin_capacity=100)
