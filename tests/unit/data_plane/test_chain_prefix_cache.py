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
"""CPU history-cache capacity and token-preservation regressions."""

import pytest

from nemo_rl.data_plane.tq_token_sink import ChainPrefixCache, StagedPrefix


class _RecordingSource:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def fetch_prefix_chains(self, keys: list[str]) -> StagedPrefix:
        self.calls.append(list(keys))
        return StagedPrefix(
            expanded=[int(key[1:]) * 10 + i for key in keys for i in range(2)],
            media_count=len(keys),
        )


@pytest.mark.parametrize("max_entries", [0, -1])
def test_chain_prefix_cache_rejects_nonpositive_capacity(max_entries: int) -> None:
    with pytest.raises(ValueError, match="max_entries must be positive"):
        ChainPrefixCache(max_entries=max_entries)


def test_partial_hit_fetches_only_the_new_suffix() -> None:
    source = _RecordingSource()
    cache = ChainPrefixCache(source, max_entries=512)
    for i in range(300):
        cache.fetch_chains([f"k{i}"])
    calls_before = len(source.calls)
    assert cache.fetch_chains(["k0", "k300"]) == StagedPrefix(
        expanded=[0, 1, 3000, 3001], media_count=2
    )
    assert source.calls[calls_before:] == [["k300"]]


@pytest.mark.parametrize("max_entries", [2, 256, 4096])
def test_chain_prefix_cache_evicts_at_configured_capacity(max_entries: int) -> None:
    source = _RecordingSource()
    cache = ChainPrefixCache(source, max_entries=max_entries)
    for i in range(max_entries + 1):
        cache.fetch_chains([f"k{i}"])
    calls_before = len(source.calls)
    assert cache.fetch(["k1"]) == [10, 11]
    assert len(source.calls) == calls_before
    assert cache.fetch(["k0"]) == [0, 1]
    assert source.calls[calls_before:] == [["k0"]]


def test_cache_stats_distinguish_partial_hits_from_extra_history_rows() -> None:
    source = _RecordingSource()
    cache = ChainPrefixCache(source, max_entries=2)
    cache.fetch(["k0"])
    cache.fetch(["k0", "k1"])
    cache.fetch(["k2", "k3"])
    cache.fetch(["k0", "k1", "k4"])
    cache.fetch(["k2", "k3"])

    stats = cache.stats()
    assert (stats.hits, stats.misses, stats.full_hits) == (3, 2, 1)
    assert (stats.read_calls, stats.rows_fetched, stats.history_rows_fetched) == (
        4,
        5,
        1,
    )
    assert (stats.evictions, stats.entries, stats.max_entries) == (2, 2, 2)
    assert stats.read_seconds >= 0
    assert source.calls == [["k0"], ["k1"], ["k2", "k3"], ["k4"]]


def test_cache_miss_changes_read_size_not_read_count() -> None:
    sources = [_RecordingSource(), _RecordingSource()]
    caches = [
        ChainPrefixCache(source, max_entries=capacity)
        for source, capacity in zip(sources, [2, 4096])
    ]
    for cache in caches:
        for i in range(3):
            cache.fetch([f"k{i}"])
        assert cache.fetch(["k0", "k3"]) == [0, 1, 30, 31]
    small, large = (cache.stats() for cache in caches)
    assert small.read_calls == large.read_calls == 4
    assert small.rows_fetched == large.rows_fetched + 1
    assert sources[0].calls[-1] == ["k0", "k3"]
    assert sources[1].calls[-1] == ["k3"]
