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
"""Keep the complete HelpSteer3 Code splits and mask only synthetic batch padding."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, cast

from datasets import load_dataset

from nemo_rl.data.datasets.preference_datasets.helpsteer3 import HelpSteer3Dataset

if TYPE_CHECKING:
    from nemo_rl.data.datasets.processed_dataset import AllTaskProcessedDataset
    from nemo_rl.data.interfaces import PreferenceDatumSpec


class HelpSteer3CodeDataset(HelpSteer3Dataset):
    """Select every lowercase ``code`` row before native preference formatting.

    The built-in formatter determines the chosen response, including its native
    behavior for raw ties: both responses become response1. No tied row is
    removed. Use this class through NeMo RL's dotted dataset import support.

    Args:
        split: One of the complete official ``train`` or ``validation`` splits.
        **kwargs: Standard dataset metadata consumed by the dataset dispatcher.
    """

    def __init__(self, split: str, **kwargs: Any) -> None:
        if split not in {"train", "validation"}:
            raise ValueError(
                "HelpSteer3 Code requires the complete 'train' or 'validation' split."
            )
        self.task_name = "HelpSteer3Code"
        raw = load_dataset("nvidia/HelpSteer3", "preference")[split]
        required_columns = {
            "domain",
            "context",
            "response1",
            "response2",
            "overall_preference",
        }
        missing = required_columns.difference(raw.column_names)
        if missing:
            raise ValueError(
                f"HelpSteer3 is missing required columns: {sorted(missing)}"
            )
        code = raw.filter(lambda row: row["domain"] == "code")
        self.code_pair_count = len(code)
        if self.code_pair_count == 0:
            raise ValueError(f"HelpSteer3 {split!r} has no domain == 'code' pairs.")
        self.dataset = code.map(
            self.format_data,
            remove_columns=code.column_names,
        )


def _require_complete_pair(datum: PreferenceDatumSpec, index: int) -> None:
    """Reject a real pair that preprocessing would silently exclude from loss."""
    if datum["loss_multiplier"] != 1.0:
        raise ValueError(
            f"Real preference pair {index} is masked. Increase the sequence cap "
            "or repair the input before requesting complete-split training."
        )
    for field in ("length_chosen", "length_rejected"):
        length = datum[field]
        if isinstance(length, bool) or not isinstance(length, int) or length <= 0:
            raise ValueError(
                f"Real preference pair {index} has invalid {field}={length!r}."
            )


class CompletePreferenceDataset:
    """Pad processed preference data without dropping or reweighting real pairs.

    NeMo RL DPO requires complete training batches. This wrapper adds only the
    minimum number of synthetic rows, each with zero loss. The original dataset
    remains intact, and every real row retains its original index and weight.

    Args:
        dataset: The processed dataset returned by ``setup_preference_data``.
        global_batch_size: Number of preference pairs per full training batch.
    """

    def __init__(
        self,
        dataset: AllTaskProcessedDataset,
        global_batch_size: int,
        *,
        indices: list[int] | None = None,
    ) -> None:
        if (
            isinstance(global_batch_size, bool)
            or not isinstance(global_batch_size, int)
            or global_batch_size <= 0
        ):
            raise ValueError("global_batch_size must be a positive integer.")
        self.source = dataset
        self.source_indices = (
            list(range(len(dataset))) if indices is None else list(indices)
        )
        if len(set(self.source_indices)) != len(self.source_indices) or any(
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or index >= len(dataset)
            for index in self.source_indices
        ):
            raise ValueError(
                "Selected pair indices must be distinct valid source indices."
            )
        self.real_pair_count = len(self.source_indices)
        if self.real_pair_count == 0:
            raise ValueError(
                "Complete preference training requires a nonempty dataset."
            )
        self.padding_pair_count = (-self.real_pair_count) % global_batch_size

    def __len__(self) -> int:
        return self.real_pair_count + self.padding_pair_count

    def __getitem__(self, index: int) -> PreferenceDatumSpec:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if index < self.real_pair_count:
            datum = cast("PreferenceDatumSpec", self.source[self.source_indices[index]])
            _require_complete_pair(datum, index)
            return datum

        # Copy the complete nested structure because preference collation adds
        # token masks to message logs in place. Padding must not alter real data.
        datum = copy.deepcopy(
            cast("PreferenceDatumSpec", self.source[self.source_indices[0]])
        )
        _require_complete_pair(datum, 0)
        datum["loss_multiplier"] = 0.0
        datum["idx"] = len(self.source) + index - self.real_pair_count
        return datum

    def __getattr__(self, name: str) -> Any:
        """Forward tokenizer/task attributes, including during loader pickling."""
        if name.startswith("__"):
            raise AttributeError(name)
        source = self.__dict__.get("source")
        if source is None:
            raise AttributeError(name)
        return getattr(source, name)


def longest_preference_indices(
    dataset: AllTaskProcessedDataset, count: int
) -> list[int]:
    """Select the longest real pairs for a deterministic memory smoke test."""
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("Smoke pair count must be a positive integer.")
    lengths = []
    for index in range(len(dataset)):
        datum = cast("PreferenceDatumSpec", dataset[index])
        _require_complete_pair(datum, index)
        lengths.append((max(datum["length_chosen"], datum["length_rejected"]), index))
    lengths.sort(key=lambda item: (-item[0], item[1]))
    return [index for _, index in lengths[:count]]


def audit_complete_preference_dataset(
    dataset: AllTaskProcessedDataset | CompletePreferenceDataset,
) -> dict[str, int]:
    """Audit all real pairs before GPU reservation and return JSON-ready counts.

    Pass the padded training wrapper and the unmodified validation dataset
    separately. Every real row must remain valid at the selected sequence cap.
    Synthetic padding is never counted as a real preference pair.
    """
    if isinstance(dataset, CompletePreferenceDataset):
        real_pairs = dataset.real_pair_count
        padding_pairs = dataset.padding_pair_count
    else:
        real_pairs = len(dataset)
        padding_pairs = 0
    if real_pairs == 0:
        raise ValueError("Complete preference coverage requires a nonempty dataset.")
    max_sequence_length = 0
    for index in range(real_pairs):
        datum = cast("PreferenceDatumSpec", dataset[index])
        _require_complete_pair(datum, index)
        max_sequence_length = max(
            max_sequence_length, datum["length_chosen"], datum["length_rejected"]
        )
    return {
        "real_pairs": real_pairs,
        "synthetic_padding_pairs": padding_pairs,
        "total_pairs": real_pairs + padding_pairs,
        "max_sequence_length": max_sequence_length,
    }
