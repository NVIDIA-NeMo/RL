# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import math
import threading
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from nemo_rl.algorithms.single_controller_utils.debug_writer import (
    ChunkReceipt,
    DebugWriter,
    DebugWriterConfig,
    JsonDebugWriter,
    ParquetDebugWriter,
    TrainChunk,
    make_debug_writer,
)


def test_chunks_keep_masked_rows_and_long_sequences_until_commit(tmp_path):
    writer = JsonDebugWriter(str(tmp_path))
    size = 262144
    tokens = torch.arange(size).reshape(1, -1)
    receipts = [
        writer.add_chunk(
            TrainChunk(
                step=4,
                sample_ids=[sid],
                tags=[{"prompt_idx": 12}],
                input_lengths=torch.tensor([length]),
                sequences={"token_ids": tokens, "advantages": tokens.float()},
                scalars={"sample_loss_mask": torch.tensor([mask])},
            )
        )
        for sid, length, mask in [("long", size, 1), ("masked", 3, 0)]
    ]
    final = tmp_path / "train_data_step5.jsonl"
    assert not final.exists()
    writer.finish_step(4, receipts)
    rows = [json.loads(line) for line in final.read_text().splitlines()]
    assert [r["idx"] for r in rows] == [0, 1]
    assert rows[0]["token_ids"][0] == list(range(size))
    assert rows[1]["token_ids"] == [[0, 1, 2]]
    assert rows[1]["sample_loss_mask"] == [0]
    assert rows[1]["metadata"] == [{"prompt_idx": 12}]
    assert not final.with_suffix(".jsonl.partial").exists()
    with pytest.raises(RuntimeError, match="no training dump"):
        writer.finish_step(5, [])


def test_resume_replaces_partial_and_keeps_steps_apart(tmp_path: Path) -> None:
    # An interrupted publish leaves a .partial behind; the next one overwrites
    # it rather than appending to a half-written file.
    stale = tmp_path / "train_data_step8.jsonl.partial"
    stale.write_text("interrupted attempt\n")
    writer = JsonDebugWriter(str(tmp_path))
    chunk = TrainChunk(
        step=7,
        sample_ids=["resumed"],
        tags=None,
        input_lengths=torch.tensor([1]),
        sequences={"token_ids": torch.tensor([[9]])},
        scalars={},
    )
    receipt = writer.add_chunk(chunk)
    part = tmp_path / "train_data_step8.jsonl.part-0"
    assert json.loads(part.read_text())["token_ids"] == [[9]]
    # Each step owns its own part file, so moving on neither publishes nor
    # corrupts the previous one.
    writer.add_chunk(replace(chunk, step=8))
    assert (tmp_path / "train_data_step9.jsonl.part-0").exists()
    assert part.exists()
    with pytest.raises(RuntimeError, match="no training dump"):
        writer.finish_step(42, [])
    writer.finish_step(7, [receipt])
    published = tmp_path / "train_data_step8.jsonl"
    assert json.loads(published.read_text())["idx"] == 0
    assert not part.exists()
    assert not stale.exists()


def test_shards_write_separate_parts_and_merge_in_order(tmp_path: Path) -> None:
    """The pool runs a step's shards concurrently, so each needs its own file.

    idx has to be assigned by the merge: no single writer sees every row, and
    a per-writer counter would hand the same index to every shard.
    """
    shards = [JsonDebugWriter(str(tmp_path), shard_id=str(i)) for i in range(3)]
    receipts = [
        shard.add_chunk(
            TrainChunk(
                step=0,
                sample_ids=[f"s{i}"],
                tags=None,
                input_lengths=torch.tensor([1]),
                sequences={"token_ids": torch.tensor([[1]])},
                scalars={},
            )
        )
        for i, shard in enumerate(shards)
    ]
    assert sorted(p.name for p in tmp_path.glob("*.part-*")) == [
        f"train_data_step1.jsonl.part-{i}" for i in range(3)
    ]
    # Any shard can publish: the merge reads the parts the receipts name
    # rather than whatever that writer happens to have buffered.
    shards[1].finish_step(0, receipts)
    rows = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    assert [row["idx"] for row in rows] == [0, 1, 2]
    assert [row["sample_id"] for row in rows] == [["s0"], ["s1"], ["s2"]]
    assert not list(tmp_path.glob("*.part-*"))


def test_unreachable_shard_fails_instead_of_publishing_a_short_dump(
    tmp_path: Path,
) -> None:
    """A pool off the controller's filesystem writes parts it cannot see.

    Those shards still run and still return receipts, so without checking that
    every named part exists the merge would publish whatever happened to be
    local and the dump would look complete while silently missing a shard.
    """
    reachable = JsonDebugWriter(str(tmp_path), shard_id="0")
    here = reachable.add_chunk(
        TrainChunk(
            step=0,
            sample_ids=["here"],
            tags=None,
            input_lengths=torch.tensor([1]),
            sequences={"token_ids": torch.tensor([[1]])},
            scalars={},
        )
    )
    controller = JsonDebugWriter(str(tmp_path))
    # Two shards reported a row each; only one part landed on this filesystem.
    elsewhere = ChunkReceipt(shard_id="1", rows=1, ref="/other/host/part-1")
    with pytest.raises(RuntimeError, match="must share this filesystem"):
        controller.finish_step(0, [here, elsewhere])
    assert not list(tmp_path.glob("*.jsonl"))
    assert not list(tmp_path.glob("*.partial"))
    # The reachable receipt alone still publishes.
    controller.finish_step(0, [here])
    assert (tmp_path / "train_data_step1.jsonl").exists()


def test_controller_publishes_a_step_it_never_wrote(tmp_path: Path) -> None:
    """With a pool the controller holds a dump that only ever merges.

    It calls finish_step without a single add_chunk of its own, which the
    pre-pool writer rejected because it keyed off its own row counter.
    """
    worker = JsonDebugWriter(str(tmp_path), shard_id="7")
    receipt = worker.add_chunk(
        TrainChunk(
            step=2,
            sample_ids=["only"],
            tags=None,
            input_lengths=torch.tensor([1]),
            sequences={"token_ids": torch.tensor([[3]])},
            scalars={},
        )
    )
    controller = JsonDebugWriter(str(tmp_path))
    controller.finish_step(2, [receipt])
    rows = (tmp_path / "train_data_step3.jsonl").read_text().splitlines()
    assert [json.loads(line)["sample_id"] for line in rows] == [["only"]]


@pytest.fixture
def chunk() -> TrainChunk:
    return TrainChunk(
        step=0,
        sample_ids=["a", "b"],
        tags=[{"source": "gym", "nested": {"attempt": 2}}, {}],
        input_lengths=torch.tensor([2, 1]),
        sequences={
            "token_ids": torch.tensor([[10, 11, 0], [20, 0, 0]]),
            "token_loss_mask": torch.tensor([[0, 1, 0], [1, 0, 0]]),
            "advantages": torch.tensor(
                [[-0.5, 0.25, 99.0], [0.5, 99.0, 99.0]], requires_grad=True
            ),
            "generation_logprobs": torch.full((2, 3), -0.5),
            "prev_logprobs": torch.full((2, 3), -0.25),
            "teacher_logprobs": torch.full((2, 3), -0.125),
        },
        scalars={
            "sample_loss_mask": torch.tensor([1, 0]),
            "pre_seq_error_sample_loss_mask": torch.tensor([1, 1]),
            "rewards": torch.tensor([0.5, -1.0]),
            "prompt_ids": torch.tensor([[7, 8], [7, 8]]),
        },
    )


def test_dump_preserves_singleton_batch_schema(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    original_advantages = chunk.sequences["advantages"].detach().clone()
    writer = JsonDebugWriter(str(tmp_path / "nested" / "logs"))
    writer.finish_step(0, [writer.add_chunk(chunk)])
    rows = [
        json.loads(line)
        for line in (writer.log_dir / "train_data_step1.jsonl").read_text().splitlines()
    ]
    expected_keys = {
        "idx",
        "step",
        "sample_id",
        "input_lengths",
        "metadata",
        *chunk.sequences,
        *chunk.scalars,
    }
    assert len(rows) == len(chunk.sample_ids)
    for i, row in enumerate(rows):
        length = chunk.input_lengths[i].item()
        assert set(row) == expected_keys
        assert row["idx"] == i
        assert row["step"] == 1
        assert row["sample_id"] == chunk.sample_ids[i : i + 1]
        assert row["input_lengths"] == [length]
        assert row["metadata"] == chunk.tags[i : i + 1]
        for key, values in chunk.sequences.items():
            assert row[key] == values[i : i + 1, :length].tolist(), key
        for key, values in chunk.scalars.items():
            assert row[key] == values[i : i + 1].tolist(), key
    assert chunk.sequences["advantages"].requires_grad
    torch.testing.assert_close(chunk.sequences["advantages"], original_advantages)


@pytest.mark.parametrize(
    ("invalid_column", "existing_chunk"),
    [
        ("input_lengths", False),
        ("tags", False),
        ("token_ids", False),
        ("rewards", False),
        ("negative", False),
        ("too_long", False),
        ("short_advantages", False),
        ("too_long", True),
    ],
)
def test_invalid_chunk_leaves_dump_unchanged(
    tmp_path: Path,
    chunk: TrainChunk,
    invalid_column: str,
    existing_chunk: bool,
) -> None:
    writer = JsonDebugWriter(str(tmp_path))
    if existing_chunk:
        writer.add_chunk(chunk)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    if invalid_column == "input_lengths":
        chunk = replace(chunk, input_lengths=chunk.input_lengths[:1])
    elif invalid_column == "tags":
        assert chunk.tags is not None
        chunk = replace(chunk, tags=chunk.tags[:1])
    elif invalid_column == "token_ids":
        chunk.sequences["token_ids"] = chunk.sequences["token_ids"][:1]
    elif invalid_column == "rewards":
        chunk.scalars["rewards"] = chunk.scalars["rewards"][:1]
    elif invalid_column == "short_advantages":
        # Token IDs fit; validation must also check later sequence columns.
        chunk.sequences["advantages"] = chunk.sequences["advantages"][:, :1]
    else:
        # Invalid second row must be caught before even the valid first row is written.
        chunk = replace(
            chunk,
            input_lengths=torch.tensor([2, -1 if invalid_column == "negative" else 4]),
        )
    with pytest.raises(ValueError, match="column lengths|input length"):
        writer.add_chunk(chunk)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    assert writer.rows == (2 if existing_chunk else 0)
    assert writer.step == (0 if existing_chunk else None)


def test_jagged_columns_dump_real_rows_without_padding(tmp_path: Path) -> None:
    # Two prompt groups with different prompt lengths: the data plane returns
    # prompt_ids jagged, and padding them would append fake 0 tokens.
    def jagged(rows: list[list[int]]) -> torch.Tensor:
        return torch.nested.as_nested_tensor(
            [torch.tensor(row) for row in rows], layout=torch.jagged
        )

    prompts = [[5, 6, 7], [5, 6, 7], [9, 8], [9, 8]]
    tokens = [[5, 6, 7, 1, 2], [5, 6, 7, 3], [9, 8, 4], [9, 8, 5, 6]]
    chunk = TrainChunk(
        step=0,
        sample_ids=["p0_g0", "p0_g1", "p1_g0", "p1_g1"],
        tags=None,
        input_lengths=torch.tensor([5, 4, 3, 5]),
        sequences={"token_ids": jagged(tokens)},
        scalars={"prompt_ids": jagged(prompts)},
    )
    writer = JsonDebugWriter(str(tmp_path))
    with pytest.raises(ValueError, match="input length"):
        # Validation is per row: 5 fits row 0 but exceeds jagged row 3.
        writer.add_chunk(chunk)
    receipt = writer.add_chunk(replace(chunk, input_lengths=torch.tensor([5, 4, 3, 4])))
    writer.finish_step(0, [receipt])
    rows = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    assert [row["prompt_ids"] for row in rows] == [[p] for p in prompts]
    assert [row["token_ids"] for row in rows] == [[t] for t in tokens]


def test_zero_length_and_missing_optional_columns(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    writer = JsonDebugWriter(str(tmp_path))
    chunk = replace(
        chunk,
        input_lengths=torch.tensor([[0], [1]]),
        tags=None,
        scalars={},
        sequences={"token_ids": chunk.sequences["token_ids"]},
    )
    writer.finish_step(0, [writer.add_chunk(chunk)])
    rows = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    assert rows[0]["token_ids"] == [[]]
    assert rows[0]["input_lengths"] == [0]
    assert rows[1]["token_ids"] == [[20]]
    assert all(row["metadata"] == [{}] for row in rows)
    assert all("teacher_logprobs" not in row for row in rows)


def test_consecutive_steps_reset_row_indices_and_preserve_prior_dump(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    writer = JsonDebugWriter(str(tmp_path))
    writer.finish_step(0, [writer.add_chunk(chunk)])
    first = tmp_path / "train_data_step1.jsonl"
    original = first.read_bytes()
    receipts = [writer.add_chunk(replace(chunk, step=1)) for _ in range(2)]
    writer.finish_step(1, receipts)
    rows = [
        json.loads(line)
        for line in (tmp_path / "train_data_step2.jsonl").read_text().splitlines()
    ]
    assert [row["idx"] for row in rows] == [0, 1, 2, 3]
    assert [row["sample_id"] for row in rows] == [["a"], ["b"], ["a"], ["b"]]
    assert all(row["step"] == 2 for row in rows)
    assert first.read_bytes() == original
    assert not list(tmp_path.glob("*.partial"))


def test_empty_chunk_cannot_publish_completed_step(tmp_path: Path) -> None:
    writer = JsonDebugWriter(str(tmp_path))
    receipt = writer.add_chunk(
        TrainChunk(
            step=0,
            sample_ids=[],
            tags=None,
            input_lengths=torch.empty(0, dtype=torch.long),
            sequences={},
            scalars={},
        )
    )
    with pytest.raises(RuntimeError, match="no training dump"):
        writer.finish_step(0, [receipt])
    assert not list(tmp_path.glob("*.jsonl"))


def test_publish_merges_only_the_parts_the_receipts_name(tmp_path: Path) -> None:
    """A part left behind by a shard that reported nothing this step stays out."""
    leftover = tmp_path / "train_data_step1.jsonl.part-9"
    leftover.write_text('{"sample_id": ["stale"]}\n')
    writer = JsonDebugWriter(str(tmp_path))
    receipt = writer.add_chunk(
        TrainChunk(
            step=0,
            sample_ids=["fresh"],
            tags=None,
            input_lengths=torch.tensor([1]),
            sequences={"token_ids": torch.tensor([[1]])},
            scalars={},
        )
    )
    writer.finish_step(0, [receipt])
    rows = (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    assert [json.loads(line)["sample_id"] for line in rows] == [["fresh"]]
    assert leftover.exists()


def test_nonfinite_logprobs_are_null_in_strict_json(tmp_path):
    values = torch.tensor([[0.0, -torch.inf, torch.inf, torch.nan]])
    writer = JsonDebugWriter(str(tmp_path))
    receipt = writer.add_chunk(
        TrainChunk(
            step=0,
            sample_ids=["sample"],
            tags=None,
            input_lengths=torch.tensor([4]),
            sequences={"prev_logprobs": values},
            scalars={},
        )
    )
    writer.finish_step(0, [receipt])
    text = (tmp_path / "train_data_step1.jsonl").read_text()

    def reject_nonfinite(value):
        raise AssertionError(value)

    row = json.loads(text, parse_constant=reject_nonfinite)
    assert row["prev_logprobs"] == [[0.0, None, None, None]]
    assert torch.isneginf(values[0, 1])


class _RecordingWriter(DebugWriter):
    def __init__(
        self,
        log_dir: str,
        *,
        shard_id: str,
        background: bool = False,
        label: str = "unset",
    ) -> None:
        super().__init__(log_dir, shard_id=shard_id, background=background)
        self.label = label

    def _write_chunk(self, chunk: TrainChunk, *, replace: bool) -> ChunkReceipt:
        return ChunkReceipt(
            shard_id=self.shard_id, rows=len(chunk.sample_ids), ref=None
        )

    def _write_late_chunk(self, chunk: TrainChunk, *, replace: bool) -> ChunkReceipt:
        return ChunkReceipt(
            shard_id=self.shard_id, rows=len(chunk.sample_ids), ref=None
        )

    def _publish_step(
        self,
        step: int,
        receipts: list[ChunkReceipt],
        late_receipts: list[ChunkReceipt],
    ) -> None:
        pass


class _IncompleteWriter(DebugWriter):
    def _write_chunk(self, chunk: TrainChunk, *, replace: bool) -> ChunkReceipt:
        return ChunkReceipt(shard_id=self.shard_id, rows=0, ref=None)


class _Unrelated:
    pass


_NOT_A_CLASS = 5


@pytest.mark.parametrize(
    ("cfg", "writer_cls"),
    [
        (DebugWriterConfig(), ParquetDebugWriter),
        (DebugWriterConfig(target="json"), JsonDebugWriter),
    ],
)
def test_make_debug_writer_selects_parquet_by_default_and_json_by_name(
    tmp_path: Path, cfg: DebugWriterConfig, writer_cls: type[DebugWriter]
) -> None:
    writer = make_debug_writer(cfg, str(tmp_path), shard_id="3")
    assert type(writer) is writer_cls
    assert writer.log_dir == tmp_path
    assert writer.shard_id == "3"


def test_make_debug_writer_builds_external_target_with_extra_kwargs(
    tmp_path: Path,
) -> None:
    cfg = DebugWriterConfig(target=f"{__name__}._RecordingWriter", label="fake-label")
    writer = make_debug_writer(cfg, str(tmp_path), shard_id="2")
    assert isinstance(writer, _RecordingWriter)
    assert writer.log_dir == tmp_path
    assert writer.shard_id == "2"
    assert writer.label == "fake-label"


@pytest.mark.parametrize(
    ("target", "error", "match"),
    [
        ("unregistered", ValueError, "Unsupported debug_writer target"),
        ("no_such_module_for_debug_writer.Writer", ImportError, None),
        (f"{__name__}._missing", ImportError, None),
        (f"{__name__}._NOT_A_CLASS", ValueError, None),
        (f"{__name__}._Unrelated", ValueError, "not a DebugWriter subclass"),
    ],
)
def test_make_debug_writer_rejects_invalid_targets(
    tmp_path: Path, target: str, error: type[Exception], match: str | None
) -> None:
    with pytest.raises(error, match=match):
        make_debug_writer(DebugWriterConfig(target=target), str(tmp_path))


def test_external_writer_missing_a_hook_fails_at_construction(tmp_path: Path) -> None:
    cfg = DebugWriterConfig(target=f"{__name__}._IncompleteWriter")
    with pytest.raises(TypeError, match="_publish_step"):
        make_debug_writer(cfg, str(tmp_path))


def test_background_dump_writes_what_the_sync_dump_writes(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    sync, background = tmp_path / "sync", tmp_path / "background"
    sync_receipt = JsonDebugWriter(str(sync)).add_chunk(chunk)
    writer = make_debug_writer(
        DebugWriterConfig(target="json"), str(background), background=True
    )
    # Three chunks: the third waits for the first (at most two pending), and
    # a retried step still truncates the previous attempt's part.
    stale = replace(chunk, sample_ids=["stale", "stale2"])
    for item in [stale, replace(chunk, step=1), chunk]:
        receipt = writer.add_chunk(item)
    writer.close()
    assert receipt == replace(sync_receipt, ref=str(Path(receipt.ref)))
    JsonDebugWriter(str(sync)).finish_step(0, [sync_receipt])
    JsonDebugWriter(str(background)).finish_step(0, [receipt])
    assert (background / "train_data_step1.jsonl").read_text() == (
        sync / "train_data_step1.jsonl"
    ).read_text()


def test_background_dump_still_rejects_a_bad_chunk_at_once(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    writer = JsonDebugWriter(str(tmp_path), background=True)
    with pytest.raises(ValueError, match="input length exceeds"):
        writer.add_chunk(replace(chunk, input_lengths=torch.tensor([9, 1])))
    assert writer._executor is None


class _FakeExecutor:
    """Executor stand-in that records submissions and completes them on demand."""

    def __init__(self) -> None:
        self.submitted: list[tuple] = []
        self.futures: list[Future] = []

    def submit(self, fn, *args) -> Future:
        future: Future = Future()
        self.submitted.append((fn, *args))
        self.futures.append(future)
        return future

    def shutdown(self) -> None:
        pass


def test_make_debug_writer_rejects_a_background_key_in_the_config(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="'background'"):
        make_debug_writer(DebugWriterConfig(background=True), str(tmp_path))


def test_make_debug_writer_passes_background_to_every_writer(tmp_path: Path) -> None:
    cfg = DebugWriterConfig(target=f"{__name__}._RecordingWriter", label="x")
    assert make_debug_writer(cfg, str(tmp_path), background=True)._background
    assert not make_debug_writer(cfg, str(tmp_path))._background
    assert make_debug_writer(
        DebugWriterConfig(), str(tmp_path), background=True
    )._background


def test_background_dump_returns_at_once_and_bounds_pending_chunks(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    writer = JsonDebugWriter(str(tmp_path), background=True)
    executor = _FakeExecutor()
    writer._executor = executor

    # The first two chunks return while their writes are still pending.
    writer.add_chunk(chunk)
    writer.add_chunk(chunk)
    assert len(executor.submitted) == 2

    # The third blocks on the oldest write and submits only after it finishes.
    third = threading.Thread(target=writer.add_chunk, args=(chunk,))
    third.start()
    third.join(timeout=0.5)
    assert third.is_alive()
    assert len(executor.submitted) == 2
    executor.futures[0].set_result(None)
    third.join(timeout=5)
    assert not third.is_alive()
    assert len(executor.submitted) == 3
    assert len(writer._pending) == 2

    # flush() blocks on the pending writes and propagates their failure.
    executor.futures[1].set_result(None)
    executor.futures[2].set_exception(OSError("disk full"))
    with pytest.raises(OSError, match="disk full"):
        writer.flush()
    assert writer._pending == []


def test_background_dump_shares_storages_before_submit(tmp_path: Path) -> None:
    writer = JsonDebugWriter(str(tmp_path), background=True)
    executor = _FakeExecutor()
    writer._executor = executor
    advantages = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    jagged = torch.nested.as_nested_tensor(
        [torch.arange(2), torch.arange(3)], layout=torch.jagged
    )
    writer.add_chunk(
        TrainChunk(
            step=0,
            sample_ids=["a", "b"],
            tags=None,
            input_lengths=torch.tensor([2, 3]),
            sequences={"advantages": advantages},
            scalars={"prompt_ids": jagged},
        )
    )

    # The queue feeder pickles after submit() returns, so every storage must
    # already be shared by then, or it is swapped under the caller's reads.
    _, _, _, submitted = executor.submitted[0]
    assert advantages.is_shared()
    assert submitted.sequences["advantages"].is_shared()
    values = submitted.scalars["prompt_ids"]
    assert values.values().is_shared()
    assert values.offsets().is_shared()


class _SubmittingWriter(_RecordingWriter):
    def _write_chunk(self, chunk: TrainChunk, *, replace: bool) -> ChunkReceipt:
        self._submit(len, chunk)
        return super()._write_chunk(chunk, replace=replace)


def test_custom_writer_gets_shared_storage_from_the_base_class(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    writer = _SubmittingWriter(str(tmp_path), shard_id="0", background=True)
    executor = _FakeExecutor()
    writer._executor = executor
    advantages = torch.ones(2, 3)
    writer.add_chunk(
        replace(chunk, sequences={"advantages": advantages}, scalars={}, tags=None)
    )

    # The subclass only calls _submit(); add_chunk shared the storages first.
    _, submitted = executor.submitted[0]
    assert advantages.is_shared()
    assert submitted.sequences["advantages"].is_shared()


def test_parquet_writer_trims_rows_and_publishes_a_manifest(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    writer = make_debug_writer(DebugWriterConfig(target="parquet"), str(tmp_path))
    receipt = writer.add_chunk(chunk)
    directory = tmp_path / "train_data_parquet" / "step-00000001"
    assert not (directory / "_manifest.json").exists()

    writer.finish_step(0, [receipt])
    manifest = json.loads((directory / "_manifest.json").read_text())
    assert manifest == {"step": 1, "files": [receipt.ref]}
    table = pq.read_table(directory / receipt.ref).to_pydict()
    assert table["sample_id"] == ["a", "b"]
    assert table["token_ids"] == [[10, 11], [20]]
    assert table["rewards"] == [0.5, -1.0]
    assert table["values"] == [None, None]


def test_parquet_writer_rejects_a_short_dump_and_a_missing_chunk(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    pytest.importorskip("pyarrow.parquet")
    writer = make_debug_writer(DebugWriterConfig(target="parquet"), str(tmp_path))
    receipt = writer.add_chunk(chunk)
    with pytest.raises(RuntimeError, match="receipts report"):
        writer.finish_step(0, [replace(receipt, rows=3)])
    with pytest.raises(RuntimeError, match="not found"):
        writer.finish_step(0, [replace(receipt, ref="missing.parquet")])


def test_parquet_writer_republishes_a_retried_step_without_losing_the_old_dump(
    tmp_path: Path, chunk: TrainChunk
) -> None:
    pytest.importorskip("pyarrow.parquet")
    cfg = DebugWriterConfig(target="parquet")
    first = make_debug_writer(cfg, str(tmp_path))
    old = first.add_chunk(chunk)
    first.finish_step(0, [old])
    directory = tmp_path / "train_data_parquet" / "step-00000001"

    retry = make_debug_writer(cfg, str(tmp_path))
    new = retry.add_chunk(chunk)
    # The published dump stays readable until the retry publishes.
    assert json.loads((directory / "_manifest.json").read_text())["files"] == [old.ref]
    assert (directory / old.ref).is_file()

    # A write that died after creating its `.partial` file leaves it behind.
    orphan = directory / ".step-00000001-shard-0-dead.parquet.partial"
    orphan.write_bytes(b"torn")

    retry.finish_step(0, [new])
    assert json.loads((directory / "_manifest.json").read_text())["files"] == [new.ref]
    assert not (directory / old.ref).exists()
    assert not orphan.exists()
    assert sorted(p.name for p in directory.iterdir()) == sorted(
        ["_manifest.json", new.ref]
    )


def _rows(sample_ids: list[str], lengths: list[int], step: int = 0) -> TrainChunk:
    width = max(lengths)
    return TrainChunk(
        step=step,
        sample_ids=sample_ids,
        tags=None,
        input_lengths=torch.tensor(lengths),
        sequences={"token_ids": torch.ones(len(sample_ids), width, dtype=torch.long)},
        scalars={},
    )


def _curr(sample_ids: list[str], lengths: list[int], step: int = 0) -> TrainChunk:
    width = max(lengths) + 2
    values = torch.arange(len(sample_ids) * width, dtype=torch.float32)
    return TrainChunk(
        step=step,
        sample_ids=sample_ids,
        tags=None,
        input_lengths=torch.tensor(lengths),
        sequences={"curr_logprobs": -values.reshape(len(sample_ids), width)},
        scalars={"seq_logprob_error": torch.arange(len(sample_ids)) + 0.5},
    )


def test_late_columns_join_each_shards_rows_in_order(tmp_path: Path) -> None:
    shards = [JsonDebugWriter(str(tmp_path), shard_id=str(i)) for i in range(2)]
    receipts = [
        shards[0].add_chunk(_rows(["a", "b"], [2, 1])),
        shards[1].add_chunk(_rows(["c"], [3])),
        shards[0].add_chunk(_rows(["d"], [1])),
    ]
    late = [
        shards[1].add_late_chunk(_curr(["c"], [3])),
        shards[0].add_late_chunk(_curr(["a", "b"], [2, 1])),
        shards[0].add_late_chunk(_curr(["d"], [1])),
    ]
    JsonDebugWriter(str(tmp_path)).finish_step(0, receipts, late)

    rows = [
        json.loads(line)
        for line in (tmp_path / "train_data_step1.jsonl").read_text().splitlines()
    ]
    assert [(r["idx"], r["sample_id"]) for r in rows] == [
        (0, ["a"]),
        (1, ["b"]),
        (2, ["d"]),
        (3, ["c"]),
    ]
    # Trimmed to each row's input length, in the rows' singleton-batch shape.
    assert [r["curr_logprobs"] for r in rows] == [
        [[-0.0, -1.0]],
        [[-4.0]],
        [[-0.0]],
        [[-0.0, -1.0, -2.0]],
    ]
    assert [r["seq_logprob_error"] for r in rows] == [[0.5], [1.5], [0.5], [0.5]]
    assert not list(tmp_path.glob("*.part-*"))
    assert not list(tmp_path.glob("*.late-*"))


def test_late_columns_out_of_order_or_missing_do_not_publish(tmp_path: Path) -> None:
    writer = JsonDebugWriter(str(tmp_path))
    receipt = writer.add_chunk(_rows(["a", "b"], [1, 1]))
    swapped = writer.add_late_chunk(_curr(["b", "a"], [1, 1]))
    with pytest.raises(RuntimeError, match="does not match"):
        writer.finish_step(0, [receipt], [swapped])
    assert not list(tmp_path.glob("*.jsonl"))
    assert not list(tmp_path.glob("*.partial"))

    short = writer.add_late_chunk(_curr(["a"], [1]))
    with pytest.raises(RuntimeError, match="fewer rows"):
        writer.finish_step(0, [receipt], [short])

    other = JsonDebugWriter(str(tmp_path), shard_id="1")
    elsewhere = other.add_chunk(_rows(["c"], [1]))
    with pytest.raises(RuntimeError, match="late columns cover shards"):
        writer.finish_step(0, [receipt, elsewhere], [short])


def test_parquet_late_files_join_the_chunk_files_on_sample_id(
    tmp_path: Path,
) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    writer = make_debug_writer(DebugWriterConfig(target="parquet"), str(tmp_path))
    receipt = writer.add_chunk(_rows(["a", "b"], [2, 1]))
    late = writer.add_late_chunk(_curr(["a", "b"], [2, 1]))
    directory = tmp_path / "train_data_parquet" / "step-00000001"

    with pytest.raises(RuntimeError, match="late row"):
        writer.finish_step(0, [receipt], [replace(late, rows=1)])
    writer.finish_step(0, [receipt], [late])
    manifest = json.loads((directory / "_manifest.json").read_text())
    assert manifest == {"step": 1, "files": [receipt.ref], "late_files": [late.ref]}
    table = pq.read_table(directory / late.ref).to_pydict()
    # The chunk files own input_lengths; a late file only adds its columns.
    assert set(table) == {"step", "sample_id", "curr_logprobs", "seq_logprob_error"}
    assert table["sample_id"] == ["a", "b"]
    assert table["curr_logprobs"] == [[-0.0, -1.0], [-4.0]]
    assert table["seq_logprob_error"] == [0.5, 1.5]


def test_parquet_late_file_of_an_untrained_chunk_has_empty_columns(
    tmp_path: Path,
) -> None:
    """An untrained chunk's late rows are empty, and its lengths stay in the chunk file."""
    pq = pytest.importorskip("pyarrow.parquet")
    writer = make_debug_writer(DebugWriterConfig(target="parquet"), str(tmp_path))
    receipt = writer.add_chunk(_rows(["a", "b"], [2, 1]))
    untrained = TrainChunk(
        step=0,
        sample_ids=["a", "b"],
        tags=None,
        input_lengths=torch.zeros(2, dtype=torch.long),
        sequences={"curr_logprobs": torch.zeros(2, 0)},
        scalars={"seq_logprob_error": torch.full((2,), float("nan"))},
    )
    late = writer.add_late_chunk(untrained)
    writer.finish_step(0, [receipt], [late])

    directory = tmp_path / "train_data_parquet" / "step-00000001"
    late_table = pq.read_table(directory / late.ref).to_pydict()
    assert "input_lengths" not in late_table
    assert late_table["curr_logprobs"] == [[], []]
    assert all(math.isnan(v) for v in late_table["seq_logprob_error"])
    rows = pq.read_table(directory / receipt.ref).to_pydict()
    assert rows["input_lengths"] == [2, 1]
