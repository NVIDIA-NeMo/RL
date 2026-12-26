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
"""Parallel reads for torch_dist checkpoint loads.

PyTorch's ``FileSystemReader.read_data`` reads a rank's items one at a time on the
calling thread: ``torch.load`` allocates a tensor for each item and fills it, and the
item is then copied into its destination. Megatron builds its reader with no load-side
thread count, so this patches ``read_data``: ``torch.load`` on the meta device reads the
item's framing alone (its dtype, shape and the offset of its bytes), and N threads read
the bytes (16 MB requests) straight into the destination when it is a contiguous CPU
tensor of the stored dtype and shape, else into a host tensor of the stored dtype that
the calling thread copies into the destination. Byte items and items with storage
transforms load with PyTorch's own code. Up to ``WINDOW_BYTES`` of reads are queued
ahead of the item the calling thread finishes, or one item where that is more; only the
staged items hold host memory beyond their destinations.

A planner whose destination is a tensor subclass (e.g. FP8) may keep state between
``resolve_tensor`` and ``commit_tensor``; such an item is resolved, read and committed
alone, after every item queued before it.
"""

import collections
import hashlib
import inspect
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
from torch.distributed.checkpoint import filesystem as dcp_fs
from torch.distributed.checkpoint.planner import LoadItemType

CHUNK_BYTES = 16 << 20
WINDOW_BYTES = 1 << 30
# sha256 of inspect.getsource(FileSystemReader.read_data) in torch 2.11-2.13 (same code).
READ_DATA_SHA256 = "86ad890ac621f4f563ee5f66a2059ebb3a3ba022a58d91d4e23d757405c691be"  # pragma: allowlist secret
_original_read_data = dcp_fs.FileSystemReader.read_data
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)


def _is_plain(tensor: Any) -> bool:
    """A tensor of no subclass but Parameter, which a planner resolves to a view of itself."""
    return type(tensor) in _PLAIN_TENSORS


def install(threads: int) -> None:
    """Patch ``FileSystemReader.read_data`` to read with ``threads`` threads (if > 1)."""
    if threads <= 1:
        return
    source = inspect.getsource(_original_read_data)
    if hashlib.sha256(source.encode()).hexdigest() != READ_DATA_SHA256:
        raise RuntimeError(
            f"torch {torch.__version__} changed FileSystemReader.read_data, which "
            "parallel_read_threads replaces; set it to 1, or port the change into "
            "nemo_rl/models/megatron/ckpt_parallel_read.py and update READ_DATA_SHA256."
        )
    _check_meta_framing()

    def read_data(self: Any, plan: Any, planner: Any) -> Any:
        if not isinstance(self.fs, dcp_fs.FileSystem) or not hasattr(
            planner, "lookup_tensor"
        ):
            # e.g. fsspec readers, or a planner without DefaultLoadPlanner's lookup.
            return _original_read_data(self, plan, planner)
        per_file: dict[str, list[Any]] = {}
        for req in plan.items:
            per_file.setdefault(
                self.storage_data[req.storage_index].relative_path, []
            ).append(req)
        for relative_path, reqs in per_file.items():
            path = os.fspath(self.fs.concat_path(self.path, relative_path))
            fd = os.open(path, os.O_RDONLY)
            pool = ThreadPoolExecutor(threads, thread_name_prefix="nrl-ckpt-read")
            try:
                with open(fd, "rb", closefd=False) as stream:
                    _read_file(self, planner, stream, fd, pool, reqs)
            except EOFError as e:
                raise EOFError(f"{path}: {e}") from e
            finally:
                # No read may outlive the file descriptor.
                pool.shutdown(wait=True, cancel_futures=True)
                os.close(fd)
        fut: torch.futures.Future = torch.futures.Future()
        fut.set_result(None)
        return fut

    dcp_fs.FileSystemReader.read_data = read_data


def _check_meta_framing() -> None:
    """Fail unless ``torch.load`` on the meta device gives each storage's offset in its archive."""
    saved = torch.arange(1000, dtype=torch.float32).reshape(10, 100)[2:]
    buf = io.BytesIO()
    torch.save(saved.clone(), buf)
    stored = torch.load(
        io.BytesIO(buf.getvalue()), map_location="meta", weights_only=True
    )
    offset = getattr(stored.untyped_storage(), "_checkpoint_offset", None)
    if offset is None or sys.byteorder != "little":
        raise RuntimeError(
            "parallel_read_threads reads the saved bytes of each item in place, which "
            "needs a little-endian host and a meta-device torch.load that gives the "
            f"storage offset; torch {torch.__version__} on a {sys.byteorder}-endian host "
            "does not. Set it to 1, or port nemo_rl/models/megatron/ckpt_parallel_read.py."
        )
    raw = buf.getvalue()[offset : offset + saved.numel() * 4]
    if raw != saved.contiguous().numpy().tobytes():
        raise RuntimeError(
            f"torch {torch.__version__}: the storage offset of a meta-device torch.load does "
            "not point at the saved bytes; set parallel_read_threads to 1, or port "
            "nemo_rl/models/megatron/ckpt_parallel_read.py"
        )


def _read_file(
    reader: Any, planner: Any, stream: Any, fd: int, pool: Any, reqs: list
) -> None:
    pending: collections.deque = collections.deque()
    in_flight = 0
    file_bytes = os.fstat(fd).st_size
    for req in sorted(reqs, key=lambda r: reader.storage_data[r.storage_index].offset):
        info = reader.storage_data[req.storage_index]
        if info.offset + info.length > file_bytes:
            raise EOFError(f"checkpoint file ends at byte {file_bytes}")
        if req.type == LoadItemType.BYTE_IO:
            _load_with_pytorch(reader, planner, stream, req, info)
            continue
        alone = not _is_plain(planner.lookup_tensor(req.dest_index))
        if alone:
            while pending:
                _finish_oldest(planner, pending)
            in_flight = 0
        if info.transform_descriptors:
            _load_with_pytorch(reader, planner, stream, req, info)
            continue
        item = _start_item(reader, planner, stream, fd, pool, req, info)
        pending.append(item)
        in_flight += item[4]
        while pending and (alone or in_flight > WINDOW_BYTES):
            in_flight -= _finish_oldest(planner, pending)
    while pending:
        _finish_oldest(planner, pending)


def _start_item(
    reader: Any, planner: Any, stream: Any, fd: int, pool: Any, req: Any, info: Any
) -> tuple:
    """Queue the reads of a tensor item: (req, target, staged host tensor or None, futures, bytes)."""
    # The item's zip framing alone: torch.load reads no tensor bytes on the meta device.
    stored = torch.load(
        reader._slice_file(stream, info), map_location="meta", weights_only=True
    )
    item_offset = info.offset + stored.untyped_storage()._checkpoint_offset
    stored = dcp_fs.narrow_tensor_by_index(stored, req.storage_offsets, req.lengths)
    target = planner.resolve_tensor(req).detach()
    if target.size() != stored.size():
        raise AssertionError(
            f"req {req.storage_index} mismatch sizes {target.size()} vs {stored.size()}"
        )
    if not stored.is_contiguous():
        # The requested part of the item is not one byte range: read the whole storage.
        whole = torch.empty(
            stored.untyped_storage().nbytes() // stored.element_size(),
            dtype=stored.dtype,
        )
        staged = whole.as_strided(
            stored.size(), stored.stride(), stored.storage_offset()
        )
        dest, offset = whole, item_offset
    else:
        direct = (
            _is_plain(target)
            and target.device.type == "cpu"
            and target.dtype == stored.dtype
            and target.is_contiguous()
        )
        dest = target if direct else torch.empty(stored.size(), dtype=stored.dtype)
        staged = None if direct else dest
        offset = item_offset + stored.storage_offset() * stored.element_size()
    view = memoryview(dest.reshape(-1).view(torch.uint8).numpy())
    nbytes = len(view)
    futures = [
        pool.submit(_pread_into, fd, view[o : o + CHUNK_BYTES], offset + o)
        for o in range(0, nbytes, CHUNK_BYTES)
    ]
    return req, target, staged, futures, nbytes


def _finish_oldest(planner: Any, pending: collections.deque) -> int:
    req, target, staged, futures, nbytes = pending.popleft()
    for f in futures:
        f.result()
    if staged is not None:
        target.copy_(staged)
    planner.commit_tensor(req, target)
    return nbytes


def _pread_into(fd: int, view: memoryview, offset: int) -> None:
    done = 0
    while done < len(view):
        n = os.preadv(fd, [view[done:]], offset + done)
        if n == 0:
            raise EOFError(f"checkpoint file ends at byte {offset + done}")
        done += n


def _load_with_pytorch(
    reader: Any, planner: Any, stream: Any, req: Any, info: Any
) -> None:
    # The body of PyTorch's read_data loop for one item.
    transform_from = reader.transforms.transform_load_stream(
        req, info.transform_descriptors or (), reader._slice_file(stream, info)
    )
    if req.type == LoadItemType.BYTE_IO:
        planner.load_bytes(req, io.BytesIO(transform_from.read(-1)))
        return
    if not transform_from.seekable():
        transform_from = io.BytesIO(transform_from.read(-1))
    tensor = torch.load(transform_from, map_location="cpu", weights_only=True)
    tensor = dcp_fs.narrow_tensor_by_index(tensor, req.storage_offsets, req.lengths)
    target = planner.resolve_tensor(req).detach()
    if target.size() != tensor.size():
        raise AssertionError(
            f"req {req.storage_index} mismatch sizes {target.size()} vs {tensor.size()}"
        )
    target.copy_(tensor)
    planner.commit_tensor(req, target)
