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

from unittest.mock import patch

import pytest
import torch

from nemo_rl.utils.packed_tensor import (
    packed_broadcast_consumer,
    packed_broadcast_producer,
)


@pytest.mark.parametrize("buffer_size_bytes", [0, -1])
def test_producer_rejects_nonpositive_buffer_size(buffer_size_bytes):
    with pytest.raises(ValueError, match="buffer_size_bytes must be > 0"):
        packed_broadcast_producer(
            iterator=iter([]),
            group=None,
            src=0,
            post_iter_func=lambda x: x,
            buffer_size_bytes=buffer_size_bytes,
        )


def test_producer_rejects_sources_with_legacy_packing():
    with pytest.raises(ValueError, match="sourced=True"):
        packed_broadcast_producer(
            iterator=iter([]),
            group=None,
            src=0,
            post_iter_func=lambda x: x,
            use_legacy_packing=True,
            sources=[],
        )


class MockCommunicationGroup:
    """Mock communication group for testing broadcast operations."""

    def __init__(self):
        self.broadcasted_tensors = []
        self.broadcast_count = 0

    def broadcast(self, tensor, src):
        """Mock broadcast that stores the tensor for later verification."""
        # Store a copy of the tensor
        self.broadcasted_tensors.append(tensor.clone())
        self.broadcast_count += 1


class MockConsumerCommunicationGroup:
    """Mock communication group for consumer that returns pre-stored tensors."""

    def __init__(self, tensors_to_return):
        self.tensors_to_return = tensors_to_return
        self.current_index = 0

    def broadcast(self, tensor, src):
        """Mock broadcast that fills the tensor with pre-stored data."""
        if self.current_index < len(self.tensors_to_return):
            tensor.copy_(self.tensors_to_return[self.current_index])
            self.current_index += 1


def create_mock_model_params():
    """Create mock model parameters for testing."""
    params = [
        ("layer1.weight", torch.randn(10, 20, dtype=torch.float32)),
        ("layer1.bias", torch.randn(10, dtype=torch.float32)),
        ("layer2.weight", torch.randn(20, 30, dtype=torch.float32)),
        ("layer2.bias", torch.randn(20, dtype=torch.float32)),
        ("layer3.weight", torch.randn(30, 40, dtype=torch.float16)),
        ("kv_amax", torch.tensor(42.0, dtype=torch.bfloat16)),
        ("transposed.weight", torch.randn(4, 5, dtype=torch.float32).T),
    ]
    return params


def create_mock_state_dict_info(params):
    """Create state dict info (name -> (shape, dtype)) from params."""
    return {name: (tensor.shape, tensor.dtype) for name, tensor in params}


def test_packed_broadcast_consumer_callback_is_eager(monkeypatch):
    batches = [[("a", "a-value")], [("b", "b-value")]]
    callbacks = []

    monkeypatch.setattr(
        "nemo_rl.utils.packed_tensor._packed_broadcast_consumer_batches",
        lambda _iterator, _group, _src, **_kwargs: iter(batches),
    )

    result = packed_broadcast_consumer(
        iterator=iter(()),
        group=object(),
        src=0,
        post_unpack_func=callbacks.append,
    )

    assert result is None
    assert callbacks == batches


def test_packed_broadcast_consumer_returns_lazy_flattened_iterator(monkeypatch):
    batches_started = []

    def batches(_iterator, _group, _src, **_kwargs):
        batches_started.append(True)
        yield [("a", "a-value")]
        yield [("b", "b-value")]

    monkeypatch.setattr(
        "nemo_rl.utils.packed_tensor._packed_broadcast_consumer_batches", batches
    )

    result = packed_broadcast_consumer(
        iterator=iter(()),
        group=object(),
        src=0,
        post_unpack_func=None,
        return_iterator=True,
    )

    assert batches_started == []
    assert result is not None
    assert list(result) == [("a", "a-value"), ("b", "b-value")]
    assert batches_started == [True]


def test_packed_broadcast_consumer_closes_abandoned_lazy_batches(monkeypatch):
    class CloseableBatches:
        def __init__(self):
            self.batches = iter([[("a", "a-value"), ("b", "b-value")]])
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.batches)

        def close(self):
            self.closed = True

    batches = CloseableBatches()
    monkeypatch.setattr(
        "nemo_rl.utils.packed_tensor._packed_broadcast_consumer_batches",
        lambda _iterator, _group, _src, **_kwargs: batches,
    )

    result = packed_broadcast_consumer(
        iterator=iter(()),
        group=object(),
        src=0,
        post_unpack_func=None,
        return_iterator=True,
    )

    assert result is not None
    assert next(result) == ("a", "a-value")
    assert batches.closed is False

    result.close()

    assert batches.closed is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("return_iterator", [False, True])
@pytest.mark.parametrize(
    ("producer_num_buffers", "consumer_num_buffers"),
    [(None, None), (2, 1)],
)
def test_packed_broadcast_producer_consumer_roundtrip(
    producer_num_buffers, consumer_num_buffers, return_iterator
):
    """Test that producer and consumer work together correctly."""
    # Create mock parameters
    params = create_mock_model_params()

    # Move params to CUDA
    params_cuda = [(name, tensor.cuda()) for name, tensor in params]

    # Create mock communication group for producer
    producer_group = MockCommunicationGroup()

    # Mock the target size to force packing
    target_size = 2000
    with patch(
        "nemo_rl.utils.packed_tensor.get_target_packed_tensor_size",
        return_value=target_size,
    ):
        # Post-iter function that just returns the tensor
        post_iter_func = lambda x: x[1]

        # Run producer
        packed_broadcast_producer(
            iterator=iter(params_cuda),
            group=producer_group,
            src=0,
            post_iter_func=post_iter_func,
            num_buffers=producer_num_buffers,
        )

        # Now test consumer with the broadcasted tensors
        consumer_group = MockConsumerCommunicationGroup(
            producer_group.broadcasted_tensors
        )

        # Create state dict info for consumer
        state_dict_info = create_mock_state_dict_info(params_cuda)
        for name in ("kv_amax", "transposed.weight"):
            shape, dtype = state_dict_info[name]
            state_dict_info[name] = (list(shape), dtype)

        # Store unpacked tensors
        unpacked_tensors = {}

        def post_unpack_func(tensor_list):
            """Store unpacked tensors for verification."""
            for name, tensor in tensor_list:
                unpacked_tensors[name] = tensor

        # Run consumer
        result = packed_broadcast_consumer(
            iterator=iter(state_dict_info.items()),
            group=consumer_group,
            src=0,
            post_unpack_func=None if return_iterator else post_unpack_func,
            return_iterator=return_iterator,
            num_buffers=consumer_num_buffers,
        )
        if return_iterator:
            assert result is not None
            for name, tensor in result:
                unpacked_tensors[name] = tensor

        # Target is 2000 B; the two 2400 B tensors are isolated in their own
        # batches: [800+40], [2400], [80], [2400], [2+80].
        assert consumer_group.current_index == 5

    # Verify all parameters were unpacked
    assert len(unpacked_tensors) == len(params)

    # Verify each tensor matches the original
    for name, original_tensor in params_cuda:
        assert name in unpacked_tensors
        unpacked = unpacked_tensors[name]

        # Check shape and dtype
        assert unpacked.shape == original_tensor.shape
        assert unpacked.dtype == original_tensor.dtype

        # Check values are close (accounting for floating point precision)
        assert torch.allclose(unpacked, original_tensor, rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_broadcast_single_large_tensor():
    """Test with a single tensor larger than target size."""
    # Create a large tensor
    large_tensor = torch.randn(1000, 1000, dtype=torch.float32).cuda()
    params = [("large_weight", large_tensor)]

    # Create mock communication group
    mock_group = MockCommunicationGroup()

    # Small target size to force the tensor to exceed it
    with patch(
        "nemo_rl.utils.packed_tensor.get_target_packed_tensor_size", return_value=100
    ):
        packed_broadcast_producer(
            iterator=iter(params),
            group=mock_group,
            src=0,
            post_iter_func=lambda x: x[1],
        )

    # Should still broadcast the tensor
    assert mock_group.broadcast_count == 1
    assert len(mock_group.broadcasted_tensors) == 1

    # Verify the size matches the large tensor
    expected_size = large_tensor.numel() * large_tensor.element_size()
    assert mock_group.broadcasted_tensors[0].numel() == expected_size


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_broadcast_isolates_large_tensor_after_small_tensor():
    """An oversized tensor must not force a copy of the preceding prefix."""
    params = [
        ("small_weight", torch.randn(16, dtype=torch.float32).cuda()),
        ("large_weight", torch.randn(100, dtype=torch.float32).cuda()),
    ]
    producer_group = MockCommunicationGroup()

    with patch(
        "nemo_rl.utils.packed_tensor.get_target_packed_tensor_size", return_value=100
    ):
        packed_broadcast_producer(
            iterator=iter(params),
            group=producer_group,
            src=0,
            post_iter_func=lambda x: x[1],
        )

        consumer_group = MockConsumerCommunicationGroup(
            producer_group.broadcasted_tensors
        )
        unpacked_tensors = {}

        def post_unpack_func(tensor_list):
            unpacked_tensors.update(tensor_list)

        packed_broadcast_consumer(
            iterator=iter(create_mock_state_dict_info(params).items()),
            group=consumer_group,
            src=0,
            post_unpack_func=post_unpack_func,
        )

    assert [tensor.numel() for tensor in producer_group.broadcasted_tensors] == [
        params[0][1].nbytes,
        params[1][1].nbytes,
    ]
    for name, original_tensor in params:
        assert torch.equal(unpacked_tensors[name], original_tensor)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_broadcast_legacy_packing_keeps_oversized_tensor_in_prefix_buffer():
    """vLLM's own consumer (Dynamo) packs an oversized tensor with its prefix."""
    params = [
        ("small_weight", torch.randn(16, dtype=torch.float32).cuda()),
        ("large_weight", torch.randn(100, dtype=torch.float32).cuda()),
    ]
    group = MockCommunicationGroup()

    with patch(
        "nemo_rl.utils.packed_tensor.get_target_packed_tensor_size", return_value=100
    ):
        packed_broadcast_producer(
            iterator=iter(params),
            group=group,
            src=0,
            post_iter_func=lambda x: x[1],
            use_legacy_packing=True,
        )

    assert [t.numel() for t in group.broadcasted_tensors] == [
        sum(t.nbytes for _, t in params)
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_broadcast_multiple_batches():
    """Test that tensors are properly batched when exceeding target size."""
    # Create many small tensors
    params = [
        (f"weight_{i}", torch.randn(10, 10, dtype=torch.float32).cuda())
        for i in range(20)
    ]

    # Create mock communication group
    mock_group = MockCommunicationGroup()

    # Small target size to force multiple batches
    with patch(
        "nemo_rl.utils.packed_tensor.get_target_packed_tensor_size", return_value=2000
    ):
        packed_broadcast_producer(
            iterator=iter(params),
            group=mock_group,
            src=0,
            post_iter_func=lambda x: x[1],
        )

    # Should have multiple broadcasts
    assert mock_group.broadcast_count > 1

    # Total size should match sum of all tensors
    total_broadcasted_size = sum(t.numel() for t in mock_group.broadcasted_tensors)
    expected_total_size = sum(t.numel() * t.element_size() for _, t in params)
    assert total_broadcasted_size == expected_total_size


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_broadcast_producer_exports_on_the_callers_stream(monkeypatch):
    """The export and the packing run on the caller's stream, the broadcasts on side streams.

    Tensors made on a side stream cannot reuse the memory the caller's stream
    holds cached. Each broadcast's stream must wait for the caller's stream
    after the export of its buffer, and consecutive buffers alternate side
    streams so that packing one overlaps the broadcast of the one before.
    """
    # Streams are identified by their CUDA handle: torch.cuda.current_stream()
    # returns a fresh Python wrapper on every call.
    events: list = []  # ("export", stream) / ("wait", waiting, waited) / ("broadcast", stream)

    real_wait_stream = torch.cuda.Stream.wait_stream

    def wait_stream(self, stream):
        events.append(("wait", self.cuda_stream, stream.cuda_stream))
        return real_wait_stream(self, stream)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", wait_stream)

    params = [(name, t.cuda()) for name, t in create_mock_model_params()]

    def exported():
        for item in params:
            events.append(("export", torch.cuda.current_stream().cuda_stream))
            yield item

    class _Group:
        def broadcast(self, tensor, src):
            events.append(("broadcast", torch.cuda.current_stream().cuda_stream))

    caller = torch.cuda.current_stream().cuda_stream
    with patch(
        "nemo_rl.utils.packed_tensor.get_target_packed_tensor_size",
        return_value=2000,
    ):
        packed_broadcast_producer(
            iterator=exported(),
            group=_Group(),
            src=0,
            post_iter_func=lambda x: x[1],
            num_buffers=2,
        )

    assert {e[1] for e in events if e[0] == "export"} == {caller}
    broadcasts = [i for i, e in enumerate(events) if e[0] == "broadcast"]
    assert len(broadcasts) >= 3, "need at least one buffer reuse to be meaningful"
    previous_stream = None
    for b in broadcasts:
        stream = events[b][1]
        assert stream != caller, "a broadcast ran on the caller's stream"
        assert stream != previous_stream, "buffers must alternate streams"
        previous_stream = stream
        last_export = max(i for i, e in enumerate(events[:b]) if e[0] == "export")
        assert ("wait", stream, caller) in events[last_export:b], (
            "a broadcast's stream did not wait for the caller's stream after the "
            "export of its buffer"
        )


class SourcedGroup:
    """One rank of a refit group; every broadcast reads what its sender sent.

    Ranks run one after another and share ``sent``, the buffer of each
    broadcast keyed by its position, recorded by the rank that sends it. A
    receiving rank gets that buffer if its sender has already run.
    """

    def __init__(self, rank, sent):
        self.rank = rank
        self.sent = sent
        self.calls = []

    def broadcast(self, tensor, src):
        position = len(self.calls)
        self.calls.append((src, tensor.numel()))
        if self.rank == src:
            self.sent[position] = (src, tensor.clone())
        elif position in self.sent:
            sender, sent = self.sent[position]
            assert sender == src
            tensor.copy_(sent)


def owned_params(params, sources, rank):
    """The params as a rank exports them: a meta tensor where another rank sends."""
    for (name, tensor), source in zip(params, sources):
        yield name, tensor if source == rank else tensor.to("meta")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_broadcast_sources_roundtrip():
    """Tensors sent by several ranks arrive bitwise equal and in order.

    A buffer holds the tensors of one sender, and every rank, sender or not,
    makes the same broadcasts with the same sizes and senders.
    """
    params = [(name, tensor.cuda()) for name, tensor in create_mock_model_params()]
    sources = [0, 1, 1, 2, 0, 2, 2]
    sent = {}
    producers = [SourcedGroup(rank, sent) for rank in range(3)]
    consumer_group = SourcedGroup(3, sent)
    unpacked = []
    with patch(
        "nemo_rl.utils.packed_tensor.get_target_packed_tensor_size",
        return_value=2000,
    ):
        for group in producers:
            packed_broadcast_producer(
                iterator=owned_params(params, sources, group.rank),
                group=group,
                src=0,
                post_iter_func=lambda x: x[1],
                sources=sources,
            )
        packed_broadcast_consumer(
            iterator=iter(create_mock_state_dict_info(params).items()),
            group=consumer_group,
            src=0,
            post_unpack_func=unpacked.extend,
            sourced=True,
        )

    # The sources, then buffers of [800], [40], [2400], [80], [2400], [2+80] bytes.
    assert consumer_group.calls == [
        (0, len(sources)),
        (0, 800),
        (1, 40),
        (1, 2400),
        (2, 80),
        (0, 2400),
        (2, 82),
    ]
    assert all(group.calls == consumer_group.calls for group in producers)
    assert [name for name, _ in unpacked] == [name for name, _ in params]
    for (_, received), (_, original) in zip(unpacked, params):
        assert received.dtype == original.dtype
        assert torch.equal(received, original)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_packed_broadcast_producer_rejects_sources_that_differ_from_src():
    params = [(name, tensor.cuda()) for name, tensor in create_mock_model_params()]
    sources = [0] * len(params)
    sent = {}
    packed_broadcast_producer(
        iterator=iter(params),
        group=SourcedGroup(0, sent),
        src=0,
        post_iter_func=lambda x: x[1],
        buffer_size_bytes=2000,
        sources=sources,
    )

    with pytest.raises(ValueError, match="names other senders"):
        packed_broadcast_producer(
            iterator=iter(params),
            group=SourcedGroup(1, sent),
            src=0,
            post_iter_func=lambda x: x[1],
            buffer_size_bytes=2000,
            sources=[1] + sources[1:],
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize(
    ("num_sources", "message"), [(6, "more tensors"), (8, "fewer tensors")]
)
def test_packed_broadcast_producer_rejects_a_source_count_that_differs(
    num_sources, message
):
    params = [(name, tensor.cuda()) for name, tensor in create_mock_model_params()]
    with pytest.raises(ValueError, match=message):
        packed_broadcast_producer(
            iterator=iter(params),
            group=SourcedGroup(0, {}),
            src=0,
            post_iter_func=lambda x: x[1],
            buffer_size_bytes=2000,
            sources=[0] * num_sources,
        )
