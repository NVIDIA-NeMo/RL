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

"""Distributed functional coverage for NeMo-RL's Nemotron Omni contract."""

import copy
import functools
import gc
import os
from dataclasses import fields
from unittest.mock import patch

import pytest
import torch

# This module is collected by every unit-test shard, including lanes that do
# not install the Megatron-Bridge extra. Skip at collection time there instead
# of turning an unrelated shard into an import error.
pytest.importorskip("megatron.core")
pytest.importorskip("megatron.bridge")

from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_config import (
    NemotronOmniModelConfig,
)
from megatron.bridge.conversion.model_builder import build_distributed_models
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core import dist_checkpointing, parallel_state  # noqa: E402
from megatron.core.distributed import DistributedDataParallelConfig  # noqa: E402
from megatron.core.tensor_parallel.random import (  # noqa: E402
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.enums import AttnBackend  # noqa: E402

from nemo_rl.data.multimodal_utils import PackedTensor  # noqa: E402
from nemo_rl.distributed.batched_data_dict import BatchedDataDict  # noqa: E402
from nemo_rl.distributed.model_utils import (  # noqa: E402
    from_parallel_logits_to_logprobs_packed_sequences,
)
from nemo_rl.models.megatron.data import (  # noqa: E402
    get_microbatch_iterator,
    process_microbatch,
)
from nemo_rl.models.megatron.train import (  # noqa: E402
    LogprobsPostProcessor,
    megatron_forward_backward,
)
from nemo_rl.utils.sequence_lengths import to_cpu_int_tuple

pytestmark = pytest.mark.mcore

_IMAGE_TOKEN_ID = 18


def _tiny_omni_config(**overrides):
    transformer_values = dict(
        num_layers=1,
        hidden_size=128,
        ffn_hidden_size=256,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=32,
        mamba_num_heads=4,
        mamba_head_dim=32,
        mamba_num_groups=2,
        mamba_state_dim=16,
        use_cpu_initialization=False,
        gradient_accumulation_fusion=False,
        flash_attention_version=2,
    )
    transformer_fields = {item.name for item in fields(TransformerConfig)}
    transformer_values.update(
        {key: value for key, value in overrides.items() if key in transformer_fields}
    )
    model_values = dict(
        vocab_size=128,
        seq_length=32,
        image_token_index=_IMAGE_TOKEN_ID,
        dynamic_resolution=True,
        use_vision_backbone_fp8_arch=False,
        vision_proj_ffn_hidden_size=256,
        hybrid_layer_pattern="M",
        has_sound=False,
    )
    model_values.update(
        {
            key: value
            for key, value in overrides.items()
            if key not in transformer_fields
        }
    )
    pattern = model_values["hybrid_layer_pattern"]
    transformer_values["num_layers"] = len(pattern.replace("|", ""))
    return NemotronOmniModelConfig(
        transformer=TransformerConfig(**transformer_values), **model_values
    )


def _tiny_vision_config(settings, language_cfg):
    vision_cfg = copy.deepcopy(language_cfg)
    vision_cfg.sequence_parallel = False
    vision_cfg.context_parallel_size = 1
    vision_cfg.tp_comm_overlap = False
    vision_cfg.recompute_granularity = None
    vision_cfg.recompute_method = None
    vision_cfg.recompute_num_layers = None
    vision_cfg.mtp_num_layers = None
    vision_cfg.num_layers = 1
    vision_cfg.pipeline_model_parallel_size = 1
    vision_cfg.num_attention_heads = 4
    vision_cfg.add_bias_linear = True
    vision_cfg.add_qkv_bias = True
    vision_cfg.hidden_size = 128
    vision_cfg.ffn_hidden_size = 256
    vision_cfg.gated_linear_unit = False
    vision_cfg.kv_channels = 32
    vision_cfg.num_query_groups = 4
    vision_cfg.normalization = "LayerNorm"
    vision_cfg.qk_layernorm = False
    vision_cfg.layernorm_epsilon = 1e-6
    vision_cfg.class_token_len = 10
    return vision_cfg


def _build_distributed_model(
    *,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    context_parallel_size: int = 2,
    sequence_parallel: bool = False,
    language_layer_pattern: str = "M",
    attention_backend: AttnBackend | None = None,
    mtp_num_layers: int | None = None,
    mtp_hybrid_override_pattern: str | None = None,
):
    if parallel_state.model_parallel_is_initialized():
        parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tensor_parallel_size,
        pipeline_model_parallel_size=pipeline_parallel_size,
        context_parallel_size=context_parallel_size,
    )
    torch.manual_seed(123)
    model_parallel_cuda_manual_seed(123)

    provider_kwargs = {
        "freeze_language_model": True,
        "tensor_model_parallel_size": tensor_parallel_size,
        "pipeline_model_parallel_size": pipeline_parallel_size,
        "context_parallel_size": context_parallel_size,
        "sequence_parallel": sequence_parallel,
        "hybrid_layer_pattern": "|".join(
            language_layer_pattern for _ in range(pipeline_parallel_size)
        ),
    }
    if attention_backend is not None:
        provider_kwargs["attention_backend"] = attention_backend
    if mtp_num_layers is not None:
        provider_kwargs["mtp_num_layers"] = mtp_num_layers
        provider_kwargs["mtp_hybrid_override_pattern"] = mtp_hybrid_override_pattern
    provider = _tiny_omni_config(
        **provider_kwargs,
    )
    provider.finalize()
    with patch(
        "megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_builder._make_omni_vision_config",
        _tiny_vision_config,
    ):
        models = build_distributed_models(
            provider,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ddp_config=DistributedDataParallelConfig(
                grad_reduce_in_fp32=True,
                overlap_grad_reduce=False,
                use_distributed_optimizer=False,
                check_for_nan_in_grad=True,
            ),
            wrap_with_ddp=True,
            mixed_precision_wrapper=None,
        )
    assert len(models) == 1
    return models[0]


def _expanded_fixture(device: torch.device):
    input_ids = torch.tensor(
        [
            [7, 21, 18, 18, 22, 9, 10, 0],
            [11, 21, 18, 22, 12, 0, 0, 0],
        ],
        dtype=torch.long,
        device=device,
    )
    lengths = torch.tensor([7, 5], dtype=torch.long, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(2026)
    images = torch.randn(2, 3, 32, 64, generator=generator, device=device)
    images[1, :, :, 32:] = 0
    image_sizes = torch.tensor([[32, 64], [32, 32]], dtype=torch.int32, device=device)
    return input_ids, lengths, images, image_sizes


def _forward(model):
    device = torch.device("cuda", torch.cuda.current_device())
    input_ids, lengths, images, image_sizes = _expanded_fixture(device)
    processed = process_microbatch(
        {"input_ids": input_ids, "input_lengths": lengths},
        seq_length_key="input_lengths",
        pad_individual_seqs_to_multiple_of=4,
        pack_sequences=True,
        model_slices_context_parallel_inputs=True,
    )
    output = model(
        input_ids=processed.input_ids_cp_sharded,
        attention_mask=processed.attention_mask,
        packed_seq_params=processed.packed_seq_params,
        pixel_values=images,
        imgs_sizes=image_sizes,
    )
    logprobs = from_parallel_logits_to_logprobs_packed_sequences(
        output,
        target=processed.input_ids,
        cu_seqlens_padded=to_cpu_int_tuple(processed.cu_seqlens_padded),
        unpacked_seqlen=input_ids.shape[1],
        vocab_start_index=parallel_state.get_tensor_model_parallel_rank()
        * output.shape[-1],
        vocab_end_index=(parallel_state.get_tensor_model_parallel_rank() + 1)
        * output.shape[-1],
        group=parallel_state.get_tensor_model_parallel_group(),
        inference_only=False,
        cp_group=parallel_state.get_context_parallel_group(),
    )
    prediction_mask = torch.arange(input_ids.shape[1] - 1, device=device).unsqueeze(
        0
    ) < (lengths - 1).unsqueeze(1)
    loss = -(logprobs * prediction_mask).sum() / prediction_mask.sum()
    return loss, output, logprobs, processed


def _deduplicated_expanded_fixture(device: torch.device):
    """Build equivalent flag-off/on media for two repeated logical rows."""
    input_ids = torch.tensor(
        [
            [7, 21, 18, 18, 22, 9, 10, 0],
            [7, 21, 18, 18, 22, 9, 10, 0],
        ],
        dtype=torch.long,
        device=device,
    )
    lengths = torch.tensor([7, 7], dtype=torch.long, device=device)
    generator = torch.Generator(device=device)
    generator.manual_seed(2026)
    image = torch.randn(1, 3, 32, 64, generator=generator, device=device)
    image_size = torch.tensor([[32, 64]], dtype=torch.int32, device=device)

    flag_off = BatchedDataDict(
        {
            "pixel_values": PackedTensor(
                [image.clone(), image.clone()],
                dim_to_pack=0,
                preprocess_mode="patchify",
                preprocess_kwargs={"patch_dim": 16},
            ),
            "imgs_sizes": PackedTensor(
                [image_size.clone(), image_size.clone()],
                dim_to_pack=0,
            ),
        }
    )
    pixel_row = PackedTensor(
        image,
        dim_to_pack=0,
        preprocess_mode="patchify",
        preprocess_kwargs={"patch_dim": 16},
    ).enable_deduplication()
    image_size_row = PackedTensor(
        image_size,
        dim_to_pack=0,
    ).enable_deduplication()
    flag_on = BatchedDataDict(
        {
            "pixel_values": PackedTensor.concat([pixel_row] * 2),
            "imgs_sizes": PackedTensor.concat([image_size_row] * 2),
        }
    )
    return input_ids, lengths, flag_off, flag_on


def _forward_dedup_fixture(model, data: BatchedDataDict):
    device = torch.device("cuda", torch.cuda.current_device())
    input_ids, lengths, _, _ = _deduplicated_expanded_fixture(device)
    processed = process_microbatch(
        {"input_ids": input_ids, "input_lengths": lengths},
        seq_length_key="input_lengths",
        pad_individual_seqs_to_multiple_of=4,
        pack_sequences=True,
        model_slices_context_parallel_inputs=True,
    )
    multimodal_data = data.get_multimodal_dict(
        as_tensors=True,
        device=device,
    )
    output = model(
        input_ids=processed.input_ids_cp_sharded,
        attention_mask=processed.attention_mask,
        packed_seq_params=processed.packed_seq_params,
        **multimodal_data,
    )
    logprobs = from_parallel_logits_to_logprobs_packed_sequences(
        output,
        target=processed.input_ids,
        cu_seqlens_padded=to_cpu_int_tuple(processed.cu_seqlens_padded),
        unpacked_seqlen=input_ids.shape[1],
        vocab_start_index=0,
        vocab_end_index=output.shape[-1],
        group=parallel_state.get_tensor_model_parallel_group(),
        inference_only=False,
        cp_group=parallel_state.get_context_parallel_group(),
    )
    prediction_mask = torch.arange(input_ids.shape[1] - 1, device=device).unsqueeze(
        0
    ) < (lengths - 1).unsqueeze(1)
    loss = -(logprobs * prediction_mask).sum() / prediction_mask.sum()
    return loss, logprobs, multimodal_data


def _run_cp2_dedup_parity(rank: int, world_size: int) -> None:
    assert world_size == 2
    model = _build_distributed_model()
    model.eval()
    device = torch.device("cuda", torch.cuda.current_device())
    _, _, flag_off, flag_on = _deduplicated_expanded_fixture(device)

    assert len(flag_off["pixel_values"].tensors) == 2
    assert len(flag_on["pixel_values"].tensors) == 1
    assert len(flag_on["pixel_values"]) == 2

    model.zero_grad_buffer()
    off_loss, off_logprobs, off_media = _forward_dedup_fixture(model, flag_off)
    off_loss.backward()
    model.finish_grad_sync()
    off_gradients = {
        name: parameter.main_grad.detach().clone()
        for name, parameter in model.module.named_parameters()
        if parameter.requires_grad
    }

    model.zero_grad_buffer()
    on_loss, on_logprobs, on_media = _forward_dedup_fixture(model, flag_on)
    on_loss.backward()
    model.finish_grad_sync()
    on_gradients = {
        name: parameter.main_grad.detach().clone()
        for name, parameter in model.module.named_parameters()
        if parameter.requires_grad
    }

    assert off_media.keys() == on_media.keys()
    for key in off_media:
        torch.testing.assert_close(off_media[key], on_media[key], rtol=0, atol=0)
    torch.testing.assert_close(off_logprobs, on_logprobs, rtol=0, atol=0)
    torch.testing.assert_close(off_loss, on_loss, rtol=0, atol=0)
    assert off_gradients.keys() == on_gradients.keys()
    for name in off_gradients:
        torch.testing.assert_close(
            off_gradients[name],
            on_gradients[name],
            rtol=0,
            atol=0,
        )

    if rank == 0:
        print(
            "NEMOTRON_OMNI_CP2_MULTIMODAL_DEDUP_PARITY "
            f"loss={on_loss.item():.8f} physical_rows=1 logical_rows=2",
            flush=True,
        )

    del model, off_loss, on_loss, off_logprobs, on_logprobs
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    parallel_state.destroy_model_parallel()


def _run_training_checkpoint_roundtrip(
    rank: int,
    world_size: int,
    *,
    checkpoint_dir: str,
) -> None:
    assert world_size == 2
    model = _build_distributed_model()
    model.train()
    model.zero_grad_buffer()

    loss, output, _, _ = _forward(model)
    loss.backward()
    model.finish_grad_sync()

    core_model = model.module
    gradients = {}
    before_update = {}
    optimizer_parameters = []
    for name, parameter in core_model.named_parameters():
        if not parameter.requires_grad:
            continue
        assert name.startswith(("vision_model.", "vision_projection."))
        assert hasattr(parameter, "main_grad")
        assert torch.isfinite(parameter.main_grad).all()
        rank_zero_gradient = parameter.main_grad.detach().clone()
        torch.distributed.broadcast(rank_zero_gradient, src=0)
        torch.testing.assert_close(
            parameter.main_grad, rank_zero_gradient, rtol=0, atol=0
        )
        gradients[name] = parameter.main_grad
        before_update[name] = parameter.detach().clone()
        parameter.grad = parameter.main_grad.to(parameter.dtype).clone()
        optimizer_parameters.append(parameter)
    assert gradients

    optimizer = torch.optim.SGD(optimizer_parameters, lr=1.0)
    optimizer.step()
    changed = {
        name
        for name, parameter in core_model.named_parameters()
        if name in before_update and not torch.equal(parameter, before_update[name])
    }
    assert any(name.startswith("vision_model.") for name in changed)
    assert any(name.startswith("vision_projection.") for name in changed)

    model.eval()
    with torch.no_grad():
        _, post_update_output, _, _ = _forward(model)
    post_update_output = post_update_output.detach().clone()

    metadata = {
        "dp_cp_group": parallel_state.get_data_parallel_group(
            with_context_parallel=True
        )
    }
    sharded_state = core_model.sharded_state_dict(metadata=metadata)
    assert changed <= sharded_state.keys()
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
    torch.distributed.barrier()
    dist_checkpointing.save({"model": sharded_state}, checkpoint_dir)

    provider = _tiny_omni_config(
        freeze_language_model=True,
        tensor_model_parallel_size=1,
        context_parallel_size=2,
        sequence_parallel=False,
    )
    provider.finalize()
    with patch(
        "megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_builder._make_omni_vision_config",
        _tiny_vision_config,
    ):
        restored_model = (
            provider.get_builder_cls()(provider)
            .build_model(
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            .cuda()
            .eval()
        )
    restore_template = restored_model.sharded_state_dict(metadata=metadata)
    loaded_state = dist_checkpointing.load({"model": restore_template}, checkpoint_dir)
    incompatible = restored_model.load_state_dict(loaded_state["model"])
    assert not incompatible.missing_keys
    assert not incompatible.unexpected_keys

    restored_parameters = dict(restored_model.named_parameters())
    original_parameters = dict(core_model.named_parameters())
    for name in changed:
        torch.testing.assert_close(
            restored_parameters[name], original_parameters[name], rtol=0, atol=0
        )
    with torch.no_grad():
        _, restored_output, _, _ = _forward(restored_model)
    torch.testing.assert_close(restored_output, post_update_output, rtol=0, atol=0)

    if rank == 0:
        print(
            "NEMOTRON_OMNI_CP2_DCP_ROUNDTRIP "
            f"loss={loss.item():.8f} changed_tensors={len(changed)} "
            "post_restore_max_logit_abs_diff=0.00000000",
            flush=True,
        )

    del output, post_update_output, restored_output, optimizer, model
    del core_model, restored_model
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    parallel_state.destroy_model_parallel()


def test_nemotron_omni_cp2_training_and_checkpoint_roundtrip(
    distributed_test_runner,
    tmp_path,
):
    test_fn = functools.partial(
        _run_training_checkpoint_roundtrip,
        checkpoint_dir=str(tmp_path / "nemotron_omni_cp2_dcp"),
    )
    distributed_test_runner(test_fn, world_size=2)


def test_nemotron_omni_cp2_multimodal_dedup_parity(distributed_test_runner):
    distributed_test_runner(_run_cp2_dedup_parity, world_size=2)


def _run_parallel_forward_contract(
    rank: int,
    world_size: int,
    *,
    tensor_parallel_size: int,
    context_parallel_size: int,
) -> None:
    assert world_size == tensor_parallel_size * context_parallel_size
    model = _build_distributed_model(
        tensor_parallel_size=tensor_parallel_size,
        context_parallel_size=context_parallel_size,
        sequence_parallel=True,
    )
    model.eval()

    with torch.no_grad():
        loss, output, logprobs, _ = _forward(model)

    assert torch.isfinite(loss)
    assert torch.isfinite(output).all()
    assert torch.isfinite(logprobs).all()
    assert logprobs.shape == (2, 7)

    reference = logprobs.clone()
    torch.distributed.broadcast(reference, src=0)
    torch.testing.assert_close(logprobs, reference, rtol=0, atol=0)

    del model, output, logprobs
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    parallel_state.destroy_model_parallel()


@pytest.mark.parametrize(
    ("tensor_parallel_size", "context_parallel_size", "world_size"),
    [
        pytest.param(2, 1, 2, id="tp2-sp"),
        pytest.param(2, 2, 4, id="tp2-cp2-sp"),
    ],
)
def test_nemotron_omni_parallel_forward_and_logprob_contract(
    distributed_test_runner,
    tensor_parallel_size,
    context_parallel_size,
    world_size,
):
    test_fn = functools.partial(
        _run_parallel_forward_contract,
        tensor_parallel_size=tensor_parallel_size,
        context_parallel_size=context_parallel_size,
    )
    distributed_test_runner(test_fn, world_size=world_size)


def _run_padded_multirow_attention_contract(rank: int, world_size: int) -> None:
    assert world_size == 2
    for variable in ("NVTE_FUSED_ATTN", "NVTE_FLASH_ATTN", "NVTE_UNFUSED_ATTN"):
        os.environ.pop(variable, None)
    model = _build_distributed_model(
        context_parallel_size=2,
        language_layer_pattern="*",
        attention_backend=AttnBackend.auto,
    )
    model.train()
    model.zero_grad_buffer()

    loss, output, logprobs, processed = _forward(model)
    packed_seq_params = processed.packed_seq_params
    assert packed_seq_params.qkv_format == "thd"
    torch.testing.assert_close(
        packed_seq_params.cu_seqlens_q,
        torch.tensor([0, 7, 12], dtype=torch.int32, device=output.device),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        packed_seq_params.cu_seqlens_q_padded,
        torch.tensor([0, 8, 16], dtype=torch.int32, device=output.device),
        rtol=0,
        atol=0,
    )
    assert torch.isfinite(loss)
    assert torch.isfinite(output).all()
    assert torch.isfinite(logprobs).all()

    loss.backward()
    model.finish_grad_sync()
    trainable_gradients = [
        parameter.main_grad
        for parameter in model.module.parameters()
        if parameter.requires_grad and hasattr(parameter, "main_grad")
    ]
    assert trainable_gradients
    assert all(torch.isfinite(gradient).all() for gradient in trainable_gradients)

    del model, output, logprobs
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    parallel_state.destroy_model_parallel()


def test_nemotron_omni_padded_multirow_attention_forward_backward(
    distributed_test_runner,
):
    distributed_test_runner(_run_padded_multirow_attention_contract, world_size=2)


def _run_pipeline_forward_contract(rank: int, world_size: int) -> None:
    assert world_size == 2
    model = _build_distributed_model(
        pipeline_parallel_size=2,
        context_parallel_size=1,
    )
    model.eval()

    device = torch.device("cuda", torch.cuda.current_device())
    input_ids, lengths, images, image_sizes = _expanded_fixture(device)
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": lengths,
            "pixel_values": PackedTensor(
                [images[0:1], images[1:2]],
                dim_to_pack=0,
            ),
            "imgs_sizes": PackedTensor(
                [image_sizes[0:1], image_sizes[1:2]],
                dim_to_pack=0,
            ),
        }
    )
    data.micro_batch_indices = [[[0, 2]]]
    data.micro_batch_lengths = [[int(lengths.sum().item())]]
    cfg = {
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": True},
        "make_sequence_length_divisible_by": 1,
        "megatron_cfg": {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 2,
            "context_parallel_size": 1,
            "sequence_parallel": False,
        },
    }
    (
        data_iterator,
        num_microbatches,
        micro_batch_size,
        _,
        padded_seq_length,
    ) = get_microbatch_iterator(
        data,
        cfg,
        mbs=2,
        straggler_timer=None,
        model_slices_context_parallel_inputs=True,
    )

    results = megatron_forward_backward(
        model=model,
        data_iterator=data_iterator,
        num_microbatches=num_microbatches,
        seq_length=padded_seq_length,
        mbs=micro_batch_size,
        post_processing_fn=LogprobsPostProcessor(cfg),
        forward_only=True,
    )

    if parallel_state.is_pipeline_last_stage():
        assert len(results) == num_microbatches
        for result in results:
            assert torch.isfinite(result["logprobs"]).all()
            assert result["logprobs"].shape == input_ids.shape
    else:
        assert results == []

    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    parallel_state.destroy_model_parallel()


def test_nemotron_omni_pp2_scheduled_forward_contract(distributed_test_runner):
    distributed_test_runner(_run_pipeline_forward_contract, world_size=2)


def _run_mtp_multimodal_forward_contract(rank: int, world_size: int) -> None:
    """Multimodal batch through the NeMo-RL forward with an MTP-enabled hybrid LM.

    HybridModel asserts position_ids are present whenever its MTP block runs.
    The worker builds them for caller-packed models, and model_forward must keep
    them on multimodal batches for this model instead of dropping them.
    """
    assert world_size == 2
    model = _build_distributed_model(
        context_parallel_size=2,
        mtp_num_layers=1,
        mtp_hybrid_override_pattern="M",
    )
    model.eval()

    device = torch.device("cuda", torch.cuda.current_device())
    input_ids, lengths, images, image_sizes = _expanded_fixture(device)
    data = BatchedDataDict(
        {
            "input_ids": input_ids,
            "input_lengths": lengths,
            "pixel_values": PackedTensor(
                [images[0:1], images[1:2]],
                dim_to_pack=0,
            ),
            "imgs_sizes": PackedTensor(
                [image_sizes[0:1], image_sizes[1:2]],
                dim_to_pack=0,
            ),
        }
    )
    data.micro_batch_indices = [[[0, 2]]]
    data.micro_batch_lengths = [[int(lengths.sum().item())]]
    cfg = {
        "dynamic_batching": {"enabled": False},
        "sequence_packing": {"enabled": True},
        "make_sequence_length_divisible_by": 4,
        "megatron_cfg": {
            "tensor_model_parallel_size": 1,
            "pipeline_model_parallel_size": 1,
            "context_parallel_size": 2,
            "sequence_parallel": False,
            "mtp_num_layers": 1,
        },
    }
    (
        data_iterator,
        num_microbatches,
        micro_batch_size,
        _,
        padded_seq_length,
    ) = get_microbatch_iterator(
        data,
        cfg,
        mbs=2,
        straggler_timer=None,
        model_slices_context_parallel_inputs=True,
        mtp_enabled=True,
    )

    with torch.no_grad():
        results = megatron_forward_backward(
            model=model,
            data_iterator=data_iterator,
            num_microbatches=num_microbatches,
            seq_length=padded_seq_length,
            mbs=micro_batch_size,
            post_processing_fn=LogprobsPostProcessor(cfg),
            forward_only=True,
            model_slices_context_parallel_inputs=True,
        )

    assert len(results) == num_microbatches
    for result in results:
        assert torch.isfinite(result["logprobs"]).all()
        assert result["logprobs"].shape == input_ids.shape

    del model, results
    gc.collect()
    torch.cuda.empty_cache()
    torch.distributed.barrier()
    parallel_state.destroy_model_parallel()


def test_nemotron_omni_cp2_mtp_multimodal_logprob_forward(distributed_test_runner):
    distributed_test_runner(_run_mtp_multimodal_forward_contract, world_size=2)
