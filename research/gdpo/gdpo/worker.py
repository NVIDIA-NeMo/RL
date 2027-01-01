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
"""Automodel policy-worker extension for GDPO."""

import warnings
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from typing import Any, Optional

import ray
import torch
from torch.distributed.tensor import DTensor

from gdpo import (
    SdmcElboEstimator,
    accumulate_elbo_logprobs,
    denoise_config_from_generation,
    make_dllm_mask_seeds,
    masked_diffusion_config_from_policy,
    resolve_mask_id,
)
from gdpo.denoise import (
    block_denoise,
    build_canvas,
    context_capped_generation_lengths,
    sync_generation_width,
    unpack_generations,
)
from gdpo.train_gdpo import gdpo_forward_backward
from nemo_rl.algorithms.loss.interfaces import LossFunction
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.models.automodel.data import ProcessedMicrobatch
from nemo_rl.models.automodel.train import (
    LogprobsPostProcessor,
    LossPostProcessor,
    forward_with_post_processing_fn,
    prepare_model_forward,
)
from nemo_rl.models.generation.interfaces import (
    GenerationDatumSpec,
    GenerationOutputSpec,
    verify_right_padding,
)
from nemo_rl.models.policy.utils import get_runtime_env_for_policy_worker
from nemo_rl.models.policy.workers.automodel_policy_worker import (
    AutomodelPolicyWorkerImpl,
)


def _elbo_loss_input(
    logits: torch.Tensor,
    data: BatchedDataDict[Any],
    loss_fn: Any,
    *,
    shift_labels: bool,
    **kwargs: Any,
) -> tuple[dict[str, Any], BatchedDataDict[Any]]:
    """Hand the per-position ELBO, already accumulated over quadrature points, to the loss."""
    return {
        "next_token_logprobs": logits.to(torch.float32),
        "shift_labels": shift_labels,
    }, data


@ray.remote(
    runtime_env=get_runtime_env_for_policy_worker("automodel_policy_worker")
)  # pragma: no cover
class AutomodelGDPOPolicyWorker(AutomodelPolicyWorkerImpl):
    """Automodel policy worker with SDMC scoring and block denoising."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.diffusion_cfg = masked_diffusion_config_from_policy(self.cfg)
        if self.diffusion_cfg is None:
            raise ValueError(
                "AutomodelGDPOPolicyWorker requires policy.masked_diffusion.enabled=true"
            )
        generation_cfg = self.cfg["generation"]
        assert generation_cfg is not None
        self.denoise_cfg = denoise_config_from_generation(generation_cfg)
        self.elbo_estimator = SdmcElboEstimator(
            self.diffusion_cfg.likelihood,
            resolve_mask_id(self.diffusion_cfg, self.model_config),
        )

        # Which policy update's masks to score with. The trainer's own
        # get_logprobs call scores the first update.
        self._iteration = 0

    def train(
        self,
        data: BatchedDataDict[Any],
        loss_fn: LossFunction,
        eval_mode: bool = False,
        gbs: Optional[int] = None,
        mbs: Optional[int] = None,
        check_dim_skip_keys: Optional[Iterable[str]] = None,
    ) -> dict[str, Any]:
        """Run every policy update on one rollout batch; return the last one's metrics.

        The importance ratio compares two ELBOs, so both must use the same masks.
        The old policy is therefore scored under each update's masks up front,
        while its weights are still in place.
        """
        base_train = partial(
            super().train,
            loss_fn=loss_fn,
            eval_mode=eval_mode,
            gbs=gbs,
            mbs=mbs,
            check_dim_skip_keys=check_dim_skip_keys,
        )
        num_iterations = self.diffusion_cfg.num_iterations
        if eval_mode or num_iterations == 1:
            return base_train(data)

        prev_logprobs = [data["prev_logprobs"]]
        try:
            for iteration in range(1, num_iterations):
                self._iteration = iteration
                prev_logprobs.append(self.get_logprobs(data)["logprobs"])
            for iteration in range(num_iterations):
                self._iteration = iteration
                data["prev_logprobs"] = prev_logprobs[iteration]
                metrics = base_train(data)
        finally:
            self._iteration = 0
        return metrics

    def _make_loss_post_processor(
        self, loss_fn: LossFunction, *, draft_runtime: Optional[Any]
    ) -> LossPostProcessor:
        return super()._make_loss_post_processor(
            loss_fn,
            draft_runtime=draft_runtime,
            prepare_fn=partial(
                _elbo_loss_input, shift_labels=self.diffusion_cfg.shift_labels
            ),
        )

    def _make_logprobs_post_processor(self) -> LogprobsPostProcessor:
        return LogprobsPostProcessor(
            cfg=self.cfg,
            enable_seq_packing=self.enable_seq_packing,
            sampling_params=self.sampling_params,
            shift_labels=self.diffusion_cfg.shift_labels,
        )

    def _forward_backward(
        self,
        data_iterator: Iterator[ProcessedMicrobatch],
        loss_post_processor: LossPostProcessor,
        *,
        forward_only: bool,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
        sequence_dim: int,
        num_global_batches: int,
        num_valid_microbatches: int,
        on_microbatch_start: Callable[[int], None],
    ) -> list[tuple[Any, dict[str, Any]]]:
        return gdpo_forward_backward(
            data_iterator=data_iterator,
            post_processing_fn=loss_post_processor,
            elbo_scorer=partial(
                self._gdpo_elbo_logprobs,
                post_processing_fn=self._make_logprobs_post_processor(),
                sequence_dim=sequence_dim,
            ),
            forward_only=forward_only,
            global_valid_seqs=global_valid_seqs,
            global_valid_toks=global_valid_toks,
            sequence_dim=sequence_dim,
            dp_size=self.dp_size,
            cp_size=self.cp_size,
            num_global_batches=num_global_batches,
            num_valid_microbatches=num_valid_microbatches,
            on_microbatch_start=on_microbatch_start,
        )

    def _gdpo_elbo_logprobs(
        self,
        processed_mb: ProcessedMicrobatch,
        *,
        post_processing_fn: LogprobsPostProcessor,
        sequence_dim: int,
    ) -> torch.Tensor:
        """Score one microbatch by its SDMC ELBO, one forward per mask point."""
        processed_inputs = processed_mb.processed_inputs
        clean_input_ids = processed_inputs.input_ids
        completion_mask = (
            processed_mb.data_dict["token_mask"].to(clean_input_ids.device).bool()
        )
        seed = make_dllm_mask_seeds(clean_input_ids, self._iteration)

        def score_fn(
            masked_input_ids: torch.Tensor, target_ids: torch.Tensor
        ) -> torch.Tensor:
            processed_inputs.input_ids = masked_input_ids
            processed_inputs.target_ids = target_ids
            try:
                # Built inside score_fn, after the masked ids are swapped in:
                # prepare_model_forward snapshots processed_inputs, so hoisting
                # it would score every quadrature point against the clean
                # sequence instead of its own masked view.
                prepared = prepare_model_forward(
                    self.model,
                    processed_inputs,
                    device_mesh=self.device_mesh,
                    cp_size=self.cp_size,
                    padding_token_id=self.tokenizer.pad_token_id or 0,
                    allow_flash_attn_args=self.allow_flash_attn_args,
                )
                with prepared.model_context_factory(), self._autocast_context():
                    logprobs, _metrics, _ = forward_with_post_processing_fn(
                        model=self.model,
                        prepared=prepared,
                        post_processing_fn=post_processing_fn,
                        processed_mb=processed_mb,
                        sampling_params=self.sampling_params,
                        sequence_dim=sequence_dim,
                    )
            finally:
                processed_inputs.input_ids = clean_input_ids
                processed_inputs.target_ids = None
            return logprobs

        return accumulate_elbo_logprobs(
            self.elbo_estimator,
            input_ids=clean_input_ids,
            completion_mask=completion_mask,
            seed=seed,
            score_fn=score_fn,
        )

    def _logprobs_for_microbatch(
        self,
        processed_mb: ProcessedMicrobatch,
        post_processing_fn: LogprobsPostProcessor,
        *,
        sequence_dim: int,
        router_replay_gates: Optional[list[Any]],
    ) -> torch.Tensor:
        # validate_gdpo_config rejects router replay, so there are no gates to replay.
        return self._gdpo_elbo_logprobs(
            processed_mb,
            post_processing_fn=post_processing_fn,
            sequence_dim=sequence_dim,
        )

    @torch.no_grad()
    def generate(
        self,
        data: BatchedDataDict[GenerationDatumSpec],
        greedy: bool = False,
        *,
        seed: int | None = None,
    ) -> BatchedDataDict[GenerationOutputSpec]:
        """Generate rollouts by block-wise denoising on live training weights."""
        if seed is None:
            raise ValueError("GDPO generation requires an explicit rollout seed.")

        batch_stop_strings = data.get("stop_strings")
        if batch_stop_strings is not None and any(batch_stop_strings):
            raise ValueError(
                "Per-sample stop_strings are not supported by GDPO generation. "
                "Use stop_token_ids instead."
            )

        generation_cfg = self.cfg["generation"]
        assert generation_cfg is not None
        pad_id = generation_cfg["_pad_token_id"]
        is_right_padded, error_msg = verify_right_padding(data, pad_value=pad_id)
        if not is_right_padded:
            warnings.warn(
                f"Input to the Automodel generation worker is not properly "
                f"right-padded: {error_msg}"
            )

        device = torch.cuda.current_device()
        input_lengths = data["input_lengths"].to(device)
        generation_lengths = context_capped_generation_lengths(
            input_lengths,
            configured_max_new_tokens=generation_cfg["max_new_tokens"],
            max_sequence_length=self.cfg["max_total_sequence_length"],
            block_length=self.denoise_cfg.block_length,
        )
        # The colocated GRPO loop offloads the policy to CPU before generation to
        # make room for a separate inference engine. Denoising runs on these same
        # weights, so bring them back (this also switches to eval mode).
        self.prepare_for_lp_inference()
        canvas, attention_mask = build_canvas(
            data["input_ids"].to(device),
            input_lengths,
            gen_length=generation_lengths,
            mask_id=self.elbo_estimator.mask_id,
            pad_id=pad_id,
            generation_width=sync_generation_width(
                generation_lengths, dp_group=self.dp_mesh.get_group()
            ),
        )

        generator = torch.Generator(device=canvas.device)
        dp_rank = self.dp_mesh.get_local_rank()
        generator.manual_seed((seed + dp_rank) % (2**31 - 1))

        def logits_fn(input_ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            logits = self.model(
                input_ids=input_ids, attention_mask=mask.to(input_ids.dtype)
            ).logits
            return logits.full_tensor() if isinstance(logits, DTensor) else logits

        gen_start = data["input_ids"].shape[1]
        denoised = canvas
        if canvas.shape[1] > gen_start:
            denoised = block_denoise(
                logits_fn,
                canvas,
                attention_mask,
                gen_start=gen_start,
                mask_id=self.elbo_estimator.mask_id,
                steps=self.denoise_cfg.diffusion_steps,
                block_length=self.denoise_cfg.block_length,
                temperature=0.0 if greedy else generation_cfg["temperature"],
                top_k=None if greedy else generation_cfg["top_k"],
                top_p=1.0 if greedy else generation_cfg["top_p"],
                cfg_scale=self.denoise_cfg.cfg_scale,
                generator=generator,
            )

        stop_token_ids = generation_cfg["stop_token_ids"] or [
            self.tokenizer.eos_token_id
        ]
        outputs = unpack_generations(
            denoised,
            input_lengths,
            gen_start=gen_start,
            eos_token_ids=stop_token_ids,
            pad_id=pad_id,
            max_generation_lengths=generation_lengths,
        )
        outputs["logprobs"] = torch.zeros_like(
            outputs["output_ids"], dtype=torch.float32
        )
        return BatchedDataDict[GenerationOutputSpec](
            {key: value.cpu() for key, value in outputs.items()}
        )
