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

"""Verify PPO inclusion and loss masking from a real SingleController training dump."""

import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch.nn.utils.rnn import pad_sequence

from nemo_rl.algorithms.advantage_estimator import GeneralizedAdvantageEstimator
from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossFn, MseValueLossFn
from nemo_rl.config.schema.algo import (
    ClippedPGLossConfig,
    GAEConfig,
    MseValueLossConfig,
)
from nemo_rl.distributed.batched_data_dict import BatchedDataDict
from nemo_rl.utils.config import (
    load_config_with_inheritance,
    register_omegaconf_resolvers,
)


def main() -> None:
    """Recompute both policies on each recorded batch and check masked gradients."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    args, overrides = parser.parse_known_args()
    register_omegaconf_resolvers()
    config = OmegaConf.merge(
        load_config_with_inheritance(args.config), OmegaConf.from_dotlist(overrides)
    )
    resolved = OmegaConf.to_container(config, resolve=True)
    estimator = GeneralizedAdvantageEstimator(
        GAEConfig(**resolved["ppo"]["adv_estimator"]),
        ClippedPGLossConfig(**resolved["loss_fn"]),
    )
    policy_loss = ClippedPGLossFn(ClippedPGLossConfig(**resolved["loss_fn"]))
    value_loss = MseValueLossFn(MseValueLossConfig(**resolved["value_loss_fn"]))
    selected_policy = resolved["ppo"]["masked_reward_policy"]
    assert selected_policy in ("include", "exclude")
    assert estimator.normalize_advantages
    assert not resolved["token_capture"]["forest"]["enabled"]
    expected_steps = resolved["ppo"]["max_num_steps"]
    mixed_steps = 0
    changed_steps = 0
    for step in range(1, expected_steps + 1):
        dumps = list(args.log_dir.rglob(f"train_data_step{step}.jsonl"))
        assert len(dumps) == 1, f"Expected one dump for step {step}, found {dumps}"
        dump = dumps[0]
        with dump.open() as stream:
            rows = [json.loads(line) for line in stream]
        assert rows, f"{dump}: empty training dump"
        sequences = {
            key: pad_sequence(
                [torch.tensor(row[key][0], dtype=torch.float32) for row in rows],
                batch_first=True,
            )
            for key in (
                "token_loss_mask",
                "advantages",
                "values",
                "returns",
                "prev_logprobs",
                "generation_logprobs",
                "reference_logprobs",
            )
        }
        sample_mask = torch.tensor(
            [row["sample_loss_mask"][0] for row in rows], dtype=torch.float32
        ).reshape(-1)
        rewards = torch.tensor(
            [row["rewards"][0] for row in rows], dtype=torch.float32
        ).reshape(-1)
        token_mask = sequences["token_loss_mask"]
        loss_mask = token_mask * sample_mask.unsqueeze(-1)
        masked = (sample_mask == 0) & token_mask.bool().any(dim=-1)
        assert loss_mask[:, 1:].count_nonzero() > 0, f"step {step}: no training tokens"
        predictions = {}
        for policy in ("include", "exclude"):
            advantages, returns = estimator.compute_advantage(
                prompt_ids=None,
                rewards=rewards,
                mask=token_mask if policy == "include" else loss_mask,
                values=sequences["values"],
                logprobs_policy=sequences["prev_logprobs"],
                logprobs_reference=sequences["reference_logprobs"],
            )
            predictions[policy] = torch.where(loss_mask.bool(), advantages, 0.0)
            if policy == selected_policy:
                torch.testing.assert_close(
                    sequences["advantages"], predictions[policy], atol=2e-4, rtol=2e-4
                )
                torch.testing.assert_close(
                    sequences["returns"], returns, atol=2e-4, rtol=2e-4
                )
        difference = (
            (predictions["include"] - predictions["exclude"])
            .abs()[loss_mask.bool()]
            .max()
            .item()
        )
        loss_differences = {}
        if masked.any():
            mixed_steps += 1
            changed_steps += int(difference > 1e-5)
            assert sequences["advantages"][masked].count_nonzero() == 0
            data = BatchedDataDict(
                {
                    "token_mask": token_mask,
                    "sample_mask": sample_mask,
                    "advantages": sequences["advantages"],
                    "returns": sequences["returns"],
                    "values": sequences["values"],
                    "prev_logprobs": sequences["prev_logprobs"],
                    "generation_logprobs": sequences["generation_logprobs"],
                    "reference_policy_logprobs": sequences["reference_logprobs"],
                    "input_lengths": torch.tensor(
                        [row["input_lengths"][0] for row in rows]
                    ),
                }
            )
            logprobs = sequences["prev_logprobs"][:, 1:].clone().requires_grad_()
            actor_loss, _ = policy_loss(
                next_token_logprobs=logprobs,
                data=data,
                global_valid_seqs=(sample_mask != 0).sum(),
                global_valid_toks=loss_mask[:, 1:].sum(),
            )
            actor_gradient = torch.autograd.grad(actor_loss, logprobs)[0]
            values = sequences["values"].clone().requires_grad_()
            critic_loss, _ = value_loss(
                logits=values,
                data=data,
                global_valid_seqs=(sample_mask != 0).sum(),
                global_valid_toks=loss_mask.sum(),
            )
            critic_gradient = torch.autograd.grad(critic_loss, values)[0]
            assert torch.isfinite(actor_loss) and torch.isfinite(critic_loss)
            assert actor_gradient[masked].count_nonzero() == 0
            assert critic_gradient[masked].count_nonzero() == 0
            kept = (~masked).nonzero().flatten()
            retained = data.select_indices(kept)
            retained_actor_loss, _ = policy_loss(
                next_token_logprobs=logprobs[kept],
                data=retained,
                global_valid_seqs=(sample_mask != 0).sum(),
                global_valid_toks=loss_mask[:, 1:].sum(),
            )
            retained_critic_loss, _ = value_loss(
                logits=values[kept],
                data=retained,
                global_valid_seqs=(sample_mask != 0).sum(),
                global_valid_toks=loss_mask.sum(),
            )
            for name, full, subset in (
                ("policy", actor_loss, retained_actor_loss),
                ("critic", critic_loss, retained_critic_loss),
            ):
                torch.testing.assert_close(full, subset, atol=1e-6, rtol=1e-5)
                loss_differences[f"{name}_loss_abs_difference"] = (
                    (full - subset).abs().item()
                )
        print(
            json.dumps(
                {
                    "step": step,
                    "policy": selected_policy,
                    "include_whitening_tokens": int(token_mask.sum()),
                    "exclude_whitening_tokens": int(loss_mask.sum()),
                    **loss_differences,
                    "masked_response_rows": int(masked.sum()),
                    "masked_response_tokens": float(token_mask[masked].sum()),
                    "max_include_exclude_advantage_difference": difference,
                }
            )
        )
    assert mixed_steps > 0, "No batch mixed real masked and trainable responses"
    assert changed_steps > 0, "Masked responses never changed trainable advantages"


if __name__ == "__main__":
    main()
