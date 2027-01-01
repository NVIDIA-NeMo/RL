---
title: "Loss functions in NeMo RL"
---
Loss functions in NeMo RL are specially designed to ensure that full batch training is equivalent to training with gradient accumulation. To understand why special care needs to be taken here, consider the following example of a simple loss function that takes the average of some per-token loss over all tokens in a microbatch, and then averages loss over the microbatches.

Suppose we have a global batch with 16 unmasked tokens. The first 10 unmasked tokens come from the first half of the samples in the batch, and the last 6 come from the second half. If training with one global batch,

$$
L = \frac{\sum_{t=1}^{16} L_t}{16}.
$$

But if we train with two microbatches, 

$$
L = \frac{\frac{\sum_{t=1}^{10} L_t}{10} + \frac{\sum_{t={10}}^{16} L_t}{6}}{2},
$$

which is, in general, not equivalent to the full-batch loss. To fix this, we need each microbatch to have information about how many tokens are in the other microbatches in the global batch.

For full-batch training, the policy passes the global valid token and sequence counts to the [loss function](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/algorithms/loss/loss_functions.py).
When a loss combines token and sequence means, normalize each term by its corresponding global count before adding them. Summing the microbatch contributions then recovers the full-batch loss.

For policy-gradient losses, `loss_fn.normalization` selects the reduction formula and denominator for the actor loss and reference KL.
`GlobalTokenMeanReduction` averages valid tokens across the batch, while `SequenceMeanReduction` first averages tokens within each response.
[REINFORCE-K](/guides/grpo#reinforce-k) computes rollout KL separately as a global token mean, even when the actor uses a sequence mean.
The public loss-call arguments and the `LossType` contract remain available to
existing trainers and losses.

Streaming Megatron training calls the reducer's `local_counts` before packing or
context-parallel splitting. It accumulates raw gradients with a denominator of
one, sums the counts across data-parallel workers at update completion, and then
normalizes gradients once. Token and sequence counts remain available separately
for diagnostics and auxiliary objectives.

In the example above, both microbatches receive the same global counts: 2 valid sequences and 16 valid tokens.
The loss is the mean negative log-probability per token, so each microbatch divides its sum by 16, even though one contributes 10 tokens and the other contributes 6.
The first input token has no prediction, so we skip it when aligning the mask with the next-token log-probabilities.

```python
import torch

from nemo_rl.algorithms.loss.interfaces import LossFunction, LossInputType, LossType
from nemo_rl.distributed.batched_data_dict import BatchedDataDict


class SimpleAverageLoss(LossFunction):
    """Compute this microbatch's contribution to the global token mean."""

    loss_type = LossType.TOKEN_LEVEL
    input_type = LossInputType.LOGPROB

    def __call__(
        self,
        next_token_logprobs: torch.Tensor,
        data: BatchedDataDict,
        *,
        global_valid_seqs: torch.Tensor,
        global_valid_toks: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        mask = data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1)
        loss = -(next_token_logprobs * mask).sum() / global_valid_toks.clamp_min(1)
        return loss, {}


next_token_logprobs = torch.tensor([[-1.0] * 16, [-2.0] * 16])
sample_data = BatchedDataDict(
    token_mask=torch.tensor(
        [
            [0] + [1] * 10 + [0] * 6,
            [0] + [1] * 6 + [0] * 10,
        ]
    ),
    sample_mask=torch.ones(2),
)
counts = {
    "global_valid_seqs": sample_data["sample_mask"].sum(),
    "global_valid_toks": (
        sample_data["token_mask"][:, 1:] * sample_data["sample_mask"].unsqueeze(-1)
    ).sum(),
}

loss_fn = SimpleAverageLoss()
full, _ = loss_fn(data=sample_data, next_token_logprobs=next_token_logprobs, **counts)
left, _ = loss_fn(
    data=sample_data.slice(0, 1), next_token_logprobs=next_token_logprobs[:1], **counts
)
right, _ = loss_fn(
    data=sample_data.slice(1, 2), next_token_logprobs=next_token_logprobs[1:], **counts
)

torch.testing.assert_close(left + right, full)
```

{/* This testoutput is intentionally empty */}
