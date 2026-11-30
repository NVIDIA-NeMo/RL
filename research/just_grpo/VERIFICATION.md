# Megatron verification

This comparison variant uses Bridge PR #6801 and the standard equal-half block
mask, with padding excluded from attention. It preserves original clean tokens
and logical positions and scores all response blocks in parallel.

The RL base is `95095b7124f9b2526c12be772b04fac918ba0a47`. Bridge is
`b9cef7c50612809089d50e7ee3270a005c3343a7`, based on
`e7a6dbfec036e2877a2bf785df94475b1b6c5eb7`, with Core
`e0a4bfed7f1e233b857187ceff0104645858d7d1`. These are the same upstream
baselines used by the original PRs; rebasing onto newer main is separate.

## Checks

- All 167 research unit tests passed in the GPU container.
- All 51 CPU serial-oracle and generation tests passed, including unaligned
  prompts, partial final blocks, score agreement, and gradient agreement.
- Bridge passed 193 unique focused unit tests across the full run and targeted
  retest. Compiled CUDA attention outputs and gradients match the dense oracle;
  excluded padding cannot influence real queries.
- Bridge all-files pre-commit, RL changed-file formatting/lint hooks,
  `git diff --check`, and `uv lock --check` passed (593 packages).
- The scoped Pyrefly run is not clean: ten worker/config/interface typing errors
  remain. This is not a full typecheck pass.

## Runtime

The provisioned runtime uses Python 3.13.14, PyTorch 2.10.0+cu129,
Transformer Engine 2.14, Transformers 5.16.1, ModelOpt 0.40, and Ray 2.54.
The lock selects PyTorch 2.13 and TE 2.18; a full rebuild of that environment
has not been verified. TP>1 diffusion training, CP>1 diffusion training,
and reward convergence are not established by these checks.

## Sudoku smokes (2026-11-05)

Job **21344700** completed successfully on two H100s with TP=1/DP=2.
Standard (microbatch 4) and Fast (microbatch 1) each completed three updates,
using 2 prompts x 4 generations, 512 generated tokens, context limit 1536,
block size 16, and initial/final validation. Both passed the functional metric
checker with finite nonzero gradients and matched generation/training scores.

| Run | Maximum generation/training KL | Validation before / after |
| --- | --- | --- |
| Standard | 0.000167075 | 0.200000 / 0.273810 |
| Fast | 0.000395882 | 0.200000 / 0.240476 |

These are execution and score-alignment checks, not convergence evidence.
Artifacts and exact commands are in
`/lustre/fsw/portfolios/coreai/users/snorouzi/runs/diffusion_rl/pr_blockmask_20261105/`.
Historical results for RL #4258 and Bridge #6771 remain in those branches and
are not evidence for this variant.

## Checkpoint restoration (2026-11-30)

Job **23208622** on two H100s (TP=1/DP=2) saved after update 1, exited
through the checkpoint deadline, and resumed in a fresh process at update 2.
The resumed run and an uninterrupted three-update control produced identical
prompt/response tokens and rewards. Loss, gradient norm, learning rate, and KL
penalty matched within the functional checker's tolerance. Both runs passed
the finite-gradient and generation/training score checks; maximum generation
KL was 0.000178783. This establishes native save/resume for this topology,
not convergence or topology-changing restoration.

The worker now draws sampling seeds from checkpointed Python RNG, mixed with
`grpo.seed` and the data-parallel rank, and asks Bridge to save each replica's
RNG state. This replaces the process-local generation counter. The recipe
saves optimizer/scheduler state every ten updates under the run's output
directory and requests a final save at 3h30m within the four-hour allocation.

The 167 research unit tests passed. The sampling-state test covers restoring
the next draw and respecting the configured experiment seed. Reproduction
commands and logs are under
`/lustre/fsw/portfolios/coreai/users/snorouzi/runs/diffusion_rl/nld_sudoku_blockmask_standard_20261130/`;
`tests/functional/check_resume.py` compares the resumed and control outputs.
