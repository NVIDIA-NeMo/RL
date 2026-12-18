# Megatron verification

This comparison variant uses Bridge PR #6801 and the standard equal-half block
mask, with padding excluded from attention. It preserves original clean tokens
and logical positions and scores all response blocks in parallel.

## Original verification before the December 18 rebase

The RL base was `95095b7124f9b2526c12be772b04fac918ba0a47`. Bridge was
`b9cef7c50612809089d50e7ee3270a005c3343a7`, based on
`e7a6dbfec036e2877a2bf785df94475b1b6c5eb7`, with Core
`e0a4bfed7f1e233b857187ceff0104645858d7d1`. The following results apply to those revisions.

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

The final sampling code was also exercised by job **23209867**, which loaded
the completed step-3 checkpoint, ran step 4, and saved another completed
checkpoint. Gradient norm was 2.688899, LR was 3e-7, and generation/training KL
was 0.000018969. All 17 adapter tests passed after the experiment-seed update.
An initial target-extension probe failed the native scheduler horizon check;
this successful probe explicitly retained the saved scheduler via
`+policy.megatron_cfg.scheduler.use_checkpoint_opt_param_scheduler=true`.
The earlier job's three-update comparison passed before that separate probe.
Normal interrupted-run continuation keeps the original target and scheduler.

Long Sudoku job **23210095** was submitted with 4 nodes x 8 GPUs, a four-hour
limit, a 100-update target, and W&B enabled. Its training code is commit
`45dba7f2c2c2106c0e25f24bbac2b11441ebadb3` with the Bridge/Core versions above.

## Reference vLLM generation (2026-11-30)

Job **23213180** completed three Standard JustGRPO updates on two H100s with
Megatron training and colocated reference vLLM generation. It passed the
functional metric checker, including finite nonzero gradients, initial/final
validation, and generation/training score agreement after weight updates.
Maximum generation KL was **0.000475662**. The 41 focused research configuration
and vLLM adapter tests and changed-file lint/format hooks passed.

The generation runtime uses PyTorch 2.11.0+cu130, Transformers 5.13.1, and
Ray 2.54.0; the trainer retains the runtime above. The generation interpreter
wrapper puts its own package directory before the trainer's fallback packages.
The vLLM source is `083d145ff599814f486c36590c600a1c38f6b18c`, with local runtime
patches captured alongside the launch artifacts. NeMo-RL only supplies the
`mm_device_do_normalize` default when the installed EngineArgs supports it,
allowing the older diffusion fork to initialize.

The new `just_grpo-sudoku6x6-4n8g-megatron-vllm-long.yaml` recipe keeps the
standard training settings, enables vLLM's leftmost 16-step/16-token diffusion
canvas, and uses 32 sequences per engine. Artifacts and exact submission
commands are in
`/lustre/fsw/portfolios/coreai/users/snorouzi/runs/diffusion_rl/nld_sudoku_blockmask_vllm_standard_20261130/`.
This smoke verifies execution and score agreement, not convergence or exact
vLLM sampling-RNG restoration across checkpoint resumes.
