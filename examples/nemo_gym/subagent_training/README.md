# Claude Code subagent training

Train one model as both a coordinator and its child agents through Gym's existing Claude Code harness. The coordinator delegates two independent calculations, waits for the children, and combines their results. Gym grades the final sum locally. The eight bundled tasks are synthetic arithmetic examples, not a benchmark.

The validation procedure below checks coordinator and child training together. Run-specific results and source revisions are recorded in the pull request description.

## What is trained

```yaml
token_capture:
  enabled: true
  forest:
    enabled: true
    selection_policy: all_captured
```

All completed, eligible captured calls from a valid rollout are selected, including child contexts absent from the coordinator's returned transcript. Independent roots become separate training paths; shared generated prefixes receive loss once. The final-answer reward and rollout advantage apply to the coordinator and its children. This example does not assign different rewards to individual agents.

`all_captured` also selects completed discarded attempts; it does not infer whether a harness liked each generation. Incomplete capture can invalidate the entire owner. The prompts ask for exactly two children, but the model can ignore that instruction. A run without observed children does not validate subagent training.

Foreground means Claude Code returns the child result to the coordinator before it continues. It does not merge their contexts. This avoids the background-notification loop seen in the earlier experiment. Background execution and forced compaction are not qualified by this example. If the harness compacts, the same forest machinery handles the resulting context discontinuities.

## Prerequisites

- A NeMo-RL training environment with the `nemo_gym` extra and the checked-out Gym
  submodule, plus the dependencies required by `resources_servers/math_with_judge`.
- A local Nano Omni HF checkpoint and its chat template. This recipe retains the
  previous Nano Omni topology: three nodes with eight GPUs each; two learner nodes
  (TP8/EP16), and one generation node (four TP2 replicas). It is not a hardware-minimal
  recipe. Changing the model requires reviewing its template, parsers and topology.
- Git for initializing each local sandbox repository. The supplied coordinator profile does not request worktree isolation.
- Node.js/npm for Gym's installation of Claude Code CLI **2.1.303**. Gym reuses an existing `claude` on `PATH` or in `~/.local/bin` instead of installing the configured version. Verify `claude --version` inside the allocated runtime reports **2.1.303**. Model calls go through Gym to the local vLLM workers, not an Anthropic model.
- A Python executable in the allocated runtime that imports Gym, FastAPI, aiohttp,
  Pydantic and OmegaConf; this is the sandbox runner interpreter.
- The checkout and example assets available at identical absolute paths on each
  node. This example uses Gym's **local subprocess provider**, so it is intended
  for these trusted bundled tasks, not untrusted coding tasks.

RL main's pinned Gym includes the Messages capture, transcript conversion, sandbox capture-mode propagation, and local-workdir fixes from [Gym #5771](https://github.com/NVIDIA-NeMo/Gym/pull/5771), integrated by [RL #5432](https://github.com/NVIDIA-NeMo/RL/pull/5432). No additional Gym patches are needed for those fixes. No new harness or agent loop is introduced by this example.

RL main also includes [#5138](https://github.com/NVIDIA-NeMo/RL/pull/5138), which checks system updates appended by Claude Code, such as token-budget instructions, before reusing captured prefixes. Use a template that preserves those instructions in place; a template that drops or moves them is rejected. This example does not change dependency pins or lockfiles.

## Launch

Run from the NeMo-RL root **inside a GPU allocation**, using the repository's existing Ray/container launch workflow. For multi-node Slurm, put the following environment and command in that workflow; do not run training on a login node.

```bash
export SUBAGENT_EXAMPLE_DIR="$PWD/examples/nemo_gym/subagent_training"
export SUBAGENT_RUN_DIR="$PWD/logs/subagent-training"
export SUBAGENT_MODEL=/absolute/path/to/nano-omni-checkpoint
export SUBAGENT_CHAT_TEMPLATE="$SUBAGENT_MODEL/chat_template.jinja"
export SUBAGENT_SANDBOX_PYTHON=/absolute/path/to/runtime/bin/python
mkdir -p "$SUBAGENT_RUN_DIR/tmp" "$SUBAGENT_RUN_DIR/sandboxes"

uv run python examples/run_single_controller.py \
  --config "$SUBAGENT_EXAMPLE_DIR/grpo.yaml"
```

W&B is enabled. Authenticate it through the normal runtime environment; optionally set `WANDB_ENTITY` and `SUBAGENT_RUN_NAME`. All nodes need the configured paths and runtime executable. The setup commands stage the coordinator and solver profiles into each sandbox and commit them in a new sandbox-local Git repository. The supplied coordinator profile uses foreground children without worktree isolation. `CLAUDE_CODE_DISABLE_CLAUDE_MDS=1` prevents loading project, ancestor and user `CLAUDE.md` instructions while retaining discovery of the staged agent profiles. No personal Claude configuration is needed.

The learner, serving defaults and Gym request settings share `policy.tokenizer.chat_template_kwargs`, which sets `enable_thinking: false` and `truncate_history_thinking: false`. Change the template flags there. NeMo-RL supplies temperature, top-p, and the 2,048-token output budget with each rollout. Do not set `sampling_overrides` on the trained Gym model server. Child `maxTurns: 1` does not prevent Claude Code's native token-limit recovery requests. The CLI episode has a 1,800-second timeout and the wrapper has a 1,900-second timeout.

The in-order sampler uses `max_lookahead_versions: 0`: each rollout batch is generated with the learner's current weights before its update. This keeps the example's numerical validation separate from policy-version lag.

Keep vLLM prefix caching enabled: router replay uses its cache blocks to capture routed experts. Mamba prefix caching also requires chunked prefill.

Checkpoints are enabled every five steps, including data-plane state so unconsumed rollouts can be recovered. The inherited training time budget is explicitly 3h40m; a clean early shutdown at that budget is **not** a 20-step pass. Use the existing checkpoint/resume workflow if the allocation cannot finish.

## Validation

When changing this recipe, validate it for 20 steps with W&B and retained rollout dumps. Check all of the following; scheduler completion and a successful final answer alone are insufficient:

- Native Claude observations show the two child invocations and their model calls.
- Those child calls and coordinator calls appear in selected training paths, with
  generated tokens contributing to loss exactly once, including shared ancestors.
- All 20 optimizer steps and their training dumps exist. Report nonzero gradients
  when sibling rewards differ; an all-zero-gradient run does not demonstrate learning.
- Report valid-owner fraction and any capture timeouts, rather than silently
  dropping invalid episodes from the success claim.
- Report aggregate token multiplicative probability error (TMPE) and maximum sequence logprob error **before masking**, plus the
  number of masked rows. Forest masking applies the 1.05 threshold to the
  token-weighted error across each logical rollout, then masks all its rows together.
  Physical-row maxima are separate diagnostics.
