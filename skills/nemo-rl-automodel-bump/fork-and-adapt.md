# Fork, pointer and adaptation

Steps 1 to 3 of [the workflow](SKILL.md#steps-and-gates): place the target commit on a fork branch, point NeMo-RL at it with a valid lockfile, and migrate NeMo-RL to the new API before running any tests.

Shell variables used below follow [the naming table](SKILL.md#naming):

```bash
sub=3rdparty/Automodel-workspace/Automodel
target=<full target sha>
sha12=${target:0:12}                          # bump ID
fork_owner=<github user or org of the fork>
fork_url=https://github.com/${fork_owner}/Automodel.git
branch=rl-bump-${sha12}                       # Automodel fork branch
rl_branch=<user>/bump-automodel-${sha12}      # NeMo-RL branch
```

## Step 1: fork the target

1. **Verify the target upstream** and record its relationship to the current pointer:
   ```bash
   gh api repos/NVIDIA-NeMo/Automodel/commits/${target} --jq '.sha, .commit.message' | head -2
   gh api repos/NVIDIA-NeMo/Automodel/compare/$(git submodule status ${sub} | awk '{print $1}' | tr -d '+-')...${target} \
     --jq '{status, ahead_by, behind_by}'
   ```
   A status of `diverged` or `behind` is normal (for example, when moving from a release branch pointer to `main`). Proceed.

2. **Create the fork branch at the target.** Use the first method that succeeds:
   - **GitHub API (preferred):** Forks share object storage with upstream, so creating a ref to an upstream commit usually works directly:
     ```bash
     gh api repos/${fork_owner}/Automodel/git/refs -f ref=refs/heads/${branch} -f sha=${target}
     ```
   - **Sync the fork's `main`:** If the API returns `"Object does not exist"` and the target is on upstream `main`, sync the fork first and retry the API call:
     ```bash
     gh repo sync ${fork_owner}/Automodel --source NVIDIA-NeMo/Automodel --branch main
     ```
   - **Push full history (last resort):** Add the fork as a remote inside the submodule (`git -C ${sub} remote add fork git@github.com:${fork_owner}/Automodel.git`), fetch the target with full history (`git -C ${sub} fetch --unshallow origin` or `fetch origin ${target}`), and push (`git -C ${sub} push fork ${target}:refs/heads/${branch}`). A shallow clone cannot push a commit whose parents are missing from the fork.

3. **Verify the branch tip:**
   ```bash
   gh api repos/${fork_owner}/Automodel/branches/${branch} --jq .commit.sha
   ```
   Confirm the output equals `${target}`.

4. **Update `STATE.md`** with the fork remote, branch name, and commit relationship.

## Step 2: point NeMo-RL at the fork

First, collect everything that changed upstream *before* moving the pointer. Save the output to `${bump_dir}/reports/report.txt`—the pin sync below relies on the `pyproject.toml` diff, and step 3 works from the remaining output. Always compare against the pointer on `origin/main` and against upstream `NVIDIA-NeMo/Automodel` so the report stays consistent even after the pointer moves to the fork:

```bash
upstream=https://github.com/NVIDIA-NeMo/Automodel.git
git fetch origin main
base=$(git ls-tree origin/main ${sub} | awk '{print $3}')      # pointer on main
git -C ${sub} fetch --depth=1 ${upstream} ${base}
git -C ${sub} fetch --depth=1 ${upstream} ${target}

# Relation and commit list (GitHub API returns at most 250 commits)
gh api repos/NVIDIA-NeMo/Automodel/compare/${base}...${target} \
  --jq '"\(.status), ahead \(.ahead_by), behind \(.behind_by)", (.commits[] | .sha[0:9] + " " + (.commit.message | split("\n")[0]))'
# When behind > 0: commits present only on the old pointer
gh api repos/NVIDIA-NeMo/Automodel/compare/${target}...${base} \
  --jq '.commits[] | .sha[0:9] + " " + (.commit.message | split("\n")[0])'

# What changed in Automodel
git -C ${sub} diff ${base}..${target} -- pyproject.toml
git -C ${sub} diff --stat ${base}..${target} -- nemo_automodel/
git -C ${sub} diff --name-status -M ${base}..${target} -- nemo_automodel/ | grep -E '^(D|R)'   # imports of these will break

# Where NeMo-RL touches Automodel
git grep -l nemo_automodel -- nemo_rl research tests examples docs tools docker .github pyproject.toml
git grep -hE '^\s*(from|import) nemo_automodel' -- nemo_rl research | sed 's/^[[:space:]]*//' | sort | uniq -c | sort -rn
git grep -lE '^\s*(from|import) nemo_automodel' -- tests research \
  | xargs -r git grep -lE 'monkeypatch\.setattr|patch\(|@patch|Mock\(|MagicMock' --          # tests mocking Automodel
git grep -nE 'megatron-fsdp|tilelang|apache-tvm-ffi|transformers==|nemo-automodel|keep .* in sync' -- pyproject.toml   # mirrored pins
```

Next, create the NeMo-RL branch and move the submodule pointer:

```bash
git fetch origin main
git switch -C ${rl_branch} origin/main                           # -C: reset if a stale branch exists
git submodule update --init --recursive                          # initialize Gym, Megatron-Bridge at main's pointers (read by relock/venv sync)
git config -f .gitmodules submodule.${sub}.url ${fork_url}
git config -f .gitmodules submodule.${sub}.branch ${branch}
git submodule sync ${sub}
git -C ${sub} remote get-url fork >/dev/null 2>&1 || git -C ${sub} remote add fork ${fork_url}
git -C ${sub} fetch --depth=1 fork ${branch}
git -C ${sub} switch -c ${branch} ${target}                      # local branch for committing and pushing fork fixes
git submodule status ${sub}                                      # must show ${target}
```

Use the HTTPS URL in `.gitmodules`: CI clones submodules without SSH keys, and any fork-only fix commits are reachable only through the fork. The pointer remains on the fork until all fixes land upstream; [pr-and-ci.md](pr-and-ci.md#before-merge-the-fork-caveat) explains how to switch it back before merge.

### Mirror the pins and relock

Because Automodel is an editable path dependency, its `pyproject.toml` feeds directly into NeMo-RL's dependency resolution. NeMo-RL also mirrors several Automodel pins that do not update automatically. Review the Automodel `pyproject.toml` diff in `reports/report.txt` and align the following:

| NeMo-RL location | Mirrors | Update when |
|---|---|---|
| `constraint-dependencies`: `megatron-fsdp @ git+…` | Automodel `[tool.uv.sources]` `megatron-fsdp` URL and rev | Either changes (`uv` fails loudly on mismatch) |
| `automodel` extra: `transformers==X` | Automodel's `transformers` pin | Pin changes; also raise the base `transformers` range if it no longer admits `X` |
| `automodel` extra: `tilelang`, `override-dependencies`: `apache-tvm-ffi` | TileLang version and `apache-tvm-ffi` ceiling of `nemo-automodel[cuda]` | Either moves |
| `automodel` extra: `flash-attn`, `transformer-engine`, `deep_ep`, `nv-grouped-gemm`, … | Automodel extras | Automodel adds, drops, or re-pins them. Drop an entry only after verifying nothing else in `uv.lock` requires it |
| `automodel` extra: `torch`, `torchvision` | vLLM extra's `torch` ABI (colocated CUDA-IPC refit) | Never inside a bump; a `torch` change is its own PR—escalate |

Global `override-dependencies` (for example, TE or cuDNN-frontend versions) take precedence over Automodel's minimum floors. If Automodel requires a newer version than an override allows, identify which code path depends on it and document the risk in `reports/impact.md`.

Relock using the repo's pinned `uv` version—never pass `--upgrade`:

```bash
uv_version=$(grep -oP '^ARG UV_VERSION=\K\S+' docker/Dockerfile)
uvx uv@${uv_version} lock && uvx uv@${uv_version} lock --check
git diff --stat uv.lock   # unexpected package churn indicates wrong uv version or accidental upgrade
```

Populate the per-extra version table in `reports/impact.md` from `uv.lock` (not `pyproject.toml`), comparing before (on `origin/main`) and after:

```bash
for extra in "" automodel vllm sglang mcore trtllm; do
  echo "== ${extra:-base}"
  uvx uv@${uv_version} export --frozen ${extra:+--extra ${extra}} --no-hashes --no-emit-project 2>/dev/null \
    | grep -E '^(transformers|torch|tilelang|apache-tvm-ffi|megatron-fsdp|transformer-engine|huggingface-hub)( |=|@)'
done
```

Commit the pointer, `.gitmodules`, `pyproject.toml`, and `uv.lock` together (a pointer change without its updated lock fails `lockfile-check`):
```text
build(automodel): point submodule at fork branch <branch>
```

Then build an image from this lockfile (see [what every run must guarantee](rounds-and-triage.md#what-every-run-must-guarantee)).

## Step 3: adapt NeMo-RL

**Goal:** By the end of this step, every upstream Automodel change that affects NeMo-RL has an explicit decision and, where needed, a migration. Local test rounds then catch what static analysis missed—they do not replace static analysis, because silent behavior changes often pass most tests.

### Collect

Step 2 saved `reports/report.txt` containing: the pointer relationship and upstream commit list, Automodel's `pyproject.toml` diff, changed/removed/renamed files under `nemo_automodel/`, every NeMo-RL file referencing `nemo_automodel`, imported symbols, and test files that import `nemo_automodel` while also mocking or patching. Work at the **file** level rather than matching individual lines, since aliases like `import … as adp` hide the module name on the patched line.

When the pointer moves across branches (e.g., release branch to `main`, or vice versa), inspect every commit unique to the old pointer. Cherry-picks typically follow the format `cp: <title> (<orig PR>) into rX.Y.Z (#<cp PR>)`—search the target's log for the original PR number. Any fix NeMo-RL depends on that is missing from the target becomes an impact row of kind `fix dropped`.

### Analyze in parallel

Divide the call sites by area and assign each area to a read-only subagent. These four partitions work well:

1. Model construction, distributed setup, context parallelism, and train step.
2. Checkpointing, PEFT/LoRA, parameter naming, and refit.
3. MoE, router replay, token dispatcher, speculative/draft models, and distillation.
4. `research/` projects, `examples/`, and every test that mocks `nemo_automodel`.

For every symbol NeMo-RL uses—including lazy imports inside functions and `patch("…")` strings—each subagent answers four questions, quoting the target source for every claimed break:

- Does the symbol still exist at the same path in the target?
- Did its signature, return type (e.g., a tuple becoming a single value), defaults, or semantics change in a way that affects the actual call-site arguments?
- Does any NeMo-RL workaround (a comment citing an Automodel bug, a version gate, a backport, or a monkeypatch) now have its fix in the target? Verify with `git merge-base --is-ancestor <fix> <target>`.
- What could the subagent not verify?

Verify every finding that leads to a code change yourself before acting on it.

#### Silent-change checklist

These changes do not raise exceptions; check for each one explicitly:

- **Dispatch keyed on file presence:** NeMo-RL often branches by probing Automodel modules (e.g., `state_dict_adapter` modules or `ModelRegistry` entries). If upstream adds or deletes one, dispatch flips silently. In a previous bump, this switched dense Llama/Qwen models to a different implementation.
- **Changed defaults:** Compare defaults in configs NeMo-RL constructs (FSDP2 mixed precision, backend config, checkpoint config). If NeMo-RL passes an explicit value, the new default has no effect.
- **Contracts moved to the caller:** Upstream may now require callers to handle something it previously did internally—such as a TP replica gradient sync before `scale_grads_and_clip_grad_norm`. Read the docstrings of the functions NeMo-RL calls.
- **Deprecated APIs:** NeMo-RL may rely on a deprecated alias or class (search for `warn_deprecated_*` and `FutureWarning`) slated for removal.
- **Stricter loading paths:** For example, base checkpoints loading through DCP now require every requested key to exist. Task models (value and reward heads) and VLMs are the most common victims.
- **Stricter Hub and cache behavior:** For example, pinned snapshots or `local_files_only` checks, typically triggered by the shared HF cache that vLLM writes to.

### Impact table

Write `reports/impact.md` with one row per upstream change that reaches NeMo-RL:

| Upstream change (commit / PR) | Kind | NeMo-RL sites | Decision | Evidence |
|---|---|---|---|---|

- **Kinds:** `API break`, `behaviour change`, `fix dropped`, `dependency change`, `workaround obsolete`, `config rename`, `new capability (not adopted)`.
- **Decisions:**
  - `adapt` — NeMo-RL change;
  - `fix on fork` — Automodel bug;
  - `delete` — remove a workaround (with proof);
  - `no change`;
  - `escalate` — requires a product decision (see [When to stop](SKILL.md#when-to-stop)).
- **Unverified rows:** Any row you cannot trace to a call site is marked `unverified`, not `no change`. Local rounds must exercise it; record which test covers it.

### Migrate

- **Stay within scope:** Follow [the scope rules](SKILL.md#scope)—make the smallest migration required by the new API, keep unchanged paths on their existing logic, and avoid adding defensive code, unrequested tests, or unnecessary comment edits.
- **Organize commits by category:** Make one commit per category in dependency order—moved imports, API migration, behavior changes, workaround removal, then tests and docs—so reviewers can read the diff commit by commit.
- **Preserve behavior on silent flips:** When upstream silently changes a decision, keep the existing behavior explicit (e.g., via a named allow-list) and document it as a risk in the report. Changing user-facing behavior is a product decision and must be escalated.
- **Fix Automodel bugs on the fork:** Never paper over an Automodel bug with a NeMo-RL monkeypatch (see [moving the pointer](#moving-the-pointer-after-a-fork-fix)).
- **Remove workarounds only with proof:** Confirm the upstream fix is an ancestor of the current pointer and that a test exercises the path on the real dependency. When removing a tripwire test that watched for an upstream fix, replace it with a positive regression test rather than deleting coverage outright.
- **Update mocks to match the new contract:** A green test running against an outdated mock is a false green.
- **Sweep for stale names:** After any rename or removal, grep the entire repository at `HEAD`, including `research/`, `tests/`, `examples/`, `docs/`, `tools/`, comments, docstrings, `patch("…")` strings, and `getattr` / string dispatch.

Before starting step 4, run the [static checks](rounds-and-triage.md#static-checks-no-gpu) and review `git diff origin/main` one more time against the scope rules.

## Moving the pointer after a fork fix

Each Automodel fix is a single commit on the fork branch—complete with its test—written as a future upstream PR:

```bash
git -C ${sub} add -A && git -C ${sub} commit -s -m "fix(<area>): <what>"
git -C ${sub} push fork HEAD:${branch}
git add ${sub} && git commit -s -m "build(automodel): move pointer to fork $(git -C ${sub} rev-parse --short=12 HEAD) (<what>)"
```

Record the fork commit under **Fork commits** in `STATE.md` with `upstream PR: needed`.

Because the live checkout is mounted over the image's editable-install path, code-only fixes do not require an image rebuild. Rebuild the image whenever a fix changes dependencies—either Automodel's `pyproject.toml` (relock first) or NeMo-RL's `uv.lock`.
