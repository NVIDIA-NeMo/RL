---
title: "Cross-Tokenizer Off-Policy Distillation"
---
NeMo RL supports off-policy distillation between a student and a teacher that **do not share a tokenizer** — for example, distilling a Qwen3-4B teacher into a Llama-3.2-1B student. The two models split the same text into different tokens, so their next-token distributions cover different vocabularies and cannot be compared directly.

Tokenizer vocabularies overlap only partially. The table below reports the pairwise overlap (intersection divided by the smaller vocabulary, on canonical token forms) across several model tokenizers; the off-diagonal entries sit well below `1.0` — that shared-vocabulary gap is what cross-tokenizer distillation bridges.

| Model | Mistral-NeMo-Minitron-8B | Qwen3-8B-Base | Llama-3.2-1B | gemma-3-4b-it | OLMo2-8B-SuperBPE-t160k | gpt-oss-20b |
|---|---:|---:|---:|---:|---:|---:|
| Mistral-NeMo-Minitron-8B | 1.0000 | 0.5119 | 0.5525 | 0.7430 | 0.4215 | 0.7591 |
| Qwen3-8B-Base | 0.5119 | 1.0000 | 0.8481 | 0.6320 | 0.4103 | 0.6462 |
| Llama-3.2-1B | 0.5525 | 0.8481 | 1.0000 | 0.6739 | 0.4980 | 0.7977 |
| gemma-3-4b-it | 0.7430 | 0.6320 | 0.6739 | 1.0000 | 0.4918 | 0.6545 |
| OLMo2-8B-SuperBPE-t160k | 0.4215 | 0.4103 | 0.4980 | 0.4918 | 1.0000 | 0.3657 |
| gpt-oss-20b | 0.7591 | 0.6462 | 0.7977 | 0.6545 | 0.3657 | 1.0000 |

## Projection-based distillation (X-Token)

X-Token handles the vocabulary mismatch by routing student logits through a precomputed projection matrix. This section explains how to:

1. Create the projection matrix from a (student, teacher) tokenizer pair.
2. Launch a distillation with the projection matrix.

### How it works

A full run has two phases. The three prep steps are *offline data prep* — small CLI tools you run once per (student, teacher) pair — and the result is a single `.pt` file. The final step is the actual distillation training loop.

```text
                        ┌──────────────────────────────────────────────┐
                        │  Offline projection-matrix preparation       │
                        │                                              │
                        │  ┌────────────────────────────────────┐      │
  (student, teacher)    │  │ 1. minimal_projection_via_         │      │
  tokenizers       ────▶│  │    multitoken.py                   │      │
                        │  │    — multi-token mappings          │      │
                        │  └─────────────────┬──────────────────┘      │
                        │                    │                         │
                        │  ┌─────────────────▼──────────────────┐      │
                        │  │ 2. reapply_exact_map.py            │      │
                        │  │    — pin exact 1-to-1 matches      │      │
                        │  └─────────────────┬──────────────────┘      │
                        │                    │                         │
                        │  ┌─────────────────▼──────────────────┐      │
                        │  │ 3. sort_and_cut_projection_matrix  │      │
                        │  │    .py — trim to runtime top_k     │      │
                        │  └─────────────────┬──────────────────┘      │
                        └────────────────────│─────────────────────────┘
                                             │
                                             ▼  projection_matrix.pt
                        ┌────────────────────────────────────────────────────┐
                        │  4. examples/                                      │
                        │     run_cross_tokenizer_distillation.py            │
                        │     — align student & teacher tokens, then         │
                        │       teacher forward + student forward,           │
                        │       then x-token KD loss                         │
                        └────────────────────────────────────────────────────┘
```

The projection matrix is a sparse `[V_student, top_k]` tensor that the training-time loss multiplies against the student logits to project them into the teacher's vocab space.

<img src="../assets/projection_matrix_colour_matching.png" alt="Projection-matrix weights mapping student tokens (rows) to teacher tokens (columns)" width="600" />

Each row of the matrix holds the weights `W_{s,t}` that distribute a student token `s ∈ V_S` over the teacher tokens `t ∈ V_T` it corresponds to. Tokens shared by both vocabularies map 1-to-1 (e.g., `_the`, `_cat`, `_run`), while a student token that the teacher splits into pieces spreads its weight across those pieces (e.g., `201` → `2`, `0`, `1`). Rows are trimmed to the runtime `top_k` in Step 3, so low-weight tail entries are dropped (hatched cell).

<span id="quickstart-single-command"></span>

### Quickstart — single command

For the typical case, `tools/cross_tokenizer/projection_based/build_projection_matrix.sh` chains the prep steps with auto-derived intermediate paths:

```bash
./tools/cross_tokenizer/projection_based/build_projection_matrix.sh \
    --student-model meta-llama/Llama-3.2-1B \
    --teacher-model Qwen/Qwen3-4B \
    --runtime-top-k 4
```

The wrapper writes the final matrix to `cross_tokenizer_data/projection_matrix_<student>_<teacher>_top<N>.pt` (override with `--final-output`). Further tweaks to step 1 defaults can be configured using `--no-{scale-trick,reverse-pass,special-token-mapping}`. Run `./tools/cross_tokenizer/projection_based/build_projection_matrix.sh --help` for the full list of options.

The per-step recipes below are for advanced customization (non-default weight thresholds, hand-picked intermediate filenames, etc.).

### Backend and scope

- **Automodel only.** Set `policy.automodel_cfg.enabled=true`. The Megatron policy worker is not wired for cross-tokenizer distillation.
- **Teacher logits travel via CUDA IPC**, so student and teacher policies must be colocated on the same node. No remote-Ray transport for x-token logits.
- **One colocated GPU pool, serial execution.** All teachers and the student share a single `RayVirtualCluster` (`max_colocated_worker_groups = len(teachers) + 1`). There is no separate generation worker (off-policy distillation trains on a fixed dataset) and no colocation toggle. Each step time-slices the shared GPUs: one teacher at a time is onloaded, runs its forward pass, ships its logits to the student over CUDA IPC, then offloads; the student trains last, reading and releasing each teacher's IPC buffer. By default the student's params and optimizer state stay on the GPU, so during a teacher's forward pass GPU memory holds that teacher's params, the student's params and optimizer state, and the teachers' resident IPC logit buffers. With `policy.offload_optimizer_for_logprob: true`, the student's optimizer state waits on the CPU while the teachers run: the trainer moves it there after each train step and back before the next, which frees GPU memory at the cost of step time.

```text
   RayVirtualCluster — one GPU pool, shared by every worker group
   max_colocated_worker_groups = len(teachers) + 1   (no separate
   generation worker; no colocation toggle)
   Shared GPUs = cluster.gpus_per_node × cluster.num_nodes

   Worker groups, all colocated on the SAME GPUs:
     teacher_0, teacher_1, …, teacher_{N-1}, student

   Per training step — serial time-slice on those GPUs:
     teacher_0      : onload → forward → ship logits (CUDA IPC) → offload
     teacher_1      : onload → forward → ship logits (CUDA IPC) → offload
       ⋮
     teacher_{N-1}  : onload → forward → ship logits (CUDA IPC) → offload
     student        : train → read each teacher's IPC buffer → release
                      → optimizer state to CPU (only with
                        policy.offload_optimizer_for_logprob: true)

   Resident at any instant: the student's params (and optimizer state,
   unless offloaded), at most ONE teacher's params, and the teachers'
   IPC logit buffers (node-local).
```

Future work will ease these requirements — we are actively working on improving cross-tokenizer distillation support.

<span id="step-1-build-multi-token-mappings"></span>

### Step 1 — Build multi-token mappings

Many student tokens (e.g., `"12"`) tokenize into multiple teacher tokens (e.g., `"1"`, `"2"`). `minimal_projection_via_multitoken.py` walks the student vocab, re-tokenizes each token with the teacher tokenizer, and adds weighted entries to the projection. With `--enable-reverse-pass` it also does the symmetric teacher → student walk.

```bash
uv run python -m tools.cross_tokenizer.projection_based.minimal_projection_via_multitoken \
    --student-model "meta-llama/Llama-3.2-1B" \
    --teacher-model "Qwen/Qwen3-4B" \
    --top-k 32 \
    --enable-scale-trick \
    --enable-reverse-pass \
    --enable-special-token-mapping
```

Output: `cross_tokenizer_data/projection_map_Llama-3.2_to_Qwen3_multitoken_top_32_double_special.pt`.

Pass `--num-examples 50` to print a sample of student→teacher mappings after the matrix is built — useful for spot-checking that special tokens, numerals, and punctuation map to sensible teacher tokens.

<span id="step-2-reapply-exact-token-map"></span>

### Step 2 — Reapply exact-token map

Tokenizers built with a similar algorithm (for example, BPE) typically share a sizable set of identical tokens — common punctuation, single ASCII characters, and frequent subwords. `reapply_exact_map.py` pins those overlapping tokens to 1-to-1 mappings with weight 1.0, overwriting whatever Step 1 produced for them.

```bash
uv run python -m tools.cross_tokenizer.projection_based.reapply_exact_map \
    --student-model "meta-llama/Llama-3.2-1B" \
    --teacher-model "Qwen/Qwen3-4B" \
    --initial-projection-path cross_tokenizer_data/projection_map_Llama-3.2_to_Qwen3_multitoken_top_32_double_special.pt
```

Output is written next to the input as `<basename>_exact_map_remapped.pt`.

<span id="step-3-sort-and-trim-to-runtime-top-k"></span>

### Step 3 — Sort and trim to runtime `top_k`

We observe the projection map is very sparse — each student token maps to at most 4–5 teacher tokens. This step sorts each row by weight, trims to the chosen runtime `top_k`, and stores the result as a sparse `[V_student, top_k]` representation (per-row indices plus weights). That sparse format avoids materializing a computationally expensive dense projection matrix of size `[student_vocab, teacher_vocab]` during distillation.

```bash
uv run python -m tools.cross_tokenizer.projection_based.sort_and_cut_projection_matrix \
    --initial-projection-path cross_tokenizer_data/projection_map_Llama-3.2_to_Qwen3_multitoken_top_32_double_special_exact_map_remapped.pt \
    --top_k 4 \
    --output_path cross_tokenizer_data/projection_matrix_llama_qwen_top4.pt
```

<span id="step-4-launch-x-token-distillation"></span>

### Step 4 — Launch x-token distillation

The training entrypoint is `examples/run_cross_tokenizer_distillation.py` with the exemplar config at `examples/configs/xtoken_off_policy_distillation.yaml`. The exemplar defaults to Llama-3.2-1B (student) ← Qwen3-4B (teacher) and the P-KL loss mode. For data it points `data.train.data_files` at the ungated, CC-BY-4.0 NVIDIA **Nemotron-Pretraining-Specialized-v1.1** corpus (`Nemotron-Pretraining-Formal-Logic` subset) by dataset id + `data.train.subset`, so the recipe runs out of the box with no auth or extra setup (and from the HF cache under `HF_HUB_OFFLINE=1`). The `projection_matrix_path` below points at the `cross_tokenizer_data/` directory that Steps 1–3 create, so run those first (or the `build_projection_matrix.sh` wrapper). Override paths via Hydra CLI:

```bash
uv run python examples/run_cross_tokenizer_distillation.py \
    --config examples/configs/xtoken_off_policy_distillation.yaml \
    teachers.0.aligner.projection_matrix_path=cross_tokenizer_data/projection_matrix_llama_qwen_top4.pt \
    cluster.gpus_per_node=8 \
    cluster.num_nodes=1
```

The exemplar config keeps each teacher's `aligner.projection_matrix_path` as `null`, so the projection matrix must always be supplied at the CLI (per teacher, e.g. `teachers.0.aligner.projection_matrix_path=...`) — this keeps the config reusable across (student, teacher) pairs. `data.train.data_files` and `data.train.subset` already point at the default NVIDIA corpus described above; override them only to train on your own `.arrow`/`.parquet`/`.json`/`.txt` corpus. Set both, since a file path requires `subset` to be null: `data.train.data_files=/path/glob/*.arrow data.train.subset=null`.

#### Text and chat batches

Both exemplar configs declare a typed top-level `collator` block:

```yaml
collator:
  mode: text
  include_thinking_in_loss: false
  native_thinking_alignment: false
  kd_alignment_regions: null
  num_packed_rows: 1
```

For conversation data, set `collator.mode=chat` and use `chat_kd_processor` with raw `messages` or `conversation` data. Each model applies its own chat template to the full conversation, but training supervises **only the final assistant turn**. Earlier messages remain context and do not contribute training targets.
Every chat row must end with an assistant message. CE, same-tokenizer KD, and teacher scoring include the final assistant content and its retained end-of-turn token; earlier turns, role headers, and padding are excluded. Cross-tokenizer KD aligns the final assistant content and uses a separate EOT pair when both tokenizations retain the terminator. This applies to both ordinary and native chat alignment; raw-text training is unchanged.

Each chat row can supply `message_loss_mask`, a list containing one binary integer per message. Only assistant turns may have a value of `1`, and the final assistant message must be selected (`1`). Earlier mask entries never enable training on history: earlier messages are context only, even when their mask entry is `1`. Omitting the mask selects the final assistant turn for training.
The OpenAI adapter prepends a zero when it inserts a system message.

The configuration class supplies defaults. Packing multiple examples per row remains unsupported; keep `num_packed_rows=1`. Text tokenization uses `add_special_tokens=False`. Chat rows exceeding either the student's or any teacher's context limit are rejected instead of independently truncating their conversations.

#### Native reasoning and tool conversations

Native alignment supports the Nano/Qwen ChatML layouts with explicit reasoning, answer, tool-call, and end-of-turn regions. Literal ChatML turn delimiters inside source content or schemas are rejected as ambiguous; embedded tool/think markup inside tool arguments is supported. Other layouts fail with an error; the Llama text exemplars are not native-chat recipes. Enable it explicitly:

```yaml
collator:
  mode: chat
  include_thinking_in_loss: true
  native_thinking_alignment: true
  kd_alignment_regions: [reasoning, close, answer, eot]
  num_packed_rows: 1
```

Each row can supply `tools`. Set `use_preserving_dataset: true` for JSONL tool data to retain heterogeneous argument objects without Arrow adding null fields.

The final assistant turn supervises reasoning text (when `include_thinking_in_loss` is true), the closing `</think>`, answers, tool payloads, and EOT. Opening thinking scaffolds, formatting-only tokens, schemas, user/system/tool-result text, earlier turns, and padding are excluded. `kd_alignment_regions` further restricts cross-tokenizer KD without changing CE or same-tokenizer KD masks. Prose and each tool call align separately; permitted Boolean/null spelling differences retain CE but omit the unequal piece from exact-text KD. Missing or transformed required content fails explicitly.
An empty or whitespace-only final assistant turn is rejected; tool-only final turns are supported. Supervising a separate `reasoning_content` field requires native alignment. Ordinary chat supports reasoning embedded in `content` only when the chat template renders that content verbatim. For Qwen-style templates that extract inline `<think>...</think>` into a separate reasoning block, including the stock Qwen3 template and `qwen3_history.jinja`, set `collator.native_thinking_alignment=true`. Ordinary chat rejects requests to supervise a separate reasoning field without native alignment.

Qwen3-4B's stock template drops historical reasoning when a later user turn follows it. To retain that reasoning as context, apply the maintained override to **each Qwen tokenizer** used by the collator (both `policy.tokenizer` and the appropriate `teachers[i].tokenizer`):

```yaml
tokenizer:
  name: Qwen/Qwen3-4B
  tokenizer_kwargs:
    revision: 1cfa9a7208912126459214e8b04321603b3df60c
  chat_template: examples/chat_templates/qwen3_history.jinja
  chat_template_kwargs:
    enable_thinking: true
    preserve_thinking: true
    truncate_history_thinking: false
```

The template accepts explicit `reasoning_content` and leading inline `<think>...</think>` content. An explicit `truncate_history_thinking` wins: `false` retains history and `true` uses stock history truncation. When absent, `preserve_thinking=true` enables retention; otherwise stock behavior applies.
`enable_thinking` preserves Qwen3's generation-prompt behavior, including its empty thinking block when false; it does not delete supplied reasoning. Training renders with `add_generation_prompt=False`. Native training requires the final turn's supervised reasoning to be retained and rejects a template that silently drops it. Historical reasoning follows the template's context-retention policy and does not contribute loss.

The override adds explicit history-retention controls to the pinned Qwen3-4B template while preserving its tool serialization and generation behavior. The shared offset matcher compares literal decoded strings; whitespace differences are unequal. Native Unicode repair is separate and requires both NFC-normalized decodings to equal the original source region. Ordinary chat uses one canonical nonempty content key on both sides for the final assistant turn.
Content tokens that also absorb surrounding whitespace retain CE supervision; their full decoded strings still determine exact-match correctness.

The [`xtoken_off_policy_distillation.sh`](https://github.com/NVIDIA-NeMo/RL/blob/main/tests/functional/xtoken_off_policy_distillation.sh) functional test covers raw text. The standalone [`xtoken_native_chat.sh`](https://github.com/NVIDIA-NeMo/RL/blob/main/tests/functional/xtoken_native_chat.sh) functional test covers native chat and is registered separately in the fast and full CI suites. Its [`chat configuration`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/xtoken_native_chat.yaml) uses a SmolLM2-135M-Instruct student and Qwen3-1.7B teacher with distinct tokenizer vocabularies and token boundaries. Both use the history-preserving ChatML override so the test retains reasoning, tool calls, and end-of-turn supervision. The script reads the checked-in multi-turn arithmetic [`JSONL fixture`](https://github.com/NVIDIA-NeMo/RL/blob/main/tests/functional/test_data/xtoken_native_chat.jsonl), builds its projection matrix, and checks that three training steps produce finite losses. It owns its experiment directory and logs, so it can run independently:

```bash
bash tests/functional/xtoken_native_chat.sh
```

The chat scenario is functional coverage, not a nightly convergence benchmark.
DP alignment, native student-only SFT, sequence packing, and backend/loss changes are outside this port.

#### Loss-mode knobs

Each teacher has two settings, `teachers[i].gold_loss` and `teachers[i].xtoken_loss`, that pick between three behaviors for that teacher in every `kd_loss_mode`. Both default to `false`, and `xtoken_loss=true` without `gold_loss=true` is rejected on any teacher when the config loads. Same-tokenizer teachers always use direct KL; a cross-tokenizer teacher gets:

| `gold_loss` | `xtoken_loss` | Behavior |
|---|---|---|
| `false` | `false` (`true` is rejected) | **P-KL** — full-vocab teacher logits; the loss derives a microbatch-global top-k inside, projects the student into teacher vocab via the projection matrix, and chunk-averages KL on the top-k subset. CE term is added. |
| `true` | `false` | **Gold loss** — split the vocab into an *exact-token-mapped* common set (KL) and an *uncommon* tail (sorted L1). |
| `true` | `true`  | **H-KL (gold + xtoken)** — same as gold, but relax the exact-map threshold to `>= 0.6` and allow multi-token projections to count as exact maps via a collision-replacement rule. |

Other relevant fields:

- `loss_fn.temperature` — softmax temperature applied symmetrically to student and teacher logits before KL.
- `loss_fn.vocab_topk` — microbatch-global top-k size for the P-KL path and for same-tokenizer teachers, whatever `gold_loss` is (the all-same-tokenizer `averaged_logits` path uses the full vocab).
- `loss_fn.uncommon_topk` — cap on the L1 uncommon-tail sort in the gold path (defaults to 8192).
- `loss_fn.reverse_kl` — compute `KL(student || teacher)` instead of `KL(teacher || student)`.

<span id="results-100-step-multi-teacher-run"></span>

### Results — 100-step multi-teacher run

```bash
uv run python examples/run_cross_tokenizer_distillation.py \
    --config examples/configs/xtoken_multiteacher_off_policy_distillation.yaml \
    teachers.0.aligner.projection_matrix_path=cross_tokenizer_data/projection_matrix_llama_phi-mini_top4.pt \
    cluster.gpus_per_node=8 \
    cluster.num_nodes=1
```

This run distills a `meta-llama/Llama-3.2-1B` student from two teachers at once: `microsoft/Phi-4-mini-instruct` (a cross-tokenizer teacher, projected through its projection matrix) and `meta-llama/Llama-3.2-3B` (which shares the student's tokenizer, so it contributes a direct top-K KL (`loss_fn.vocab_topk`) with no projection). The per-teacher objectives are summed (`loss_fn.kd_loss_mode=sum`).
Config: global batch 96, micro-batch 1, sequence length 2048, 100 steps, 2 nodes (8 GPUs each), on the default Nemotron-Pretraining-Specialized-v1.1 / Formal-Logic corpus. The distillation objective converges and the student tracks both teachers more closely over training:

<img src="../assets/xtoken_mt_curves.png" alt="train/loss, train/kl_loss, train/ce_loss, and train/accuracy over 100 multi-teacher distillation steps" width="900" />

- **Loss** falls from ≈1.51 to ≈0.70.
- **KL loss** (summed over both teachers) falls from ≈4.89 to ≈1.97. Almost all of it comes from the cross-tokenizer Phi-4-mini teacher (≈4.75 → ≈1.76); the same-tokenizer Llama-3.2-3B teacher's direct KL is already small and stays there (≈0.14 → ≈0.21).
- **CE loss** falls from ≈0.75 to ≈0.35.
- **Top-1 accuracy** rises from ≈0.82 to ≈0.91.

#### Downstream evaluation

Benchmark scores of the distilled student against the undistilled `meta-llama/Llama-3.2-1B` base model:

| Task | Base Llama-3.2-1B | Distilled |
|---|---|---|
| MMLU | 32.05 | 40.24 |
| GSM8K | 5.69 | 5.76 |

#### Throughput and memory

Measured on the same run (per training step, micro-batch 1, sequence length 2048, with the two teachers forwarded serially):

| Metric | Value |
|---|---|
| Mean step time | 6.65 s (min 6.22 s) |
| Teacher forward (both teachers) | 4.94 s mean — the dominant per-step cost |
| Training throughput | ≈29.5k valid tokens/s (196,512 tokens/step ÷ mean step time) |

Each teacher's full-vocab logits stay on-node: the producer publishes a rank-level `[B_r, T_t, V_t]` bf16 tray and hands the student a CUDA IPC handle to it, so teacher logits never cross the network even with two teachers in play.

## Where files live

| Stage | Tool | Default output |
|---|---|---|
| Build multi-token | `tools/cross_tokenizer/projection_based/minimal_projection_via_multitoken.py` | `<output_dir>/projection_map_<student>_to_<teacher>_multitoken_top_<N>_double[_special].pt` |
| Reapply exact map | `tools/cross_tokenizer/projection_based/reapply_exact_map.py` | `<input>_exact_map_remapped.pt` |
| Sort and trim | `tools/cross_tokenizer/projection_based/sort_and_cut_projection_matrix.py` | `<input_dir>/<basename>_top_<N>_sorted[_preservelast].pt` (or `--output_path`) |
| Train | `examples/run_cross_tokenizer_distillation.py` | per the run's `logger.log_dir` and `checkpointing.checkpoint_dir` |

## Related

Listed in the order they run during a training step:

- Config exemplar: [`examples/configs/xtoken_off_policy_distillation.yaml`](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/xtoken_off_policy_distillation.yaml)
- Trainer module: `nemo_rl/algorithms/cross_tokenizer_distillation.py`
- KD data processor: `nemo_rl/data/processors.py::kd_data_processor`
- Cross-tokenizer collator: `nemo_rl/data/cross_tokenizer/cross_tokenizer_collate.py::CrossTokenizerCollator`
- Token alignment: `nemo_rl/data/cross_tokenizer/token_aligner.py::TokenAligner`
- Loss implementation: `nemo_rl/algorithms/loss/cross_tokenizer/projection_based.py::XTokenLossFn`
