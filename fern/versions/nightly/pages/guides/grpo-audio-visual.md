---
title: "Audio-Visual GRPO with Qwen2.5-Omni-7B"
---
This guide explains how to use NeMo RL to train [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) with GRPO on the [PhilipC/IntentTrain](https://huggingface.co/datasets/PhilipC/IntentTrain) audio-visual intent-recognition dataset and evaluate on [Daily-Omni](https://huggingface.co/datasets/liarliar/Daily-Omni), following the dataset structure used in [HumanOmniV2](https://arxiv.org/abs/2506.21277).

Each training sample feeds the Qwen2.5-Omni processor both the video stream (8 frames) and the audio track decoded from the same file at 16 kHz mono. Audio and video flow as two **independent multimodal items** per prompt: the dataset emits `{type: video}` + `{type: audio}` content items, the Qwen2.5-Omni chat template renders both `<|VIDEO|>` and `<|AUDIO|>` placeholders, and vLLM rollouts populate `multi_modal_data["video"]` and `multi_modal_data["audio"]` from the same sample.

<span id="install-audio-video-dependencies"></span>

## 0. Install Audio/Video Dependencies

The NeMo RL container does not ship `torchaudio`, `torchcodec`, or system FFmpeg. Run the helper script once before training or evaluation:

```bash
bash tools/install_audio_deps.sh
```

This installs system FFmpeg (required by `torchcodec` at runtime) and pins `torchaudio==2.11.0` + `torchcodec==0.17.0` into the container venv. The script is idempotent — re-running it exits immediately when these versions are present, and upgrades an older TorchCodec.

> **Note:** `decord` and `av` (PyAV) are **not** used. Audio and video are decoded via `torchcodec` (backed by system FFmpeg) and `torchaudio` respectively.

<span id="train-the-model"></span>

## 1. Train the Model

Run GRPO training with the provided config:

```text
uv run examples/run_single_controller.py --config examples/configs/recipes/vlm/vlm_grpo-qwen2.5-omni-7b-intent-2n8g-megatron-vllm.v2.yaml
```

Config: `examples/configs/recipes/vlm/vlm_grpo-qwen2.5-omni-7b-intent-2n8g-megatron-vllm.v2.yaml`

Key hyperparameters:

| Parameter | Value |
| --- | --- |
| Model | Qwen2.5-Omni-7B |
| Train dataset | PhilipC/IntentTrain (problem_type = "multiple choice") |
| Validation dataset | PhilipC/IntentBench (problem_type = "multiple choice") |
| Modalities per prompt | video (8 frames, `<\|VIDEO\|>` placeholder) + audio (16 kHz mono, `<\|AUDIO\|>` placeholder) — independent multimodal items, no `use_audio_in_video` alignment |
| GPUs | 8 x 2 nodes (1 node Megatron training with `tensor_model_parallel_size=2`, data parallel = 4; 1 node disaggregated async vLLM generation) |
| Learning rate | 1e-6 |
| KL penalty | 0.01 |
| Generations per prompt | 8 |
| Prompts per step | 4 |
| Train global / micro batch | 32 / 1 |
| Max steps | 8000 |
| Save period | 160 |
| Reward | format (0.2) + exact_alnum (0.8) |

The dataset class downloads `PhilipC/IntentTrain` and `PhilipC/IntentBench` via `huggingface_hub.snapshot_download` and extracts each `videos.zip` once into the corresponding HuggingFace cache directory. Re-instantiating the dataset on a machine that already has the archives extracted is a no-op.

Only `problem_type == "multiple choice"` samples are used. The allow-list is configurable through `data.train.allowed_problem_types` and `data.validation.allowed_problem_types` if you want to extend scope (for example, to `emer_ov_mc`); doing so requires picking an answer-correctness reward that handles those answer formats.

<span id="b-training-notes"></span>

### 7B training notes

- **8 video frames** keep the prompt around ~4.5k tokens (8×360 video + ~1.5k audio + text), under `max_total_sequence_length=8192`, and roughly halve the training-forward activation memory versus 16 frames. Do **not** switch to fps-based sampling — at fps=2 the clips expand to ~43k video tokens, blow past the token budget, and `vlm_hf_data_processor` then empties the multimodal items and sets `loss_multiplier=0`.
- **`activation_checkpointing: true`** keeps Megatron forward activation memory bounded on 8-frame video + audio prompts (with 2 disaggregated nodes, Megatron training and vLLM generation no longer share GPU memory or rely on vLLM sleep mode). If `tensor_model_parallel_size=2` OOMs, fall back to `tensor_model_parallel_size=4` (proven to run at 8 frames).
- If `loss_multiplier` is logged at 0 for many samples, the multimodal prompt is exceeding `max_total_sequence_length`; bump it until validation samples consistently produce non-zero loss.
- Set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` once `Qwen/Qwen2.5-Omni-7B`, `PhilipC/IntentTrain`, and `PhilipC/IntentBench` are pre-fetched, so Megatron's tokenizer worker doesn't hit the network.

<span id="convert-checkpoint-megatron-to-hf"></span>

## 2. Convert Checkpoint (Megatron to HF)

Checkpoints are saved under `results/vlm_grpo-qwen2.5-omni-7b-intent-2n8g-megatron-vllm.v2` (`checkpointing.checkpoint_dir`), one every `save_period=160` steps. Convert a checkpoint from Megatron to Hugging Face format before evaluating:

```text
uv run --extra mcore python examples/converters/convert_megatron_to_hf.py \
    --config results/vlm_grpo-qwen2.5-omni-7b-intent-2n8g-megatron-vllm.v2/step_43/config.yaml \
    --megatron-ckpt-path results/vlm_grpo-qwen2.5-omni-7b-intent-2n8g-megatron-vllm.v2/step_43/policy/weights/iter_0000000 \
    --hf-ckpt-path results/vlm_grpo-qwen2.5-omni-7b-intent-2n8g-megatron-vllm.v2/step_43/hf --no-strict
```

Replace the step number with the checkpoint you want to evaluate. `--no-strict` is expected here: only the Qwen2.5-Omni *thinker* is trained, so the talker tensors are reported as "not written". The `--extra mcore` flag is required for the Megatron converter.

<span id="evaluate"></span>

## 3. Evaluate

In-training validation uses IntentBench as the validation set, so `val_period`, `val_batch_size`, and `max_val_samples` from the config drive evaluation cadence.

For a standalone benchmark, decode the converted HF checkpoint on [Daily-Omni](https://huggingface.co/datasets/liarliar/Daily-Omni) (1197 audio-visual multiple-choice questions) with `examples/run_eval.py`:

```text
uv run examples/run_eval.py --config examples/configs/evals/daily_omni.yaml \
    generation.model_name=results/vlm_grpo-qwen2.5-omni-7b-intent-2n8g-megatron-vllm.v2/step_43/hf
```

The eval config (`examples/configs/evals/daily_omni.yaml`) feeds audio + video (32 frames — eval has no training-forward memory pressure, so it samples more densely than training), uses the same think+answer prompt as training, and scores with `exact_alnum` (case-insensitive exact match on the `<answer>` content).

<span id="results"></span>

## 4. Results

Daily-Omni accuracy (1197 questions, greedy decoding) for the base Qwen2.5-Omni-7B versus the GRPO-trained checkpoint:

| Question type | Base | After GRPO |
| --- | --- | --- |
| **Overall** | **0.498** | **0.590** |
| AV Event Alignment | 0.353 | 0.450 |
| Comparative | 0.618 | 0.725 |
| Context understanding | 0.446 | 0.534 |
| Event Sequence | 0.395 | 0.490 |
| Inference | 0.714 | 0.760 |
| Reasoning | 0.651 | 0.766 |

GRPO lifts overall Daily-Omni accuracy by ~9 points, with gains across every question category. The largest relative gains are on the reasoning-style questions.
