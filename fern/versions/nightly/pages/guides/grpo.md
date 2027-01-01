---
title: "An In-depth Walkthrough of GRPO in NeMo RL"
---
This guide details the Group Relative Policy Optimization (GRPO) implementation within NeMo RL. We walk through data handling, policy model training, fast generation, and the GRPO loss function.

## Quickstart: Launch a GRPO Run

To get started quickly, use the script [examples/run_grpo.py](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/run_grpo.py), which demonstrates how to train a model on math problems using GRPO. You can launch this script locally or through Slurm. For detailed instructions on setting up Ray and launching a job with Slurm, refer to the [cluster documentation](/environment-start/cluster).

We recommend launching the job using `uv`:

```bash
uv run examples/run_grpo.py --config <PATH TO YAML CONFIG> {overrides}
```

If not specified, `config` will default to [examples/configs/grpo_math_1B.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_math_1B.yaml).

**Reminder**: Do not forget to set your HF_HOME, WANDB_API_KEY, and HF_DATASETS_CACHE (if needed). You'll need to do a `hf auth login` as well for Llama models.

In this guide, we'll walk through how we handle:

* Data
* Model training
* Fast generation
* Overall resource flow
* Loss

### Data

We support training with multiple RL "Environments" at the same time.

An [Environment](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/environments/interfaces.py) is an object that accepts a state/action history and returns an updated state and rewards for the step. They run as Ray Remote Actors. Example [MathEnvironment](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/environments/math_environment.py).

To support this, we need to know:

* What environments you have
* Which data should go to which environments
* How to prepare the data from your dataset into a form we can use

#### Dataset

GRPO datasets in NeMo RL are encapsulated using classes. Each GRPO data class is expected to have the following attributes:
  1. `dataset`: A dictionary containing the formatted datasets. Each example in the dataset must conform to the format described below.
  2. `task_name`: A string identifier that uniquely identifies the dataset.

GRPO datasets are expected to follow the HuggingFace chat format. Refer to the [chat dataset document](/design-docs/chat-datasets) for details. If your data is not in the correct format, simply write a preprocessing script to convert the data into this format. [response_datasets/deepscaler.py](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/deepscaler.py) has an example:

**Note:** The `task_name` field is required in each formatted example.

```python
def format_data(self, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "user", "content": data["problem"]},
            {"role": "assistant", "content": data["answer"]},
        ],
        "task_name": self.task_name,
    }
```

By default, NeMo RL has some built-in supported datasets (e.g., [OpenAssistant](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/oasst.py), [NuminaMath-1.5](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/numinamath.py), [OpenMathInstruct-2](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/openmathinstruct2.py), [Squad](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/squad.py), etc.). You can see the full list [here](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/__init__.py).
All of these datasets are downloaded from HuggingFace and preprocessed on-the-fly, so there's no need to provide a path to any datasets on disk.

We provide a [ResponseDataset](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/response_dataset.py) class that is compatible with JSONL-formatted response datasets for loading datasets from local path or Hugging Face. You can use `input_key`, `output_key` to specify which fields in your data correspond to the question and answer respectively. Here's an example configuration:
```yaml
data:
  # other data settings, see `examples/configs/grpo_math_1B.yaml` for more details
  ...
  # dataset settings
  train:
    # this dataset will override input_key and use the default values for other vars
    data_path: /path/to/local/train_dataset.jsonl  # local file or hf_org/hf_dataset_name (HuggingFace)
    input_key: question
    subset: null  # used for HuggingFace datasets
    split: train  # used for HuggingFace datasets
    split_validation_size: 0.05  # use 5% of the training data as validation data
    seed: 42  # seed for train/validation split when split_validation_size > 0
  validation:
    # this dataset will use the default values for other vars except data_path
    data_path: /path/to/local/val_dataset.jsonl
  default:
    # will use below vars as default values if dataset doesn't specify it
    dataset_name: ResponseDataset
    input_key: input
    output_key: output
    prompt_file: null
    system_prompt_file: null
    processor: "math_hf_data_processor"
    env_name: "math"
```

Your JSONL files should contain one JSON object per line with the following structure:

```json
{
  "input": "Hello",     // <input_key>: <input_content>
  "output": "Hi there!" // <output_key>: <output_content>
}
```

We support using multiple datasets for train and validation. You can refer to `examples/configs/grpo_multiple_datasets.yaml` for a full configuration example. Here's an example configuration:
```yaml
data:
  _override_: true # override the data config instead of merging with it
  # other data settings, see `examples/configs/grpo_math_1B.yaml` for more details
  ...
  # dataset settings
  train:
    # train dataset 1
    - dataset_name: OpenMathInstruct-2
      split_validation_size: 0.05 # use 5% of the training data as validation data
      seed: 42  # seed for train/validation split when split_validation_size > 0
    # train dataset 2
    - dataset_name: DeepScaler
  validation:
    # validation dataset 1
    - dataset_name: AIME2024
      repeat: 16
    # validation dataset 2
    - dataset_name: DAPOMathAIME2024
  # default settings for all datasets
  default:
    ...
```

`AIME2025` and `AIME2026` are registered alongside `AIME2024` and accept the same config keys (e.g. `repeat`), so any of them can drop into the `validation:` list above.

##### Custom datasets defined outside NeMo RL

If you want to plug in a dataset class that lives outside the `nemo_rl` package (so you don't have to edit the built-in registry), set `dataset_name` to a fully qualified dotted import path. The dispatcher will import the module and resolve the class. The class must accept the same kwargs as the built-in datasets (i.e. the full data config) and implement `set_task_spec` and `set_processor`.

```yaml
data:
  default:
    dataset_name: my_pkg.my_module.MyDataset  # importable from PYTHONPATH
```

The class must be importable — install it as a package or add its parent directory to `PYTHONPATH` before launching training.

We support using a single dataset for both train and validation by using `split_validation_size` to set the validation ratio.
This works for any dataset class that calls `split_train_validation` in its `__init__` — which today includes most built-in datasets, among them [OpenAssistant](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/oasst.py), [OpenMathInstruct-2](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/openmathinstruct2.py), [OpenR1-Math-220k](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/openr1_math.py), [ResponseDataset](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/response_dataset.py), and [Tulu3SftMixtureDataset](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/tulu3.py).
A dataset class that does not call it ignores `split_validation_size`; the dataset dispatcher emits a warning in that case, so a misconfigured run is not silent.
If you want to support this feature for your custom datasets or other built-in datasets, you can simply add the code to the dataset like [ResponseDataset](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/datasets/response_datasets/response_dataset.py).
```python
# `self.val_dataset` is used (not None) only when current dataset is used for both training and validation
self.val_dataset = None
self.split_train_validation(split_validation_size, seed)
```

#### Common Data Format

We define a [DatumSpec](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/interfaces.py) that holds all relevant information for each training example:

```python
class DatumSpec(TypedDict):
    message_log: LLMMessageLogType
    length: int  # total (concatenated) length of the message tensors
    extra_env_info: dict[str, Any] # anything your environment requires goes here, for example the 'answer' of a math problem
    loss_multiplier: float  # multiplier for the loss for this datum. 0 to mask out (say the sample is invalid)
    idx: int
    task_name: Optional[str] = "default"
    __extra__: Any  # This allows additional fields of any type
```

A processor can cap one sample's response length by setting `extra_env_info["max_new_tokens_for_sample"]` to a positive integer. The vLLM backend generates at most `min(max_new_tokens, max_new_tokens_for_sample)` tokens for that sample, still bounded by the remaining context. Samples without the key keep `max_new_tokens`. In multi-turn rollouts, the cap bounds each turn's response separately and is read from the sample's current `extra_env_info`, which an environment can update through the metadata it returns. Caps are not supported for rollouts served through Dynamo (`policy.generation.dynamo: true`) or by other generation backends; those raise an error instead of ignoring the cap.

#### Data Processors

We refer to each distinct environment your model aims to optimize against as a "task." For example, you might define tasks like "math" or "code."

For each task, you should provide a data processor that reads from your dataset and returns a [DatumSpec](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/interfaces.py).

```python
def my_data_processor(
    datum_dict: dict[str, Any], # loaded directly from your dataset (that is, a single line of JSONL data)
    task_data_spec: TaskDataSpec,
    tokenizer,
    max_seq_length: int,
    idx: int,
) -> DatumSpec:
```

We have an example of this as `math_data_processor` in [processors.py](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/processors.py).

#### Gigatoken text tokenization

Set `policy.tokenizer.use_gigatoken: true` to accelerate text encoding in the training driver and in the Megatron HTTP generation server used by NeMo Gym when `expose_http_server` is enabled. In-process Megatron generation receives token IDs from the driver. The setting defaults to `false`.

Launch with `uv run --extra mcore examples/run_grpo.py ...` to install the `mcore` extra in the driver environment. Use a fast Hugging Face BPE text tokenizer and disable fastokens in the effective configuration, including any `NRL_USE_FASTOKENS` environment override.

Tokenizers transferred to Ray actors retain their Hugging Face state and use the Hugging Face backend. Separately configured generation engines continue to use their own tokenizers.

#### Multiple Dataloaders

By default, NeMo RL uses a single dataloader that aggregates data from multiple datasets. For scenarios requiring fine-grained control over the number of prompts loaded from each dataset, NeMo RL provides support for multiple dataloaders.

The following example demonstrates how to configure multiple dataloaders:

```bash
uv run examples/run_grpo.py \
    --config examples/configs/grpo_multiple_datasets.yaml \
    grpo.num_prompts_per_step=32 \
    data.use_multiple_dataloader=true \
    data.num_prompts_per_dataloader=16 \
    data.custom_dataloader=examples.custom_dataloader.custom_dataloader.example_custom_dataloader
```

For example, consider using `example_custom_dataloader`, which samples data from each dataloader sequentially.

Given two datasets:
- Dataset 1: `[a, b, c, d]`
- Dataset 2: `[1, 2, 3, 4, 5, 6, 7, 8]`

With `data.use_multiple_dataloader=false` and `grpo.num_prompts_per_step=4`:
```text
Batch 1: [a, b, c, d]
Batch 2: [1, 2, 3, 4]
Batch 3: [5, 6, 7, 8]
```

With `data.use_multiple_dataloader=true`, `grpo.num_prompts_per_step=4`, and `data.num_prompts_per_dataloader=2`:
```text
Batch 1: [a, b, 1, 2]
Batch 2: [c, d, 3, 4]
Batch 3: [a, b, 5, 6]
```

**Custom Dataloader**

The file `examples/custom_dataloader/custom_dataloader.py` provides a reference implementation that samples `data.num_prompts_per_dataloader` entries from each dataloader.

When a single dataloader is exhausted, the data iterator must be reset in the custom dataloader function (as demonstrated in `examples/custom_dataloader/custom_dataloader.py`).
This design ensures that the [MultipleDataloaderWrapper](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/data/dataloader.py) operates as an infinite iterator, where `__next__()` will not raise StopIteration and `__len__()` is not supported.

Additionally, custom dataloaders can access recorded metrics from the training loop. Use `wrapped_dataloader.set_records()` in `nemo_rl/algorithms/grpo.py` to store relevant information, which can then be retrieved in your custom dataloader implementation:

```python
# In nemo_rl/algorithms/grpo.py
wrapped_dataloader.set_records({"reward": ...})

# In custom_dataloader.py
def example_custom_dataloader(
    data_iterators: dict[str, Iterator],
    dataloaders: dict[str, StatefulDataLoader],
    **kwargs,
) -> tuple[BatchedDataDict, dict[str, Iterator]]:
    ...
    reward = kwargs["reward"]
    ...
```

**num_prompts_per_dataloader**

This parameter specifies the number of prompts generated by each dataloader per iteration. Ensure that `grpo.num_prompts_per_step` is a multiple of `data.num_prompts_per_dataloader` to guarantee that exactly `grpo.num_prompts_per_step` prompts are available for each training step.

##### SingleController GRPO

SingleController supports two distinct data tasks with a deterministic, stateless `data.custom_dataloader`.
This initial support is limited to the two-source GRPO checkpoint/resume path; configurations outside the table below are not covered.
Start from `examples/configs/grpo_math_1B_megatron_single_controller.yaml` and set the two-task options below. Launch the resulting configuration with `uv run examples/run_single_controller.py --config <your-sc.yaml>`.

The shipped `examples.custom_dataloader.custom_dataloader.example_custom_dataloader` takes one batch from each task and restarts each source when it is exhausted.
Set `grpo.num_prompts_per_step` to twice `data.num_prompts_per_dataloader` when using that callback.

| Setting | Value for this mode |
| --- | --- |
| `data.use_multiple_dataloader` | `true` |
| `data.train` | Exactly two source configs with distinct task names |
| Algorithm and rollout mode | Standard GRPO only; PPO, NeMo-Gym, and OPD are unsupported |
| `async_rl.sampler.name`, `async_rl.sampler.max_lookahead_versions` | `in_order`, `0` |
| `grpo.use_dynamic_sampling` | `false` |
| `grpo.max_num_epochs`, `grpo.max_num_steps` | `null`, desired positive step count |
| `checkpointing.save_data_plane`, `checkpointing.load_replay_buffer` | `true` for checkpointed runs |
| `checkpointing.checkpoint_dir` | Local or shared POSIX filesystem; `msc://` is unsupported in this mode |

Checkpoints store each task's cursor in `train_dataloader_<task>.pt`, using the same layout as legacy sync GRPO.
Resume a SingleController run with the same data configuration, both task files, and matching native rollout and replay state.
Legacy sync GRPO checkpoints without native replay metadata and a rollout recovery ledger cannot resume this mode.
The custom callback must derive its choices from its inputs because callback-local state is not checkpointed.

### Task–Dataset Mapping

- task_name (unique task identifier):
  - Determines which processor, env, prompts, and dataset to use for this task.
  - Each dataset class sets its own task_name (for example, `GSM8K` uses `gsm8k`); it is not always the same as `dataset_name`. Datasets in a multi-dataset config with different task_names can use different processors, prompts, and environments.
  - `NemoGymDataset` infers its task name from the last two parts of `data_path` (for example, `.../validation/data.jsonl` gives `validation-data`). Set distinct `task_name` values on same-layout datasets to keep their task specs and processor mappings separate. The Gym runner shares the `nemo_gym` environment and selects the agent from each row.
- task_spec (TaskDataSpec):
  - Specifies per-task system prompt and prompt.
- task_data_processors:
  - Dict mapping: task_name -> (task_spec, processor_fn).
- task_to_env:
  - Dict mapping: task_name -> task_env.

Example (simplified):

```python
task_data_processors = {data.task_name: (data.task_spec, data.processor)}
task_to_env = {data.task_name: env}
```

#### Putting It All Together

GRPO expects datasets to have the following form:

```json
{"task_name": "math", /* actual data */}
```

Then, you can set the data up as follows:

```python
from nemo_rl.config.utils import get_required_env_names

# 1) Setup environments from data config
env_name_list = get_required_env_names(data_config)
envs = {
    env_name: create_env(env_name=env_name, env_config=env_configs[env_name])
    for env_name in env_name_list
}

# 2) Load dataset using the helper (built-ins or local/HF datasets)
data = load_response_dataset(data_config["train"])

# 3) Build task mapping
task_data_processors = {data.task_name: (data.task_spec, data.processor)}
task_to_env = {data.task_name: envs[data_config["train"]["env_name"]]}

# 4) Construct processed dataset
dataset = AllTaskProcessedDataset(
    data.dataset,
    tokenizer,
    None,
    task_data_processors,
    max_seq_length=data_config["max_input_seq_length"],
)

# 5) Do the same thing for validation dataset if it exists
if "validation" in data_config and data_config["validation"] is not None:
    val_data = load_response_dataset(data_config["validation"])

    val_task_data_processors = {val_data.task_name: (val_data.task_spec, val_data.processor)}
    val_task_to_env = {val_data.task_name: envs[data_config["validation"]["env_name"]]}

    val_dataset = AllTaskProcessedDataset(
        val_data.dataset,
        tokenizer,
        None,
        val_task_data_processors,
        max_seq_length=data_config["max_input_seq_length"],
    )
```

Ensure you provide a mapping of tasks to their processors so the dataset knows which processor to use when handling samples.

## Environments

GRPO supports various types of environments for different tasks, including **[Math](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/environments/math_environment.py)**, **[Code](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/environments/code_environment.py)**, and **[Reward Model](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/environments/reward_model_environment.py)** environments. Each environment provides a standardized interface for reward computation and evaluation, enabling consistent training across diverse domains.

For more information about environments, see the [Environments Guide](/guides/environments).

### Env–Task Mapping

- env:
  - The environment actor for reward/evaluation, constructed using `create_env(env_name=..., env_config=...)`.
  - The environment to use is declared under the data section of the config (e.g., `data.env_name` states which env the dataset uses).
- task_to_env:
  - Dict mapping: task_name -> env. With a single dataset, every task points to the same env. With multiple datasets, each task points to the env named by its dataset's `env_name`.

Example (simplified):

```python
from nemo_rl.config.utils import get_required_env_names

env_name_list = get_required_env_names(data_config)
envs = {
    env_name: create_env(env_name=env_name, env_config=env_configs[env_name])
    for env_name in env_name_list
}

task_to_env[task_name] = envs[data_config["train"]["env_name"]]
val_task_to_env = task_to_env  # validation usually mirrors training mapping
```

## Policy Model

We define a [`PolicyInterface`](/nemo-rl/nemo_rl/models/policy/interfaces#nemo_rl-models-policy-interfaces-PolicyInterface) that contains everything you need to train a Policy model.

This Policy object holds a [RayWorkerGroup](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/distributed/worker_groups.py) of SPMD (1 proc/GPU) processes that run HF/MCore, all coordinated by this object so it appears to you like 1 GPU!

## Fast Generation

NeMo RL supports several generation backends, set by `policy.generation.backend`: vLLM (the default, through the [VllmGeneration](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/models/generation/vllm/vllm_generation.py) class), SGLang, TensorRT-LLM, Megatron, and Dynamo (see the [Dynamo generation guide](/guides/dynamo-generation)). See the [Generation design doc](/design-docs/generation) for details.

The function, [grpo_train](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/algorithms/grpo.py), contains the core GRPO training loop.

### Generation Sampling Parameters (temperature, top-p, top-k)

GRPO uses temperature, top-p (nucleus sampling), and top-k sampling during rollout generation via vLLM; these settings are aligned with the training. For a detailed description of top-p and top-k filtering, see [Top-p and top-k filtering](#top-p-and-top-k-filtering) below.

**Known issue (Qwen models):** For some Qwen-based models, a `ValueError: Token id 151708 is out of vocabulary` error may occur when the policy drifts from its initial distribution. Setting `top_p` to `0.9999` in the generation config is a recommended workaround. For details and discussion, see [#237](https://github.com/NVIDIA-NeMo/RL/issues/237).

### Masked rewards in advantage statistics

`grpo.masked_reward_policy` decides which rollout rows vote in the advantage statistics. It never changes the sample or token loss masks. It applies to synchronous GRPO, asynchronous GRPO and SingleController, and it covers GRPO's group baseline/std, GDPO's per-reward baseline/std and final batch normalization, Reinforce++'s optional group baseline and token-level batch normalization, FlashREINFORCE's rollout-batch baseline, the `env_baseline` behind the `baseline_reward/pct_*` diagnostics, and dynamic-sampling admission:

- `include`: every row with a nonzero dataset weight votes, including rows the environment flagged with `mask_sample`, truncated rows under `overlong_filtering`, and rows removed by sequence-logprob-error masking.
  Their rewards still shape their siblings' baselines although they contribute no loss. Rows whose dataset-level `loss_multiplier` is `0` never vote, on any trainer (see below). For the legacy loops the GRPO and GDPO group statistics are unchanged from earlier releases, which let every row vote: a dataset-level weight is shared by a whole prompt group, so excluding it moves no trainable row's baseline. SingleController previously excluded all of these rows (`valid_mask=final_sample_mask`) and now lets the masked, truncated and sequence-error rows vote under `include`.
- `exclude_infra` (default): like `include`, except that a row the environment flagged with `mask_sample` votes only when its `failure_kind` (the NeMo-Gym verify response's top-level field) is one the policy caused, listed in `grpo.policy_failure_kinds`. Every other environment-masked row is an infrastructure failure and never votes: a judge, verifier, sandbox, session or transport failure, or a mask with no `failure_kind` at all (an environment that does not tag its masks yet). Its reward measured nothing about the policy, so it must not move its siblings' baselines. Truncated rows under `overlong_filtering` and rows removed by sequence-logprob-error masking keep voting, as under `include`.
- `exclude`: only rows with a nonzero loss weight vote, using the masks known at each stage: the environment, pre-existing loss-weight and overlong masks before the logprob pass (dynamic-sampling admission, baseline/std, `env_baseline`), and the final sample mask, including sequence-logprob-error masking, at the estimator.

`grpo.policy_failure_kinds` defaults to the Gym kinds the policy causes: `agent_timeout`, `agent_command_not_allowed`, `agent_limit`, `agent_invalid_output` and `model_context_limit`. These are the model-fault kinds of Gym's shared list (`MODEL_FAULT_KINDS` in `nemo_gym/core/failure_kinds.py`) that a producer emits, without the model-call kinds `model_request_error` and `model_policy_response_timeout`: Gym's evaluation counts a failed or timed-out policy call as the model's result, but in training the policy server is part of the setup. Matching is exact, so an environment's namespaced `<server>:<kind>` names can be listed too. A recipe that sets the list replaces it, so list the defaults with any new name. Under `exclude_infra`, setup checks each name with Gym's `require_failure_kind` and stops on a name that Gym does not register; any namespaced name passes. Only `exclude_infra` reads the list; there is no list of infrastructure kinds, because any kind not known to be the policy's fault, including kinds added to Gym later, is treated as infrastructure. The rollout builders apply the rule: they give an infrastructure-failed row the dataset weight of an unusable row (`0`, see below), so every trainer leaves it out of the statistics and reports its share as `infra_failure_sample_rate`. It never trains either way, because `mask_sample` already removes it from the loss. Setting `env.should_mask_flagged_samples: false` drops flags supplied by the environment. On SingleController, `env.mask_sample_rules` can still flag a matching rollout. `exclude_infra` is the default. Set `include` to keep the behavior from before `exclude_infra` existed, where every masked reward votes.

Participation is binary. A fractional `loss_multiplier` such as `0.5` still weights the loss, but the row votes with full weight in the statistics; only a weight of exactly `0` removes it under `exclude`. For example, with rewards `[1, 1, 0]`, a masked last row and leave-one-out disabled, the valid rows' baseline is `2/3` under `include` and `1` under `exclude` (and under `exclude_infra` when the masked row has no policy-caused `failure_kind`); with rewards `[0, 1]` and loss weights `[0.5, 0.5]` the baseline is `0.5` for both rows under any policy.

With FlashREINFORCE, a masked rollout that still votes can change the advantage of every other prompt in the rollout batch. For example, suppose two prompts have one response each, with rewards `1` and `0`, and overlong filtering masks the second response. The first response's advantage is `0.5` under `include` and `0` under `exclude`.

Rows whose dataset-level `loss_multiplier` is `0` never vote, on any trainer and under any policy. The data processors assign that weight to prompts that do not fit the sequence limit before any rollout happens, so their rollouts are unusable rows, not masked rewards; counting them would, for example, let their response tokens enter Reinforce++'s batch normalization, which earlier releases never did. SingleController reads the weight from its data-plane `sample_mask`, which also carries the token-capture placeholders (no usable tokens) that it excludes under both policies; the legacy trainers take it from `loss_multiplier` before their own filters rewrite that column, and carry no placeholder rows. An environment-masked row with a usable rollout is a masked reward; a placeholder or an over-length prompt is not.

The `train/baseline_reward/histogram` and `baseline_reward/pct_{0,1,mixed}` diagnostics of the legacy trainers count the rows that vote under the configured policy, the same mask the estimator receives: every row with a nonzero dataset weight under `include` and `exclude_infra`, the rows with a nonzero final loss weight under `exclude`. A non-voting row still receives a baseline entry (under the leave-one-out baseline it is the mean of its voting siblings' rewards, which is neither 0 nor 1), so counting it would report an all-correct group as mixed. When no row votes, the three percentages are reported as 0.

The policy and reference logprob passes receive the statistics participation mask instead of the loss weights. Under top-k/top-p filtering the workers zero every policy logprob outside `token_mask * sample_mask`; the reference pass is computed without filtering (see [Top-p and top-k filtering](#top-p-and-top-k-filtering)), so its logprobs are always real. A loss-masked row that votes under `include` or `exclude_infra` therefore keeps real policy logprobs, and Reinforce++'s KL-in-reward and batch normalization see its real KL term instead of a zeroed policy logprob against a real reference.
Under `exclude` both masks select the same rows. Training always receives the loss weights.

Reinforce++ normalizes over the response tokens of participating rows, never over prompt or padding tokens; this also applies when `minus_baseline=false`.
In [Forest training](/guides/context-compaction), each usable rollout votes once in the baseline under the required `include` policy, but only response tokens in rows that survive advantage-stage masking count toward whitening.
GDPO normalizes over participating rows with an unbiased standard deviation and returns zeros when at most one row participates; Reinforce++ returns zeros when no token participates. Groups with at most one participating reward keep a zero group-relative reward difference. SingleController skips advantage computation when a whole chunk has no trainable tokens, under any policy.

The default is a policy decision made with the post-training team, not a finding that `exclude` is numerically wrong, and no controlled convergence comparison between the settings has been established. To run one, use the paired [exclude experiment config](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/experiments/grpo-qwen2.5-1.5b-1n1g-dtensor2tp1-masked-reward-exclude.yaml) and [include experiment config](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/experiments/grpo-qwen2.5-1.5b-1n1g-dtensor2tp1-masked-reward-include.yaml), which differ only in `grpo.masked_reward_policy`, or override that key on your existing config. Keep the revisions and all other settings identical.

This setting does not change PPO, OPD, DPO, SFT, or reward-model training. They do not use these group-relative reward estimators.

## Performance Optimizations

RL generations typically produce highly variable sequence lengths, which result in a significant amount of padding if approached naively. We address this with Sequence Packing and Dynamic Batching, which are techniques to reduce the amount of padding required. You can read more about these in the [design doc](/design-docs/sequence-packing-and-dynamic-batching).

### Chunked Fused Linear Logprobs

During standard GRPO training the model materializes a full logit tensor of shape `[batch_size, seq_length, vocab_size]` for the policy forward-backward pass as well as for the previous-policy and reference-policy logprob computations. This can cause out-of-memory (OOM) errors for long sequences or large vocabularies. The **chunked fused linear logprobs** path avoids this by computing the per-token log probabilities directly from the hidden states with a fused linear cross-entropy kernel: it chunks the sequence dimension, projects each chunk to logits on the fly, gathers the realized-token log probabilities, and discards the logits before moving to the next chunk. (GRPO uses the kernel only to read logprobs; it does not compute a cross-entropy loss.)

This works for GRPO because [ClippedPGLossFn](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/algorithms/loss/loss_functions.py) only consumes the per-token log probability of the realized token (`next_token_logprobs`), which is exactly what the fused forward returns.

**Benefits:**

- Extends the maximum trainable sequence length significantly by eliminating the large logit tensor from GPU memory.
- Applies to both the training forward-backward pass and the previous/reference-policy logprob computations.
- Produces numerically equivalent loss values to the standard path.

**How to enable:**

Add the following to your Megatron config in your YAML file:

```yaml
policy:
  megatron_cfg:
    enabled: true
    use_fused_linear_logprobs: true
    fused_linear_logprobs_chunk_size: 256  # tokens per chunk; smaller = less memory, larger = more throughput
```

**Notes:**

- Only supported on the Megatron backend (`policy.megatron_cfg.enabled: true`).
- Context parallelism is not supported when fused linear logprobs are enabled.
- Sequence packing is not supported with fused linear logprobs; set `policy.sequence_packing.enabled: false`. The fused forward rolls labels over the whole packed sequence and would mix tokens across packed-sequence boundaries.
- Online EAGLE-3 draft training (`policy.draft.enabled: true`) is not supported with fused linear logprobs: draft distillation needs the full next-token logits for the teacher distribution, which the fused path never materializes.
- Top-k/top-p training-time filtering is not supported with fused linear logprobs (set `policy.generation.top_k: null` and `policy.generation.top_p: 1.0`), because the fused path gathers logprobs from the unfiltered logits.
- A sampling temperature other than 1.0 is not supported with fused linear logprobs (set `policy.generation.temperature: 1.0`). Temperature scaling divides the model output, which on the fused path is the gathered logprob rather than the logits, so it would compute `log_softmax(z)[y] / T` instead of `log_softmax(z / T)[y]`.
- The `fused_linear_logprobs_chunk_size` parameter controls the trade-off between memory savings and compute throughput. The default value of 256 is a good starting point.

## Loss
For the optional correction based on the sampler's captured top-k distribution, see [Score Centering](/guides/score-centering).

We use the [ClippedPGLossFn](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/algorithms/loss/loss_functions.py) to calculate the loss for GRPO. Formally,

$$
L(\theta) = E_{x \sim \pi_{\theta_{\text{old}}}} \Big[ \min \Big(\frac{\pi_\theta(x)}{\pi_{\theta_{\text{old}}}(x)}A_t, \text{clip} \big( \frac{\pi_\theta(x)}{\pi_{\theta_{\text{old}}}(x)}, 1 - \varepsilon, 1 + \varepsilon \big) A_t \Big) \Big] - \beta D_{\text{KL}} (\pi_\theta \| \pi_\text{ref})
$$

where:

- $\pi_\theta$ is the policy model we are currently optimizing
- $\pi_{\theta_{\text{old}}}$ is the previous policy model (from the beginning of this step)
- $A_t$ is the advantage estimate
- $\varepsilon$ is a clipping hyperparameter
- $\beta$ is the KL penalty coefficient
- $\pi_{\text{ref}}$ is the reference policy

It also supports "Dual-Clipping" from [Ye et al. (2019)](https://arxiv.org/pdf/1912.09729), which imposes an additional upper bound on the probability ratio when advantages are negative.
This prevents excessive policy updates. $rA \ll 0$ -> $cA$(clipped).
The loss function is modified to the following when A_t &lt; 0:

$$
L(\theta) = E_t \Big[ \max \Big( \min \big(r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\varepsilon, 1+\varepsilon) A_t \big), c A_t \Big) \Big] - \beta D_{\text{KL}} (\pi_\theta \| \pi_\text{ref})
$$

where:
- c is the dual-clip parameter (ratio_clip_c), which must be greater than 1 and is usually set to 3 empirically.
- $r_t(\theta)$ is the ratio $\frac{\pi_\theta(x)}{\pi_{\theta_{\text{old}}}(x)}$ that measures how much the policy has changed.

### Loss Normalization

The formulas above are written with a bare expectation $E_t[\cdot]$, which leaves one detail unspecified: the loss is computed per token, but the optimizer needs a single number, so those per-token values have to be averaged. The `loss_fn.normalization` parameter chooses how that average is taken. It does not change the per-token objective itself — only how the per-token values are combined into the scalar that is differentiated.

There are three choices:

- **`normalization: global_token_mean`** (default) — average over every token in the batch. Every token counts the same, so a response contributes to the update in proportion to how many tokens it has.
- **`normalization: sequence_mean`** — average within each response first, then average those per-response values. Every *response* counts the same regardless of length.
- **`normalization: group_token_mean`** — average all valid response tokens within each prompt group, then average groups equally. See [Equal prompt-group token means](#equal-prompt-group-token-means) for supported training paths.

By default, the loss uses `global_token_mean`.
Child recipes inherit their parent's `normalization` setting; set another value to override it, or `null` to restore global token averaging.

```yaml
loss_fn:
  normalization: sequence_mean
```

> **Upgrading an interrupted run:** If your run has a bootstrap rollout snapshot but no trainer checkpoint, resume with the original NeMo-RL version and config.
> Save a trainer checkpoint, then upgrade NeMo-RL and migrate the config.
> Removing `token_level_loss` can make the new version reject an older bootstrap snapshot.

Writing $\ell_{i,t}$ for the per-token objective of token $t$ in response $o_i$ — the quantity inside the expectation in the formula above — $|o_i|$ for the number of unmasked tokens in that response, and $N$ for the number of valid responses:

$$
L_{\text{token}}(\theta) = \frac{1}{\sum_{i=1}^{N} |o_i|} \sum_{i=1}^{N} \sum_{t=1}^{|o_i|} \ell_{i,t}
\qquad\qquad
L_{\text{seq}}(\theta) = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \ell_{i,t}
$$

Both denominators — $\sum_i |o_i|$ and $N$ — are counts over the whole global batch, not over a single microbatch. Each microbatch divides by the global count and contributes a partial sum, so the microbatch losses can simply be summed to recover the global-batch loss. See [Loss Functions](/design-docs/loss-functions) for how that normalization factor is computed and passed in.

The same choice also normalizes the KL penalty term, so `reference_policy_kl_penalty` is applied on whichever scale you select.

#### Equal prompt-group token means

`loss_fn.normalization: group_token_mean` opts into a token mean within each
complete rollout prompt group, followed by an equal mean over groups with
positive valid token mass. The default `global_token_mean` gives every valid
token equal weight; `sequence_mean` gives every response equal weight.

| Reduction | Weighting |
| --- | --- |
| Global token mean | Every valid token has equal weight across the batch. |
| Sequence mean | Every response has equal weight; its tokens share that weight. |
| Group token mean | Every prompt group has equal weight; all valid tokens across its responses share that weight. |

SingleController's Megatron streaming path rejects active MoE balancing losses
and router z-loss with either sequence or group normalization: their mixed
gradients cannot receive a separate denominator at step completion.

This mode requires v2 SingleController GRPO, Megatron, token-level importance
ratios, and masks finalized in the advantage stage. Detached MTP heads are supported:
the worker normalizes their gradients by valid tokens independently of the
policy's group denominator. It rejects attached MTP with a nonzero loss weight,
active MoE auxiliary losses, in-loss sequence filtering, positive-example NLL,
and OPD. Draft training retains its existing independent normalization and
backend restrictions, including the prohibition on packed deferred draft loss.

`GroupTokenMeanReduction` declares one extra field,
`group_token_mean_inverse_tokens`. Setup registers the declared fields before
producers start, and the controller requests the same fields for training. The
advantage stage calls `prepare_batch` after finalizing masks; the group reducer
checks complete rollout groups and returns a float32 `1 / T_g` scalar per
response. Global-token and sequence reducers declare no extra fields and return
no prepared tensors. `T_g` includes all valid generated tokens before IS
filtering, including zero-advantage tokens. Excluded groups receive zero.
Packing preserves these row weights. The split worker accumulates `L_i / T_g`
across chunks and DP ranks, recovering the group count once at optimizer-step
finish; TP/CP/PP replicas do not add group counts. Actor and reference-KL
objectives use this denominator, while token diagnostics retain their original
token denominator. IcePop filtering never changes the group denominator.

#### An example of what this changes

Consider a batch of two responses — one 10 tokens long, one 1000 tokens long — where every token happens to have the same per-token value:

- Under `normalization: global_token_mean`, the denominator is $10 + 1000 = 1010$, so the long response accounts for about 99% of the update and the short one about 1%.
- Under `normalization: sequence_mean`, each response is averaged over its own length first, so the two contribute 50% each. Per token, that means each token of the short response carries roughly 100× the weight of each token of the long response.

That is arithmetic, not a recommendation — which weighting is preferable depends on the algorithm and the workload. See [Choosing a setting](#choosing-a-setting) below.

#### Objectives under each setting

`normalization` lives on `ClippedPGLossFn`, the loss shared by the policy-gradient algorithms. The table below writes out the full objective for each one under the global-token and sequence settings. To keep the expressions readable they show the base objective only; optional terms — the KL penalty, dual clipping (`ratio_clip_c`), and the importance-sampling correction (`use_importance_sampling_correction`) — are applied on top of it and are documented in the sections that follow.

Throughout, $r_{i,t} = \frac{\pi_\theta(o_{i,t})}{\pi_{\theta_{\text{old}}}(o_{i,t})}$ is the per-token probability ratio, $A_i$ is the advantage for response $i$, $\text{sg}(\cdot)$ is the stop-gradient operator, and $\varepsilon_{\text{low}}$, $\varepsilon_{\text{high}}$ are `ratio_clip_min`/`ratio_clip_max`.

| Algorithm | `normalization: global_token_mean` | `normalization: sequence_mean` |
| --- | --- | --- |
| **GRPO / PPO / DAPO** | $\frac{1}{\sum_i \lvert o_i\rvert} \sum_i \sum_t \min\big(r_{i,t} A_i,\ \text{clip}(r_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}) A_i\big)$ | $\frac{1}{N} \sum_i \frac{1}{\lvert o_i\rvert} \sum_t \min\big(r_{i,t} A_i,\ \text{clip}(r_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}) A_i\big)$ |
| **CISPO** (`use_cispo: true`) | $\frac{1}{\sum_i \lvert o_i\rvert} \sum_i \sum_t \text{sg}\big(\text{clip}(r_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})\big) A_i \log \pi_\theta(o_{i,t})$ | Not supported by this implementation; the loss constructor rejects `sequence_mean`. |
| **GSPO** (`sequence_level_importance_ratios: true`) | Not available — rejected at construction time, because the sequence-level ratio is mutually exclusive with token-level reduction. | $\frac{1}{N} \sum_i \frac{1}{\lvert o_i\rvert} \sum_t \min\big(s_i A_i,\ \text{clip}(s_i, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}) A_i\big)$, where $s_i = \Big(\frac{\pi_\theta(o_i)}{\pi_{\theta_{\text{old}}}(o_i)}\Big)^{1/\lvert o_i\rvert}$ |
| **REINFORCE / RLOO** (`disable_ppo_ratio: true`) | $\frac{1}{\sum_i \lvert o_i\rvert} \sum_i \sum_t A_i \log \pi_\theta(o_{i,t})$ | $\frac{1}{N} \sum_i \frac{1}{\lvert o_i\rvert} \sum_t A_i \log \pi_\theta(o_{i,t})$ |

Two notes on the table:

- The "not available" cells are enforced by assertions in `ClippedPGLossFn.__init__`, so an incompatible config fails immediately rather than training with a silently different objective.
- In the GSPO row, $s_i$ does not depend on $t$, so the inner $\frac{1}{\lvert o_i\rvert} \sum_t$ collapses and the objective reduces to one clipped term per response.

#### Losses that do not expose this parameter

Use `loss_fn.normalization` to choose how the GRPO/PPO policy loss is averaged.
This setting does not affect other losses, such as SFT or DPO; their averaging rules are fixed and listed below.

| Loss function | Used by | Normalization |
| --- | --- | --- |
| `NLLLossFn` | SFT | Token-level |
| `PreferenceLossFn` / `DPOLossFn` | DPO, RM | Sequence-level |
| `DistillationLossFn` | On-policy distillation | Token-level |
| `MseValueLossFn` | PPO critic | Token-level |
| `CrossTokenizerDistillationLossFn` | Cross-tokenizer distillation | Token-level |
| `DraftCrossEntropyLossFn` | Eagle3 draft training | Token-level |

#### How metrics are normalized

Some of the metrics logged during training follow `normalization`, and some do not. This matters when comparing runs: switching `normalization` changes the scale of `loss` and `kl_penalty`, but leaves the token-normalized diagnostics directly comparable.

The table below covers the metrics reported by `ClippedPGLossFn` (the GRPO/PPO family). Other algorithms report a different, generally smaller set.

| Behavior | Metrics |
| --- | --- |
| **Follows `normalization`** — global token mean, sequence mean, or group token mean | `loss`, `kl_penalty` |
| **Always token-normalized**, regardless of the setting | `probs_ratio`, `probs_ratio_clamped`, `token_mult_prob_error`, `token_abs_logprob_error`, `gen_kl_error`, `policy_kl_error`, `js_divergence_error`, `approx_entropy` |
| **Keyed on a different parameter** | `sampling_importance_ratio` follows `sequence_level_importance_ratios`; `is_oob_ratio` is sequence-normalized only for `truncated_importance_sampling_type: seq-mask-tis` |
| **Not normalized** — raw counts, per-microbatch means, or extrema combined with min/max | `num_valid_samples`, `positive_nll_loss`, `probs_ratio_min`, `probs_ratio_max`, `probs_ratio_clamped_min`, `probs_ratio_clamped_max`, `num_masked_seqs_by_logprob_error`, `seq_logprob_error_valid_tokens`, `seq_logprob_error_valid_seqs` |

The authoritative list is the [`metric_normalizations` table in `ClippedPGLossFn`](https://github.com/NVIDIA-NeMo/RL/blob/1343b2f6fb92b4cced5e515e404595dcac627d98/nemo_rl/algorithms/loss/loss_functions.py#L372-L394), which is kept in sync with the metrics the loss returns.

#### Choosing a setting

GSPO requires sequence mean. CISPO supports global token mean and, on the supported SingleController path, group token mean. Vanilla GRPO supports all three; PPO supports global token and sequence means. The tradeoff is the weighting described above.

The argument most often made for token-level normalization comes from the [DAPO paper](https://arxiv.org/abs/2503.14476) (§3.3, "Token-Level Policy Gradient Loss"), in the context of long chain-of-thought training. Their reasoning is that under sequence-level normalization, "since all samples are assigned the same weight in the loss calculation, tokens within longer responses (which contain more tokens) may have a disproportionately lower contribution to the overall loss." They argue this cuts both ways: for high-quality long responses, "this effect can impede the model's ability to learn reasoning-relevant patterns within them." For low-quality ones, "excessively long samples often exhibit low-quality patterns such as gibberish and repetitive words. Thus, sample-level loss calculation, due to its inability to effectively penalize those undesirable patterns in long samples, leads to an unhealthy increase in entropy and response length."

This is one reported result on one class of workloads, not a settled rule. The original [GRPO paper](https://arxiv.org/abs/2402.03300) formulates the loss at the sequence level. If response lengths in your workload are fairly uniform, the two settings differ little; the gap widens as the length distribution spreads out. Treat it as a hyperparameter worth sweeping rather than a setting with a known-correct value, and if you change it mid-project, expect the absolute scale of `loss` and `kl_penalty` to shift even when nothing else has.

### Improvements to the GRPO Loss Formulation for Stability and Accuracy

#### On-Policy KL Approximation

This feature is controlled by the parameter `use_on_policy_kl_approximation`. It enables the use of an estimator for KL divergence based on [Schulman (2020)](http://joschu.net/blog/kl-approx.html), which is both unbiased and guaranteed to be positive.

$$
D_{\text{KL}} (\pi_\theta || \pi_\text{ref}) \approx E_{x \sim \pi_{\theta}} \Big[ \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - \log \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - 1 \Big]
$$

Note that the loss function above samples from $\pi_{\theta_{\text{old}}}$ instead of $\pi_\theta$, meaning that the KL approximation is off-policy if we use samples from $\pi_{\theta_{\text{old}}}$. This is the default formulation used in the [original GRPO paper](https://arxiv.org/abs/2402.03300). In order to use an _on-policy_ KL approximation while sampling from $\pi_{\theta_{\text{old}}}$, we can incorporate importance weights:

$$
\begin{align*}
D_{\text{KL}} (\pi_\theta || \pi_\text{ref}) &\approx E_{x \sim \pi_{\theta}} \Big[ \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - \log \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - 1 \Big] \\
&= \sum_x \pi_{\theta}(x) \Big[ \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - \log \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - 1 \Big] \\
&= \sum_x \pi_{\theta_{\text{old}}}(x) \frac{\pi_{\theta}(x)}{\pi_{\theta_{\text{old}}}(x)} \Big[ \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - \log \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - 1 \Big] \\
&= E_{x \sim \pi_{\theta_\text{old}}} \frac{\pi_{\theta}(x)}{\pi_{\theta_{\text{old}}}(x)} \Big[ \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - \log \frac{\pi_\text{ref}(x)}{\pi_\theta(x)} - 1 \Big] \\
\end{align*}
$$

To enable the on-policy KL approximation, set the config `use_on_policy_kl_approximation=True` in the `ClippedPGLossConfig`. By default, we set this config to False to align with standard GRPO.

#### Importance Sampling Correction
This feature is controlled by the parameter `use_importance_sampling_correction`. It applies importance sampling to adjust for discrepancies between the behavior policy and the target policy, improving the accuracy of off-policy estimates. The policy we use to draw samples, $\pi_{\theta_{\text{old}}}$, is used in both the inference framework and the training framework. To account for this distinction, we refer to the inference framework policy as $\pi_{\text{inference}}$ and the training framework policy as $\pi_{\text{training}}$. As noted in [Adding New Models](/guides/adding-new-models#understand-discrepancies-between-backends), it is possible for the token probabilities from $\pi_{\text{training}}$ and $\pi_{\text{inference}}$ to have discrepancies (from numerics, precision differences, bugs, etc.), leading to off-policy samples. We can correct for this by introducing importance weights between $\pi_{\text{training}}$ and $\pi_{\text{inference}}$ to the first term of the loss function. 

Let $f_\theta(x) = \min \Big(\frac{\pi_\theta(x)}{\pi_{\theta_{\text{old}}}(x)}A_t, \text{clip} \big( \frac{\pi_\theta(x)}{\pi_{\theta_{\text{old}}}(x)}, 1 - \varepsilon, 1 + \varepsilon \big) A_t \Big)$ represent the first term of loss function. Then,

$$
\begin{align*}
E_{x \sim \pi_\text{training}} f_\theta(x) &= \sum_x \pi_\text{training}(x) f_\theta(x) \\
&= \sum_x \pi_\text{inference}(x) \frac{\pi_\text{training}(x)}{\pi_\text{inference}(x)} f_\theta(x) \\
&= E_{x \sim \pi_\text{inference}} \frac{\pi_\text{training}(x)}{\pi_\text{inference}(x)} f_\theta(x)
\end{align*}
$$

By multiplying the first term of the loss function by the importance weights $\frac{\pi_\text{training}(x)}{\pi_\text{inference}(x)}$, we can correct for the distribution mismatch between $\pi_{\text{training}}$ and $\pi_{\text{inference}}$ while still sampling from $\pi_{\text{inference}}$.

To enable the importance sampling correction, set the config `use_importance_sampling_correction=True` in the `ClippedPGLossConfig`. By default, we set this config to False to align with standard GRPO.

##### Sequence masking and actor importance weights

With `truncated_importance_sampling_type: seq-mask-tis`, the gate keeps or masks an entire physical row. In [Forest training](/guides/context-compaction), a row is a segment and sequence masking requires Reinforce++ with the `ratio` gate and a positive lower bound.

`is_correction_gating: ratio` (the default) compares the geometric mean of the valid-token importance ratios against `[truncated_importance_sampling_ratio_min, truncated_importance_sampling_ratio]`. `binary_kl` instead compares the mean sampled-token Bernoulli KL from rollout to training probabilities, and `tv` compares the mean absolute difference $|p_{\text{rollout}} - p_{\text{train}}|$. For `binary_kl` and `tv`, set `truncated_importance_sampling_ratio` to the upper divergence threshold $\delta$ and omit `truncated_importance_sampling_ratio_min` or set it to `null` or a nonpositive value. Both divergence gates reject a row if a valid token has a nonfinite rollout or trainer log probability.

Passing the gate does not cap individual token importance weights. To bound them separately, set `actor_importance_sampling_ratio_min` and `actor_importance_sampling_ratio_max`. The defaults (`0.0` and `null`) leave finite weights unchanged. Setting both to `1.0` gives each retained finite weight a value of `1.0`; rejected and non-finite weights stay at `0.0`.

ICE-POP and adaptive PPO clip filter raw ratios before applying the actor bounds. For example, with `truncated_importance_sampling_type: icepop`, a ratio of `100` fails the `[0.5, 5.0]` filter even if `actor_importance_sampling_ratio_max` is `2.0`.

`is_oob_ratio` uses the sample loss weights. Sequence gating reports the rejected share of the total row weight. ICE-POP and adaptive PPO clip report the filtered share of the total token weight. Plain `tis` measures the share outside the TIS range after applying actor bounds and before clamping to the TIS range. The actor and TIS ranges must overlap.

##### Adaptive PPO clip

`truncated_importance_sampling_type: adaptive-ppo-clip` filters tokens by importance weight $w$ according to the sign of their advantage, with an upper bound that adapts to policy entropy. It is intended for async RL and requires `force_on_policy_ratio: true`. It also requires `metrics_level: full` (the default), because the trainer reads `approx_entropy` to update the bound:

```yaml
loss_fn:
  use_importance_sampling_correction: true
  force_on_policy_ratio: true
  truncated_importance_sampling_type: adaptive-ppo-clip
  truncated_importance_sampling_ratio: 2.5      # base upper bound for A > 0
  truncated_importance_sampling_ratio_min: 0.4  # lower bound for A < 0
  truncated_importance_sampling_adaptive_target_entropy: 0.3
  truncated_importance_sampling_adaptive_k_step: 0.25
  truncated_importance_sampling_adaptive_k_max: 1.0
  truncated_importance_sampling_adaptive_outer_bound: 50.0
  sequence_level_importance_ratios: false
```

The loss zeroes the weight of negative-advantage tokens with $w$ below `truncated_importance_sampling_ratio_min`, positive-advantage tokens with $w$ above `truncated_importance_sampling_ratio + k`, and every token with $w$ above `truncated_importance_sampling_adaptive_outer_bound`. `is_oob_ratio` reports the fraction of filtered tokens.

The offset $k$ starts at 0. After each training step, the trainer compares the step's `approx_entropy` with `truncated_importance_sampling_adaptive_target_entropy`: entropy above the target lowers $k$ by `truncated_importance_sampling_adaptive_k_step`, and entropy below the target raises it by the same amount. $k$ is clamped between 0 and `truncated_importance_sampling_adaptive_k_max`. The legacy GRPO trainers and the single controller log `cur_adaptive_ppo_clip_k`, the $k$ each step trained with, and save the updated $k$ in checkpoints so a resumed run continues from the same bound. The legacy PPO trainer rejects this mode. Sequence-level importance ratios are not supported. [Score centering](/guides/score-centering) composes with this mode, filtering its sampler-expected correction with the same bounds. See the [MAI-1 paper](https://microsoft.ai/pdf/mai-thinking-1.pdf) for more details.

#### Single-forward sequence-logprob filtering

For Megatron GRPO, enable `loss_fn.seq_logprob_error_in_loss` to apply the absolute sequence-logprob error threshold inside the training loss. This avoids the standalone policy-logprob forward even when `grpo.seq_logprob_error_threshold` is set:

```yaml
grpo:
  seq_logprob_error_threshold: 2.0
  skip_reference_policy_logprobs_calculation: true
  masked_reward_policy: include
loss_fn:
  seq_logprob_error_in_loss: true
  force_on_policy_ratio: true
  normalization: global_token_mean
  reference_policy_kl_penalty: 0.0
```

The default is `false`, retaining the existing pre-training check. This mode requires the `grpo` advantage estimator and one optimizer update per rollout batch (`force_on_policy_ratio`'s existing constraint). It supports synchronous and legacy asynchronous training, including sequence packing, and gradient accumulation, and SingleController GRPO without `token_capture.forest.enabled`.

Setup rejects combinations that would change surviving samples' advantage statistics when filtering moves into the loss:

| Algorithm | Required with `loss_fn.seq_logprob_error_in_loss: true` | To retain the other setting |
|---|---|---|
| GRPO, any supported trainer | `grpo.masked_reward_policy: exclude_infra` (the default) or `include` | Set `seq_logprob_error_in_loss: false` to use `exclude`. |
| SingleController PPO | `ppo.adv_estimator.normalize_advantages: false` and `ppo.ppo_epochs: 1` | Set `seq_logprob_error_in_loss: false` to normalize advantages over the filtered batch. |

GRPO computes its baseline before the training forward. Under `include` and `exclude_infra`, rejected rows intentionally still contribute their rewards; under `exclude`, the rejected rows must be known before computing that baseline. PPO uses GAE rather than GRPO's reward-participation setting: its optional normalization needs the final response-token mask, so late rejection is incompatible with normalization even for full-batch execution. Disabling in-loss filtering keeps the threshold enabled and restores the separate policy-logprob pass.

SingleController PPO supports in-loss filtering with streaming or full-batch execution when the table's requirements hold; the legacy PPO trainer rejects this mode. The policy step writes its rejections into `sample_mask`, so the critic trains on the same rows as with the separate pass. Critic-warmup steps (`ppo.policy_training_start_step`) run the separate pass because the policy loss does not run then. Automodel, KL-in-reward, MTP, draft training, positive-example NLL, and distillation are not supported by this mode. A reference-model forward is still needed if reference KL is enabled; the example disables it. Existing recipes using MTP, distillation (`mopd`), or Automodel must first satisfy these constraints.

Environment rejection, overlong filtering, zero dataset weights and empty responses are known before advantage calculation. They do not require an additional restriction. Importance-sampling rejection (`seq-mask-tis`, ICEPOP and adaptive clipping) and policy-support filtering remain loss-local in both modes; they do not retroactively remove rewards from advantage statistics. `masked_reward_policy: exclude` therefore refers to masks available before advantage calculation, not every token later assigned zero actor loss.

The [Qwen2.5-Math-1.5B single-forward recipe](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/recipes/llm/grpo-qwen2.5-math-1.5b-instruct-1n8g-megatron-single-forward.yaml) provides a complete configuration for one node with eight GPUs. The comparison below used two GB300 nodes with four GPUs each, with overrides `cluster.num_nodes=2 cluster.gpus_per_node=4 cluster.segment_size=2`. The reported step times therefore do not describe the recipe's default topology and also depend on the benchmark hardware and runtime.

The loss computes the same mean `exp(abs(policy_logprob - generation_logprob))` over valid response tokens, using detached logprobs from the training forward. Both seq_logprob_error_in_loss true and false ignore nonfinite logprobs at masked-out positions. Rejected sequences contribute zero loss but are still processed by the batched forward/backward. The worker sums survivor counts over every microbatch and DP rank, then rescales accumulated gradients before gradient clipping and the optimizer step. Thus the denominator excludes threshold-rejected tokens, regardless of how sequences were packed. Existing `seq-mask-tis` remains active: TIS-only failures still count in that denominator. An optimizer batch with no surviving response tokens raises an error before the optimizer or scheduler updates.

Loss-local filtering does not alter the rollout tensors or reward-group advantages. Because it evaluates the training forward rather than a separate inference forward, FP8 scale history, packing, and other numerical differences can change which sequences pass. Bitwise equivalence is not expected. The training metrics report `num_masked_seqs_by_logprob_error`, `seq_logprob_error_valid_tokens`, and `seq_logprob_error_valid_seqs`; separate-pass sequence-error summary metrics are omitted rather than reported as placeholders. In this mode, all three counts are weighted by `sample_mask`: the masked sequence metric sums the weights of newly rejected sequences, and the valid token and sequence metrics sum surviving weights. With fractional sample weights, `num_masked_seqs_by_logprob_error` can therefore be fractional, unlike the integer count emitted by the separate-forward filter.

Measure end-to-end step time and reward/gradient-norm trajectories on the target recipe when comparing the modes. The avoided policy-logprob forward must be weighed against the device synchronization before gradient rescaling and the forward/backward work on rejected sequences. The rescaling restores normalization over surviving tokens before clipping; it does not introduce a different clipping threshold.

The following Qwen2.5-Math-1.5B comparison shows both modes over 450 steps with seed 42 on eight GB300 GPUs (two nodes). The reward curves closely track, with a 17.8% reduction in mean step time over steps 51–450 (6.69 seconds with in-loss filtering versus 8.14 seconds with separate-forward filtering).

![Train reward, token multiplicative probability error, step time, and gradient norm for single-forward versus separate-forward sequence-logprob filtering.](../assets/grpo-qwen-single-forward-comparison.png)

#### Overlong Filtering

This feature is controlled by the parameter `overlong_filtering`. It filters out sequences that exceed a predefined maximum length, helping maintain computational efficiency and model stability. When `overlong_filtering=True`, samples that reach `max_total_sequence_length` without producing an end-of-text token are excluded from loss computation. This reduces noise from penalizing generations that may be high-quality but exceed the sequence length limit.

The implementation modifies the loss calculation as follows:

For each sample $i$ in the batch:

$$
\text{truncated}_i = \begin{cases} 
1 & \text{if sample } i \text{ reached max length without EOS} \\ 
0 & \text{otherwise} 
\end{cases}
$$

The sample mask becomes (let m_i denote the sample mask and ℓ_i denote the loss multiplier):

$$
m_i = \ell_i \cdot (1 - \text{truncated}_i)
$$

This results in the effective loss:

$$
L_{\text{effective}} = \sum_{i} m_i \cdot L_i
$$

where $L_i$ is the per-sample loss. Truncated samples contribute 0 to the gradient update. Under the default `grpo.masked_reward_policy: exclude_infra`, and under `include`, they remain in the batch for reward baseline calculations; `exclude` removes them from the statistics as well (see [Masked rewards in advantage statistics](#masked-rewards-in-advantage-statistics)).

To configure:
```yaml
grpo:
  overlong_filtering: false  # default
```

Set `overlong_filtering` to true when training on tasks where truncation at the maximum sequence length is expected, such as long-form reasoning or mathematical proofs.

#### Per-Environment Settings

In a multi-environment NeMo-Gym run, `grpo.agent_overrides` sets `overlong_filtering` and `adv_estimator.normalize_rewards` for one environment's rows. Unset fields inherit the run-wide value, and environments without an entry keep the run-wide values.

```yaml
grpo:
  overlong_filtering: false                 # run-wide
  adv_estimator: {normalize_rewards: true}  # run-wide
  agent_overrides:
    rubric_judge_agent:
      overlong_filtering: true   # this environment's truncated rows leave the loss
      normalize_rewards: false   # no division by the group's reward std
```

| Field | Replaces |
|---|---|
| `overlong_filtering` | `grpo.overlong_filtering` |
| `normalize_rewards` | `grpo.adv_estimator.normalize_rewards` (needs `adv_estimator.name: grpo`) |

- **Key.** Each key is the rows' attribution key, the same key as `grpo.length_penalty.agent_overrides`: the NeMo-Gym agent name for flat rows, and the `task_id.taskset` for materialized task rows (see [NeMo Gym integration](/design-docs/nemo-gym-integration)). Use the name that appears in the `<name>/reward/*` metrics. A key that matches no row is ignored. Keys that contain `:` must be set in YAML, not as a Hydra command-line override.
- **Where it works.** SingleController with `token_capture.enabled: true` only, because the token-capture finalizer tags each row with its key. SingleController rejects overrides without token capture. The legacy GRPO entrypoint rejects all agent overrides before setup.
- **Dynamic sampling.** With `use_dynamic_sampling: true` and `masked_reward_policy: exclude`, an `overlong_filtering` override must equal the run-wide value, because dynamic sampling votes with the run-wide flag.
- **Metrics.** `num_masked_seqs_by_overlong_filtering/<key>` counts each configured key's rows that overlong filtering removed, and `num_rows_without_agent_tag` counts rows that fell back to the run-wide values (expected 0). Forest runs (`token_capture.forest.enabled`) do not log these two metrics.

#### Advantage Clipping

After advantage normalization, per-token advantages can become very large when the per-prompt reward standard deviation is small. The optional `advantage_clip_low` and `advantage_clip_high` parameters clamp normalized advantages to a bounded range before policy training.

When both values are `null` (the default), no clipping is applied. When set, advantages are clamped after normalization:

$$
A_{\text{clipped}} = \text{clamp}(A,\ \text{advantage\_clip\_low},\ \text{advantage\_clip\_high})
$$

To configure:
```yaml
grpo:
  advantage_clip_low: null   # default: no lower bound
  advantage_clip_high: null  # default: no upper bound
```

Set explicit bounds (for example, `-5.0` and `5.0`) when small reward variance produces extreme normalized advantages that destabilize training.

#### Top-p and top-k filtering

The implementation aligns with vLLM’s top-p and top-k filtering by applying an equivalent process to the logits.

Because the trainer replays the filters, the logprobs vLLM reports must also be the filtered ones: training with top-p or top-k requires `policy.generation.vllm_cfg.logprobs_mode: processed_logprobs` (setup raises otherwise; `vllm_cfg` takes precedence over `vllm_kwargs`). Requests served through the vLLM HTTP server (NeMo-Gym rollouts) are pinned to the configured `top_k`, to `min_p=0` and to `repetition_penalty=1`, which the trainer does not replay. The vLLM engine also runs with `generation_config: vllm` unless `policy.generation.vllm_kwargs.generation_config` sets another value, so vLLM takes no sampling defaults, including the default `max_tokens`, from the model's `generation_config.json`; end-of-sequence tokens still come from that file. For the same reason the server rejects a request whose `top_k` differs from the configured value, or that sets `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty` or `logit_bias` to anything but its neutral value. This applies to every NeMo-Gym run, with or without top-k/top-p. Calls that Gym marks with the header `x-ng-sampling: null` are the exception, for example an LLM judge that a resources server calls on `policy_model`. The server does not check or pin their sampling.

When top-p or top-k filtering is enabled, the following conventions apply:

- **`curr_logprobs` and `prev_logprobs`** are computed *with* filtering applied, for compatibility with the actor loss.
- **`reference_policy_logprobs`** is computed *without* filtering (see the `use_reference_model` in the policy worker).
- **KL divergence** uses `curr_logprobs_unfiltered`(`curr_logprobs` *without* filtering) so that it is consistent with the reference policy logprobs.
- **Invalid policy support** caused by disagreement on the top-k/top-p filtered set is excluded from actor ratios, actor-loss reduction, KL-in-reward, OPD advantages, and sequence-error checks. Excluded positions still count toward global token/sequence normalization. The shared `token_mask` stays unchanged so the unfiltered reference KL still uses valid response tokens. Diagnostic JSONL dumps represent nonfinite log probabilities as `null`; the training tensors retain their original values.

Alternatively, [Sampler Replay](/guides/sampler-replay) (`policy.generation.sampler_replay.enabled: true`, SingleController with NeMo Gym and vLLM) renormalizes over the set of tokens the sampler actually drew from, read from its captured top-K head, instead of recomputing the filters. The sampled token is then always inside the support. Score centering under top-k/top-p requires it.

Under tensor parallelism (TP), enabling top-p or top-k adds communication overhead. The vocabulary is sharded across GPUs (vocab-parallel), while top-p and top-k require full-vocabulary probabilities. A naive all-gather of logits would require large additional memory. The implementation therefore switches to a batch–sequence-parallel layout via all-to-all communication, applies filtering over the full vocabulary, then switches back, avoiding materialization of the full vocabulary on any single rank.

## Advantage Estimation

### Leave-one-out baseline and reward normalization

For a prompt with $N$ rollouts and rewards $r_1 \dots r_N$, `use_leave_one_out_baseline: true` gives rollout $i$ the baseline

$$
b_i = \frac{1}{N-1} \sum_{j \neq i} r_j
$$

and `normalize_rewards: true` divides by the spread of that same set:

$$
A_i = \frac{r_i - b_i}{\sigma_i + \epsilon}
$$

where:

- $\sigma_i$ is the sample standard deviation of $\{ r_j \}_{j \neq i}$
- $\epsilon = 10^{-6}$
- both $b_i$ and $\sigma_i$ use the other $N-1$ rollouts, never $r_i$

If those $N-1$ rewards are all equal, their true standard deviation is zero and there is no meaningful scale for normalization. NeMo RL skips the division for that rollout:

$$
A_i = r_i - b_i \quad \text{when} \quad \min_{j \neq i} r_j = \max_{j \neq i} r_j
$$

So for $r = [0,\ 0.95,\ 0.95,\ 0.95,\ 0.95,\ 0.95,\ 0.95,\ 0.95]$, rollout 1 gets $A_1 = -0.95$. The `std` division is manually skipped to avoid dividing by FP32 rounding errors from computing the difference between the square of the mean and the mean of the square.

Two consequences:

- $A_i$ is on the raw reward scale while its peers are on the normalized scale.
- Only groups that have exactly the same reward (after LOO) will skip normalization.
Small `std` that is not a consequence of rounding errors will not be skipped.

Dynamic sampling uses a separate whole-group test, $\min_j r_j = \max_j r_j$ over all $N$, so a prompt group is kept or dropped together, independently of leave-one-out baseline semantics.

### Full-group standard deviation

With the `grpo` estimator, `adv_estimator.full_group_std: true` keeps the baseline $b_i$ above but normalizes every rollout in the group by one shared scale:

$$
A_i = \frac{r_i - b_i}{\sigma + \epsilon}
$$

where $\sigma$ is the sample standard deviation (`correction=1`) of all valid rewards in the group, including $r_i$. Masked rows do not contribute to $\sigma$ and get zero advantage, and a group whose valid rewards are all equal gets $\sigma = 0$ and zero advantages. For the example above, $\sigma \approx 0.336$, so rollout 1 gets $A_1 \approx -2.83$ instead of $-0.95$ and every other rollout gets $A_i \approx 0.40$.

The option is rejected for other estimators, with `normalize_rewards: false`, and when set at all with `use_leave_one_out_baseline: false`, where $\sigma_i$ already covers the whole group. The default `null` keeps the per-rollout $\sigma_i$.

## Metrics
This feature is controlled by the parameters `wandb_name` and `tb_name`. We track a few metrics during training for scientific experimentation and to validate correctness as the run progresses.

`loss_fn.metrics_level` defaults to `full`, preserving all diagnostics described below. Set it to `minimal` to skip optional diagnostic kernels; the loss and objective bookkeeping remain unchanged. Both modes report `token_mult_prob_error`, `token_abs_logprob_error`, and `gen_prev_logprob_mismatch_tokens` to monitor training–generation logprob mismatch.
`loss_fn.enable_torch_compile` can be enabled separately to compile the tensor-only actor objective (it is opt-in because backend and distributed-layout support should be validated first).

### Multiplicative Token Probability Error
This feature is controlled by the parameter `token_mult_prob_error`. It measures the error introduced when token probabilities are scaled multiplicatively, which can affect model calibration and output consistency. This is equal to the 'Logprob consistency metric' defined in [Adding New Models](/guides/adding-new-models#importance-of-log-probability-consistency-in-training-and-inference):

$$
\text{token-mult-prob-error} = \frac{1}{n}\sum_{i=1}^{n\text{(tokens)}}\exp\left(\left\|\text{log-train-fwk}_i - \text{logprobs-inference-fwk}_i\right\|\right)
$$

Intuitively, this measures the average multiplicative probability error for sampled tokens, where samples are drawn as $x \sim \pi_{\text{inference-framework}}$. The purpose of this is to highlight any obvious sampling errors or discrepancies between the inference backend and training framework. If it trends upward steeply over the course of training past $\sim 1-2\%$, there is usually a problem with how your weights are being updated. If these metrics are very spiky, they can indicate a bug in the inference framework or buggy weight refitting.

### Mismatched Logprob Token Count
`gen_prev_logprob_mismatch_tokens` counts the valid tokens whose generation logprob differs from the training logprob; a NaN counts as a difference. It is a raw count, not normalized by tokens or sequences. A run with zero train/generation mismatch reports 0 on every step, including differences too small to move `gen_kl_error` away from 0.

### Absolute Token Logprob Error

`token_abs_logprob_error` averages the absolute difference between the previous policy's logprob and the generation logprob for the sampled token, in nats. Each of the $n$ valid tokens has equal weight.

$$
\text{token-abs-logprob-error} = \frac{1}{n}\sum_{i=1}^{n} \left|\log p_{\mathrm{prev},i} - \log p_{\mathrm{gen},i}\right|
$$

### KL Divergence Error
This feature is controlled by the following metrics:
* `gen_kl_error`: $D_{\text{KL}}(P_{gen} || P_{policy})$
  - the generation distribution as ground truth
* `policy_kl_error`: $D_{\text{KL}}(P_{policy} || P_{gen})$
  - the policy (training) distribution as ground truth
* `js_divergence_error` or (Jensen–Shannon divergence): $(D_{\text{KL}}(P_{policy} || P_{m}) + D_{\text{KL}}(P_{gen} || P_{m})) / 2$, where $P_{m} = (P_{policy} + P_{gen}) / 2$
  - uses the mean mixture distribution as reference

According to the paper [When Speed Kills Stability: Demystifying RL Collapse from the Training-Inference Mismatch](https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda), `gen_kl_error` was introduced (referred to as `vllm-kl` in the paper) as the key metric to measure the mismatch between the policy and generation distributions. Empirically, the mismatch is approximately 1e-3, and the divergence is larger for low-probability tokens as predicted by the generation inference engine (like vLLM).

The three divergence metrics provide complementary perspectives on distribution mismatch. For example:

We observed a case where vLLM assigned a disproportionately high probability to a single rare token, causing significant logprob error spikes (especially in MoE architectures):

```text
# extreme example
1. Position 4559: 'au' (ID: 1786)
   logp_gen     (from vLLM):      -5.xxx
   logp_policy (from Mcore):      -15.xxx
```
Assuming other tokens have near-zero divergence, this single token's metrics with `kl_type=k3` are:

* `gen_kl_error`: exp(-15 + 5) - (-15 + 5) - 1 ≈ 9 (moderate mismatch)
* `policy_kl_error`: exp(-5 + 15) - (-5 + 15) - 1 ≈ 22,015 (severe mismatch dominating the metric)
* `js_divergence_error`: ≈ 9, close to `gen_kl_error` since the mixture distribution (~-5.69) is dominated by the higher-probability value (logp_gen in this example)

Ideally, all KL divergence metrics should be close to 0, with values below 1e-3 considered acceptable. Investigate any metric that shows spikes above this threshold.

### Sampling Importance Ratio
`sampling_importance_ratio` reports the mean actor importance weight between $\pi_{\text{training}}$ and $\pi_{\text{inference}}$, not the clipped PPO/GRPO policy ratio. The actor loss reports it when `loss_fn.metrics_level` is `full`. In `minimal` mode, it is only reported when `use_importance_sampling_correction` is enabled. Full-vocabulary distillation skips the actor loss and this metric.

For raw token ratios with equal positive sample weights and no support filtering, the metric is $\frac{1}{|T|}\sum_{t \in T}\frac{\pi_{\text{training}}(t)}{\pi_{\text{inference}}(t)}$, where $T$ is the set of valid tokens in the global batch.

Similar to [Multiplicative Token Probability Error](#multiplicative-token-probability-error), the raw ratio measures the bias between your inference backend and training framework rather than the variance, since it does not take the absolute value of the error. With some noise, the raw ratio should hover around 1.

Full metrics apply actor weight bounds even when [Importance Sampling Correction](#importance-sampling-correction) is off; in that case the weights do not affect the loss. With correction on, the metric also reflects truncation and filtering. Setting `actor_importance_sampling_ratio_min` and `actor_importance_sampling_ratio_max` to `1.0` fixes only **retained finite weights** at `1.0`. Filtered tokens contribute zero and still count in the mean.

For example, take two equally weighted rows with the same number of valid tokens, all supported by the policy. With both actor bounds set to `1.0`, if `seq-mask-tis` keeps one row and rejects the other, their token weights are `1` and `0`, so `sampling_importance_ratio` is `0.5`. Halving the rejected row's sample weight changes the mean to `2/3` and `is_oob_ratio` to `1/3`. Use the KL or probability-error metrics to diagnose raw inference/trainer mismatch when weights are bounded.

### Entropy
This feature is controlled by the parameter `approx_entropy`. It estimates the entropy of the policy distribution, which can be used to encourage exploration and prevent premature convergence during training. We roughly approximate the entropy of the LLM's distribution throughout training by calculating:

$$
E_{s \sim \pi_{\text{inference}}(x)}[-\frac{\pi_{\text{training}}(x)}{\pi_{\text{inference}}(x)}log(\pi_{\text{training}}(x))]
$$

This expectation is estimated using the rollouts in each global training batch as Monte Carlo samples. The ratio of $\pi$ values in the formula serves to apply importance correction for the mismatch between the training policy during a single GRPO step and the inference-time policy used to sample states.

We use this to track if our models are experiencing entropy collapse too quickly during training (as is quite common). This is a fairly rough Monte Carlo approximation, so we wouldn't recommend using this directly for an entropy bonus or otherwise backpropagating through this. You can take a look at NeMo Aligner's [implementation](https://github.com/NVIDIA/NeMo-Aligner/blob/main/nemo_aligner/utils/distributed.py#L351) of a full entropy calculation if you're interested (work-in-progress efficient calculation in NeMo RL).

### GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization
GDPO is a reinforcement learning optimization method designed for multi-reward training. While existing approaches commonly apply Group Relative Policy Optimization (GRPO) in multi-reward settings, the authors show that this leads to reward advantages collapse, reducing training signal resolution and causing unstable or failed convergence. GDPO resolves this issue by decoupling reward normalization across individual rewards, preserving their relative differences and enabling more faithful preference optimization. 

For a group of  $N$ rewards and  $G$ samples per group, GDPO normalizes each reward independently:

$$
A_n^{(i,j)} = \frac{r_n^{(i,j)} - \text{mean}\{r_n^{(i,1)}, \ldots, r_n^{(i,G)}\}}{\text{std}\{r_n^{(i,1)}, \ldots, r_n^{(i,G)}\} + \epsilon}
$$

The normalized group advantage is then aggregated across rewards:

$$
A^{(i,j)} = \sum_{n=1}^{N} w_n A_n^{(i,j)}
$$

The final per-batch normalization produces:

$$
\hat{A}^{(i,j)} = \frac{A^{(i,j)} - \text{mean}_{i',j'}\{A^{(i',j')}\}}{\text{std}_{i',j'}\{A^{(i',j')}\} + \epsilon}
$$

Here,  $\text{mean}_{i',j'}\{A^{(i',j')}\}$ and  $\text{std}_{i',j'}\{A^{(i',j')}\}$ denote statistics over all groups in the batch.

To enable GDPO for multi-reward RL training, simply set:
```text
grpo:
  adv_estimator:
    name: "gdpo"
    normalize_rewards: true
    use_leave_one_out_baseline: false
```
Note that this method only has an effect when training involves more than one reward function.

GDPO also runs on the Single-Controller path, for multi-reward native environments and for NeMo Gym rollouts, with or without token capture; see [Known Missing Features](/guides/single-controller#known-missing-features) for its limits there.

#### Per-reward weights

Set `reward_weights` by component name when training on multiple environments. Use the names returned by the verifier, without the `reward/` prefix. GDPO uses the configured weight for each component present in the current batch. A component with no configured weight raises a `ValueError`.

```yaml
grpo:
  adv_estimator:
    name: gdpo
    reward_weights: {correctness: 1.0, format: 0.5, schema_valid: 0.25}
```

Omitting `reward_weights` gives every component weight 1.0.

#### Comparing GDPO against a GRPO baseline

The clearest way to see GDPO's effect is a matched comparison on the same multi-reward environment, changing only the advantage estimator. `examples/configs/gdpo_math_1B.yaml` runs GDPO; the GRPO control is the same config with `adv_estimator.name=grpo` (plus a separate checkpoint dir and logger run name so the two runs don't clobber each other):

```text
# GDPO
uv run examples/run_grpo.py --config examples/configs/gdpo_math_1B.yaml
# GRPO control on the SAME multi-reward env — only the advantage estimator changes
uv run examples/run_grpo.py --config examples/configs/gdpo_math_1B.yaml \
    grpo.adv_estimator.name=grpo \
    checkpointing.checkpoint_dir=results/grpo_math_1B_control \
    logger.wandb.name=grpo-math-1b-control
```

For intuition on why this matters, see the advantage-collapse example in the [GDPO paper](https://arxiv.org/abs/2601.05242): two responses with the same total reward but different composition (e.g. `(1, 0)` vs. `(0, 1)`) receive an identical advantage under GRPO but distinct advantages under GDPO.

#### What to measure

The headline metric is per-reward convergence, not just aggregate reward. NeMo-RL does not log per-component rewards out of the box (only `total_reward` aggregates are logged), but the components are available as `reward/<name>` keys (e.g. `reward/correctness`) in the rollout batch — add your own logging for them and compare the GDPO and GRPO curves:

- Under GRPO, expect components to move together, or low-variance components to stall as their signal is swamped by the dominant term in the sum.
- Under GDPO, expect each component to improve on its own schedule.
- Watch the per-prompt advantage spread: if distinct reward combinations produce near-identical advantages under GRPO, that is the collapse GDPO is meant to fix.

#### Practical notes

- **Reward scaling applies per component.** `reward_scaling` rescales each `reward/<name>` component as well as `total_reward`, so keep components on comparable scales or rely on GDPO's per-component normalization.
- **Final batch normalization always runs.** In `GDPOAdvantageEstimator`, the final per-batch normalization applies regardless of `normalize_rewards` (which only gates the per-component std division). Account for this when reasoning about advantage magnitudes.

### FlashREINFORCE: One-Batch REINFORCE with Sequence Trust-Region Gating

[FlashREINFORCE](https://arxiv.org/abs/2611.18627) pairs a critic-free, batch-centered advantage estimator (`adv_estimator.name: flash_reinforce`) with sequence-mean policy-gradient reduction and a per-sequence divergence trust-region gate:

$$
A_i = R_i - \frac{1}{|V|} \sum_{j \in V} R_j \quad (i \in V), \qquad
\mathcal{L}(\theta) = -\frac{1}{B} \sum_{i=1}^{B} \mathbb{I}\!\left[\bar{D}_i \le \delta\right] A_i \cdot \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} w_{i,t} \log \pi_\theta(o_{i,t} \mid \cdot)
$$

where $V$ is the set of participating rollouts selected by `grpo.masked_reward_policy`, $\bar{D}_i$ is the mean sampled-token divergence (`is_correction_gating: binary_kl` or `tv`), and $w_{i,t}$ is the token importance weight bounded by `actor_importance_sampling_ratio_{min,max}`.

The loss above assumes unit sample weights. $B$ counts valid responses in the optimizer batch before divergence gating. A rejected response contributes zero to the numerator but stays in the denominator. With unequal sample weights, the loss averages response losses by weight, while each rollout in $V$ still votes once in the reward mean.

`flash_reinforce` subtracts the mean reward across participating rows in the rollout batch, even if that batch feeds multiple optimizer updates. This works with one response per prompt (`num_generations_per_prompt: 1`) without a critic or standard-deviation whitening. Keep dynamic sampling off so homogeneous groups still participate. In SingleController async training, set `async_rl.min_groups_for_streaming_train` equal to `grpo.num_prompts_per_step` so the estimator sees the entire batch.

If a custom sampler allows a short final step, return all eligible groups for that step in one aligned selection. Otherwise FlashREINFORCE centers each selection separately.

This configuration reproduces the policy gradient from Equations 9–11 of the paper. With `force_on_policy_ratio: true`, the policy ratio equals one in the forward pass. The reported actor loss can therefore differ from the formula above even when the gradients match.

```yaml
grpo:
  num_generations_per_prompt: 1
  use_dynamic_sampling: false
  batch_multiplier: 1
  adv_estimator:
    name: flash_reinforce

policy:
  train_global_batch_size: ${grpo.num_prompts_per_step}

loss_fn:
  normalization: sequence_mean
  force_on_policy_ratio: true
  reference_policy_kl_penalty: 0.0
  use_importance_sampling_correction: true
  truncated_importance_sampling_type: seq-mask-tis
  is_correction_gating: binary_kl
  truncated_importance_sampling_ratio: 0.01
  truncated_importance_sampling_ratio_min: null
  actor_importance_sampling_ratio_min: 0.0
  actor_importance_sampling_ratio_max: null
```

Optionally set a finite upper cap such as `actor_importance_sampling_ratio_max: 2.0` to bound per-token IS weights inside kept sequences, or set both `actor_importance_sampling_ratio_min: 1.0` and `actor_importance_sampling_ratio_max: 1.0` for a gating-only ablation ($w_{i,t} = 1$ for retained finite weights) while keeping the sequence trust-region gate.

## LoRA Configuration

GRPO supports LoRA on both the Automodel and Megatron backends. To enable LoRA on the default Automodel backend:

```bash
uv run examples/run_grpo.py policy.automodel_cfg.lora_cfg.enabled=true
```

Automodel GRPO with synchronous vLLM uses native A/B adapter refit by default. Set `policy.generation.lora_refit_mode=merged` to switch to merged refit.

For the full reference — backend support, the Automodel vs Megatron schema comparison, config examples, parameter details, and example recipes — see the dedicated [LoRA guide](/guides/lora).

## Evaluate the Trained Model

Upon completion of the training process, see the [evaluation overview](/about/evaluation) to assess model capabilities.
