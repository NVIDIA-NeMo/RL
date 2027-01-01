---
title: "Environments for GRPO Training"
---
GRPO includes multiple environments, each offering a standard interface for reward computation and evaluation.

## Math Environment

The Math Environment is designed for mathematical reasoning tasks. It evaluates responses to math problems using `math-verify` and provides rewards based on correctness.

### Key Features
- Evaluates mathematical reasoning
- Supports multiple mathematical domains
- Provides detailed feedback on solution correctness

### Usage
```python
from nemo_rl.environments.math_environment import MathEnvironment

env_config = {
    "num_workers": 2,
}

math_env = MathEnvironment.remote(env_config)
```
### Multi-reward support (GDPO)

Environments can expose a **single reward** (standard GRPO) or **multiple named reward components** (for GDPO).

- **Single-reward**: Your env’s `step` returns `rewards` as a `Tensor` of shape `(batch_size,)`. The rollout stores only `total_reward`. Use `grpo.adv_estimator.name: "grpo"` (default).
- **Multi-reward**: Your env’s `step` returns `rewards` as a `dict[str, Tensor]` mapping component names to per-sample tensors of shape `(batch_size,)`. Each key must use the `reward/` prefix (e.g. `reward/correctness`). The rollout stores `total_reward` (sum across components) and each named component so GDPO can compute per-component baselines and combine advantages.

**Returning multi-reward from the environment**

Return a dict of named reward tensors:

```python
# rewards: dict mapping reward component names to Tensor[batch_size]
rewards = {
    "reward/correctness": torch.tensor(correctness_scores, dtype=torch.float32),
    "reward/integer": torch.tensor(integer_scores, dtype=torch.float32),
    "reward/format": torch.tensor(format_scores, dtype=torch.float32),
}

return EnvironmentReturn(
    observations=observations,
    metadata=metadata,
    next_stop_strings=next_stop_strings,
    rewards=rewards,
    terminateds=done,
    answers=extracted_answers,
)
```

**How the rollout uses it**

When the environment returns a dict of rewards, `run_multi_turn_rollout` in `rollouts.py` keeps `total_reward` (sum of all components) and also exposes each named component in the batch. Single-reward envs only store `total_reward`:

```python
# Add total rewards to the final batch
current_batch["total_reward"] = total_rewards
current_batch["truncated"] = sample_truncated
# Expose per-component rewards for multi-reward envs (e.g. GDPO advantage calculation).
if multi_rewards is not None:
    for name, reward_tensor in multi_rewards.items():
        current_batch[name] = reward_tensor
```
For instance, when running `examples/configs/gdpo_math_1B.yaml`, the batch will contain `reward/correctness`, `reward/integer`, and `reward/format`. More details can be found in `HFMultiRewardVerifyWorker`. Users can implement their own multi-reward environments by returning a dict from `step()` with keys using the `reward/` prefix.

## Code Environment

The Code Environment is designed for code generation and execution tasks. It provides a sandboxed environment for executing Python code and evaluating the results.

### Usage
```python
from nemo_rl.environments.code_environment import CodeEnvironment

env_config = {
    "num_workers": 2,
    "terminate_on_evaluation": True,  # Terminate after code execution
}

code_env = CodeEnvironment.remote(env_config)
```

### Configuration
- `num_workers`: Number of parallel workers for code execution
- `terminate_on_evaluation`: Whether to terminate after code execution (True for single-turn, False for multi-turn).

We are tracking an end-to-end example of this environment in [#858](https://github.com/NVIDIA-NeMo/RL/issues/858). Add a 👍 to show your interest.

## Code Jaccard Environment

The Code Jaccard Environment evaluates code (or text) responses by measuring Jaccard-based similarity against ground-truth answers. This is a lightweight, text-similarity reward useful when an execution sandbox is unnecessary or unavailable.

### How It Works
- Extracts the assistant’s response text from each conversation.
- Computes a Jaccard similarity score between the response and ground truth:
  - Tokenizes both texts by whitespace, computes intersection/union, then applies a length ratio penalty.
  - Scores are in [0, 1]. Observations label responses as “aligned/misaligned” using a 0.5 threshold.
- Returns:
  - observations: Environment feedback strings.
  - rewards: Tensor of similarity scores.
  - terminateds: All ones (single-step episodes).
  - answers: The response text when requested (optional).

### Usage
```python
from nemo_rl.environments.code_jaccard_environment import CodeJaccardEnvironment

env_config = {
    "num_workers": 2,
}

code_jaccard_env = CodeJaccardEnvironment.remote(env_config)
```

### Configuration
- `num_workers` (int): Number of parallel verification workers.

### Sample GRPO Config
```yaml
env:
  code_jaccard:
    num_workers: 2
data:
  env_name: code_jaccard
```

## Reward Model Environment

The reward model scores each conversation with a scalar Bradley-Terry logit. AutoModel is the default. For text GRPO with SingleController, select vLLM to batch requests from overlapping rollouts.

### Usage

Run the [SingleController reward-model example](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_rm_1B_megatron_single_controller.yaml) with one dedicated scoring GPU.

```bash
uv run examples/run_single_controller.py \
  --config examples/configs/grpo_rm_1B_megatron_single_controller.yaml \
  env.reward_model.backend=vllm
```

Both backends apply the reward tokenizer's chat template and return raw scores without a sigmoid. For classifiers with `LAST` pooling, vLLM scores the last non-padding token even when the template ends in a shared PAD/EOS token. EOS tokens between turns are preserved.

Set `env.reward_model.max_model_len` to cover the full formatted conversation. Point `env.reward_model.model_name` to a Hugging Face sequence classifier with one label or a local directory containing the model. For vLLM, leave `env.reward_model.checkpoint_path` unset or null. Merge any LoRA adapter and apply `hf_config_overrides` to the saved model first. Remove the overrides and any `automodel_cfg.lora_cfg` settings that enable or restore an adapter. These checks also apply when calling `create_env` directly.

### Resource Allocation in GRPO Training

In GRPO training, resources are allocated across three main components:

- **Policy Actor**: The trained model.
- **Generation Actor**: Used for generating responses during rollouts (can be colocated with policy or on separate nodes/GPUs).
- **Reward Model Environment Actor**: Evaluates generated responses and computes rewards.

The resource allocation logic works as follows:

<span id="single-node-setup-num-nodes-1"></span>

#### Single-Node Setup (`num_nodes: 1`)
- All components share the same node
- GPUs are divided between policy training, generation, and reward model
- Example: 
    1. Policy and generation colocated: 8 GPUs total = 4 for colocated policy and generation + 4 for reward model
    2. Policy and generation non-colocated: 8 GPUs total = 2 for policy + 2 for generation + 4 for reward model

<span id="multi-node-setup-num-nodes-1"></span>

#### Multi-Node Setup (`num_nodes > 1`)
- Policy training, generation, and reward model environment can be distributed across different nodes.
- Reward model gets dedicated resources as specified in `env.reward_model.resources`.
- Generation gets dedicated resources as specified in `policy.generation.colocated.resources`.
- Remaining nodes are allocated to policy training.

In the future, the resource control part will be refactored to enable fine-grained resource configuration for each actor. For detailed resource management and optimization strategies, see [#1100](https://github.com/NVIDIA-NeMo/RL/issues/1100).

### Throughput with SingleController and Async Rollouts

SingleController and legacy async GRPO submit one score request when each rollout finishes. AutoModel serializes those calls. SingleController limits AutoModel to one data-parallel copy because sharding a single example gives the other copies padding. Use the supported AutoModel parallelism settings to split a larger model.

With `env.reward_model.backend=vllm`, the environment accepts concurrent calls and sends each conversation to one independent pooling engine. Requests that overlap can share a forward pass. Each model must fit on one GPU. Omit `tensor_parallel_size`, `context_parallel_size`, `pipeline_parallel_size`, `expert_parallel_size` and `dp_replicate_size` under `env.reward_model.automodel_cfg` or set them all to 1. To use two scoring replicas on one node, add `cluster.gpus_per_node=3 env.reward_model.resources.gpus_per_node=2` to the example above. The third GPU serves colocated training and generation.

For a custom driver, use `create_env("reward_model", config)` from `nemo_rl.environments.utils` so the environment actor also allows concurrent calls. Set `NRL_LOG_LEVEL=DEBUG` to inspect the context request count per vLLM iteration. Isolated arrivals can still produce batches of one.

### Complete GRPO Training with Reward Model Environments

See [examples/run_grpo.py](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/run_grpo.py) with [examples/configs/grpo_rm_1B.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_rm_1B.yaml) for a complete example of using the reward model environment with GRPO training.

```bash
uv run examples/run_grpo.py --config examples/configs/grpo_rm_1B.yaml
```

For the SingleController, use [examples/configs/grpo_rm_1B_megatron_single_controller.yaml](https://github.com/NVIDIA-NeMo/RL/blob/main/examples/configs/grpo_rm_1B_megatron_single_controller.yaml):

```bash
uv run examples/run_single_controller.py --config examples/configs/grpo_rm_1B_megatron_single_controller.yaml
```

## NeMo Gym Code Generation Sandbox

NeMo Gym's `code_gen` environment runs each candidate program's tests in a fresh OpenSandbox sandbox. Recipes that load `code_gen` also load Gym's OpenSandbox provider config (`nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml`), which reads three variables from the launch environment:

| Variable | Purpose |
|---|---|
| `CODE_GEN_SANDBOX_IMAGE` | The `code_gen` verifier image each sandbox runs. Gym's [`code_gen` README](https://github.com/NVIDIA-NeMo/Gym/blob/main/resources_servers/code_gen/README.md) shows how to build it. If unset, `code_gen` stops at startup with `sandbox_config.image is required for code verification`. |
| `OPENSANDBOX_DOMAIN` | The OpenSandbox endpoint, for example `https://opensandbox.example.com`. If unset, the provider uses an in-cluster address that works only inside the OpenSandbox Kubernetes cluster. |
| `OPENSANDBOX_API_KEY` | Your OpenSandbox access key. If unset, the config fails to load. Only NeMo Gym reads it, so it stays out of the configuration NeMo RL logs. |

To run without OpenSandbox, for example for a local test, remove the `opensandbox.yaml` entry from `env.nemo_gym.config_paths`, grade `code_gen` with Gym's local provider, and route its Environment Server through `legacy_agent`. The bundled `code_gen` Environment Server grades in a sandbox with no network access, which the local provider cannot apply:

```yaml
env:
  nemo_gym:
    code_gen:
      resources_servers:
        code_gen:
          sandbox_provider: {local: {}}
          sandbox_config: {image: local}
    code_gen_environment_server:
      environment_servers:
        _delete_key: single_agent_turn_legacy
        legacy_agent:
          entrypoint: app.py
          agent_server:
            type: responses_api_agents
            name: code_gen_simple_agent
```

The local provider runs the model's code directly on the host, without isolation. Use it only for tests.

## Registering Custom Environments

NeMo RL provides a flexible environment registration mechanism that allows you to add custom environments without modifying the source code.

<span id="using-the-register-env-interface"></span>

### Using the `register_env` Interface

You can use the `register_env` function to dynamically register new environments without modifying NeMo RL's internal code.

**Function Signature**

```python
from nemo_rl.environments.utils import register_env

register_env(env_name: str, actor_class_fqn: str) -> None
```

**Parameters:**

- `env_name`: Unique identifier name for the environment (string)
- `actor_class_fqn`: Fully Qualified Name of the environment Actor class, in the format `'module.path.ClassName'`

### Example: Registering a Custom Environment

Suppose you've created a custom reinforcement learning environment for code generation tasks:

**1. Create Your Custom Environment Actor Class**

```python
# File: my_custom_envs/code_gen_env.py
import ray
from nemo_rl.environments.interfaces import EnvironmentInterface

@ray.remote
class CodeGenEnvironmentActor(EnvironmentInterface):
    """Custom code generation environment."""
    
    def __init__(self, config):
        self.config = config
        # Initialize your environment
        
    async def reset(self):
        # Reset environment logic
        return initial_state
        
    async def step(self, action):
        # Execute action, return reward, etc.
        return observation, reward, done, info
        
    # Implement other required interface methods...
```

**2. Register the Environment in Your Training Script**

```python
# File: train.py
from nemo_rl.environments.utils import register_env

# Register your custom environment
register_env(
    env_name="code_gen",
    actor_class_fqn="my_custom_envs.code_gen_env.CodeGenEnvironmentActor"
)

# Now you can use "code_gen" in your config
# Training code...
```

**3. Use the Registered Environment in Your Config**

```yaml
# config.yaml
env:
  code_gen:
    num_workers: 2
    max_code_length: 512
    test_cases_per_problem: 5

data:
  env_name: code_gen  # Use your registered environment name
```
