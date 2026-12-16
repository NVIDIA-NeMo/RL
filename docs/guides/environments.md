# Environments for GRPO Training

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

## LiveCodeBench Environment

The LiveCodeBench Environment grades Python solutions against the unit tests of [LiveCodeBench](https://livecodebench.github.io/) problems. The reward is 1 when a response passes every test of its problem and 0 otherwise. The environment also returns a short text that describes the first failures, as the `environment` message of the rollout.

### How It Works
- Takes the longest fenced code block of the response as the solution. A response without a fenced block gets reward 0 and runs nothing.
- Runs every test in its own subprocess, with a wall-clock timeout, an address-space limit and a 16 MB cap on output.
- Supports both problem styles: stdin problems are compared on their printed output, token by token; function problems call the entry point named in the row's metadata and compare the returned value.
- Runs the import prelude of the official LiveCodeBench harness before the solution, so common names such as `List` or `deque` need no import.
- Reads the tests from each row's metadata: `tests`, `function_name` and `split`. With `split: "train"` it keeps grading after a wrong answer to collect feedback; with `split: "validation"` it stops at the first failed test.
- Returns one runtime-error block, else one time-limit block, else the shortest wrong-answer blocks as feedback.

The subprocess is not a security sandbox: generated code runs with the permissions of the grading worker. Use this environment only with models and machines for which that is acceptable.

### Configuration
- `num_workers` (int): Number of parallel grading workers.
- `timeout_per_test_seconds` (float, default 6.0): Wall-clock limit of one test, including interpreter start-up.
- `memory_limit_mb` (int, default 4096): Address-space limit of the process that runs one test.
- `max_feedback_chars` (int, default 2000): Total length of the feedback text of one response.
- `max_failed_tests_in_feedback` (int, default 2): Number of wrong-answer blocks in the feedback.
- `max_input_chars_per_test` (int, default 250) and `max_input_lines_per_test` (int, default 8): Caps on a test input quoted in the feedback.

Unknown keys are rejected.

### Sample Config
```yaml
env:
  livecodebench:
    num_workers: 16
data:
  default:
    processor: livecodebench_processor
    env_name: livecodebench
```

`research/sdpo/configs/grpo_livecodebench_8B.yaml` is a complete GRPO config that uses this environment.

## Reward Model Environment

The Reward Model Environment uses pre-trained reward models to score conversation quality. 

### Usage
```python
from nemo_rl.environments.reward_model_environment import RewardModelEnvironment

env_config = {
    "enabled": True,
    "model_name": "Skywork/Skywork-Reward-V2-Qwen3-0.6B",
    "tokenizer": {"name": "Skywork/Skywork-Reward-V2-Qwen3-0.6B"},
    "precision": "bfloat16",
    "batch_size": 32,
    "resources": {"gpus_per_node": 1, "num_nodes": 1},
    "reward_model_cfg": {
        "enabled": True,
        "reward_model_type": "bradley_terry",
    },
}

reward_env = RewardModelEnvironment.remote(env_config)
```

### Resource Allocation in GRPO Training

In GRPO training, resources are allocated across three main components:

- **Policy Actor**: The trained model.
- **Generation Actor**: Used for generating responses during rollouts (can be colocated with policy or on separate nodes/GPUs).
- **Reward Model Environment Actor**: Evaluates generated responses and computes rewards.

The resource allocation logic works as follows:

#### Single-Node Setup (`num_nodes: 1`)
- All components share the same node
- GPUs are divided between policy training, generation, and reward model
- Example: 
    1. Policy and generation colocated: 8 GPUs total = 4 for colocated policy and generation + 4 for reward model
    2. Policy and generation non-colocated: 8 GPUs total = 2 for policy + 2 for generation + 4 for reward model

#### Multi-Node Setup (`num_nodes > 1`)
- Policy training, generation, and reward model environment can be distributed across different nodes.
- Reward model gets dedicated resources as specified in `env.reward_model.resources`.
- Generation gets dedicated resources as specified in `policy.generation.colocated.resources`.
- Remaining nodes are allocated to policy training.

In the future, the resource control part will be refactored to enable fine-grained resource configuration for each actor. For detailed resource management and optimization strategies, see [#1100](https://github.com/NVIDIA-NeMo/RL/issues/1100).

### Throughput with SingleController and Async Rollouts

With the SingleController and with legacy async GRPO, each rollout asks the reward model for its score as soon as it finishes, one sample at a time. The `RewardModelEnvironment` is a single Ray actor that handles one request at a time, so concurrent rollouts queue behind batch-size-1 forward passes. Under high rollout concurrency, or with a large reward model, scoring can become the throughput bottleneck.

For the same reason, the SingleController rejects a reward model that would run more than one data-parallel copy: extra copies add no throughput. To give a reward model more than one GPU, split it with `env.reward_model.automodel_cfg.tensor_parallel_size`, `context_parallel_size`, or `pipeline_parallel_size` instead.

### Complete GRPO Training with Reward Model Environments

See [examples/run_grpo.py](../../examples/run_grpo.py) with [examples/configs/grpo_rm_1B.yaml](../../examples/configs/grpo_rm_1B.yaml) for a complete example of using the reward model environment with GRPO training.

```bash
uv run examples/run_grpo.py --config examples/configs/grpo_rm_1B.yaml
```

For the SingleController, use [examples/configs/grpo_rm_1B_megatron_single_controller.yaml](../../examples/configs/grpo_rm_1B_megatron_single_controller.yaml):

```bash
uv run examples/run_grpo_single_controller.py --config examples/configs/grpo_rm_1B_megatron_single_controller.yaml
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
