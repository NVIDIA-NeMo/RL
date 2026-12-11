# `math_dapo` NeMo-Gym Resources Server

Stateless NeMo-Gym resources server that scores responses using NeMo-RL's native
`nemo_rl/environments/dapo_math_verifier.py` (`math_verify_impl: dapo_math_verify`):

- Reads only the last 300 characters of the assistant response.
- Extracts the last case-insensitive `Answer: ...` line (bare `\boxed{...}` without `Answer:` scores `0.0`).
- Applies Minerva-style string normalization and compares by exact string equality (`1.0` / `0.0`).

`NemoGym` automatically appends `nemo_rl/environments/nemo_gym_resources` to
`NEMO_GYM_EXTRA_ROOTS`, so training configs can reference this server directly:

```yaml
env:
  should_use_nemo_gym: true
  nemo_gym:
    config_paths:
      - responses_api_models/vllm_model/configs/vllm_model_for_training.yaml
      - resources_servers/math_dapo/configs/math_dapo.yaml
```

## Input Format

```json
{
  "responses_create_params": {
    "input": [
      {
        "role": "user",
        "content": "...Remember to put your answer on its own line after \"Answer:\"."
      }
    ]
  },
  "question": "...",
  "expected_answer": "5",
  "agent_ref": {"type": "responses_api_agents", "name": "math_dapo_simple_agent"}
}
```
