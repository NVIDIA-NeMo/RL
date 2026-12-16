# Standalone Component Hosts

The W2 policy and generation entrypoints construct one component in its own image and Ray cluster. They reuse the same factories as the unified SingleController path. Each host exposes an allowlisted command facade through a named actor in its own Ray cluster.

This is the local component-hosting stage of disaggregation. Full GRPO continues to use `examples/run_grpo_single_controller.py`. The standalone policy host accepts training calls; it does not launch SingleController or autonomously read a training dataset. [Generation HTTP Control](generation-http.md) connects fixed-checkpoint generation callers across independent Ray heads. Shared service discovery, remote TQ capture, cross-cluster refit and coordinated resume are subsequent integration work.

## Start a host

Run from the NeMo-RL checkout inside the appropriate image. Select the intended image interpreter with `POLICY_PYTHON` or `GENERATION_PYTHON`. Using `uv run --no-project` avoids resolving a replacement framework environment; the selected interpreter must already contain the component dependencies.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEMO_RL_PY_EXECUTABLES_SYSTEM=1

# Inside the policy image; Megatron and its dependencies must be installed.
uv run --no-project --python "$POLICY_PYTHON" examples/run_policy.py \
  --config examples/configs/grpo_math_1B_megatron_single_controller.yaml \
  --num-nodes 1 --gpus-per-node 1 --ray-cpus 8 \
  --ready-file /tmp/policy-ready.json \
  checkpointing.enabled=false \
  ++policy.megatron_cfg.train_iters=1000

# Inside the generation image; vLLM and its dependencies must be installed.
uv run --no-project --python "$GENERATION_PYTHON" examples/run_generation.py \
  --config examples/configs/grpo_math_1B_megatron_single_controller.yaml \
  --num-nodes 1 --gpus-per-node 1 --ray-cpus 8 \
  --ready-file /tmp/generation-ready.json \
  checkpointing.enabled=false \
  ++policy.generation.vllm_cfg.load_format=auto \
  policy.generation.vllm_cfg.async_engine=false
```

Use the same logical recipe in both jobs, with model and parallelism overrides appropriate to each allocation. `--num-nodes` and `--gpus-per-node` explicitly describe this component's resources. The host creates only that placement group; it does not subtract or reserve GPUs for another role from the recipe's unified `cluster` counts. Port ranges and NVLink segment constraints still come from `cluster`. Storage placement in a policy host can refer to `train` or `all`; there is no local `inference` cluster.

Both commands start an isolated local Ray head by default, even if another head exists. For a pre-started multi-node cluster belonging to this component's allocation, pass `--ray-address=<head-address>` and omit `--ray-cpus`. Keep the policy and generation Ray heads independent.

## Local calls

Once ready, the host prints a JSON descriptor and optionally writes it to `--ready-file`. It contains the role, actor name and namespace, Ray address and node/job identity, interpreter, allocation, model and available operations. Use a fresh descriptor path for each deployment. The file is a startup descriptor, not a heartbeat or durable recovery record; confirm readiness with `status` before issuing work.

A client process in the same component environment can attach to that Ray head:

```python
import json
from pathlib import Path

import ray

from nemo_rl.runtime.component import ComponentCommand
from nemo_rl.runtime.service import RayComponentClient

info = json.loads(Path("/tmp/generation-ready.json").read_text())
ray.init(address=info["ray_address"], namespace=info["namespace"])
client = RayComponentClient.connect(name=info["name"], namespace=info["namespace"])
status = client.call(ComponentCommand("status", {}))
client.call(ComponentCommand("prepare_for_generation", {}))
# batch is the existing BatchedDataDict with input_ids and input_lengths.
result = client.call(ComponentCommand("generate", {"data": batch, "greedy": True}))
ray.shutdown()
```

The policy facade exposes preparation, training and logprob operations, including the TQ split-step methods. Generation exposes preparation, generation, text-token batch generation, finish and KV-cache invalidation. `status` reports the complete allowlist. Unsupported operations are rejected; backend exceptions propagate to the local caller.

Commands currently carry native Python values, tensors and loss functions within one Ray cluster. They are not an HTTP wire protocol, and actor handles or ObjectRefs must not be passed between component clusters. The generation HTTP adapter uses a separate versioned JSON contract for text-token inputs and results.

## Lifecycle and current limits

Send SIGTERM/SIGINT to the host, or call `ComponentCommand("shutdown", {})` locally. The host stops accepting backend work, closes the backend and placement groups, removes its readiness file, and detaches from Ray. A timed-out graceful shutdown ends the component actor; this is teardown, not safe recovery of an uncertain GPU operation. `--startup-only` performs construction and cleanup without waiting for calls.

The initial hosts support Megatron policy and synchronous vLLM batch generation (`vllm_cfg.async_engine=false`). Streaming generation commands are subsequent work. Policy bootstraps its local TQ; generation performs fixed-checkpoint inference without TQ capture. Set `token_capture.enabled=false`, `checkpointing.enabled=false` and `policy.generation.colocated.enabled=false`. Generation rejects dummy weights because no initial remote refit is connected. Policy requires an explicit positive `policy.megatron_cfg.train_iters`: the external coordinator owns the scheduler budget, and the host does not derive it from a dataset.

## TQ import isolation

W2 retains the existing TQ APIs and capture behavior in both images. Shared TQ modules must load without a training or inference backend; policy-side helpers must load without inference backends, and vLLM capture helpers must load without Megatron or Automodel. Required common libraries and capture-specific dependencies remain legitimate dependencies. Storage placement and cross-Ray attachment are separate integration questions; a new HTTP TQ gateway is an unconfirmed option.

Run the focused regression suite in each intended image interpreter:

```bash
# In the policy image.
uv run --no-project --python "$POLICY_PYTHON" -m pytest \
  --noconftest -o addopts= tests/unit/data_plane/test_import_isolation.py -m 'not vllm' -v

# In the generation image.
uv run --no-project --python "$GENERATION_PYTHON" -m pytest \
  --noconftest -o addopts= tests/unit/data_plane/test_import_isolation.py -m 'not mcore' -v
```

Each target imports in a fresh subprocess with unrelated backend imports blocked. JUnit `import_probe` properties record the interpreter, backend availability, imported package roots and blocked attempts; use `--junitxml=imports.xml -o junit_family=xunit1` to retain them. Set `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` to keep unrelated image-installed pytest plugins out of this focused run. These tests import modules only: they do not bootstrap a TQ controller, construct model weights, exercise writes/acknowledgements, enable GPU capture or prove shared-TQ connectivity across Ray heads.

## Validation

`tests/functional/w2_component_smoke.py` starts the real entrypoint as a subprocess, attaches through its named service, rejects an unregistered operation, and exercises actual backend calls. It verifies two nonzero-gradient policy updates or deterministic generation, one-GPU role isolation, and clean shutdown through the local command or SIGTERM. Run it in the respective component image with `--role`, `--repo`, `--model` and `--output-dir`.

### Live TQ and GPU capture

`tests/functional/w2_tq_capture_smoke.py` exercises the existing data-plane factory, token sink/source, async vLLM HTTP capture and node-local prefix writers. Run its two roles concurrently in the generation and policy images. Both roles need the same application revision and a fresh shared directory, plus the recipe files under `--repo`. The generation role needs one GPU and eight Ray CPUs. Give the policy reader a visible GPU for the Megatron worker's import-time initialization; it imports that worker but does not construct a policy model or train.

```bash
# Inside the generation image; start first and leave running.
uv run --no-project --python "$GENERATION_PYTHON" \
  tests/functional/w2_tq_capture_smoke.py --role server \
  --repo "$PWD" --model "$MODEL_PATH" \
  --shared-dir "$SHARED_DIR" --local-dir /tmp/w2-capture-server \
  --ray-temp-dir "$RAY_SHARED_TEMP_DIR"

# Concurrently, inside the policy image.
uv run --no-project --python "$POLICY_PYTHON" \
  tests/functional/w2_tq_capture_smoke.py --role reader \
  --repo "$PWD" --model "$MODEL_PATH" \
  --shared-dir "$SHARED_DIR" --local-dir /tmp/w2-capture-reader
```

Use the environment settings above and ensure both images can import the checkout. Keep the shared directory and model readable at the same paths inside both containers. For containers on the same host, bind-mount a job-specific node-local directory into both at the same absolute path and set `RAY_SHARED_TEMP_DIR` to a subdirectory there. Ray's local Unix sockets must be visible from the policy reader; sharing only the TCP address is insufficient. The reader attaches to the server's Ray head through a descriptor in the shared directory; ports must be reachable. This is one shared Ray cluster with two image environments. It does not validate TQ attachment between independent Ray heads, the standalone hosts' capture support, SingleController or a training loop.

The server checks Gym golden fixtures, prefix batches, delayed write acknowledgements and cleanup after an injected failure following a real PUT. It then compares captured terminal tokens/logprobs with an uncaptured fixed-weight HTTP request. A long request is paused while a generation cut stages its active prefix; the policy image reads that prefix before generation resumes and retires its temporary rows. The final terminal output must begin with the captured prefix, with matching logprobs and weight versions. The policy reader checks snapshot identity, values and tensor dtypes in each phase using training-side token-source helpers. Each role writes `result.json` under its local directory only after its checks pass; both roles must exit successfully.
