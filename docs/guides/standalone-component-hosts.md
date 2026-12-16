# Standalone Component Hosts

The W2 policy and generation entrypoints construct one component in its own image and Ray cluster. They reuse the same factories as the unified SingleController path. Each host exposes an allowlisted command facade through a named actor in its own Ray cluster.

The default policy host accepts training calls without running the training controller. The optional `--single-controller` mode runs the existing GRPO controller in the policy allocation with a remote generation deployment. [Generation HTTP Control](generation-http.md) carries lifecycle and refit metadata across independent Ray heads. Captured tensors use existing TransferQueue ZeroMQ clients, and full weights use the existing NCCL collective. The unified entrypoint remains `examples/run_grpo_single_controller.py`.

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

For component-only commands, use Megatron policy and synchronous vLLM batch generation (`vllm_cfg.async_engine=false`). Policy bootstraps its local TQ; synchronous generation performs fixed-checkpoint inference without capture. Set `token_capture.enabled=false`, `checkpointing.enabled=false` and `policy.generation.colocated.enabled=false`. Generation rejects dummy weights. The component-only policy requires an explicit positive `policy.megatron_cfg.train_iters`: its external coordinator owns the scheduler budget.

## SingleController with remote captured generation

Use a fresh text GRPO recipe with Megatron policy, non-colocated async vLLM, native generation HTTP, NeMo-Gym, enabled token capture, and enabled TransferQueue with the `simple` backend. Keep checkpointing, periodic rollout snapshots, fleet recovery and the refit actor disabled. The initial remote adapter supports BF16/FP16 full collective refit with `policy.generation.refit_transport=null`. Multimodal capture, quantized refit, delta refit and coordinated resume are outside this mode.

Start generation first in its own allocation. Both jobs must share the same logical run ID and application revision, compatible model/tokenizer assets, and a bearer token supplied through their environments:

```bash
uv run --no-project --python "$GENERATION_PYTHON" examples/run_generation.py \
  --config "$RECIPE" --num-nodes 1 --gpus-per-node 1 --ray-cpus 8 \
  --http-host 0.0.0.0 --http-advertise-host "$GENERATION_NODE_IP" \
  --http-port 8000 --http-api-key-env NRL_GENERATION_KEY \
  --run-id "$RUN_ID" --ready-file /tmp/generation-ready.json

# In the policy allocation, after the generation descriptor is available.
uv run --no-project --python "$POLICY_PYTHON" examples/run_policy.py \
  --config "$RECIPE" --num-nodes 1 --gpus-per-node 1 \
  --ray-address local --ray-cpus 16 --single-controller \
  --generation-endpoint "http://$GENERATION_NODE_IP:8000" \
  --generation-run-id "$RUN_ID" \
  --generation-api-key-env NRL_GENERATION_KEY --generation-timeout 600
```

The policy entrypoint builds only the policy placement group and injects `RemoteGeneration` into the existing SingleController setup. It owns TQ controller/storage, Gym, rollout finalization, replay, advantages and training. It hands TQ's existing controller/storage endpoints to generation; generation workers attach through upstream TQ's existing ZeroMQ client without discovering policy Ray actors or starting another TQ controller. Closing an attached client does not destroy policy-owned storage. Both images still need their shared TQ and capture dependencies.

Gym sends inference requests directly to vLLM's native HTTP endpoint. The control endpoint carries allowlisted lifecycle commands, capture setup, refit tensor layouts and collective rendezvous. The existing synchronizer dispatches sender and receiver work concurrently; ObjectRefs remain within the Ray head that created them. Initial and subsequent full refits complete before the controller advances the generation weight version. A control error with an uncertain outcome quarantines the deployment; there is no automatic mutation retry or cross-job rollback implementation.

Route the control endpoint, native generation HTTP, TQ ZeroMQ endpoints and NCCL rendezvous/data connections between allocations. Configure compatible Gym server environments in the policy image. If an offline image lacks the required server environments, provision their pinned dependencies before an offline run; `NEMO_GYM_VENV_DIR` selects a persistent directory for those environments. A generation readiness descriptor means the backend and control listener are up; full RL readiness additionally requires TQ attachment and initial refit. Native vLLM HTTP authentication is currently unsupported in this mode; control bearer authentication remains available.

## TQ import isolation

W2 retains the existing TQ APIs and capture behavior in both images. Shared TQ modules must load without a training or inference backend; policy-side helpers must load without inference backends, and vLLM capture helpers must load without Megatron or Automodel. Required common libraries and capture-specific dependencies remain legitimate dependencies. The remote mode hands off existing simple-storage endpoints; it introduces no HTTP TQ gateway or upstream TQ changes.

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

`tests/functional/w2_tq_connection_smoke.py` separately tests bidirectional TQ traffic across independent Ray heads. Start its `reader` role in the policy image and `server` role in the generation image with the same fresh `--shared-dir`, their own `--local-dir`, and `--repo`. Policy owns TQ, generation attaches through exported endpoints and stages the existing golden/acknowledgement fixtures, and each side reads the other's data. The test also verifies that generation has no local named TQ controller and that closing its client preserves the owner's storage. This connection test does not construct a model or run an optimizer.
