# Generation HTTP Control

The standalone generation host exposes fixed-checkpoint, text-token generation over HTTP. A caller in the policy image can use it while attached to its own Ray head. Only the host attaches to the generation Ray cluster; no Ray handles, ObjectRefs, Python pickles or tensor storage formats cross the HTTP connection.

The synchronous API carries bounded inline token IDs and logprobs for fixed-weight generation. The optional async captured mode adds an allowlisted JSON control endpoint for SingleController, TQ attachment and full collective refit. In that mode Gym uses native vLLM HTTP for inference, TQ carries captured tensors, and NCCL carries weights. See [Standalone Component Hosts](standalone-component-hosts.md#singlecontroller-with-remote-captured-generation) for launch commands and restrictions. Coordinated resume remains subsequent work.

## Start a generation host

Inside the generation image, choose the interpreter containing the existing vLLM stack. Use the same model/tokenizer paths the caller will expect at bootstrap.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NEMO_RL_PY_EXECUTABLES_SYSTEM=1
# Set NRL_GENERATION_KEY through your job environment if using authentication.
uv run --no-project --python "$GENERATION_PYTHON" examples/run_generation.py \
  --config examples/configs/grpo_math_1B_megatron_single_controller.yaml \
  --num-nodes 1 --gpus-per-node 1 --ray-cpus 8 \
  --http-host 0.0.0.0 --http-port 8000 \
  --http-advertise-host "$GENERATION_NODE_IP" \
  --http-api-key-env NRL_GENERATION_KEY \
  --run-id my-disagg-run --ready-file /tmp/generation-ready.json \
  checkpointing.enabled=false \
  policy.generation.vllm_cfg.async_engine=false \
  ++policy.generation.vllm_cfg.load_format=auto
```

| Flag | Purpose |
|---|---|
| `--http-port` | Enable HTTP; `0` selects a free port. Omitting the flag retains the local service only. |
| `--http-host` | Bind address; defaults to `127.0.0.1`. This initial server supports IPv4. |
| `--http-advertise-host` | Routable host/IP for the published endpoint; required when binding `0.0.0.0`. |
| `--run-id` | Required logical run identity for HTTP bootstrap. |
| `--http-api-key-env` | Optional environment variable containing a bearer token; configured variables must be nonempty. |
| `--http-command-timeout` | Deadline for the local backend RPC, in seconds; defaults to 300. A timeout quarantines new generation admissions. |

Read `http_endpoint`, `run_id` and `instance_id` from the readiness descriptor. The host publishes readiness after the component and HTTP listener are ready. Route the advertised address between the two jobs. TLS termination and production service discovery are outside this initial trusted-network deployment.

## Bootstrap and generate from the policy environment

The HTTP client requires `httpx` and Pydantic; it imports neither Ray nor Torch nor either backend framework. It also works inside a CPU Ray actor in the policy image.

```python
import os

from nemo_rl.runtime.generation_client import HttpGenerationClient

with HttpGenerationClient(
    "http://generation-node:8000",
    timeout_s=120,
    api_key=os.environ["NRL_GENERATION_KEY"],
) as generation:
    info = generation.bootstrap(
        expected_run_id="my-disagg-run",
        expected_model_name="Qwen/Qwen2.5-0.5B",
        expected_tokenizer_name="Qwen/Qwen2.5-0.5B",
        # Optionally require a config_digest recorded from the intended deployment.
    )
    # Use unpadded token IDs from the agreed tokenizer, in prompt order.
    result = generation.generate([[100, 200, 300]], greedy=True, request_id="rollout-1")
    tokens = result.samples[0].token_ids
    sampled_logprobs = result.samples[0].logprobs
```

Expected model and tokenizer names must exactly match the host recipe, including an absolute path when that is how the model was configured. Bootstrap verifies the protocol, run, model and tokenizer identities, optional configuration digest, and live instance. The digest hashes the resolved policy configuration; it is not a checksum of checkpoint bytes or tokenizer files. Pin checkpoint/tokenizer revisions in the job configuration. Reusing a model path with different files is not detected by this handshake.

Sampling parameters and `max_new_tokens` come from the generation host's recipe; the request selects `greedy`. Every prompt must be nonempty, contain IDs within the advertised tokenizer vocabulary, and leave room for the complete configured generation budget. Responses contain only new tokens, aligned sampled-token logprobs, and the existing backend's `truncated` flag. Prompt tokens and padding are omitted. Text-only synchronous vLLM generation is supported; multimodal/router-replay HTTP configurations are rejected.

## API and lifecycle

All requests and responses use `nemo-rl-generation-v1`. Each command carries `run_id`, `instance_id` and `request_id`; responses echo them. A host restart creates a new instance identity, so commands targeting the previous deployment are rejected.

| Endpoint | Behavior |
|---|---|
| `GET /v1/info` | Deployment identity, model/tokenizer names, configuration digest and generation limits. |
| `GET /v1/health` | `200` while admitting work; `503` during shutdown or after an uncertain backend failure. Remains responsive while a generation call runs. |
| `POST /v1/generate` | Validated prompt batch and greedy flag; synchronous generation response. |
| `POST /v1/control` | Allowlisted async lifecycle, capture setup, capability and collective-refit metadata commands; JSON results only. |
| `POST /v1/shutdown` | Identity-only command; `202` acknowledges shutdown admission. The host then performs teardown and removes readiness. |

Generation requests accept at most 128 prompts and an 8 MiB body. One command is admitted at a time across the generate/control endpoints; concurrent work is rejected rather than queued without a bound. The async captured host rejects `/v1/generate` before execution. Its control operations are invoked by the `RemoteGeneration` adapter, including capability description, token-capture setup, weight-version changes, pause/resume, tensor-layout negotiation and collective rendezvous/completion. No bulk tensors or remote Ray futures are encoded in control results.

The host retains up to 1,024 request results for its lifetime. An identical completed request ID returns the stored result; conflicting reuse is rejected, including reuse across endpoints. Once capacity is reached, new requests fail before execution; existing completed results remain retrievable by replay. This is a bounded in-memory POC ledger, not durable command storage; long training runs need a durable or safely bounded command lifecycle before qualification.

The client performs no automatic retries. A lost or invalid response raises `RemoteGenerationError` with the request ID and `execution="unknown"`; the original work may still be running. A backend bridge error/timeout quarantines the HTTP service because it cannot safely infer whether GPU execution stopped. Recover the known request outcome or use the later coordinator's recovery procedure; do not turn a lost response into a new request ID automatically.

`generation.shutdown()` requests HTTP teardown. Its `stopping` response acknowledges admission, not completed GPU cleanup; observe host exit/readiness removal for completion. SIGTERM/SIGINT and the local command interface remain available as described in [Standalone Component Hosts](standalone-component-hosts.md).

## Validation

`tests/functional/w2_http_smoke.py` has server and caller modes. The server starts the real generation entrypoint and records the existing local `generate` path as a baseline. A CPU actor in the policy image starts on a separate Ray head, bootstraps over HTTP, compares token IDs and sampled logprobs to that baseline, checks completed-request replay and a second independent greedy call, and requests HTTP shutdown. The server verifies a clean exit and readiness removal. The local Slurm launcher is saved with the experiment assets as `w2_http_functional.sbatch`.
