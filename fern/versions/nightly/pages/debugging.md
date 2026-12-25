---
title: "Debug NeMo RL Applications"
---
This guide explains how to debug NeMo RL applications. It first covers controlling log verbosity, then outlines the procedure for debugging distributed Ray worker/actor processes using the Ray Distributed Debugger within a SLURM environment, and finally details debugging the main driver script.

## Control Log Verbosity

NeMo RL sets the level of the `nemo_rl` logger from `NRL_LOG_LEVEL`, which defaults to `INFO`. The value must be a standard [`logging` level name](https://docs.python.org/3/library/logging.html#logging-levels): `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL`.

```sh
NRL_LOG_LEVEL=DEBUG uv run examples/run_grpo.py --config examples/configs/grpo_math_1B.yaml
```

`DEBUG` additionally enables the per-chunk training records on the Megatron training path and the CUDA allocator samples on the Megatron and AutoModel training paths. Those are emitted once per chunk per rank, which is what you want when investigating gradient accumulation or memory growth across a streaming step, and too verbose for a normal run.

Each allocator sample is one `[gpumem]` line per rank, tagged with the phase boundary it was taken at (for example `lp_prep_exit`, `train_prep_exit`, `chunk_exit` or `train_exit`). `max_alloc` and `max_reserved` are peaks since the previous sample on that rank, `driver_used` minus `reserved` is device memory outside the PyTorch allocator (the CUDA context, NCCL buffers and any other process on the GPU), and `retries` and `ooms` are the allocator's cumulative cache-flush and out-of-memory counts, so the first line where either rises names the phase that hit memory pressure.

The level applies to the `nemo_rl` logger rather than the root logger, so raising it does not also turn on debug output for `torch`, `ray`, and other third-party libraries. Setting it in the driver environment is enough to cover workers: `nemo_rl/__init__.py` runs in Ray workers too, and their records reach the driver log with a `(pid=..., ip=...)` prefix.

<span id="debug-worker-actors-on-slurm"></span>

## Debug Worker/Actors on SLURM

Since Ray programs can spawn multiple workers and actors, using the Ray Distributed Debugger is essential to accurately jump to breakpoints on each worker.

### Prerequisites

* Install the [Ray Debugger VS Code/Cursor extension](https://docs.ray.io/en/latest/ray-observability/ray-distributed-debugger.html).
* Launch the [interactive cluster](/environment-start/cluster#interactive-launching) with `ray.sub`.
* Launch VS Code/Cursor on the SLURM login node (where `squeue`/`sbatch` is available).
* Add `breakpoint()` in your code under actors & tasks (i.e. classes or functions decorated with `@ray.remote`).
* **Ensure** `RAY_DEBUG=legacy` is not set since this debugging requires the default distributed debugger.

### Forward a Port from the Head Node

From the SLURM login node, query the nodes used by the interactive `ray.sub` job as follows:

```sh
user@slurm-login:~$ squeue --me
             JOBID PARTITION        NAME     USER ST       TIME  NODES NODELIST(REASON)
           2504248     batch ray-cluster   user    R      15:01      4 node-12,node-[22,30],node-49
```

The first node is always the head node, so we need to port forward the dashboard port to the login node:

```sh
# Traffic from the login node's $LOCAL is forwarded to node-12:$DASHBOARD_PORT
# - If you haven't changed the default DASHBOARD_PORT in ray.sub, it is likely 8265
# - Choose a LOCAL_PORT that isn't taken. If the cluster is multi-tenant, 8265
#   on the login node is likely taken by someone else.
ssh -L $LOCAL_PORT:localhost:$DASHBOARD_PORT -N node-12

# Example choosing a port other than 8265 for the LOCAL_PORT
ssh -L 52640:localhost:8265 -N node-12
```

The example output from the port-forwarding with `ssh` may print logs like this, where the warning is expected.

```text
Warning: Permanently added 'node-12' (ED25519) to the list of known hosts.
bind [::1]:52640: Cannot assign requested address
```

### Open the Ray Debugger Extension

In VS Code or Cursor, open the Ray Debugger extension by clicking the Ray icon in the activity bar or searching for "View: Show Ray Debugger" in the Command Palette (Ctrl+Shift+P or Cmd+Shift+P).

![Ray Debugger Extension Step 1](./assets/ray-debug-step1.png)

### Add the Ray Cluster

Click on the "Add Cluster" button in the Ray Debugger panel.

![Ray Debugger Extension Step 2](./assets/ray-debug-step2.png)

Enter the address and port you set up in the port forwarding step. If you followed the example above using port 52640, you would enter:

![Ray Debugger Extension Step 3](./assets/ray-debug-step3.png)

### Add a Breakpoint and Run Your Program

The Ray Debugger Panel for cluster `127.0.0.1:52640` lists all active breakpoints. To begin debugging, select a breakpoint from the dropdown and click `Start Debugging` to jump to that worker.

Note that you can jump between breakpoints across all workers with this process.

![Ray Debugger Extension Step 4](./assets/ray-debug-step4.png)

## Debug with legacy Ray debugger

To use legacy ray debugger, you can use two ways
1. In general, set `RAY_DEBUG=legacy` and add `--ray-debugger-external` to your `ray start` command
2. If you are using `ray.sub` in a slurm cluster, you can simply set `RAY_DEBUG=legacy` before `sbatch ray.sub`, the script can detect this environment variable and attach `--ray-debugger-external` automatically. 

After you start ray with these changes, you can add `breakpoint` to your code. When you run the program, it will stop at where breakpoints are inserted. Then you can use a separate terminal to attach to the head node via `bash <JOB_ID>-attach.sh` (this script should automatically be generated by `ray.sub`), and run `ray debug` to see all the breakpoints. You can enter any breakpoint and interactively debug. Please refer to [Ray documentation](https://docs.ray.io/en/latest/ray-observability/user-guides/debug-apps/ray-debugging.html) for more info on this debugging approach.
