# NeMo-RL Cluster Scheduling Evaluation (W1 / A4)

**POC Branch:** [`ruit/cluster_submit_poc`](https://github.com/NVIDIA-NeMo/RL/tree/ruit/cluster_submit_poc) (`https://github.com/NVIDIA-NeMo/RL/tree/ruit/cluster_submit_poc`)

## 1. Candidates & Evaluation Scope

Following Milestone A4, we reviewed five candidate schedulers: **SkyPilot**, **dstack**, **Metaflow**, **Nextflow**, and **Submitit**.

| Candidate | Slurm / K8s | Hands-On Tested | Notes |
|---|---|---|---|
| **SkyPilot** | Both | **Yes** | Native Slurm + K8s GPU orchestration and multi-component Job Groups. |
| **dstack** | Both | **Yes** | Lightweight Python-native GPU orchestrator supporting Slurm and K8s. |
| **Metaflow** | K8s (limited Slurm) | No | Workflow/DAG-oriented; not designed for coupled multi-component HPC GPU jobs. |
| **Nextflow** | Both | No | Groovy DSL dataflow engine; poor fit for Python-native distributed RL. |
| **Submitit** | Slurm only | No | Thin `sbatch` wrapper; no Kubernetes or multi-component lifecycle support. |

Only **SkyPilot** and **dstack** met our baseline requirement of Python-native GPU job orchestration across both Slurm and Kubernetes, so all hands-on benchmarking focused exclusively on these two tools.

---

## 2. Slurm & Kubernetes Support Summary

Evaluated on a large-scale Slurm H100 cluster (`<SLURM_CLUSTER>`) and a private AWS EKS GB300 (`aarch64`) cluster (`<K8S_CLUSTER>`).

| Backend & Status | SkyPilot (`0.15.0`) | dstack (`0.22.13`) |
|---|---|---|
| **Slurm — Native** | • `--account`, `--time`, mounts, Pyxis `.squashfs` (`docker:/path`)<br>• Multi-component **Job Groups** (parallel heterogeneous images + `primary_tasks` cascading teardown)<br>• Isolated Ray clusters (zero dual-Ray conflict)<br>• *(Config: `consolidation_mode: true`, explicit `cpus:`)* | • Fast 14k-GPU discovery (~10s)<br>• Fast cold start (~2–3m)<br>• Fast cancellation (~13s to `scancel`)<br>• Isolated Ray clusters & accurate CPU/memory fidelity |
| **Slurm — Patched** | • Drop `sinfo --Node` to fix 60s discovery timeout (→ 14.2s)<br>• `--cpus-per-task` / `--cpu-bind=none` fallback | • Add `--account` & `--container-mounts`<br>• Support local `.squashfs` (skip registry manifest check)<br>• Inject `#SBATCH --time=02:30:00` (avoids 31m `batch` timeout)<br>• `squeue` busy-node `--exclude` (avoids fixed port `10999` `409 Conflict`)<br>• Raise SSH `ConnectTimeout` (`3s → 15s`) |
| **Slurm — Gaps** | • Slow cold start (~7–8m due to `apt-get` + `dropbear` build)<br>• `STARTING`-phase cancel can hang >5m (`srun --overlap`)<br>• No native gang scheduling | • No native Job Group or cascading teardown<br>• Synchronous `PROVISIONING_TIMEOUT` kills queued jobs without canceling peers<br>• No native gang scheduling |
| **Kubernetes — Native** | • `kubectl port-forward` (works on private EKS)<br>• `pod_config` passthrough (`kai-scheduler`, PVC, `/dev/shm`, `IPC_LOCK`, DRA)<br>• In-group hostname DNS<br>• *(Config: `serviceAccountName`, `network_check: false`)* | • Basic PVC mounting and Pod submission only |
| **Kubernetes — Patched** | • Skip `nvidia` RuntimeClass lookup gracefully on RBAC 403 (fixes SkyPilot exception-handling bug)<br>• Fall back to per-Service deletion on teardown when bulk delete (`deletecollection`) returns RBAC 403 | • N/A (blocked architecturally) |
| **Kubernetes — Gaps / Blocked** | • DRA `ResourceClaimTemplate` lifecycle not auto-managed (passthrough only) | • **Blocked on private EKS:** no `kubectl port-forward` (needs public `proxy_jump.hostname`)<br>• Leaks jump pod onto GPU nodes<br>• No `kai-scheduler`, DRA, or `IPC_LOCK` support |
| **Cross-Cluster (Slurm + K8s)** | • **Native:** single Job Group runs Slurm `x86_64` H100 + EKS `aarch64` GB300 with automatic teardown | • **Unsupported:** no cross-run Job Group; blocked on private EKS |

---

## 3. End-to-End 100-Step GRPO Training Benchmarks

To verify real training convergence, startup latency, and disaggregation overhead beyond smoke tests, we ran **9 full 100-step GRPO experiments** using unmodified `examples/run_single_controller.py` (`examples/configs/grpo_math_1B_automodel_single_controller.yaml`, `Qwen/Qwen2.5-1.5B` + `OpenMathInstruct-2`, `data_plane.enabled=true`, `colocated.enabled=false`), all logged to W&B project [nvidia/a4-cluster-schedule](https://wandb.ai/nvidia/a4-cluster-schedule).

### 3.1 Slurm Benchmark (`<SLURM_CLUSTER>`, 5 Runs: `ray.sub` vs. SkyPilot vs. dstack)

- **Common Setup:** 67 GB Lustre `.squashfs`, 2 GPUs used (1 AutoModel FSDP2 trainer + 1 vLLM async generator). Tested across NeMo-RL's existing `ray.sub` baseline (requires `--exclusive` whole `8×H100` node), single fractional Slurm job (`1n × H100:2`), and two independent cross-node Slurm jobs (`2 × 1n × H100:1`) joining a dedicated Ray cluster on port `6389`.

| Metric | **Slurm-0**<br>`ray.sub` Baseline | **Slurm-1**<br>SkyPilot Single Job | **Slurm-2**<br>SkyPilot Dual Jobs (Job Group) | **Slurm-3**<br>dstack Single Job (Patched) | **Slurm-4**<br>dstack Dual Jobs (Patched) |
|---|---|---|---|---|---|
| **Allocation / Topology** | `1n × H100:8` (`--exclusive`, 2 used) | `1n × H100:2` | `2 × (1n × H100:1)` cross-node | `1n × H100:2` | `2 × (1n × H100:1)` cross-node |
| **Cold Start (Submit → Ready)** | **2m29s** (`149s`, incl. `20s` queue) | 7m43s (`463s`) | 7m11s (`431s`) | **1m57s** (`117s`) | **~3m15s** (`195s`) |
| **100-Step Training Time** | 47m23s | 48m20s | 49m06s | 48m53s | 49m18s |
| **Step Time / NCCL Weight Sync** | ~25.8s / `0.08s` | ~27.6s / `0.08s` | ~26.7s / `0.14s` | ~25.5s / `0.09s` | ~25.0s / `0.14–0.16s` |
| **Total Duration (Submit → Freed)** | **49m58s** | ~56m | 58m11s | 50m58s | 52m59s |
| **Step 100 Convergence** | `reward=0.5293`, `loss=0.0229` | 100/100 `SUCCEEDED` | `reward=0.5293` | `reward=0.5195`, `loss=0.0175` | `reward=0.5410`, `loss=0.0167` |
| **Teardown (`squeue` Residue)** | Auto-freed (0) | Auto-freed (0) | Native Job Group teardown (0) | Auto-freed (0) | Lustre sentinel self-exit in 13s (0) |
| **W&B Run** | [`dq0ew1rg`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/dq0ew1rg) | [`qgb3sl0w`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/qgb3sl0w) | [`jp06ie8p`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/jp06ie8p) | [`vbq54nji`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/vbq54nji) | [`wvzt3k8x`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/wvzt3k8x) |

- **Takeaways (Slurm):**
  - **Identical Convergence & Minimal Disaggregation Overhead:** All 5 runs completed 100/100 steps (`lag=0`) with Step 100 rewards in `0.52–0.54`. Splitting Trainer and Generator across independent Slurm nodes added only `0.06–0.08s` to NCCL weight sync (`<0.7%` of step time).
  - **`ray.sub` vs. Orchestrators:** `ray.sub` is fast (`2m29s` cold start, `49m58s` total) and requires zero external control plane, but requires SSH login-node submission, enforces `--exclusive` whole-node allocation (8×H100 even for a 2-GPU job), and does not support multi-job heterogeneous disaggregation.
  - **SkyPilot vs. dstack:** Patched dstack starts **2.2×–3.9× faster** (`~2–3m` vs. `~7–8m`), but required 6 Slurm patches, a remote `tmux` server, and custom Lustre sentinel scripts for dual-job teardown; SkyPilot provides native Job Group orchestration and cascading teardown.

### 3.2 Kubernetes Benchmark (`<K8S_CLUSTER>` GB300 EKS, 4 Strictly Serial Runs: `nrl-k8s` vs. SkyPilot)

- **Common Setup:** `<NEMO_RL_K8S_IMAGE>` (`aarch64`, 41.2 GB), `kai-scheduler` (`rl` queue), `rl-workspace` PVC, `/dev/shm`, `IPC_LOCK`, `<YOUR_USER>-secrets`. All 4 runs used an identical **dedicated CPU Head (`customer-cpu` node pool) + 2 × GB300** topology and were executed **strictly serially** (next run launched only after full teardown to 0 pods) to eliminate same-node noisy-neighbor interference. *(dstack is omitted because it is architecturally blocked on private EKS.)*

| Metric | **K8s-1**<br>`nrl-k8s` Single Worker | **K8s-2**<br>`nrl-k8s` Dual Workers | **K8s-3**<br>SkyPilot Single Worker (CPU Head) | **K8s-4**<br>SkyPilot Dual Workers (CPU Head) |
|---|---|---|---|---|
| **Topology** | 1 CPU Head + `1 × GB300:2` | 1 CPU Head + `2 × GB300:1` | 1 CPU Head + `1 × GB300:2` | 1 CPU Head + `2 × GB300:1` (cross-node) |
| **Warm-Cache Cold Start** | **40s** *(uncached node pull ~18m)* | **1m18s** (`78s`) | **2m39s** (`159s`) | **3m08s** (`188s`) |
| **100-Step Training Time** | **55.5m** | 75.2m | 73.7m | **61.4m** |
| **Median Step / Weight Sync** | **31.5s** / `0.10s` | 43.3s / `4.03s` | 42.2s / `0.12s` | **34.8s** / `3.83s` |
| **Step 100 Convergence** | `reward=0.5098`, `loss=0.0124` | `reward=0.4941`, `loss=-0.0144` | `reward=0.5137`, `loss=0.0292` | `reward=0.5156`, `loss=0.0310` |
| **Teardown Residue** | 0 (delete RayCluster) | 0 (delete RayCluster) | 0 (native `primary_tasks` teardown) | 0 (native `primary_tasks` teardown*) |
| **W&B Run** | [`vszm0oqi`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/vszm0oqi) | [`7fqlyr17`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/7fqlyr17) | [`n1k8znz3`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/n1k8znz3) | [`95g04bxp`](https://wandb.ai/nvidia/a4-cluster-schedule/runs/95g04bxp) |

*\*Note: SkyPilot's controller runs on the submitting host and relies on active AWS SSO credentials to poll and tear down pods; when SSO expired overnight during K8s-4, pod teardown waited until credentials were refreshed. On `<K8S_CLUSTER>`, KubeRay `RayJob` `HTTPMode` did not auto-submit jobs, so `nrl-k8s` was run in `--raycluster` batch mode with explicit RayCluster deletion upon completion.*

- **Takeaways (Kubernetes):**
  - **Parity in Training & Convergence:** Once both tools isolate the Ray Head / `SingleController` onto the dedicated `customer-cpu` pool and run without same-node contention, `nrl-k8s` and SkyPilot achieve equivalent step times (`31–43s`, dominated by per-node variance and rollout lengths) and identical Step 100 convergence (`reward ~0.50–0.52`).
  - **Startup & Image Distribution:** On warm-cached nodes, `nrl-k8s` starts **2.4×–4.0× faster** (`40–78s` vs. `159–188s`). However, unlike Slurm's shared Lustre `.squashfs`, K8s caches the 41.2 GB container image per node, so landing on an uncached node incurs a ~16–18m cold pull (mitigated by pinned immutable tags + `imagePullPolicy: IfNotPresent` or reusing long-lived `--raycluster`).
  - **Dual-Pod NCCL Note:** Disabling SHM/P2P (`NCCL_SHM_DISABLE=1`, `NCCL_P2P_DISABLE=1`) to safely tolerate same-node pod colocation pushed dual-pod `weight_sync` from `0.10s` to `~3.8–4.0s` (`~10%` of step time) on both `nrl-k8s` and SkyPilot.

### 3.3 Reproducible POC Commands

All patches, config templates, and Slurm/K8s job YAMLs are packaged in `infra/cluster_submit_poc/` on branch [`ruit/cluster_submit_poc`](https://github.com/NVIDIA-NeMo/RL/tree/ruit/cluster_submit_poc):

```bash
# 0. Clone repo, checkout POC branch, and install patched SkyPilot / dstack venvs
git clone https://github.com/NVIDIA-NeMo/RL.git && cd RL && git checkout ruit/cluster_submit_poc
./infra/cluster_submit_poc/setup_poc.sh all
# Replace <SLURM_CLUSTER>, <K8S_CLUSTER>, <YOUR_USER>, <YOUR_SLURM_ACCOUNT>,
# <NEMO_RL_SQUASHFS_IMAGE>, <NEMO_RL_K8S_IMAGE>, and <NEMO_RL_REPO_PATH> in infra/cluster_submit_poc/configs/.

# 1. Slurm — ray.sub baseline (run on login node from repo root)
CONTAINER=<NEMO_RL_SQUASHFS_IMAGE> MOUNTS="<SHARED_FS>:<SHARED_FS>,/home/<YOUR_USER>/script/export_env_vars.sh:/mnt/export_env_vars.sh:ro" \
  GPUS_PER_NODE=8 COMMAND=infra/cluster_submit_poc/configs/slurm_raysub_single_job.sh \
  sbatch --nodes=1 --gres=gpu:8 --account=<YOUR_SLURM_ACCOUNT> --partition=batch --time=02:30:00 ray.sub

# 2. Slurm — SkyPilot & dstack
sky jobs launch -y -n slurm-sky-single infra/cluster_submit_poc/configs/slurm_skypilot_single_job.yaml
sky jobs launch -y -n slurm-sky-dual   infra/cluster_submit_poc/configs/slurm_skypilot_dual_job.yaml
dstack apply -y -d --force -f infra/cluster_submit_poc/configs/slurm_dstack_single_job.dstack.yml
dstack apply -y -d --force -f infra/cluster_submit_poc/configs/slurm_dstack_dual_trainer.dstack.yml
sleep 12 && dstack apply -y -d --force -f infra/cluster_submit_poc/configs/slurm_dstack_dual_generator.dstack.yml

# 3. Kubernetes (<K8S_CLUSTER>) — nrl-k8s & SkyPilot (both with dedicated CPU head)
nrl-k8s run examples/configs/grpo_math_1B_automodel_single_controller.yaml --infra infra/cluster_submit_poc/configs/k8s_nrl_single_job.infra.yaml --raycluster
nrl-k8s run examples/configs/grpo_math_1B_automodel_single_controller.yaml --infra infra/cluster_submit_poc/configs/k8s_nrl_dual_job.infra.yaml --raycluster
sky jobs launch -y -n k8s-sky-single infra/cluster_submit_poc/configs/k8s_skypilot_single_job.yaml
sky jobs launch -y -n k8s-sky-dual   infra/cluster_submit_poc/configs/k8s_skypilot_dual_job.yaml
```

---

## 4. Recommendation & Next Steps

- **Adopt SkyPilot (`v0.15.0` + 5 minimal patches) as the unified Slurm + Kubernetes launcher candidate:** It is the only evaluated tool that natively supports both Slurm (Pyxis/Enroot) and private EKS (`kubectl port-forward`), multi-component heterogeneous **Job Groups** with `primary_tasks` cascading teardown, dedicated CPU-head topologies, and cross-cluster (Slurm + K8s) execution.
- **Retain `nrl-k8s` for K8s-native large-scale / DRA workloads:** `nrl-k8s` delivers 2.4×–4× faster warm-cache starts on EKS, manages KubeRay long-lived clusters cleanly, and owns DRA `ResourceClaimTemplate` lifecycle management that SkyPilot currently only passes through.
- **Do not adopt dstack:** Despite fast Slurm cold starts, it is architecturally blocked on private EKS (no `kubectl port-forward`, no `kai-scheduler`/DRA/`IPC_LOCK`), lacks native multi-job lifecycle management, and required 6 invasive Slurm patches.
- **Next Steps:**
  1. Upstream the 5 small SkyPilot patches (`sinfo --Node` timeout, `--cpu-bind=none`, K8s RuntimeClass 403, Service `deletecollection` 403 fallback) or pin them in a maintained fork.
  2. Deploy the SkyPilot API server inside an always-on cluster/bastion (rather than a developer laptop) to avoid AWS SSO expiry interrupting managed-job teardown.
  3. Validate multi-node GB300 NVL72 DRA `ResourceClaim` passthrough and Slurm `backfill` preemption recovery with SkyPilot managed jobs.

