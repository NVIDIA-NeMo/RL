# Cluster Submission POC (SkyPilot & dstack)

Lightweight, editable POC setup for running disaggregated NeMo-RL (`examples/run_single_controller.py`) jobs on Slurm and Kubernetes using patched **SkyPilot (`v0.15.0`)** and **dstack (`8ec035b`)**.

## Directory Layout

- `patches/skypilot-v0.15.0.patch`: Minimal Slurm (14k-GPU discovery, CPU binding) + K8s RBAC fallback patches.
- `patches/dstack-8ec035b.patch`: Slurm `--account`, `--container-mounts`, local `.squashfs`, `--time`, busy-node `--exclude`, and SSH `ConnectTimeout` patches.
- `configs/`: Example `~/.sky/config.yaml`, `~/.dstack/server/config.yml`, and Slurm / Kubernetes NeMo-RL job specs.
- `setup_poc.sh`: Clones pinned upstream commits, applies patches, and installs editable venvs outside the repo (`~/.cache/nemo_rl_cluster_submit_poc/` by default).

## Quickstart

```bash
# 1. Install patched editable SkyPilot and/or dstack
./infra/cluster_submit_poc/setup_poc.sh all       # or: skypilot | dstack

# 2. Configure cluster credentials (copy & fill in your user/account/paths)
cp infra/cluster_submit_poc/configs/sky_config.example.yaml ~/.sky/config.yaml
cp infra/cluster_submit_poc/configs/dstack_server_config.example.yml ~/.dstack/server/config.yml

# 3. Launch Slurm 100-step GRPO (SkyPilot / ray.sub baseline)
~/.cache/nemo_rl_cluster_submit_poc/venvs/skypilot/bin/sky jobs launch -y -n slurm-sky-single \
  infra/cluster_submit_poc/configs/slurm_skypilot_single_job.yaml

~/.cache/nemo_rl_cluster_submit_poc/venvs/skypilot/bin/sky jobs launch -y -n slurm-sky-dual \
  infra/cluster_submit_poc/configs/slurm_skypilot_dual_job.yaml

# 4. Launch Kubernetes (<K8S_CLUSTER>) 100-step GRPO (SkyPilot dedicated CPU head / nrl-k8s)
~/.cache/nemo_rl_cluster_submit_poc/venvs/skypilot/bin/sky jobs launch -y -n k8s-sky-single \
  infra/cluster_submit_poc/configs/k8s_skypilot_single_job.yaml

~/.cache/nemo_rl_cluster_submit_poc/venvs/skypilot/bin/sky jobs launch -y -n k8s-sky-dual \
  infra/cluster_submit_poc/configs/k8s_skypilot_dual_job.yaml

nrl-k8s run examples/configs/grpo_math_1B_automodel_single_controller.yaml \
  --infra infra/cluster_submit_poc/configs/k8s_nrl_single_job.infra.yaml --raycluster

nrl-k8s run examples/configs/grpo_math_1B_automodel_single_controller.yaml \
  --infra infra/cluster_submit_poc/configs/k8s_nrl_dual_job.infra.yaml --raycluster
```
