# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import functools
import importlib.metadata
import json
import os
import time
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, cast

from packaging.version import Version

if TYPE_CHECKING:
    import torch
    from vllm.config import ModelConfig

# Keep this module free of NeMo RL imports, including lazy ones inside
# functions: tools/external_gym_vllm/serve_vllm_on_ray.py loads it by path and
# calls _apply_vllm_patches in serving containers that do not install NeMo RL.

# PackedCaptureLogprobs replaces private OutputProcessor/LogprobsProcessor state
# that was checked on this vLLM release.
_PACKED_CAPTURE_VLLM_RELEASE = (0, 35)


class PackedCaptureLogprobs:
    """Install packed histories for captured FINAL_ONLY requests, with or without top-k."""

    def __init__(
        self,
        processor: Any,
        is_captured: Callable[[], bool],
        *,
        history_factory: Callable[..., Any],
    ) -> None:
        installed = importlib.metadata.version("vllm")
        if Version(installed).release[:2] != _PACKED_CAPTURE_VLLM_RELEASE:
            expected = ".".join(map(str, _PACKED_CAPTURE_VLLM_RELEASE))
            raise RuntimeError(
                "packed_capture_logprobs replaces vLLM's private request state, "
                f"checked on vLLM {expected}.x; vLLM {installed} is installed. "
                "Re-check nemo_rl.models.generation.vllm.patches.PackedCaptureLogprobs."
            )
        # vLLM is optional outside the generation worker's environment.
        from vllm.logprobs import FlatLogprobs, Logprob
        from vllm.sampling_params import RequestOutputKind

        self._processor = processor
        self._original = processor.add_request
        self._closed = False

        @functools.wraps(self._original)
        def add_request(request: Any, *args: Any, **kwargs: Any) -> Any:
            result = self._original(request, *args, **kwargs)
            if not is_captured():
                return result
            state = processor.request_states[request.request_id]
            lp = state.logprobs_processor
            if (
                lp is None
                or not isinstance(lp.logprobs, FlatLogprobs)
                # -1 asks for every vocabulary entry; packing keeps fixed-width rows.
                or lp.num_logprobs < 0
                or lp.num_prompt_logprobs is not None
                or state.output_kind != RequestOutputKind.FINAL_ONLY
            ):
                return result
            if len(lp.logprobs):
                raise RuntimeError("Install packed capture before the first token")
            lp.logprobs = history_factory(Logprob, width=lp.num_logprobs + 1)
            # vLLM 0.35's LogprobsProcessor is a slotted dataclass, so a method
            # cannot be set on one instance. Swap the class in place instead: the
            # subclass adds no slots, so the object keeps its layout and identity.
            lp.__class__ = _packed_logprobs_processor(type(lp))
            return result

        self._wrapper = add_request
        processor.add_request = add_request

    def close(self) -> None:
        if not self._closed and self._processor.add_request is self._wrapper:
            self._processor.add_request = self._original
        self._closed = True


@functools.cache
def _packed_logprobs_processor(base: type) -> type:
    """Return a subclass of ``base`` whose sample update appends to a packed history."""

    def _update_sample_logprobs(self: Any, logprobs_lists: Any) -> None:
        history = self.logprobs
        width = history.width
        token_ids, values, ranks, _ = logprobs_lists
        before = len(history)
        # vLLM pads every row to the step's widest top-k; native vLLM keeps
        # the sampled token and this request's own top-k, the first columns.
        history.append_arrays(token_ids[:, :width], values[:, :width], ranks)
        self.cumulative_logprob = history.cumulative_after(
            self.cumulative_logprob, start=before
        )

    # No new slots, so instances of ``base`` can switch to this class in place.
    return type(
        f"Packed{base.__name__}",
        (base,),
        {"__slots__": (), "_update_sample_logprobs": _update_sample_logprobs},
    )


def _get_vllm_file(relative_path: str) -> str:
    """Return absolute path to a vLLM file or raise if it cannot be found.

    The relative_path should be a POSIX-style path under the vllm
    package root, e.g. "v1/executor/ray_executor.py" or
    "attention/layer.py".
    """
    spec = find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(
            "vLLM package not found while attempting to patch "
            f"'{relative_path}'. Ensure vLLM is installed and "
            "available in this environment."
        )

    base_dir = next(iter(spec.submodule_search_locations))
    file_path = os.path.join(base_dir, *relative_path.split("/"))

    if not os.path.exists(file_path):
        raise RuntimeError(
            "Failed to locate expected vLLM file to patch. "
            f"Looked for '{relative_path}' at '{file_path}'. "
            "This likely indicates an unexpected vLLM installation "
            "layout or version mismatch."
        )

    return file_path


@contextmanager
def _locked_file_patch(file_path: str):
    """Yield (content, writer) under an exclusive file lock."""
    import fcntl

    lock_path = file_path + ".patch_lock"
    lock_fd = open(lock_path, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)

        with open(file_path, "r") as f:
            content = f.read()

        def write_back(new_content: str):
            with open(file_path, "w") as f:
                f.write(new_content)

        yield content, write_back
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()


def _forward_env_vars_to_ray_workers(extra_env_vars: list[str] | None) -> None:
    """Forward extra env vars to vLLM's Ray workers.

    Uses vLLM's additive VLLM_RAY_EXTRA_ENV_VARS_TO_COPY hook. NCCL_*, HF_*, and
    HUGGING_FACE_* vars are already copied by vLLM's default prefix list (this
    includes the NCCL_CUMEM_ENABLE/NCCL_NVLS_ENABLE workaround from
    https://github.com/NVIDIA-NeMo/RL/pull/898).

    The workers' interpreter needs no patch: RayExecutorV2 creates them with a
    ``runtime_env`` that omits ``py_executable``, so they inherit the value the
    parent NeMo-RL actor set.
    """
    env_vars_to_copy = ["RAY_ENABLE_UV_RUN_RUNTIME_ENV", *(extra_env_vars or [])]
    existing = os.environ.get("VLLM_RAY_EXTRA_ENV_VARS_TO_COPY", "")
    merged = {
        var.strip() for var in (*existing.split(","), *env_vars_to_copy) if var.strip()
    }
    os.environ["VLLM_RAY_EXTRA_ENV_VARS_TO_COPY"] = ",".join(sorted(merged))


def _patch_vllm_compile_cache_per_device(logger) -> None:
    """Add the GPU's device index to vLLM's per-rank compile cache folders.

    The code Inductor generates hard-codes the device index (``cuda:N``,
    ``torch.cuda._DeviceGuard(N)``), but vLLM names the cache folder after the
    rank only. Since vllm#61211 (vLLM >= 0.33) the cache key ignores placement,
    so an engine on GPUs 2-3 finds the folder an engine on GPUs 0-1 wrote, loads
    code compiled for cuda:0/1 and fails with a CUDA error. With the device index
    in the name, each placement compiles and caches its own copy; the cache key
    and the other caches stay shared. Patches the AOT compile cache
    (compilation/decorators.py) and the torch.compile cache
    (compilation/backends.py), and raises if either no longer matches.

    Applied by nemo_rl/utils/compile_cache.py on every node an engine runs on,
    not by _apply_vllm_patches, and only when persistent compile caches are on.
    Remove once vLLM puts the device index in the folder name or cache key.
    """
    old_snippet = 'f"rank_{rank}_{dp_rank}"'
    new_snippet = 'f"rank_{rank}_{dp_rank}_dev{torch.cuda.current_device()}"'
    for relative_path in ("compilation/decorators.py", "compilation/backends.py"):
        file_to_patch = _get_vllm_file(relative_path)
        with _locked_file_patch(file_to_patch) as (content, write_back):
            if new_snippet in content:
                continue
            if content.count(old_snippet) != 1 or "\nimport torch\n" not in content:
                raise RuntimeError(
                    "Persistent compile caches are on but the per-device cache "
                    f"folder patch does not match {file_to_patch}; the vLLM version "
                    "changed. Update _patch_vllm_compile_cache_per_device."
                )
            write_back(content.replace(old_snippet, new_snippet, 1))
    logger.info("Patched vLLM to keep one compile cache folder per GPU.")


def _patch_vllm_llama_eagle3_own_lm_head(logger) -> None:
    """Patch LlamaEagle3 to keep truncated draft lm_head ownership."""
    try:
        file_to_patch = _get_vllm_file("model_executor/models/llama_eagle3.py")
    except RuntimeError:
        logger.warning("Could not locate llama_eagle3.py for lm_head ownership patch.")
        return

    old_snippet = (
        "        self.lm_head = ParallelLMHead(\n"
        "            self.config.draft_vocab_size,\n"
        "            self.config.hidden_size,\n"
        "            quant_config=get_draft_quant_config(vllm_config),\n"
        '            prefix=maybe_prefix(prefix, "lm_head"),\n'
        "        )\n"
        "        self.logits_processor = LogitsProcessor(\n"
    )

    new_snippet = (
        "        self.lm_head = ParallelLMHead(\n"
        "            self.config.draft_vocab_size,\n"
        "            self.config.hidden_size,\n"
        "            quant_config=get_draft_quant_config(vllm_config),\n"
        '            prefix=maybe_prefix(prefix, "lm_head"),\n'
        "        )\n"
        "        self.has_own_lm_head = (\n"
        "            self.config.draft_vocab_size != self.config.vocab_size\n"
        "        )\n"
        "        self.logits_processor = LogitsProcessor(\n"
    )

    with _locked_file_patch(file_to_patch) as (content, write_back):
        if "self.has_own_lm_head = (" in content:
            logger.info("llama_eagle3 lm_head ownership patch already applied.")
            return

        if old_snippet not in content:
            logger.warning(
                "Could not apply llama_eagle3 lm_head ownership patch: "
                "expected code snippet not found in %s. "
                "The vLLM version may have changed.",
                file_to_patch,
            )
            return

        content = content.replace(old_snippet, new_snippet, 1)
        write_back(content)

    logger.info("Successfully patched llama_eagle3 lm_head ownership.")


# RayExecutorV2 is also patched at runtime by nemo_rl/utils/vllm_nsight_plugin.py
# (wraps _build_runtime_env; swaps the executor module's `ray` for per-worker GPU
# metrics). Check both on a vLLM bump.
def _patch_vllm_ray_executor_v2_tcpstore_port(logger) -> None:
    """Keep RayExecutorV2's TCPStore port out of the MessageQueue's scan range.

    vLLM 0.25's ``RayExecutorV2._init_executor`` picks the torch.distributed
    TCPStore port with a bind-probe (Step 3) but only binds it much later, in
    the rank-0 worker's ``init_process_group``. In between, Step 4 builds the
    broadcast ``MessageQueue``; when the engine spans nodes that queue needs a
    real TCP socket, so it calls ``get_open_port()`` and *binds and holds* the
    result (``shm_broadcast.py``: ``remote_subscribe_port = get_open_port()``
    then ``remote_socket.bind(...)``). Both searches start at ``VLLM_PORT``, so
    the queue deterministically takes the very port the probe just released and
    engine startup dies with ``EADDRINUSE`` (DeepSeek-V3 generation TP=32,
    observed on port 7000). Engines that fit on one node use a shm/ipc socket
    instead and never allocate a TCP port here, which is why only node-spanning
    engines are affected.

    Offsetting the TCPStore search past the queue's scan range removes the
    collision while keeping both ports inside the engine's 100-port window, and
    therefore below the OS ephemeral floor. That band is deliberate: leaving
    ``VLLM_PORT`` unset would send vLLM to kernel-assigned ephemeral ports and
    reintroduce the TOCTOU contention this layout exists to prevent (#2380,
    #3103).

    The offset must be applied *before* the ``local_dp_rank is None`` test, not
    inside it. vLLM's own disjoint-window branch below reads as if it only
    applies to DP engines, but ``ParallelConfig.__post_init__`` takes the
    "offline SPMD" path for every engine NeMo-RL builds and assigns
    ``data_parallel_rank_local = envs.VLLM_DP_RANK_LOCAL`` (0 by default) and
    ``data_parallel_master_port = envs.VLLM_DP_MASTER_PORT`` (0 by default). So
    a plain non-DP engine arrives here with ``local_dp_rank=0``, not ``None``:
    the ``None`` branch is dead, and the DP branch searches from
    ``0 + 100 + 0 * 32 = 100``, fails all 32 attempts on the privileged range,
    and falls through to ``get_open_port()`` — straight back to ``VLLM_PORT``.
    That is exactly the port the MessageQueue takes. See RL-1104.

    vLLM 0.29 fixes the race upstream (vllm-project/vllm#53666, #50969): the
    rank-0 actor now binds the TCPStore itself, on a kernel-assigned port, and
    *holds* that socket (``self._dist_init_store = store``) until
    ``init_process_group`` reuses it, so there is no probe/bind window for the
    MessageQueue to land in. That is not the TOCTOU pattern the reserved band
    guards against (the port is never released between selection and use), and
    ``_select_tcpstore_port`` no longer exists to patch. When that upstream
    marker is present this function logs at info level and leaves the file
    alone.

    Returns without raising when neither form is found, but logs at warning
    level so a silent no-op is visible in worker logs.
    """
    try:
        file_to_patch = _get_vllm_file("v1/executor/ray_executor_v2.py")
    except RuntimeError:
        logger.warning(
            "Could not locate ray_executor_v2.py; TCPStore port patch NOT applied. "
            "Engines spanning nodes may fail with EADDRINUSE at startup."
        )
        return

    # vLLM >= 0.29: RayWorkerProc.create_dist_init_method binds and keeps the
    # TCPStore before publishing its port (vllm-project/vllm#50969).
    upstream_fix_marker = "self._dist_init_store = store"
    marker = "start_port=envs.VLLM_PORT + 32"
    old_snippet = (
        "        if local_dp_rank is None:\n            return get_open_port()\n"
    )
    new_snippet = (
        "        if envs.VLLM_PORT is not None:\n"
        "            # NeMo-RL: this port and the broadcast MessageQueue's remote\n"
        "            # socket are both allocated from VLLM_PORT, but the queue\n"
        "            # binds and holds its port before this one is bound in the\n"
        "            # rank-0 worker, so a shared search collides. Search a window\n"
        "            # past the queue's, still inside the engine's reserved\n"
        "            # 100-port band.\n"
        "            #\n"
        "            # This has to run *before* the local_dp_rank test below:\n"
        "            # ParallelConfig leaves a non-DP engine with\n"
        "            # data_parallel_rank_local=0 (not None) and\n"
        "            # data_parallel_master_port=0, so that branch searches from\n"
        "            # port 100, fails on the privileged range, and falls back to\n"
        "            # get_open_port() -- straight back to VLLM_PORT.\n"
        "            try:\n"
        "                return _get_open_port(\n"
        "                    start_port=envs.VLLM_PORT + 32, max_attempts=32\n"
        "                )\n"
        "            except RuntimeError:\n"
        "                pass\n"
        "        if local_dp_rank is None:\n"
        "            return get_open_port()\n"
    )

    with _locked_file_patch(file_to_patch) as (content, write_back):
        if marker in content:
            logger.info("vLLM RayExecutorV2 TCPStore port patch already applied.")
            return
        if upstream_fix_marker in content:
            logger.info(
                "vLLM binds the RayExecutorV2 TCPStore before publishing its port "
                "(vllm-project/vllm#50969); NeMo-RL TCPStore port patch not needed."
            )
            return

        if old_snippet not in content:
            logger.warning(
                "Could not apply RayExecutorV2 TCPStore port patch: expected "
                "snippet not found in %s. The vLLM version may have changed. "
                "Engines spanning nodes may fail with EADDRINUSE at startup.",
                file_to_patch,
            )
            return

        content = content.replace(old_snippet, new_snippet, 1)
        write_back(content)

    # Read back so a patch that silently failed to land is not reported as
    # applied; this is the failure mode that previously went unnoticed.
    try:
        with open(file_to_patch) as handle:
            applied = marker in handle.read()
    except OSError as error:
        logger.warning("Could not verify TCPStore port patch: %s", error)
        return

    if applied:
        logger.info("Successfully patched vLLM RayExecutorV2 TCPStore port selection.")
    else:
        logger.warning(
            "RayExecutorV2 TCPStore port patch did not persist to %s. Engines "
            "spanning nodes may fail with EADDRINUSE at startup.",
            file_to_patch,
        )


def _patch_vllm_shm_broadcast_bind_retry(logger) -> None:
    """Keep MessageQueue's remote socket in the reserved band with bind retries.

    vLLM 0.28 binds port zero directly, avoiding the old probe/bind race but
    ignoring ``VLLM_PORT``. Restore reserved-band selection with retries so
    engine sockets do not consume the ephemeral ports used by other services.
    A probe alone releases its socket before ZMQ binds, leaving a TOCTOU race.

    On vLLM 0.25 that race is lost reliably, not occasionally. Every
    ``RayWorkerProc`` on a **non-driver** node takes ``n_local_reader=0``
    (``ray_executor_v2.py::_init_message_queues``), so every one of them needs
    a real TCP port, and they all scan from the same ``VLLM_PORT`` -- 7000 for
    a node-spanning engine. ``_init_message_queues`` runs immediately after
    ``init_device()``, whose process-group setup is a collective barrier, so
    all workers on the node arrive at the probe within microseconds of each
    other, all see the same port free, and all but one die with::

        zmq.error.ZMQError: Address already in use (addr='tcp://10.65.1.9:7000')

    Workers on the driver node take ``n_local_reader=1`` and use an ``ipc://``
    socket instead, which is why only node-spanning engines are affected --
    and why no nightly test catches it (none runs an engine whose
    ``tensor_parallel_size * pipeline_parallel_size`` exceeds
    ``cluster.gpus_per_node``). See RL-1111.

    Fix the race at the bind rather than the probe: retry, advancing past the
    port that was lost. This is safe and terminating because a port a peer
    already holds with ZMQ *is* visible to the next ``_get_open_port`` probe
    (a plain ``bind(("", port))`` on it fails with ``EADDRINUSE``), so each
    retry makes forward progress.

    Deliberately keeps the search anchored at ``VLLM_PORT`` instead of letting
    vLLM fall back to ``bind(("", 0))``: kernel-assigned ephemeral ports are
    exactly the TOCTOU contention the reserved sub-ephemeral band exists to
    prevent (#2380, #3103).

    Patching the bind (rather than handing each worker a private start port)
    also covers every other ``MessageQueue`` with a remote reader -- notably
    the executor's own ``rpc_broadcast_mq`` -- instead of the one call site
    that happens to be failing today.

    Returns without raising when the snippet is missing, but logs at warning
    level so a silent no-op is visible in worker logs.
    """
    try:
        file_to_patch = _get_vllm_file(
            "distributed/device_communicators/shm_broadcast.py"
        )
    except RuntimeError:
        logger.warning(
            "Could not locate shm_broadcast.py; MessageQueue bind-retry patch "
            "NOT applied. Engines spanning nodes may fail with EADDRINUSE at "
            "startup."
        )
        return

    marker = "_nrl_bind_attempts"
    old_snippet = (
        '            self.remote_socket.bind(f"tcp://{connect_ip}:0")\n'
        "            last_endpoint = self.remote_socket.getsockopt(zmq.LAST_ENDPOINT)\n"
        '            remote_subscribe_port = last_endpoint.decode().rsplit(":", 1)[1]\n'
    )
    new_snippet = (
        "            from vllm.utils.network_utils import get_open_port, _get_open_port\n"
        "\n"
        "            remote_subscribe_port = get_open_port()\n"
        "            # NeMo-RL: get_open_port() above probed this port and then\n"
        "            # released it; ZMQ only binds it for real here. Every worker\n"
        "            # on a non-driver node builds its response queue at the same\n"
        "            # instant (init_device()'s collective releases them together)\n"
        "            # scanning from the same VLLM_PORT, so they all probe the same\n"
        "            # free port and all but one die with EADDRINUSE. Retry around\n"
        "            # the bind instead of trusting the probe: a port a peer already\n"
        "            # holds IS visible to the next probe, so advancing past the\n"
        "            # loser terminates. Ports stay in the reserved VLLM_PORT band\n"
        "            # rather than falling back to kernel-ephemeral ones, which is\n"
        "            # the contention that band exists to avoid (#2380, #3103).\n"
        "            _nrl_bind_attempts = 64\n"
        "            for _nrl_bind_attempt in range(_nrl_bind_attempts):\n"
        '                socket_addr = f"tcp://{connect_ip}:{remote_subscribe_port}"\n'
        "                try:\n"
        "                    self.remote_socket.bind(socket_addr)\n"
        "                    break\n"
        "                except zmq.ZMQError:\n"
        "                    if _nrl_bind_attempt == _nrl_bind_attempts - 1:\n"
        "                        raise\n"
        "                    logger.info(\n"
        '                        "Port %s was taken between probe and bind; '
        'retrying.",\n'
        "                        remote_subscribe_port,\n"
        "                    )\n"
        "                    remote_subscribe_port = (\n"
        "                        _get_open_port(start_port=remote_subscribe_port + 1)\n"
        "                        if envs.VLLM_PORT is not None\n"
        "                        else get_open_port()\n"
        "                    )\n"
    )

    with _locked_file_patch(file_to_patch) as (content, write_back):
        if marker in content:
            logger.info("vLLM MessageQueue bind-retry patch already applied.")
            return

        if old_snippet not in content:
            logger.warning(
                "Could not apply MessageQueue bind-retry patch: expected "
                "snippet not found in %s. The vLLM version may have changed. "
                "Engines spanning nodes may fail with EADDRINUSE at startup.",
                file_to_patch,
            )
            return

        content = content.replace(old_snippet, new_snippet, 1)
        write_back(content)

    # Read back so a patch that silently failed to land is not reported as
    # applied; this is the failure mode that previously went unnoticed.
    try:
        with open(file_to_patch) as handle:
            applied = marker in handle.read()
    except OSError as error:
        logger.warning("Could not verify MessageQueue bind-retry patch: %s", error)
        return

    if applied:
        logger.info("Successfully patched vLLM MessageQueue remote socket bind.")
    else:
        logger.warning(
            "MessageQueue bind-retry patch did not persist to %s. Engines "
            "spanning nodes may fail with EADDRINUSE at startup.",
            file_to_patch,
        )


def _patch_vllm_radio_layerscale_loader(logger) -> None:
    """Give RADIO LayerScale weights the checkpoint did not supply their identity value.

    ``RadioLayer`` scales each residual branch by ``layer_scale{1,2}.lambda1``.
    Folded checkpoints ship no LayerScale tensors at all. NeMo-RL forces
    ``load_format=dummy`` because weights arrive by refit, so anything the
    loader does not populate keeps its random initialization: the vision tower
    then multiplies every residual branch by noise. The failure is silent --
    unchanged step time, a collapsed reward, and a large
    train/token_mult_prob_error.

    vLLM 0.35's ``RadioModel.load_weights`` loads both checkpoint layouts
    through ``AutoWeightsLoader`` (its name mapper routes legacy ``ls{1,2}``
    names to ``layer_scale{1,2}.lambda1``), so explicit LayerScale weights
    already load. This patch adds the fill for the missing ones at the tail of
    that loader, using ``config.layerscale_value`` (1.0 when the config omits
    it). The anchor is verified against stock vLLM 0.35.0.

    Refit calls ``load_weights`` once per size-limited batch, so names loaded
    by any earlier call are remembered on the module and never re-filled.
    """
    try:
        file_to_patch = _get_vllm_file("model_executor/models/radio.py")
    except RuntimeError:
        logger.warning("Could not locate radio.py for the LayerScale loader patch.")
        return

    old_snippet = """        return loaded

    def _extract_final(
"""
    new_snippet = """        layerscale_value = getattr(self.config, "layerscale_value", 1.0)
        # Refit calls load_weights once per batch. Remember every LayerScale name
        # any batch has loaded, so a later batch does not reset it to the value.
        ever_loaded_ls = getattr(self, "_nemo_rl_loaded_layerscale", set())
        ever_loaded_ls.update(n for n in loaded if n.endswith(".lambda1"))
        self._nemo_rl_loaded_layerscale = ever_loaded_ls
        for ls_name, ls_param in self.named_parameters():
            if (
                ls_name.endswith(".lambda1")
                and ls_name not in ever_loaded_ls
                and not ls_param.is_meta
            ):
                from vllm.model_executor.model_loader.weight_utils import (
                    default_weight_loader,
                )

                # Native reload defers defaults until the complete refit ends.
                weight_loader = getattr(ls_param, "weight_loader", default_weight_loader)
                weight_loader(ls_param, torch.full_like(ls_param, layerscale_value))
                ever_loaded_ls.add(ls_name)
                loaded.add(ls_name)
        return loaded

    def _extract_final(
"""

    with _locked_file_patch(file_to_patch) as (content, write_back):
        if new_snippet in content:
            logger.info("vLLM RADIO LayerScale loader patch already applied.")
            return
        if content.count(old_snippet) != 1:
            # Without the fill loop the parameters stay at dummy init.
            raise RuntimeError(
                "Could not apply vLLM RADIO LayerScale loader patch: the "
                f"load_weights tail anchor was not found in {file_to_patch}. "
                "LayerScale parameters would keep their dummy initialization."
            )
        write_back(content.replace(old_snippet, new_snippet, 1))

    logger.info("Successfully patched vLLM RADIO LayerScale loading.")


def _patch_vllm_radio_final_layernorm(logger) -> None:
    """Make vLLM's Super Omni final vision LayerNorm match the Megatron scoring path.

    vLLM 0.35 builds the layer itself, but runs it in the LLM dtype after the
    BF16 cast, applies it even when no checkpoint weights were loaded, and only
    reads the ``vision_projector.`` weight names. This patch runs it in FP32
    before the cast, turns it on only once both affine parameters have loaded
    (so dummy startup + refit stays a no-op until then), and also reads the bare
    ``vision_final_layernorm.`` names.
    Supports stock vLLM 0.35 source or this patch's complete output; unexpected
    source layouts fail before writing rather than being skipped.
    References: RL #4036.
    """
    try:
        file_to_patch = _get_vllm_file("model_executor/models/nano_nemotron_vl.py")
    except RuntimeError:
        logger.warning("Could not locate the Nemotron VL model for final LayerNorm.")
        return

    replacements = (
        (
            """            # Match the HF vision projector for checkpoints trained with MTP.
            self.vision_final_layernorm = (
                nn.LayerNorm(
                    vit_hidden_size,
                    eps=getattr(vision_config, "layer_norm_eps", 1e-6),
                ).to(llm_dtype)
                if (getattr(config.text_config, "num_nextn_predict_layers", 0) or 0) > 0
                else None
            )
""",
            """            self.vision_final_layernorm: nn.LayerNorm | None = None
            if (
                getattr(config.text_config, "num_nextn_predict_layers", 0) or 0
            ) > 0:
                # Keep the tiny affine in fp32 so normalization matches the
                # Megatron scoring path; checkpoint BF16 values load into it.
                self.vision_final_layernorm = nn.LayerNorm(
                    vit_hidden_size,
                    eps=getattr(vision_config, "layer_norm_eps", 1.0e-6),
                ).float()
            self._loaded_vision_final_layernorm_params: set[str] = set()
            self._vision_final_layernorm_enabled = False
""",
        ),
        (
            """    def extract_feature_dynamic(
        self, pixel_values: torch.Tensor, imgs_sizes: list[tuple[int, int]]
""",
            """    def _apply_vision_final_layernorm(
        self, vit_embeds: torch.Tensor
    ) -> torch.Tensor:
        if not self._vision_final_layernorm_enabled:
            return vit_embeds
        assert self.vision_final_layernorm is not None
        output_dtype = vit_embeds.dtype
        return self.vision_final_layernorm(vit_embeds.float()).to(output_dtype)

    def extract_feature_dynamic(
        self, pixel_values: torch.Tensor, imgs_sizes: list[tuple[int, int]]
""",
        ),
        (
            """        _, vit_embeds = self.vision_model(pixel_values, imgs_sizes=imgs_sizes)
        vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
        if self.vision_final_layernorm is not None:
            vit_embeds = self.vision_final_layernorm(vit_embeds)
""",
            """        _, vit_embeds = self.vision_model(pixel_values, imgs_sizes=imgs_sizes)
        vit_embeds = self._apply_vision_final_layernorm(vit_embeds)
        vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
""",
        ),
        (
            """            else:
                _, vit_embeds = self.vision_model(chunk)
            vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
            if self.vision_final_layernorm is not None:
                vit_embeds = self.vision_final_layernorm(vit_embeds)
""",
            """            else:
                _, vit_embeds = self.vision_model(chunk)
            vit_embeds = self._apply_vision_final_layernorm(vit_embeds)
            vit_embeds = vit_embeds.to(dtype=torch.bfloat16)
""",
        ),
        (
            """        vision_norm_prefix = "vision_projector.vision_final_layernorm."

        def is_vision_norm_weights(name: str) -> bool:
            return name.startswith(vision_norm_prefix)
""",
            """        def get_final_layernorm_name(name: str) -> str | None:
            for prefix in (
                "vision_final_layernorm.",
                "vision_projector.vision_final_layernorm.",
            ):
                if name.startswith(prefix):
                    return name.removeprefix(prefix)
            return None
""",
        ),
        (
            """                elif is_vision_norm_weights(name):
                    if not load_multimodal_weights:
                        continue
                    param_name = name.removeprefix(vision_norm_prefix)
                    assert param_name in vision_norm_params, (
                        f"Unexpected vision LayerNorm weight: {name}"
                    )
                    with torch.no_grad():
                        default_weight_loader(vision_norm_params[param_name], w)
""",
            """                elif (param_name := get_final_layernorm_name(name)) is not None:
                    if not load_multimodal_weights:
                        continue
                    if self.vision_final_layernorm is None:
                        raise ValueError(
                            "Checkpoint has final vision LayerNorm weights but "
                            "the model configuration did not construct the layer"
                        )
                    param = vision_norm_params[param_name]
                    with torch.no_grad():
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, w)
                    self._loaded_vision_final_layernorm_params.add(param_name)
                    if (
                        self._loaded_vision_final_layernorm_params
                        >= vision_norm_params.keys()
                    ):
                        self._vision_final_layernorm_enabled = True
""",
        ),
    )
    with _locked_file_patch(file_to_patch) as (content, write_back):
        # Upgrade installations patched before final-norm loading became hook-aware.
        previous_loader = """                    with torch.no_grad():
                        default_weight_loader(vision_norm_params[param_name], w)
                    self._loaded_vision_final_layernorm_params.add(param_name)
"""
        hook_loader = """                    param = vision_norm_params[param_name]
                    with torch.no_grad():
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, w)
                    self._loaded_vision_final_layernorm_params.add(param_name)
"""
        original_content = content
        content = content.replace(previous_loader, hook_loader, 1)
        if all(new in content for _, new in replacements):
            if content != original_content:
                write_back(content)
            return
        if any(content.count(old) != 1 for old, _ in replacements):
            raise RuntimeError(
                "Final vision LayerNorm patch requires the vLLM 0.35 model source "
                f"or its fully patched equivalent: {file_to_patch}"
            )
        for old, new in replacements:
            content = content.replace(old, new, 1)
        write_back(content)
    logger.info("Patched checkpoint-backed Super Omni final vision LayerNorm.")


def _patch_vllm_nano_vl_projector_loader(logger) -> None:
    """Backport hook-aware Nano Nemotron VL projector loading."""
    # vLLM 0.33.0 still writes mlp1 through default_weight_loader, which native
    # layerwise reload drops; the same fix in vLLM #61287 was closed unmerged.
    file_to_patch = _get_vllm_file("model_executor/models/nano_nemotron_vl.py")
    old_snippet = """                param = adapter_dict[trimmed_name]
                with torch.no_grad():
                    default_weight_loader(param, w)
"""
    new_snippet = """                param = adapter_dict[trimmed_name]
                with torch.no_grad():
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, w)
"""
    with _locked_file_patch(file_to_patch) as (content, write_back):
        if new_snippet in content:
            return
        if content.count(old_snippet) != 1:
            raise RuntimeError(
                "Nano Nemotron VL projector patch requires the pinned vLLM loader "
                "or its hook-aware equivalent"
            )
        write_back(content.replace(old_snippet, new_snippet, 1))
    logger.info("Patched Nano Nemotron VL projector parameter loading.")


def _patch_vllm_generation_config_stop_set(logger) -> None:
    """Make EOS ids from generation_config.json stop generation (vLLM #69815).

    vLLM 0.35 freezes ``stop_token_ids`` into ``_stop_token_ids_set`` when a
    SamplingParams is built, and the scheduler checks only that set.
    ``update_from_generation_config`` adds the model's generation_config EOS ids
    afterwards without refreshing it. NeMo RL starts vLLM with
    ``skip_tokenizer_init``, so those ids are the only EOS vLLM knows: a model
    whose chat turn ends with one (Moonlight's ``<|im_end|>``) never stops.
    """
    import sys

    file_to_patch = _get_vllm_file("sampling_params.py")
    old_snippet = "                    self.stop_token_ids = list(eos_ids)\n"
    new_snippet = (
        old_snippet
        + "                    self._stop_token_ids_set = frozenset(self.stop_token_ids)\n"
    )
    with _locked_file_patch(file_to_patch) as (content, write_back):
        if new_snippet not in content:
            if content.count(old_snippet) != 1:
                raise RuntimeError(
                    "generation_config stop-set patch requires vLLM 0.35's "
                    "SamplingParams.update_from_generation_config"
                )
            write_back(content.replace(old_snippet, new_snippet, 1))
            logger.info("Patched SamplingParams to refresh its stop-token set.")

    # Processes that imported vLLM before the file edit keep the old method.
    module = sys.modules.get("vllm.sampling_params")
    if module is None:
        return
    sampling_params_cls = module.SamplingParams
    original = sampling_params_cls.update_from_generation_config
    if getattr(original, "_nemo_rl_refreshes_stop_set", False):
        return

    def update_from_generation_config(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._stop_token_ids_set = frozenset(self.stop_token_ids or ())

    update_from_generation_config._nemo_rl_refreshes_stop_set = True
    sampling_params_cls.update_from_generation_config = update_from_generation_config


def _patch_vllm_glm_decoder_sequence_parallel_moe(logger) -> None:
    """Restore the vLLM 0.24 decoder boundary for GLM DSA models.

    vLLM 0.25.1 keeps hidden states sequence-parallel across attention and MoE
    decoder layers when TP, DP, and EP are all enabled. GLM-5.1/5.2 decode
    diverges on that new path: the first generated token is correct, while
    subsequent decode-token logprobs collapse. Keep vLLM's existing MoE-local
    sequence parallelism, but disable the new decoder-level optimization for
    ``glm_moe_dsa`` so the MoE gathers its output as it did in vLLM 0.24.

    The upstream bug and proposed fix are tracked at
    https://github.com/vllm-project/vllm/issues/50154 and
    https://github.com/vllm-project/vllm/pull/50155. Remove this patch after
    upgrading to a vLLM release containing the fix and validating iterative
    GLM-5.1/5.2 decode with TP, DP, and EP all enabled.
    """
    try:
        file_to_patch = _get_vllm_file("model_executor/models/deepseek_v2.py")
    except RuntimeError:
        logger.warning(
            "Could not locate deepseek_v2.py for the GLM decoder SP-MoE patch."
        )
        return

    old_snippet = """        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe and is_moe_layer
        )
"""
    new_snippet = """        self.use_sequence_parallel_moe = (
            parallel_config.use_sequence_parallel_moe
            and is_moe_layer
            # vLLM 0.25.1's decoder-level SP-MoE path corrupts iterative
            # decoding for GLM-5.1/5.2. Retain the vLLM 0.24 MoE-local path.
            and getattr(config, "model_type", None) != "glm_moe_dsa"
        )
"""

    with _locked_file_patch(file_to_patch) as (content, write_back):
        if new_snippet in content:
            logger.info("vLLM GLM decoder SP-MoE patch already applied.")
            return
        if old_snippet not in content:
            logger.warning(
                "Could not apply vLLM GLM decoder SP-MoE patch: expected "
                "vLLM 0.35 source shape was not found in %s.",
                file_to_patch,
            )
            return
        write_back(content.replace(old_snippet, new_snippet, 1))

    logger.info("Successfully disabled decoder-level SP-MoE for GLM DSA models.")


def _patch_vllm_glm_loop_routed_experts_visits(logger) -> None:
    """Give every GLM-5.4 loop visit its own routed-experts row.

    vLLM binds one capture row per MoE module, and looped layers share the module, so each
    cycle overwrites the first cycle's row and later rows stay zero.
    """
    try:
        capturer_file = _get_vllm_file(
            "model_executor/layers/fused_moe/routed_experts_capturer.py"
        )
        model_file = _get_vllm_file("models/glm_loop/nvidia/model.py")
    except RuntimeError:
        return  # vLLM without GLM Loop: nothing to patch.

    capturer_old = """    def capture(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        if not 0 <= layer_id < self.device_buffer.shape[1]:"""
    capturer_new = """    def capture(self, layer_id: int, topk_ids: torch.Tensor) -> None:
        layer_id += _ROUTED_EXPERTS_ROW_OFFSET[0]
        if not 0 <= layer_id < self.device_buffer.shape[1]:"""
    helper_old = "logger = logging.getLogger(__name__)\n"
    helper_new = (
        helper_old
        + """
# Row offset of the decoder visit being captured (looped models share one MoE across visits).
_ROUTED_EXPERTS_ROW_OFFSET = [0]


def routed_experts_row_offset(offset: int):
    import contextlib

    @contextlib.contextmanager
    def _offset():
        previous = _ROUTED_EXPERTS_ROW_OFFSET[0]
        _ROUTED_EXPERTS_ROW_OFFSET[0] = previous + offset
        try:
            yield
        finally:
            _ROUTED_EXPERTS_ROW_OFFSET[0] = previous

    return _offset()
"""
    )
    with _locked_file_patch(capturer_file) as (content, write_back):
        if "_ROUTED_EXPERTS_ROW_OFFSET" in content:
            logger.info("vLLM GLM Loop routed-experts capture patch already applied.")
        elif content.count(capturer_old) != 1 or content.count(helper_old) != 1:
            logger.warning(
                "Could not apply vLLM GLM Loop routed-experts capture patch: expected "
                "capturer source shape was not found in %s.",
                capturer_file,
            )
            return
        else:
            write_back(
                content.replace(capturer_old, capturer_new, 1).replace(
                    helper_old, helper_new, 1
                )
            )

    model_old_fwd = """    the cycle-0 layer's forward.
    \"\"\"

    forward = _decoder_forward
"""
    model_new_fwd = """    the cycle-0 layer's forward.
    \"\"\"

    def forward(self, *args, **kwargs):
        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
            routed_experts_row_offset,
        )

        # The shared MoE captures at its cycle-0 slot's row; move it to this slot's row.
        with routed_experts_row_offset(self.layer_idx - self.routed_experts_source_slot):
            return _decoder_forward(self, *args, **kwargs)
"""
    model_old_init = """        self.mlp = source.mlp
        self.mlp_output_reduced = getattr(source, "mlp_output_reduced", False)
"""
    model_new_init = (
        model_old_init
        + """        self.routed_experts_source_slot = source.layer_idx
"""
    )
    with _locked_file_patch(model_file) as (content, write_back):
        if "routed_experts_source_slot" in content:
            logger.info("vLLM GLM Loop later-cycle capture patch already applied.")
            return
        if content.count(model_old_fwd) != 1 or content.count(model_old_init) != 1:
            logger.warning(
                "Could not apply vLLM GLM Loop later-cycle capture patch: expected "
                "model source shape was not found in %s.",
                model_file,
            )
            return
        write_back(
            content.replace(model_old_fwd, model_new_fwd, 1).replace(
                model_old_init, model_new_init, 1
            )
        )
    logger.info("Installed GLM Loop per-visit routed-experts capture.")


_RADIO_INDEX_FILE = "model.safetensors.index.json"


def _immutable_revision(model_config: "ModelConfig") -> str | None:
    revision = (
        getattr(model_config.hf_config, "_commit_hash", None) or model_config.revision
    )
    if (
        isinstance(revision, str)
        and len(revision) == 40
        and all(char in "0123456789abcdefABCDEF" for char in revision)
    ):
        return revision
    return None


def _is_identity_radio(radio_config: Any) -> bool:
    # vLLM builds a Transformers RadioConfig; its LayerScales start at layerscale_value.
    return (
        getattr(radio_config, "model_type", None) == "radio"
        and getattr(radio_config, "layerscale_value", None) == 1.0
    )


def uses_identity_radio(model: "torch.nn.Module") -> bool:
    """Whether the model's vision encoder is a vLLM RADIO with identity LayerScales."""
    unwrap = getattr(model, "unwrap", None)
    if callable(unwrap):
        model = cast("torch.nn.Module", unwrap())
    radio = getattr(model, "vision_model", None)
    return _is_identity_radio(getattr(radio, "config", None))


def prefetch_radio_checkpoint_index(model_config: "ModelConfig") -> None:
    """Cache the RADIO checkpoint index on this worker before the first refit.

    Dummy-loaded generation workers never download checkpoint files, so the
    LayerScale identity check could otherwise miss the index at refit time.
    """
    if Path(model_config.model).is_dir():
        return
    revision = _immutable_revision(model_config)
    if revision is None:
        return
    import httpx
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(model_config.model, _RADIO_INDEX_FILE, revision=revision)
    # Hub, offline and cache errors are OSErrors; proxy and exhausted-retry
    # transport errors escape as httpx errors.
    except (OSError, httpx.HTTPError) as error:
        import logging

        logging.getLogger(__name__).warning(
            "Could not cache %s for %s@%s; RADIO refits that omit LayerScales "
            "will fail: %s",
            _RADIO_INDEX_FILE,
            model_config.model,
            revision,
            error,
        )


def _radio_has_identity_checkpoint(
    radio_config: Any, model_config: "ModelConfig"
) -> bool:
    """Verify the original checkpoint's optional, absent identity LayerScales."""
    if not _is_identity_radio(radio_config):
        return False

    source = Path(model_config.model)
    index = source / _RADIO_INDEX_FILE
    if source.is_dir():
        if not index.is_file():
            return False
    else:
        revision = _immutable_revision(model_config)
        if revision is None:
            return False
        # Read only the cached immutable revision; prepare_refit_info prefetches it.
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            model_config.model, _RADIO_INDEX_FILE, revision=revision
        )
        if not isinstance(cached, str):
            return False
        index = Path(cached)
    with index.open() as handle:
        keys = json.load(handle)["weight_map"]
    vision_keys = [key for key in keys if key.startswith("vision_model.")]
    return bool(vision_keys) and not any(
        part in ("ls1", "ls2", "layer_scale1", "layer_scale2", "lambda1")
        for key in vision_keys
        for part in key.split(".")
    )


def finalize_radio_layerscale_loading(
    model: "torch.nn.Module", model_config: "ModelConfig"
) -> None:
    """Complete RADIO scales once all explicit refit weights have been loaded."""
    unwrap = getattr(model, "unwrap", None)
    if callable(unwrap):
        model = cast("torch.nn.Module", unwrap())
    radio = getattr(model, "vision_model", None)
    initialized = getattr(radio, "_nemo_rl_loaded_layerscale", None)
    if initialized is None:
        return

    # Read native metadata only while a real layerwise refit is active.
    import torch
    from vllm.model_executor.model_loader.reload.layerwise import get_layerwise_info

    updates = []
    for prefix, layer in radio.named_modules():
        # vLLM 0.35's RadioLayerScale holds its scale as its only parameter, ``lambda1``.
        if "lambda1" not in layer._parameters:
            continue
        info = get_layerwise_info(layer)
        if info.kernel_tensors is None:
            continue
        if any(name == "lambda1" for name, _ in info.loaded_weights):
            continue
        full_name = f"{prefix}.lambda1"
        if full_name not in initialized:
            updates.append((full_name, layer, info.kernel_tensors[0]["lambda1"]))

    if updates and not _radio_has_identity_checkpoint(
        getattr(radio, "config", None), model_config
    ):
        raise ValueError(
            "RADIO refit omitted uninitialized LayerScale weights without a "
            "verified identity-only checkpoint; export the explicit policy scales"
        )
    for full_name, layer, template in updates:
        layer.lambda1.weight_loader(layer.lambda1, torch.ones_like(template))
        initialized.add(full_name)


@contextmanager
def radio_layerscale_full_reload(
    model: "torch.nn.Module", model_config: "ModelConfig"
) -> Iterator[None]:
    """Finish buffered RADIO vision loading before the runner finalizes reload."""
    radio = getattr(model, "vision_model", None)
    if getattr(getattr(radio, "config", None), "model_type", None) != "radio":
        yield
        return
    # vLLM models add load_weights beyond nn.Module's declared interface.
    reloadable = cast(Any, model)
    original = reloadable.load_weights
    had_override = "load_weights" in vars(model)

    def load_weights(
        weights: Iterable[tuple[str, "torch.Tensor"]],
    ) -> set[str] | None:
        result = original(weights)
        finalize_radio_layerscale_loading(model, model_config)
        return result

    reloadable.load_weights = load_weights
    try:
        yield
    finally:
        if had_override:
            reloadable.load_weights = original
        else:
            del reloadable.load_weights


@contextmanager
def modelopt_moe_amax_aliases(model: "torch.nn.Module") -> Iterator[None]:
    """Temporarily expose nested ModelOpt MoE amax buffers to vLLM's loader.

    Verified against vLLM 0.26.0: ``RoutedExperts.load_weights`` maps expert
    amax keys to names such as ``w13_input_quantizer._amax``, then resolves
    them with one ``getattr``. This refit path sends ModelOpt buffers through
    that loader, which offers no hook for resolving nested target names.

    Nemotron-H reached this loader after vLLM removed the inner
    ``NemotronHModel.load_weights`` in 0.26.0. Its old flat parameter lookup
    accepted dotted keys exposed by our buffer-to-parameter adapter:
    https://github.com/vllm-project/vllm/commit/c233d90aa826df072872df47b201450059be8e71

    Aliases reference the original tensors without registering additional
    buffers or state-dict entries. Existing attributes belong to the caller
    or an outer context and are preserved. Only aliases created here are
    removed, including when setup or weight loading raises.

    Args:
        model: ModelOpt model whose MoE quantizer buffers will be refitted.
    """
    aliased: list[tuple["torch.nn.Module", str]] = []
    try:
        for module in model.modules():
            for child_name, child in module.named_children():
                if not child_name.startswith(("w13_", "w2_")):
                    continue
                if not child_name.endswith("_quantizer"):
                    continue
                for buf_name, buf in child.named_buffers(recurse=False):
                    if not buf_name.endswith("_amax"):
                        continue
                    alias = f"{child_name}.{buf_name}"
                    if hasattr(module, alias):
                        continue
                    setattr(module, alias, buf)
                    aliased.append((module, alias))
        yield
    finally:
        for module, alias in reversed(aliased):
            delattr(module, alias)


def install_output_loop_yield(llm: Any, *, reader_budget_s: float) -> None:
    """Make ``llm``'s output loops yield to other tasks on the event loop.

    AsyncLLM runs two loops on the generation actor's event loop: the socket
    reader (``AsyncMPClient``) that receives EngineCore outputs, and
    ``output_handler`` (``AsyncLLM``) that does the per-token work. Under a
    generation backlog each finds its next message already waiting, and awaiting
    a done future does not yield, so either can hold the loop for minutes and
    starve refit and other Ray calls to the actor.

    ``output_handler`` now yields once per engine step, and the reader once it
    has run for ``reader_budget_s`` without waiting. Yielding the reader on every
    message instead starves it against ``output_handler`` and moves the backlog
    into the socket. This bounds how long control calls wait behind generation;
    it does not make the per-token work cheaper.

    Args:
        llm: The ``vllm.v1.engine.async_llm.AsyncLLM`` whose output loops to patch.
        reader_budget_s: How long the socket reader may run without yielding.

    Raises:
        ValueError: If ``reader_budget_s`` is not positive.
        RuntimeError: If the installed vLLM does not have the internals this patches.
    """
    if reader_budget_s <= 0:
        raise ValueError(f"reader_budget_s must be positive, got {reader_budget_s}")
    try:
        from vllm.v1.engine.core_client import AsyncMPClient

        original_get = AsyncMPClient.get_output_async
        socket = llm.engine_core.resources.output_socket
        original_recv = socket.recv_multipart
    except (ImportError, AttributeError) as e:
        raise RuntimeError(
            "output-loop yielding is enabled (vllm_cfg.output_loop_yield_budget_ms) but "
            "the installed vLLM does not have the AsyncMPClient output-loop internals it "
            "patches; disable it or update install_output_loop_yield in "
            "nemo_rl/models/generation/vllm/patches.py for this vLLM version"
        ) from e

    # output_handler: yield once per engine step. Patched on the class once per process.
    if not getattr(AsyncMPClient, "_nrl_output_loop_yield", False):

        async def get_output_async(self):
            outputs = await original_get(self)
            await asyncio.sleep(0)
            return outputs

        AsyncMPClient.get_output_async = get_output_async
        AsyncMPClient._nrl_output_loop_yield = True

    # Reader: yield after reader_budget_s of work; patch this socket instance only.
    state = {"since": time.monotonic()}

    async def recv_multipart(*args, **kwargs):
        # A done future means a message was waiting; awaiting it does not yield.
        future = original_recv(*args, **kwargs)
        if not future.done():
            # This receive waits, so the loop gets its turn; restart the budget.
            frames = await future
            state["since"] = time.monotonic()
            return frames
        frames = await future
        if time.monotonic() - state["since"] >= reader_budget_s:
            await asyncio.sleep(0)
            state["since"] = time.monotonic()
        return frames

    socket.recv_multipart = recv_multipart


def ensure_vllm_source_compat() -> None:
    """Apply interpreter-independent vLLM source-compat patches.

    Safe to call from any process that imports vLLM directly (e.g. the
    tools/model_diagnostics scripts, which construct ``vllm.LLM`` without
    going through a NeMo-RL generation worker). Must be called BEFORE the
    first ``import vllm`` submodule that pulls in the patched model files.
    Worker processes get this via ``_apply_vllm_patches`` at init.
    """
    from vllm.logger import init_logger

    patch_logger = init_logger("vllm_patch")
    _patch_vllm_radio_layerscale_loader(patch_logger)
    _patch_vllm_radio_final_layernorm(patch_logger)
    _patch_vllm_nano_vl_projector_loader(patch_logger)
    _patch_vllm_glm_decoder_sequence_parallel_moe(patch_logger)
    _patch_vllm_glm_loop_routed_experts_visits(patch_logger)


def _apply_vllm_patches(
    *,
    extra_env_vars: list[str] | None = None,
) -> None:
    # Keep the generation environment's dependencies out of worker module imports.
    from transformers import CONFIG_MAPPING, AutoConfig
    from vllm.logger import init_logger
    from vllm.transformers_utils import configs

    patch_logger = init_logger("vllm_patch")

    _forward_env_vars_to_ray_workers(extra_env_vars)
    _patch_vllm_llama_eagle3_own_lm_head(patch_logger)
    _patch_vllm_ray_executor_v2_tcpstore_port(patch_logger)
    _patch_vllm_shm_broadcast_bind_retry(patch_logger)
    _patch_vllm_generation_config_stop_set(patch_logger)
    _patch_vllm_radio_layerscale_loader(patch_logger)
    _patch_vllm_radio_final_layernorm(patch_logger)
    _patch_vllm_nano_vl_projector_loader(patch_logger)
    _patch_vllm_glm_decoder_sequence_parallel_moe(patch_logger)
    _patch_vllm_glm_loop_routed_experts_visits(patch_logger)

    # ModelFlag reads configs before vLLM registers them. Remove these patches
    # when the vLLM environment uses Transformers >= 5.21.0.
    # Muse Spark: huggingface/transformers#49644 (5.20.0)
    # Flint: huggingface/transformers#49824 (5.21.0)
    # External Gym pools can use older vLLM images that lack these config classes.
    if "flint" not in CONFIG_MAPPING and hasattr(configs, "FlintConfig"):
        AutoConfig.register("flint", configs.FlintConfig)
    if "muse_spark" not in CONFIG_MAPPING and hasattr(configs, "MuseSparkConfig"):
        AutoConfig.register("muse_spark", configs.MuseSparkConfig)
    # vLLM does not register its GLM-5.4 config classes with Transformers.
    for model_type, cls_name in (
        ("glm_loop", "GlmLoopConfig"),
        ("glm_loop_text", "GlmLoopTextConfig"),
        ("glm_loop_vision", "GlmLoopVisionConfig"),
    ):
        if model_type not in CONFIG_MAPPING and hasattr(configs, cls_name):
            AutoConfig.register(model_type, getattr(configs, cls_name))
