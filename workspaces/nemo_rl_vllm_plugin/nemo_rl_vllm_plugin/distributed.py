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

"""Keep vLLM's message-queue sockets in NeMo RL's reserved port band (always applied)."""

from nemo_rl_vllm_plugin.patching import on_import, rewrite
from nemo_rl_vllm_plugin.versions import Change

SHM_BROADCAST = "vllm.distributed.device_communicators.shm_broadcast"

MESSAGE_QUEUE_BIND_EDITS = (
    (
        (
            '            self.remote_socket.bind(f"tcp://{connect_ip}:0")\n'
            "            last_endpoint = self.remote_socket.getsockopt(zmq.LAST_ENDPOINT)\n"
            '            remote_subscribe_port = last_endpoint.decode().rsplit(":", 1)[1]\n'
        ),
        (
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
        ),
    ),
)


def bind_message_queue_in_port_band() -> None:
    """Bind ``MessageQueue``'s remote socket in the ``VLLM_PORT`` band, with retries.

    vLLM binds port zero, which ignores ``VLLM_PORT`` and takes kernel-ephemeral ports
    that other services need (#2380, #3103). Picking a port from the band and then
    binding it races: every ``RayWorkerProc`` on a non-driver node builds its response
    queue at the same instant (``init_device()``'s collective releases them together),
    all probe the same free port, and all but one die with ``EADDRINUSE``.
    So retry the bind, advancing past a port a peer took; a port a peer holds is
    visible to the next probe, so the search ends. This covers every ``MessageQueue``
    with a remote reader, including the executor's ``rpc_broadcast_mq``.
    Remove once vLLM binds in the ``VLLM_PORT`` band itself; the fix is drafted in
    https://github.com/terrykong/vllm/pull/4.
    """
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    rewrite(MessageQueue, "__init__", MESSAGE_QUEUE_BIND_EDITS)


CHANGES = (
    Change(
        "bind MessageQueue in the VLLM_PORT band",
        by_vllm={
            ">=0.33,<0.34": on_import(SHM_BROADCAST, bind_message_queue_in_port_band),
            ">=0.35,<0.36": on_import(SHM_BROADCAST, bind_message_queue_in_port_band),
        },
    ),
)
