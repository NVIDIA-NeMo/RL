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

import os
from types import SimpleNamespace

import pytest

from nemo_rl.models.generation.trtllm import ucx_env
from nemo_rl.models.generation.trtllm.ucx_env import configure_kv_transfer_ucx_env
from nemo_rl.utils import nixl as nixl_utils
from nemo_rl.utils.nixl import (
    NIXL_UCX_TLS,
    routable_roce_v2_gid_index,
    ucx_tls_enables_cuda,
)

pytestmark = pytest.mark.trtllm


@pytest.fixture(autouse=True)
def _no_host_rails(monkeypatch):
    # Keep the host's real sysfs out of every test; RoCE tests fake their own.
    monkeypatch.setattr(ucx_env, "rdma_rails", lambda: [])
    for backend in ("NIXL", "UCX", "MOONCAKE", "MPI"):
        monkeypatch.delenv(f"TRTLLM_USE_{backend}_KVCACHE", raising=False)
    # setenv-then-delenv makes monkeypatch restore these after the test, even
    # when the code under test sets them on an env that did not have them.
    for var in ("UCX_TLS", "UCX_IB_GID_INDEX", "UCX_NET_DEVICES"):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)


@pytest.mark.parametrize(
    ("tls", "enables"),
    [
        ("tcp", False),
        ("rc,self,sm", False),
        ("cuda_ipc,rc", False),
        ("^cuda_copy", False),
        ("^cuda", False),
        ("tcp,cuda_copy,cuda_ipc", True),
        ("rc,cuda_copy,cuda_ipc,self,sm", True),
        ("cuda", True),
        ("all", True),
        ("^ib,gdr_copy", True),
        ("^tcp", True),
    ],
)
def test_ucx_tls_enables_cuda_matches_nixl(tls, enables):
    assert ucx_tls_enables_cuda(tls) is enables


@pytest.mark.parametrize(
    "transceiver_cfg",
    [
        {"backend": "NIXL"},
        {"backend": "nixl", "kv_transfer_timeout_ms": 1},
        {"backend": "DEFAULT"},
        SimpleNamespace(backend="DEFAULT"),
    ],
)
def test_a_tcp_only_ucx_tls_is_replaced_for_nixl(monkeypatch, transceiver_cfg):
    # The OCI GB200 enroot env injects exactly this into every container.
    monkeypatch.setenv("UCX_TLS", "tcp")

    configure_kv_transfer_ucx_env(transceiver_cfg)

    assert os.environ["UCX_TLS"] == NIXL_UCX_TLS


@pytest.mark.parametrize("backend", ["DEFAULT", "NIXL"])
def test_nixl_takes_priority_over_legacy_ucx(monkeypatch, backend):
    monkeypatch.setenv("TRTLLM_USE_UCX_KVCACHE", "1")
    if backend == "DEFAULT":
        monkeypatch.setenv("TRTLLM_USE_NIXL_KVCACHE", "1")
    monkeypatch.setenv("UCX_TLS", "tcp")

    configure_kv_transfer_ucx_env({"backend": backend})

    assert os.environ["UCX_TLS"] == NIXL_UCX_TLS


@pytest.mark.parametrize("tls", ["tcp,cuda_copy", "^ib,gdr_copy", "all"])
def test_a_ucx_tls_nixl_accepts_is_kept(monkeypatch, tls):
    monkeypatch.setenv("UCX_TLS", tls)

    configure_kv_transfer_ucx_env({"backend": "NIXL"})

    assert os.environ["UCX_TLS"] == tls


def test_an_unset_ucx_tls_stays_unset(monkeypatch):
    monkeypatch.delenv("UCX_TLS", raising=False)

    configure_kv_transfer_ucx_env({"backend": "NIXL"})

    assert "UCX_TLS" not in os.environ


@pytest.mark.parametrize("backend", ["UCX", "MPI", "MOONCAKE"])
def test_non_nixl_backends_leave_ucx_tls_alone(monkeypatch, backend):
    monkeypatch.setenv("UCX_TLS", "tcp")

    configure_kv_transfer_ucx_env({"backend": backend})

    assert os.environ["UCX_TLS"] == "tcp"


@pytest.mark.parametrize(
    "transceiver_cfg", [None, {}, {"backend": None}, SimpleNamespace(backend=None)]
)
def test_no_transceiver_leaves_ucx_tls_alone(monkeypatch, transceiver_cfg):
    # TRT-LLM builds no KV cache transceiver when the backend is unset.
    monkeypatch.setenv("UCX_TLS", "tcp")

    configure_kv_transfer_ucx_env(transceiver_cfg)

    assert os.environ["UCX_TLS"] == "tcp"


def _write_gid_table(sysfs, device, entries):
    port = sysfs / device / "ports" / "1"
    (port / "gids").mkdir(parents=True)
    (port / "gid_attrs" / "types").mkdir(parents=True)
    for i, (gid_type, gid) in enumerate(entries):
        (port / "gid_attrs" / "types" / str(i)).write_text(gid_type + "\n")
        (port / "gids" / str(i)).write_text(gid + "\n")


# The GID table of an OCI GB200 RoCE rail: link-local v1/v2, then routable v1/v2.
_OCI_RAIL_GIDS = [
    ("IB/RoCE v1", "fe80:0000:0000:0000:a288:c2ff:fe59:d4aa"),
    ("RoCE v2", "fe80:0000:0000:0000:a288:c2ff:fe59:d4aa"),
    ("IB/RoCE v1", "fdcd:8000:0000:59d4:0000:0000:0000:0011"),
    ("RoCE v2", "fdcd:8000:0000:59d4:0000:0000:0000:0011"),
]


def test_the_routable_roce_v2_gid_is_found(monkeypatch, tmp_path):
    monkeypatch.setattr(nixl_utils, "_SYSFS_IB", tmp_path)
    _write_gid_table(tmp_path, "mlx5_0", _OCI_RAIL_GIDS)

    assert routable_roce_v2_gid_index("mlx5_0") == 3


def test_a_rail_with_only_link_local_gids_has_no_index(monkeypatch, tmp_path):
    monkeypatch.setattr(nixl_utils, "_SYSFS_IB", tmp_path)
    _write_gid_table(
        tmp_path, "mlx5_0", _OCI_RAIL_GIDS[:2] + [("", "0000:" * 7 + "0000")]
    )

    assert routable_roce_v2_gid_index("mlx5_0") is None


def test_an_unreadable_gid_slot_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(nixl_utils, "_SYSFS_IB", tmp_path)
    _write_gid_table(tmp_path, "mlx5_0", _OCI_RAIL_GIDS)
    # The kernel fails the type read of an empty GID slot; a directory fails it the same way.
    types_dir = tmp_path / "mlx5_0" / "ports" / "1" / "gid_attrs" / "types"
    (types_dir / "3").unlink()
    (types_dir / "3").mkdir()

    assert routable_roce_v2_gid_index("mlx5_0") is None


def _fake_roce_host(monkeypatch, tmp_path, rails, tables):
    for rail, table in zip(rails, tables):
        _write_gid_table(tmp_path, rail, table)
    monkeypatch.setattr(nixl_utils, "_SYSFS_IB", tmp_path)
    monkeypatch.setattr(ucx_env, "rdma_rails", lambda: rails)
    monkeypatch.setattr(
        ucx_env, "rail_link_layers", lambda: dict.fromkeys(rails, "Ethernet")
    )
    monkeypatch.delenv("UCX_IB_GID_INDEX", raising=False)
    monkeypatch.setenv("UCX_NET_DEVICES", "eth0")


@pytest.mark.parametrize("tls", [None, "tcp", "all", "rc,cuda_copy", "^tcp"])
def test_roce_rails_get_their_routable_gid_and_device_list(monkeypatch, tmp_path, tls):
    _fake_roce_host(monkeypatch, tmp_path, ["mlx5_0", "mlx5_1"], [_OCI_RAIL_GIDS] * 2)
    if tls is not None:
        monkeypatch.setenv("UCX_TLS", tls)

    configure_kv_transfer_ucx_env({"backend": "NIXL"})

    assert os.environ["UCX_IB_GID_INDEX"] == "3"
    assert os.environ["UCX_NET_DEVICES"] == "mlx5_0:1,mlx5_1:1"


@pytest.mark.parametrize(
    "tls", ["tcp,cuda_copy", r"\tcp,cuda", "^ib,gdr_copy", "rc,tcp,cuda_copy"]
)
def test_roce_keeps_tcp_devices_but_sets_the_gid_when_tcp_is_allowed(
    monkeypatch, tmp_path, tls
):
    _fake_roce_host(monkeypatch, tmp_path, ["mlx5_0"], [_OCI_RAIL_GIDS])
    monkeypatch.setenv("UCX_TLS", tls)

    configure_kv_transfer_ucx_env({"backend": "NIXL"})

    assert os.environ["UCX_TLS"] == tls
    assert os.environ["UCX_NET_DEVICES"] == "eth0"
    # rc listed beside tcp still needs the routable GID to cross nodes.
    assert os.environ["UCX_IB_GID_INDEX"] == "3"


@pytest.mark.parametrize("backend", ["UCX", "MOONCAKE", "MPI"])
def test_default_respects_legacy_backend_selection(monkeypatch, tmp_path, backend):
    _fake_roce_host(monkeypatch, tmp_path, ["mlx5_0"], [_OCI_RAIL_GIDS])
    monkeypatch.setenv(f"TRTLLM_USE_{backend}_KVCACHE", "1")
    monkeypatch.setenv("UCX_TLS", "tcp")

    configure_kv_transfer_ucx_env({"backend": "DEFAULT", "transceiver_runtime": "CPP"})

    assert os.environ["UCX_TLS"] == "tcp"
    assert os.environ["UCX_NET_DEVICES"] == "eth0"
    assert "UCX_IB_GID_INDEX" not in os.environ


@pytest.mark.parametrize(
    "tables",
    [
        # One rail has a routable GID, the other has none.
        [_OCI_RAIL_GIDS, _OCI_RAIL_GIDS[:2]],
        # Each rail has a routable GID, but at different indices.
        [_OCI_RAIL_GIDS, _OCI_RAIL_GIDS[:2] + [("RoCE v2", _OCI_RAIL_GIDS[3][1])]],
        # No rail has a routable GID.
        [_OCI_RAIL_GIDS[:2], _OCI_RAIL_GIDS[:2]],
        # Both rails have index 5, but only the first also has index 3.
        [_OCI_RAIL_GIDS + _OCI_RAIL_GIDS[2:], _OCI_RAIL_GIDS[:2] + _OCI_RAIL_GIDS],
    ],
    ids=["one-unroutable", "different-indices", "no-routable-gid", "later-match"],
)
def test_rails_without_matching_first_routable_indices_are_left_alone(
    monkeypatch, tmp_path, tables, caplog
):
    _fake_roce_host(monkeypatch, tmp_path, ["mlx5_0", "mlx5_1"], tables)

    configure_kv_transfer_ucx_env({"backend": "NIXL"})

    assert "UCX_IB_GID_INDEX" not in os.environ
    assert os.environ["UCX_NET_DEVICES"] == "eth0"
    assert "first routable RoCE v2 GID" in caplog.text


def test_a_user_gid_index_is_kept(monkeypatch, tmp_path):
    _fake_roce_host(monkeypatch, tmp_path, ["mlx5_0"], [_OCI_RAIL_GIDS])
    monkeypatch.setenv("UCX_IB_GID_INDEX", "2")

    configure_kv_transfer_ucx_env({"backend": "NIXL"})

    assert os.environ["UCX_IB_GID_INDEX"] == "2"
    assert os.environ["UCX_NET_DEVICES"] == "eth0"


def test_infiniband_rails_are_left_alone(monkeypatch, tmp_path):
    _fake_roce_host(monkeypatch, tmp_path, ["mlx5_0"], [_OCI_RAIL_GIDS])
    monkeypatch.setattr(ucx_env, "rail_link_layers", lambda: {"mlx5_0": "InfiniBand"})

    configure_kv_transfer_ucx_env({"backend": "NIXL"})

    assert "UCX_IB_GID_INDEX" not in os.environ
