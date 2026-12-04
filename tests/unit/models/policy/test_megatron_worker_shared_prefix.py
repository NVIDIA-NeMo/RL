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
"""Tests of the Megatron worker's call of the ``share_prefixes`` model check."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

# Probe the concrete module: test_modelopt_worker_utils.py leaves stub
# ``megatron.bridge`` packages in sys.modules that a package probe accepts.
pytest.importorskip("megatron.bridge.training.utils.packed_seq_utils")

import nemo_rl.models.policy.workers.megatron_policy_worker as worker_module  # noqa: E402

pytestmark = pytest.mark.mcore


def _run_setup_call(
    worker: SimpleNamespace, *, mtp_num_layers: int | None = None
) -> MagicMock:
    """Run the statement of the worker's constructor that checks the model.

    The constructor needs GPUs and a model, so the statement runs on its own, with
    ``worker`` as ``self`` and ``mtp_num_layers`` as the constructor's local of that
    name. The check it calls is replaced and returned.
    """
    tree = ast.parse(Path(worker_module.__file__).read_text())
    constructor = next(
        node
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == "MegatronPolicyWorkerImpl"
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    (statement,) = [
        node
        for node in ast.walk(constructor)
        if isinstance(node, ast.If) and "share_prefixes" in ast.unparse(node.test)
    ]
    code = compile(
        ast.Module(body=[statement], type_ignores=[]), worker_module.__file__, "exec"
    )
    with patch.object(worker_module, "validate_shared_prefix_model") as check:
        names = {
            **vars(worker_module),
            "self": worker,
            "mtp_num_layers": mtp_num_layers,
        }
        exec(code, names)
    return check


@pytest.mark.parametrize(
    ("is_hybrid", "mtp_num_layers", "slices_inputs"),
    [(True, 1, False), (False, None, True)],
    ids=["hybrid model with MTP", "another model that slices its own inputs"],
)
def test_setup_checks_the_built_model_when_the_config_shares_prefixes(
    is_hybrid: bool, mtp_num_layers: int | None, slices_inputs: bool
) -> None:
    hybrid_provider = MagicMock(spec=worker_module.HybridModelProvider)
    provider = hybrid_provider if is_hybrid else object()
    worker = SimpleNamespace(
        cfg={"sequence_packing": {"enabled": True, "share_prefixes": True}},
        megatron_cfg=SimpleNamespace(model=provider),
        model_slices_context_parallel_inputs=slices_inputs,
    )

    check = _run_setup_call(worker, mtp_num_layers=mtp_num_layers)

    check.assert_called_once_with(
        worker.cfg,
        model_mtp_num_layers=mtp_num_layers,
        model_slices_inputs=slices_inputs,
        model_is_hybrid=is_hybrid,
    )


@pytest.mark.parametrize(
    "sequence_packing",
    [{"enabled": True}, {"enabled": True, "share_prefixes": False}],
    ids=["key absent", "key false"],
)
def test_setup_skips_the_model_check_without_the_option(
    sequence_packing: dict[str, Any],
) -> None:
    worker = SimpleNamespace(cfg={"sequence_packing": sequence_packing})

    _run_setup_call(worker).assert_not_called()
