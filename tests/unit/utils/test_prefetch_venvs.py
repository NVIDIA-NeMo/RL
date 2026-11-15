# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import re
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

import nemo_rl.utils.prefetch_venvs as prefetch_venvs_module

# When NRL_CONTAINER is set, create_frozen_environment_symlinks also calls
# create_local_venv for each actor, effectively doubling the call count
CALL_MULTIPLIER = 2 if os.environ.get("NRL_CONTAINER") else 1


@pytest.fixture
def mock_registry():
    """Create a mock registry with various actor types."""
    return {
        "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker": "uv run --group vllm",
        "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker": "uv run --group vllm",
        "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker": "uv run --group mcore",
        "nemo_rl.environments.math_environment.MathEnvironment": "python",
        "nemo_rl.environments.code_environment.CodeEnvironment": "python",
    }


@pytest.fixture
def prefetch_venvs_func(mock_registry):
    """Patch the registry directly in the prefetch_venvs module."""
    with patch.object(
        prefetch_venvs_module, "ACTOR_ENVIRONMENT_REGISTRY", mock_registry
    ):
        yield prefetch_venvs_module.prefetch_venvs


class TestPrefetchVenvs:
    """Tests for the prefetch_venvs function."""

    def test_prefetch_venvs_no_filters(self, prefetch_venvs_func):
        """Test that all uv-based venvs are prefetched when no filters are provided."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            prefetch_venvs_func(filters=None)

            assert mock_create_venv.call_count == 3 * CALL_MULTIPLIER

            # Verify the actors that were called
            call_args = [call[0] for call in mock_create_venv.call_args_list]
            actor_fqns = [args[1] for args in call_args]

            assert (
                "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker"
                in actor_fqns
            )
            assert (
                "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker"
                in actor_fqns
            )
            assert (
                "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
                in actor_fqns
            )

    def test_prefetch_venvs_single_filter(self, prefetch_venvs_func):
        """Test filtering with a single filter string."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            prefetch_venvs_func(filters=["vllm"])

            # Should only create venvs for actors containing "vllm" (1 actor)
            assert mock_create_venv.call_count == 1 * CALL_MULTIPLIER

            call_args = mock_create_venv.call_args[0]
            assert (
                call_args[1]
                == "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker"
            )

    def test_prefetch_venvs_multiple_filters(self, prefetch_venvs_func):
        """Test filtering with multiple filter strings (OR logic)."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            prefetch_venvs_func(filters=["vllm", "megatron"])

            # Should create venvs for actors containing "vllm" OR "megatron" (2 actors)
            assert mock_create_venv.call_count == 2 * CALL_MULTIPLIER

            call_args = [call[0] for call in mock_create_venv.call_args_list]
            actor_fqns = [args[1] for args in call_args]

            assert (
                "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker"
                in actor_fqns
            )
            assert (
                "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
                in actor_fqns
            )

    def test_prefetch_venvs_filter_no_match(self, prefetch_venvs_func):
        """Test that no venvs are created when filter matches nothing."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            prefetch_venvs_func(filters=["nonexistent"])

            # Should not create any venvs
            assert mock_create_venv.call_count == 0

    def test_prefetch_venvs_skips_system_python(self, prefetch_venvs_func):
        """Test that system python actors are skipped even if they match filters."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            # Filter for "environment" which matches system python actors
            prefetch_venvs_func(filters=["environment"])

            # Should not create any venvs since matching actors use system python
            assert mock_create_venv.call_count == 0

    def test_prefetch_venvs_partial_match(self, prefetch_venvs_func):
        """Test that filter matches partial strings within FQN."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            # "policy" should match both automodel_policy_worker and megatron_policy_worker
            prefetch_venvs_func(filters=["policy"])

            assert mock_create_venv.call_count == 2 * CALL_MULTIPLIER

            call_args = [call[0] for call in mock_create_venv.call_args_list]
            actor_fqns = [args[1] for args in call_args]

            assert (
                "nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker"
                in actor_fqns
            )
            assert (
                "nemo_rl.models.policy.workers.megatron_policy_worker.MegatronPolicyWorker"
                in actor_fqns
            )

    def test_prefetch_venvs_empty_filter_list(self, prefetch_venvs_func):
        """Test that empty filter list is treated as no filtering (falsy)."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            # Empty list should be falsy and prefetch all
            prefetch_venvs_func(filters=[])

            # Should create venvs for all uv-based actors (3 total)
            assert mock_create_venv.call_count == 3 * CALL_MULTIPLIER

    def test_prefetch_venvs_continues_on_error(self, prefetch_venvs_func):
        """Test that prefetching continues even if one venv creation fails."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            # Provide enough return values for both prefetch and frozen env symlinks
            mock_create_venv.side_effect = [
                Exception("Test error"),
                "/path/to/venv/bin/python",
                "/path/to/venv/bin/python",
            ] * CALL_MULTIPLIER

            # Should not raise, should continue with other venvs
            prefetch_venvs_func(filters=None)

            # All 3 uv-based actors should have been attempted
            assert mock_create_venv.call_count == 3 * CALL_MULTIPLIER

    def test_prefetch_venvs_case_sensitive_filter(self, prefetch_venvs_func):
        """Test that filters are case-sensitive."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            # "VLLM" (uppercase) should not match "vllm" (lowercase)
            prefetch_venvs_func(filters=["VLLM"])

            assert mock_create_venv.call_count == 0

    def test_prefetch_venvs_summary_no_filters(self, prefetch_venvs_func, capsys):
        """Test that summary is printed with correct counts and names when no filters."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            prefetch_venvs_func(filters=None)

            captured = capsys.readouterr()
            assert "Venv prefetching complete! Summary:" in captured.out
            assert "Prefetched: 3" in captured.out
            assert "Skipped (system Python): 2" in captured.out
            # Verify prefetched env names are listed
            assert "VllmGenerationWorker" in captured.out
            assert "AutomodelPolicyWorker" in captured.out
            assert "MegatronPolicyWorker" in captured.out
            # Verify skipped env names are listed
            assert "MathEnvironment" in captured.out
            assert "CodeEnvironment" in captured.out
            # "Skipped (filtered out)" should not appear when no filters
            assert "Skipped (filtered out)" not in captured.out

    def test_prefetch_venvs_summary_with_filters(self, prefetch_venvs_func, capsys):
        """Test that summary includes filtered out names when filters are used."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            prefetch_venvs_func(filters=["vllm"])

            captured = capsys.readouterr()
            assert "Venv prefetching complete! Summary:" in captured.out
            assert "Prefetched: 1" in captured.out
            assert "Skipped (system Python): 0" in captured.out
            assert "Skipped (filtered out): 4" in captured.out
            # Verify prefetched env name is listed
            assert "VllmGenerationWorker" in captured.out
            # Verify filtered out env names are listed
            assert "AutomodelPolicyWorker" in captured.out
            assert "MegatronPolicyWorker" in captured.out

    def test_prefetch_venvs_summary_with_failures(self, prefetch_venvs_func, capsys):
        """Test that summary includes failed actor names when errors occur."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            # Provide enough return values for both prefetch and frozen env symlinks
            mock_create_venv.side_effect = [
                Exception("Test error"),
                "/path/to/venv/bin/python",
                "/path/to/venv/bin/python",
            ] * CALL_MULTIPLIER

            prefetch_venvs_func(filters=None)

            captured = capsys.readouterr()
            assert "Venv prefetching complete! Summary:" in captured.out
            assert "Prefetched: 2" in captured.out
            assert "Failed: 1" in captured.out

    def test_prefetch_venvs_returns_the_failed_actors(self, prefetch_venvs_func):
        """A failed venv is reported to the caller, not just printed.

        This runs during the image build. Before this returned anything, a venv
        that failed to build was printed in the summary and then swallowed, so
        the build went green and the actor only died the first time someone
        launched it.
        """
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.side_effect = [
                Exception("Test error"),
                "/path/to/venv/bin/python",
                "/path/to/venv/bin/python",
            ] * CALL_MULTIPLIER

            failed = prefetch_venvs_func(filters=None)

        assert failed == [
            "nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker"
        ]

    def test_prefetch_venvs_returns_empty_when_all_succeed(self, prefetch_venvs_func):
        """The success path must stay falsy, or every build would fail."""
        with patch(
            "nemo_rl.utils.prefetch_venvs.create_local_venv"
        ) as mock_create_venv:
            mock_create_venv.return_value = "/path/to/venv/bin/python"

            failed = prefetch_venvs_func(filters=None)

        assert failed == []


def test_unmatched_filters(mock_registry):
    """A filter must match some actor; one that matches only system-Python actors counts."""
    with patch.object(
        prefetch_venvs_module, "ACTOR_ENVIRONMENT_REGISTRY", mock_registry
    ):
        assert prefetch_venvs_module.unmatched_filters(
            ["vllm", "environment", "nonexistent", "typo_worker"]
        ) == ["nonexistent", "typo_worker"]
        assert prefetch_venvs_module.unmatched_filters([]) == []


def test_dockerfile_writes_the_same_wrapper():
    """The image build writes the wrappers with printf; they must match wrapper_script."""
    dockerfile = Path(__file__).parents[3] / "docker" / "Dockerfile"
    match = re.search(
        r"printf '(#!/bin/bash[^']*)' \\\n\s*\"([^\"]+)\" > \"\$wrapper\"",
        dockerfile.read_text(),
    )
    assert match, "python-<ClassName> wrapper printf not found in docker/Dockerfile"
    template, venv_arg = match.groups()
    assert venv_arg == "${NEMO_RL_VENV_DIR}/${actor}"

    venv = "/opt/ray_venvs/pkg.mod.SomeWorker"
    rendered = subprocess.run(
        ["bash", "-c", 'printf "$0" "$1"', template, venv],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert rendered == prefetch_venvs_module.wrapper_script(venv)
