"""Record real captured terminal tokens and verify completed PPO training dumps."""

import argparse
import json
import os
from pathlib import Path
from typing import Any

from examples import run_grpo_single_controller
from nemo_rl.data_plane.tq_token_sink import TQTokenSource
from nemo_rl.experience.rollout_manager import RolloutCompletionCallback
from tests.functional._single_controller_hook_utils import append_event, find_group


class TerminalProbe:
    def __init__(self, manager: Any, source: TQTokenSource, events: Path) -> None:
        self._run = manager._impl.run_rollout
        self._ledger = manager.recovery_ledger
        self._source = source
        self._events = events

    async def run_rollout(
        self,
        input_sample: Any,
        *,
        rollout_ids: list[str] | None = None,
        on_completion: RolloutCompletionCallback | None = None,
        **kwargs: Any,
    ) -> Any:
        assert rollout_ids and on_completion is not None
        group = find_group(self._ledger, rollout_ids, hook="Forest terminal nightly")

        async def record(index: int, completion: Any) -> None:
            extras = completion.env_extras
            receipt = extras["ng_receipt"]
            assert receipt["terminal_selection"] == "heuristic"
            assert not receipt["capture_poisoned"]
            by_response = {entry["response_id"]: entry for entry in receipt["manifest"]}
            assert len(by_response) == 3
            discarded, first, scored = [
                by_response[extras[field]]
                for field in (
                    "probe_discarded_response_id",
                    "probe_first_response_id",
                    "probe_scored_response_id",
                )
            ]
            assert discarded["parent_call_id"] is None
            assert first["parent_call_id"] is None
            assert scored["parent_call_id"] == first["model_call_id"]
            assert receipt["terminal_model_call_id"] == scored["model_call_id"]
            snapshots = self._source.fetch(
                [first["staging_key"], scored["staging_key"]]
            )
            tokens = snapshots[0].token_ids_delta + snapshots[1].token_ids_delta
            positions = [
                snapshots[1].prev_len + offset
                for offset, active in enumerate(snapshots[1].token_mask_delta)
                if active
            ]
            assert positions and len(tokens) == scored["cum_len"]
            append_event(
                self._events,
                "terminal",
                logical_rollout_id=f"{group.group_id}_g{index}",
                tokens=tokens,
                scored_positions=positions,
            )
            await on_completion(index, completion)

        return await self._run(
            input_sample,
            rollout_ids=rollout_ids,
            on_completion=record,
            **kwargs,
        )


_original_setup = run_grpo_single_controller.setup_single_controller


def setup_with_probe(*args: Any, **kwargs: Any) -> Any:
    actor_args, timings = _original_setup(*args, **kwargs)
    config = args[0] if args else kwargs["master_config"]
    probe = TerminalProbe(
        actor_args.rollout_manager,
        TQTokenSource(
            actor_args.dp_client,
            staging_partition=config.token_capture.staging_partition,
        ),
        Path(os.environ["FOREST_TERMINAL_EVENTS"]),
    )
    actor_args.rollout_manager._impl.run_rollout = probe.run_rollout
    return actor_args, timings


def verify(events: Path, log_dir: Path, expected_steps: list[int]) -> None:
    evidence = {}
    for line in events.read_text().splitlines():
        event = json.loads(line)
        owner = event["logical_rollout_id"]
        assert owner not in evidence, f"Duplicate completion for {owner}"
        evidence[owner] = event
    steps: dict[int, set[str]] = {}
    signal_steps: set[int] = set()
    for path in sorted(log_dir.glob("exp_*/train_data_step*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["sample_loss_mask"][0] == 0:
                continue
            owner = row["metadata"][0]["logical_rollout_id"]
            event = evidence[owner]
            step = row["step"]
            owners = steps.setdefault(step, set())
            assert owner not in owners, f"Cap retained multiple rows for {owner}"
            owners.add(owner)
            assert row["token_ids"][0] == event["tokens"]
            positions = event["scored_positions"]
            assert all(
                row["token_loss_mask"][0][position] > 0 for position in positions
            )
            if any(abs(row["advantages"][0][position]) > 0 for position in positions):
                signal_steps.add(step)
    assert sorted(steps) == expected_steps, (sorted(steps), expected_steps)
    assert all(len(owners) == 8 for owners in steps.values()), steps
    assert all(step in signal_steps for step in expected_steps if step > 1)
    print(f"Forest terminal/cap evidence verified for steps {expected_steps}")


if __name__ == "__main__":
    if os.environ.get("FOREST_TERMINAL_VERIFY") == "1":
        parser = argparse.ArgumentParser()
        parser.add_argument("--events", type=Path, required=True)
        parser.add_argument("--log-dir", type=Path, required=True)
        parser.add_argument("--steps", type=int, nargs="+", required=True)
        arguments = parser.parse_args()
        verify(arguments.events, arguments.log_dir, arguments.steps)
    else:
        run_grpo_single_controller.setup_single_controller = setup_with_probe
        run_grpo_single_controller.main()
