# Review weekly GPU-hour budgets

When a PR changes a suite manifest or a script's allocation, check each affected entry in `SUITE_BUDGETS` in `tests/unit/test_recipes_and_test_suites.py`. The six scheduled suites have separate weekly limits.

| Suite | H100 manifest | GB200 manifest | Runs per week |
| --- | --- | --- | ---: |
| Nightly | `nightly.txt` | `nightly_gb200.txt` | 7 |
| Release | `release.txt` | `release_gb200.txt` | 1 |
| Performance | `performance.txt` | `performance_gb200.txt` | 1 |

Exclude `nightly_mcore*`, `nightly_mlm*` and `nightly_gym*` from scheduled totals. Dependency updates trigger these suites, so report their costs per run.

1. Compare the base and head costs for the full affected manifest. `test_suite_weekly_gpu_hours_within_budget` runs `DRYRUN=1 ./tools/launch` with all listed scripts and multiplies the reported total by `runs_per_week`.
2. Check the delta against each changed script's CONFIG block. The launcher uses integer division per script for `NUM_RUNS * (NUM_NODES + NUM_EXTERNAL_SERVICE_NODES) * GPUS_PER_NODE * NUM_MINUTES / 60`. It resets `GPUS_PER_NODE` before each script and defaults to 8 when omitted, even after a 4-GPU script.
3. If weekly usage fits, keep the current ceiling. If it exceeds the limit, reduce the allocation or update only that suite and SKU's `max_gpu_hours_per_week` to `ceil((per_week + suggested_room) / 100) * 100`. Read `suggested_room` from the same budget entry.
