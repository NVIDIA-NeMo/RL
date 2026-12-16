# l1-functional-max-2-gpus

> An L1 functional test uses at most 2 GPUs; CI needs one test that reaches the feature; extend an existing run before adding one

An L1 functional test (`tests/functional/*.sh`, and `research/*/tests/functional/*.sh`, which `L1_Functional_Tests_Other_1.sh` runs by glob) uses at most 2 GPUs and a small model. Anything bigger is not a functional test.

- CI needs only one test that exercises the feature. Shrink one script to 2 GPUs and take the other big scripts out of CI; do not ask for a nightly just to keep extra coverage.
- Do not gate the feature's only test behind an env var: that leaves the feature untested in CI.
- When an existing L1 run already goes through the changed path, ask to add the new mode's override (e.g. `++...http_api_server_count=2`) to that run, not a second `run_test` line. Each L1 run takes minutes.
- When a PR brings an existing feature to a second backend, find the native functional tests of that feature and check which of them actually run at CI's GPU count (a script that skips itself below 3 GPUs proves nothing on 2-GPU runners). Ask for the backend's override on the one that runs before proposing a new test.
- When a finding is a bug CI cannot see (it only runs in an opt-in test), also propose the cheapest CI test that would have caught it (often a CPU signature or contract test), and check that it fails before the fix and passes after.

**Why:** On #4403 the review first asked to gate a 7B, 8-GPU GRPO smoke test behind an env var. That would have left the feature with no L1 test. The right ask was a 2-GPU version in L1. On #5267 the fix was to extend the existing prefix-recovery run with 2 HTTP servers instead of adding a line.
**How to apply:** for any functional script that asks for more than 2 GPUs, check whether its config can run on 2 (often the base config is already a 1B recipe with a bigger model swapped in). Ask for that as the L1 test, and take the other big scripts out of the CI glob.
**Seen:** #4403 C1/C2, #5267 C2, #5349
