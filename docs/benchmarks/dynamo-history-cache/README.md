# Dynamo history-cache evidence

The capacity setting is not a demonstrated fix for frontend overhead on current main. A normal follow-up call reads its newest parent rows in either arm. Losing a cached ancestor adds earlier turns to the same batched TQ read; it does not add another read. Pixel payloads are not fetched by this prefix-resolution path.

## Historical profiles

These are historical integration-stack profiles, not profiles of current main. Git history in that stack includes #4836's merge commit, but the adapter file at the profiled commit does not contain `_with_cached_cpu_count` or `_patch_physical_core_count`. The sampled stacks still enter `psutil.cpu_count(logical=False)` through TQ. Therefore #4836's effective runtime behavior was absent; these profiles cannot establish a history-cache bottleneck after that fix.

The original all-thread Python samples are provided as folded stacks, with absolute source paths reduced to filenames. No request contents, token arrays, staging keys, hostnames or process identifiers are included.

| Profile | Window | Thread-stack samples | Sampling errors | Observations |
|---|---|---:|---:|---|
| [Historical 256](historical-256.folded) | 30 s, 49 Hz, nonblocking | 1497 | 161 | 504 samples included prefix resolution; 490 included suffix fetching; 253 included nested-tensor selection |
| [Historical 4096, 16 render workers](historical-4096-workers16.folded) | 30 s, 49 Hz, nonblocking | 1451 | 40 | 116 samples included physical CPU topology queries; 254 included request JSON cleanup; 89 included prefix resolution |

Inclusive categories overlap. These are proportions of sampled Python thread stacks, including waiting threads, not elapsed-time attribution, cache-miss rates or evidence of a standalone capacity speedup. The two windows are not a matched A/B.

## Historical SWE runs

| Frontend history capacity | Completed updates | Summed step wall time (s) | Valid tokens | Valid tokens/s | Masked rows / 1536 |
|---|---:|---:|---:|---:|---:|
| 256 | 3 | 7913.18 | 41654563 | 5263.95 | 266 |
| 4096 | 3 | 6664.49 | 51349068 | 7704.88 | 121 |

This historical comparison predates an effective CPU-count cache in the integration. The runs were not concurrent or repeated, had different asynchronous selections and masks, and the 4096 run added diagnostic instrumentation. They are not a controlled experiment on current main, and their throughput difference cannot be attributed to history capacity. The initial 256 run did not record actual hit/miss counters.

The historical 4096 run recorded 164893 lookups: 3218 without a cached ancestor, 161675 with an ancestor, zero full hits, 1.11256 requested TQ rows per lookup, and 50.04889 chain rows per lookup on average. Those measurements show fewer rows fetched with reuse; they do not show fewer reads or prove a throughput gain.

## Current-main validation

A new matched 256/4096 SWE comparison is being prepared against main `3164bea9a95cb1f207413e3664273ae22f086219` plus this PR's counters. It must verify #4836 in the actual frontend process, hold frontend/render-worker counts and workload fixed, and report hits/misses, successful TQ read count, fetched rows, earlier-history rows fetched, evictions, prefix-read/resolution time, frontend CPU and rollout wait. Until that run completes, no current-main capacity speedup is claimed.

The cache's `hits` count includes a partial cached ancestor; `full_hits` means no source read was needed. `misses` means a nonempty lookup found no cached ancestor. `history_rows_fetched` counts successful fetched rows before the newest key; in a normal follow-up these represent earlier-turn rows re-read. Read counts and time include successful source calls only, while hit/miss counts include lookup attempts. `_CaptureSource` logs cumulative snapshots at most once every 30 seconds when requests are served.
