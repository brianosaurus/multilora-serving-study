# 4090 check of the 128 default for the 20 to 35 GiB tier (exploratory, not pre-registered beyond `../tier128_plan.md`)

Date 2026-11-28. AI assistance: plan, scripts and analysis drafted with Claude Code; the author reviews and approves each step. PR #53433 is open, not merged.

Host `c43c68e4c396` (RunPod), 1 x RTX 4090 (24,564 MiB), driver 595.112.07, CPU quota 13; load average at the six starts 8.5 to 11.9 (below the plan's flag threshold of 20). torch 2.14.1+cu130 in one venv, tree chosen by `PYTHONPATH`. Stock = current main (`8f77620bfa`), patched = main plus the revised PR branch (default of 128 on this tier). Workload, flags and warm-up as in the plan; the 32 adapters match the study manifest (32 of 32). Six starts, S P S P S P, one server at a time. Raw data and logs in `results/`.

## Results (40 rps, Zipf over 32 adapters, 500 measured requests, 0 errors in every start)
| | stock (main) | patched (128) |
|---|---|---|
| start log: running limit / decode graph range | 4096 / 48 | 128 / 128 |
| p95 TTFT per start | 13,363 / 13,377 / 13,354 ms | 1,994 / 2,043 / 2,004 ms |
| median of the three p95 values | 13,363 ms | 2,004 ms |
| p50 TTFT | 72 to 73 ms | 41 to 43 ms |
| median TPOT | 39.9 to 40.8 ms | 11.4 to 11.8 ms |
| output tokens/s | 3,060 / 3,073 / 3,063 | 4,720 / 4,700 / 4,722 |
| decode log lines with `cuda graph: True` | 16 of 38, 17 of 42, 17 of 43 | 91 of 91 in all three |
| KV pool tokens | 600,201 / 599,470 / 599,470 | 599,470 x 3 |
| decode graph memory | 0.15 GB | 0.31 GB |

## Predictions
- h1 holds: patched started at `max_running_requests=128` with graphs through 128; stock at 4096 with graphs through 48.
- h2 holds: the ratio of median p95 TTFT, patched over stock, is 0.15 (limit 0.5).
- h3 holds: 100% of patched decode log lines used the graph (limit 90%); stock 40 to 42%.
- h4 holds within start-to-start variation: the KV pool is 599,470 tokens in five of six starts; the first stock start had 731 more (0.1%).

## Limits
- One GPU model, one workload, one day, a shared host; three starts per build.
- Decode log lines are sampled every few dozen steps, so the graph share is a sample, not a count of every step.
- This is not a comparison of 128 with 256: the earlier 256 runs were on other pods. Their p95 TTFT (2.1 to 3.1 s) is of the same size as the 2.0 s here, which is not evidence that the two are equal.
- The H100 behaviour is unchanged by the narrowed cap by construction (the cap applies only to the 20 to 35 GiB tier); it was not re-run.
- Unit tests for the revision (12 cap tests, 6 tier tests) pass on this pod. A wider run of the `server_args` and `mem_cache` unit directories had 15 failures: 5 numerical mismatches in `test_prefix_valid_fp8_pool.py::test_scale_kind_preserves_eager_division` (identical on unmodified main, 5 of 5), and 10 in the unified-hicache host-transfer tests (9 of those also fail on unmodified main; the tenth, `test_host_resident_ids_translate_on_the_band_device`, fails only in the PR tree when the two files run in their normal order, passes alone and in reversed order, and is not explained). 4 collection errors are missing optional packages and a missing `docs/` folder. See `unit_full.log`.
