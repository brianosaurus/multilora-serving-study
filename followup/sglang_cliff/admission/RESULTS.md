# Results: 4090 comparison of main and the admission-cap head (PR #53433; exploratory, FLAGGED)

Plan: `followup/sglang_cliff/admission_plan.md` (committed before the runs). Host `81f732f149f3`, 1 x RTX 4090, six starts alternating stock (`b7df0693ff`) and patched (`5cea7b5314` plus the uncommitted effective-limit changes). AI assistance: scripts and analysis drafted with Claude Code; the author approved the run.

Load average at the starts: stock_s1 7.0, patched_s1 6.5, stock_s2 7.6, patched_s2 11.1, **stock_s3 20.8 (above the plan's flag threshold of 20, so that start is FLAGGED)**, patched_s3 13.3. The medians use all three starts; stock_s3 is not an outlier in the data (p95 TTFT at 40 rps 13.7 s against 13.2 and 13.5 s).

Medians over 3 starts (full output in `analysis_output.txt`):

| Load | Metric | Stock | Patched |
|---|---|---|---|
| 40 rps | p95 TTFT | 13,528 ms | 2,016 ms |
| 40 rps | median TPOT | 42.1 ms | 11.8 ms |
| 40 rps | output tok/s | 3,049 | 4,671 |
| c1 | median TTFT | 19.9 ms | 18.8 ms |
| c1 | median TPOT | 4.93 ms | 4.93 ms |
| c256 | output tok/s | 3,863 | 7,694 |
| c256 | median TTFT | 1,221 ms | 2,481 ms |
| c256 | p95 TTFT | 5,998 ms | 4,240 ms |
| c256 | median TPOT | 37.1 ms | 10.7 ms |

Decision rule: c1 TTFT ratio 0.94 and TPOT ratio 1.00 (limit 1.10), pass. c256 throughput ratio 1.99 (needs at least 0.95), pass. 40 rps p95 TTFT ratio 0.15 (needs at most 0.5), pass. Patched decode log lines on a graph: 2,733 of 2,733; stock 2,339 of 2,547 (91.8%, flattered by the c1 phase and idle steps). Predictions h1 to h5 held; h4's TTFT caveat applies: at c256 median TTFT doubles because requests above 128 queue.

Not covered: one model, one GPU, one workload, no beam or pipeline-parallel run under load, no unified-memory run. The earlier pool-cap revision was not measured on this pod.
