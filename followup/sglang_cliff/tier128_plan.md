# Plan: 4090 check of the 20 to 35 GiB tier default of 128 (written before any run; exploratory, FLAGGED)

Date: 2026-11-28 (pod clock). AI assistance: plan, scripts and analysis drafted with Claude Code; the author approves each step.
PR #53433 is open, not merged. Review feedback (sglang-bot, 2026-11-28) led to a revised head: the default running limit is capped only on the 20 to 35 GiB tier, that tier's decode graph range is 128 (it was 256 in the version I measured on the 4090 and 48 on main), the cap is per pipeline microbatch, rounded to the capture alignment, and skipped for non-generation models. My earlier 4090 results are for 256. This run checks 128.

## Question
On an RTX 4090 with the cliff workload, does the default of 128 keep decode inside the CUDA graph and remove the slow 40 rps tail that main shows?

## Setup
- Pod: new RunPod host `c43c68e4c396`, 1 x RTX 4090 (24,564 MiB), driver 595.112.07, CPU quota 13. Shared host; load average is recorded at each start.
- Both builds run from the same venv (`/root/pr/venv`, torch 2.14.1+cu130) with `PYTHONPATH` selecting the tree. Stock = current main (`origin/main` 8f77620bfa) with nothing from the PR. Patched = main plus the PR branch (merge `6ad380d032` plus the uncommitted revision on top). The two trees differ only in `memory_hook.py` and `kv_cache_configurator.py` (and tests).
- Workload copied from the 4090 cliff runs: Qwen2.5-1.5B-Instruct, 32 synthetic rank-16 adapters (seeds 0 to 31, B scale 0.05), their SHA-256 must equal `harness/adapters_manifest.json`; `loadgen.py` unchanged; 40 rps open loop, Zipf over 32 adapters, 256 in and 128 out, 50 warm-up plus 500 measured requests, seed 1, after the two 300-request warm-up passes. Server flags: `--enable-lora --max-lora-rank 16 --max-loras-per-batch 16 --lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --mem-fraction-static 0.85 --context-length 4096`; nothing else (`--max-running-requests` and `--cuda-graph-max-bs-decode` at their defaults).

## Runs
Six starts, alternating stock and patched (S P S P S P), one server on the GPU at a time, GPU checked free between starts. Per start log: `max_running_requests`, decode graph batch sizes and memory, KV pool, the share of `Decode batch` log lines with `cuda graph: True`.

## Predictions (before data)
- (h1) Patched starts with `max_running_requests=128` and graphs through 128; stock with a much larger running limit and graphs through 48.
- (h2) Patched median p95 TTFT at 40 rps is at most 0.5 times stock's median (stock was 13.5 s in the earlier 4090 runs when not in the slow state).
- (h3) At least 90% of patched decode log lines show `cuda graph: True`; stock is well below that.
- (h4) The KV pool is the same in both (graph memory fits inside the headroom).

## Reading rule
If h2 or h3 fail, 128 is not demonstrated for this workload and the PR reply must not claim it. Results are FLAGGED where the host load average at a start exceeds 20.
