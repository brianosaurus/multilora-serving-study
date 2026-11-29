# Plan: 4090 comparison of main and the admission-cap head for SGLang PR #53433 (written before any run; exploratory, FLAGGED)

Date: 2026-11-28 (pod clock). AI assistance: plan, scripts and analysis drafted with Claude Code; the author approves each step. PR #53433 is open, not merged.

## Why
The review agent asked for "main and current-head streaming numbers at c1 and c256 on the same 4090 LoRA workload, including output tok/s, TTFT and ITL". The numbers in the PR description (13.4 s against 2.0 s p95 TTFT at 40 rps) measured an earlier revision that capped the request pool. The head now caps the default admission limit instead, with the pool at its KV-derived size, and reads the captured decode graph sizes. This run measures that head.

## Builds
- Stock: `b7df0693ff` (the main commit merged into the PR head by `5cea7b5314`), nothing from the PR.
- Patched: PR head `5cea7b5314` plus the uncommitted changes that make the admission limit one effective value (scheduler, load snapshot, prefill delayer, PD decode path, tensor-parallel agreement, captured graph sizes). Diff against stock: `memory_hook.py`, `kv_cache_configurator.py`, `scheduler.py`, `scheduler_components/internal_state.py`, `disaggregation/decode.py` and two unit tests.
- Separate virtual environments with the same resolved dependencies (`/opt/fast/envs/stock`, `/opt/fast/envs/patched`), installed with `SGLANG_BUILD_RUST_EXTS=none` (no Rust toolchain on the pod).

## Setup
Pod: new RunPod host `81f732f149f3`, 1 x RTX 4090 (24,564 MiB), shared host (load average recorded at each start). Workload copied from the earlier 4090 runs: Qwen2.5-1.5B-Instruct, 32 synthetic rank-16 adapters (seeds 0 to 31, B scale 0.05; SHA-256 must equal `results/raw/adapters_manifest.json` or no run starts), `loadgen.py` unchanged, Zipf adapter choice over 32, 256 input and 128 output tokens, seed 1. Server flags: `--enable-lora --max-lora-rank 16 --max-loras-per-batch 16 --lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --mem-fraction-static 0.85 --context-length 4096`; nothing else (`--max-running-requests` and `--cuda-graph-max-bs-decode` at their defaults).

## Runs
Six starts, alternating stock and patched (S P S P S P), one server on the GPU at a time, GPU checked free between starts. In each start, in this order: two 300-request warm-up passes at 40 rps; 40 rps open loop (50 warm-up plus 500 measured); c1 closed loop (20 warm-up plus 200 measured); c256 closed loop (256 warm-up plus 2000 measured). At every start log `max_running_requests`, the admission limit line, decode graph sizes, KV pool and the share of `Decode batch` lines with `cuda graph: True`. Metrics: p50 and p95 TTFT, median TPOT (the client's inter-token time), output tokens per second.

## Predictions (before data)
- (h1) Patched logs "Admission limit defaults to 128 requests (the request pool holds 4096)"; stock has no such line. Graphs through 128 in patched and 48 in stock.
- (h2) c1: no difference beyond noise (one request is far below both limits).
- (h3) 40 rps: patched median p95 TTFT is at most 0.5 times stock's.
- (h4) c256: patched output tokens per second is at least stock's; patched TTFT p95 may be higher than stock's because requests above 128 queue. I do not predict by how much.
- (h5) At least 90% of patched decode log lines show `cuda graph: True`; stock is well below that.

## Decision rule
Report all of it. The head does not regress at c1 if patched median TTFT and median TPOT are each at most 1.10 times stock's (the median over 3 starts). The cap does not cost throughput at c256 if patched output tokens per second is at least 0.95 times stock's. If either fails, or h3 or h5 fail, the PR description must not claim the effect for this workload. Results are FLAGGED where the load average at a start exceeds 20.
