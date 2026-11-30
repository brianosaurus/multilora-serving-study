# SGLang PR #53433 — Default-Flags RTX 4090 Verification (`Qwen/Qwen2.5-7B-Instruct` BF16)

Requested by `@BBuf` in [sgl-project/sglang#53433#issuecomment-7273470168](https://github.com/sgl-project/sglang/pull/53433#issuecomment-7273470168) to measure the default-path KV-pool impact (`reserve_for_graph_mb` reserves `max_bs * 2` MB, so `48 -> 128` takes ~160 MB from the KV pool when `--mem-fraction-static` and `--context-length` are omitted).

- **Date:** 2026-11-30
- **Hardware:** NVIDIA GeForce RTX 4090 (24,564 MiB)
- **Software:** `sglang 0.5.23` (`torch 2.14.1`, `triton 3.8.0`)
- **Model:** `Qwen/Qwen2.5-7B-Instruct` (BF16)
- **Server launch:** `python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --port 30000 --host 127.0.0.1` (100% default flags — no `--mem-fraction-static`, no `--context-length`)
- **Benchmark:** `python3 -m sglang.bench_serving --backend sglang --dataset-name random --random-input-len 256 --random-output-len 128 --seed 42` (`20 rps` with `200` prompts; `c=192` with `384` prompts; 0 errors)

## Startup Memory & KV Pool

| Metric | `main` (`max_bs=48`) | PR `#53433` (`max_bs=128`) | Delta |
|---|---:|---:|---:|
| `mem_fraction_static` | `0.704` | `0.697` | `-0.007` (~160 MB) |
| **`max_total_num_tokens`** | **`35,999`** | **`32,976`** | **`-3,023` (`-8.4%`)** |
| Decode graph capture | `0.14 GB / 1.68 s` | `0.29 GB / 2.21 s` | `+0.15 GB / +0.53 s` |
| `available_gpu_mem` | `4.94 GB` | `4.90 GB` | `-0.04 GB` |

## Serving Benchmarks (`20 rps` & `c=192`)

| Workload | Metric | `main` (`48`) | PR `#53433` (`128`) | Delta |
|---|---|---:|---:|---:|
| **20 rps** (`200` prompts) | P95 TTFT | `119.28 ms` | **`88.85 ms`** | **-25.5%** |
| | Median / P95 TPOT | `31.01 / 40.18 ms` | **`28.36 / 34.22 ms`** | **-8.5% / -14.8%** |
| | P95 E2E | `3,997.43 ms` | **`3,698.70 ms`** | **-7.5%** |
| | Output tok/s | `1,112.16` | `1,113.21` | `0.0%` |
| **c=192** (`384` prompts) | Median / Mean TPOT | `45.81 / 44.29 ms` | **`42.28 / 42.50 ms`** | **-7.7% / -4.0%** |
| | P95 E2E | `6,346.16 ms` | **`6,309.94 ms`** | **-0.6%** |
| | Median / P95 TTFT | `413.80 / 1,101.98 ms` | `856.54 / 1,474.79 ms` | `+442.7 / +372.8 ms` |
| | Output tok/s | `2,950.38` | `2,827.17` | `-4.2%` |
