# SGLang PR #53433: 3-Way Ablation on `Qwen2.5-7B-Instruct` (BF16, RTX 4090 24 GB)

- **Date:** 2026-11-29 (RunPod RTX 4090 24 GB, host `94805ecafe3b`, `sglang 0.5.23`, `--mem-fraction-static 0.85 --context-length 4096`).
- **Configurations compared (single server start each, exploratory):**
  - `stock`: default flags (`--cuda-graph-max-bs-decode 48`, `max_running_requests=4096`).
  - `cg128_only`: `--cuda-graph-max-bs-decode 128` only (`max_running_requests=4096`).
  - `pr53433`: `--cuda-graph-max-bs-decode 128 --max-running-requests 128`.
- **Workloads:** Base 7B (no LoRA) and 7B + 16 rank-16 `b_std=0.02` LoRAs (`--max-loras-per-batch 8`, Zipf), using `scripts/loadgen_v2.py` (`ignore_eos: true`, `250` open-loop reqs at `10`/`20` rps, `400` closed-loop reqs at `c=192`). All runs had **0 errors**, `median_output_tokens = 128.0`, `finish_length_frac = 1.0000`.

## Startup Memory & KV-Cache Accounting

| Config | KV Cache (`max_total_num_tokens`) | Decode Graph Capture (`bs`, time, mem) | `avail mem` after capture |
|---|---:|---|---:|
| Base 7B `stock` (`48`) | 99,104 | `bs=[1..48]`, 1.68 s, 0.14 GB | 1.79 GB |
| Base 7B `128` | **99,104 (unchanged)** | `bs=[1..128]`, 2.17 s, 0.28 GB (+0.14 GB) | 1.66 GB |
| 7B + 16 LoRA `stock` (`48`) | 87,328 | `bs=[1..48]`, 1.86 s, 0.15 GB | 1.69 GB |
| 7B + 16 LoRA `128` | **87,328 (unchanged)** | `bs=[1..128]`, 2.91 s, 0.29 GB (+0.14 GB) | 1.56 GB |

## 3-Way Latency & Throughput Results

| Case | p50 TTFT | p95 TTFT | p50 TPOT | p50 e2e | p95 e2e | Verified tok/s | `cuda_graph=False` (sampled) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base_stock_r10` | 66.4 ms | 97.0 ms | 25.26 ms | 3.27 s | 3.62 s | 1,218.1 | — |
| `base_cg128_only_r10` | 66.2 ms | 97.2 ms | 25.22 ms | 3.27 s | 3.61 s | 1,218.3 | — |
| `base_pr53433_r10` | 67.0 ms | 98.1 ms | 25.27 ms | 3.27 s | 3.62 s | 1,218.2 | — |
| `base_stock_r20` | 106.0 ms | **8,000.7 ms** | 45.69 ms | 11.08 s | 14.00 s | 1,558.4 | — |
| `base_cg128_only_r20` | 81.5 ms | **131.7 ms** | 42.73 ms | 5.53 s | 5.92 s | **2,197.9** | — |
| `base_pr53433_r20` | 84.6 ms | **137.5 ms** | 42.69 ms | 5.49 s | 5.89 s | **2,196.4** | — |
| `base_stock_sat192` | 1,075.8 ms | 2,969.2 ms | 30.58 ms | 4.83 s | 6.85 s | **3,345.4** | 18/60 (`max_running=192`) |
| `base_cg128_only_sat192` | 1,042.2 ms | 2,969.9 ms | 32.43 ms | 5.05 s | 6.87 s | **3,318.0** | 8/62 (`max_running=192`) |
| `base_pr53433_sat192` | 2,548.5 ms | 6,767.0 ms | 24.91 ms | 5.85 s | 9.64 s | **2,956.7** | 0/65 (`max_running=128`) |
| `lora_stock_r10` | 83.7 ms | 5,970.4 ms | 29.56 ms | 3.93 s | 9.66 s | 1,088.1 | — |
| `lora_cg128_only_r10` | 89.0 ms | 6,272.5 ms | 30.53 ms | 4.10 s | 10.31 s | 1,075.7 | — |
| `lora_pr53433_r10` | 85.6 ms | 6,277.0 ms | 30.64 ms | 4.11 s | 10.34 s | 1,076.1 | — |
| `lora_stock_r20` | 103.1 ms | 14,007.6 ms | 42.02 ms | 6.90 s | 18.60 s | 1,530.1 | — |
| `lora_cg128_only_r20` | 105.4 ms | 11,325.8 ms | 40.27 ms | 5.93 s | 14.71 s | 1,685.0 | — |
| `lora_pr53433_r20` | 119.1 ms | 11,265.8 ms | 38.07 ms | 5.79 s | 14.56 s | 1,659.1 | — |
| `lora_stock_sat192` | 3,073.0 ms | 9,123.3 ms | 41.86 ms | 7.83 s | 15.26 s | 1,804.7 | 21/65 (`max_running=130`) |
| `lora_cg128_only_sat192` | 3,159.4 ms | 9,046.2 ms | 36.17 ms | 7.76 s | 14.23 s | 2,035.8 | 5/65 (`max_running=134`) |
| `lora_pr53433_sat192` | 3,057.7 ms | 8,059.5 ms | 33.06 ms | 6.54 s | 12.94 s | 2,144.9 | 0/66 (`max_running=128`) |

## Key Finding
- **Raising decode graph cap `48 -> 128` alone (`cg128_only`)** delivers the entire Base-7B 20 rps speedup (61x lower p95 TTFT: `8,001 -> 131.7 ms`, `+41%` tok/s) and `+10–13%` 7B+LoRA throughput with zero KV-cache loss (`+0.14 GB` graph mem) and **zero Base-7B saturation regression** (`3,318` vs `3,345` tok/s, `1.04` vs `1.08 s` TTFT).
- **Capping `max_running_requests = 128` (`pr53433`)** adds another `+5.4%` throughput and lower e2e on 7B+LoRA at `c=192`, **but regresses Base 7B at `c=192` saturation** (`-11.6%` tok/s: `3,345 -> 2,957`, `p50 TTFT 1.08 -> 2.55 s`, `p50 e2e 4.83 -> 5.85 s`), because on a 7B base model batching 192 sequences amortizes weight reads enough to beat eager launch overhead.
