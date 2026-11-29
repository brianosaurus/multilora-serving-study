# mistral.rs PR #2571: `Qwen2.5-7B-Instruct` 3-Block Balanced Benchmark

- **Date:** 2026-11-29 (RunPod RTX 4090 24 GB, host `94805ecafe3b`, shared 96-core host).
- **Builds:** Same `mistralrs-old` (`21da642f`) and `mistralrs-new` (`600cdef7`, PR `#2571`) `cuda flash-attn` binaries as `rtx4090_s002_20261129`.
- **Workload:** `Qwen2.5-7B-Instruct` (BF16), 8 rank-16 `b_std=0.02` adapters (`80.8 MB` each), `--kv-cache 4GiB --max-seqs 128 --lora-max-adapters 16`, 3 balanced blocks, 80 measured + 10 warm-up requests per cell, `scripts/loadgen_v2.py` (`ignore_eos: true`). All **72/72 runs** had **0 errors**, `median_output_tokens = 128.0`, `finish_length_frac = 1.0000`.

## Summary (3 balanced blocks, verified 128 tokens)

| Conc | Adapters | Old (`ms/tok`) | New (`ms/tok`) | Old2 (`ms/tok`) | New vs Old (per block) | Old2 vs Old | Verified `tok/s` (New / Old) |
|---:|---:|---:|---:|---:|---|---:|---|
| 8 | 0 (ctrl) | 21.01 | 20.98 | 21.20 | +0.2% (+2.6%, -0.1%, +0.2%), 1/3 | +0.9% | 320.8 / 322.8 (0.99x) |
| 8 | 1 (ctrl) | 24.80 | 25.07 | 25.10 | +0.8% (+2.5%, -1.4%, +0.8%), 1/3 | -0.8% | 249.8 / 254.0 (0.98x) |
| 8 | 4 | 28.31 | 24.99 | 28.45 | -11.7% (-8.2%, -11.7%, -12.7%), 3/3 | +0.6% | 243.3 / 225.1 (1.08x) |
| 8 | 8 | 30.17 | 25.27 | 30.91 | -16.2% (-14.3%, -16.7%, -16.2%), 3/3 | +2.5% | 244.3 / 238.4 (1.02x) |
| 16 | 0 (ctrl) | 22.97 | 22.90 | 23.11 | -0.4% (-0.4%, -0.2%, -0.7%), 3/3 | +0.8% | 514.7 / 514.7 (1.00x) |
| 16 | 1 (ctrl) | 28.21 | 28.43 | 28.20 | +0.8% (+0.8%, +1.0%, -0.4%), 1/3 | +0.1% | 357.9 / 363.9 (0.98x) |
| 16 | 4 | 31.78 | 28.68 | 32.54 | -9.7% (-11.8%, -8.4%, -9.7%), 3/3 | +2.5% | 349.4 / 326.9 (1.07x) |
| 16 | 8 | 36.28 | 29.20 | 37.22 | -19.5% (-19.4%, -19.5%, -20.0%), 3/3 | +2.1% | 435.1 / 297.8 (1.46x) |

- **Takeaway:** Controls (`a=0, 1` and `old2 vs old`) stayed within ±0.1–2.5% at both concurrencies. PR `#2571` eliminates ~96% of the `1 -> 8` adapter scaling penalty at `c=8` (`+5.37 -> +0.20 ms/tok`) and ~90% at `c=16` (`+8.07 -> +0.77 ms/tok`, 1.46x verified throughput).
- **Host load (cgroup monotonic `cpuacct.usage`):** `cg_ext_med` median `6.94` cores (max `10.52`), `cg_ext_max` median `10.56` (max `16.68`) on a 96-core shared host (exploratory, shared host).
