# mistral.rs PR #2571: 6-Block Balanced Rerun (`adapters_002`, Verified Tokens) & B3 Parity

- **Date:** 2026-11-29 (RunPod RTX 4090 24 GB, host `94805ecafe3b`, 96 host threads, CUDA 13.2, `rustc 1.100.1`).
- **Builds:** `mistralrs-old` (`21da642f`, `sha256: e3f54f36e6b6019c...`) and `mistralrs-new` (`600cdef7`, PR `#2571`, `sha256: bba416aa84be6371...`), each compiled in an empty target dir with `--features "cuda flash-attn"` (`CUDA_COMPUTE_CAP=89`); `build.log` saved in this folder.
- **Unit tests:** `cargo test --release -p mistralrs-quant --features cuda --lib lora::dynamic`: **81 passed, 0 failed** (3.31 s).
- **Workload:** `Qwen2.5-1.5B-Instruct` (BF16), 8 adapters at `b_std=0.02` (`adapters_002`), `scripts/loadgen_v2.py` with `ignore_eos: true` and exact tokenizer-verified token counts. All **144/144 runs** completed with **0 errors**, `median_output_tokens = 128.0`, `finish_length_frac = 1.0000`, and `tpot_verified_ms / tpot_ms` in `1.0000..1.0078`.

## Summary (6 balanced blocks, shuffled cell order, `--seed 42`)

| Conc | Adapters | Old (`ms/tok`) | New (`ms/tok`) | Old2 (`ms/tok`) | New vs Old (per block) | Blocks Faster | Verified `tok/s` (New / Old) |
|---:|---:|---:|---:|---:|---|---:|---|
| 8 | 0 (ctrl) | 9.21 | 9.26 | 9.24 | +0.6% (+1, +1, -0, +1, +1, -0) | 2/6 | 791.8 / 783.4 (1.01x) |
| 8 | 1 (ctrl) | 12.55 | 12.65 | 12.61 | +0.8% (+1, +2, -0, +2, -2, +1) | 2/6 | 575.7 / 528.7 (1.09x) |
| 8 | 4 | 17.64 | 12.82 | 17.68 | -27.3% (-27, -28, -27, -27, -28, -27) | 6/6 | 539.4 / 420.1 (1.28x) |
| 8 | 8 | 19.61 | 13.05 | 19.72 | -33.5% (-35, -33, -33, -34, -34, -33) | 6/6 | 530.8 / 377.0 (1.41x) |
| 32 | 0 (ctrl) | 14.14 | 15.11 | 16.30 | +6.8% (-4, -1, -15, +18, +12, +22) | 3/6 | 1719.0 / 1825.5 (0.94x) |
| 32 | 1 (ctrl) | 20.62 | 26.46 | 20.92 | +28.3% (+43, -28, -29, +38, +37, +20) | 2/6 | 957.4 / 1183.9 (0.81x) |
| 32 | 4 | 28.25 | 27.43 | 31.54 | -2.9% (+15, +12, -14, -8, -14, -30) | 4/6 | 926.8 / 905.6 (1.02x) |
| 32 | 8 | 31.42 | 20.07 | 31.50 | -36.1% (-49, -36, -37, -36, -36, -36) | 6/6 | 1233.3 / 807.7 (1.53x) |

- **Host-load disclosure (FLAGGED under strict `PLAN.md` Amendment 1):** `ext_before` median was `0.53` cores (124/144 starts `<= 1.0`), but `ext_max` exceeded `2.0` on 114/144 runs (median `3.70`, max `13.61`), reflecting both neighbor bursts on the shared 96-core pod and `extload.py` child-exit bias when `loadgen_v2.py` exits. Concurrency-8 controls (`a=0, 1` and `old2 vs old`) stayed within ±0.6–1.2% across all 6 blocks; concurrency-32 controls (`a=0, 1, 4`) remained noisy.
- **B3 128-completion parity (`b3_parity/`):** 16 prompts x 8 adapters (`adapters_002`, 4/4 routing seeds SHA-256 verified against `sweep_s0.02`), 8 concurrent, `temperature=0`, `max_tokens=64`, `ignore_eos=true`: `new1 vs new2 = 128/128`, `old2 vs new2 = 128/128` bit-exact (`old1 vs old2 = 121/128`, matching the cold first-wave variation noted in `BUILD.md`).
