# Section 8 Routing Follow-Up: `mistral.rs` (`adapters_002`, `refs_s0.02.json`)

- **Date:** 2026-11-29 (RunPod RTX 4090, `mistralrs-new` at `600cdef7`, `cuda flash-attn`).
- **Adapters:** 4 rank-16 `b_std=0.02` adapters regenerated on local `/dev/shm`; **4/4 SHA-256 checksums** match `followup/routing/results/raw/sweep_s0.02/log_and_checksums.txt` bit-for-bit.
- **Smoke gate:** PASS (`384` positions, `3` `missing_topn` = `0.78% <= 5%`, `0` `dropped_roundtrip`, `0` errors).
- **Full passes (`engine_probe.py` + `analyze_engine.py`, `noise=0.0201`, `threshold=0.0604`):**
  - **Serial (`320` calls, `40,960` positions, `0` errors):** `131` `missing_topn` (0.32%), `100` `dropped_roundtrip` (0.24%) -> 48/64 complete requests evaluated. **38/48 routed correctly** (NOT a pass on the 100% rule). Median `d_right = 0.3183` (max `0.4861`), median margin `0.1533` (min `-0.0446`); 2/48 had a wrong nearest candidate (prompts 10 & 11 on `adapter_0003`), 8/48 had margin `< 0.0604`.
  - **Mixed (`c=16`, `320` calls, `40,960` positions, `0` errors):** `144` `missing_topn` (0.35%), `100` `dropped_roundtrip` (0.24%) -> 48/64 evaluated. **36/48 routed correctly** (NOT a pass). Median `d_right = 0.3386` (max `0.4849`), median margin `0.1453` (min `-0.0486`).
  - **Serial repeat (`20` calls, `19` complete):** self-consistency `mean |diff|` **median `0.0000`, p95 `0.0000`, max `0.0000`** (bit-exact deterministic).
- **Interpretation:** `mistral.rs` deviates from the fp32 PEFT reference by `d_right ~ 0.32–0.34` (~16x larger than vLLM/SGLang `0.018–0.019`), shrinking routing margins below `0.0604` on 8–10 requests. Because B3 parity showed `old2 vs new2 = 128/128` bit-exact completions on the same `adapters_002`, this offset is in upstream `mistral.rs` (`21da642f`), not introduced by PR `#2571`.
