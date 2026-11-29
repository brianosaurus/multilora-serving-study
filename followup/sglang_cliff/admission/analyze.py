import json, statistics as st
def S(t, n): return json.load(open(f"results/{t}/{n}.json"))["summary"]
out = {}
for ph in ("r40", "c1", "c256"):
    print("==", ph)
    for b in ("stock", "patched"):
        rows = [S(f"{b}_s{i}", ph) for i in (1, 2, 3)]
        p50 = [r["ttft_ms"]["p50"] for r in rows]; p95 = [r["ttft_ms"]["p95"] for r in rows]
        tp = [r["tpot_ms"]["p50"] for r in rows]; ts = [r["output_tokens_per_s"] for r in rows]
        er = sum(r["errors"] for r in rows)
        out[(b, ph)] = dict(p50=st.median(p50), p95=st.median(p95), tpot=st.median(tp), tok=st.median(ts))
        print(f"{b:8} medians: p50 TTFT {st.median(p50):8.1f} ms  p95 TTFT {st.median(p95):8.1f} ms  TPOT {st.median(tp):6.2f} ms  tok/s {st.median(ts):7.1f}  errors {er}")
        print(f"         per start p95 {[round(x) for x in p95]}  tok/s {[round(x) for x in ts]}")
for b in ("stock", "patched"):
    tot = gr = 0
    for i in (1, 2, 3):
        lines = [l for l in open(f"results/{b}_s{i}/server.log") if "Decode batch" in l]
        tot += len(lines); gr += sum("cuda graph: True" in l for l in lines)
    print(b, "decode log lines", tot, "graph", gr, f"{100*gr/tot:.1f}%")
print("== decision rule (medians over 3 starts)")
s, p = out[("stock", "c1")], out[("patched", "c1")]
print("c1 TTFT p50 ratio", round(p["p50"]/s["p50"], 3), " TPOT ratio", round(p["tpot"]/s["tpot"], 3), "(limit 1.10)")
s, p = out[("stock", "c256")], out[("patched", "c256")]
print("c256 tok/s ratio", round(p["tok"]/s["tok"], 3), "(need >= 0.95)   p95 TTFT ratio", round(p["p95"]/s["p95"], 3), "  p50 TTFT ratio", round(p["p50"]/s["p50"], 3))
s, p = out[("stock", "r40")], out[("patched", "r40")]
print("r40 p95 TTFT ratio", round(p["p95"]/s["p95"], 3), "(h3 needs <= 0.5)   tok/s ratio", round(p["tok"]/s["tok"], 3))
