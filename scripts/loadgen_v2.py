#!/usr/bin/env python3
"""Open-loop / closed-loop load generator for the multi-LoRA study (v2: verified token counts + mistral.rs ignore_eos).

Preserves all v1 summary keys (output_chunks, tpot_ms, output_tokens_per_s) for compatibility with
existing analysis scripts, while also recording:
  - exact tokenizer-verified output token counts (output_tokens)
  - server-reported usage.completion_tokens (when returned)
  - finish_reason per request
  - verified per-token TPOT (tpot_verified_ms) and throughput (output_verified_tokens_per_s)
  - matched ignore_eos=True across vllm, sglang, and mistralrs (toggleable via --no-ignore-eos-mistralrs)
"""
import argparse
import asyncio
import json
import random
import time

import aiohttp
import numpy as np
from transformers import AutoTokenizer

REQUEST_TIMEOUT_S = 180


def make_prompts(tok, n: int, seed: int, tokens: int, shared: int = 0) -> list[str]:
    rng = random.Random(seed)
    words = []
    for i in range(tok.vocab_size):
        s = tok.decode([i])
        if s.startswith(" ") and 3 <= len(s) <= 9 and s[1:].isalpha() and s[1:].isascii():
            words.append(s)
    prompts = []
    prefix_ids = []
    if shared:
        ptext = "".join(rng.choice(words) for _ in range(shared + 16))
        prefix_ids = tok(ptext).input_ids[:shared]
    for _ in range(n):
        text = "".join(rng.choice(words) for _ in range(tokens + 16))
        ids = prefix_ids + tok(text).input_ids[:tokens - len(prefix_ids)]
        prompts.append(tok.decode(ids))
    return prompts


def zipf_probs(n: int, s: float = 1.0) -> np.ndarray:
    w = 1.0 / np.arange(1, n + 1) ** s
    return w / w.sum()


def build_body(engine, adapter, prompt, base_model, max_tokens, ignore_eos_mistralrs=True):
    body = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True}
    if engine in ("vllm", "sglang"):
        body["ignore_eos"] = True
        body["stream_options"] = {"include_usage": True}
    elif engine == "mistralrs":
        if ignore_eos_mistralrs:
            body["ignore_eos"] = True
        body["model"] = "default"
        if adapter:
            body["adapter"] = adapter
    if engine == "vllm":
        body["model"] = adapter or base_model
    elif engine == "sglang":
        body["model"] = base_model
        if adapter:
            body["lora_path"] = adapter
    return body


async def one_request(session, url, body, t_due, t0, rec, tok):
    delay = t_due - (time.perf_counter() - t0)
    if delay > 0:
        await asyncio.sleep(delay)
    t_send = time.perf_counter()
    rec["t_send_abs"] = time.time()
    rec["send_lag_s"] = (t_send - t0) - t_due if t_due else 0.0
    rec["t_send"] = t_send - t0
    n_chunks = 0
    t_first = None
    t_last = None
    texts = []
    usage_comp_toks = None
    finish_reason = None
    try:
        async with session.post(url + "/v1/completions", json=body,
                                timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_S)) as resp:
            if resp.status != 200:
                rec["error"] = f"http {resp.status}"
                return
            async for raw in resp.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    d = json.loads(data)
                except ValueError:
                    continue
                u = d.get("usage")
                if isinstance(u, dict) and u.get("completion_tokens") is not None:
                    usage_comp_toks = int(u["completion_tokens"])
                ch = d.get("choices") or []
                if ch:
                    fr = ch[0].get("finish_reason")
                    if fr is not None:
                        finish_reason = fr
                    txt = ch[0].get("text")
                    if txt:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        t_last = now
                        n_chunks += 1
                        texts.append(txt)
    except Exception as e:  # noqa: BLE001
        rec["error"] = type(e).__name__
        return
    if t_first is None:
        rec["error"] = "no tokens"
        return
    full_text = "".join(texts)
    tok_count = len(tok.encode(full_text, add_special_tokens=False))
    verified_toks = usage_comp_toks if usage_comp_toks is not None else tok_count
    rec["ttft_s"] = t_first - t_send
    rec["e2e_s"] = t_last - t_send
    rec["t_done"] = t_last - t0
    rec["output_chunks"] = n_chunks
    rec["output_tokens_tok"] = tok_count
    rec["usage_completion_tokens"] = usage_comp_toks
    rec["output_tokens"] = verified_toks
    rec["finish_reason"] = finish_reason
    rec["tpot_s"] = (t_last - t_first) / (n_chunks - 1) if n_chunks > 1 else None
    rec["tpot_tok_s"] = (t_last - t_first) / (verified_toks - 1) if verified_toks > 1 else None


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def summarize(recs, warmup, duration_s, requested_output_tokens):
    meas = recs[warmup:]
    ok = [r for r in meas if "error" not in r]
    ttft = [r["ttft_s"] * 1000 for r in ok]
    tpot = [r["tpot_s"] * 1000 for r in ok if r.get("tpot_s") is not None]
    tpot_tok = [r["tpot_tok_s"] * 1000 for r in ok if r.get("tpot_tok_s") is not None]
    e2e = [r["e2e_s"] * 1000 for r in ok]
    chunks = sum(r["output_chunks"] for r in ok)
    vtoks = sum(r["output_tokens"] for r in ok)
    utoks = [r["usage_completion_tokens"] for r in ok if r.get("usage_completion_tokens") is not None]
    len_hits = sum(1 for r in ok if r.get("finish_reason") == "length")
    return {
        "measured": len(meas), "ok": len(ok), "errors": len(meas) - len(ok),
        "ttft_ms": {"p50": pct(ttft, 50), "p95": pct(ttft, 95), "p99": pct(ttft, 99)},
        "tpot_ms": {"p50": pct(tpot, 50), "p95": pct(tpot, 95)},
        "tpot_verified_ms": {"p50": pct(tpot_tok, 50), "p95": pct(tpot_tok, 95)},
        "e2e_ms": {"p50": pct(e2e, 50), "p95": pct(e2e, 95)},
        "output_tokens_per_s": chunks / duration_s if duration_s > 0 else None,
        "output_verified_tokens_per_s": vtoks / duration_s if duration_s > 0 else None,
        "median_output_chunks": pct([r["output_chunks"] for r in ok], 50),
        "median_output_tokens": pct([r["output_tokens"] for r in ok], 50),
        "usage_reported_frac": len(utoks) / len(ok) if ok else 0.0,
        "finish_length_frac": len_hits / len(ok) if ok else 0.0,
        "requested_output_tokens": requested_output_tokens,
        "requests_per_s": len(ok) / duration_s if duration_s > 0 else None,
        "max_send_lag_s": max((r["send_lag_s"] for r in meas), default=None),
    }


async def run(args):
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    total = args.warmup + args.requests
    rng = np.random.default_rng(args.seed)
    if args.concurrency:
        due = np.zeros(total)
    else:
        gaps = rng.exponential(1.0 / args.rate, size=total)
        due = np.cumsum(gaps)
    prompts = make_prompts(tok, total, args.seed, args.input_tokens, args.shared_prefix_tokens)
    names = [f"adapter_{args.adapter_offset + i:04d}" for i in range(args.adapters)]
    if args.adapters == 0:
        picks = [None] * total
    else:
        p = zipf_probs(args.adapters) if args.popularity == "zipf" else np.full(args.adapters, 1 / args.adapters)
        picks = [names[i] for i in rng.choice(args.adapters, size=total, p=p)]
    recs = [{"i": i, "adapter": picks[i]} for i in range(total)]
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn) as session:
        t0 = time.perf_counter()
        t0_abs = time.time()
        sem = asyncio.Semaphore(args.concurrency) if args.concurrency else None

        async def guarded(i):
            body = build_body(
                args.engine, picks[i], prompts[i], args.base_model_name, args.output_tokens,
                ignore_eos_mistralrs=not args.no_ignore_eos_mistralrs,
            )
            if args.rid_prefix and args.engine == "sglang":
                body["rid"] = recs[i]["rid"] = f"{args.rid_prefix}-{i}"
            if sem is None:
                await one_request(session, args.url, body, float(due[i]), t0, recs[i], tok)
            else:
                async with sem:
                    await one_request(session, args.url, body, 0.0, t0, recs[i], tok)

        tasks = [asyncio.create_task(guarded(i)) for i in range(total)]
        await asyncio.gather(*tasks)
        t_end = time.perf_counter()
    if args.concurrency:
        t_meas_start = min((r["t_send"] for r in recs[args.warmup:] if "t_send" in r), default=0.0)
        window = (t_end - t0) - t_meas_start
    else:
        window = (t_end - t0) - float(due[args.warmup - 1] if args.warmup else 0.0)
    out = {
        "config": {k: v for k, v in vars(args).items()},
        "t0_abs": t0_abs,
        "summary": summarize(recs, args.warmup, window, args.output_tokens),
        "requests": recs,
    }
    json.dump(out, open(args.out, "w"))
    s = out["summary"]
    print(json.dumps({
        "rate": args.rate, "ok": s["ok"], "errors": s["errors"],
        "ttft_ms": s["ttft_ms"], "tpot_ms": s["tpot_ms"],
        "tpot_verified_ms": s["tpot_verified_ms"],
        "chunks_per_s": round(s["output_tokens_per_s"] or 0, 1),
        "verified_tok_per_s": round(s["output_verified_tokens_per_s"] or 0, 1),
        "med_chunks": s["median_output_chunks"],
        "med_toks": s["median_output_tokens"],
        "len_frac": round(s["finish_length_frac"], 3),
        "max_send_lag_s": round(s["max_send_lag_s"] or 0, 3),
    }))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True, choices=["vllm", "sglang", "mistralrs"])
    ap.add_argument("--url", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--base-model-name", default="qwen")
    ap.add_argument("--rate", type=float, default=0.0, help="requests per second (open loop)")
    ap.add_argument("--concurrency", type=int, default=0,
                    help="closed loop: keep this many requests in flight (overrides --rate)")
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--adapters", type=int, default=0, help="number of adapters; 0 = base model only")
    ap.add_argument("--adapter-offset", type=int, default=0)
    ap.add_argument("--popularity", choices=["uniform", "zipf"], default="zipf")
    ap.add_argument("--input-tokens", type=int, default=256)
    ap.add_argument("--shared-prefix-tokens", type=int, default=0)
    ap.add_argument("--output-tokens", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rid-prefix", default="")
    ap.add_argument("--no-ignore-eos-mistralrs", action="store_true",
                    help="omit ignore_eos for mistralrs (legacy v1 behavior)")
    ap.add_argument("--out", required=True)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
