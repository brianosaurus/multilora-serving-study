#!/usr/bin/env bash
# 4090 check of the 128 default (plan: followup/sglang_cliff/tier128_plan.md). Six starts alternating stock (main) and patched (PR tree), 40 rps.
set -uo pipefail
[ "$(hostname)" = c43c68e4c396 ] || { echo "REFUSED: host $(hostname)"; exit 9; }
ulimit -n 65536
export HF_HOME=/root/hf PATH=/root/pr/venv/bin:/root/rust/cargo/bin:$PATH
R=/root/pr; D=$R/results; mkdir -p $D; L=$R/run.log; M=$R/model; A=$R/adapters; H=$R/harness
say() { echo "$(date -u +%FT%T) $*" | tee -a $L; }
SP=""
gpu_free() { [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ]; }
stop_all() { [ -n "$SP" ] && kill $SP 2>/dev/null; sleep 8; [ -n "$SP" ] && kill -9 -- -$SP 2>/dev/null; sleep 4; SP=""
  for i in $(seq 1 30); do gpu_free && return 0; sleep 2; done; say "WARNING: GPU not free after stop"; return 1; }
start() { # tag build
  local O=$D/$1 PP; mkdir -p $O
  [ "$2" = stock ] && PP=$R/sglang-base/python || PP=$R/sglang/python
  gpu_free || { say "REFUSED $1: GPU busy"; return 1; }
  say "start $1 ($2) load $(cut -d' ' -f1-3 /proc/loadavg) | module $(PYTHONPATH=$PP python -c 'import sglang.srt.mem_cache.kv_cache_configurator as k; print(k.__file__)' 2>&1 | tail -1)"
  local CMD=(python -m sglang.launch_server --model-path $M --served-model-name qwen --port 30000 --mem-fraction-static 0.85 --context-length 4096
    --enable-lora --max-lora-rank 16 --max-loras-per-batch 16 --lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj --lora-paths)
  for i in $(seq 0 31); do CMD+=("adapter_$(printf %04d $i)=$A/adapter_$(printf %04d $i)"); done
  setsid nohup env CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PP "${CMD[@]}" > $O/server.log 2>&1 < /dev/null & SP=$!
  for i in $(seq 1 400); do [ "$(curl -s -o /dev/null -w %{http_code} -m 3 localhost:30000/health)" = 200 ] && break; kill -0 $SP 2>/dev/null || { say "$1 SERVER DIED"; tail -15 $O/server.log >> $L; return 1; }; sleep 3; done
  say "$1 ready | $(grep -oE 'max_running_requests defaults to [0-9]+ \(was [0-9]+\)' $O/server.log | head -1) | $(grep -oE 'max_running_requests=[0-9]+' $O/server.log | sort -u | tr '\n' ' ')| KV $(grep -oE '#tokens: [0-9]+' $O/server.log | head -1) | decode graph max $(grep -oE 'decode CUDA graph end\. bs=\[[0-9, ]*\]' $O/server.log | head -1 | grep -oE '[0-9]+\]$') $(grep -oE 'decode CUDA graph end.*mem usage=[0-9.]+ GB' $O/server.log | grep -oE 'mem usage=[0-9.]+ GB' | head -1)"
}
for rep in 1 2 3; do for b in stock patched; do tag=${b}_s$rep
  if start $tag $b; then
    for s in 998 997; do python $H/loadgen.py --engine sglang --url http://localhost:30000 --tokenizer $M --rate 40 --requests 300 --warmup 0 --adapters 0 --seed $s --out $D/$tag/warm_$s.json > /dev/null 2>&1; done
    python $H/loadgen.py --engine sglang --url http://localhost:30000 --tokenizer $M --rate 40 --requests 500 --warmup 50 --adapters 32 --popularity zipf --seed 1 --out $D/$tag/zipf32_r40.json | cut -c1-400 | tee -a $L
    tot=$(grep -c "Decode batch" $D/$tag/server.log); gr=$(grep "Decode batch" $D/$tag/server.log | grep -c "cuda graph: True"); say "$tag decode log lines: $tot, with graph: $gr"
  fi
  stop_all; say "done $tag"
done; done
say DONE_4090_128
