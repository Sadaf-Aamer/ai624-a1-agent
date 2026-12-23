#!/usr/bin/env bash
# C7 pruning: one variant. imatrix (WikiText, 4c settings) -> Q4_K_M -> KLD vs original F16 (4c) + bench (4b/4h)
# -> agent t101/t111/t149 + TTFC with C6 settings. Usage: run_ch7_prune.sh <name e.g. prune2> <expected F16 sha>
set -u
N="$1"; WANT="$2"; M=~/models; B=~/llama.cpp/build/bin; D=~/a1-agent/data/ch4c; W=~/llama.cpp/wikitext-2-raw
F16=$M/qwen3-1.7b-$N-rec-F16.gguf; IM=$M/imatrix_generic_$N.gguf; Q=$M/qwen3-1.7b-$N-rec-Q4_K_M.gguf
L=~/a1-agent/logs/ch7_${N}_quant_kld_bench
[ -e "$L" ] && { echo "Run name used"; exit 1; }
pgrep -f "llama-server|llama-perplexity|llama-bench|llama-quantize|llama-imatrix" >/dev/null && { echo "llama process running - abort"; exit 1; }
[ "$(sha256sum $F16 | cut -d' ' -f1)" = "$WANT" ] || { echo "F16 SHA mismatch - abort"; exit 1; }
mkdir -p "$L"; cd ~/a1-agent
{ date; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"; echo "agent $(git rev-parse --short HEAD)"; sha256sum $F16; free -m; } > "$L/env.txt"
taskset -c 0 scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!; trap 'kill $HW 2>/dev/null' EXIT
cool(){ until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }
mark(){ echo "$(date +%s.%N) $*" >> "$L/markers.txt"; echo "$(date) $*"; }
vcgencmd get_throttled > "$L/throttled_before.txt"
cool; mark START imatrix
$B/llama-imatrix -m $F16 -f $W/wiki.train.raw -o $IM -c 512 --chunks 64 -t 4 > "$L/imatrix.log" 2>&1 || { mark FAIL imatrix; exit 1; }
mark START quant
$B/llama-quantize --imatrix $IM $F16 $Q Q4_K_M 4 > "$L/quant.log" 2>&1 || { mark FAIL quant; exit 1; }
sha256sum $Q | tee "$L/sha256.txt"; ls -l $Q > "$L/sizes.txt"
for E in own wiki; do cool; mark START kld_$E
  $B/llama-perplexity -m $Q -c 512 --chunks 20 -t 4 --kl-divergence-base $D/kld_base_$E.bin --kl-divergence > "$L/kld_$E.log" 2>&1; mark END kld_$E rc=$?; done
cool; $B/llama-bench -m $Q -fa off -t 4 -p 512 -n 0 -r 3 -o json > "$L/pp512.json" 2> "$L/pp512.err"; mark END pp512 rc=$?
for DP in 0 8192; do cool; $B/llama-bench -m $Q -fa off -t 3 -p 0 -n 32 -d $DP -r 3 -o json > "$L/tg32_d$DP.json" 2> "$L/tg32_d$DP.err"; mark END tg32_d$DP rc=$?; done
vcgencmd get_throttled > "$L/throttled_after.txt"; kill $HW 2>/dev/null
CL="--cache-prompt --history-reasoning drop --trim-tool-output"
mark START agent
bash scripts/run_ch5_agent.sh $Q ch7_${N}_agent_t101_t111_t149 0 multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_149 "$CL" || mark FAIL agent
for MODE in cold warm; do mark START ttfc_$MODE
  bash scripts/ttfc_cfg.sh $Q ttfc_ch7_${N}_${MODE}_t111 $MODE multi_turn_long_context_111 "-t 3 -tb 4 -fa off -ctk q8_0 -ctv f16" "$CL"; done
touch "$L/DONE"; mark ALL DONE
