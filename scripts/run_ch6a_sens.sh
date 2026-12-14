#!/usr/bin/env bash
# Change 6a: per-tensor-group sensitivity. Source = original BF16 (same as 4a). Default type Q8_0; one group lowered
# to q4_0 (generic imatrix); KLD vs F16 on own agent text with the 4c setup (-c 512 --chunks 20 -t 4).
set -u
TAG=ch6a_sens_scan; L=~/a1-agent/logs/$TAG; M=~/models; S=$M/scan; B=~/llama.cpp/build/bin
SRC=$M/Qwen3-1.7B-BF16.gguf; BASE=~/a1-agent/data/ch4c/kld_base_own.bin; IM=$M/imatrix_generic.gguf
[ -e "$L" ] && { echo "Run name $TAG already used"; exit 1; }
[ -e "$BASE" ] && [ -e "$IM" ] && [ -e "$SRC" ] || { echo "missing source, KLD base or imatrix"; exit 1; }
pgrep -f "llama-server|llama-perplexity|llama-bench|llama-quantize" >/dev/null && { echo "another llama process running"; exit 1; }
mkdir -p "$L" "$S"
{ date; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"; sha256sum "$SRC" "$IM"; ls -l "$BASE"; df -h ~ /tmp; free -m; } > "$L/env.txt"
taskset -c 0 ~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
trap 'kill $HW 2>/dev/null' EXIT
cool(){ until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }
mark(){ echo "$(date +%s.%N) $*" >> "$L/markers.txt"; echo "$*"; }
VARS=("ref_q8_0|" "attn_q|--tensor-type attn_q=q4_0" "attn_k|--tensor-type attn_k=q4_0" "attn_v|--tensor-type attn_v=q4_0"
      "attn_output|--tensor-type attn_output=q4_0" "ffn_gate|--tensor-type ffn_gate=q4_0" "ffn_up|--tensor-type ffn_up=q4_0"
      "ffn_down|--tensor-type ffn_down=q4_0" "output|--output-tensor-type q4_0" "token_embd|--token-embedding-type q4_0")
vcgencmd get_throttled > "$L/throttled_before.txt"
for v in "${VARS[@]}"; do
  N=${v%%|*}; F=${v#*|}; OUT=$S/q8_$N.gguf
  mark START quant_$N
  $B/llama-quantize --imatrix $IM $F $SRC $OUT Q8_0 4 > "$L/quant_$N.log" 2>&1 || { mark FAIL quant_$N; rm -f "$OUT"; continue; }
  ls -l "$OUT" >> "$L/sizes.txt"
  grep -oE "converting to [a-z0-9_]+" "$L/quant_$N.log" | sort | uniq -c > "$L/types_$N.txt"
  cool; mark START kld_$N
  $B/llama-perplexity -m $OUT -c 512 --chunks 20 -t 4 --kl-divergence-base $BASE --kl-divergence > "$L/kld_$N.log" 2>&1
  mark END kld_$N rc=$?
  rm -f "$OUT"
done
vcgencmd get_throttled > "$L/throttled_after.txt"; echo DONE | tee "$L/DONE"
