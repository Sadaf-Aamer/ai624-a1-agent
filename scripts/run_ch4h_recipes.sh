#!/usr/bin/env bash
# Change 4h: own mixed-precision recipes from the 6a sensitivity scan. Source BF16 + generic imatrix (same as 4a/4c).
# KLD vs F16 (4c setup, own + wiki) and llama-bench speed (4b setup). Models kept in ~/models for Kaggle/agent runs.
set -u
TAG=ch4h_recipes; L=~/a1-agent/logs/$TAG; M=~/models; B=~/llama.cpp/build/bin
SRC=$M/Qwen3-1.7B-BF16.gguf; IM=$M/imatrix_generic.gguf; D=~/a1-agent/data/ch4c
[ -e "$L" ] && { echo "Run name $TAG already used"; exit 1; }
[ -e $D/kld_base_own.bin ] && [ -e $D/kld_base_wiki.bin ] || { echo "missing KLD base"; exit 1; }
pgrep -f "llama-server|llama-perplexity|llama-bench|llama-quantize" >/dev/null && { echo "another llama process running"; exit 1; }
mkdir -p "$L"
{ date; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"; sha256sum "$SRC" "$IM"; df -h ~ /tmp; free -m; } > "$L/env.txt"
grep -oE "converting to [a-z0-9_]+" ~/a1-agent/logs/ch4c_imatrix_kld/quantize_Q4_K_M_imat_generic.log | sort | uniq -c > "$L/types_Q4_K_M_reference.txt"
taskset -c 0 ~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
trap 'kill $HW 2>/dev/null' EXIT
cool(){ until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }
mark(){ echo "$(date +%s.%N) $*" >> "$L/markers.txt"; echo "$*"; }
R=("MP4K|Q4_K_M|--tensor-type attn_v=q8_0 --tensor-type attn_k=q6_K --tensor-type ffn_down=q5_K --output-tensor-type q6_K --token-embedding-type q3_K"
   "MP4|Q4_0|--tensor-type attn_v=q8_0 --tensor-type attn_k=q8_0 --tensor-type ffn_down=q8_0 --output-tensor-type q6_K"
   "MP8|Q8_0|--tensor-type ffn_gate=q4_K --tensor-type attn_q=q4_K --token-embedding-type q4_K")
vcgencmd get_throttled > "$L/throttled_before.txt"
for r in "${R[@]}"; do
  N=${r%%|*}; rest=${r#*|}; FT=${rest%%|*}; F=${rest#*|}; OUT=$M/Qwen3-1.7B-$N.gguf
  mark START quant_$N
  $B/llama-quantize --imatrix $IM $F $SRC $OUT $FT 4 > "$L/quant_$N.log" 2>&1 || { mark FAIL quant_$N; continue; }
  sha256sum $OUT >> "$L/sha256.txt"; ls -l $OUT >> "$L/sizes.txt"
  grep -oE "converting to [a-z0-9_]+" "$L/quant_$N.log" | sort | uniq -c > "$L/types_$N.txt"
  for E in own wiki; do
    cool; mark START kld_${E}_$N
    $B/llama-perplexity -m $OUT -c 512 --chunks 20 -t 4 --kl-divergence-base $D/kld_base_$E.bin --kl-divergence > "$L/kld_${E}_$N.log" 2>&1; mark END kld_${E}_$N rc=$?
  done
  cool; mark START pp512_$N
  $B/llama-bench -m $OUT -fa off -t 4 -p 512 -n 0 -r 3 -o json > "$L/${N}_pp512.json" 2> "$L/${N}_pp512.err"; mark END pp512_$N rc=$?
  for DP in 0 8192; do
    cool; mark START tg32_d${DP}_$N
    $B/llama-bench -m $OUT -fa off -t 3 -p 0 -n 32 -d $DP -r 3 -o json > "$L/${N}_tg32_d$DP.json" 2> "$L/${N}_tg32_d$DP.err"; mark END tg32_d${DP}_$N rc=$?
  done
done
vcgencmd get_throttled > "$L/throttled_after.txt"; echo DONE | tee "$L/DONE"
