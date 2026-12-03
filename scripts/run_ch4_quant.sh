#!/usr/bin/env bash
# Change 4a: quantize Qwen3-1.7B from the BF16 GGUF (original precision) to Q8_0, Q4_K_M, Q4_0 (no imatrix).
# Never overwrites an existing model. Logs tool output, size and SHA256 per format.
set -u
SRC=~/models/Qwen3-1.7B-BF16.gguf; Q=~/llama.cpp/build/bin/llama-quantize
L=~/a1-agent/logs/ch4_quant; mkdir -p "$L"
{ date; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"; echo "source: $SRC"; sha256sum "$SRC"; df -h ~ | tail -1; } >> "$L/env.txt"
for F in Q8_0 Q4_K_M Q4_0; do
  OUT=~/models/Qwen3-1.7B-$F.gguf
  if [ -e "$OUT" ]; then echo "$OUT exists - skipping"; continue; fi
  echo "== $F ==" | tee -a "$L/summary.txt"
  T0=$(date +%s)
  $Q "$SRC" "$OUT" $F 4 > "$L/quantize_$F.log" 2>&1 || { echo "FAILED $F - see $L/quantize_$F.log"; exit 1; }
  echo "$F time_s=$(( $(date +%s) - T0 )) size=$(du -h "$OUT" | cut -f1) bytes=$(stat -c %s "$OUT")" | tee -a "$L/summary.txt"
  sha256sum "$OUT" | tee -a "$L/sha256.txt"
done
echo DONE | tee "$L/DONE"
