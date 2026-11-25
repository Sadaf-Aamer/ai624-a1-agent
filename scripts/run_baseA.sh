#!/usr/bin/env bash
# Engine baseline A: prefill at 128/512/2048, decode at depth 0/512/2048, with hw logging.
# Usage: run_baseA.sh <model.gguf> <tag>
set -u
M="$1"; TAG="$2"; L=~/a1-agent/logs/$TAG; mkdir -p "$L"
cd ~/llama.cpp
until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done   # start cool
vcgencmd get_throttled > "$L/throttled_before.txt"
~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
./build/bin/llama-bench -m "$M" -t 4 -p 128,512,2048 -n 0 -r 1 -o md 2>&1 | tee "$L/prefill.md"
./build/bin/llama-bench -m "$M" -t 4 -p 0 -n 16 -d 0,512,2048 -r 1 -o md 2>&1 | tee "$L/decode.md"
kill $HW
vcgencmd get_throttled | tee "$L/throttled_after.txt"
