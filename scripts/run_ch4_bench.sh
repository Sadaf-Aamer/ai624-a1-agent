#!/usr/bin/env bash
# Change 4b: engine speed per weight format on the kept C3c runtime config (decode -t 3, prefill -t 4, FA off).
# F16 reference = 2c FA-off rows (same build/config). Logger on core 0, cool <50 C per config, JSON + markers.
# Usage: run_ch4_bench.sh <tag> <format> [<format> ...]
set -u
TAG="$1"; shift; L=~/a1-agent/logs/$TAG
[ -e "$L" ] && { echo "Run name $TAG already used - pick a new one"; exit 1; }
mkdir -p "$L"; cd ~/llama.cpp; B=./build/bin/llama-bench
{ date; uname -r; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"; echo "agent $(git -C ~/a1-agent rev-parse --short HEAD)"
  echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"; echo "logger pinned to core 0; FA off; formats: $*"
  for F in "$@"; do ls -l ~/models/Qwen3-1.7B-$F.gguf; done; uptime; free -m; } > "$L/env.txt"
vcgencmd get_throttled > "$L/throttled_before.txt"
taskset -c 0 ~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
trap 'kill $HW 2>/dev/null' EXIT
cool() { until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }
run() { cool; echo "$(date +%s.%N) START $1" >> "$L/markers.txt"
        $B "${@:2}" -o json > "$L/$1.json" 2> "$L/$1.err"; rc=$?
        echo "$(date +%s.%N) END $1 rc=$rc" >> "$L/markers.txt"; echo "finished $1 rc=$rc"; return $rc; }
for F in "$@"; do
  M=~/models/Qwen3-1.7B-$F.gguf
  [ -e "$M" ] || { echo "missing $M - skipping $F"; continue; }
  run ${F}_pp512_d0    -m $M -t 4 -p 512 -n 0 -r 3 -fa off || { echo "first config of $F failed - see $L"; continue; }
  run ${F}_tg32_d0     -m $M -t 3 -p 0 -n 32 -r 3 -fa off
  run ${F}_tg32_d2048  -m $M -t 3 -p 0 -n 32 -d 2048 -r 3 -fa off
  run ${F}_tg32_d8192  -m $M -t 3 -p 0 -n 32 -d 8192 -r 1 -fa off
done
vcgencmd get_throttled > "$L/throttled_after.txt"
echo DONE | tee "$L/DONE"
