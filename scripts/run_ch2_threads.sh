#!/usr/bin/env bash
# Change 2a: thread sweep on the last kept model. Same bench as run_baseA.sh except:
# threads 1-4, -r 3 (mean +- sd), prefill at 512 only (baseline flat 128-2048),
# cool-down before every config, time markers for energy, JSON output with all params.
# Usage: run_ch2_threads.sh <model.gguf> <tag>
set -u
M="$1"; TAG="$2"; L=~/a1-agent/logs/$TAG
[ -e "$L" ] && { echo "Run name $TAG already used - pick a new one"; exit 1; }
mkdir -p "$L"; cd ~/llama.cpp; B=./build/bin/llama-bench
{ date; uname -r; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"
  echo "agent $(git -C ~/a1-agent rev-parse --short HEAD)"
  echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  sha256sum "$M"; uptime; free -m; } > "$L/env.txt"
vcgencmd get_throttled > "$L/throttled_before.txt"
~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
trap 'kill $HW 2>/dev/null' EXIT
cool() { until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }
run() { cool; echo "$(date +%s.%N) START $1" >> "$L/markers.txt"
        $B -m "$M" "${@:2}" -o json > "$L/$1.json" 2> "$L/$1.err"
        echo "$(date +%s.%N) END $1 rc=$?" >> "$L/markers.txt"; echo "finished $1"; }
for t in 1 2 3 4; do
  run pp512_t$t  -t $t -p 512 -n 0  -r 3
  run tg32_d0_t$t -t $t -p 0   -n 32 -r 3
done
for t in 3 4; do run tg32_d2048_t$t -t $t -p 0 -n 32 -d 2048 -r 3; done
vcgencmd get_throttled > "$L/throttled_after.txt"
echo DONE | tee "$L/DONE"
