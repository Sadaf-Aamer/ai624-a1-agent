#!/usr/bin/env bash
# Change 2c: flash attention off vs on, on the last kept config (F16, decode -t 3, prefill -t 4, unpinned).
# Logger pinned to core 0. Off/on run back to back per depth. -r 3 (d0, d2048), -r 2 (d8192).
# Cool-down before each config, markers, JSON, placement sample. Aborts if the first config fails.
# Usage: run_ch2_fa.sh <model.gguf> <tag>
set -u
M="$1"; TAG="$2"; L=~/a1-agent/logs/$TAG
[ -e "$L" ] && { echo "Run name $TAG already used - pick a new one"; exit 1; }
mkdir -p "$L"; cd ~/llama.cpp; B=./build/bin/llama-bench
if $B --help 2>&1 | grep -i -E -- "-fa|flash" | grep -qi "auto\|on|off\|on,off"; then OFF=off; ON=on; else OFF=0; ON=1; fi
{ date; uname -r; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"
  echo "agent $(git -C ~/a1-agent rev-parse --short HEAD)"
  echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "logger pinned to core 0; FA values used: off=$OFF on=$ON"
  $B --help 2>&1 | grep -i -E -- "-fa|flash"; sha256sum "$M"; uptime; free -m; } > "$L/env.txt"
vcgencmd get_throttled > "$L/throttled_before.txt"
taskset -c 0 ~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
trap 'kill $HW 2>/dev/null' EXIT
cool() { until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }
run() { cool; echo "$(date +%s.%N) START $1" >> "$L/markers.txt"
        $B -m "$M" "${@:2}" -o json > "$L/$1.json" 2> "$L/$1.err" & BP=$!
        sleep 15; ps -L -o tid,psr,pcpu,comm -p $BP > "$L/$1.placement.txt" 2>/dev/null
        wait $BP; rc=$?
        echo "$(date +%s.%N) END $1 rc=$rc" >> "$L/markers.txt"; echo "finished $1 rc=$rc"; return $rc; }
run tg32_d0_fa0    -t 3 -p 0 -n 32 -r 3 -fa $OFF || { echo "FIRST CONFIG FAILED - see $L/tg32_d0_fa0.err"; exit 1; }
run tg32_d0_fa1    -t 3 -p 0 -n 32 -r 3 -fa $ON
run pp512_d0_fa0   -t 4 -p 512 -n 0 -r 3 -fa $OFF
run pp512_d0_fa1   -t 4 -p 512 -n 0 -r 3 -fa $ON
run tg32_d2048_fa0 -t 3 -p 0 -n 32 -d 2048 -r 3 -fa $OFF
run tg32_d2048_fa1 -t 3 -p 0 -n 32 -d 2048 -r 3 -fa $ON
run tg32_d8192_fa0 -t 3 -p 0 -n 32 -d 8192 -r 2 -fa $OFF
run tg32_d8192_fa1 -t 3 -p 0 -n 32 -d 8192 -r 2 -fa $ON
run pp512_d8192_fa0 -t 4 -p 512 -n 0 -d 8192 -r 2 -fa $OFF
run pp512_d8192_fa1 -t 4 -p 512 -n 0 -d 8192 -r 2 -fa $ON
vcgencmd get_throttled > "$L/throttled_after.txt"
echo DONE | tee "$L/DONE"
