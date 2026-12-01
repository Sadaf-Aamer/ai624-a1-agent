#!/usr/bin/env bash
# Change 2b: core pinning on the last kept model. Logger pinned to core 0 for the whole run;
# each pinned config has an unpinned control in the same session. -r 3, cool-down before each config,
# time markers, JSON output, thread placement sampled 15 s into each config.
# Usage: run_ch2_pinning.sh <model.gguf> <tag>
set -u
M="$1"; TAG="$2"; L=~/a1-agent/logs/$TAG
[ -e "$L" ] && { echo "Run name $TAG already used - pick a new one"; exit 1; }
command -v taskset >/dev/null || { echo "taskset missing"; exit 1; }
mkdir -p "$L"; cd ~/llama.cpp; B=./build/bin/llama-bench
{ date; uname -r; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"
  echo "agent $(git -C ~/a1-agent rev-parse --short HEAD)"
  echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "logger pinned to core 0 (taskset -c 0)"; sha256sum "$M"; uptime; free -m; } > "$L/env.txt"
vcgencmd get_throttled > "$L/throttled_before.txt"
taskset -c 0 ~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
trap 'kill $HW 2>/dev/null' EXIT
cool() { until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }
run() { cool; echo "$(date +%s.%N) START $1" >> "$L/markers.txt"
        $B -m "$M" "${@:2}" -o json > "$L/$1.json" 2> "$L/$1.err" & BP=$!
        sleep 15; ps -L -o tid,psr,pcpu,comm -p $BP > "$L/$1.placement.txt" 2>/dev/null
        wait $BP; rc=$?
        echo "$(date +%s.%N) END $1 rc=$rc" >> "$L/markers.txt"; echo "finished $1 rc=$rc"; }
run tg32_d0_t3_free    -t 3 -p 0 -n 32 -r 3
run tg32_d0_t3_pin     -t 3 -p 0 -n 32 -r 3 -C 0xE --cpu-strict 1
run tg32_d0_t4_free    -t 4 -p 0 -n 32 -r 3
run tg32_d0_t4_pin     -t 4 -p 0 -n 32 -r 3 -C 0xF --cpu-strict 1
run pp512_t4_free      -t 4 -p 512 -n 0 -r 3
run pp512_t4_pin       -t 4 -p 512 -n 0 -r 3 -C 0xF --cpu-strict 1
run tg32_d2048_t3_free -t 3 -p 0 -n 32 -d 2048 -r 3
run tg32_d2048_t3_pin  -t 3 -p 0 -n 32 -d 2048 -r 3 -C 0xE --cpu-strict 1
vcgencmd get_throttled > "$L/throttled_after.txt"
echo DONE | tee "$L/DONE"
