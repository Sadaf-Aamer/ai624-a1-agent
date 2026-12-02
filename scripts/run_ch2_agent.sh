#!/usr/bin/env bash
# Change 2 agent run: same as run_baseB.sh except server runtime flags (kept from 2a/2c).
# Logger pinned to core 0 (as in 2b/2c). Stops early if the server rejects a flag.
# Usage: run_ch2_agent.sh <model.gguf> <tag> <max_model_calls (0 = no cap)> <comma-separated task ids>
set -u
M="$1"; TAG="$2"; MAXC="$3"; TASKS="$4"
RT_FLAGS="-t 3 -tb 4 -fa on"
L=~/a1-agent/logs/$TAG
[ -e "$L" ] && { echo "Run name $TAG already used - pick a new one"; exit 1; }
mkdir -p "$L"
export BFCL_ROOT=~/gorilla/berkeley-function-call-leaderboard
cd ~/a1-agent && source .venv/bin/activate
SRV_CMD="$HOME/llama.cpp/build/bin/llama-server -m $M -c 16384 -np 1 $RT_FLAGS --host 127.0.0.1 --port 8080 --jinja --cache-ram 0"
{ date; uname -r; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"
  echo "agent $(git -C ~/a1-agent rev-parse --short HEAD)"
  echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  echo "logger pinned to core 0"; echo "server: $SRV_CMD"; echo "tasks: $TASKS"
  sha256sum "$M"; uptime; free -m; } > "$L/env.txt"
until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done
vcgencmd get_throttled > "$L/throttled_before.txt"
taskset -c 0 ~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
SRV=""
trap 'kill $HW 2>/dev/null; [ -n "$SRV" ] && kill $SRV 2>/dev/null' EXIT
T0=$(date +%s.%N)
$SRV_CMD > "$L/server.log" 2>&1 & SRV=$!
until curl -sf http://127.0.0.1:8080/health > /dev/null; do
  sleep 0.5
  if ! kill -0 $SRV 2>/dev/null; then echo "llama-server exited, see $L/server.log"; exit 1; fi
done
T1=$(date +%s.%N)
python3 -c "print('server_load_s', round($T1 - $T0, 2))" | tee "$L/server_load.txt"
grep -i -E "flash|n_threads|threads" "$L/server.log" | head -10 > "$L/server_flags_seen.txt"
python -m agent.run_session --server http://127.0.0.1:8080 --tasks "$TASKS" --max-model-calls "$MAXC" \
    --out "$L" --run-name agent 2>&1 | tee "$L/agent_stdout.txt"
grep -E "VmHWM|VmRSS" /proc/$SRV/status > "$L/server_mem.txt"; free -m >> "$L/server_mem.txt"
kill $SRV; wait $SRV 2>/dev/null; SRV=""
vcgencmd get_throttled | tee "$L/throttled_after.txt"
echo DONE | tee "$L/DONE"
