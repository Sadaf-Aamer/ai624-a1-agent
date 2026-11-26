#!/usr/bin/env bash
# Agent baseline B: fresh llama-server + agent on real tasks, with hardware logging.
# Usage: run_baseB.sh <model.gguf> <tag> <max_model_calls (0 = no cap)> <comma-separated task ids>
set -u
M="$1"; TAG="$2"; MAXC="$3"; TASKS="$4"
L=~/a1-agent/logs/$TAG; mkdir -p "$L"
export BFCL_ROOT=~/gorilla/berkeley-function-call-leaderboard
cd ~/a1-agent && source .venv/bin/activate
until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done
vcgencmd get_throttled > "$L/throttled_before.txt"
~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
T0=$(date +%s.%N)
~/llama.cpp/build/bin/llama-server -m "$M" -c 16384 -np 1 -t 4 --host 127.0.0.1 --port 8080 --jinja --cache-ram 0 > "$L/server.log" 2>&1 & SRV=$!
until curl -sf http://127.0.0.1:8080/health > /dev/null; do
  sleep 0.5
  if ! kill -0 $SRV 2>/dev/null; then echo "llama-server exited, see $L/server.log"; kill $HW; exit 1; fi
done
T1=$(date +%s.%N)
python3 -c "print('server_load_s', round($T1 - $T0, 2))" | tee "$L/server_load.txt"
python -m agent.run_session --server http://127.0.0.1:8080 --tasks "$TASKS" --max-model-calls "$MAXC" \
    --out "$L" --run-name agent 2>&1 | tee "$L/agent_stdout.txt"
grep -E "VmHWM|VmRSS" /proc/$SRV/status > "$L/server_mem.txt"; free -m >> "$L/server_mem.txt"
kill $SRV; wait $SRV 2>/dev/null
kill $HW
vcgencmd get_throttled | tee "$L/throttled_after.txt"
