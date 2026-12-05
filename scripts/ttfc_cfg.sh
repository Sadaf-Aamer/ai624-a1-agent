#!/usr/bin/env bash
# Cold or warm time to first call, end to end: server start -> first model call returned.
# usage: ttfc_cfg.sh <model.gguf> <tag> <cold|warm> <task_id> "<server flags>" "<client flags>"  (copy of ttfc.sh with config flags)
set -u
M="$1"; TAG="$2"; MODE="$3"; TASK="$4"; SF="$5"; CF="$6"
[ -e ~/a1-agent/logs/$TAG ] && { echo "EXISTS $TAG - STOP"; exit 1; }
L=~/a1-agent/logs/$TAG; mkdir -p "$L"
export BFCL_ROOT=~/gorilla/berkeley-function-call-leaderboard
cd ~/a1-agent && source .venv/bin/activate
until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done
if [ "$MODE" = cold ]; then dd if="$M" iflag=nocache count=0 status=none   # drop this file from the page cache
else cat "$M" > /dev/null; fi                                              # make sure it is fully cached
vcgencmd get_throttled > "$L/throttled_before.txt"
~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
echo "server flags: $SF | client flags: $CF | model: $M" > "$L/config.txt"
T0=$(date +%s.%N)
~/llama.cpp/build/bin/llama-server -m "$M" -c 16384 -np 1 $SF --host 127.0.0.1 --port 8080 --jinja --cache-ram 0 > "$L/server.log" 2>&1 & SRV=$!
until curl -sf http://127.0.0.1:8080/health > /dev/null; do
  sleep 0.2
  kill -0 $SRV 2>/dev/null || { echo "llama-server exited, see $L/server.log"; kill $HW; exit 1; }
done
T1=$(date +%s.%N)
python -m agent.run_session --server http://127.0.0.1:8080 --tasks "$TASK" --max-model-calls 1 --out "$L" --run-name agent $CF > "$L/agent_stdout.txt" 2>&1
T2=$(date +%s.%N)
kill $SRV; wait $SRV 2>/dev/null; kill $HW
vcgencmd get_throttled > "$L/throttled_after.txt"
python3 -c "
t0,t1,t2=$T0,$T1,$T2
print(f'mode=$MODE load_s={t1-t0:.1f} first_call_s={t2-t1:.1f} ttfc_s={t2-t0:.1f} ttfc_min={(t2-t0)/60:.1f}')" | tee "$L/ttfc.txt"
