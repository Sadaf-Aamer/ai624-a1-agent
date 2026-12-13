#!/usr/bin/env bash
# Change 5b-1: KV-cache quality on long context - KLD of K q8_0 / K q4_0 cache vs F16 cache.
# Q8_0 copy of run_ch5b_kld.sh (5e). Model Q8_0, FA off, -c 4096: only the 2nd half of each window is scored,
# so every scored token attends over >=2k cached tokens. Control: F16 vs F16 (noise floor).
set -u
TAG=ch5e_kv_kld_q8_0; L=~/a1-agent/logs/$TAG; D=~/a1-agent/data/ch5e
M=~/models/Qwen3-1.7B-Q8_0.gguf; P=~/llama.cpp/build/bin/llama-perplexity
C=4096; N=6; COMMON="-m $M -c $C --chunks $N -t 4 -fa off"
[ -e "$L" ] && { echo "EXISTS $L - STOP"; exit 1; }
mkdir -p "$L" "$D"
cat ~/a1-agent/data/ch4c/own_eval.txt ~/a1-agent/data/ch4c/own_calib.txt > "$D/agent_text.txt"
sha256sum "$M" "$D/agent_text.txt" > "$L/inputs_sha256.txt"; wc -c "$D/agent_text.txt" >> "$L/inputs_sha256.txt"
cool(){ while t=$(vcgencmd measure_temp | grep -o '[0-9.]*'); awk "BEGIN{exit !($t>=50)}"; do sleep 20; done; }
run(){ n=$1; shift; cool; echo "$(date +%s) START $n $(vcgencmd measure_temp)" >> "$L/markers.txt"
  echo "$P $*" > "$L/$n.cmd"; "$P" "$@" > "$L/$n.log" 2>&1; rc=$?
  echo "$(date +%s) END $n rc=$rc" >> "$L/markers.txt"; return $rc; }
vcgencmd get_throttled > "$L/throttled_before.txt"
run base_f16 $COMMON -f "$D/agent_text.txt" -ctk f16 -ctv f16 --kl-divergence-base "$D/base_f16.kld" || { echo "BASE FAILED - STOP" | tee -a "$L/markers.txt"; exit 1; }
run ctrl_f16 $COMMON -ctk f16  -ctv f16 --kl-divergence-base "$D/base_f16.kld" --kl-divergence
run k8      $COMMON -ctk q8_0 -ctv f16 --kl-divergence-base "$D/base_f16.kld" --kl-divergence
run k4      $COMMON -ctk q4_0 -ctv f16 --kl-divergence-base "$D/base_f16.kld" --kl-divergence
vcgencmd get_throttled > "$L/throttled_after.txt"; touch "$L/DONE"; echo "ALL DONE"
