#!/usr/bin/env bash
# Change 5a: KV-cache quantization x flash attention on the kept C4 model (Q4_K_M + generic imatrix).
# decode -t 3 at d8192 and d14336; prefill -t 4 (512 tokens) at d8192. Logger core 0, cool <50 C, JSON + markers.
# A config the build rejects fails alone (rc != 0); the rest continue.
set -u
TAG=ch5_kv_bench; L=~/a1-agent/logs/$TAG; M=~/models/Qwen3-1.7B-Q4_K_M-imat-generic.gguf; B=~/llama.cpp/build/bin/llama-bench
[ -e "$L" ] && { echo "Run name $TAG already used"; exit 1; }
$B --help 2>&1 | grep -q -- "-ctk" || { echo "llama-bench has no -ctk option"; exit 1; }
mkdir -p "$L"; cd ~/llama.cpp
{ date; uname -r; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"; echo "agent $(git -C ~/a1-agent rev-parse --short HEAD)"
  echo "model $M"; sha256sum "$M"; echo "logger pinned to core 0"; uptime; free -m; } > "$L/env.txt"
vcgencmd get_throttled > "$L/throttled_before.txt"
taskset -c 0 ~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
trap 'kill $HW 2>/dev/null' EXIT
cool() { until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }
run() { cool; echo "$(date +%s.%N) START $1" >> "$L/markers.txt"
        $B "${@:2}" -o json > "$L/$1.json" 2> "$L/$1.err"; rc=$?
        echo "$(date +%s.%N) END $1 rc=$rc" >> "$L/markers.txt"; echo "finished $1 rc=$rc"; }
CFGS=("kvf16_faoff|-fa off -ctk f16 -ctv f16" "k8_faoff|-fa off -ctk q8_0 -ctv f16" "k4_faoff|-fa off -ctk q4_0 -ctv f16"
      "kvf16_faon|-fa on -ctk f16 -ctv f16" "k8v8_faon|-fa on -ctk q8_0 -ctv q8_0" "k8v4_faon|-fa on -ctk q8_0 -ctv q4_0"
      "k4v4_faon|-fa on -ctk q4_0 -ctv q4_0")
for c in "${CFGS[@]}"; do
  N=${c%%|*}; F=${c#*|}
  run ${N}_tg32_d8192  -m $M -t 3 -p 0 -n 32 -d 8192 -r 1 $F
  run ${N}_tg32_d14336 -m $M -t 3 -p 0 -n 32 -d 14336 -r 1 $F
  run ${N}_pp512_d8192 -m $M -t 4 -p 512 -n 0 -d 8192 -r 1 $F
done
vcgencmd get_throttled > "$L/throttled_after.txt"
echo DONE | tee "$L/DONE"
