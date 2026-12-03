#!/usr/bin/env bash
# Change 4c: imatrix calibration (own dev-split traces vs generic WikiText-2) + KL divergence vs F16 on held-out text.
set -u
TAG=ch4c_imatrix_kld; L=~/a1-agent/logs/$TAG; D=~/a1-agent/data/ch4c; M=~/models; B=~/llama.cpp/build/bin
[ -e "$L" ] && { echo "Run name $TAG already used"; exit 1; }
mkdir -p "$L" "$D"
export BFCL_ROOT=~/gorilla/berkeley-function-call-leaderboard
cd ~/a1-agent && source .venv/bin/activate
{ date; echo "llama.cpp $(git -C ~/llama.cpp rev-parse --short HEAD)"; echo "agent $(git -C ~/a1-agent rev-parse --short HEAD)"; df -h ~ | tail -1; free -m; } > "$L/env.txt"
taskset -c 0 ~/a1-agent/scripts/hw_log.sh "$L/hw.csv" 2 & HW=$!
SRV=""; trap 'kill $HW 2>/dev/null; [ -n "$SRV" ] && kill $SRV 2>/dev/null' EXIT
mark() { echo "$(date +%s.%N) $*" >> "$L/markers.txt"; echo "$*"; }
cool() { until [ "$(vcgencmd measure_temp | grep -oE '[0-9]+' | head -1)" -lt 50 ]; do sleep 10; done; }

# 1. own traces (dev split only, rendered with the model's chat template)
mark START dump
$B/llama-server -m $M/Qwen3-1.7B-Q4_0.gguf -c 2048 -np 1 --host 127.0.0.1 --port 8081 --jinja > "$L/template_server.log" 2>&1 & SRV=$!
until curl -sf http://127.0.0.1:8081/health >/dev/null; do sleep 0.5; kill -0 $SRV 2>/dev/null || { mark FAIL template_server; exit 1; }; done
python scripts/dump_dev_traces.py http://127.0.0.1:8081 "$D" > "$L/dump.log" 2>&1 || { mark FAIL dump; exit 1; }
kill $SRV; wait $SRV 2>/dev/null; SRV=""
mark END dump

# 2. generic text: WikiText-2 raw (URL from llama.cpp's own get-wikitext-2.sh)
W=~/llama.cpp/wikitext-2-raw
if [ ! -e $W/wiki.train.raw ]; then
  URL="https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"  # from llama.cpp scripts/get-wikitext-2.sh
  python3 - "$URL" > "$L/wikitext.log" 2>&1 <<'PY'
import sys, io, zipfile, urllib.request, os
url = sys.argv[1]; print("url", url)
data = urllib.request.urlopen(url, timeout=300).read()
zipfile.ZipFile(io.BytesIO(data)).extractall(os.path.expanduser("~/llama.cpp"))
print("ok", len(data))
PY
fi
[ -e $W/wiki.train.raw ] && [ -e $W/wiki.test.raw ] || { mark FAIL wikitext; exit 1; }
wc -c "$D/own_calib.txt" "$D/own_eval.txt" $W/wiki.train.raw $W/wiki.test.raw >> "$L/env.txt"
mark END data

# 3. importance matrices on F16 - identical settings, only the calibration text differs
for C in "own:$D/own_calib.txt" "generic:$W/wiki.train.raw"; do
  N=${C%%:*}; F=${C#*:}; cool; mark START imatrix_$N
  $B/llama-imatrix -m $M/Qwen3-1.7B-F16.gguf -f "$F" -o $M/imatrix_$N.gguf -c 512 --chunks 64 -t 4 > "$L/imatrix_$N.log" 2>&1 || { mark FAIL imatrix_$N; exit 1; }
  mark END imatrix_$N
done

# 4. quantize with each imatrix (BF16 source, as in 4a); never overwrite
for N in own generic; do for Q in Q4_K_M Q4_0; do
  OUT=$M/Qwen3-1.7B-$Q-imat-$N.gguf; [ -e "$OUT" ] && continue
  $B/llama-quantize --imatrix $M/imatrix_$N.gguf $M/Qwen3-1.7B-BF16.gguf "$OUT" $Q 4 > "$L/quantize_${Q}_imat_$N.log" 2>&1 || { mark FAIL quantize_${Q}_$N; exit 1; }
  sha256sum "$OUT" >> "$L/sha256.txt"; ls -l "$OUT" >> "$L/sizes.txt"
done; done
mark END quantize

# 5. KL divergence vs F16 on held-out text (own_eval pieces never used for calibration; wiki.test)
for E in "own:$D/own_eval.txt" "wiki:$W/wiki.test.raw"; do
  N=${E%%:*}; F=${E#*:}; BASE=$D/kld_base_$N.bin
  cool; mark START kldbase_$N
  $B/llama-perplexity -m $M/Qwen3-1.7B-F16.gguf -f "$F" -c 512 --chunks 20 -t 4 --kl-divergence-base "$BASE" > "$L/kldbase_$N.log" 2>&1 || { mark FAIL kldbase_$N; exit 1; }
  mark END kldbase_$N
  for Q in Q8_0 Q4_K_M Q4_0 Q4_K_M-imat-generic Q4_K_M-imat-own Q4_0-imat-generic Q4_0-imat-own; do
    cool; mark START kld_${N}_$Q
    $B/llama-perplexity -m $M/Qwen3-1.7B-$Q.gguf -c 512 --chunks 20 -t 4 --kl-divergence-base "$BASE" --kl-divergence > "$L/kld_${N}_$Q.log" 2>&1
    mark END kld_${N}_$Q rc=$?
  done
done
echo DONE | tee "$L/DONE"
