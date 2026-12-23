#!/usr/bin/env bash
# A1 live demo (web) on the FINAL stack (C10): AWQ Q4_K_M + K q8_0 + prompt cache + history drop + filter
# + system prompt + sequential calls. Measures cold start, runs a warm-up turn and checks that
# "New session" keeps the prompt cache (--selftest, ~3-4 min), then serves the UI on 127.0.0.1:7860.
# Open from the laptop:  ssh -L 7860:127.0.0.1:7860 group10@100.114.245.116   then  http://localhost:7860
# Usage: bash scripts/start_demo_web.sh [model.gguf]      (COLD=0 to skip evicting the model from the page cache)
set -u
M="${1:-$HOME/models/qwen3-1.7b-awq-rec-Q4_K_M.gguf}"
FLAGS="-c 16384 -np 1 -t 3 -tb 4 -fa off -ctk q8_0 -ctv f16 --jinja --cache-ram 0"
cd ~/a1-agent && source .venv/bin/activate
export BFCL_ROOT=~/gorilla/berkeley-function-call-leaderboard
pgrep -f build/bin/llama-server >/dev/null && { echo "llama-server already running - stop it first"; exit 1; }
[ -f scripts/c8_system_prompt.txt ] || { echo "missing scripts/c8_system_prompt.txt"; exit 1; }
echo "model: $M ($(du -h "$M" | cut -f1)) | sha256 $(sha256sum "$M" | cut -c1-8)… | flags: $FLAGS"
[ "${COLD:-1}" = 1 ] && dd if="$M" iflag=nocache count=0 status=none && echo "model evicted from page cache (cold start)"
T0=$(date +%s.%N)
~/llama.cpp/build/bin/llama-server -m "$M" $FLAGS --host 127.0.0.1 --port 8080 > /tmp/demo_server.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
until curl -sf http://127.0.0.1:8080/health >/dev/null; do sleep 0.2; kill -0 $SRV 2>/dev/null || { echo "server failed, see /tmp/demo_server.log"; exit 1; }; done
COLD_S=$(python3 -c "print(f'{$(date +%s.%N)-$T0:.1f} s')"); echo "cold start: server ready in $COLD_S"
DEMO_SRV_PID=$SRV DEMO_MODEL="$(basename "$M") ($(du -h "$M" | cut -f1))" DEMO_COLD="$COLD_S" \
  python -u scripts/demo_web.py --system-prompt scripts/c8_system_prompt.txt --sequential-calls --selftest
