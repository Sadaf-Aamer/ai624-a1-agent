#!/usr/bin/env bash
# A1 live demo: start llama-server with the final-stack flags, measure cold start, then run demo.py.
# Usage: bash scripts/start_demo.sh [model.gguf] [--script scripts/demo_tasks.txt]
set -u
M="${1:-$HOME/models/Qwen3-1.7B-Q4_K_M-imat-generic.gguf}"; shift || true
FLAGS="-c 16384 -np 1 -t 3 -tb 4 -fa off -ctk q8_0 -ctv f16 --jinja --cache-ram 0"
cd ~/a1-agent && source .venv/bin/activate
export BFCL_ROOT=~/gorilla/berkeley-function-call-leaderboard
pgrep -f llama-server >/dev/null && { echo "llama-server already running - stop it first"; exit 1; }
echo "model: $M ($(du -h "$M" | cut -f1))"; echo "server flags: $FLAGS"
T0=$(date +%s.%N)
~/llama.cpp/build/bin/llama-server -m "$M" $FLAGS --host 127.0.0.1 --port 8080 > /tmp/demo_server.log 2>&1 & SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
until curl -sf http://127.0.0.1:8080/health >/dev/null; do sleep 0.2; kill -0 $SRV 2>/dev/null || { echo "server failed, see /tmp/demo_server.log"; exit 1; }; done
python3 -c "print(f'cold start: model loaded and server ready in {$(date +%s.%N)-$T0:.1f} s')"
python -u scripts/demo.py "$@"
