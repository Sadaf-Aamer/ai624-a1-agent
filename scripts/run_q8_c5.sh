#!/usr/bin/env bash
# Change 5e: Q8_0 + K-cache q8_0 (C5 config on Q8_0) (Pi cost) - identical to ch5c except the model file. Then TTFC cold+warm on t111.
# Usage: run_q8_c4.sh <max_model_calls>   (must equal the value used for ch4d)
set -u
MAXC="$1"; [[ "$MAXC" =~ ^[0-9]+$ ]] || { echo "max_model_calls must be a number"; exit 1; }
Q8=~/models/Qwen3-1.7B-Q8_0.gguf
WANT=674c649e75de6785e7d3551a5b32a213ee1b39c80cd28cf4a2276d5829c7570a
TASKS=multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_149
CL="--cache-prompt --history-reasoning drop"
cd ~/a1-agent
pgrep -f llama-server >/dev/null && { echo "llama-server already running - abort"; exit 1; }
[ "$(sha256sum $Q8 | cut -d' ' -f1)" = "$WANT" ] || { echo "Q8_0 SHA mismatch - abort"; exit 1; }
echo "$(date) START agent"
bash scripts/run_ch5_agent.sh $Q8 ch5e_q8_0_kq8_t101_t111_t149 "$MAXC" "$TASKS" "$CL" || { echo "agent run failed"; exit 1; }
for MODE in cold warm; do
  echo "$(date) START ttfc $MODE"
  bash scripts/ttfc_cfg.sh $Q8 ttfc_c5_q8_0_kq8_${MODE}_t111 $MODE multi_turn_long_context_111 "-t 3 -tb 4 -fa off -ctk q8_0 -ctv f16" "$CL"
done
touch logs/q8_c5_DONE; echo "$(date) ALL DONE"
