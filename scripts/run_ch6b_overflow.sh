#!/usr/bin/env bash
# Change 6b: C6 (C5 + trim) on the 4 tasks that overflowed 16k with C5 on Kaggle (all 3 seeds).
set -u
M=~/models/Qwen3-1.7B-Q4_K_M-imat-generic.gguf
TASKS=multi_turn_long_context_117,multi_turn_long_context_135,multi_turn_long_context_c02,multi_turn_long_context_c05
CL="--cache-prompt --history-reasoning drop --trim-tool-output"
cd ~/a1-agent
pgrep -f llama-server >/dev/null && { echo "llama-server already running - abort"; exit 1; }
[ "$(sha256sum $M | cut -d' ' -f1)" = "effbcd3dad16766f1c79e3ab92b5301683979bd69686827e012d3461d57acb93" ] || { echo "SHA mismatch - abort"; exit 1; }
echo "$(date) START ch6b (SHA ok)"
bash scripts/run_ch5_agent.sh $M ch6b_q4km_c5_trim_overflow4 0 "$TASKS" "$CL" || { echo "agent run failed"; exit 1; }
touch logs/ch6b_DONE; echo "$(date) ALL DONE"
