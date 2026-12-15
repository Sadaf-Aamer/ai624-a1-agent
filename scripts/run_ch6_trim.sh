#!/usr/bin/env bash
# Change 6 (Task 7): C5 + tool-output filter (--trim-tool-output, 10 items / 300 chars). Identical to ch5c except the client flag.
set -u
M=~/models/Qwen3-1.7B-Q4_K_M-imat-generic.gguf
WANT=$(grep -m1 "Qwen3-1.7B-Q4_K_M-imat-generic.gguf$" logs/ch5c_q4km_imatgen_kq8_t101_t111_t149/env.txt | cut -d' ' -f1)
TASKS=multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_149
CL="--cache-prompt --history-reasoning drop --trim-tool-output"
cd ~/a1-agent
pgrep -f llama-server >/dev/null && { echo "llama-server already running - abort"; exit 1; }
[ -n "$WANT" ] && [ "$(sha256sum $M | cut -d' ' -f1)" = "$WANT" ] || { echo "model SHA mismatch vs ch5c - abort"; exit 1; }
echo "$(date) START ch6 agent (SHA ok)"
bash scripts/run_ch5_agent.sh $M ch6_q4km_c5_trim_t101_t111_t149 0 "$TASKS" "$CL" || { echo "agent run failed"; exit 1; }
touch logs/ch6_trim_DONE; echo "$(date) ALL DONE"
