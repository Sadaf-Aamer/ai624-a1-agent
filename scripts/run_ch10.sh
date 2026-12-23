#!/usr/bin/env bash
set -u
cd ~/a1-agent
Q=~/models/qwen3-1.7b-awq-rec-Q4_K_M.gguf
CL="--cache-prompt --history-reasoning drop --trim-tool-output --system-prompt scripts/c8_system_prompt.txt --sequential-calls"
echo "$(date) START C10 agent"
bash scripts/run_ch5_agent.sh $Q ch10_agent_t101_t111_t149 0 multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_149 "$CL" || echo "FAIL agent"
for MODE in cold warm; do echo "$(date) START ttfc_$MODE"
  bash scripts/ttfc_cfg.sh $Q ttfc_ch10_${MODE}_t111 $MODE multi_turn_long_context_111 "-t 3 -tb 4 -fa off -ctk q8_0 -ctv f16" "$CL"; done
echo "$(date) ALL DONE"
