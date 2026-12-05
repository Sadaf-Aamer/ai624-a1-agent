#!/usr/bin/env bash
# Cold + warm time to first call for lineage configs C1-C5 (same method as baseline ttfc.sh), task t111.
set -u; S=~/a1-agent/scripts/ttfc_cfg.sh; T=multi_turn_long_context_111
F16=~/models/Qwen3-1.7B-F16.gguf; Q4=~/models/Qwen3-1.7B-Q4_K_M-imat-generic.gguf; CL="--cache-prompt --history-reasoning drop"
for MODE in cold warm; do
  bash $S $F16 ttfc_c1_f16_${MODE}_t111 $MODE $T "-t 4" ""
  bash $S $F16 ttfc_c2_f16_${MODE}_t111 $MODE $T "-t 3 -tb 4 -fa on" ""
  bash $S $F16 ttfc_c3_f16_${MODE}_t111 $MODE $T "-t 3 -tb 4 -fa off" "$CL"
  bash $S $Q4  ttfc_c4_q4km_${MODE}_t111 $MODE $T "-t 3 -tb 4 -fa off" "$CL"
  bash $S $Q4  ttfc_c5_kq8_${MODE}_t111 $MODE $T "-t 3 -tb 4 -fa off -ctk q8_0 -ctv f16" "$CL"
done
touch ~/a1-agent/logs/ttfc_c1_c5_DONE; echo ALL DONE
