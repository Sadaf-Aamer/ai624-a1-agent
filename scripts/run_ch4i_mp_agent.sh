#!/usr/bin/env bash
# Change 4i: Pi cost on the C4 config of MP-8, MP-4K, Q4_0+imatrix, MP-4 - identical to ch4d/ch4e except the model
# file (run_ch3c_agent.sh, same 3 tasks, max_model_calls 0), then TTFC cold+warm on t111.
set -u
TASKS=multi_turn_long_context_101,multi_turn_long_context_111,multi_turn_long_context_149
CL="--cache-prompt --history-reasoning drop"
cd ~/a1-agent
pgrep -f "llama-server|llama-perplexity|llama-bench|llama-quantize" >/dev/null && { echo "another llama process running - abort"; exit 1; }
for X in "MP8|75c1034f1cc6575a87c695e4b1cd2140c07b5ef63a7378c2ed94b3ececc7195f" "MP4K|f31fa5b17989c13c1559d6632f68a8f2577dba5b7ddc995cbc2d390d6757ec9a" "Q4_0-imat-generic|b812d0d6e681ce5f7d0b53a151f3753b6bd21f1a0d44d60dab84105daed0475e" "MP4|765f1d94722971460d2f45aba6aed3c653149c4b198a0467f29e0e5de656f1ea"; do
  N=${X%%|*}; WANT=${X#*|}; M=~/models/Qwen3-1.7B-$N.gguf; n=$(echo $N | tr 'A-Z' 'a-z')
  [ "$(sha256sum $M | cut -d' ' -f1)" = "$WANT" ] || { echo "$N SHA mismatch - abort"; exit 1; }
  echo "$(date) START agent $N"
  bash scripts/run_ch3c_agent.sh $M ch4i_${n}_t101_t111_t149 0 "$TASKS" "$CL" || { echo "agent run $N failed"; exit 1; }
  for MODE in cold warm; do
    echo "$(date) START ttfc $MODE $N"
    bash scripts/ttfc_cfg.sh $M ttfc_c4_${n}_${MODE}_t111 $MODE multi_turn_long_context_111 "-t 3 -tb 4 -fa off" "$CL"
  done
done
touch logs/ch4i_DONE; echo "$(date) ALL DONE"
