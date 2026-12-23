#!/usr/bin/env bash
# Waits for the B run (tmux ch7B) to end, then downloads C from Drive, checks SHA, runs C7 for prune4.
set -u
WANT=e0a1bebb0f94942a4e03d580b66e3267a7dbff5a2de2688e49d4ac8abeb85322
while tmux has-session -t ch7B 2>/dev/null; do sleep 60; done
echo "$(date) B finished - downloading C"
mkdir -p ~/models/prune_C && cd ~/models/prune_C
~/a1-agent/.venv/bin/gdown --folder "https://drive.google.com/drive/folders/1GM0Fsm_P9JWjEwBEveaa3MAY3ChfV8xb" -O . > download.log 2>&1
ls -l ~/models/prune_C
G=$(ls ~/models/prune_C/*.gguf | head -1); J=$(ls ~/models/prune_C/*.json 2>/dev/null | head -1)
[ -n "$G" ] || { echo "no gguf downloaded - stop"; exit 1; }
mv "$G" ~/models/qwen3-1.7b-prune4-rec-F16.gguf; [ -n "$J" ] && mv "$J" ~/models/qwen3-1.7b-prune4-rec_record.json
HAVE=$(sha256sum ~/models/qwen3-1.7b-prune4-rec-F16.gguf | cut -d' ' -f1); echo "C sha $HAVE"
[ "$HAVE" = "$WANT" ] || { echo "C SHA differs from Dec 15 run - stop, check record.json first"; exit 1; }
cd ~/a1-agent && bash scripts/run_ch7_prune.sh prune4 $WANT
