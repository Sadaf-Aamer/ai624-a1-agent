#!/usr/bin/env bash
set -euo pipefail
cd ~/models && mkdir -p awq_dl && cd awq_dl
gdown --folder "https://drive.google.com/drive/folders/1oVpEJUanRkSICoJxY-jBWCnbORY3QSSX" -O .
P=$(find . -name 'part_0*' | sort); N=$(echo "$P" | wc -l); echo "parts: $N"; [ "$N" -eq 8 ] || { echo "STOP: not 8 parts"; exit 1; }
cp "$(find . -name '*awq_record.json' | head -1)" ~/models/qwen3-1.7b-awq_record.json
OUT=~/models/qwen3-1.7b-awq-F16.gguf; : > "$OUT"
for f in $P; do cat "$f" >> "$OUT"; rm "$f"; echo "joined $f"; done
ls -l "$OUT"; SHA=$(sha256sum "$OUT" | cut -d' ' -f1); echo "sha256 $SHA"
grep -q "$SHA" ~/models/qwen3-1.7b-awq_record.json || { echo "STOP: SHA not in record"; cat ~/models/qwen3-1.7b-awq_record.json; exit 1; }
echo "SHA MATCHES RECORD - starting pipeline $(date)"
cd ~/a1-agent && bash scripts/run_ch7_prune.sh awq "$SHA"
echo "ALL DONE $(date)"
