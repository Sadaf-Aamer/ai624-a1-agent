#!/usr/bin/env bash
# Read-only: count hw.csv logging gaps (>=10 s) per agent run; energy integration skips those gaps.
cd ~/a1-agent
for d in logs/ch2_agent_* logs/ch3*_t101_t111_t149 logs/ch4d_* logs/ch5c_*; do
  python3 - "$d" <<'PY'
import csv, sys
d = sys.argv[1]; R = list(csv.DictReader(open(f'{d}/hw.csv'))); t = [float(r['unix_ts']) for r in R]
g = [b - a for a, b in zip(t, t[1:]) if b - a >= 10]
print(f"{d.split('/')[-1]:45s} samples {len(R):6d}  gaps>=10s {len(g)}  lost_s {round(sum(g))}  span_h {(t[-1]-t[0])/3600:.2f}")
PY
done
