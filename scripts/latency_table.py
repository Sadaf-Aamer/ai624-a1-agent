"""Per-turn latency breakdown from a run's steps.jsonl (spec Task 3: per-turn and per-session wall-clock time).

Per-turn latency (spec): tool output available -> next call emitted. In our logs every model call's wall_s
is exactly that interval for calls that follow a tool output (step > 0), and "user message -> first
response" for step 0. Each call is split into prefill, decode and other (HTTP, template, sampling).

  python scripts/latency_table.py logs/baseB_bf16_full_t111/agent [more run dirs ...] > logs/latency_tables.md
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def fmt(x, nd=1):
    return "–" if x is None else f"{x:,.{nd}f}"


def report(run_dir: Path) -> str:
    steps = [json.loads(l) for l in open(run_dir / "steps.jsonl", encoding="utf-8") if l.strip()]
    out = [f"## {run_dir.parent.name if run_dir.name == 'agent' else run_dir.name}", "",
           "### Per model call", "",
           "| Task | Turn | Step | Context (tokens) | New tokens | Prefill (s) | Decode tokens | Decode (s) | "
           "Other (s) | Call wall (s) | Tool (s) | Result |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    turns = defaultdict(list)
    for r in steps:
        if r.get("finish") == "error":
            continue
        pre = (r.get("prefill_ms") or 0) / 1000
        dec = (r.get("decode_ms") or 0) / 1000
        wall = r.get("wall_s") or 0
        res = ", ".join(r.get("calls") or []) if r.get("finish") == "tool_calls" else "text answer"
        if r.get("finish_reason") == "length":
            res += " (hit max_tokens)"
        out.append(f"| {r['task_id'][-4:].lstrip('_')} | {r['turn']} | {r['step']} | {r.get('context_tokens', 0):,} | "
                   f"{r.get('prompt_new_tokens') or 0:,} | {fmt(pre)} | {r.get('decode_tokens') or 0:,} | {fmt(dec)} | "
                   f"{fmt(max(wall - pre - dec, 0))} | {fmt(wall)} | {fmt(r.get('tool_s') or 0, 3)} | {res[:60]} |")
        turns[(r["task_id"], r["turn"])].append((wall, pre, dec, r.get("tool_s") or 0, r["step"]))
    out += ["", "### Per turn", "",
            "| Task | Turn | Model calls | Prefill (s) | Decode (s) | Tool (s) | Turn total (s) | Turn total (min) | "
            "Mean per-call latency after a tool output (s) |",
            "|---|---|---|---|---|---|---|---|---|"]
    sessions = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
    for (task, turn), calls in sorted(turns.items()):
        wall = sum(c[0] for c in calls) + sum(c[3] for c in calls)
        pre, dec, tool = (sum(c[i] for c in calls) for i in (1, 2, 3))
        after_tool = [c[0] for c in calls if c[4] > 0]
        out.append(f"| {task[-4:].lstrip('_')} | {turn} | {len(calls)} | {fmt(pre)} | {fmt(dec)} | {fmt(tool, 3)} | "
                   f"{fmt(wall)} | {fmt(wall / 60)} | {fmt(sum(after_tool) / len(after_tool)) if after_tool else '–'} |")
        s = sessions[task]
        s[0] += len(calls); s[1] += pre; s[2] += dec; s[3] += tool; s[4] += wall
    out += ["", "### Per session", "",
            "| Task | Model calls | Prefill (s) | Decode (s) | Tool (s) | Model + tool time (h) | Prefill share |",
            "|---|---|---|---|---|---|---|"]
    for task, (n, pre, dec, tool, wall) in sessions.items():
        out.append(f"| {task[-4:].lstrip('_')} | {n} | {fmt(pre)} | {fmt(dec)} | {fmt(tool, 3)} | {fmt(wall / 3600, 2)} | "
                   f"{fmt(100 * pre / wall if wall else 0)}% |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print("# Per-turn latency breakdown\n")
    for d in sys.argv[1:]:
        print(report(Path(d)))
