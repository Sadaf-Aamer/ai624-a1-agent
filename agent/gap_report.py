"""Single-turn vs. session gap (spec Task 3), from a normal run and a teacher-forced run on the same tasks.

Compares three accuracies and tests two candidate causes of the gap:
  H1 error propagation: if teacher-forced turn accuracy >> free-running turn accuracy, earlier mistakes
     carried over are a main cause (the free-running checker keeps the model's own, possibly wrong, state).
  H2 long context: if teacher-forced accuracy falls as the context at the start of the turn grows (or with
     turn index), the model itself gets worse deep into long sessions.
Also lists failure types and call diagnostics.

  python -m agent.gap_report --session-run results/host_bf16_test --tf-run results/tf_bf16_test > gap_bf16.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / b:.1f}%)" if b else "–"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--session-run", required=True, help="run dir from agent.run_session (v4, or rescored with agent.per_turn)")
    p.add_argument("--tf-run", required=True, help="run dir from agent.teacher_forced on the same tasks")
    a = p.parse_args()
    sess = _load(Path(a.session_run) / "sessions.jsonl")
    tf = [r for r in _load(Path(a.tf_run) / "turns.jsonl") if r["status"] in ("pass", "fail")]
    tasks = {s["task_id"] for s in sess} & {r["task_id"] for r in tf}
    sess = [s for s in sess if s["task_id"] in tasks]
    tf = [r for r in tf if r["task_id"] in tasks]

    fr_turns = [t for s in sess for t in s.get("per_turn", []) if t["status"] in ("pass", "fail")]
    fr_pass = sum(t["status"] == "pass" for t in fr_turns)
    tf_pass = sum(r["status"] == "pass" for r in tf)
    print(f"# Single-turn vs. session gap\n\nTasks compared: {len(tasks)} (same tasks in both runs)\n")
    print("| Metric | Result |\n|---|---|")
    print(f"| Session success | {_pct(sum(bool(s['success']) for s in sess), len(sess))} |")
    print(f"| Per-turn accuracy, free-running (model's own history) | {_pct(fr_pass, len(fr_turns))} |")
    print(f"| Per-turn accuracy, teacher-forced (correct history) | {_pct(tf_pass, len(tf))} |")
    print(f"| Turns passed before first failure (mean) | "
          f"{sum(s.get('turns_before_first_failure', 0) for s in sess) / max(len(sess), 1):.2f} |\n")

    # H1: same turns, both modes
    fr_map = {(s["task_id"], t["turn"]): t["status"] for s in sess for t in s.get("per_turn", [])}
    pairs = Counter()
    for r in tf:
        fr = fr_map.get((r["task_id"], r["turn"]))
        if fr in ("pass", "fail"):
            pairs[(r["status"], fr)] += 1
    print("## H1 · error propagation (same turns, both modes)\n")
    print("| Teacher-forced | Free-running | Turns |\n|---|---|---|")
    for k in [("pass", "pass"), ("pass", "fail"), ("fail", "pass"), ("fail", "fail")]:
        print(f"| {k[0]} | {k[1]} | {pairs[k]} |")
    print("\nTurns that pass with the correct history but fail in the real run (pass/fail row) are failures "
          "caused by earlier mistakes carried over.\n")

    # H2: teacher-forced accuracy by context at turn start and by turn index
    print("## H2 · long context (teacher-forced only, so no carried-over errors)\n")
    print("| Context at turn start (tokens) | Turns passed |\n|---|---|")
    buckets = defaultdict(lambda: [0, 0])
    for r in tf:
        ctx = r.get("context_tokens_at_start") or 0
        key = "< 4k" if ctx < 4000 else "4–8k" if ctx < 8000 else "8–12k" if ctx < 12000 else "≥ 12k"
        buckets[key][0] += r["status"] == "pass"; buckets[key][1] += 1
    for key in ["< 4k", "4–8k", "8–12k", "≥ 12k"]:
        if buckets[key][1]:
            print(f"| {key} | {_pct(*buckets[key])} |")
    print("\n| Turn index | Turns passed |\n|---|---|")
    by_turn = defaultdict(lambda: [0, 0])
    for r in tf:
        by_turn[r["turn"]][0] += r["status"] == "pass"; by_turn[r["turn"]][1] += 1
    for t in sorted(by_turn):
        print(f"| {t} | {_pct(*by_turn[t])} |")

    print("\n## Failure types and diagnostics\n")
    print("| Failure type (teacher-forced) | Turns |\n|---|---|")
    for k, v in Counter(r["error_type"] for r in tf if r["status"] == "fail").most_common():
        print(f"| {k} | {v} |")
    print(f"\nTeacher-forced turns: placeholder arguments {sum(r.get('placeholder_calls', 0) for r in tf)}, "
          f"steps with several calls {sum(r.get('multi_call_steps', 0) for r in tf)}, "
          f"calls that hit max_tokens {sum(r.get('hit_max_tokens', 0) for r in tf)}.")


if __name__ == "__main__":
    main()
