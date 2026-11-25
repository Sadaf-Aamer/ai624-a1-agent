"""Per-turn accuracy (spec: "use per-turn accuracy for call accuracy").

Two definitions are reported side by side:

* free-running (this module): the session is run normally; afterwards every turn is scored
  with BFCL's own per-turn checks (backend state + call responses must match the ground
  truth after that turn), WITHOUT stopping at the first failed turn. Once a turn goes wrong
  the model's backend state usually differs from the ground truth, so later turns tend to
  fail as well; we therefore also report how many turns passed before the first failure.
  A session passes all its turns <=> BFCL's multi_turn_checker marks it valid (asserted in
  the self-test).

* teacher-forced (agent/teacher_forced.py): each turn is attempted with the correct
  history in context and scored on its own.

Rescore an existing run directory (no model needed, works on v3 logs):
  python -m agent.per_turn --run results/<run_name>
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from agent.bfcl_env import bfcl_root, load_tasks

SCORER_VERSION = "per_turn_v1"
_PLACEHOLDER = re.compile(r"<[^<>]{1,40}>")  # e.g. symbol='<symbol>'
_counter = itertools.count()


def score_turns(task: dict, decoded: list[list[list[str]]], ground_truth: list[list[str]] | None = None,
                completed: list[bool] | None = None) -> dict:
    """Free-running per-turn scoring.

    decoded[turn][step] = list of call strings (BFCL format) the model issued in that step.
    completed[turn] = False marks turns the session never finished (e.g. stopped by
    --max-model-calls); they are reported as not_reached and left out of the accuracy.
    Turns whose ground truth is empty are not scored (BFCL skips them as well).
    """
    bfcl_root()
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import response_checker, state_checker
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (execute_multi_turn_func_call,
                                                                         is_empty_execute_response)
    gt = ground_truth if ground_truth is not None else task["ground_truth"]
    decoded = list(decoded) + [[] for _ in range(len(gt) - len(decoded))]
    completed = completed or [True] * len(gt)
    long_context = "long_context" in task["id"] or "composite" in task["id"]
    name = f"a1turn{next(_counter)}_{os.getpid()}"  # BFCL caches backend instances in globals() by name
    common = dict(initial_config=task["initial_config"], involved_classes=task["involved_classes"],
                  test_entry_id=task["id"], long_context=long_context, is_evaL_run=True)

    per_turn, all_model_results = [], []
    for t, gt_calls in enumerate(gt):
        model_steps = decoded[t]
        model_instances = None
        for step_calls in model_steps:
            res, model_instances = execute_multi_turn_func_call(func_call_list=step_calls, model_name=name, **common)
            all_model_results.extend(res)
        if model_instances is None:  # no calls this turn: still fetch the (persistent) model instances
            _, model_instances = execute_multi_turn_func_call(func_call_list=[], model_name=name, **common)
        gt_results, gt_instances = execute_multi_turn_func_call(func_call_list=gt_calls,
                                                                model_name=name + "_ground_truth", **common)
        rec = {"turn": t, "n_gt_calls": len(gt_calls), "n_model_calls": sum(len(s) for s in model_steps)}
        if not completed[t]:
            rec.update(status="not_reached")
        elif not gt_calls:
            rec.update(status="not_scored")
        elif not model_steps or is_empty_execute_response(model_steps):
            rec.update(status="fail", error_type="multi_turn:empty_turn_model_response")
        else:
            verdict = state_checker(model_instances, gt_instances)
            if verdict["valid"]:
                verdict = response_checker(all_model_results, gt_results, t)
            rec.update(status="pass" if verdict["valid"] else "fail", error_type=verdict.get("error_type"))
        per_turn.append(rec)

    scored = [r for r in per_turn if r["status"] in ("pass", "fail")]
    passed = sum(r["status"] == "pass" for r in scored)
    first_fail = next((i for i, r in enumerate(scored) if r["status"] == "fail"), len(scored))
    return {
        "scorer": SCORER_VERSION,
        "turns_total": len(gt),
        "turns_scored": len(scored),
        "turns_passed": passed,
        "turn_accuracy": round(passed / len(scored), 4) if scored else None,
        "turns_before_first_failure": first_fail,
        "turns_not_reached": sum(r["status"] == "not_reached" for r in per_turn),
        "all_turns_passed": bool(scored) and passed == len(scored) and len(scored) == sum(
            1 for g in gt if g),
        "per_turn": per_turn,
    }


def call_diagnostics(decoded: list[list[list[str]]]) -> dict:
    """Counts for the questions sent to the TA: placeholder arguments and parallel calls."""
    calls = [c for turn in decoded for step in turn for c in step]
    return {
        "placeholder_calls": sum(bool(_PLACEHOLDER.search(c)) for c in calls),
        "multi_call_steps": sum(len(step) > 1 for turn in decoded for step in turn),
        "steps_with_calls": sum(1 for turn in decoded for step in turn if step),
    }


# ---------------------------------------------------------------- rescoring saved runs
def decoded_from_steps(step_records: list[dict], n_turns: int, max_steps: int = 20):
    """Rebuild decoded[turn][step] and per-turn completion from a run's steps.jsonl records."""
    by_turn = defaultdict(list)
    for r in step_records:
        by_turn[r["turn"]].append(r)
    decoded, completed, hit_length = [], [], []
    for t in range(n_turns):
        recs = sorted(by_turn.get(t, []), key=lambda r: r["step"])
        decoded.append([r.get("calls") or [] for r in recs if r.get("finish") == "tool_calls"])
        completed.append(bool(recs) and (recs[-1].get("finish") == "text" or len(recs) >= max_steps))
        hit_length.append(any(r.get("finish_reason") == "length" for r in recs))
    return decoded, completed, hit_length


def rescore_run(run_dir: Path) -> list[dict]:
    steps = [json.loads(l) for l in open(run_dir / "steps.jsonl", encoding="utf-8") if l.strip()]
    sessions = [json.loads(l) for l in open(run_dir / "sessions.jsonl", encoding="utf-8") if l.strip()]
    tasks = {t["id"]: t for t in load_tasks(suite="all")}
    by_task = defaultdict(list)
    for r in steps:
        by_task[r["task_id"]].append(r)
    rows = []
    for s in sessions:
        task = tasks[s["task_id"]]
        decoded, completed, hit_length = decoded_from_steps(by_task[s["task_id"]], len(task["question"]))
        res = score_turns(task, decoded, completed=completed)
        for rec, hl in zip(res["per_turn"], hit_length):
            rec["hit_max_tokens"] = hl
        rows.append({"task_id": s["task_id"], "session_success": s["success"],
                     "session_error_type": s.get("error_type"), **res, **call_diagnostics(decoded)})
    return rows


def summarize(rows: list[dict]) -> dict:
    scored = sum(r["turns_scored"] for r in rows)
    passed = sum(r["turns_passed"] for r in rows)
    accs = [r["turn_accuracy"] for r in rows if r["turn_accuracy"] is not None]
    return {
        "sessions": len(rows),
        "session_success": sum(bool(r["session_success"]) for r in rows),
        "turns_scored": scored,
        "turns_passed": passed,
        "turn_accuracy_micro": round(passed / scored, 4) if scored else None,   # all turns pooled
        "turn_accuracy_macro": round(sum(accs) / len(accs), 4) if accs else None,  # mean over sessions
        "mean_turns_before_first_failure": round(
            sum(r["turns_before_first_failure"] for r in rows) / len(rows), 2) if rows else None,
        "turns_not_reached": sum(r["turns_not_reached"] for r in rows),
        "placeholder_calls": sum(r["placeholder_calls"] for r in rows),
        "multi_call_steps": sum(r["multi_call_steps"] for r in rows),
        "steps_with_calls": sum(r["steps_with_calls"] for r in rows),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Free-running per-turn accuracy for a finished run directory.")
    p.add_argument("--run", required=True, help="run directory containing steps.jsonl and sessions.jsonl")
    a = p.parse_args()
    run_dir = Path(a.run)
    rows = rescore_run(run_dir)
    with open(run_dir / "per_turn.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summary = {"scorer": SCORER_VERSION, **summarize(rows)}
    (run_dir / "per_turn_summary.json").write_text(json.dumps(summary, indent=2))
    for r in rows:
        print(f"{r['task_id']}: session={'PASS' if r['session_success'] else 'fail'} "
              f"turns {r['turns_passed']}/{r['turns_scored']} first_fail_after={r['turns_before_first_failure']} "
              f"not_reached={r['turns_not_reached']} placeholders={r['placeholder_calls']}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
