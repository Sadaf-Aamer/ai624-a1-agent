"""Teacher-forced per-turn accuracy (host / Kaggle only - too slow for the Pi).

For every scored turn t of a task, the model gets the CORRECT history in context: the user
turns 0..t-1, the ground-truth calls of those turns (one assistant tool call per message, in
ground-truth order) and their real tool outputs from the long-context backends, which are
left in the ground-truth state. The model then handles turn t with the normal agent loop
and only turn t is scored, with the same BFCL checks as agent/per_turn.py.

Compared with free-running per-turn accuracy and session success, this separates
"the model cannot do this turn" from "an earlier mistake carried over" (spec Task 3: the gap
between single-turn accuracy and session success, with its cause tested by experiment).

Note: the history holds no final assistant text after each ground-truth turn (BFCL ground
truth has none), so the next user message follows the last tool output directly.

Each turn re-prefills the whole history: cost grows with turn index. Use --max-turns to
limit it, e.g. for a quick check.

  python -m agent.teacher_forced --server http://127.0.0.1:8080 --suite all --split test --run-name tf_bf16
  python -m agent.teacher_forced --oracle --suite all            # self-test: every turn must pass
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from agent.bfcl_env import BFCLEnv, bfcl_patch_status, load_tasks, openai_tools, parse_call_string, to_call_string
from agent.llm_client import LLMError, LlamaServerClient
from agent.per_turn import SCORER_VERSION, call_diagnostics, score_turns
from agent.run_session import MAX_STEPS_PER_TURN, OracleClient, _append, _assistant, _git_commit

_ids = itertools.count()


def gt_history(task: dict, env: BFCLEnv, upto: int, tools: list[dict]) -> list[dict]:
    """Messages for turns 0..upto-1 with ground-truth calls executed on env."""
    order = {t["function"]["name"]: list(t["function"]["parameters"].get("properties", {})) for t in tools}
    messages: list[dict] = []
    for t in range(upto):
        messages.extend(task["question"][t])
        for call in task["ground_truth"][t]:
            name, args = parse_call_string(call, order.get(call.split("(", 1)[0]))
            cid = f"gt{next(_ids)}"
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
            messages.append({"role": "tool", "tool_call_id": cid, "content": env.execute(name, args)})
    return messages


def run_turn(task: dict, turn: int, client, log_path: Path | None = None) -> dict:
    env = BFCLEnv(task)
    tools = openai_tools(task["involved_classes"], task.get("excluded_function", []))
    messages = gt_history(task, env, turn, tools)
    messages.extend(task["question"][turn])
    steps, model_steps, error = [], [], None
    t0 = time.perf_counter()
    for step_idx in range(MAX_STEPS_PER_TURN):
        rec = {"task_id": task["id"], "turn": turn, "step": step_idx, "mode": "teacher_forced"}
        try:
            resp, wall_s = client.chat(messages, tools)
        except LLMError as exc:
            error = str(exc)
            break
        choice = resp["choices"][0]
        msg = choice["message"]
        tm = resp.get("timings", {})
        reasoning = msg.get("reasoning_content") or ""
        rec.update(wall_s=round(wall_s, 3), prompt_new_tokens=tm.get("prompt_n"),
                   prompt_cached_tokens=tm.get("cache_n", 0),
                   context_tokens=(tm.get("prompt_n") or 0) + (tm.get("cache_n") or 0),
                   prefill_ms=tm.get("prompt_ms"), decode_tokens=tm.get("predicted_n"),
                   decode_ms=tm.get("predicted_ms"), finish_reason=choice.get("finish_reason"))
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            rec.update(finish="text", n_calls=0, n_valid=0)
            steps.append(rec)
            _append(log_path, rec)
            break
        messages.append(_assistant(msg, reasoning, tool_calls))
        step_calls, n_valid, problems = [], 0, []
        for tc in tool_calls:
            name = tc.get("function", {}).get("name", "")
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except (json.JSONDecodeError, KeyError, TypeError):
                args = None
            ok, reason = env.validate(name, args) if args is not None else (False, "arguments not valid JSON")
            if args is not None:
                step_calls.append(to_call_string(name, args))
            if ok:
                n_valid += 1
                output = env.execute(name, args)
            else:
                problems.append(f"{name}: {reason}")
                output = f"Error: invalid tool call ({reason})"
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": output})
        model_steps.append(step_calls)
        rec.update(finish="tool_calls", n_calls=len(tool_calls), n_valid=n_valid, calls=step_calls, invalid=problems)
        steps.append(rec)
        _append(log_path, rec)

    gt = task["ground_truth"][: turn + 1]
    decoded = [[list(g)] if g else [] for g in gt[:turn]] + [model_steps]
    scored = score_turns(task, decoded, ground_truth=gt)["per_turn"][turn]
    if error:
        scored = {**scored, "status": "error", "error_type": "llm_error"}
    n_calls = sum(s.get("n_calls", 0) for s in steps)
    return {
        "task_id": task["id"], "turn": turn, "scorer": SCORER_VERSION,
        "status": scored["status"], "error_type": scored.get("error_type"), "llm_error": error,
        "context_tokens_at_start": steps[0].get("context_tokens") if steps else None,
        "model_calls": len(steps), "tool_calls": n_calls,
        "valid_calls": sum(s.get("n_valid", 0) for s in steps),
        "hit_max_tokens": sum(1 for s in steps if s.get("finish_reason") == "length"),
        **call_diagnostics([model_steps]),
        "turn_wall_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Teacher-forced per-turn accuracy (host only).")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--tasks", default="all")
    p.add_argument("--suite", default="bfcl", choices=["bfcl", "custom", "all"])
    p.add_argument("--split", default="all", choices=["all", "test", "dev"])
    p.add_argument("--max-turns", type=int, default=0, help="score only the first N turns of each task (0 = all)")
    p.add_argument("--thinking", default="on", choices=["on", "off"])
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--run-name", default=time.strftime("tf_%Y%m%d_%H%M%S"))
    p.add_argument("--out", default="results")
    a = p.parse_args()

    tasks = load_tasks(suite=a.suite, split=a.split)
    if a.tasks != "all":
        wanted = set(a.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    out_dir = Path(a.out) / a.run_name
    if (out_dir / "turns.jsonl").exists():
        raise SystemExit(f"'{out_dir}' already has results; choose a new --run-name")
    out_dir.mkdir(parents=True, exist_ok=True)
    client = None if a.oracle else LlamaServerClient(a.server, enable_thinking=(a.thinking == "on"),
                                                     max_tokens=a.max_tokens)
    (out_dir / "config.json").write_text(json.dumps({
        "run_name": a.run_name, "mode": "teacher_forced", "server": a.server, "oracle": a.oracle,
        "client": client.config() if client else None, "suite": a.suite, "split": a.split,
        "max_turns": a.max_turns, "agent_git_commit": _git_commit(), "bfcl_filler_patch": bfcl_patch_status()},
        indent=2))
    rows = []
    for task in tasks:
        turns = [t for t, g in enumerate(task["ground_truth"]) if g]
        if a.max_turns:
            turns = turns[: a.max_turns]
        for t in turns:
            row = run_turn(task, t, client or OracleClient(task), log_path=out_dir / "steps.jsonl")
            _append(out_dir / "turns.jsonl", row)
            rows.append(row)
            print(f"{task['id']} turn {t}: {row['status']} {row['error_type'] or ''} "
                  f"ctx={row['context_tokens_at_start']} wall={row['turn_wall_s']}s")
    scored = [r for r in rows if r["status"] in ("pass", "fail")]
    summary = {"mode": "teacher_forced", "scorer": SCORER_VERSION, "turns_scored": len(scored),
               "turns_passed": sum(r["status"] == "pass" for r in scored),
               "turn_accuracy": round(sum(r["status"] == "pass" for r in scored) / len(scored), 4) if scored else None,
               "turns_errored": sum(r["status"] == "error" for r in rows),
               "placeholder_calls": sum(r["placeholder_calls"] for r in rows),
               "multi_call_steps": sum(r["multi_call_steps"] for r in rows)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
