"""A1 agent loop + per-step logging.

One session = one BFCL task. For every user turn the agent repeatedly asks the model for
the next step; tool calls are validated, executed locally on the BFCL backend and their
outputs appended to the conversation; the turn ends when the model answers with text.
Every model call is logged (tokens, prefill/decode time, tool time, call validity) and the
finished session is scored with BFCL's official checker.

Examples
  # pipeline self-test, no model needed (replays ground truth; every task must pass)
  python -m agent.run_session --oracle --tasks all

  # one real session against llama-server, stateless baseline client
  python -m agent.run_session --server http://127.0.0.1:8080 --tasks multi_turn_long_context_100 --run-name baseline_bf16
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from agent.bfcl_env import (BFCLEnv, bfcl_patch_status, check_session, load_tasks, openai_tools,
                            parse_call_string, to_call_string)
from agent.llm_client import LLMError, LlamaServerClient

MAX_STEPS_PER_TURN = 20  # same limit BFCL uses


def run_session(task: dict, client, *, long_context: bool = True, log_path: Path | None = None,
                max_model_calls: int = 0) -> dict:
    """max_model_calls > 0 stops the session early (for very slow configs); it is then reported as truncated."""
    env = BFCLEnv(task, long_context=long_context)
    tools = openai_tools(task["involved_classes"], task.get("excluded_function", []))
    messages: list[dict] = [{"role": "system", "content": C8["system_prompt"]}] if C8["system_prompt"] else []
    decoded: list[list[list[str]]] = []
    steps: list[dict] = []
    failure = None
    t_session = time.perf_counter()

    for turn_idx, user_msgs in enumerate(task["question"]):
        messages.extend(user_msgs)
        turn_steps: list[list[str]] = []
        for step_idx in range(MAX_STEPS_PER_TURN):
            if max_model_calls and len(steps) >= max_model_calls:
                failure = {"error_type": "truncated", "error_message": f"stopped after {max_model_calls} model calls"}
                break
            rec = {"task_id": task["id"], "turn": turn_idx, "step": step_idx}
            try:
                resp, wall_s = client.chat(messages, tools)
            except LLMError as exc:
                failure = {"error_type": "llm_error", "error_message": str(exc)}
                rec.update(finish="error", error=str(exc))
                steps.append(rec)
                break
            choice = resp["choices"][0]
            msg = choice["message"]
            tm = resp.get("timings", {})
            reasoning = msg.get("reasoning_content") or ""
            rec.update(
                wall_s=round(wall_s, 3),
                prompt_new_tokens=tm.get("prompt_n"),            # tokens (re)processed this call
                prompt_cached_tokens=tm.get("cache_n", 0),       # tokens reused from the KV cache
                context_tokens=(tm.get("prompt_n") or 0) + (tm.get("cache_n") or 0),
                prefill_ms=tm.get("prompt_ms"),
                decode_tokens=tm.get("predicted_n"),
                decode_ms=tm.get("predicted_ms"),
                finish_reason=choice.get("finish_reason"),          # "length" = hit max_tokens
                reasoning_chars=len(reasoning),
                content_chars=len(msg.get("content") or ""),
            )
            tool_calls = msg.get("tool_calls") or []
            calls_dropped = 0
            if C8["sequential"] and len(tool_calls) > 1:
                calls_dropped, tool_calls = len(tool_calls) - 1, tool_calls[:1]
            if not tool_calls:  # text answer -> this user turn is finished
                messages.append(_assistant(msg, reasoning))
                rec.update(finish="text", n_calls=0, n_valid=0, tool_s=0.0)
                steps.append(rec)
                _append(log_path, rec)
                break

            messages.append(_assistant(msg, reasoning, tool_calls))
            step_calls, n_valid, tool_s, problems = [], 0, 0.0, []
            chars_raw = chars_sent = 0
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
                    t0 = time.perf_counter()
                    output = env.execute(name, args)
                    tool_s += time.perf_counter() - t0
                else:
                    problems.append(f"{name}: {reason}")
                    output = f"Error: invalid tool call ({reason})"
                sent = trim_tool_output(output)
                chars_raw += len(output); chars_sent += len(sent)
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": sent})
            turn_steps.append(step_calls)
            rec.update(finish="tool_calls", n_calls=len(tool_calls), n_valid=n_valid,
                       tool_s=round(tool_s, 4), calls=step_calls, invalid=problems,
                       tool_chars_raw=chars_raw, tool_chars_sent=chars_sent, calls_dropped=calls_dropped)
            steps.append(rec)
            _append(log_path, rec)
        else:
            failure = failure or {"error_type": "step_limit", "error_message": f"turn {turn_idx} hit {MAX_STEPS_PER_TURN} steps"}
        decoded.append(turn_steps)
        if failure and failure["error_type"] in ("llm_error", "truncated"):
            break

    while len(decoded) < len(task["question"]):  # turns never reached count as empty
        decoded.append([])
    verdict = failure if failure and failure["error_type"] in ("llm_error", "truncated") else check_session(task, decoded)
    n_calls = sum(s.get("n_calls", 0) for s in steps)
    n_valid = sum(s.get("n_valid", 0) for s in steps)
    summary = {
        "task_id": task["id"],
        "success": bool(verdict.get("valid")),
        "error_type": verdict.get("error_type"),
        "error_message": (verdict.get("error_message") or "")[:300],
        "turns": len(task["question"]),
        "model_calls": len(steps),
        "tool_calls": n_calls,
        "valid_calls": n_valid,
        "call_validity": round(n_valid / n_calls, 4) if n_calls else None,
        "max_context_tokens": max((s.get("context_tokens") or 0 for s in steps), default=0),
        "total_prefill_tokens": sum(s.get("prompt_new_tokens") or 0 for s in steps),
        "total_prefill_s": round(sum(s.get("prefill_ms") or 0 for s in steps) / 1000, 2),
        "total_decode_tokens": sum(s.get("decode_tokens") or 0 for s in steps),
        "total_decode_s": round(sum(s.get("decode_ms") or 0 for s in steps) / 1000, 2),
        "total_tool_s": round(sum(s.get("tool_s") or 0 for s in steps), 3),
        "time_to_first_call_s": steps[0].get("wall_s") if steps else None,
        "hit_max_tokens": sum(1 for s in steps if s.get("finish_reason") == "length"),
        "total_reasoning_chars": sum(s.get("reasoning_chars") or 0 for s in steps),
        "session_wall_s": round(time.perf_counter() - t_session, 2),
    }
    summary.update(_per_turn_fields(task, steps))  # v4: scoring only, the session above is unchanged
    return summary


def _per_turn_fields(task: dict, steps: list[dict]) -> dict:
    """Free-running per-turn accuracy + call diagnostics (see agent/per_turn.py)."""
    from agent.per_turn import call_diagnostics, decoded_from_steps, score_turns
    try:
        decoded, completed, _ = decoded_from_steps(steps, len(task["question"]))
        res = score_turns(task, decoded, completed=completed)
    except Exception as exc:  # never lose a (slow) session because of scoring
        return {"per_turn_error": str(exc)[:300]}
    keep = ("scorer", "turns_scored", "turns_passed", "turn_accuracy", "turns_before_first_failure",
            "turns_not_reached", "per_turn")
    return {**{k: res[k] for k in keep}, **call_diagnostics(decoded)}


HISTORY_REASONING = "keep"  # set from --history-reasoning (Change 3b)
# --- C8: system prompt + sequential calls ---
C8 = {"system_prompt": "", "sequential": False}  # set from --system-prompt / --sequential-calls

# --- Task 7: tool-output filter ---
TRIM = {"on": False, "max_items": 10, "max_chars": 300}  # set from --trim-tool-output (Task 7)


def _trim(obj):
    if isinstance(obj, list):
        n, k = len(obj), TRIM["max_items"]
        kept = [_trim(x) for x in obj[:k]]
        return kept + [f"... {n - k} more items omitted"] if n > k else kept
    if isinstance(obj, dict):
        return {key: _trim(val) for key, val in obj.items()}
    if isinstance(obj, str) and len(obj) > TRIM["max_chars"]:
        return obj[:TRIM["max_chars"]] + f"... [{len(obj) - TRIM['max_chars']} chars omitted]"
    return obj


def trim_tool_output(text: str) -> str:
    """Shorten a tool output for the model's context only (backend state is unchanged)."""
    if not TRIM["on"]:
        return text
    try:
        return json.dumps(_trim(json.loads(text)))
    except (json.JSONDecodeError, TypeError):
        limit = 4 * TRIM["max_chars"]
        return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} chars omitted]"


def _assistant(msg: dict, reasoning: str, tool_calls: list | None = None) -> dict:
    """Assistant turn as sent back to the server; reasoning is kept so the chat template can
    render it for the current turn (Qwen3's template drops it for earlier turns by itself)."""
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if reasoning and HISTORY_REASONING == "keep":
        out["reasoning_content"] = reasoning
    if tool_calls:
        out["tool_calls"] = tool_calls
    return out


def _git_commit() -> str | None:
    try:
        import subprocess
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=5).stdout.strip() or None
    except Exception:
        return None


def _append(path: Path | None, record: dict) -> None:
    if path is not None:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


class OracleClient:
    """Fake model that replays the ground-truth calls. Used to test the pipeline end to end."""

    def __init__(self, task: dict):
        self.truth = task["ground_truth"]
        self._ids = 0

    def chat(self, messages, tools):
        turn = sum(1 for m in messages if m["role"] == "user") - 1
        if messages[-1]["role"] == "tool" or not self.truth[turn]:
            return {"choices": [{"message": {"content": "Done."}}], "timings": {}}, 0.0
        order = {t["function"]["name"]: list(t["function"]["parameters"].get("properties", {}))
                 for t in tools}
        calls = []
        for call in self.truth[turn]:
            name = call.split("(", 1)[0]
            name, args = parse_call_string(call, order.get(name))
            self._ids += 1
            calls.append({"id": f"oracle{self._ids}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}})
        return {"choices": [{"message": {"content": "", "tool_calls": calls}}], "timings": {}}, 0.0


def main() -> None:
    p = argparse.ArgumentParser(description="Run A1 agent sessions on BFCL tasks.")
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--tasks", default="all", help="'all' or comma-separated task ids")
    p.add_argument("--suite", default="bfcl", choices=["bfcl", "custom", "all"],
                   help="bfcl = 33 BFCL tasks, custom = our long tasks, all = both")
    p.add_argument("--split", default="all", choices=["all", "test", "dev"], help="held-out split filter")
    p.add_argument("--limit", type=int, default=0, help="run at most N tasks (0 = no limit)")
    p.add_argument("--cache-prompt", action="store_true", help="let llama-server reuse the prompt prefix (NOT baseline)")
    p.add_argument("--thinking", default="on", choices=["on", "off"],
                   help="Qwen3 thinking mode (on = baseline, per TA guidance; off = ablation)")
    p.add_argument("--max-tokens", type=int, default=2048, help="cap on generated tokens per model call")
    p.add_argument("--max-model-calls", type=int, default=0, help="stop each session after N model calls (0 = no limit)")
    p.add_argument("--oracle", action="store_true", help="replay ground truth instead of calling a model")
    p.add_argument("--run-name", default=time.strftime("run_%Y%m%d_%H%M%S"))
    p.add_argument("--out", default="results")
    p.add_argument("--history-reasoning", default="keep", choices=["keep", "drop"],
                   help="keep: send past reasoning back (baseline); drop: never send it (stable prefix for caching)")
    p.add_argument("--trim-tool-output", action="store_true", help="Task 7: shorten long tool outputs for the model")
    p.add_argument("--trim-max-items", type=int, default=10, help="keep the first N items of any list")
    p.add_argument("--trim-max-chars", type=int, default=300, help="keep the first N characters of any string")
    p.add_argument("--system-prompt", default="", help="C8: file with a system prompt (empty = none)")
    p.add_argument("--sequential-calls", action="store_true", help="C8: execute only the first tool call per step")
    a = p.parse_args()
    globals()["HISTORY_REASONING"] = a.history_reasoning
    C8.update(system_prompt=Path(a.system_prompt).read_text(encoding="utf-8").strip() if a.system_prompt else "",
              sequential=a.sequential_calls)
    print("c8 =", {"system_prompt_chars": len(C8["system_prompt"]), "sequential": C8["sequential"]}, flush=True)
    TRIM.update(on=a.trim_tool_output, max_items=a.trim_max_items, max_chars=a.trim_max_chars)
    print("trim_tool_output =", TRIM, flush=True)
    print("history_reasoning =", a.history_reasoning, flush=True)

    tasks = load_tasks(suite=a.suite, split=a.split)
    if a.tasks != "all":
        wanted = set(a.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    if a.limit:
        tasks = tasks[: a.limit]
    out_dir = Path(a.out) / a.run_name
    if (out_dir / "sessions.jsonl").exists():
        raise SystemExit(f"'{out_dir}' already has results; choose a new --run-name (results are never mixed)")
    out_dir.mkdir(parents=True, exist_ok=True)
    client = None if a.oracle else LlamaServerClient(
        a.server, cache_prompt=a.cache_prompt, enable_thinking=(a.thinking == "on"), max_tokens=a.max_tokens)
    (out_dir / "config.json").write_text(json.dumps({
        "run_name": a.run_name, "server": a.server, "oracle": a.oracle,
        "client": client.config() if client else None, "n_tasks": len(tasks),
        "suite": a.suite, "split": a.split, "max_model_calls": a.max_model_calls,
        "agent_git_commit": _git_commit(), "bfcl_filler_patch": bfcl_patch_status(),
        "history_reasoning": a.history_reasoning, "trim_tool_output": dict(TRIM), "system_prompt": C8["system_prompt"], "sequential_calls": C8["sequential"]}, indent=2))

    print(f"{len(tasks)} task(s) -> {out_dir}")
    for task in tasks:
        summary = run_session(task, client or OracleClient(task), log_path=out_dir / "steps.jsonl",
                              max_model_calls=a.max_model_calls)
        _append(out_dir / "sessions.jsonl", summary)
        print(f"{summary['task_id']}: success={summary['success']} calls={summary['tool_calls']} "
              f"validity={summary['call_validity']} wall={summary['session_wall_s']}s "
              f"{summary['error_type'] or ''}")
    done = [json.loads(l) for l in open(out_dir / "sessions.jsonl", encoding="utf-8")]
    print(f"session success: {sum(s['success'] for s in done)}/{len(done)}")
    scored = sum(s.get("turns_scored", 0) for s in done)
    if scored:
        print(f"per-turn accuracy (free-running): {sum(s.get('turns_passed', 0) for s in done)}/{scored}")


if __name__ == "__main__":
    main()
