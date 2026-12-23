#!/usr/bin/env python3
"""A1 live demo (spec Task 8): CLI chat over the final stack, on requests outside the trace set.

Uses exactly the measured pipeline: BFCL TradingBot + MessageAPI backends (long-context mode),
the same tool schemas, llama-server client (prompt caching, thinking on, Qwen3 sampling, seed 1234),
history-reasoning 'drop' (C3b) and the tool-output filter (C6). Prints every tool call, the (filtered)
tool output and the per-turn latency split into prefill / decode / tool.

  python demo.py                       # interactive: type requests, empty line or 'quit' to stop
  python demo.py --script demo_tasks.txt   # scripted (rehearsal / backup recording)
The backend starts from the initial state of a DEV-split scenario (never a test task); the requests are new.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import run_session as rs                      # noqa: E402
from agent.bfcl_env import BFCLEnv, load_tasks, openai_tools, task_split  # noqa: E402
from agent.llm_client import LLMError, LlamaServerClient  # noqa: E402

MAX_STEPS = 20


def pick_scenario(task_id: str | None) -> dict:
    tasks = load_tasks(suite="bfcl", split="dev")
    if task_id:
        t = next((t for t in tasks if t["id"] == task_id), None)
        if t is None:
            raise SystemExit(f"{task_id} is not a dev-split BFCL task")
        return t
    both = [t for t in tasks if set(t["involved_classes"]) == {"TradingBot", "MessageAPI"}]
    return (both or [t for t in tasks if "TradingBot" in t["involved_classes"]])[0]


def short(text: str, n: int = 240) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= n else text[:n] + f" ... (+{len(text) - n} chars)"


def run_turn(user_text, messages, env, tools, client, log):
    messages.append({"role": "user", "content": user_text})
    pre_ms = dec_ms = tool_s = 0.0
    calls_total = valid_total = 0
    t_turn = time.perf_counter()
    for step in range(MAX_STEPS):
        try:
            resp, wall = client.chat(messages, tools)
        except LLMError as exc:
            print(f"   !! server error: {exc}"); return
        msg = resp["choices"][0]["message"]; tm = resp.get("timings", {})
        reasoning = msg.get("reasoning_content") or ""
        pre_ms += tm.get("prompt_ms") or 0; dec_ms += tm.get("predicted_ms") or 0
        print(f"   [step {step}] prefill {tm.get('prompt_n', 0)} new tok ({(tm.get('prompt_ms') or 0)/1000:.1f}s, "
              f"{tm.get('cache_n', 0)} cached) | decode {tm.get('predicted_n', 0)} tok ({(tm.get('predicted_ms') or 0)/1000:.1f}s)"
              f" | thinking {len(reasoning)} chars")
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            messages.append(rs._assistant(msg, reasoning))
            print(f"\nAGENT: {msg.get('content') or '(no text)'}\n")
            break
        messages.append(rs._assistant(msg, reasoning, tool_calls))
        for tc in tool_calls:
            name = tc.get("function", {}).get("name", "")
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except (json.JSONDecodeError, KeyError, TypeError):
                args = None
            ok, reason = env.validate(name, args) if args is not None else (False, "arguments not valid JSON")
            calls_total += 1
            if ok:
                valid_total += 1
                t0 = time.perf_counter(); output = env.execute(name, args); tool_s += time.perf_counter() - t0
            else:
                output = f"Error: invalid tool call ({reason})"
            sent = rs.trim_tool_output(output)
            print(f"   -> CALL {name}({', '.join(f'{k}={v!r}' for k, v in (args or {}).items())})  [{'valid' if ok else 'INVALID'}]")
            print(f"      output ({len(output)} chars, {len(sent)} sent to model): {short(sent)}")
            messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": sent})
    total = time.perf_counter() - t_turn
    line = (f"   TURN LATENCY {total:.1f}s = prefill {pre_ms/1000:.1f}s + decode {dec_ms/1000:.1f}s + tool {tool_s:.3f}s"
            f" (+{max(total - pre_ms/1000 - dec_ms/1000 - tool_s, 0):.1f}s other) | calls {valid_total}/{calls_total} valid")
    print(line + "\n")
    log.write(json.dumps({"user": user_text, "turn_s": round(total, 2), "prefill_s": round(pre_ms/1000, 2),
                          "decode_s": round(dec_ms/1000, 2), "tool_s": round(tool_s, 4),
                          "calls": calls_total, "valid": valid_total}) + "\n"); log.flush()


def main():
    ap = argparse.ArgumentParser(description="A1 live demo over the final stack")
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--scenario", default=None, help="dev-split BFCL task id whose initial backend state is used")
    ap.add_argument("--script", default=None, help="file with one request per line (# = comment, blank = new session)")
    ap.add_argument("--log", default="demo_log.jsonl")
    a = ap.parse_args()
    rs.HISTORY_REASONING = "drop"                       # C3b
    rs.TRIM.update(on=True, max_items=10, max_chars=300)  # C6
    task = pick_scenario(a.scenario)
    assert task_split(task) == "dev"
    env = BFCLEnv(task, long_context=True)
    tools = openai_tools(task["involved_classes"], task.get("excluded_function", []))
    client = LlamaServerClient(a.server, cache_prompt=True, enable_thinking=True, max_tokens=2048)
    print(f"Scenario state from {task['id']} (dev split) | tools: {len(tools)} ({', '.join(task['involved_classes'])})"
          f" | filter on | thinking on\n")
    messages: list[dict] = []
    lines = Path(a.script).read_text(encoding="utf-8").splitlines() if a.script else None
    with open(a.log, "a", encoding="utf-8") as log:
        while True:
            if lines is not None:
                if not lines: break
                text = lines.pop(0).strip()
                if text.startswith("#"): continue
                if not text:
                    env = BFCLEnv(task, long_context=True); messages = []; print("--- new session ---\n"); continue
                print(f"USER: {text}")
            else:
                try:
                    text = input("USER: ").strip()
                except EOFError:
                    break
                if text.lower() in ("", "quit", "exit"): break
            run_turn(text, messages, env, tools, client, log)


if __name__ == "__main__":
    main()
