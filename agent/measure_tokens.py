"""Exact session length of each task, in Qwen3 tokens.

Replays every task's ground truth (no model generation), renders the conversation with the
model's own chat template via llama-server's /apply-template, and counts tokens with /tokenize.
Any llama-server running the same GGUF family works (the laptop dev server is fine: the
tokenizer is identical across BF16/F16/Q8_0 files).

  python -m agent.measure_tokens --server http://127.0.0.1:8080 --suite all
"""
from __future__ import annotations

import argparse
import json
import urllib.request

from agent.bfcl_env import BFCLEnv, load_tasks, openai_tools, parse_call_string, task_split


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read().decode("utf-8"))


def count_tokens(server: str, messages: list[dict], tools: list[dict]) -> int:
    prompt = _post(server + "/apply-template", {"messages": messages, "tools": tools,
                                                "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
    return len(_post(server + "/tokenize", {"content": prompt})["tokens"])


def replay(task: dict) -> tuple[list[list[dict]], list[dict]]:
    """Conversation snapshots after each turn, built from the ground-truth calls and real tool outputs."""
    env = BFCLEnv(task)
    tools = openai_tools(task["involved_classes"], task.get("excluded_function", []))
    order = {t["function"]["name"]: list(t["function"]["parameters"].get("properties", {})) for t in tools}
    messages, snapshots, n = [], [], 0
    for user_msgs, calls in zip(task["question"], task["ground_truth"]):
        messages += user_msgs
        if calls:
            tool_calls = []
            for call in calls:
                name, args = parse_call_string(call, order.get(call.split("(", 1)[0]))
                n += 1
                tool_calls.append({"id": f"c{n}", "type": "function",
                                   "function": {"name": name, "arguments": json.dumps(args)}})
            messages.append({"role": "assistant", "content": "", "tool_calls": tool_calls})
            for tc in tool_calls:
                args = json.loads(tc["function"]["arguments"])
                messages.append({"role": "tool", "tool_call_id": tc["id"],
                                 "content": env.execute(tc["function"]["name"], args)})
        messages.append({"role": "assistant", "content": "Done."})
        snapshots.append(list(messages))
    return snapshots, tools


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://127.0.0.1:8080")
    p.add_argument("--suite", default="all", choices=["bfcl", "custom", "all"])
    p.add_argument("--out", default="results/token_lengths.jsonl")
    a = p.parse_args()
    rows = []
    for task in load_tasks(suite=a.suite):
        snapshots, tools = replay(task)
        per_turn = [count_tokens(a.server, s, tools) for s in snapshots]
        row = {"task_id": task["id"], "split": task_split(task), "early_detail": task.get("early_detail", False),
               "turns": len(per_turn), "tokens_after_each_turn": per_turn, "final_tokens": per_turn[-1]}
        rows.append(row)
        print(f"{row['task_id']:36s} {row['split']:4s} turns={row['turns']} final={row['final_tokens']:6d} "
              f"{'EARLY-DETAIL' if row['early_detail'] else ''}")
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
