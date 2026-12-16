"""C8 (accuracy): optional system prompt + one tool call per step. Apply AFTER patch_task7_trim.py.
Flags (default OFF): --system-prompt FILE, --sequential-calls. Designed on the dev split only."""
from pathlib import Path
P = Path(__file__).resolve().parent.parent / "agent" / "run_session.py"
src = P.read_text(encoding="utf-8")
MARK = "# --- C8: system prompt + sequential calls ---"
if MARK in src:
    print("already patched:", P); raise SystemExit(0)
assert "# --- Task 7: tool-output filter ---" in src, "apply patch_task7_trim.py first"
def rep(old, new):
    global src
    assert src.count(old) == 1, f"anchor not found exactly once: {old[:60]!r}"
    src = src.replace(old, new)
rep('HISTORY_REASONING = "keep"  # set from --history-reasoning (Change 3b)\n',
    'HISTORY_REASONING = "keep"  # set from --history-reasoning (Change 3b)\n'
    + MARK + '\nC8 = {"system_prompt": "", "sequential": False}  # set from --system-prompt / --sequential-calls\n')
rep('    messages: list[dict] = []\n',
    '    messages: list[dict] = [{"role": "system", "content": C8["system_prompt"]}] if C8["system_prompt"] else []\n')
rep('            tool_calls = msg.get("tool_calls") or []\n',
    '            tool_calls = msg.get("tool_calls") or []\n'
    '            calls_dropped = 0\n'
    '            if C8["sequential"] and len(tool_calls) > 1:\n'
    '                calls_dropped, tool_calls = len(tool_calls) - 1, tool_calls[:1]\n')
rep('                       tool_chars_raw=chars_raw, tool_chars_sent=chars_sent)\n',
    '                       tool_chars_raw=chars_raw, tool_chars_sent=chars_sent, calls_dropped=calls_dropped)\n')
rep('    a = p.parse_args()\n',
    '    p.add_argument("--system-prompt", default="", help="C8: file with a system prompt (empty = none)")\n'
    '    p.add_argument("--sequential-calls", action="store_true", help="C8: execute only the first tool call per step")\n'
    '    a = p.parse_args()\n')
rep('    globals()["HISTORY_REASONING"] = a.history_reasoning\n',
    '    globals()["HISTORY_REASONING"] = a.history_reasoning\n'
    '    C8.update(system_prompt=Path(a.system_prompt).read_text(encoding="utf-8").strip() if a.system_prompt else "",\n'
    '              sequential=a.sequential_calls)\n'
    '    print("c8 =", {"system_prompt_chars": len(C8["system_prompt"]), "sequential": C8["sequential"]}, flush=True)\n')
rep('"history_reasoning": a.history_reasoning, "trim_tool_output": dict(TRIM)}',
    '"history_reasoning": a.history_reasoning, "trim_tool_output": dict(TRIM), '
    '"system_prompt": C8["system_prompt"], "sequential_calls": C8["sequential"]}')
P.write_text(src, encoding="utf-8")
print("patched:", P)
