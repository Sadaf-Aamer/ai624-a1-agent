"""Task 7 (context management): filter large tool outputs before they enter the model's context.
Default OFF. Flags: --trim-tool-output, --trim-max-items N (10), --trim-max-chars N (300).
Only the text the MODEL sees is shortened; backend state and the checker are untouched.
Usage (repo root):  python scripts/patch_task7_trim.py
"""
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "agent" / "run_session.py"
src = P.read_text(encoding="utf-8")
MARK = "# --- Task 7: tool-output filter ---"
if MARK in src:
    print("already patched:", P); raise SystemExit(0)

def rep(old, new, count=1):
    global src
    assert src.count(old) == count, f"anchor not found exactly {count}x: {old[:60]!r}"
    src = src.replace(old, new)

rep('HISTORY_REASONING = "keep"  # set from --history-reasoning (Change 3b)\n',
'''HISTORY_REASONING = "keep"  # set from --history-reasoning (Change 3b)

''' + MARK + '''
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
''')

rep('            step_calls, n_valid, tool_s, problems = [], 0, 0.0, []\n',
    '            step_calls, n_valid, tool_s, problems = [], 0, 0.0, []\n            chars_raw = chars_sent = 0\n')
rep('                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": output})\n',
'''                sent = trim_tool_output(output)
                chars_raw += len(output); chars_sent += len(sent)
                messages.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": sent})
''')
rep('                       tool_s=round(tool_s, 4), calls=step_calls, invalid=problems)\n',
    '                       tool_s=round(tool_s, 4), calls=step_calls, invalid=problems,\n'
    '                       tool_chars_raw=chars_raw, tool_chars_sent=chars_sent)\n')

rep('''    a = p.parse_args()
    globals()["HISTORY_REASONING"] = a.history_reasoning
''', '''    p.add_argument("--trim-tool-output", action="store_true", help="Task 7: shorten long tool outputs for the model")
    p.add_argument("--trim-max-items", type=int, default=10, help="keep the first N items of any list")
    p.add_argument("--trim-max-chars", type=int, default=300, help="keep the first N characters of any string")
    a = p.parse_args()
    globals()["HISTORY_REASONING"] = a.history_reasoning
    TRIM.update(on=a.trim_tool_output, max_items=a.trim_max_items, max_chars=a.trim_max_chars)
    print("trim_tool_output =", TRIM, flush=True)
''')
rep('''        "agent_git_commit": _git_commit(), "bfcl_filler_patch": bfcl_patch_status()}, indent=2))''',
'''        "agent_git_commit": _git_commit(), "bfcl_filler_patch": bfcl_patch_status(),
        "history_reasoning": a.history_reasoning, "trim_tool_output": dict(TRIM)}, indent=2))''')

P.write_text(src, encoding="utf-8")
print("patched:", P)
