"""Change 3b: add --history-reasoning {keep,drop} to agent/run_session.py.
keep (default) = current behaviour: reasoning_content sent back; Qwen3 template drops it for earlier turns.
drop = never send past reasoning -> prompt prefix stays identical across calls (prompt-cache friendly).
Idempotent: refuses to patch twice; asserts every anchor is found exactly once."""
import pathlib, re, sys
p = pathlib.Path.home() / "a1-agent/agent/run_session.py"
s = p.read_text()
if "HISTORY_REASONING" in s:
    sys.exit("already patched - nothing done")
old = '    if reasoning:\n        out["reasoning_content"] = reasoning\n'
assert s.count(old) == 1, "anchor 1 (reasoning block in _assistant) not found exactly once"
s = s.replace(old, '    if reasoning and HISTORY_REASONING == "keep":\n        out["reasoning_content"] = reasoning\n')
assert s.count("def _assistant(") == 1, "anchor 2 (_assistant) not found exactly once"
s = s.replace("def _assistant(", 'HISTORY_REASONING = "keep"  # set from --history-reasoning (Change 3b)\n\n\ndef _assistant(', 1)
arg = '    p.add_argument("--out", default="results")\n'
assert s.count(arg) == 1, "anchor 3 (--out argument) not found exactly once"
s = s.replace(arg, arg + '    p.add_argument("--history-reasoning", default="keep", choices=["keep", "drop"],\n'
              '                   help="keep: send past reasoning back (baseline); drop: never send it (stable prefix for caching)")\n')
m = re.search(r"\n(\s+)a = p\.parse_args\(\)\n", s)
assert m, "anchor 4 (a = p.parse_args()) not found"
ind = m.group(1)
s = s[:m.end()] + f'{ind}globals()["HISTORY_REASONING"] = a.history_reasoning\n{ind}print("history_reasoning =", a.history_reasoning, flush=True)\n' + s[m.end():]
p.write_text(s)
print("patched OK:", p)
