"""Change 4c: render dev-split oracle conversations with the model's own chat template (llama-server /apply-template).
No model generation: OracleClient replays ground-truth calls; real BFCL tool outputs (long-context mode, filler-patched).
Test split is never used (asserted). Output: own_calib.txt / own_eval.txt = disjoint shuffled 2,000-char pieces (80/20)."""
import json, random, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path.home() / "a1-agent"))
import agent.run_session as rs

SERVER, OUT = sys.argv[1], Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
tasks = rs.load_tasks(suite="all", split="dev")
test_ids = {t["id"] for t in rs.load_tasks(suite="all", split="test")}
assert tasks and not any(t["id"] in test_ids for t in tasks), "dev/test overlap or no dev tasks"

class Capture(rs.OracleClient):
    def __init__(self, task):
        super().__init__(task); self.last = None
    def chat(self, messages, tools):
        self.last = (json.loads(json.dumps(messages)), tools)
        return super().chat(messages, tools)

def render(messages, tools):
    req = urllib.request.Request(SERVER + "/apply-template", data=json.dumps({"messages": messages, "tools": tools}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())["prompt"]

texts = {}
for t in tasks:
    c = Capture(t)
    rs.run_session(t, c, log_path=OUT / "oracle_steps.jsonl")
    texts[t["id"]] = render(*c.last)
    print(t["id"], len(texts[t["id"]]), "chars", flush=True)
(OUT / "dev_traces_full.json").write_text(json.dumps(texts))
pieces = [(tid, txt[i:i + 2000]) for tid, txt in sorted(texts.items()) for i in range(0, len(txt), 2000)]
random.Random(1234).shuffle(pieces)
n_eval = len(pieces) // 5
(OUT / "own_eval.txt").write_text("\n".join(p for _, p in pieces[:n_eval]))
(OUT / "own_calib.txt").write_text("\n".join(p for _, p in pieces[n_eval:]))
print(f"dev tasks {len(texts)}  pieces {len(pieces)}  calib {len(pieces) - n_eval}  eval {n_eval}")
