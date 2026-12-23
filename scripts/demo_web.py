#!/usr/bin/env python3
"""A1 live demo, web version (spec Task 8: "a CLI or simple web chat ... over the final stack").

Same pipeline as the measurements (BFCL TradingBot + MessageAPI backends, long-context mode, prompt caching,
thinking on, history-reasoning drop, tool-output filter). Streams every step to the browser (server-sent events):
model call timings, tool calls, raw vs filtered tool output, the answer, and the per-turn latency split.
Standard library only. Open via SSH tunnel:  ssh -L 7860:127.0.0.1:7860 group10@<pi>   ->  http://localhost:7860
"""
from __future__ import annotations

import argparse, json, os, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import run_session as rs                                       # noqa: E402
from agent.bfcl_env import BFCLEnv, load_tasks, openai_tools, task_split   # noqa: E402
from agent.llm_client import LLMError, LlamaServerClient                   # noqa: E402

STATE = {}
LOCK = threading.Lock()

# ---- live hardware, same sources as the measurement logger: vcgencmd pmic_read_adc (sum V x I over rails),
# ---- thermal zone, vcgencmd get_throttled, /proc/meminfo, llama-server VmRSS / VmHWM (peak RSS). Polled at 1 Hz.
HW = {"w": None, "temp": None, "max_temp": None, "thr": None, "thr_any": 0, "mem_gib": None, "peak_mem_gib": None,
      "rss_gib": None, "peak_rss_gib": None, "energy_j": 0.0, "pmic": False}


def _pmic_w():
    try:
        out = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True, timeout=2).stdout
    except Exception:
        return None
    cur, vol = {}, {}
    for m in re.finditer(r"(\S+)_([AV]) \w+\(\d+\)=([\d.]+)", out):
        (cur if m.group(2) == "A" else vol)[m.group(1)] = float(m.group(3))
    return sum(c * vol[n] for n, c in cur.items() if n in vol) if cur else None


def _llama_pid():
    if os.environ.get("DEMO_SRV_PID"):
        return int(os.environ["DEMO_SRV_PID"])
    try:
        return int(subprocess.run(["pgrep", "-f", "build/bin/llama-server"], capture_output=True, text=True).stdout.split()[0])
    except Exception:
        return None


def hw_loop():
    pid, last, k = None, time.time(), 0
    while True:
        t = time.time(); w = _pmic_w()
        if w is not None:
            HW["energy_j"] += w * (t - last); HW["w"] = round(w, 2); HW["pmic"] = True
        last = t
        try:
            HW["temp"] = round(int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000, 1)
            HW["max_temp"] = max(HW["max_temp"] or 0, HW["temp"])
        except Exception:
            pass
        if k % 5 == 0:
            try:
                v = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout.strip().split("=")[1]
                HW["thr"] = v; HW["thr_any"] |= int(v, 16)
            except Exception:
                pass
        try:
            mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
            HW["mem_gib"] = round((mi["MemTotal"] - mi["MemAvailable"]) / 2**20, 2)
            HW["peak_mem_gib"] = max(HW["peak_mem_gib"] or 0, HW["mem_gib"])
        except Exception:
            pass
        pid = pid or _llama_pid()
        if pid:
            try:
                st = {l.split(":")[0]: l.split()[1] for l in open(f"/proc/{pid}/status") if l.startswith(("VmRSS", "VmHWM"))}
                HW["rss_gib"] = round(int(st["VmRSS"]) / 2**20, 2); HW["peak_rss_gib"] = round(int(st["VmHWM"]) / 2**20, 2)
            except Exception:
                pid = None
        k += 1
        time.sleep(max(0.0, 1 - (time.time() - t)))


def pick_scenario(task_id):
    tasks = load_tasks(suite="bfcl", split="dev")
    if task_id:
        return next(t for t in tasks if t["id"] == task_id)
    both = [t for t in tasks if set(t["involved_classes"]) == {"TradingBot", "MessageAPI"}]
    return (both or [t for t in tasks if "TradingBot" in t["involved_classes"]])[0]


def new_session():
    """New conversation + fresh tool backend. The llama-server is NOT touched: its slot keeps the processed
    system prompt + tools, so the next request reuses that prefix (checked live: --selftest and the Verify tab)."""
    STATE["env"] = BFCLEnv(STATE["task"], long_context=True)
    STATE["messages"] = [{"role": "system", "content": STATE["sys_prompt"]}] if STATE.get("sys_prompt") else []
    STATE["turns"] = 0
    STATE["sessions"] = STATE.get("sessions", 0) + 1


def turn_events(text, nocache=False, nofilter=False):
    msgs, env = STATE["messages"], STATE["env"]
    msgs.append({"role": "user", "content": text})
    pre = dec = tool = 0.0; calls = valid = dropped = 0; t0 = time.perf_counter(); e0 = HW["energy_j"]
    client = STATE["client_nc"] if nocache else STATE["client"]
    for step in range(20):
        yield {"type": "thinking", "step": step}
        try:
            ec = HW["energy_j"]
            resp, wall = client.chat(msgs, STATE["tools"])
        except LLMError as exc:
            yield {"type": "error", "text": str(exc)}; return
        msg = resp["choices"][0]["message"]; tm = resp.get("timings", {})
        reasoning = msg.get("reasoning_content") or ""
        pre += (tm.get("prompt_ms") or 0) / 1000; dec += (tm.get("predicted_ms") or 0) / 1000
        yield {"type": "call_done", "step": step, "prefill_tok": tm.get("prompt_n", 0), "cached_tok": tm.get("cache_n", 0),
               "prefill_s": round((tm.get("prompt_ms") or 0) / 1000, 1), "decode_tok": tm.get("predicted_n", 0),
               "decode_s": round((tm.get("predicted_ms") or 0) / 1000, 1), "thinking_chars": len(reasoning),
               "decode_tps": round(tm.get("predicted_per_second") or 0, 2), "ctx": tm.get("prompt_n", 0) + tm.get("cache_n", 0),
               "cold": STATE["server_calls"] == 0 and not tm.get("cache_n"), "nocache": nocache, "nofilter": nofilter,
               "new_session_call": step == 0 and STATE["turns"] == 0 and STATE["sessions"] > 1 and STATE["server_calls"] > 0,
               "energy_j": round(HW["energy_j"] - ec, 1) if HW["pmic"] else None}
        STATE["server_calls"] += 1
        tcs = msg.get("tool_calls") or []
        if STATE.get("sequential") and len(tcs) > 1:      # C10: run one call per step, the model sees its result first
            dropped += len(tcs) - 1; tcs = tcs[:1]
        if not tcs:
            msgs.append(rs._assistant(msg, reasoning))
            yield {"type": "answer", "text": msg.get("content") or "(no text)"}
            break
        msgs.append(rs._assistant(msg, reasoning, tcs))
        for tc in tcs:
            name = tc.get("function", {}).get("name", "")
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except (json.JSONDecodeError, KeyError, TypeError):
                args = None
            ok, reason = env.validate(name, args) if args is not None else (False, "arguments not valid JSON")
            calls += 1
            if ok:
                valid += 1; ts = time.perf_counter(); out = env.execute(name, args); tool += time.perf_counter() - ts
            else:
                out = f"Error: invalid tool call ({reason})"
            sent = out if nofilter else rs.trim_tool_output(out)
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": sent})
            yield {"type": "tool", "name": name, "args": args, "valid": ok, "raw_chars": len(out),
                   "sent_chars": len(sent), "output": sent[:1500]}
    total = time.perf_counter() - t0
    STATE["turns"] += 1
    yield {"type": "turn_done", "total_s": round(total, 1), "prefill_s": round(pre, 1), "decode_s": round(dec, 1),
           "tool_s": round(tool, 4), "other_s": round(max(total - pre - dec - tool, 0), 1), "calls": calls, "valid": valid,
           "calls_dropped": dropped,
           "energy_j": round(HW["energy_j"] - e0, 1) if HW["pmic"] else None, "nocache": nocache, "nofilter": nofilter,
           "max_temp": HW["max_temp"], "throttled": hex(HW["thr_any"]), "peak_mem_gib": HW["peak_mem_gib"], "peak_rss_gib": HW["peak_rss_gib"]}


PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Long-Context Tool-Calling Agent · AI624 A1 · Group 10</title>
<style>
:root{--bg:#0a0e17;--panel:#111826;--panel2:#0e1420;--line:#1f2a3d;--fg:#e8edf6;--mut:#8b97ad;--acc:#5b8cff;--ok:#3fbf8f;--warn:#e0a84a;--pre:#5b8cff;--dec:#e0a84a;--tool:#3fbf8f}
*{box-sizing:border-box}html,body{height:100%}
body{margin:0;font:15px/1.55 Inter,system-ui,-apple-system,Segoe UI,sans-serif;color:var(--fg);background:radial-gradient(1200px 700px at 15% -10%,#16223a 0%,transparent 60%),radial-gradient(900px 600px at 100% 110%,#141a33 0%,transparent 55%),var(--bg);background-attachment:fixed}
.top{position:sticky;top:0;z-index:5;display:flex;align-items:center;justify-content:space-between;padding:14px 28px;background:#0a0e17e6;border-bottom:1px solid var(--line);backdrop-filter:blur(8px)}
.brand{font-weight:700;font-size:17px;letter-spacing:.2px}.brand small{display:block;font-weight:500;font-size:12px;color:var(--mut);margin-top:2px}
.nav{display:flex;gap:4px;align-items:center}.nav button{background:none;border:0;color:var(--mut);padding:7px 14px;border-radius:8px;cursor:pointer;font:600 13.5px Inter,system-ui,sans-serif}
.nav button.on{background:#1a2438;color:var(--fg)}.nav .snd{border:1px solid var(--line);margin-left:10px;font-weight:500}
.app{max-width:1280px;margin:0 auto;padding:22px 28px 120px;display:grid;grid-template-columns:300px 1fr;gap:28px}
.side{position:sticky;top:80px;align-self:start;display:flex;flex-direction:column;align-items:center;gap:12px}
.stage{width:280px;height:330px;border-radius:20px;background:linear-gradient(180deg,#121a2a,#0d131f);border:1px solid var(--line);display:flex;align-items:flex-end;justify-content:center;overflow:hidden;position:relative}
.stage:after{content:"";position:absolute;left:30px;right:30px;bottom:18px;height:1px;background:linear-gradient(90deg,transparent,#2a3854,transparent)}
.say{position:relative;width:280px;background:#152036;border:1px solid #2a3a5c;border-radius:12px;padding:10px 14px;font-size:14px;font-weight:500;text-align:center;min-height:44px;transition:background .3s}
.say:before{content:"";position:absolute;top:-7px;left:50%;margin-left:-7px;width:12px;height:12px;background:#152036;border-left:1px solid #2a3a5c;border-top:1px solid #2a3a5c;transform:rotate(45deg)}
.timer{font-variant-numeric:tabular-nums;color:var(--mut);font-size:13px;visibility:hidden;margin-top:-4px}
.hw{width:100%;display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.hw div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px 10px}
.hw b{display:block;font-size:14px;font-variant-numeric:tabular-nums}.hw span{font-size:11px;color:var(--mut)}
/* ---------- robot ---------- */
#bot{width:240px;height:320px}#bot *{transform-box:view-box}
#rig{transform-origin:110px 300px;transition:transform .7s cubic-bezier(.4,0,.2,1)}
#bot .body{animation:breathe 3.2s ease-in-out infinite}
@keyframes breathe{0%,100%{transform:translateY(0)}50%{transform:translateY(-2.5px)}}
#head{transform-origin:110px 112px;transition:transform .6s ease}
#armL{transform-origin:58px 138px;transition:transform .6s ease}#foreL{transform-origin:58px 180px;transition:transform .6s ease}
#armR{transform-origin:162px 138px;transition:transform .6s ease}#foreR{transform-origin:162px 180px;transition:transform .6s ease}
#footR{transform-origin:116px 296px}#footL{transform-origin:104px 296px}
#bot .eye{transform-box:fill-box;transform-origin:center;animation:blink 4.5s infinite}.eye:nth-child(2){animation-delay:.04s}
#eyes{transition:transform .5s ease}
@keyframes blink{0%,94%,100%{transform:scaleY(1)}96%{transform:scaleY(.1)}}
#mouth{transform-origin:110px 98px;transition:transform .2s}
#light{transition:fill .4s}#glow{opacity:0;transition:opacity .4s}
#dots,#screen{opacity:0;transition:opacity .4s}
/* idle: weight shift, look around, arm swing */
.state-idle #rig{animation:shift 6s ease-in-out infinite}
@keyframes shift{0%,100%{transform:translateX(-2px) rotate(-1deg)}50%{transform:translateX(2px) rotate(1deg)}}
.state-idle #eyes{animation:look 8s ease-in-out infinite}
@keyframes look{0%,35%,55%,75%,100%{transform:translate(0,0)}40%,50%{transform:translate(-4px,0)}80%,90%{transform:translate(4px,-1px)}}
.state-idle #armL{animation:swayL 4s ease-in-out infinite}.state-idle #armR{animation:swayR 4s ease-in-out infinite}
@keyframes swayL{0%,100%{transform:rotate(3deg)}50%{transform:rotate(-3deg)}}@keyframes swayR{0%,100%{transform:rotate(-3deg)}50%{transform:rotate(3deg)}}
/* listen: turn to the chat and nod */
.state-listen #head{animation:nod .8s ease-in-out 1}.state-listen #eyes{transform:translate(4px,0)}.state-listen #rig{transform:rotate(1.5deg)}
@keyframes nod{0%,100%{transform:rotate(0)}40%{transform:rotate(0) translateY(4px)}}
/* think: hand to chin, slow nod, foot tap, pulsing light */
.state-think #head{animation:ponder 2.4s ease-in-out infinite}
@keyframes ponder{0%,100%{transform:rotate(-8deg)}50%{transform:rotate(-4deg) translateY(2px)}}
.state-think #eyes{transform:translate(-3px,-3px)}
.state-think #armR{transform:rotate(40deg)}.state-think #foreR{transform:rotate(145deg)}
.state-think #armL{transform:rotate(8deg)}.state-think #foreL{transform:rotate(-30deg)}
.state-think #footR{animation:tap .5s ease-in-out infinite alternate}@keyframes tap{from{transform:rotate(0)}to{transform:rotate(-14deg)}}
.state-think #dots{opacity:1}.state-think #dots circle{animation:pulse 1.2s infinite}
.state-think #dots circle:nth-child(2){animation-delay:.2s}.state-think #dots circle:nth-child(3){animation-delay:.4s}
@keyframes pulse{0%,100%{opacity:.25}50%{opacity:1}}
.state-think #light{fill:#5b8cff;animation:pulse 1.4s infinite}
/* tool: lean to the screen and type */
.state-tool #rig{transform:translateX(-6px) rotate(4deg)}
.state-tool #head{transform:rotate(8deg)}.state-tool #eyes{transform:translate(5px,1px)}
.state-tool #armR{transform:rotate(-42deg)}.state-tool #foreR{animation:type .22s ease-in-out infinite alternate}
@keyframes type{from{transform:rotate(-62deg)}to{transform:rotate(-50deg)}}
.state-tool #armL{transform:rotate(-12deg)}.state-tool #foreL{transform:rotate(-40deg)}
.state-tool #screen{opacity:1}.state-tool #screen .ln{animation:scrollln 1.1s linear infinite}
@keyframes scrollln{0%{transform:translateY(0);opacity:0}20%{opacity:1}100%{transform:translateY(-12px);opacity:0}}
.state-tool #light{fill:#3fbf8f}
/* talk: face the user, gesture, lean forward */
.state-talk #rig{transform:translateY(-2px)}
.state-talk #armL{transform:rotate(18deg)}.state-talk #foreL{animation:gesture 1.4s ease-in-out infinite}
@keyframes gesture{0%,100%{transform:rotate(-70deg)}50%{transform:rotate(-100deg)}}
.state-talk #armR{animation:swayR 1.4s ease-in-out infinite}
.state-talk #mouth{animation:talk .22s ease-in-out infinite alternate}@keyframes talk{from{transform:scaleY(1)}to{transform:scaleY(2.8)}}
.state-talk #light{fill:#e0a84a}
/* done: small nod */
.state-done #head{animation:nod .9s ease-in-out 1}.state-done #light{fill:#3fbf8f}
/* ---------- views ---------- */
.view{display:none}.view.on{display:block}
.hero{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:20px 24px;margin-bottom:12px}
.hero h2{margin:0 0 6px;font-size:19px}.hero p{margin:0;color:var(--mut)}
.msg{display:flex;margin:14px 0}.msg.user{justify-content:flex-end}
.bubble{max-width:82%;padding:12px 16px;border-radius:14px;border:1px solid var(--line);background:var(--panel)}
.user .bubble{background:#1b2a4a;border-color:#2a3d66}
.live{display:flex;gap:10px;align-items:center;color:var(--mut);font-size:13.5px}
.spin{width:14px;height:14px;border-radius:50%;border:2px solid #2a3854;border-top-color:var(--acc);animation:sp 1s linear infinite}@keyframes sp{to{transform:rotate(360deg)}}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0}.chip{font:600 12px ui-monospace,Menlo,monospace;padding:3px 9px;border-radius:7px;background:#12261f;color:#8fe0bf;border:1px solid #1f4436;cursor:pointer}
.chip.bad{background:#2a1717;color:#f0a0a0;border-color:#4a2626}
.det{display:none;margin:6px 0;padding:10px 12px;background:var(--panel2);border:1px solid var(--line);border-radius:10px;font-size:12.5px}.det.on{display:block}
.det pre{white-space:pre-wrap;word-break:break-all;margin:6px 0 0;max-height:160px;overflow:auto;color:#b7c3d8;font-size:11.5px}
.cursor:after{content:"";display:inline-block;width:7px;height:15px;margin-left:2px;background:var(--acc);vertical-align:-2px;animation:bl 1s steps(1) infinite}@keyframes bl{50%{opacity:0}}
.meta{margin-top:10px;padding-top:10px;border-top:1px solid var(--line);font-size:12.5px;color:var(--mut)}
.bar{display:flex;height:8px;border-radius:5px;overflow:hidden;background:#1a2235;margin:6px 0}.bar i{display:block}
.legend{display:flex;flex-wrap:wrap;gap:14px}.legend b{display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:5px;vertical-align:0}
.sugs{margin:14px 0 4px}.sugs .lbl{font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.6px;margin-bottom:8px}
.opts{display:grid;grid-template-columns:repeat(2,1fr);gap:8px}
.nq{background:#141d30;border:1px solid #2a3a5c;color:var(--fg);padding:10px 14px;border-radius:10px;cursor:pointer;font:500 14px Inter,system-ui,sans-serif;text-align:left;transition:border-color .2s,background .2s}
.nq:hover{border-color:var(--acc);background:#172340}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:16px}.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}
.card .k{font-size:12px;color:var(--mut)}.card .v{font-size:22px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:12px;overflow:hidden;font-size:13.5px}
th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}th{color:var(--mut);font-weight:600;background:#0f1624}
td:first-child,th:first-child{text-align:left}tr:last-child td{border-bottom:0}
.why{display:block;font-weight:400;color:var(--mut);font-size:12px;margin-top:3px}
.lg{color:var(--mut);font-size:12.5px}.empty{color:var(--mut);text-align:center;padding:36px}
h3{margin:4px 0 12px;font-size:16px}h3.sh{margin-top:22px}
.cw{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:8px}
.cw .card h4{margin:0 0 10px;font-size:13.5px}.cw .row{display:flex;justify-content:space-between;gap:10px;padding:6px 0;border-top:1px solid var(--line);font-size:13.5px}
.cw .row span{color:var(--mut)}.cw .row b{font-variant-numeric:tabular-nums;text-align:right}
.st{display:inline-flex;align-items:center;gap:6px;font-weight:600;font-size:12.5px;white-space:nowrap}.st i{width:8px;height:8px;border-radius:50%;display:inline-block}
.st.m i{background:var(--ok)}.st.m{color:var(--ok)}.st.d i{background:var(--warn)}.st.d{color:var(--warn)}.st.w i{background:#55617a}.st.w{color:var(--mut);font-weight:500}
footer{position:fixed;left:0;right:0;bottom:0;padding:14px 28px;background:linear-gradient(transparent,#0a0e17 35%)}
form{max-width:1280px;margin:0 auto;padding-left:328px}.inner{display:flex;align-items:center;gap:8px;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:6px}
input{flex:1;background:none;border:0;color:var(--fg);font-size:15px;padding:10px 12px;outline:none}
.btn{border:0;border-radius:10px;height:42px;padding:0 18px;white-space:nowrap;font-weight:600;cursor:pointer;background:var(--acc);color:#fff}.btn.alt{background:#1a2438;color:var(--fg)}.btn:disabled{opacity:.45;cursor:wait}
@media(max-width:960px){.app{grid-template-columns:1fr}.side{position:static}form{padding-left:0}.cards,.cw,.opts{grid-template-columns:1fr}}
</style></head><body class="state-idle">
<div class="top"><div class="brand">Long-Context Tool-Calling Agent<small id="sub">AI624 · Project A1 · Group 10 · Raspberry Pi 5</small></div>
<div class="nav"><button class="on" data-v="chat">Chat</button><button data-v="ana">Analysis</button><button data-v="chk">Live check</button><button class="snd" id="snd">Sound: On</button></div></div>
<div class="app">
<div class="side">
<div class="stage"><svg id="bot" viewBox="0 0 230 320">
<defs><linearGradient id="gm" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#3a4a6e"/><stop offset="1" stop-color="#26324d"/></linearGradient>
<linearGradient id="gv" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0b1324"/><stop offset="1" stop-color="#121e38"/></linearGradient></defs>
<ellipse cx="110" cy="306" rx="62" ry="7" fill="#000" opacity=".35"/>
<g id="screen"><rect x="182" y="146" width="44" height="34" rx="5" fill="#0d1a2c" stroke="#3fbf8f" stroke-width="1.5"/>
<g><rect class="ln" x="188" y="166" width="24" height="2.5" rx="1" fill="#3fbf8f"/><rect class="ln" x="188" y="166" width="32" height="2.5" rx="1" fill="#3fbf8f" style="animation-delay:.37s"/><rect class="ln" x="188" y="166" width="18" height="2.5" rx="1" fill="#3fbf8f" style="animation-delay:.74s"/></g></g>
<g id="rig"><g class="body">
 <g id="legs"><rect x="80" y="228" width="22" height="60" rx="10" fill="url(#gm)"/><rect x="118" y="228" width="22" height="60" rx="10" fill="url(#gm)"/>
 <g id="footL"><rect x="72" y="284" width="36" height="14" rx="7" fill="#1d2740"/></g><g id="footR"><rect x="112" y="284" width="36" height="14" rx="7" fill="#1d2740"/></g></g>
 <g id="armL"><rect x="50" y="132" width="16" height="50" rx="8" fill="url(#gm)"/>
  <g id="foreL"><rect x="50" y="174" width="16" height="42" rx="8" fill="url(#gm)"/><circle cx="58" cy="220" r="9" fill="#46577d"/></g></g>
 <rect x="60" y="122" width="100" height="112" rx="24" fill="url(#gm)" stroke="#4b5d86" stroke-width="1"/>
 <rect x="80" y="145" width="60" height="38" rx="9" fill="#141d31"/><circle id="light" cx="110" cy="164" r="6" fill="#55617a"/>
 <rect x="84" y="196" width="52" height="5" rx="2.5" fill="#1d2740"/><rect x="84" y="206" width="36" height="5" rx="2.5" fill="#1d2740"/>
 <rect x="100" y="110" width="20" height="16" rx="4" fill="#26324d"/>
 <g id="armR"><rect x="154" y="132" width="16" height="50" rx="8" fill="url(#gm)"/>
  <g id="foreR"><rect x="154" y="174" width="16" height="42" rx="8" fill="url(#gm)"/><circle cx="162" cy="220" r="9" fill="#46577d"/></g></g>
 <g id="head"><line x1="110" y1="22" x2="110" y2="34" stroke="#4b5d86" stroke-width="3"/><circle cx="110" cy="19" r="5" fill="#5b8cff"/>
  <rect x="56" y="32" width="108" height="80" rx="26" fill="url(#gm)" stroke="#4b5d86" stroke-width="1"/>
  <rect x="68" y="48" width="84" height="40" rx="16" fill="url(#gv)"/>
  <g id="eyes"><ellipse class="eye" cx="92" cy="68" rx="7" ry="8" fill="#8fb4ff"/><ellipse class="eye" cx="128" cy="68" rx="7" ry="8" fill="#8fb4ff"/></g>
  <rect id="mouth" x="100" y="97" width="20" height="3" rx="1.5" fill="#8fb4ff" opacity=".8"/>
  <rect x="50" y="62" width="8" height="20" rx="4" fill="#26324d"/><rect x="162" y="62" width="8" height="20" rx="4" fill="#26324d"/></g>
 <g id="dots"><circle cx="150" cy="22" r="4" fill="#5b8cff"/><circle cx="163" cy="12" r="5" fill="#5b8cff"/><circle cx="179" cy="5" r="6" fill="#5b8cff"/></g>
</g></g></svg></div>
<div class="say" id="say">Ready when you are.</div>
<div class="timer" id="timer">0 s</div>
<div class="hw"><div><b id="hwW">–</b><span>Power</span></div><div><b id="hwT">–</b><span>Temperature</span></div><div><b id="hwM">–</b><span>Peak memory</span></div></div>
</div>
<div class="main">
<div class="view on" id="chat"><div id="log"><div class="hero"><h2>On-device tool-calling agent</h2><p>Qwen3-1.7B runs entirely on this Raspberry Pi 5 and manages a stock portfolio and messages through 30 tools. Every token is computed locally.</p></div></div></div>
<div class="view" id="ana"><div class="cards"><div class="card"><div class="k">Answers</div><div class="v" id="c_n">0</div></div><div class="card"><div class="k">Average latency</div><div class="v" id="c_avg">–</div></div><div class="card"><div class="k">Prompt tokens reused</div><div class="v" id="c_cache">–</div></div><div class="card"><div class="k">Tool output kept by filter</div><div class="v" id="c_filt">–</div></div></div>
<div id="tbl"><div class="empty">Answers from the Chat tab are listed here.</div></div></div>
<div class="view" id="chk"><h3>Cold vs warm</h3>
<div class="cw"><div class="card"><h4>Model load</h4><div id="cw1"></div></div><div class="card"><h4>Reading the prompt (prefill)</h4><div id="cw2"></div></div></div>
<h3 class="sh">Live check on this Pi</h3><p class="lg" style="margin-top:-6px">Measured now, compared with our recorded results.</p>
<div id="vtab"></div></div>
</div></div>
<footer><form id="f"><div class="inner"><input id="q" placeholder="Ask the agent" autocomplete="off"><button class="btn" id="go">Send</button></div></form></footer>
<script>
const SFX=(()=>{let ac=null,on=true;try{on=localStorage.getItem('a1snd')!=='off'}catch(e){}
 const ctx=()=>{if(!ac){try{ac=new (window.AudioContext||window.webkitAudioContext)()}catch(e){return null}}if(ac.state==='suspended')ac.resume();return ac};
 function tone(f,d,{type='sine',vol=.12,at=0,to=null}={}){if(!on)return;const a=ctx();if(!a)return;const t=a.currentTime+at,o=a.createOscillator(),g=a.createGain();
  o.type=type;o.frequency.setValueAtTime(f,t);if(to)o.frequency.exponentialRampToValueAtTime(to,t+d);
  g.gain.setValueAtTime(0,t);g.gain.linearRampToValueAtTime(vol,t+.012);g.gain.exponentialRampToValueAtTime(.0001,t+d);o.connect(g).connect(a.destination);o.start(t);o.stop(t+d+.02)}
 const S={
  send(){tone(520,.12,{vol:.1});tone(780,.16,{at:.07,vol:.1})},
  think(){const n=[660,880,740,990,820];const k=n[Math.floor(Math.random()*n.length)];tone(k,.09,{type:'triangle',vol:.035});tone(k*1.5,.08,{type:'triangle',vol:.025,at:.11})},
  tool(){tone(1800,.03,{type:'square',vol:.03});tone(440,.08,{type:'triangle',vol:.07,at:.04});tone(660,.08,{type:'triangle',vol:.07,at:.11});tone(880,.12,{type:'triangle',vol:.07,at:.18})},
  blip(){tone(380+Math.random()*420,.045,{type:'square',vol:.018})},
  done(){tone(784,.18,{vol:.08});tone(988,.18,{vol:.08,at:.1});tone(1319,.35,{vol:.08,at:.2})},
  err(){tone(180,.3,{type:'sawtooth',vol:.06,to:110})},
  reset(){tone(300,.35,{type:'sine',vol:.08,to:1200})},
  tick(){tone(1200,.025,{type:'sine',vol:.03})},
  hello(){tone(523,.12,{vol:.07});tone(659,.12,{vol:.07,at:.09});tone(784,.2,{vol:.07,at:.18})}};
 return {play:(k)=>{try{S[k]&&S[k]()}catch(e){}},get on(){return on},set on(v){on=v;try{localStorage.setItem('a1snd',v?'on':'off')}catch(e){}}}})();
const $=s=>document.querySelector(s),log=$('#log'),q=$('#q'),go=$('#go');const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const md=s=>esc(s).replace(/\*\*(.+?)\*\*/g,'<b>$1</b>').replace(/\n/g,'<br>');
const STEPS=[
 ["Hi! What can you help me with?","What kinds of tasks can you do for me?","Which tools do you have access to?","What can you do with my portfolio?"],
 ["How much money do I have in my trading account?","What is my account balance?","Show me my account details.","How much cash is available for trading?"],
 ["What's Tesla trading at right now?","What is the current price of Microsoft?","How is Tesla stock doing today?","Show me the details of Microsoft stock."],
 ["Is it more or less expensive than Apple?","Compare it with Google.","How does it compare with Google's price?","Is it cheaper than Apple?"],
 ["Add the cheaper one to my watchlist.","Put the more expensive one on my watchlist.","Add both stocks to my watchlist.","Add the cheaper of the two to my watchlist."],
 ["Can I afford 10 shares of the cheaper one?","How many shares of the cheaper one could I buy with my balance?","Could I buy 5 shares of each?","Do I have enough for 20 shares of the cheaper one?"],
 ["Who can I send messages to?","Which users can I message?","Show me my contacts.","List the people I can send a message to."],
 ["Tell the first contact I just updated my watchlist.","Send the first contact a message saying I updated my watchlist.","Message the first contact that my watchlist changed.","Send a short note about my watchlist update to the first contact."]];
let step=0,INFO={},HWS={};const turns=[],CALLS=[],OUTS=[];
const sb=$('#snd');const sndTxt=()=>sb.textContent='Sound: '+(SFX.on?'On':'Off');sndTxt();sb.onclick=()=>{SFX.on=!SFX.on;sndTxt();SFX.play('tick')};
setInterval(()=>{const c=document.body.className;if(c==='state-think'||c==='state-tool')SFX.play('think')},1400);
let moodT=null;function mood(state,text){clearTimeout(moodT);document.body.className='state-'+state;if(text)$('#say').textContent=text}
function finish(text){mood('done',text);moodT=setTimeout(()=>mood('idle'),1000)}
document.querySelectorAll('.nav button[data-v]').forEach(b=>b.onclick=()=>{SFX.play('tick');document.querySelectorAll('.nav button[data-v]').forEach(x=>x.classList.toggle('on',x===b));document.querySelectorAll('.view').forEach(v=>v.classList.toggle('on',v.id===b.dataset.v));if(b.dataset.v==='chk')verify()});
fetch('/api/info').then(r=>r.json()).then(i=>{INFO=i;$('#sub').textContent=`AI624 · Project A1 · Group 10 · Raspberry Pi 5 · ${i.tools} tools`;verify()});
function scroll(){window.scrollTo({top:document.body.scrollHeight,behavior:'smooth'})}
function showSugs(){document.querySelectorAll('.sugs').forEach(x=>x.remove());if(step>=STEPS.length)return;
 log.insertAdjacentHTML('beforeend',`<div class="sugs"><div class="lbl">Suggested · step ${step+1} of ${STEPS.length}</div><div class="opts">${STEPS[step].map(t=>`<button class="nq">${esc(t)}</button>`).join('')}</div></div>`);
 log.querySelectorAll('.sugs .nq').forEach(b=>b.onclick=()=>{if(!go.disabled){step++;send(b.textContent)}});scroll()}
showSugs();
function typeOut(el,text,done){el.classList.add('cursor');let i=0;const t=setInterval(()=>{i+=Math.max(1,Math.ceil(text.length/140));if(i%3===0)SFX.play('blip');el.innerHTML=md(text.slice(0,i));scroll();if(i>=text.length){clearInterval(t);el.classList.remove('cursor');done&&done()}},22)}
const SAY={get_account_info:'Checking your account…',get_stock_info:'Looking up the stock price…',get_symbol_by_name:'Finding the stock symbol…',add_to_watchlist:'Updating your watchlist…',remove_stock_from_watchlist:'Updating your watchlist…',get_watchlist:'Checking your watchlist…',list_users:'Looking up your contacts…',get_user_id:'Finding the contact…',send_message:'Sending the message…',get_order_history:'Reading your orders…',get_order_details:'Reading the order…',place_order:'Placing the order…',get_transaction_history:'Reading your transactions…'};
if($('#rs'))$('#rs').onclick=()=>{if(go.disabled)return;SFX.play('reset');fetch('/api/reset',{method:'POST'}).then(()=>{log.insertAdjacentHTML('beforeend','<div class="lg" style="text-align:center;margin:20px 0">New session · fresh portfolio and messages</div>');step=0;mood('idle','Fresh start. How can I help?');showSugs()})};
$('#f').onsubmit=e=>{e.preventDefault();const t=q.value.trim();if(t&&!go.disabled){q.value='';send(t)}};
function send(text){document.querySelectorAll('.sugs').forEach(x=>x.remove());go.disabled=true;SFX.play('send');
 log.insertAdjacentHTML('beforeend',`<div class="msg user"><div class="bubble">${esc(text)}</div></div>`);
 const m=document.createElement('div');m.className='msg agent';m.innerHTML=`<div class="bubble"><div class="live"><span class="spin"></span><span class="stt">Let me take a look.</span></div><div class="chips"></div><div class="dets"></div><div class="ans"></div></div>`;log.appendChild(m);scroll();
 const stt=m.querySelector('.stt'),chips=m.querySelector('.chips'),dets=m.querySelector('.dets'),ans=m.querySelector('.ans'),t0=Date.now(),tmr=$('#timer');tmr.style.visibility='visible';
 const tick=setInterval(()=>tmr.textContent=Math.round((Date.now()-t0)/1000)+' s',500);const T={q:text,pre_tok:0,cache_tok:0,raw:0,sent:0};let answered=false;
 mood('listen','Let me take a look.');moodT=setTimeout(()=>mood('think','Let me think about that.'),900);
 const es=new EventSource('/api/turn?text='+encodeURIComponent(text));
 es.onmessage=ev=>{const e=JSON.parse(ev.data);
  if(e.type==='thinking'){if(e.step>0){stt.textContent='Got it. Putting the answer together.';mood('think','Got it. Putting the answer together.')}}
  else if(e.type==='call_done'){T.pre_tok+=e.prefill_tok;T.cache_tok+=e.cached_tok;CALLS.push({...e,turn:turns.length+1})}
  else if(e.type==='tool'){T.raw+=e.raw_chars;T.sent+=e.sent_chars;OUTS.push({raw:e.raw_chars,sent:e.sent_chars});const say=SAY[e.name]||'Using a tool…';stt.textContent=say;mood('tool',say);SFX.play('tool');
   const id='d'+Math.random().toString(36).slice(2),a=e.args?Object.entries(e.args).map(([k,v])=>`${k}=${JSON.stringify(v)}`).join(', '):'';
   chips.insertAdjacentHTML('beforeend',`<span class="chip ${e.valid?'':'bad'}" data-d="${id}">Tool · ${esc(e.name)}</span>`);
   dets.insertAdjacentHTML('beforeend',`<div class="det" id="${id}"><b>${esc(e.name)}(${esc(a)})</b> · ${e.valid?'valid call':'invalid call'}<br><span class="lg">Tool output ${e.raw_chars.toLocaleString()} characters, ${e.sent_chars.toLocaleString()} sent to the model</span><pre>${esc(e.output)}</pre></div>`);
   chips.querySelectorAll('.chip').forEach(c=>c.onclick=()=>{SFX.play('tick');document.getElementById(c.dataset.d).classList.toggle('on')});scroll()}
  else if(e.type==='answer'){answered=true;const lv=m.querySelector('.live');if(lv)lv.remove();mood('talk','Here is what I found.');typeOut(ans,e.text,()=>{finish('Done. Anything else?');SFX.play('done');showSugs()})}
  else if(e.type==='error'){ans.innerHTML=`<span style="color:#f0a0a0">${esc(e.text)}</span>`;mood('idle','Sorry, something went wrong.');SFX.play('err')}
  else if(e.type==='turn_done'){clearInterval(tick);es.close();go.disabled=false;const lv=m.querySelector('.live');if(lv)lv.remove();
   Object.assign(T,e);turns.push(T);stats();verify();const tot=Math.max(e.total_s,.1),p=x=>(100*x/tot).toFixed(1)+'%';
   m.querySelector('.bubble').insertAdjacentHTML('beforeend',`<div class="meta"><div>Latency <b style="color:var(--fg)">${e.total_s} s</b> · prompt reused ${T.cache_tok.toLocaleString()} tokens · read new ${T.pre_tok.toLocaleString()} tokens${T.raw>T.sent?` · tool output ${T.raw.toLocaleString()} → ${T.sent.toLocaleString()} characters`:''}</div>
   <div class="bar"><i style="width:${p(e.prefill_s)};background:var(--pre)"></i><i style="width:${p(e.decode_s)};background:var(--dec)"></i><i style="width:${p(e.tool_s)};background:var(--tool)"></i></div>
   <div class="legend"><span><b style="background:var(--pre)"></b>Reading the prompt ${e.prefill_s} s</span><span><b style="background:var(--dec)"></b>Thinking and writing ${e.decode_s} s</span><span><b style="background:var(--tool)"></b>Running the tool ${tms(e.tool_s)}</span></div><div class="lg" style="margin-top:4px">Almost all the time is the model working on the Pi. The tools run locally and take less than a millisecond.</div></div>`);
   setTimeout(()=>tmr.style.visibility='hidden',3000);if(!answered){showSugs()}q.focus();scroll()}};
 es.onerror=()=>{es.close();clearInterval(tick);go.disabled=false}}
function stats(){const n=turns.length;$('#c_n').textContent=n;if(!n)return;$('#c_avg').textContent=(turns.reduce((a,t)=>a+t.total_s,0)/n).toFixed(0)+' s';
 const pt=turns.reduce((a,t)=>a+t.pre_tok,0),ct=turns.reduce((a,t)=>a+t.cache_tok,0);$('#c_cache').textContent=pt+ct?Math.round(100*ct/(pt+ct))+'%':'–';
 const raw=turns.reduce((a,t)=>a+t.raw,0),sent=turns.reduce((a,t)=>a+t.sent,0);$('#c_filt').textContent=raw?(100*sent/raw).toFixed(1)+'%':'–';
 $('#tbl').innerHTML='<table><tr><th>#</th><th>Request</th><th>Latency</th><th>Reading (prefill)</th><th>Writing (decode)</th><th>Tool</th><th>Reused tokens</th><th>New tokens</th></tr>'+turns.map((t,i)=>`<tr><td>${i+1}</td><td style="text-align:left">${esc(t.q.slice(0,48))}</td><td><b>${t.total_s} s</b></td><td>${t.prefill_s} s</td><td>${t.decode_s} s</td><td>${tms(t.tool_s)}</td><td>${t.cache_tok.toLocaleString()}</td><td>${t.pre_tok.toLocaleString()}</td></tr>`).join('')+'</table>'}
const tms=x=>x<0.001?'under 1 ms':(x<1?(x*1000).toFixed(0)+' ms':x.toFixed(1)+' s');
const f1=(x,d=1)=>x==null||isNaN(x)?'–':(+x).toFixed(d),N=x=>(+x).toLocaleString();
function verify(){const sum=(a,f)=>a.reduce((s,c)=>s+(+f(c)||0),0),within=(x,r,t)=>x==null||isNaN(x)?null:Math.abs(x-r)/r<=t,ST=INFO.selftest||null;
 const cold=CALLS.find(c=>c.cold)||(ST&&ST.warm),ns=[...CALLS.filter(c=>c.new_session_call)].pop()||(ST&&ST.probe);
 const fu=CALLS.filter(c=>!c.cold&&!c.new_session_call&&c.cached_tok+c.prefill_tok>0),fuR=fu.length?sum(fu,c=>c.cached_tok)/fu.length:null,fuN=fu.length?sum(fu,c=>c.prefill_tok)/fu.length:null,fuP=fu.length?100*sum(fu,c=>c.cached_tok)/sum(fu,c=>c.cached_tok+c.prefill_tok):null;
 const nsT=ns?ns.cached_tok+ns.prefill_tok:0,nsP=nsT?100*ns.cached_tok/nsT:null;
 const long=OUTS.filter(o=>o.raw>300),lr=sum(long,o=>o.raw),ls=sum(long,o=>o.sent),cut=lr?100*(1-ls/lr):null;
 const tE=turns.filter(t=>t.energy_j!=null),aw=tE.length?sum(tE,t=>t.energy_j)/sum(tE,t=>t.total_s):null,cs=parseFloat(INFO.cold_start),csWarm=!isNaN(cs)&&cs<10,thr=HWS.thr_any||0;
 // cold vs warm panel
 $('#cw1').innerHTML=`<div class="row"><span>Cold: model read from the SD card</span><b>${!isNaN(cs)&&!csWarm?cs.toFixed(1)+' s live':'19.6 s recorded'}</b></div><div class="row"><span>Warm: model already in memory</span><b>${csWarm?cs.toFixed(1)+' s live':'4.7 s recorded'}</b></div>`;
 $('#cw2').innerHTML=`<div class="row"><span>Empty cache: every token is read</span><b>${cold?`${f1(cold.prefill_s,1)} s · ${N(cold.prefill_tok)} tokens`:'–'}</b></div><div class="row"><span>Warm cache after New session</span><b>${ns?`${f1(ns.prefill_s,1)} s · ${N(ns.cached_tok)} reused, ${N(ns.prefill_tok)} new`:'–'}</b></div>`;
 // rows: [metric, recorded, live, check, waiting reason, differs reason]
 const R=[
 ['Cold start (model load)','19.6 s',isNaN(cs)?null:`${cs.toFixed(1)} s`,isNaN(cs)?null:(csWarm?within(cs,4.7,.6):within(cs,19.6,.2)),'Starts with the server.',csWarm?'':'Load time depends on how much of the model the SD card still had in memory.'],
 ['Time to first call (empty cache)','122.5 s',cold?`${f1(cold.prefill_s+cold.decode_s,0)} s (prefill ${f1(cold.prefill_s,0)} s + decode ${f1(cold.decode_s,0)} s)`:null,cold?within(cold.prefill_s+cold.decode_s,122.5,.2):null,'Measured on the first question after the server starts.','Depends on how long the model thinks for this question.'],
 ['System prompt and tools reused after New session','about 3,150 tokens reused',ns?`${N(ns.cached_tok)} reused · ${N(ns.prefill_tok)} read new (${f1(nsP,0)}% reused)`:null,ns?nsP>=80:null,'Measured by the warm-up check when the demo starts.','The server cache was reset, for example by a restart.'],
 ['Follow-up calls reuse the conversation','most of the prompt reused',fu.length?`${N(Math.round(fuR))} reused · ${N(Math.round(fuN))} read new per call (${f1(fuP,0)}% reused)`:null,fu.length?fuP>=85:null,'Needs a follow-up model call.','Long tool outputs add many new tokens to read.'],
 ['Long tool outputs shortened by the filter','−93% characters',long.length?`−${f1(cut,0)}% (${N(lr)} → ${N(ls)} characters)`:null,long.length?cut>=80:null,'Needs a long tool output. Short outputs pass through unchanged.','These outputs were only slightly over the limit.'],
 ['Peak memory (llama-server)','3.51 GiB',HWS.peak_rss_gib!=null?`${f1(HWS.peak_rss_gib,2)} GiB`:null,HWS.peak_rss_gib==null?null:HWS.peak_rss_gib<=3.70,'Read from the server process.','Larger context than in our test runs.'],
 ['Power and temperature','5.73 W · max 69.7 °C · not throttled',HWS.max_temp!=null?`${aw!=null?f1(aw,2)+' W · ':''}max ${f1(HWS.max_temp,1)} °C · ${thr?'throttled':'not throttled'}`:null,HWS.max_temp==null?null:(thr===0&&HWS.max_temp<=80&&(aw==null||within(aw,5.73,.15))),'Read from the power chip.','Short turns spend more time reading, which uses 4 threads and draws more power.']];
 const badge=v=>v==null?'<span class="st w"><i></i>Waiting</span>':v?'<span class="st m"><i></i>Match</span>':'<span class="st d"><i></i>Differs</span>';
 $('#vtab').innerHTML='<table><tr><th>Metric</th><th>Our result</th><th>Live now</th><th>Check</th></tr>'+R.map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td><td><b>${r[2]??'–'}</b>${r[3]==null?`<span class="why">${r[4]}</span>`:(r[3]===false&&r[5]?`<span class="why">${r[5]}</span>`:'')}</td><td>${badge(r[3])}</td></tr>`).join('')+'</table>'}
function hwPoll(){fetch('/api/hw').then(r=>r.json()).then(h=>{HWS=h;$('#hwW').textContent=h.w!=null?h.w.toFixed(1)+' W':'–';$('#hwT').textContent=h.temp!=null?h.temp.toFixed(0)+' °C':'–';$('#hwM').textContent=h.peak_rss_gib!=null?h.peak_rss_gib.toFixed(2)+' GiB':'–';if($('#chk').classList.contains('on'))verify()}).catch(()=>{})}
setInterval(hwPoll,2000);hwPoll();
</script></body></html>
"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def _json(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            b = PAGE.encode(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif u.path == "/avatar":
            f = Path(__file__).resolve().parent / "avatar.png"
            if not f.exists():
                self.send_error(404); return
            b = f.read_bytes(); self.send_response(200); self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        elif u.path == "/api/hw":
            self._json(HW)
        elif u.path == "/api/info":
            self._json(STATE["info"])
        elif u.path == "/api/turn":
            qs = parse_qs(u.query); text = qs.get("text", [""])[0].strip()
            nocache, nofilter = qs.get("nocache", ["0"])[0] == "1", qs.get("nofilter", ["0"])[0] == "1"
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.end_headers()
            if not LOCK.acquire(blocking=False):
                self.wfile.write(b'data: {"type":"error","text":"another request is still running"}\n\n'); return
            try:
                with open(STATE["log"], "a") as lf:
                    for ev in turn_events(text, nocache, nofilter):
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode()); self.wfile.flush()
                        if ev["type"] in ("call_done", "turn_done"): lf.write(json.dumps({"user": text, **ev}) + "\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                LOCK.release()
        else:
            self.send_error(404)

    def do_POST(self):
        if urlparse(self.path).path == "/api/reset":
            with LOCK: new_session()
            self._json({"ok": True})
        else:
            self.send_error(404)


def _first_call(text):
    """Run one full turn exactly like the web page does; return its first model call (+ log every event)."""
    first = None
    with open(STATE["log"], "a") as lf:
        for ev in turn_events(text):
            if ev["type"] == "call_done" and first is None: first = ev
            if ev["type"] in ("call_done", "turn_done"): lf.write(json.dumps({"user": text, "selftest": True, **ev}) + "\n")
    return first


def selftest():
    """Warm-up + proof that 'New session' keeps llama-server's prompt cache (system prompt + tool schemas)."""
    print("[selftest] warm-up turn (first call reads the full system prompt + tools) ...", flush=True)
    w = _first_call("Show me the stocks currently in my watchlist.")
    print(f"[selftest] warm-up first call: read {w['prefill_tok']} tokens ({w['cached_tok']} from cache) "
          f"prefill {w['prefill_s']} s + decode {w['decode_s']} s", flush=True)
    new_session()
    print("[selftest] New session -> probe turn ...", flush=True)
    p = _first_call("How much money do I have in my trading account?")
    tot = p["cached_tok"] + p["prefill_tok"]; pct = 100 * p["cached_tok"] / tot if tot else 0
    ok = pct >= 80
    print(f"[selftest] after New session: {p['cached_tok']} of {tot} prompt tokens reused from cache ({pct:.0f}%), "
          f"prefill {p['prefill_s']} s -> {'OK: New session keeps the cache' if ok else 'FAIL: cache NOT kept - do not use New session in the demo'}", flush=True)
    new_session()
    return {"warm": w, "probe": p, "reuse_pct": round(pct, 1), "ok": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080"); ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--scenario", default=None); ap.add_argument("--log", default="logs/demo_web.jsonl")
    ap.add_argument("--system-prompt", default="", help="C10: system prompt file")
    ap.add_argument("--sequential-calls", action="store_true", help="C10: one tool call per step")
    ap.add_argument("--selftest", action="store_true", help="warm-up turn + check that New session keeps the prompt cache")
    ap.add_argument("--model-name", default=os.environ.get("DEMO_MODEL", "?")); ap.add_argument("--cold-start", default=os.environ.get("DEMO_COLD", "?"))
    a = ap.parse_args()
    rs.HISTORY_REASONING = "drop"; rs.TRIM.update(on=True, max_items=10, max_chars=300)
    task = pick_scenario(a.scenario); assert task_split(task) == "dev"
    STATE.update(task=task, tools=openai_tools(task["involved_classes"], task.get("excluded_function", [])), log=a.log,
                 client=LlamaServerClient(a.server, cache_prompt=True, enable_thinking=True, max_tokens=2048),
                 client_nc=LlamaServerClient(a.server, cache_prompt=False, enable_thinking=True, max_tokens=2048), server_calls=0)
    STATE["sys_prompt"] = Path(a.system_prompt).read_text(encoding="utf-8").strip() if a.system_prompt else ""
    STATE["sequential"] = a.sequential_calls
    threading.Thread(target=hw_loop, daemon=True).start()
    STATE["info"] = {"model": a.model_name, "cold_start": a.cold_start, "tools": len(STATE["tools"]),
                     "classes": " + ".join(task["involved_classes"]), "scenario": task["id"].rsplit("_", 1)[1],
                     "system_prompt_chars": len(STATE["sys_prompt"]), "sequential": STATE["sequential"]}
    print("stack:", {"system_prompt_chars": len(STATE["sys_prompt"]), "sequential": STATE["sequential"],
                     "trim": dict(rs.TRIM), "history_reasoning": rs.HISTORY_REASONING}, flush=True)
    new_session()
    if a.selftest:
        STATE["info"]["selftest"] = selftest()
    print(f"demo web UI on http://127.0.0.1:{a.port}  (scenario {task['id']}, dev split)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
