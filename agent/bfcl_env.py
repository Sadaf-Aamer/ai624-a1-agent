"""BFCL multi-turn environment for the A1 agent.

Wraps the official BFCL multi-turn backends (TradingBot, MessageAPI, ...) so the agent can:
  * offer the tool schemas to the model in OpenAI "tools" format,
  * validate each tool call (existing tool + schema-valid arguments = "call validity"),
  * execute calls on live, stateful backend instances (long-context mode),
  * score a finished session with BFCL's own multi_turn_checker (= "session success").

Set BFCL_ROOT to the `berkeley-function-call-leaderboard` folder of the gorilla repo.
No pip install of BFCL is needed: the backends and checker are pure Python.
"""
from __future__ import annotations

import ast
import copy
import itertools
import json
import os
import sys
from pathlib import Path

# Tool subset for this project (spec: 20-30 functions, must include TradingBot).
# TradingBot (20 functions) + MessageAPI (10 functions) = 30 functions.
TOOL_SUBSET = ["TradingBot", "MessageAPI"]

_BACKENDS = {  # class name -> (python module file, function-doc file)
    "TradingBot": ("trading_bot", "trading_bot.json"),
    "MessageAPI": ("message_api", "message_api.json"),
    "TicketAPI": ("ticket_api", "ticket_api.json"),
    "MathAPI": ("math_api", "math_api.json"),
    "GorillaFileSystem": ("gorilla_file_system", "gorilla_file_system.json"),
    "TwitterAPI": ("posting_api", "posting_api.json"),
    "TravelAPI": ("travel_booking", "travel_booking.json"),
    "VehicleControlAPI": ("vehicle_control", "vehicle_control.json"),
}
_STATELESS = {"MathAPI"}
_TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "int": "integer", "any": None}
_run_counter = itertools.count()


def bfcl_root() -> Path:
    root = Path(os.environ.get("BFCL_ROOT", "")).expanduser()
    if not (root / "bfcl_eval").is_dir():
        raise RuntimeError(
            "Set BFCL_ROOT to the 'berkeley-function-call-leaderboard' folder "
            f"(currently: '{root}')"
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


# ---------------------------------------------------------------- tool schemas
def _convert_schema(node):
    """BFCL doc schema -> JSON Schema (dict->object, float->number, ...)."""
    if isinstance(node, list):
        return [_convert_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "type":
            mapped = _TYPE_MAP.get(value, value)
            if mapped is not None:
                out["type"] = mapped
        else:
            out[key] = _convert_schema(value)
    return out


def load_function_docs(class_name: str) -> list[dict]:
    doc_file = bfcl_root() / "bfcl_eval" / "data" / "multi_turn_func_doc" / _BACKENDS[class_name][1]
    with open(doc_file, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def openai_tools(classes: list[str], excluded: list[str] | tuple = ()) -> list[dict]:
    """All schemas for the involved classes, in OpenAI 'tools' format (order is fixed)."""
    tools = []
    for cls in classes:
        for doc in load_function_docs(cls):
            if doc["name"] in excluded:
                continue
            tools.append({
                "type": "function",
                "function": {
                    "name": doc["name"],
                    "description": doc["description"],
                    "parameters": _convert_schema(doc["parameters"]),
                },
            })
    return tools


# ---------------------------------------------------------------- tasks
CUSTOM_TASKS_FILE = Path(__file__).resolve().parent.parent / "tasks" / "custom_long_tasks.jsonl"


def task_split(task: dict) -> str:
    """Held-out split. BFCL tasks: odd task number = test, even = dev. Custom tasks carry their own."""
    if "split" in task:
        return task["split"]
    return "test" if int(task["id"].rsplit("_", 1)[1]) % 2 else "dev"


def load_tasks(category: str = "multi_turn_long_context", classes: list[str] | None = None,
               suite: str = "bfcl", split: str = "all") -> list[dict]:
    """suite: 'bfcl' (33 BFCL tasks), 'custom' (our long tasks) or 'all'; split: 'all' | 'test' | 'dev'."""
    tasks = []
    if suite in ("bfcl", "all"):
        tasks += _load_bfcl_tasks(category, classes)
    if suite in ("custom", "all"):
        with open(CUSTOM_TASKS_FILE, encoding="utf-8") as f:
            tasks += [json.loads(line) for line in f if line.strip()]
    if split != "all":
        tasks = [t for t in tasks if task_split(t) == split]
    return tasks


def _load_bfcl_tasks(category: str, classes: list[str] | None) -> list[dict]:
    """BFCL tasks whose involved classes are all inside the tool subset, with ground truth attached."""
    classes = set(classes or TOOL_SUBSET)
    data_dir = bfcl_root() / "bfcl_eval" / "data"
    with open(data_dir / f"BFCL_v4_{category}.json", encoding="utf-8") as f:
        tasks = [json.loads(line) for line in f if line.strip()]
    with open(data_dir / "possible_answer" / f"BFCL_v4_{category}.json", encoding="utf-8") as f:
        truth = {e["id"]: e["ground_truth"] for e in map(json.loads, f) if e}
    selected = []
    for t in tasks:
        if set(t["involved_classes"]) <= classes:
            t = dict(t)
            t["ground_truth"] = truth[t["id"]]
            selected.append(t)
    return selected


# ---------------------------------------------------------------- validation
def _type_ok(value, schema_type) -> bool:
    if schema_type is None:
        return True
    checks = {
        "string": lambda v: isinstance(v, str),
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "array": lambda v: isinstance(v, list),
        "object": lambda v: isinstance(v, dict),
    }
    return checks.get(schema_type, lambda v: True)(value)


def validate_args(schema: dict, args) -> tuple[bool, str]:
    """Light JSON-schema check: object, required keys, no unknown keys, top-level types."""
    if not isinstance(args, dict):
        return False, "arguments are not a JSON object"
    props = schema.get("properties", {})
    missing = [k for k in schema.get("required", []) if k not in args]
    if missing:
        return False, f"missing required argument(s): {missing}"
    unknown = [k for k in args if k not in props]
    if unknown:
        return False, f"unknown argument(s): {unknown}"
    for key, value in args.items():
        expected = props[key].get("type")
        if not _type_ok(value, expected):
            return False, f"argument '{key}' should be {expected}, got {type(value).__name__}"
        if "enum" in props[key] and value not in props[key]["enum"]:
            return False, f"argument '{key}' not in allowed values"
    return True, "ok"


def to_call_string(name: str, args: dict) -> str:
    """BFCL's call format, e.g. get_stock_info(symbol='NVDA')."""
    return f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"


def parse_call_string(call: str, param_order: list[str] | None = None) -> tuple[str, dict]:
    """Inverse of to_call_string (used by the oracle self-test).

    Ground truth sometimes uses positional arguments, e.g. get_stock_info('OMEG');
    param_order maps them to names (schema property order = method signature order).
    """
    node = ast.parse(call, mode="eval").body
    args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
    for i, pos in enumerate(node.args):
        args[(param_order or [])[i]] = ast.literal_eval(pos)
    return node.func.id, args


# ---------------------------------------------------------------- TA filler patch check
_FILLER_CAPS = {"MA_5_EXTENSION": 500, "MA_20_EXTENSION": 500,
                "WATCH_LIST_EXTENSION": 500, "TRANSACTION_HISTORY_EXTENSION": 100}


def bfcl_patch_status() -> dict:
    """Lengths of the long-context filler lists as actually imported (see scripts/patch_bfcl.py)."""
    root = bfcl_root()
    from bfcl_eval.eval_checker.multi_turn_eval.func_source_code import long_context as lc
    lengths = {k: len(getattr(lc, k)) for k in _FILLER_CAPS}
    return {"patched": all(lengths[k] <= cap for k, cap in _FILLER_CAPS.items()),
            "imported_from_bfcl_root": str(Path(lc.__file__).resolve()).startswith(str(root.resolve())),
            "lengths": lengths}


def require_patch() -> None:
    if os.environ.get("A1_ALLOW_UNPATCHED") == "1":
        return
    st = bfcl_patch_status()
    if not st["patched"] or not st["imported_from_bfcl_root"]:
        raise RuntimeError(f"BFCL long-context filler is not capped ({st}). Run: python scripts/patch_bfcl.py "
                           "(or set A1_ALLOW_UNPATCHED=1 to reproduce the old, unpatched numbers)")


# ---------------------------------------------------------------- live backends
class BFCLEnv:
    """Live backend instances for one task. Mirrors BFCL's execution semantics."""

    def __init__(self, task: dict, long_context: bool = True):
        require_patch()
        import importlib
        self.instances = {}
        self.owner = {}  # method name -> instance
        for cls in task["involved_classes"]:
            module = importlib.import_module(
                f"bfcl_eval.eval_checker.multi_turn_eval.func_source_code.{_BACKENDS[cls][0]}")
            inst = getattr(module, cls)()
            if cls not in _STATELESS:
                inst._load_scenario(copy.deepcopy(task["initial_config"].get(cls, {})),
                                    long_context=long_context)
            self.instances[cls] = inst
            for attr in dir(inst):
                if not attr.startswith("_") and callable(getattr(inst, attr)):
                    self.owner[attr] = inst
        tools = openai_tools(task["involved_classes"], task.get("excluded_function", []))
        self.schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}

    def validate(self, name: str, args) -> tuple[bool, str]:
        if name not in self.schemas or name not in self.owner:
            return False, f"unknown tool '{name}'"
        return validate_args(self.schemas[name], args)

    def execute(self, name: str, args: dict) -> str:
        """Run the call; return the tool output as text exactly as BFCL does."""
        try:
            result = getattr(self.owner[name], name)(**args)
        except Exception as exc:  # BFCL reports errors as text, not exceptions
            return f"Error during execution: {exc}"
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result)
        except (TypeError, ValueError):
            return str(result)


# ---------------------------------------------------------------- scoring
def check_session(task: dict, decoded: list[list[list[str]]]) -> dict:
    """Official BFCL multi-turn check: per-turn backend state + responses must match ground truth.

    decoded[turn][step] = list of call strings issued in that step.
    """
    bfcl_root()
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    # A fresh model name per run: BFCL caches backend instances in globals() by name.
    run_name = f"a1agent_run{next(_run_counter)}_{os.getpid()}"
    try:
        result = multi_turn_checker(decoded, task["ground_truth"], task,
                                    task["id"].rsplit("_", 1)[0], run_name)
    except Exception as exc:
        return {"valid": False, "error_type": "checker_exception", "error_message": str(exc)}
    return {k: v for k, v in result.items() if k in ("valid", "error_type", "error_message")}
