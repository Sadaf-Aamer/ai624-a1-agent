"""Apply the TA-prescribed cap on BFCL's long-context filler lists (idempotent).

TradingBot pads some outputs with long filler lists; Qwen3 tokenizes each digit separately,
so one get_stock_info call was ~31.6k tokens. The TA's fix appends these lines to the END of
long_context.py (nothing else changes; filler is never part of the backend state, so scoring
is unaffected):

    MA_5_EXTENSION = MA_5_EXTENSION[:500]
    MA_20_EXTENSION = MA_20_EXTENSION[:500]
    WATCH_LIST_EXTENSION = WATCH_LIST_EXTENSION[:500]
    TRANSACTION_HISTORY_EXTENSION = TRANSACTION_HISTORY_EXTENSION[:100]

Our agent imports BOTH the tool backends and BFCL's checker from the same BFCL_ROOT source
tree, so patching that one file covers both. If bfcl_eval is ALSO pip-installed on a machine,
patch that copy too (this script prints where Python would import it from).

Usage:  python scripts/patch_bfcl.py            (uses $BFCL_ROOT)
        python scripts/patch_bfcl.py --check    (report only)
"""
import argparse
import os
import sys
from pathlib import Path

PATCH_MARKER = "# --- A1/TA patch: cap long-context filler (applied by scripts/patch_bfcl.py) ---"
PATCH_LINES = [
    "MA_5_EXTENSION = MA_5_EXTENSION[:500]",
    "MA_20_EXTENSION = MA_20_EXTENSION[:500]",
    "WATCH_LIST_EXTENSION = WATCH_LIST_EXTENSION[:500]",
    "TRANSACTION_HISTORY_EXTENSION = TRANSACTION_HISTORY_EXTENSION[:100]",
]
REL = Path("bfcl_eval/eval_checker/multi_turn_eval/func_source_code/long_context.py")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    root = Path(os.environ.get("BFCL_ROOT", "")).expanduser()
    target = root / REL
    if not target.is_file():
        sys.exit(f"long_context.py not found under BFCL_ROOT='{root}'")
    text = target.read_text(encoding="utf-8")
    if PATCH_MARKER in text:
        print(f"already patched: {target}")
    elif a.check:
        print(f"NOT patched: {target}")
    else:
        with open(target, "a", encoding="utf-8") as f:
            f.write("\n\n" + PATCH_MARKER + "\n" + "\n".join(PATCH_LINES) + "\n")
        print(f"patched: {target}")

    sys.path.insert(0, str(root))
    from bfcl_eval.eval_checker.multi_turn_eval.func_source_code import long_context as lc
    print("imported from:", lc.__file__)
    for name in ("MA_5_EXTENSION", "MA_20_EXTENSION", "WATCH_LIST_EXTENSION", "TRANSACTION_HISTORY_EXTENSION"):
        print(f"  {name}: {len(getattr(lc, name))} entries")


if __name__ == "__main__":
    main()
