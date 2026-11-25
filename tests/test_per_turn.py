"""Self-test: free-running per-turn scoring must agree with BFCL's multi_turn_checker.

For every task we corrupt the ground-truth replay in random ways (drop a turn, drop a call,
change an argument, add an extra call) and check:  all turns passed  <=>  session valid.
Run:  python -m tests.test_per_turn
"""
import random
import re

from agent.bfcl_env import check_session, load_tasks
from agent.per_turn import score_turns


def corrupt(gt, rng):
    dec = [[list(t)] if t else [] for t in gt]
    turn = rng.randrange(len(gt))
    kind = rng.choice(["drop_turn", "drop_call", "change_arg", "extra_call", "none"])
    if kind == "drop_turn":
        dec[turn] = []
    elif kind == "drop_call" and dec[turn] and len(dec[turn][0]) > 1:
        dec[turn][0].pop(rng.randrange(len(dec[turn][0])))
    elif kind == "change_arg" and dec[turn]:
        i = rng.randrange(len(dec[turn][0]))
        dec[turn][0][i] = re.sub(r"\d", "7", dec[turn][0][i], count=1)
    elif kind == "extra_call" and dec[turn]:
        dec[turn][0].append("get_watchlist()")
    return dec, kind, turn


def main():
    rng = random.Random(0)
    tasks = load_tasks(suite="all")
    n = mismatches = 0
    kinds = {}
    for task in tasks:
        for _ in range(6):
            dec, kind, turn = corrupt(task["ground_truth"], rng)
            official = check_session(task, dec)["valid"]
            ours = score_turns(task, dec)
            agree = official == (ours["turns_passed"] == ours["turns_scored"])
            n += 1
            kinds.setdefault(kind, [0, 0])
            kinds[kind][0] += 1
            kinds[kind][1] += (not official)
            if not agree:
                mismatches += 1
                print("MISMATCH", task["id"], kind, turn, official, ours["turns_passed"], ours["turns_scored"])
    print(f"{n} corrupted sessions, {mismatches} mismatches; per kind [count, officially failed]: {kinds}")
    assert mismatches == 0


if __name__ == "__main__":
    main()
