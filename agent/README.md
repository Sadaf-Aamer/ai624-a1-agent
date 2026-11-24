# A1 agent (M1) - v1

Agent loop for BFCL multi-turn tasks against llama-server. Standard library only.

## Setup
- `BFCL_ROOT` must point to `gorilla/berkeley-function-call-leaderboard` (sparse clone is enough).
- Tool subset: TradingBot (20) + MessageAPI (10) = 30 functions -> 33 long-context tasks.

## Commands (run from the repo root)
    # pipeline self-test (no model): must print "session success: 33/33"
    python -m agent.run_session --oracle --tasks all --run-name oracle_selftest

    # real run against llama-server, stateless (= spec baseline client)
    python -m agent.run_session --server http://127.0.0.1:8080 --tasks multi_turn_long_context_100 --run-name smoke

    # task suites and held-out split
    python -m agent.run_session --oracle --suite all            # 33 BFCL + 6 custom = 39/39
    python -m agent.run_session --server ... --suite all --split test --run-name <name>

    # exact session length of every task in Qwen3 tokens (needs any llama-server with a Qwen3-1.7B GGUF)
    python -m agent.measure_tokens --server http://127.0.0.1:8080 --suite all

## Output (results/<run-name>/)
- `config.json`   - client settings (cache_prompt, temperature, thinking, max_tokens, seed)
- `steps.jsonl`   - one line per model call: new/cached prompt tokens, prefill/decode ms, tool time, call validity
- `sessions.jsonl`- one line per task: success (official BFCL checker), validity, totals, time to first call

## Design choices (record in report)
- Baseline client: `cache_prompt=false` (every call re-processes the full history), all 30 schemas in the system prompt via the chat template, no grammar, temperature 0, thinking OFF, max 512 new tokens, max 20 steps per turn (BFCL's limit).
- Call validity = existing tool + JSON-parsable args + required/unknown/type checks against the schema.
- Session success = BFCL `multi_turn_checker` (backend state + responses must match ground truth after every turn).

## Tasks
- `--suite bfcl`: 33 BFCL v4 long-context tasks using only TradingBot + MessageAPI. Split: odd task number = test (18), even = dev (15).
- `--suite custom`: 6 custom long tasks (`tasks/custom_long_tasks.jsonl`, built by `tasks/build_custom_tasks.py`), 9 turns each,
  long via repeated mid-sized tools (watchlist, order details, sector lists), no get_stock_info. c01, c02, c04 need a detail
  from turn 0 in the last turn (early-detail). Split: test = c01, c02, c05; dev = c03, c04, c06.
