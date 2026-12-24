# AI624 Project A1: Long-Context Tool-Calling Agent on a Raspberry Pi 5

**Group 10:** Muhammad Mubashar Ali (24280037) · Sadaf Aamer (25280007) · Gohar Nayyab (24280025) · Anoosha Tahir (24280077)

A tool-calling agent (Qwen3-1.7B + llama.cpp) runs the BFCL multi-turn long-context tasks fully on a Raspberry Pi 5 (8 GB, CPU only). Starting from a BF16 baseline, we applied 10 changes one at a time. Each change was measured on the Pi (time, energy, memory, time to first call) and for accuracy on a host (Kaggle, 2× T4, 3 seeds).

## Result: baseline vs final stack (Change 10)

| | Baseline (BF16) | Final (C10) |
|---|---|---|
| Session time (Pi, t101 + t111 + t149) | 1,866 min | **28.6 min** (65× shorter) |
| Energy | 591.9 kJ | **9.8 kJ** (−98.3%) |
| Peak memory | 5.70 GiB | **3.51 GiB** |
| Time to first call (cold) | 39.1 min | **2.4 min** |
| Host accuracy (turns passed /103) | 42 | **71.7** (3-seed mean) |

Eight changes were kept (C1–C6, C8, C10). Both pruning variants (C7-B, C7-C) were discarded. C9 (Hessian mixed precision) is an additional experiment and is not counted. The full analysis is in the report.

## Folder guide

| Folder | What is in it |
|---|---|
| `agent/` | Agent loop, BFCL environment, llama-server client, scoring (standard library only). See `agent/README.md`. |
| `tasks/` | 6 custom long tasks and the script that builds them |
| `tests/` | Per-turn scorer test |
| `scripts/` | Pi run scripts (`run_*.sh`), measurement tools, patches, demo |
| `notebooks/` | All Kaggle notebooks (host accuracy, pruning, AWQ) |
| `logs/` | All Pi runs: agent sessions, benchmarks, KLD, TTFC, power, thermal |
| `host_eval_baseline/` | Host accuracy of the baseline (BF16, F16, teacher-forced) |
| `host_eval_changes/` | Host accuracy of Changes 4–10, one folder per change, 3 seeds each |
| `results/` | Oracle self-tests and early host runs |
| `data/ch4c/` | Dev-split calibration and eval text (imatrix, KLD, AWQ, pruning). The KLD `.bin` files are not included because they are too large. |
| `notes/` | Lab notebook |

## Where to find each change

Pi log folders are named by run, not by change number: `ch7_awq_*` is **Change 8**, and `ch7_prune2_*` / `ch7_prune4_*` are **Change 7-B / 7-C**.

| Change | Pi logs (`logs/`) | Pi scripts (`scripts/`) | Host accuracy | Notebook (`notebooks/`) |
|---|---|---|---|---|
| Baseline BF16 | `baseA_bf16_*`, `baseB_bf16_*`, `ttfc_bf16_*` | `run_baseA.sh`, `run_baseB.sh` | `host_eval_baseline/BF16` | `AI624_A1_Experiments.ipynb` |
| C1 F16 | `change1_f16`, `baseB_f16*`, `ttfc_c1_*` | `run_baseB.sh` | `host_eval_baseline/F16` | `AI624_A1_Experiments.ipynb` |
| C2 threads | `ch2_*`, `ttfc_c2_*` | `run_ch2_*.sh` | not re-run (same model output) | none |
| C3 cache + drop reasoning | `ch3a_*`, `ch3b_*`, `ch3c_*`, `ttfc_c3_*` | `run_ch3_agent.sh`, `run_ch3c_agent.sh` | run `host_f16_ch3_cache_drop_faoff` (output in the notebook) | `AI624_A1_Experiments.ipynb` |
| C4 Q4_K_M + imatrix | `ch4*`, `ttfc_c4_*` | `run_ch4_*.sh`, `run_ch4c.sh`, `run_ch4h_recipes.sh`, `run_ch4i_mp_agent.sh`, `run_q8_c4.sh` | `host_eval_changes/Change_4_Quantization` | `c4_seed_host_eval.ipynb`, `c4_mp_host_eval.ipynb` |
| C5 K cache q8_0 | `ch5*`, `ttfc_c5_*` | `run_ch5_*.sh`, `run_ch5b_kld*.sh`, `run_q8_c5.sh` | `host_eval_changes/Change_5_and_Additional_Tests` | `c5_host_eval.ipynb` |
| C6 tool-output filter | `ch6*` | `run_ch6_trim.sh`, `run_ch6a_sens.sh`, `run_ch6b_overflow.sh` | `host_eval_changes/Change_6_Trim` (zips) | `c6_host_eval.ipynb` |
| C7 pruning + LoRA (B, C) ✗ | `ch7_prune2_*`, `ch7_prune4_*`, `ttfc_ch7_prune*` | `run_ch7_prune.sh`, `queue_ch7_C.sh` | `host_eval_changes/Change_7_Pruning` | `c7_prune_recover.ipynb`, `c7b_host_eval.ipynb`, `c7c_host_eval.ipynb` |
| C8 AWQ | `ch7_awq_*`, `ch8_awq_all.log`, `ttfc_ch7_awq_*` | `ch8_all.sh` | `host_eval_changes/Change_8_AWQ` | `c8_awq.ipynb`, `c8_host_eval.ipynb` |
| C9 Hessian MP (extra) | `ch9_*` | `hessian_mp.py`, `hessian_mp_no3.py` | none | none |
| C10 system prompt + sequential calls | `ch10_*`, `ttfc_ch10_*` | `run_ch10.sh`, `c8_system_prompt.txt` | `host_eval_changes/Change_10_Prompt` | `c10_host_eval.ipynb` |

Logs and scripts used by all changes:
- Memory: `logs/peakmem_lineage/`
- Thermal and power: `logs/thermal/`, `scripts/hw_log.sh`
- Latency: `scripts/latency_table.py`, `logs/latency_tables.md`
- TTFC: `scripts/ttfc.sh`, `scripts/ttfc_cfg.sh`
- Environment: `scripts/capture_env.sh`, `logs/env/`

## Versions

| Component | Version |
|---|---|
| Board | Raspberry Pi 5 Model B Rev 1.1, 8 GB, official active cooler, 27 W supply, 64 GB microSD |
| OS / kernel | Raspberry Pi OS Lite 64-bit (Debian 13 trixie), kernel `6.18.60+rpt-rpi-2712`, CPU governor `ondemand` |
| Toolchain | gcc 14.2.0, cmake 3.31.6, Python 3.13.5, git 2.47.3 |
| llama.cpp | fork `Sadaf-Aamer/llama.cpp`, branch `a1-baseline`, commit `9a080f44b` |
| BFCL | `ShishirPatil/gorilla` commit `6ea57973` + TA filler patch (`scripts/patch_bfcl.py`) |
| Model | `Qwen/Qwen3-1.7B` (Hugging Face revision `70d244cc`) |
| Host (accuracy) | Kaggle, 2× Tesla T4, CUDA build of the same llama.cpp commit |

Full environment snapshots: `logs/env/`. Each Pi run also saves its own `env.txt` (commit, server and client flags, model SHA-256).

## Setup and build

**1. llama.cpp on the Pi** (Release build, default CPU flags; CMake detects `-mcpu=cortex-a76+crc+crypto+dotprod`, OpenMP on; configure output in `logs/build_baseline_cmake.log`):
```bash
git clone https://github.com/Sadaf-Aamer/llama.cpp.git ~/llama.cpp
cd ~/llama.cpp && git checkout a1-baseline && git checkout 9a080f44b
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j 4
```
**On Kaggle** (accuracy runs), the same commit is built with CUDA:
`cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF`
(the notebooks do this themselves).

**2. BFCL:**
```bash
git clone --filter=blob:none --sparse https://github.com/ShishirPatil/gorilla.git ~/gorilla
cd ~/gorilla && git sparse-checkout set berkeley-function-call-leaderboard && git checkout 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
```

**3. Agent:**
```bash
git clone https://github.com/Sadaf-Aamer/ai624-a1-agent.git ~/a1-agent && cd ~/a1-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # nothing needed for the agent itself
export BFCL_ROOT=~/gorilla/berkeley-function-call-leaderboard
python scripts/patch_bfcl.py             # TA filler cap (required; the agent refuses to run without it)
```

## Quick check (no model, about 1 minute)

```bash
python -m agent.run_session --oracle --suite all --run-name oracle_check   # session success: 39/39
python -m tests.test_per_turn                                              # per-turn scorer agrees with BFCL
```

## Run the final stack (C10)

```bash
# server (Pi)
~/llama.cpp/build/bin/llama-server -m ~/models/qwen3-1.7b-awq-rec-Q4_K_M.gguf \
  -c 16384 -np 1 -t 3 -tb 4 -fa off -ctk q8_0 -ctv f16 --jinja --cache-ram 0 --host 127.0.0.1 --port 8080

# agent: 21 test tasks
python -m agent.run_session --server http://127.0.0.1:8080 --suite all --split test \
  --cache-prompt --history-reasoning drop --trim-tool-output \
  --system-prompt scripts/c8_system_prompt.txt --sequential-calls --run-name my_c10_run
```

Thinking is on and `--max-tokens 2048` by default. The benchmark runs had **no model-call limit**. The 20-call limit is used only in the live demo (`scripts/start_demo_web.sh`).

## Reproduce the reported results

Every Pi number in the report comes from one script run, and every accuracy number from one Kaggle notebook.

**Pi efficiency (time, energy, memory, TTFC):** one benchmark at a time, cooled below 50 °C, logger pinned to core 0.
```bash
bash scripts/run_ch10.sh        # final stack: agent on t101+t111+t149, then TTFC cold and warm on t111
```
Results go to `logs/<run>/`: `agent_stdout.txt` (session times), `hw.csv` (power, temperature, throttling; energy = power integrated over time), `server_mem.txt` (peak memory, VmHWM), `ttfc.txt` (TTFC). The scripts for every other change are in the per-change table above (`run_baseB.sh`, `run_ch2_*.sh` … `run_ch10.sh`); TTFC uses `scripts/ttfc_cfg.sh` and the latency table `scripts/latency_table.py`.

**Host accuracy (turns passed /103, 3 seeds):** open the change's notebook from `notebooks/` on Kaggle (GPU T4 ×2, Internet on, secret `GITHUB_TOKEN` with read access to this repo) and choose Run All. Each notebook pins the commits, checks the model's SHA-256, runs a pipeline self-test (39/39), and runs seeds 1234, 1 and 2. Results go to `host_eval_changes/` and `host_eval_baseline/`.

**Building the models:**
- `scripts/run_ch4_quant.sh`: quantizes the BF16 GGUF to Q8_0, Q4_K_M and Q4_0 with `llama-quantize`
- `scripts/run_ch4c.sh`: builds the importance matrices (own dev text in `data/ch4c/` and WikiText-2, `-c 512 --chunks 64`), quantizes with them and measures KLD against F16 (`llama-perplexity`, 20 × 512 tokens)
- `notebooks/c7_prune_recover.ipynb` (pruning + LoRA) and `notebooks/c8_awq.ipynb` (AWQ) produce F16 GGUFs with llama.cpp's `convert_hf_to_gguf.py`; these then get the same imatrix and Q4_K_M steps on the Pi

## Models

GGUF files are not in git (too large). The Kaggle notebooks download them from Google Drive (links are in each notebook's settings cell) and check their SHA-256:

| File | SHA-256 (first 8) | Used in |
|---|---|---|
| `Qwen3-1.7B-F16.gguf` | `3b73805d` | C1–C3 |
| `Qwen3-1.7B-Q4_K_M-imat-generic.gguf` | `effbcd3d` | C4–C6 |
| `Qwen3-1.7B-Q8_0.gguf` | `674c649e` | C4 comparison |
| `Qwen3-1.7B-Q4_0-imat-generic.gguf` | `b812d0d6` | C4 comparison |
| `Qwen3-1.7B-MP8.gguf` / `Qwen3-1.7B-MP4K.gguf` | `75c1034f` / `f31fa5b1` | C4 mixed precision |
| `qwen3-1.7b-prune2-rec-Q4_K_M.gguf` | `51c2cbe4` | C7-B |
| `qwen3-1.7b-prune4-rec-Q4_K_M.gguf` | `e6329d9e` | C7-C |
| `qwen3-1.7b-awq-Q4_K_M.gguf` (on the Pi: `qwen3-1.7b-awq-rec-Q4_K_M.gguf`, same file) | `246a0000` | C8, C10 |
