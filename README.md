# KV Cache Lifetime for LLM Agents

Simulation code for studying what an LLM serving system should do with an agent's
KV cache while the agent waits on a tool call: keep it on the GPU, move it to CPU
memory, or drop it and recompute it later.

The code extends the [Vidur-Agent](https://github.com/psu-paws/Vidur-Agent)
simulator (Qwen2.5-32B on 4× A100-80GB, TP4, vLLM-v1-style scheduler) with a CPU
memory tier, a PCIe transfer model, seven KV retention policies, prefetching,
background memory-construction jobs and scheduler-style emulation. All changes are
applied at run time; the simulator's own source is not modified.

## Repository layout

```
agentkv/
  run_project.py           runner: one simulation per input CSV
  agentkv_ext.py           extension: retention policies, CPU tier + PCIe model,
                           prefetch, scheduling modes, background-job priority
  qwen32b_support.py       registers Qwen2.5-32B and loads its prediction cache
  link_cache.py            links the prediction-cache tables for this checkout
  cluster_qwen32b_tp4.json replica configuration
  scripts/
    generate_inputs.py     builds every workload CSV (deterministic, stdlib only)
    run_all.sh             runs all 173 simulations (resumable, parallel)
    plot_results.py        figures and tables per experiment
  inputs/                  generated workload CSVs
  plots/                   reference figures and tables from the full sweep
```

## Requirements

- Python 3.11 (numpy 1.26 needs Python ≤ 3.12) and [uv](https://docs.astral.sh/uv/)
- A checkout of Vidur-Agent
- The Qwen2.5-32B A100 prediction cache, `cache_lite_qwen32b_a100_tp2_tp4.tar.gz` (~1.5 GB extracted)
- CPU only; about 1–2 GB of RAM per simulation process

## Setup

```bash
git clone https://github.com/psu-paws/Vidur-Agent.git
cd Vidur-Agent/Vidur-Agent
uv sync --python 3.11

# prediction cache
mkdir -p cache
cp /path/to/cache_lite_qwen32b_a100_tp2_tp4.tar.gz cache/

# this repository, placed (or symlinked) as agentkv/ inside the simulator checkout
ln -s /path/to/this/repo/agentkv agentkv

# extract the cache and link its tables (run again after moving the checkout)
uv run python agentkv/link_cache.py
```

With a symlink, results and plots are written into this repository.

## Reproduce

Run everything from the `Vidur-Agent/Vidur-Agent` directory.

```bash
# 0. (optional) regenerate the inputs; deterministic, gives identical files
uv run python agentkv/scripts/generate_inputs.py

# 1. smoke test (~15 s): one chat request of 1024 tokens.
#    Expected: TTFT 113.73 ms, TPOT 32.23 ms (identical to the unmodified simulator).
#    Agent-only columns (JCT, hit rate, KV wait) print "-" for chat-only input.
uv run python agentkv/run_project.py agentkv/inputs/e0_single_p1024.csv

# 2. one agent run (~1.5 min)
uv run python agentkv/run_project.py agentkv/inputs/e1_mix_rate_0.05.csv \
    --policy predictive --kv-tokens 600000 --out agentkv/results/try

# 3. full sweep: 173 simulations, resumable (skips finished runs)
DRY_RUN=1 bash agentkv/scripts/run_all.sh | head    # list what will run
JOBS=4 bash agentkv/scripts/run_all.sh               # or a subset: run_all.sh e0 e1

# 4. figures and tables -> agentkv/plots/<experiment>/ (headline results are named imp_*)
uv run python agentkv/scripts/plot_results.py
```

With `JOBS=4` the full sweep takes about 1.5–2.5 h. Choose `JOBS` based on free memory.

## Experiments

| Group | Question | Input(s) | Varies | Runs |
|---|---|---|---|---|
| e0 | Validation | `e0_single_p*`, `e0_chat_rate_*` | prompt length, chat load | 14 |
| e1 | RQ1: best retention policy | `e1_mix_rate_{0.05,0.075,0.1}` | 7 policies × load; 7 policies × GPU KV {941K, 750K, 600K, 450K} | 42 |
| e2 | RQ1 by gap length | `e2_gap_{0.02 … 300}` | 7 policies × fixed tool gap, 600K KV | 49 |
| e3 | RQ2: does prefetch hide PCIe time | `e3_sigma_{0.1,0.5,1}` | swap / prefetch / predictive × predictor (tool mean, oracle) × PCIe {50, 16} GB/s | 30 |
| e4 | RQ3: schedulers with background jobs | `e4_bg_rate_{0,0.02,0.05}` | orca / vllm / sarathi-2048 / sarathi-512 styles × background priority | 24 |
| s1 | Disaggregation | `e1_mix_rate_0.05` | single / dp2 / pd | 3 |
| s2 | Encrypted transfers | `e1_mix_rate_0.05` | encryption {off, 32, 16, 8, 4} GB/s for swap and predictive, vs. drop | 11 |

## Single-run options

```
--policy P            lru | keep | drop | swap | swap_prefetch | ttl | predictive
--kv-tokens N         GPU KV cache size (default 941,568 tokens = 4× A100-80GB)
--gap-predictor X     tool_mean (default) | oracle (upper bound)
--ttl-s S             ttl hold time (default 2)
--keep-threshold-s S  predictive: keep if the predicted gap < S (default 1)
--pcie-gbps G         host<->GPU bandwidth per direction for the replica (default 50)
--crypto-gbps G       encryption throughput (default 0 = off)
--cpu-kv-tokens N     CPU tier capacity (default 4M tokens ≈ 1 TB)
--sched M             mixed | prefill_first      --chunk-size N   (<= 4096)
--bg-priority P       fcfs | low                 --setup S        single | dp2 | pd
--write-tokens        also write tokens.csv (large)
```

## Output

Each run writes to `<out>/<input>/`:

- `requests.csv`: one row per turn
- `sessions.csv`: job completion time per session
- `steps.csv`: one row per model step
- `transfers.csv`: every PCIe copy
- `summary.json`: headline metrics (JCT, TTFT, TPOT, hit rate, pinned memory, PCIe traffic, KV wait, policy events)

`agentkv/results/` is not tracked; regenerate it with the steps above.
