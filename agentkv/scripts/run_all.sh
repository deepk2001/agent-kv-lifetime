#!/usr/bin/env bash
# Run every project simulation. From Vidur-Agent/ (on W135 or any machine with the cache):
#
#     bash agentkv/scripts/run_all.sh              # everything
#     bash agentkv/scripts/run_all.sh e0 e1        # only some experiment groups
#     JOBS=4 bash agentkv/scripts/run_all.sh       # 4 simulations at a time (default 2)
#     DRY_RUN=1 bash agentkv/scripts/run_all.sh    # just list what would run
#
# Groups: e0 (validation), e1 (RQ1 policies x load x GPU memory), e2 (RQ1 gap sweep),
#         e3 (RQ2 prefetch), e4 (RQ3 schedulers + background jobs),
#         s1 (stretch: PD disaggregation), s2 (stretch: encrypted CPU transfers).
#
# Each configuration writes to agentkv/results/<config>/<input>/. A run whose
# summary.json already exists is skipped, so rerunning resumes after an interruption.
# Failed runs are listed at the end (logs: agentkv/results/<config>/<input>.log).
#
# Every simulation is a single CPU process holding the prediction tables (~1-2 GB of
# RAM). Pick JOBS by RAM, not cores.

set -u
cd "$(dirname "$0")/../.."     # Vidur-Agent/

JOBS=${JOBS:-2}
RESULTS=${RESULTS:-agentkv/results}
IN=agentkv/inputs
GROUPS_TO_RUN=("$@")
[[ ${#GROUPS_TO_RUN[@]} -eq 0 ]] && GROUPS_TO_RUN=(e0 e1 e2 e3 e4 s1 s2)
QUEUE=$(mktemp)
trap 'rm -f "$QUEUE"' EXIT

want() { [[ " ${GROUPS_TO_RUN[*]} " == *" $1 "* ]]; }

run() {    # run CONFIG INPUT [run_project flags...]   -> queued
    local config=$1 input=$2; shift 2
    local done="$RESULTS/$config/$(basename "$input" .csv)/summary.json"
    [[ -f $done ]] && return
    printf '%q ' uv run python agentkv/run_project.py "$input" --out "$RESULTS/$config" "$@" >> "$QUEUE"
    echo >> "$QUEUE"
}

[[ -f $IN/e1_mix_rate_0.05.csv ]] || uv run python agentkv/scripts/generate_inputs.py

POLICIES=(lru keep drop swap swap_prefetch ttl predictive)
BASE=$IN/e1_mix_rate_0.05.csv     # KV sweep, E2-E4 and the stretch goals use this load
PRESSURE_KV=600000                 # GPU KV tokens with moderate memory pressure (E2, E3, S2)

# E0  validation: single requests vs. the unmodified simulator + chatbot load curve (no agent features)
if want e0; then
    for f in "$IN"/e0_single_p*.csv "$IN"/e0_chat_rate_*.csv; do run e0 "$f"; done
fi

# E1  RQ1: every policy x session arrival rate (full GPU memory),
#          and x GPU KV size at the base rate
if want e1; then
    for p in "${POLICIES[@]}"; do
        for f in "$IN"/e1_mix_rate_*.csv; do run "e1_${p}_kvfull" "$f" --policy "$p"; done
        for kv in 750000 600000 450000; do
            run "e1_${p}_kv$((kv / 1000))k" "$BASE" --policy "$p" --kv-tokens "$kv"
        done
    done
fi

# E2  RQ1 per gap range: every tool takes exactly G seconds
if want e2; then
    for p in "${POLICIES[@]}"; do
        for f in "$IN"/e2_gap_*.csv; do run "e2_${p}" "$f" --policy "$p" --kv-tokens $PRESSURE_KV; done
    done
fi

# E3  RQ2: on-demand swap vs prefetch (tool-mean predictor vs oracle), two PCIe speeds
if want e3; then
    for f in "$IN"/e3_sigma_*.csv; do
        for bw in 50 16; do
            run "e3_swap_bw$bw"            "$f" --policy swap          --pcie-gbps $bw --kv-tokens $PRESSURE_KV
            run "e3_prefetch_bw$bw"        "$f" --policy swap_prefetch --pcie-gbps $bw --kv-tokens $PRESSURE_KV
            run "e3_prefetch_oracle_bw$bw" "$f" --policy swap_prefetch --pcie-gbps $bw --kv-tokens $PRESSURE_KV --gap-predictor oracle
            run "e3_predictive_bw$bw"      "$f" --policy predictive    --pcie-gbps $bw --kv-tokens $PRESSURE_KV
            run "e3_predictive_oracle_bw$bw" "$f" --policy predictive  --pcie-gbps $bw --kv-tokens $PRESSURE_KV --gap-predictor oracle
        done
    done
fi

# E4  RQ3: scheduling style x background memory jobs (policy lru)
#     orca    = mixed steps, chunk 4096 (whole prompts up to 4096 in one step)
#     vllm    = prefill-first steps (decodes pause while prompts run), chunk 4096
#     sarathi = mixed steps, chunk 2048 / 512 (chunked prefill, stall-free decodes)
if want e4; then
    for f in "$IN"/e4_bg_rate_*.csv; do
        for prio in fcfs low; do
            run "e4_orca_$prio"    "$f" --sched mixed         --chunk-size 4096 --bg-priority $prio
            run "e4_vllm_$prio"    "$f" --sched prefill_first --chunk-size 4096 --bg-priority $prio
            run "e4_sarathi2048_$prio" "$f" --sched mixed     --chunk-size 2048 --bg-priority $prio
            run "e4_sarathi512_$prio"  "$f" --sched mixed     --chunk-size 512  --bg-priority $prio
        done
    done
fi

# S1  stretch: prefill/decode disaggregation (DistServe-style) vs 2 aggregated GPU groups
if want s1; then
    for setup in single dp2 pd; do run "s1_$setup" "$BASE" --setup $setup; done
fi

# S2  stretch: encrypted CPU transfers (confidential computing), swap vs recompute
if want s2; then
    run "s2_drop" "$BASE" --policy drop --kv-tokens $PRESSURE_KV
    for c in 0 32 16 8 4; do
        run "s2_swap_crypto$c"       "$BASE" --policy swap       --crypto-gbps $c --kv-tokens $PRESSURE_KV
        run "s2_predictive_crypto$c" "$BASE" --policy predictive --crypto-gbps $c --kv-tokens $PRESSURE_KV
    done
fi

TOTAL=$(grep -c . "$QUEUE" || true)
echo "[run_all] $TOTAL simulation(s) to run, $JOBS at a time"
if [[ -n ${DRY_RUN:-} ]]; then cat "$QUEUE"; exit 0; fi
# One queued command per line -> one sh per command, JOBS at a time (portable: GNU + BSD xargs).
[[ $TOTAL -eq 0 ]] || tr '\n' '\0' < "$QUEUE" |
    xargs -0 -n 1 -P "$JOBS" sh -c 'eval "$1" > /dev/null 2>&1 || echo "[run_all] FAILED: $1"' _

# List anything that still has no summary.json.
missing=0
while IFS= read -r line; do
    out=$(sed -E 's/.*--out ([^ ]+).*/\1/' <<< "$line")
    input=$(awk '{print $5}' <<< "$line")
    [[ -f "$out/$(basename "$input" .csv)/summary.json" ]] || { echo "  missing: $out/$(basename "$input" .csv)"; missing=1; }
done < "$QUEUE"
(( missing )) && { echo "[run_all] some runs failed; see the .log next to each result folder"; exit 1; }
echo "[run_all] done: $RESULTS/   next: uv run python agentkv/scripts/plot_results.py"
