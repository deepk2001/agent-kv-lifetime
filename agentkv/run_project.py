"""
run_project.py -- simulate LLM agent sessions on Qwen2.5-32B (4 simulated A100s, TP4)
and decide what happens to each session's KV cache while it waits on a tool.

Built on the Vidur-Agent simulator and its Qwen2.5-32B prediction cache (Vidur-Agent, vLLM-v1-like
scheduler, cache/cache_lite_qwen32b_a100_tp2_tp4.tar.gz), plus agentkv_ext.py:
KV retention policies, a CPU tier behind a PCIe model, prefetch, and scheduling modes.
Prefix caching is always on (it is how a turn reuses the previous turn's KV).

Usage (from Vidur-Agent/):
  python agentkv/run_project.py INPUT.csv [INPUT.csv ...] [options]

Main options:
  --policy P          lru (default) | keep | drop | swap | swap_prefetch | ttl | predictive
  --kv-tokens N       GPU KV cache size in tokens (default: what fits, ~941K tokens)
  --sched M           mixed (default, vLLM-v1) | prefill_first (vLLM-v0-like)
  --chunk-size N      token budget per step, max 4096 (small = Sarathi-Serve-like)
  --bg-priority P     fcfs (default) | low (background jobs wait behind agent turns)
  --pcie-gbps G       host<->GPU bandwidth per direction for the replica (default 50)
  --crypto-gbps G     encryption throughput on CPU transfers (default 0 = off)
  --gap-predictor X   tool_mean (default) | oracle   (what swap_prefetch/predictive use)
  --ttl-s S           ttl policy hold time (default 2)
  --keep-threshold-s  predictive: keep when the predicted gap is below this (default 1)
  --setup S           single (default) | dp2 | pd   (dp2/pd only with --policy lru)
  --out DIR           results root (default agentkv/results)

INPUT.csv format: see agentkv/scripts/generate_inputs.py (one row per turn; later
turns arrive when the previous turn finishes plus its tool_s).

For each input file, results go to <out>/<file name>/:
  requests.csv   one row per turn: TTFT, TPOT, e2e, cached tokens, KV wait, worst gap
  sessions.csv   one row per session: job completion time (JCT) and totals
  steps.csv      one row per model step: duration, tokens, KV use, pinned blocks
  transfers.csv  one row per PCIe copy (swap out / swap in)
  summary.json   every headline metric for this run (what the plots read)

Nothing runs on a GPU; step times come from Vidur's prediction tables.
"""

import argparse
import atexit
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(LAB_DIR)
sys.path.insert(0, LAB_DIR)
CLUSTER = os.path.join(LAB_DIR, "cluster_qwen32b_tp4.json")
SETUPS = ("single", "dp2", "pd")
BLOCK = 16
MAX_CONTEXT = 131072     # Qwen2.5-32B with YaRN; the tables cover 600K KV tokens
MAX_CHUNK = 4096         # largest prefill chunk the prediction tables cover
BATCH_SIZE_CAP = 256
SHARED_ID_BASE = 1_000   # block ids of the shared system prompt
SESSION_ID_BASE = 10_000_000
SESSION_ID_STRIDE = 1_000_000
COLUMNS = ["session", "turn", "kind", "arrival_s", "prompt_len", "output_len",
           "shared_len", "tool", "tool_s", "tool_pred_s"]


# ── Input ──────────────────────────────────────────────────────────────────────

def load_turns(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, comment="#", skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        sys.exit(f"{path}: missing column(s) {sorted(missing)}")
    df = df.sort_values(["session", "turn"], kind="stable").reset_index(drop=True)
    for col in ("session", "turn", "prompt_len", "output_len", "shared_len"):
        df[col] = df[col].astype(int)
    df["tool_s"] = df["tool_s"].astype(float)
    df["tool_pred_s"] = df["tool_pred_s"].astype(float)
    df["kind"] = df["kind"].astype(str).str.strip()
    df["tool"] = df["tool"].astype(str).str.strip()

    problems = []
    if (df["prompt_len"] < 1).any() or (df["output_len"] < 1).any():
        problems.append("prompt_len and output_len must be >= 1")
    if (df["prompt_len"] + df["output_len"] > MAX_CONTEXT).any():
        problems.append(f"prompt + output must be <= {MAX_CONTEXT}")
    if not df["kind"].isin(["agent", "background", "chat"]).all():
        problems.append("kind must be agent, background or chat")
    for sid, g in df.groupby("session", sort=False):
        if list(g["turn"]) != list(range(len(g))):
            problems.append(f"session {sid}: turns must be 0..{len(g) - 1}")
            continue
        if pd.isna(g["arrival_s"].iloc[0]):
            problems.append(f"session {sid}: turn 0 needs arrival_s")
        p, o = g["prompt_len"].to_numpy(), g["output_len"].to_numpy()
        if (p[1:] < p[:-1] + o[:-1]).any():
            problems.append(f"session {sid}: each prompt must contain the previous prompt + output")
        if (g["shared_len"] > g["prompt_len"]).any():
            problems.append(f"session {sid}: shared_len > prompt_len")
        if len(problems) > 10:
            break
    if problems:
        sys.exit(f"{path}: " + "; ".join(problems[:10]))

    # Dense ids for Vidur: request = row, session = order of first appearance.
    df["sid"] = pd.factorize(df["session"])[0]
    df.insert(0, "request", range(len(df)))
    df["is_last"] = df.groupby("session")["turn"].transform("max") == df["turn"]
    return df


def block_ids(row) -> list:
    """Hash ids of the full 16-token blocks of prompt + output.

    A session's history only grows, so its block j never changes once full: block j
    gets one id per session. The first shared_len // 16 blocks are the shared system
    prompt and get the same ids in every session."""
    n = (row.prompt_len + row.output_len) // BLOCK
    shared = row.shared_len // BLOCK
    base = SESSION_ID_BASE + row.sid * SESSION_ID_STRIDE
    return [SHARED_ID_BASE + j if j < shared else base + j for j in range(n)]


# ── One simulation (runs in its own process) ──────────────────────────────────

def cluster_file(setup: str, vidur_dir: str) -> str:
    if setup == "single":
        return CLUSTER
    with open(CLUSTER) as f:
        cluster = json.load(f)
    group = cluster["replica_groups"][0]
    if setup == "dp2":
        cluster["replica_groups"] = [dict(group, num_replicas=2)]
    else:
        pd_replica = dict(group["replica_config"], pd_disaggregation=True)
        cluster["replica_groups"] = [
            dict(group, role="prefill", num_replicas=1, replica_config=pd_replica),
            dict(group, role="decode", num_replicas=1, replica_config=pd_replica),
        ]
        cluster["replica_groups_pools"] = [{"prefill": [0], "decode": [1], "cross_node": False}]
    path = os.path.join(vidur_dir, "cluster.json")
    with open(path, "w") as f:
        json.dump(cluster, f, indent=2)
    return path


def pct(series, q):
    s = pd.Series(series).dropna()
    return float(np.percentile(s, q)) if len(s) else float("nan")


def simulate(args, input_path: str, out_dir: str) -> None:
    os.chdir(REPO_DIR)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    turns = load_turns(input_path)
    vidur_dir = os.path.join(out_dir, "vidur")
    os.makedirs(vidur_dir, exist_ok=True)

    trace_path = os.path.join(vidur_dir, "trace.csv")
    pd.DataFrame({
        "request_id": turns["request"],
        "session_id": turns["sid"],
        "turn_id": turns["turn"],
        "num_prefill_tokens": turns["prompt_len"],
        "num_decode_tokens": turns["output_len"],
        "block_hash_ids": [json.dumps(block_ids(r)) for r in turns.itertuples()],
        "block_size": BLOCK,
        "inter_request_latency": turns["tool_s"],
    }).to_csv(trace_path, index=False)

    sys.argv = [
        "vidur",
        "--synthetic_request_generator_config_num_requests", str(len(turns)),
        "--length_generator_config_type", "trace",
        "--trace_request_length_generator_config_trace_file", trace_path,
        "--interval_generator_config_type", "static",
        "--global_scheduler_config_type", "load_aware",
        "--replica_scheduler_config_type", "vllm_v1",
        "--vllm_v1_scheduler_config_chunk_size", str(args.chunk_size),
        "--vllm_v1_scheduler_config_batch_size_cap", str(BATCH_SIZE_CAP),
        "--cache_config_enable_prefix_caching",
        *(["--cache_config_num_blocks", str(args.kv_tokens // BLOCK)] if args.kv_tokens else []),
        "--cluster_config_replica_groups_config", cluster_file(args.setup, vidur_dir),
        *(["--kv_cache_bring_back"] if args.setup == "pd" else []),
        "--random_forest_execution_time_predictor_config_cache_mode", "require_cache",
        "--metrics_config_no_timestamp",
        "--metrics_config_output_dir", vidur_dir,
    ]

    import qwen32b_support
    qwen32b_support.apply()
    import agentkv_ext as ext

    infos = {
        int(r.request): ext.TurnInfo(
            session=int(r.sid), turn=int(r.turn), kind=r.kind, tool=r.tool,
            tool_s=float(r.tool_s), tool_pred_s=float(r.tool_pred_s),
            is_last=bool(r.is_last), shared_blocks=int(r.shared_len) // BLOCK)
        for r in turns.itertuples()
    }
    agent = ext.install(ext.ExtConfig(
        policy=args.policy, ttl_s=args.ttl_s, keep_threshold_s=args.keep_threshold_s,
        gap_predictor=args.gap_predictor, prefetch_margin_s=args.prefetch_margin_s,
        pcie_gbps=args.pcie_gbps, pcie_latency_ms=args.pcie_latency_ms,
        crypto_gbps=args.crypto_gbps, cpu_kv_tokens=args.cpu_kv_tokens,
        queued_hold_s=args.queued_hold_s,
        sched_mode=args.sched, bg_priority=args.bg_priority, block_size=BLOCK), infos)

    from vidur.config import SimulationConfig
    from vidur.entities.batch import Batch
    from vidur.events.request_arrival_event import RequestArrivalEvent
    from vidur.simulator import Simulator
    from vidur.utils.random import set_seeds

    # Record every step, and token times per request (for worst gaps).
    steps, seen = [], {}
    last_tok, worst_gap, n_tok = {}, {}, {}
    tokens = [] if args.write_tokens else None
    orig_batch_end = Batch.on_batch_end
    kv_capacity = {}

    def on_batch_end(batch, time):
        orig_batch_end(batch, time)
        rid = batch.replica_id.id if hasattr(batch.replica_id, "id") else batch.replica_id
        step = len(steps)
        sched = kv_capacity.get(rid)
        steps.append({
            "step": step, "gpu_group": rid,
            "start_s": batch.scheduled_at, "end_s": time,
            "duration_ms": (time - batch.scheduled_at) * 1e3,
            "batch_size": batch.size,
            "prefill_tokens": batch.num_prefill_tokens,
            "decode_tokens": batch.num_decode_tokens,
            "kv_used_frac": sched._kv_cache_manager.usage if sched else float("nan"),
            "pinned_blocks": agent.pinned_blocks,
        })
        for request in batch.requests:
            seen[request.id] = request
            if request.is_prefill_complete:
                k = n_tok.get(request.id, 0) + 1
                n_tok[request.id] = k
                if k > 1:
                    gap = (time - last_tok[request.id]) * 1e3
                    if gap > worst_gap.get(request.id, (0, 0))[0]:
                        worst_gap[request.id] = (gap, k)
                last_tok[request.id] = time
                if tokens is not None:
                    tokens.append({"request": request.id, "token": k, "time_s": time, "step": step})

    Batch.on_batch_end = on_batch_end

    config = SimulationConfig.create_from_cli_args()
    set_seeds(config.seed)
    simulator = Simulator(config)
    atexit.unregister(simulator._write_output)   # Vidur's own plots; we write our own
    for rid, sched in simulator._scheduler._replica_schedulers.items():
        kv_capacity[rid.id if hasattr(rid, "id") else rid] = sched

    # Turn 0 of every session arrives at its arrival_s (later turns are chained
    # by Vidur: previous turn's completion + its tool_s).
    arrival = dict(zip(turns["request"], turns["arrival_s"]))
    first = [e._request for e in simulator._event_queue]
    simulator._event_queue = []
    for request in first:
        t = float(arrival[request.id])
        request._arrived_at = request._queued_at = t
        simulator._add_event(RequestArrivalEvent(t, request))

    simulator.run()
    agent.finish()
    end_time = simulator._time

    # ── Per-turn results ──
    rows = []
    for r in turns.itertuples():
        req = seen.get(r.request)
        if req is None or not req.completed:
            sys.exit(f"request {r.request} did not finish; the simulation stalled")
        extra = agent.per_request.get(r.request, {})
        gap = worst_gap.get(r.request)
        rows.append({
            "request": r.request, "session": r.session, "turn": r.turn, "kind": r.kind,
            "arrival_s": req.arrived_at, "prompt_len": r.prompt_len, "output_len": r.output_len,
            "cached_tokens": req.num_prefill_tokens_cached,
            "kv_state": extra.get("kv_state", "new"),
            "kv_wait_ms": (extra.get("kv_ready_s", req.arrived_at) - req.arrived_at) * 1e3,
            "queue_ms": (req.scheduled_at - req.arrived_at) * 1e3,
            "ttft_ms": (req.prefill_completed_at - req.arrived_at) * 1e3,
            "tpot_ms": ((req.completed_at - req.prefill_completed_at) / (r.output_len - 1) * 1e3
                        if r.output_len > 1 else float("nan")),
            "e2e_s": req.completed_at - req.arrived_at,
            "finish_s": req.completed_at,
            "worst_gap_ms": gap[0] if gap else float("nan"),
            "worst_gap_token": gap[1] if gap else pd.NA,
            "tool": r.tool, "tool_s": r.tool_s,
            "restarts": req.num_restarts,
        })
    req_df = pd.DataFrame(rows)
    req_df.round(3).to_csv(os.path.join(out_dir, "requests.csv"), index=False)

    sess = req_df.groupby("session", sort=False).agg(
        kind=("kind", "first"), turns=("turn", "count"),
        start_s=("arrival_s", "first"), end_s=("finish_s", "last"),
        llm_s=("e2e_s", "sum"), tool_s=("tool_s", "sum"),
        kv_wait_s=("kv_wait_ms", lambda x: x.sum() / 1e3),
        prompt_tokens=("prompt_len", "sum"), cached_tokens=("cached_tokens", "sum"),
        restarts=("restarts", "sum")).reset_index()
    sess["jct_s"] = sess["end_s"] - sess["start_s"]
    sess.round(3).to_csv(os.path.join(out_dir, "sessions.csv"), index=False)

    steps_df = pd.DataFrame(steps)
    steps_df.round(6).to_csv(os.path.join(out_dir, "steps.csv"), index=False)
    pd.DataFrame(agent.transfers, columns=["dir", "session", "tokens", "submit_s", "start_s",
                                           "end_s", "reason"]).round(6).to_csv(
        os.path.join(out_dir, "transfers.csv"), index=False)
    if tokens is not None:
        pd.DataFrame(tokens).to_csv(os.path.join(out_dir, "tokens.csv"), index=False)

    # ── Summary ──
    agents = req_df[req_df["kind"] == "agent"]
    later = agents[agents["turn"] > 0]
    bg = req_df[req_df["kind"] == "background"]
    asess = sess[sess["kind"] == "agent"]
    first_arrival = req_df["arrival_s"].min()
    makespan = end_time - first_arrival
    capacity_blocks = next(iter(kv_capacity.values()))._kv_cache_manager.block_pool.num_gpu_blocks
    if len(steps_df):
        dur = (steps_df["end_s"] - steps_df["start_s"]).clip(lower=0)
        busy = dur.sum()
        kv_used = float((steps_df["kv_used_frac"] * dur).sum() / busy) if busy else float("nan")
    else:
        busy, kv_used = 0.0, float("nan")
    summary = {
        "input": os.path.basename(input_path),
        "policy": args.policy, "sched": args.sched, "chunk_size": args.chunk_size,
        "setup": args.setup, "bg_priority": args.bg_priority,
        "kv_tokens": int(capacity_blocks * BLOCK), "pcie_gbps": args.pcie_gbps,
        "crypto_gbps": args.crypto_gbps, "gap_predictor": args.gap_predictor,
        "ttl_s": args.ttl_s, "keep_threshold_s": args.keep_threshold_s,
        "sessions": int(len(sess)), "turns": int(len(req_df)),
        "makespan_s": makespan,
        "gpu_busy_frac": busy / makespan if makespan > 0 else float("nan"),
        "throughput_tok_s": float(req_df["output_len"].sum() / makespan) if makespan > 0 else 0.0,
        "jct_mean_s": float(asess["jct_s"].mean()) if len(asess) else float("nan"),
        "jct_p50_s": pct(asess["jct_s"], 50), "jct_p90_s": pct(asess["jct_s"], 90),
        "jct_p99_s": pct(asess["jct_s"], 99),
        "jct_minus_tool_mean_s": float((asess["jct_s"] - asess["tool_s"]).mean()) if len(asess) else float("nan"),
        "ttft_p50_ms": pct(agents["ttft_ms"], 50), "ttft_p90_ms": pct(agents["ttft_ms"], 90),
        "ttft_p99_ms": pct(agents["ttft_ms"], 99),
        "ttft_later_p50_ms": pct(later["ttft_ms"], 50), "ttft_later_p99_ms": pct(later["ttft_ms"], 99),
        "tpot_mean_ms": float(agents["tpot_ms"].mean()) if len(agents) else float("nan"),
        "tpot_p99_ms": pct(agents["tpot_ms"], 99),
        "worst_gap_p99_ms": pct(agents["worst_gap_ms"], 99),
        "queue_p99_ms": pct(agents["queue_ms"], 99),
        "kv_wait_mean_ms": float(later["kv_wait_ms"].mean()) if len(later) else 0.0,
        "kv_wait_p99_ms": pct(later["kv_wait_ms"], 99),
        "prompt_tokens": int(req_df["prompt_len"].sum()),
        "cached_tokens": int(req_df["cached_tokens"].sum()),
        "recomputed_tokens": int((req_df["prompt_len"] - req_df["cached_tokens"]).sum()),
        "hit_rate_later": float(later["cached_tokens"].sum() / later["prompt_len"].sum()) if len(later) else float("nan"),
        "restarts": int(req_df["restarts"].sum()),
        "kv_used_frac_mean": kv_used,
        "pinned_frac_mean": agent.stats["pinned_block_s"] / (capacity_blocks * makespan) if makespan > 0 else 0.0,
        "pcie_d2h_gb": agent.d2h.total_bytes / 1e9, "pcie_h2d_gb": agent.h2d.total_bytes / 1e9,
        "pcie_busy_frac": max(agent.d2h.busy_s, agent.h2d.busy_s) / makespan if makespan > 0 else 0.0,
        "bg_jobs": int(len(bg)),
        "bg_e2e_mean_s": float(bg["e2e_s"].mean()) if len(bg) else float("nan"),
        "bg_e2e_p99_s": pct(bg["e2e_s"], 99),
        "chat_ttft_p50_ms": pct(req_df[req_df["kind"] == "chat"]["ttft_ms"], 50),
        "chat_ttft_p99_ms": pct(req_df[req_df["kind"] == "chat"]["ttft_ms"], 99),
        "chat_tpot_mean_ms": float(req_df[req_df["kind"] == "chat"]["tpot_ms"].mean()),
        **{f"n_{k}": v for k, v in agent.stats.items()},
    }
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({k: (None if isinstance(v, float) and math.isnan(v) else v)
                   for k, v in summary.items()}, f, indent=2)


# ── Driver ─────────────────────────────────────────────────────────────────────

SHOW = [("sessions", "{:.0f}"), ("jct_mean_s", "{:.1f}"), ("jct_p90_s", "{:.1f}"),
        ("ttft_p50_ms", "{:.0f}"), ("ttft_p99_ms", "{:.0f}"), ("tpot_mean_ms", "{:.2f}"),
        ("hit_rate_later", "{:.3f}"), ("kv_wait_p99_ms", "{:.0f}"),
        ("pcie_d2h_gb", "{:.1f}"), ("restarts", "{:.0f}"), ("n_forced_releases", "{:.0f}")]


def print_summary(results: list) -> None:
    rows = []
    for input_path, out_dir in results:
        with open(os.path.join(out_dir, "summary.json")) as f:
            s = json.load(f)
        row = {"file": os.path.basename(input_path)}
        for key, fmt in SHOW:
            v = s.get(key)
            if v is None and key in ("ttft_p50_ms", "ttft_p99_ms", "tpot_mean_ms"):
                v = s.get("chat_" + key)     # chat-only inputs (E0): show chat metrics
                fmt = "{:.2f}"
            row[key] = "-" if v is None else fmt.format(v)
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    import agentkv_ext as ext
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="input CSV file(s)")
    p.add_argument("--policy", choices=ext.POLICIES, default="lru")
    p.add_argument("--kv-tokens", type=int, default=0,
                   help="GPU KV cache size in tokens (default: what fits in GPU memory)")
    p.add_argument("--sched", choices=ext.SCHED_MODES, default="mixed")
    p.add_argument("--chunk-size", type=int, default=MAX_CHUNK)
    p.add_argument("--bg-priority", choices=("fcfs", "low"), default="fcfs")
    p.add_argument("--pcie-gbps", type=float, default=50.0)
    p.add_argument("--pcie-latency-ms", type=float, default=0.05)
    p.add_argument("--crypto-gbps", type=float, default=0.0)
    p.add_argument("--cpu-kv-tokens", type=int, default=4_000_000)
    p.add_argument("--queued-hold-s", type=float, default=2.0,
                   help="max time swapped-in KV stays pinned while its turn is queued")
    p.add_argument("--gap-predictor", choices=("tool_mean", "oracle"), default="tool_mean")
    p.add_argument("--ttl-s", type=float, default=2.0)
    p.add_argument("--keep-threshold-s", type=float, default=1.0)
    p.add_argument("--prefetch-margin-s", type=float, default=0.010)
    p.add_argument("--setup", choices=SETUPS, default="single")
    p.add_argument("--write-tokens", action="store_true", help="also write tokens.csv")
    p.add_argument("--out", default=os.path.join(LAB_DIR, "results"))
    p.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    return p


FORWARD = ["policy", "kv_tokens", "sched", "chunk_size", "bg_priority", "pcie_gbps",
           "pcie_latency_ms", "crypto_gbps", "cpu_kv_tokens", "queued_hold_s", "gap_predictor", "ttl_s",
           "keep_threshold_s", "prefetch_margin_s", "setup", "out"]


def main() -> None:
    args = build_parser().parse_args()
    if not 1 <= args.chunk_size <= MAX_CHUNK:
        sys.exit(f"--chunk-size must be between 1 and {MAX_CHUNK}")
    if args.setup != "single" and args.policy != "lru":
        sys.exit("--policy other than lru needs --setup single")

    results = []
    for input_path in args.inputs:
        input_path = os.path.abspath(input_path)
        name = os.path.splitext(os.path.basename(input_path))[0]
        out_dir = os.path.abspath(os.path.join(args.out, name))
        if args.one:
            simulate(args, input_path, out_dir)
            return
        turns = load_turns(input_path)   # report input mistakes before simulating
        longest = int((turns["prompt_len"] + turns["output_len"]).max())
        if args.kv_tokens and args.kv_tokens < longest + 4096:
            sys.exit(f"{input_path}: --kv-tokens must hold the longest turn "
                     f"({longest} tokens) plus room; use at least {longest + 4096}")

        print(f"[run_project] {os.path.basename(input_path)} ...", flush=True)
        log_path = out_dir + ".log"
        os.makedirs(out_dir, exist_ok=True)
        cmd = [sys.executable, os.path.abspath(__file__), "--one", input_path]
        for key in FORWARD:
            cmd += [f"--{key.replace('_', '-')}", str(getattr(args, key))]
        if args.write_tokens:
            cmd.append("--write-tokens")
        with open(log_path, "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        if code != 0:
            with open(log_path) as log:
                print(log.read()[-3000:])
            sys.exit(f"[run_project] {input_path} failed (log: {log_path})")
        results.append((input_path, out_dir))

    print()
    print_summary(results)
    out = os.path.abspath(args.out)
    if out.startswith(os.getcwd() + os.sep):
        out = os.path.relpath(out)
    print(f"\nResults: {out}/<file name>/ (requests, sessions, steps, transfers .csv; summary.json)")


if __name__ == "__main__":
    main()
