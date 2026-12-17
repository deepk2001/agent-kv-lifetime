#!/usr/bin/env python3
"""Plot the project results, one folder per experiment.

Reads agentkv/results/<config>/<input>/summary.json (written by run_project.py via
run_all.sh) and writes figures + summary tables under agentkv/plots/:

    e0/  validation (baseline match, chatbot load curve)
    e1/  RQ1 retention policies vs load and GPU memory
    e2/  RQ1 policies per tool-gap range
    e3/  RQ2 prefetch vs on-demand swap
    e4/  RQ3 scheduling style with background jobs
    s1/  stretch: PD disaggregation
    s2/  stretch: encrypted CPU transfers
    all_runs.csv   every summary.json as one table

Missing experiments are skipped.  Needs matplotlib + pandas:

    uv run python agentkv/scripts/plot_results.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LAB_DIR = Path(__file__).resolve().parent.parent
RESULTS = LAB_DIR / "results"
PLOTS = LAB_DIR / "plots"

# Color = policy / scheduler.
POLICY_COLORS = {
    "lru": "#64748B", "keep": "#4338CA", "drop": "#BE123C", "swap": "#D97706",
    "swap_prefetch": "#0891B2", "ttl": "#7C3AED", "predictive": "#0F766E",
}
SCHED_COLORS = {"orca": "#4338CA", "vllm": "#BE123C", "sarathi2048": "#0891B2", "sarathi512": "#0F766E"}
POLICIES = list(POLICY_COLORS)

# Unmodified simulator, single request (prompt -> TTFT ms), measured on the same checkout
BASE_TTFT = {16: 39.753, 64: 33.418, 128: 37.141, 256: 41.688, 512: 62.387,
             1024: 113.733, 2048: 196.654, 3072: 303.02, 4096: 393.347}


def style() -> None:
    plt.rcParams.update({
        "figure.figsize": (7.2, 4.4), "figure.dpi": 140, "axes.grid": True,
        "grid.alpha": 0.35, "grid.color": "#94A3B8", "axes.facecolor": "#F8FAFC",
        "figure.facecolor": "white", "axes.titlesize": 12, "axes.labelsize": 11,
        "legend.fontsize": 8, "lines.markersize": 5, "lines.linewidth": 2,
    })


# Figures/tables that carry a headline result get an "imp_" prefix (sorted first).
IMPORTANT = {
    "baseline_match", "q1_ttft_vs_prompt_baseline",                     # E0 validation
    "q1_jct_vs_rate", "q4_jct_vs_kv", "q8_pinned_vs_kv",        # E1 / RQ1
    "q2_jct_normalized_vs_gap", "best_policy_per_gap",          # E2 / RQ1
    "q1_kv_wait_vs_sigma", "q3_jct_vs_sigma",                   # E3 / RQ2
    "q1_ttft_p99_vs_bg", "q2_worst_gap_vs_bg", "q4_jct_vs_bg",  # E4 / RQ3
    "q1_jct_vs_crypto",                                         # S2
}


def mark(path: Path) -> Path:
    return path.with_name("imp_" + path.name) if path.stem in IMPORTANT else path


def save(fig, path: Path) -> None:
    path = mark(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  {path.relative_to(LAB_DIR)}")


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path = mark(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(path, index=False)
    print(f"  {path.relative_to(LAB_DIR)}")


def load_all() -> pd.DataFrame:
    rows = []
    for f in sorted(RESULTS.glob("*/*/summary.json")):
        s = json.loads(f.read_text())
        s["config"] = f.parent.parent.name
        s["name"] = f.parent.name
        rows.append(s)
    return pd.DataFrame(rows)


def num_after(text: str, prefix: str) -> float:
    m = re.search(re.escape(prefix) + r"([0-9.]+)", text)
    return float(m.group(1).rstrip(".")) if m else float("nan")


def policy_lines(ax, df, x, y, policies=POLICIES):
    for p in policies:
        d = df[df["policy"] == p].sort_values(x)
        if len(d):
            ax.plot(d[x], d[y], marker="o", color=POLICY_COLORS[p], label=p)
    ax.legend(ncol=2)


# ── E0 ────────────────────────────────────────────────────────────────────────

def plot_e0(df):
    d = df[df["config"] == "e0"]
    if d.empty:
        return
    print("e0/")
    single = d[d["name"].str.startswith("e0_single_p")].copy()
    if len(single):
        single["prompt"] = single["name"].map(lambda n: int(num_after(n, "_p")))
        single = single.sort_values("prompt")
        single["baseline_ttft_ms"] = single["prompt"].map(BASE_TTFT)
        single["diff_ms"] = single["chat_ttft_p50_ms"] - single["baseline_ttft_ms"]
        save_csv(single[["prompt", "chat_ttft_p50_ms", "baseline_ttft_ms", "diff_ms",
                         "chat_tpot_mean_ms"]], PLOTS / "e0" / "baseline_match.csv")
        fig, ax = plt.subplots()
        ax.plot(single["prompt"], single["chat_ttft_p50_ms"], marker="o", color="#0F766E",
                label="this project (run_project.py)")
        ax.plot(single["prompt"], single["baseline_ttft_ms"], "x", color="#BE123C", markersize=9,
                label="unmodified simulator")
        ax.set(xlabel="prompt tokens", ylabel="TTFT (ms)",
               title="E0: one request, output 128: matches the unmodified simulator")
        ax.legend()
        save(fig, PLOTS / "e0" / "q1_ttft_vs_prompt_baseline.png")
    chat = d[d["name"].str.startswith("e0_chat_rate_")].copy()
    if len(chat):
        chat["rate"] = chat["name"].map(lambda n: num_after(n, "rate_"))
        chat = chat.sort_values("rate")
        save_csv(chat[["rate", "chat_ttft_p50_ms", "chat_ttft_p99_ms", "chat_tpot_mean_ms",
                       "throughput_tok_s"]], PLOTS / "e0" / "chat_load.csv")
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(chat["rate"], chat["chat_ttft_p50_ms"], marker="o", label="p50", color="#0F766E")
        ax[0].plot(chat["rate"], chat["chat_ttft_p99_ms"], marker="s", label="p99", color="#BE123C")
        ax[0].set(xlabel="requests / s", ylabel="TTFT (ms)", title="TTFT vs load")
        ax[0].legend()
        ax[1].plot(chat["rate"], chat["chat_tpot_mean_ms"], marker="o", color="#4338CA")
        ax[1].set(xlabel="requests / s", ylabel="mean TPOT (ms)", title="TPOT vs load")
        fig.suptitle("E0: chatbot requests, no agent features")
        save(fig, PLOTS / "e0" / "q2_chat_latency_vs_rate.png")


# ── E1 ────────────────────────────────────────────────────────────────────────

def plot_e1(df):
    d = df[df["config"].str.startswith("e1_")].copy()
    if d.empty:
        return
    print("e1/")
    d["rate"] = d["name"].map(lambda n: num_after(n, "rate_"))
    full = d[d["config"].str.endswith("_kvfull")]
    base = d[d["name"] == "e1_mix_rate_0.05"]
    cols = ["config", "policy", "rate", "kv_tokens", "jct_mean_s", "jct_p90_s", "ttft_p50_ms",
            "ttft_p99_ms", "tpot_mean_ms", "throughput_tok_s", "hit_rate_later", "recomputed_tokens",
            "kv_used_frac_mean", "pinned_frac_mean", "pcie_d2h_gb", "pcie_h2d_gb", "kv_wait_p99_ms",
            "restarts", "n_forced_releases"]
    save_csv(d[cols].sort_values(["policy", "rate", "kv_tokens"]), PLOTS / "e1" / "e1_table.csv")

    for y, label, fname in [("jct_mean_s", "mean session JCT (s)", "q1_jct_vs_rate"),
                            ("ttft_p99_ms", "p99 TTFT, agent turns (ms)", "q2_ttft_p99_vs_rate"),
                            ("throughput_tok_s", "output tokens / s", "q3_throughput_vs_rate")]:
        fig, ax = plt.subplots()
        policy_lines(ax, full, "rate", y)
        ax.set(xlabel="session arrival rate (sessions / s)", ylabel=label,
               title=f"E1: {label} vs load (full GPU memory)")
        save(fig, PLOTS / "e1" / f"{fname}.png")

    base = base.copy()
    base["kv_k"] = base["kv_tokens"] / 1000
    for y, label, fname in [("jct_mean_s", "mean session JCT (s)", "q4_jct_vs_kv"),
                            ("ttft_p99_ms", "p99 TTFT (ms)", "q5_ttft_p99_vs_kv"),
                            ("hit_rate_later", "prefix hit rate, turns >= 1", "q6_hit_rate_vs_kv"),
                            ("pcie_d2h_gb", "GB copied GPU -> CPU", "q7_pcie_vs_kv"),
                            ("pinned_frac_mean", "mean fraction of KV pinned", "q8_pinned_vs_kv"),
                            ("restarts", "preemptions (restarts)", "q9_restarts_vs_kv")]:
        fig, ax = plt.subplots()
        policy_lines(ax, base, "kv_k", y)
        ax.set(xlabel="GPU KV cache (thousand tokens)", ylabel=label,
               title=f"E1: {label} vs GPU memory (0.05 sessions/s)")
        save(fig, PLOTS / "e1" / f"{fname}.png")


# ── E2 ────────────────────────────────────────────────────────────────────────

def plot_e2(df):
    d = df[df["config"].str.startswith("e2_")].copy()
    if d.empty:
        return
    print("e2/")
    d["gap"] = d["name"].map(lambda n: num_after(n, "gap_"))
    ref = d[d["policy"] == "lru"].set_index("gap")["jct_mean_s"]
    d["jct_vs_lru"] = d.apply(lambda r: r["jct_mean_s"] / ref.get(r["gap"], float("nan")), axis=1)
    save_csv(d[["policy", "gap", "jct_mean_s", "jct_vs_lru", "ttft_p99_ms", "hit_rate_later",
                "pinned_frac_mean", "pcie_h2d_gb", "kv_wait_p99_ms", "restarts",
                "n_forced_releases"]].sort_values(["gap", "policy"]), PLOTS / "e2" / "e2_table.csv")
    for y, label, fname in [("jct_mean_s", "mean session JCT (s)", "q1_jct_vs_gap"),
                            ("jct_vs_lru", "JCT / JCT of lru", "q2_jct_normalized_vs_gap"),
                            ("hit_rate_later", "prefix hit rate, turns >= 1", "q3_hit_rate_vs_gap"),
                            ("ttft_p99_ms", "p99 TTFT (ms)", "q4_ttft_p99_vs_gap")]:
        # Linear axes; gaps span 0.02-300 s, so the right panel zooms into 0-10 s.
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        for ax, (sub, title) in zip(axes, [(d, "all gaps"), (d[d["gap"] <= 10], "zoom: gaps <= 10 s")]):
            policy_lines(ax, sub, "gap", y)
            if y == "jct_vs_lru":
                ax.axhline(1, color="#94A3B8", lw=1)
            ax.set(xlabel="tool gap (s, every tool)", ylabel=label, title=title)
        axes[1].get_legend().remove()
        fig.suptitle(f"E2: {label} vs tool gap (600K-token KV)")
        save(fig, PLOTS / "e2" / f"{fname}.png")

    # Best policy per gap range.
    best = d.loc[d.groupby("gap")["jct_mean_s"].idxmin(), ["gap", "policy", "jct_mean_s"]]
    save_csv(best.sort_values("gap"), PLOTS / "e2" / "best_policy_per_gap.csv")


# ── E3 ────────────────────────────────────────────────────────────────────────

def plot_e3(df):
    d = df[df["config"].str.startswith("e3_")].copy()
    if d.empty:
        return
    print("e3/")
    d["sigma"] = d["name"].map(lambda n: num_after(n, "sigma_"))
    d["bw"] = d["config"].map(lambda c: num_after(c, "_bw"))
    d["variant"] = d["config"].str.replace(r"^e3_|_bw[0-9]+$", "", regex=True)
    save_csv(d[["variant", "bw", "sigma", "jct_mean_s", "ttft_later_p50_ms", "ttft_later_p99_ms",
                "kv_wait_mean_ms", "kv_wait_p99_ms", "n_prefetch_early", "n_prefetch_late",
                "pinned_frac_mean", "pcie_h2d_gb"]].sort_values(["bw", "variant", "sigma"]),
             PLOTS / "e3" / "e3_table.csv")
    colors = {"swap": "#D97706", "prefetch": "#0891B2", "prefetch_oracle": "#0891B2",
              "predictive": "#0F766E", "predictive_oracle": "#0F766E"}
    for y, label, fname in [("kv_wait_mean_ms", "mean swap-in wait per turn (ms)", "q1_kv_wait_vs_sigma"),
                            ("ttft_later_p50_ms", "p50 TTFT, turns >= 1 (ms)", "q2_ttft_vs_sigma"),
                            ("jct_mean_s", "mean session JCT (s)", "q3_jct_vs_sigma")]:
        bws = sorted(d["bw"].dropna().unique(), reverse=True)
        fig, axes = plt.subplots(1, len(bws), figsize=(5.2 * len(bws), 4), sharey=True, squeeze=False)
        for ax, bw in zip(axes[0], bws):
            for v, c in colors.items():
                s = d[(d["variant"] == v) & (d["bw"] == bw)].sort_values("sigma")
                if len(s):
                    ax.plot(s["sigma"], s[y], marker="o", color=c,
                            linestyle="--" if v.endswith("oracle") else "-", label=v)
            ax.set(xlabel="tool time spread (lognormal sigma)", title=f"PCIe {bw:g} GB/s")
            ax.legend()
        axes[0][0].set_ylabel(label)
        fig.suptitle(f"E3: {label}")
        save(fig, PLOTS / "e3" / f"{fname}.png")


# ── E4 ────────────────────────────────────────────────────────────────────────

def plot_e4(df):
    d = df[df["config"].str.startswith("e4_")].copy()
    if d.empty:
        return
    print("e4/")
    d["bg_rate"] = d["name"].map(lambda n: num_after(n, "rate_"))
    d["style"] = d["config"].str.extract(r"e4_([a-z0-9]+)_")[0]
    save_csv(d[["style", "bg_priority", "bg_rate", "ttft_p50_ms", "ttft_p99_ms", "tpot_mean_ms",
                "worst_gap_p99_ms", "jct_mean_s", "bg_e2e_mean_s", "bg_e2e_p99_s"]]
             .sort_values(["bg_priority", "style", "bg_rate"]), PLOTS / "e4" / "e4_table.csv")
    for y, label, fname in [("ttft_p99_ms", "p99 TTFT, agent turns (ms)", "q1_ttft_p99_vs_bg"),
                            ("worst_gap_p99_ms", "p99 worst token gap, agent turns (ms)", "q2_worst_gap_vs_bg"),
                            ("tpot_mean_ms", "mean TPOT, agent turns (ms)", "q3_tpot_vs_bg"),
                            ("jct_mean_s", "mean session JCT (s)", "q4_jct_vs_bg"),
                            ("bg_e2e_mean_s", "mean background job e2e (s)", "q5_bg_e2e_vs_bg")]:
        fig, ax = plt.subplots()
        for (style_, prio), s in d.groupby(["style", "bg_priority"]):
            s = s.sort_values("bg_rate")
            ax.plot(s["bg_rate"], s[y], marker="o" if prio == "fcfs" else "s",
                    linestyle="-" if prio == "fcfs" else "--",
                    color=SCHED_COLORS.get(style_, "#64748B"), label=f"{style_}, bg {prio}")
        ax.set(xlabel="background memory jobs / s", ylabel=label, title=f"E4: {label}")
        ax.legend(ncol=2)
        save(fig, PLOTS / "e4" / f"{fname}.png")


# ── Stretch ───────────────────────────────────────────────────────────────────

def plot_s1(df):
    d = df[df["config"].str.startswith("s1_")]
    if d.empty:
        return
    print("s1/")
    save_csv(d[["setup", "jct_mean_s", "ttft_p50_ms", "ttft_p99_ms", "tpot_mean_ms",
                "hit_rate_later", "throughput_tok_s"]], PLOTS / "s1" / "s1_table.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (y, label) in zip(axes, [("jct_mean_s", "mean JCT (s)"), ("ttft_p99_ms", "p99 TTFT (ms)"),
                                     ("tpot_mean_ms", "mean TPOT (ms)")]):
        ax.bar(d["setup"], d[y], color=["#64748B", "#0891B2", "#D97706"][:len(d)])
        ax.set(title=label)
    fig.suptitle("S1: one GPU group vs 2 aggregated vs prefill/decode split (agent workload)")
    save(fig, PLOTS / "s1" / "q1_setups.png")


def plot_s2(df):
    d = df[df["config"].str.startswith("s2_")].copy()
    if d.empty:
        return
    print("s2/")
    d["crypto"] = d["config"].map(lambda c: num_after(c, "crypto"))
    save_csv(d[["policy", "crypto_gbps", "jct_mean_s", "ttft_later_p50_ms", "kv_wait_mean_ms",
                "pcie_busy_frac"]].sort_values(["policy", "crypto_gbps"]), PLOTS / "s2" / "s2_table.csv")
    fig, ax = plt.subplots()
    for p in ("swap", "predictive"):
        s = d[(d["policy"] == p) & d["crypto"].notna()].sort_values("crypto")
        enc, off = s[s["crypto"] > 0], s[s["crypto"] == 0]
        ax.plot(enc["crypto"], enc["jct_mean_s"], marker="o", color=POLICY_COLORS[p],
                label=f"{p}, encrypted")
        if len(off):   # no encryption: dotted reference line
            ax.axhline(off["jct_mean_s"].iloc[0], color=POLICY_COLORS[p], ls=":",
                       label=f"{p}, no encryption")
    drop = d[d["policy"] == "drop"]
    if len(drop):
        ax.axhline(drop["jct_mean_s"].iloc[0], color=POLICY_COLORS["drop"], ls="--",
                   label="drop (recompute, no transfers)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set(xlabel="encryption throughput (GB/s)", ylabel="mean session JCT (s)",
           title="S2: encrypted CPU transfers vs recompute")
    ax.legend()
    save(fig, PLOTS / "s2" / "q1_jct_vs_crypto.png")


def main() -> None:
    global RESULTS, PLOTS, LAB_DIR
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--plots", type=Path, default=PLOTS)
    args = ap.parse_args()
    RESULTS, PLOTS = args.results.resolve(), args.plots.resolve()
    LAB_DIR = PLOTS.parent
    style()
    df = load_all()
    if df.empty:
        raise SystemExit(f"no results under {RESULTS}; run agentkv/scripts/run_all.sh first")
    # Clear earlier figures/tables so renamed files (imp_ prefix) don't leave stale copies.
    for old in list(PLOTS.glob("*/*.png")) + list(PLOTS.glob("*/*.csv")):
        old.unlink()
    save_csv(df, PLOTS / "all_runs.csv")
    for fn in (plot_e0, plot_e1, plot_e2, plot_e3, plot_e4, plot_s1, plot_s2):
        fn(df)


if __name__ == "__main__":
    main()
