#!/usr/bin/env python3
"""Generate the agent-session workloads for every project experiment.

Run from anywhere (stdlib only, Python 3.10+):

    python agentkv/scripts/generate_inputs.py

On W135, from Vidur-Agent/:

    uv run python agentkv/scripts/generate_inputs.py

Writes one CSV per simulation into agentkv/inputs/:

    e0_single_pNNNN.csv     E0  validation: one request, prompt NNNN, output 128
                                (single-request sweep; must match the unmodified simulator)
    e0_chat_rate_R.csv      E0  validation: independent chatbot requests at R req/s
    e1_mix_rate_R.csv       E1  (RQ1) agent sessions, mixed tools, R sessions/s
    e2_gap_G.csv            E2  (RQ1) the E1 sessions with every tool taking G seconds
    e3_sigma_S.csv          E3  (RQ2) the E1 sessions, tool-time spread sigma = S
    e4_bg_rate_B.csv        E4  (RQ3) E1 sessions + background memory jobs at B jobs/s

Input format (one row per LLM call, "turn")
-------------------------------------------
    session      session id (0..S-1)
    turn         turn index inside the session (0..T-1)
    kind         agent | background | chat
    arrival_s    arrival of turn 0 (seconds). Empty for later turns: turn k+1
                 arrives when turn k finishes plus turn k's tool_s (closed loop).
    prompt_len   prompt tokens of this turn
    output_len   generated tokens of this turn
    shared_len   leading prompt tokens identical in every agent session (system
                 prompt + tool schemas). Prefix caching can share these.
    tool         tool called after this turn (none on the last turn)
    tool_s       how long that tool really runs (the gap before the next turn)
    tool_pred_s  what the server expects that tool to take: the catalog mean.
                 The predictive policy sees this, never tool_s.

Turn k+1's prompt is turn k's prompt + turn k's output + the tool result, so
each prompt starts with the whole previous turn (85-99% reuse, as in [10]).
run_project.py turns this into per-block hash ids, so no token lists are stored.

Calibration (proposal "Workload" paragraph)
-------------------------------------------
* turns per session: lognormal, mean ~17, clipped to [3, 60]   ([10]: 12-62 mean)
* context: grows to ~40-80K tokens, capped at 81,920            ([10]: ~70-80K)
* tool durations: 20 ms .. ~1.2 s for local tools               ([9])
                  subagent calls with a tail up to 916 s         ([10])
* no paper reports the gap distribution, so E2 sweeps it directly.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path

INPUTS_DIR = Path(__file__).resolve().parent.parent / "inputs"
HEADER = "session,turn,kind,arrival_s,prompt_len,output_len,shared_len,tool,tool_s,tool_pred_s"

# ── Workload knobs ────────────────────────────────────────────────────────────

MAX_CONTEXT = 81920        # prompt + output of one turn; a session stops before this
SYSTEM_PROMPT_LEN = 2048   # shared by every agent session
TASK_RANGE = (300, 1200)   # first user message
STEP_OUTPUT_RANGE = (64, 512)      # reasoning + tool call
FINAL_OUTPUT_RANGE = (256, 1024)   # final answer
TURNS_MEDIAN, TURNS_SIGMA, TURNS_RANGE = 18, 0.6, (3, 60)
N_SESSIONS = 48


@dataclass(frozen=True)
class Tool:
    name: str
    median_s: float        # lognormal median of the run time
    sigma: float           # lognormal sigma (spread; 0 = always median)
    max_s: float           # clip
    result_tokens: tuple[int, int]   # tokens the tool appends to the context
    weight: float          # how often the agent picks it

    def mean_s(self, sigma: float | None = None) -> float:
        s = self.sigma if sigma is None else sigma
        return min(self.median_s * math.exp(s * s / 2), self.max_s)


TOOLS = [
    Tool("retrieve", 0.05, 0.5, 1.0, (1000, 4000), 0.25),    # file read / RAG / memory
    Tool("code", 0.40, 0.6, 5.0, (200, 1500), 0.30),         # run code / tests
    Tool("search", 1.00, 0.5, 10.0, (1500, 5000), 0.25),     # web search API
    Tool("browse", 4.00, 0.6, 60.0, (3000, 8000), 0.15),     # fetch + read pages
    Tool("subagent", 60.0, 1.0, 916.0, (1000, 4000), 0.05),  # delegated sub-task
]

# Experiment sweeps.
E0_PROMPTS = (16, 64, 128, 256, 512, 1024, 2048, 3072, 4096)
E0_CHAT_RATES = (0.5, 1, 2, 4, 8)
E0_CHAT_REQUESTS = 300
E1_RATES = (0.05, 0.075, 0.10)        # sessions per second
BASE_RATE = 0.05                        # E2-E4 reuse the E1 sessions at this rate
E2_GAPS = (0.02, 0.1, 0.5, 2, 10, 60, 300)
E3_SIGMAS = (0.1, 0.5, 1.0)
E4_BG_RATES = (0.0, 0.02, 0.05)         # background jobs per second
BG_PROMPT_RANGE = (8192, 32768)         # memory construction reads a long history [11]
BG_OUTPUT_RANGE = (512, 2048)           # and writes memory entries


# ── Building sessions ─────────────────────────────────────────────────────────

def lognormal(rng: random.Random, median: float, sigma: float) -> float:
    return median if sigma == 0 else rng.lognormvariate(math.log(median), sigma)


def session_shape(i: int) -> list[dict]:
    """Lengths and tool choices of agent session i. Same in every file."""
    rng = random.Random(f"shape-{i}")
    n_turns = int(round(lognormal(rng, TURNS_MEDIAN, TURNS_SIGMA)))
    n_turns = max(TURNS_RANGE[0], min(TURNS_RANGE[1], n_turns))
    weights = [t.weight for t in TOOLS]

    turns = []
    prompt = SYSTEM_PROMPT_LEN + rng.randint(*TASK_RANGE)
    for k in range(n_turns):
        last = k == n_turns - 1
        output = rng.randint(*(FINAL_OUTPUT_RANGE if last else STEP_OUTPUT_RANGE))
        tool = None if last else rng.choices(TOOLS, weights)[0]
        result = 0 if tool is None else rng.randint(*tool.result_tokens)
        # Stop early if the next turn would not fit in the context window.
        if not last and prompt + output + result + STEP_OUTPUT_RANGE[1] > MAX_CONTEXT:
            output = rng.randint(*FINAL_OUTPUT_RANGE)
            output = min(output, MAX_CONTEXT - prompt)
            tool, last = None, True
        turns.append({"prompt": prompt, "output": output, "tool": tool})
        if last:
            break
        prompt = prompt + output + result
    return turns


def tool_times(i: int, shape: list[dict], variant: str, fixed_gap: float | None = None,
               sigma: float | None = None) -> list[tuple[float, float]]:
    """(tool_s, tool_pred_s) after each turn of session i."""
    rng = random.Random(f"gap-{i}-{variant}")
    out = []
    for t in shape:
        tool = t["tool"]
        if tool is None:
            out.append((0.0, 0.0))
        elif fixed_gap is not None:
            out.append((fixed_gap, fixed_gap))
        else:
            s = tool.sigma if sigma is None else sigma
            real = min(lognormal(rng, tool.median_s, s), tool.max_s)
            out.append((real, tool.mean_s(s)))
    return out


def session_starts(n: int, rate: float) -> list[float]:
    """Poisson arrivals. The same unit-rate draws are scaled by 1/rate, so files
    with different rates differ only in spacing (common random numbers)."""
    rng = random.Random("arrivals")
    t, starts = 0.0, []
    for _ in range(n):
        t += rng.expovariate(1.0)
        starts.append(t / rate)
    return starts


def agent_rows(rate: float, variant: str, fixed_gap=None, sigma=None, sid0=0) -> list[tuple]:
    rows = []
    for i, start in enumerate(session_starts(N_SESSIONS, rate)):
        shape = session_shape(i)
        times = tool_times(i, shape, variant, fixed_gap, sigma)
        for k, (t, (tool_s, pred_s)) in enumerate(zip(shape, times)):
            rows.append((sid0 + i, k, "agent", f"{start:.4f}" if k == 0 else "",
                         t["prompt"], t["output"], SYSTEM_PROMPT_LEN,
                         t["tool"].name if t["tool"] else "none",
                         f"{tool_s:.4f}", f"{pred_s:.4f}"))
    return rows


def background_rows(rate: float, horizon_s: float, sid0: int) -> list[tuple]:
    if rate <= 0:
        return []
    rng = random.Random(f"background-{rate}")
    rows, t, sid = [], 0.0, sid0
    while True:
        t += rng.expovariate(rate)
        if t > horizon_s:
            return rows
        rows.append((sid, 0, "background", f"{t:.4f}", rng.randint(*BG_PROMPT_RANGE),
                     rng.randint(*BG_OUTPUT_RANGE), 0, "none", "0.0000", "0.0000"))
        sid += 1


def single_rows(prompt: int, output: int) -> list[tuple]:
    return [(0, 0, "chat", "0.0000", prompt, output, 0, "none", "0.0000", "0.0000")]


def chat_rows(rate: float) -> list[tuple]:
    """Independent chatbot requests, ShareGPT-like lengths, Poisson at `rate`."""
    shape_rng, arrival_rng = random.Random("chat-shape"), random.Random("chat-arrivals")
    rows, t = [], 0.0
    for i in range(E0_CHAT_REQUESTS):
        t += arrival_rng.expovariate(1.0)
        prompt = max(4, min(4096, int(lognormal(shape_rng, 300, 1.0))))
        output = max(8, min(1024, int(lognormal(shape_rng, 200, 0.8))))
        rows.append((i, 0, "chat", f"{t / rate:.4f}", prompt, output, 0, "none",
                     "0.0000", "0.0000"))
    return rows


# ── Writing ───────────────────────────────────────────────────────────────────

def write(name: str, comments: list[str], rows: list[tuple]) -> str:
    path = INPUTS_DIR / name
    lines = [f"# {c}" for c in comments] + [HEADER]
    lines += [",".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n")
    return describe(path, rows)


def describe(path: Path, rows: list[tuple]) -> str:
    sessions = {}
    for r in rows:
        sessions.setdefault(r[0], []).append(r)
    agent = [s for s in sessions.values() if s[0][2] == "agent"]
    line = f"  {path.name:28s} {len(sessions):4d} sessions {len(rows):5d} turns"
    if agent:
        turns = sum(len(s) for s in agent) / len(agent)
        final_ctx = sum(s[-1][4] + s[-1][5] for s in agent) / len(agent)
        reuse = [(prev[4] + prev[5]) / cur[4] for s in agent for prev, cur in zip(s, s[1:])]
        gaps = [float(r[8]) for s in agent for r in s[:-1]]
        line += (f"  turns/session {turns:4.1f}  final ctx {final_ctx / 1000:5.1f}K"
                 f"  reuse {100 * sum(reuse) / len(reuse):4.1f}%"
                 f"  mean gap {sum(gaps) / len(gaps):6.2f}s")
    bg = len(sessions) - len(agent) if agent else 0
    if bg:
        line += f"  + {bg} background jobs"
    return line


def generate_e0() -> list[str]:
    out = [write(f"e0_single_p{p:04d}.csv",
                 [f"E0 validation: one request, prompt {p}, output 128.",
                  "Single request; TTFT/TPOT must match the unmodified simulator."],
                 single_rows(p, 128)) for p in E0_PROMPTS]
    out += [write(f"e0_chat_rate_{r:g}.csv",
                  [f"E0 validation: {E0_CHAT_REQUESTS} independent chatbot requests, "
                   f"Poisson at {r:g} req/s.",
                   "Latency should stay flat, then climb past the capacity knee "
                   "(the shape of Vidur's chatbot capacity curves)."],
                  chat_rows(r)) for r in E0_CHAT_RATES]
    return out


def generate_e1() -> list[str]:
    return [write(f"e1_mix_rate_{r:g}.csv",
                  [f"E1 (RQ1): {N_SESSIONS} agent sessions, Poisson at {r:g} sessions/s.",
                   "Mixed tool catalog: " + ", ".join(
                       f"{t.name} (median {t.median_s:g}s)" for t in TOOLS) + "."],
                  agent_rows(r, "mix")) for r in E1_RATES]


def generate_e2() -> list[str]:
    return [write(f"e2_gap_{g:g}.csv",
                  [f"E2 (RQ1 per gap range): the E1 sessions at {BASE_RATE:g} sessions/s, "
                   f"every tool takes exactly {g:g} s (and is predicted to)."],
                  agent_rows(BASE_RATE, "fixed", fixed_gap=g)) for g in E2_GAPS]


def generate_e3() -> list[str]:
    return [write(f"e3_sigma_{s:g}.csv",
                  [f"E3 (RQ2): the E1 sessions at {BASE_RATE:g} sessions/s; each tool keeps its "
                   f"median but its run time spread is lognormal sigma={s:g}.",
                   "Small sigma = predictable tools; large sigma = unpredictable."],
                  agent_rows(BASE_RATE, f"sigma{s:g}", sigma=s)) for s in E3_SIGMAS]


def generate_e4() -> list[str]:
    out = []
    agents = agent_rows(BASE_RATE, "mix")
    horizon = max(float(r[3]) for r in agents if r[3])
    for b in E4_BG_RATES:
        rows = agents + background_rows(b, horizon, sid0=N_SESSIONS)
        out.append(write(f"e4_bg_rate_{b:g}.csv",
                         [f"E4 (RQ3): the E1 sessions at {BASE_RATE:g} sessions/s plus background "
                          f"memory-construction jobs at {b:g} jobs/s.",
                          f"Background job: prompt {BG_PROMPT_RANGE[0]}-{BG_PROMPT_RANGE[1]}, output "
                          f"{BG_OUTPUT_RANGE[0]}-{BG_OUTPUT_RANGE[1]} tokens, no shared prefix."],
                         rows))
    return out


GENERATORS = {"e0": generate_e0, "e1": generate_e1, "e2": generate_e2,
              "e3": generate_e3, "e4": generate_e4}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(GENERATORS),
                        help="generate only these experiment groups (default: all)")
    args = parser.parse_args()
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Wrote under {INPUTS_DIR}:")
    for name in args.only or list(GENERATORS):
        for line in GENERATORS[name]():
            print(line)
    print("\nNext: bash agentkv/scripts/run_all.sh   (from Vidur-Agent/)")


if __name__ == "__main__":
    main()
