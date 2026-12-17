"""
agentkv_ext.py -- what happens to an agent's KV cache while it waits on a tool.

Adds to Vidur-Agent, by monkeypatching (nothing in vidur/ is edited, same approach
as qwen32b_support.py):

1. KV retention policies, applied when an agent turn finishes and its tool starts:

     lru            vLLM-v1 prefix caching as shipped: the blocks are freed but stay
                    cached until LRU eviction reuses them (the baseline).
     keep           pin the session's blocks on the GPU until its next turn.
     drop           evict the session's own blocks now; the next turn recomputes them.
     swap           copy the session's own blocks to CPU memory, free them on the GPU;
                    copy them back when the next turn arrives (on-demand swap-in).
     swap_prefetch  swap, then start the copy back early, timed to finish when the
                    tool is predicted to finish.
     ttl            keep (pinned) for --ttl-s seconds, then swap.
     predictive     predicted gap (from the tool type) < --keep-threshold-s: keep, with
                    a safety timeout; otherwise swap + prefetch.

   The shared system-prompt blocks are never dropped or swapped: they are shared by
   every session and stay under LRU like any shared prefix.

2. A CPU KV tier with a PCIe model: one FIFO queue per direction (PCIe is full duplex),
   bandwidth --pcie-gbps, a fixed per-transfer latency, and optional encryption
   throughput --crypto-gbps (confidential-computing stretch goal). Transfers overlap
   with GPU compute (copy engines); a turn waits only for its own swap-in.

3. Scheduling modes for RQ3:
     mixed          vLLM-v1: every step decodes all running requests and fills the rest of
                    the --chunk-size budget with prefill (Orca-like at chunk 4096,
                    Sarathi-Serve-like at small chunks).
     prefill_first  vLLM (v0)-like: while any prefill work is waiting, run prefill-only
                    steps and pause decodes.
   and --bg-priority low, which queues background jobs behind agent turns.

A safety valve keeps pinning from deadlocking the replica: if nothing is running and
the head of the queue cannot get memory, pinned idle sessions are released to LRU,
oldest first (counted as forced_releases).

Policies other than lru need a single GPU group (--setup single).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

KV_BYTES_PER_TOKEN = 2 * 64 * 8 * 128 * 2   # K+V x 64 layers x 8 KV heads x dim 128 x fp16
POLICIES = ("lru", "keep", "drop", "swap", "swap_prefetch", "ttl", "predictive")
SCHED_MODES = ("mixed", "prefill_first")


@dataclass
class ExtConfig:
    policy: str = "lru"
    ttl_s: float = 2.0
    keep_threshold_s: float = 1.0
    gap_predictor: str = "tool_mean"       # tool_mean | oracle
    prefetch_margin_s: float = 0.010
    pcie_gbps: float = 50.0                 # host<->GPU, whole TP4 replica, per direction
    pcie_latency_ms: float = 0.05
    crypto_gbps: float = 0.0                # 0 = no encryption
    cpu_kv_tokens: int = 4_000_000          # ~1 TB of host DRAM at 256 KB/token
    queued_hold_s: float = 2.0              # max time swapped-in KV stays pinned for a queued turn
    sched_mode: str = "mixed"
    bg_priority: str = "fcfs"               # fcfs | low
    block_size: int = 16


@dataclass
class TurnInfo:
    session: int
    turn: int
    kind: str
    tool: str
    tool_s: float
    tool_pred_s: float
    is_last: bool
    shared_blocks: int


# ── PCIe link ─────────────────────────────────────────────────────────────────

class Link:
    """One direction of the host<->GPU path: FIFO, fixed bandwidth."""

    def __init__(self, name: str, cfg: ExtConfig):
        self.name = name
        gbps = cfg.pcie_gbps if cfg.crypto_gbps <= 0 else min(cfg.pcie_gbps, cfg.crypto_gbps)
        self.bytes_per_s = gbps * 1e9
        self.latency_s = cfg.pcie_latency_ms / 1e3
        self.free_at = 0.0
        self.total_bytes = 0
        self.busy_s = 0.0

    def duration(self, nbytes: int) -> float:
        return self.latency_s + nbytes / self.bytes_per_s

    def submit(self, now: float, nbytes: int) -> tuple[float, float]:
        start = max(now, self.free_at)
        end = start + self.duration(nbytes)
        self.free_at = end
        self.total_bytes += nbytes
        self.busy_s += end - start
        return start, end


# ── Per-session state between turns ───────────────────────────────────────────

@dataclass
class SessionKV:
    session: int
    sched: object = None                  # the VLLMV1ReplicaScheduler holding it
    where: str = "active"                 # active|pinned|lru|dropped|swapping_out|cpu|swapping_in|prefetched
    epoch: int = 0                        # bumped at each turn end and arrival; stale timers check it
    chain: list = field(default_factory=list)      # block hashes of the finished turn
    private_from: int = 0                 # chain[private_from:] belongs to this session only
    pinned: list = field(default_factory=list)     # blocks we hold one reference on
    turn_end_t: float = 0.0
    pred_gap_s: float = 0.0
    waiting: object = None                # next-turn Request deferred until its KV is back
    waiting_arrival_handler: object = None
    swap_in_end: float = 0.0
    cpu_blocks: int = 0                   # private blocks already copied to CPU (prefix)


class AgentKV:
    """All policy state for one simulation. One instance, installed by install()."""

    def __init__(self, cfg: ExtConfig, turns: Dict[int, TurnInfo]):
        self.cfg = cfg
        self.turns = turns                # request id -> TurnInfo
        self.sessions: Dict[int, SessionKV] = {}
        self.d2h = Link("d2h", cfg)
        self.h2d = Link("h2d", cfg)
        self.cpu: Dict[int, int] = {}     # session -> tokens held on CPU (insertion = LRU order)
        self.cpu_tokens = 0
        self.now = 0.0
        self.pending: list = []           # events to hand to the simulator
        self.transfers: List[dict] = []
        self.per_request: Dict[int, dict] = {}   # request id -> extra metrics
        self.stats = dict(forced_releases=0, cpu_evictions=0, dropped_blocks=0,
                          pinned_block_s=0.0, prefetch_early=0, prefetch_late=0,
                          ttl_expiries=0, keep_timeouts=0, swap_ins=0, swap_outs=0,
                          queued_releases=0)
        self._pinned_count = 0
        self._pinned_since = 0.0

    # ── helpers ──────────────────────────────────────────────────────────────

    @property
    def pinned_blocks(self) -> int:
        return self._pinned_count

    def _account_pins(self, delta: int) -> None:
        self.stats["pinned_block_s"] += self._pinned_count * (self.now - self._pinned_since)
        self._pinned_since = self.now
        self._pinned_count += delta

    def _block_bytes(self, nblocks: int) -> int:
        return nblocks * self.cfg.block_size * KV_BYTES_PER_TOKEN

    def _pin(self, st: SessionKV, blocks: list) -> None:
        pool = st.sched._kv_cache_manager.block_pool
        pool.touch(blocks)
        st.pinned.extend(blocks)
        self._account_pins(len(blocks))

    def _unpin(self, st: SessionKV) -> None:
        if not st.pinned:
            return
        pool = st.sched._kv_cache_manager.block_pool
        n = len(st.pinned)
        pool.free_blocks(reversed(st.pinned))   # tail blocks become LRU victims first
        st.pinned = []
        self._account_pins(-n)

    def _evict_private(self, st: SessionKV) -> int:
        """Drop this session's own cached blocks that nobody is using."""
        pool = st.sched._kv_cache_manager.block_pool
        n = 0
        for h in st.chain[st.private_from:]:
            for blk in list(pool.cached_block_hash_to_block.get(h, {}).values()):
                if blk.ref_cnt == 0 and pool._maybe_evict_cached_block(blk):
                    n += 1
        self.stats["dropped_blocks"] += n
        return n

    def _missing_blocks(self, st: SessionKV) -> int:
        pool = st.sched._kv_cache_manager.block_pool
        return sum(1 for h in st.chain if pool.get_cached_block(h) is None)

    def _later(self, t: float, fn: Callable) -> None:
        from vidur.events.base_event import BaseEvent
        from vidur.types import EventType

        class _Callback(BaseEvent):
            def __init__(self, time, cb):
                super().__init__(time, EventType.REQUEST_ARRIVAL)
                self._cb = cb

            def handle_event(self, scheduler, metrics_store):
                return self._cb(scheduler, metrics_store) or []

        self.pending.append(_Callback(t, fn))

    def _reschedule_events(self, st: SessionKV) -> list:
        from vidur.events.replica_schedule_event import ReplicaScheduleEvent
        return [ReplicaScheduleEvent(self.now, st.sched._replica_id)]

    def predicted_gap(self, info: TurnInfo) -> float:
        return info.tool_s if self.cfg.gap_predictor == "oracle" else info.tool_pred_s

    # ── turn end: the tool starts ─────────────────────────────────────────────

    def on_turn_end(self, sched, request, hashed_blocks: list) -> None:
        info = self.turns.get(request.id)
        if info is None or info.kind != "agent" or info.is_last:
            if info is not None:
                self.sessions.pop(info.session, None)
                self._cpu_remove(info.session)
            return
        st = self.sessions.setdefault(info.session, SessionKV(info.session))
        st.sched = sched
        st.epoch += 1
        st.chain = [b.block_hash for b in hashed_blocks]
        st.private_from = min(info.shared_blocks, len(st.chain))
        st.turn_end_t = self.now
        st.pred_gap_s = self.predicted_gap(info)
        st.where = "lru"
        policy = self.cfg.policy

        if policy == "lru":
            return
        if policy == "drop":
            self._evict_private(st)
            st.where = "dropped"
            return
        if policy == "keep":
            self._pin(st, hashed_blocks)
            st.where = "pinned"
            return
        if policy == "ttl":
            self._pin(st, hashed_blocks)
            st.where = "pinned"
            self._keep_timer(st, self.cfg.ttl_s, "ttl_expiries")
            return
        if policy == "swap":
            self._swap_out(st, hashed_blocks)
            return
        if policy == "swap_prefetch":
            self._swap_out(st, hashed_blocks, prefetch=True)
            return
        if policy == "predictive":
            if st.pred_gap_s < self.cfg.keep_threshold_s:
                self._pin(st, hashed_blocks)
                st.where = "pinned"
                # Safety net for a misprediction: give up on keeping after
                # max(2 x predicted, threshold) and swap instead.
                timeout = max(2 * st.pred_gap_s, self.cfg.keep_threshold_s)
                self._keep_timer(st, timeout, "keep_timeouts")
            else:
                self._swap_out(st, hashed_blocks, prefetch=True)
            return
        raise ValueError(policy)

    def _keep_timer(self, st: SessionKV, after_s: float, counter: str) -> None:
        epoch = st.epoch

        def expire(scheduler, metrics):
            if st.epoch != epoch or st.where != "pinned":
                return []
            self.stats[counter] += 1
            pinned = list(st.pinned)
            self._unpin(st)
            self._swap_out(st, pinned)
            return self._reschedule_events(st)

        self._later(self.now + after_s, expire)

    # ── swap out / swap in ────────────────────────────────────────────────────

    def _swap_out(self, st: SessionKV, blocks: list, prefetch: bool = False) -> None:
        private = len(st.chain) - st.private_from
        if private <= 0:
            st.where = "lru"
            return
        self._pin(st, blocks)          # held on the GPU until the copy is done
        st.where = "swapping_out"
        # Incremental: the CPU already holds this session's older blocks (the
        # history only grows), so only the blocks it does not have are copied.
        have = min(st.cpu_blocks, private) if st.session in self.cpu else 0
        new = private - have
        start, end = self.d2h.submit(self.now, self._block_bytes(new))
        self.stats["swap_outs"] += 1
        self.transfers.append(dict(dir="d2h", session=st.session, tokens=new * self.cfg.block_size,
                                   submit_s=self.now, start_s=start, end_s=end, reason="swap_out"))
        epoch = st.epoch

        def done(scheduler, metrics):
            if self.sessions.get(st.session) is not st:
                return []          # session already finished
            # The copy landed on the CPU either way.
            st.cpu_blocks = private
            self._cpu_add(st.session, private * self.cfg.block_size)
            if st.epoch != epoch or st.where != "swapping_out":
                return []          # the next turn already arrived and is using the GPU copy
            self._unpin(st)
            self._evict_private(st)
            st.where = "cpu" if st.session in self.cpu else "dropped"
            if prefetch and st.where == "cpu":
                self._plan_prefetch(st)
            return self._reschedule_events(st)

        self._later(end, done)

    def _cpu_add(self, session: int, tokens: int) -> None:
        self._cpu_remove(session)
        self.cpu[session] = tokens
        self.cpu_tokens += tokens
        while self.cpu_tokens > self.cfg.cpu_kv_tokens and self.cpu:
            victim = next(iter(self.cpu))
            self._cpu_remove(victim)
            self.stats["cpu_evictions"] += 1
            vst = self.sessions.get(victim)
            if vst is not None:
                vst.cpu_blocks = 0
                if vst.where == "cpu":
                    vst.where = "dropped"

    def _cpu_remove(self, session: int) -> None:
        self.cpu_tokens -= self.cpu.pop(session, 0)

    def _plan_prefetch(self, st: SessionKV) -> None:
        nbytes = self._block_bytes(len(st.chain))
        due = st.turn_end_t + st.pred_gap_s - self.h2d.duration(nbytes) - self.cfg.prefetch_margin_s
        epoch = st.epoch

        def go(scheduler, metrics):
            if st.epoch != epoch or st.where != "cpu":
                return []
            self._swap_in(st, reason="prefetch")
            return []

        self._later(max(due, self.now), go)

    def _swap_in(self, st: SessionKV, reason: str) -> None:
        missing = self._missing_blocks(st)
        start, end = self.h2d.submit(self.now, self._block_bytes(missing))
        st.where = "swapping_in"
        st.swap_in_end = end
        self.stats["swap_ins"] += 1
        self.transfers.append(dict(dir="h2d", session=st.session, tokens=missing * self.cfg.block_size,
                                   submit_s=self.now, start_s=start, end_s=end, reason=reason))

        def landed(scheduler, metrics):
            self._register_chain(st)
            st.where = "prefetched"
            if st.waiting is not None:
                request, handler = st.waiting, st.waiting_arrival_handler
                st.waiting = st.waiting_arrival_handler = None
                self.per_request[request.id]["kv_ready_s"] = self.now
                # The turn now queues like any other. Do not hold its blocks forever
                # if the queue is long: after queued_hold_s they go back to LRU.
                epoch = st.epoch

                def unhold(scheduler2, metrics2):
                    if st.epoch == epoch and st.where == "prefetched" and st.pinned:
                        self._unpin(st)
                        st.where = "lru"
                        self.stats["queued_releases"] += 1
                        return self._reschedule_events(st)
                    return []

                self._later(self.now + self.cfg.queued_hold_s, unhold)
                return handler(scheduler, metrics)
            # Prefetched before the tool finished: hold it pinned for a while, then
            # let LRU have it if the turn still has not come.
            self.stats["prefetch_early"] += 1
            epoch = st.epoch
            hold = max(st.pred_gap_s, 1.0)

            def release(scheduler2, metrics2):
                if st.epoch == epoch and st.where == "prefetched" and st.waiting is None:
                    self._unpin(st)
                    st.where = "lru"
                    return self._reschedule_events(st)
                return []

            self._later(self.now + hold, release)
            return []

        self._later(end, landed)

    def _register_chain(self, st: SessionKV) -> None:
        """Put the swapped-in blocks back in the GPU prefix cache, pinned until the
        next turn is scheduled. Stops early (partial hit) if the GPU is full."""
        pool = st.sched._kv_cache_manager.block_pool
        got = []
        for h in st.chain:
            blk = pool.get_cached_block(h)
            if blk is not None:
                pool.touch([blk])
            else:
                if pool.get_num_free_blocks() == 0:
                    break
                (blk,) = pool.get_new_blocks(1)
                blk.block_hash = h
                pool.cached_block_hash_to_block[h][blk.block_id] = blk
            got.append(blk)
        st.pinned.extend(got)
        self._account_pins(len(got))

    # ── next turn arrives: the tool finished ─────────────────────────────────

    def on_arrival(self, request, handler: Callable) -> Optional[list]:
        """Return None to let the arrival proceed now, or [] if it is deferred
        until the session's KV is back on the GPU (handler is called then)."""
        info = self.turns.get(request.id)
        rec = self.per_request.setdefault(request.id, {})
        rec["kv_ready_s"] = self.now
        if info is None or info.kind != "agent" or info.turn == 0:
            rec["kv_state"] = "new"
            return None
        st = self.sessions.get(info.session)
        if st is None:
            rec["kv_state"] = "none"
            return None
        rec["kv_state"] = st.where
        st.epoch += 1
        if st.where == "cpu":
            st.waiting, st.waiting_arrival_handler = request, handler
            self._swap_in(st, reason="on_demand")
            return []
        if st.where == "swapping_in":
            self.stats["prefetch_late"] += 1
            st.waiting, st.waiting_arrival_handler = request, handler
            return []
        if st.where == "swapping_out":
            # The GPU copy is still there and pinned: use it. The copy to CPU finishes
            # anyway (its callback sees the new epoch); the pins now just wait for
            # this turn to be scheduled, like keep, and the safety valve may free them.
            st.where = "pinned"
        return None

    def on_scheduled(self, batch) -> None:
        """A turn got into a batch: it now holds its own references to the blocks
        it hit, so the session's pins can go."""
        for request in batch.requests:
            info = self.turns.get(request.id)
            if info is None:
                continue
            st = self.sessions.get(info.session)
            # One turn per session is in flight at a time (closed loop), so a
            # scheduled request of this session is the turn the pins were kept for.
            # (If it arrived during a swap-out, it used the GPU copy; the stale
            # copy-done callback sees the bumped epoch and does nothing.)
            if st is not None and st.pinned and st.waiting is None:
                self._unpin(st)
                st.where = "active"

    def release_one(self, sched) -> bool:
        """Safety valve: free the oldest pinned idle session. True if one was freed."""
        idle = [st for st in self.sessions.values()
                if st.sched is sched and st.pinned and st.waiting is None
                and st.where in ("pinned", "prefetched")]
        if not idle:
            return False
        st = min(idle, key=lambda s: s.turn_end_t)
        self._unpin(st)
        st.where = "lru"
        st.epoch += 1
        self.stats["forced_releases"] += 1
        return True

    def finish(self) -> None:
        self._account_pins(0)


# ── Installing the hooks ──────────────────────────────────────────────────────

STATE: Optional[AgentKV] = None


def install(cfg: ExtConfig, turns: Dict[int, TurnInfo]) -> AgentKV:
    global STATE
    from vidur.events.global_schedule_event import GlobalScheduleEvent
    from vidur.events.request_arrival_event import RequestArrivalEvent
    from vidur.scheduler.replica_scheduler.vllm_v1_replica_scheduler import (
        VLLMV1ReplicaScheduler,
    )
    from vidur.simulator import Simulator

    STATE = agent = AgentKV(cfg, turns)

    # Clock + hand our own events to the simulator after every handled event.
    orig_set_time = Simulator._set_time
    orig_add_events = Simulator._add_events

    def _set_time(self, time):
        orig_set_time(self, time)
        agent.now = time

    def _add_events(self, events):
        extra, agent.pending = agent.pending, []
        orig_add_events(self, list(events) + extra)

    Simulator._set_time = _set_time
    Simulator._add_events = _add_events

    # Turn end: capture the request's cached blocks before vLLM frees them.
    orig_free = VLLMV1ReplicaScheduler._free_request

    def _free_request(self, request):
        kv = self._kv_cache_manager
        blocks = list(kv.req_to_blocks.get(request.id, []))
        n = kv.num_cached_block.get(request.id, 0)
        hashed = [b for b in blocks[:n] if b.block_hash is not None]
        orig_free(self, request)
        agent.on_turn_end(self, request, hashed)

    VLLMV1ReplicaScheduler._free_request = _free_request

    # Arrival: maybe defer until the session's KV has been copied back.
    orig_arrival = RequestArrivalEvent.handle_event

    def _arrival(self, scheduler, metrics_store):
        request = self._request

        def proceed(sch, ms):
            sch.add_request(request)
            ms.on_request_arrival(request)
            return [GlobalScheduleEvent(agent.now)]

        if agent.on_arrival(request, proceed) is not None:
            return []
        return orig_arrival(self, scheduler, metrics_store)

    RequestArrivalEvent.handle_event = _arrival

    # Scheduling: mode, safety valve, pin release.
    orig_next = VLLMV1ReplicaScheduler._get_next_batch

    def _batch_in_mode(self, now):
        if cfg.sched_mode != "prefill_first":
            return orig_next(self, now)
        prefilling = [r for r in self._running if not r.is_prefill_complete]
        if not len(self._waiting_queue) and not prefilling:
            return orig_next(self, now)
        decodes = [r for r in self._running if r.is_prefill_complete]
        saved_cap = self._max_micro_batch_size
        self._running = prefilling
        self._max_micro_batch_size = saved_cap - len(decodes)
        try:
            out = orig_next(self, now)
        finally:
            self._max_micro_batch_size = saved_cap
            self._running = decodes + self._running
        if out.batch is None:
            out = orig_next(self, now)   # nothing to prefill could start: decode instead
        return out

    def _get_next_batch(self, now):
        out = _batch_in_mode(self, now)
        while (out.batch is None and len(self._waiting_queue) and not self._running
               and agent.release_one(self)):
            out = _batch_in_mode(self, now)
        if out.batch is not None:
            agent.on_scheduled(out.batch)
        return out

    VLLMV1ReplicaScheduler._get_next_batch = _get_next_batch

    # Background jobs behind agent turns.
    if cfg.bg_priority == "low":
        orig_prio = VLLMV1ReplicaScheduler._get_queue_priority

        def _prio(self, request):
            info = turns.get(request.id)
            if info is not None and info.kind == "background":
                return (2, request.arrived_at)
            return orig_prio(self, request)

        VLLMV1ReplicaScheduler._get_queue_priority = _prio

    return agent
