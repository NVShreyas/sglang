"""Pass coalescing: hold a small waiting extend for a bounded time so several requests share one extend pass.
Length-blind: uses queue state (waiting uncached tokens), request age and prefill size only; never output length.
SGLANG_NS_COALESCE_HOLD_MS=H (0 = off), SGLANG_NS_COALESCE_TOKENS=TT (start when queued uncached tokens >= TT).
A pass starts when queued tokens >= TT, or the oldest waiter is >= H old, or nothing is decoding (never idle the GPU)."""
import logging
import os
import time

import torch

from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.common import _req_radix_key

logger = logging.getLogger(__name__)
HOLD_S = float(os.environ.get("SGLANG_NS_COALESCE_HOLD_MS", "0")) / 1e3
TOKENS = int(os.environ.get("SGLANG_NS_COALESCE_TOKENS", "8000"))
# Optional control file "HOLD_MS TOKENS" (re-read every 0.5 s) for same-server A/B toggles; HOLD_MS 0 = off.
CTL = os.environ.get("SGLANG_NS_COALESCE_CTL", "")
ENABLED = HOLD_S > 0 or bool(CTL)
_held = 0
_ctl_t = 0.0


def _refresh():
    global HOLD_S, TOKENS, _ctl_t
    now = time.perf_counter()
    if CTL and now - _ctl_t > 0.5:
        _ctl_t = now
        try:
            h, t = open(CTL).read().split()
            HOLD_S, TOKENS = float(h) / 1e3, int(t)
        except OSError:
            pass


def _uncached(tree_cache, req) -> int:
    e = getattr(req, "_ns_co_ext", None)
    if e is None:
        ids = req.origin_input_ids + req.output_ids
        m = tree_cache.match_prefix(MatchPrefixParams(key=_req_radix_key(tree_cache, req, ids)))
        e = max(16, len(ids) - (m.device_prefix_len + m.host_hit_length))
        req._ns_co_ext = e
    return e


def _queued_tokens(waiting_queue, tree_cache) -> int:
    """Uncached tokens over the WHOLE waiting queue. Runs on every TP rank with identical calls (match_prefix touches the LRU and may
    split a node, so a rank-0-only call lets rank 0's tree/eviction order drift from ranks 1-3). No early break: the set of match_prefix
    calls must not depend on a rank-local threshold. Each request is matched once (cached on the req)."""
    tot = 0
    for r in waiting_queue:
        tot += _uncached(tree_cache, r)
    return tot


def hold_decision(tokens: int, age_s: float, running_bs: int, hold_s: float, token_threshold: int) -> bool:
    """Pure hold rule. True = keep waiting (run another decode step), False = start the extend pass.
    Never hold when disabled or when nothing is decoding (the GPU would idle). Start once the queued uncached tokens reach
    the threshold or the oldest waiter is as old as the hold time, so a request waits at most hold_s before it is scheduled."""
    if hold_s <= 0 or running_bs == 0:
        return False
    return not (tokens >= token_threshold or age_s >= hold_s)


def _decide(waiting_queue, tot: int, running_bs: int) -> bool:
    global _held
    _refresh()
    if not waiting_queue:
        return False
    age = time.perf_counter() - min(r.time_stats.scheduler_recv_time for r in waiting_queue)
    hold = hold_decision(tot, age, running_bs, HOLD_S, TOKENS)
    if hold:
        _held += 1
    elif _held:
        logger.info("coalesce go n=%d tok=%d age_ms=%.0f why=%s held_iters=%d", len(waiting_queue), tot, age * 1e3, "tok" if tot >= TOKENS else "age", _held)
        _held = 0
    return hold


def should_hold(waiting_queue, tree_cache, running_bs: int, group=None) -> bool:
    """Rank-consistent: the decision depends on wall-clock age, which differs between TP ranks by microseconds. Letting each rank decide
    alone sends some ranks into an extend pass while others decode, and the collectives deadlock.
    So group rank 0 decides and broadcasts one flag; every rank calls this at the same scheduler point, once per iteration.
    All state-mutating cache calls (match_prefix in _queued_tokens) run on every rank; only the clock decision is rank 0 only."""
    tot = _queued_tokens(waiting_queue, tree_cache) if running_bs > 0 else 0
    if group is None or torch.distributed.get_world_size(group=group) == 1:
        return _decide(waiting_queue, tot, running_bs)
    flag = torch.zeros(1, dtype=torch.int32)
    if torch.distributed.get_rank(group=group) == 0:
        flag[0] = 1 if _decide(waiting_queue, tot, running_bs) else 0
    torch.distributed.broadcast(flag, src=torch.distributed.get_global_rank(group, 0), group=group)
    return bool(flag.item())
