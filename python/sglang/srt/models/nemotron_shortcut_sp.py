# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Extend-pass sequence-parallel residual for Nemotron Shortcut (TP only, breakable prefill graph).

Today every sync of an extend pass is: all-reduce(bf16 [M, H]) -> wide_step (fp32 3-stream write + RMSNorm read
+ fp4 quant) on M rows. Here the pass keeps the residual sharded by rows (M/tp per rank):

    GEMM partial [M,H] -> multimem reduce-scatter -> wide_step (write + next reads + fp4 quant) on M/tp rows
                                                  -> multimem all-gather of the fp4 activation + scales
                                                     (bf16 rows only for the consumers that need bf16)

Both collectives are the stack's `sp_collective` ops. Row shards are whole 128-row swizzled scale tiles (the
prefill graph buckets are multiples of 512 above 3k). Only the bf16 summation order changes (Q2); the residual
add stays local fp32 and the fp4 all-gather is a copy.

Variants live inside the prefill graph: a bucket is captured once per variant (ns_sp, ns_bundle) and the replay
picks one from two control files, polled on group rank 0 and broadcast on a private gloo group, so every TP rank
picks the same graph on the same pass (a mismatch would deadlock the collectives):
  SGLANG_OPT_NEMOTRON_SHORTCUT_SPRESID_CTL  (/tmp/ns_spresid)    0 = off, N > 0 = SP residual for buckets >= N rows
  SGLANG_OPT_NEMOTRON_SHORTCUT_EXTBUNDLE_CTL (/tmp/ns_extbundle)  0/1 = bundled layer-end write + next-layer reads for extend
Capture needs SGLANG_OPT_NEMOTRON_SHORTCUT_SPV=1 (default off: nothing changes). SGLANG_OPT_NEMOTRON_SHORTCUT_SPV_SIZES limits the captured buckets
(default every multiple of 512 in [3072, 16384]; "a-b" ranges and comma lists), SGLANG_OPT_NEMOTRON_SHORTCUT_SPV_KINDS (sp,bundle).
"""

from __future__ import annotations

import contextlib
import logging
import os
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_SPV", "0") == "1"
KINDS = [k for k in os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_SPV_KINDS", "sp,bundle").split(",") if k]
CTL_SP = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_SPRESID_CTL", "/tmp/ns_spresid")
CTL_BUNDLE = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_EXTBUNDLE_CTL", "/tmp/ns_extbundle")
LABEL = {"sp": "ns_sp", "bundle": "ns_bundle"}
_RS_TUNING = (128, 1024)  # (num_blocks, block_size), multimem pull reduce-scatter
_AG_TUNING = (64, 512)  # direct multimem all-gather

_cap: Optional[str] = None  # variant being captured / warmed up ("sp", "bundle") or None
_captured: set = set()  # (size, kind)
_state = {"sp": 0, "bundle": 0}  # rank-consistent, refreshed once per replayed extend pass
_file_cache = {"t": 0.0, "v": (0, 0)}
_gloo = None
_counts: dict = {}  # replayed passes per variant label (None = default graph)
_ctx: Optional["_Ctx"] = None


def _parse_sizes():
    spec = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_SPV_SIZES", "3072-16384")
    out = set()
    for part in spec.split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1, 512))
        else:
            out.add(int(part))
    return {s for s in out if s % 512 == 0}


_SIZES = _parse_sizes() if ENABLED else set()


def capture_variant() -> Optional[str]:
    return _cap


def capture_variants(size: int):
    if not ENABLED or size not in _SIZES:
        return []
    return [k for k in KINDS if k in LABEL]


@contextlib.contextmanager
def capture_scope(kind: Optional[str], size: int = 0):
    global _cap
    prev = _cap
    _cap = kind
    try:
        yield
        if kind is not None:
            _captured.add((size, kind))
    finally:
        _cap = prev


# ---------------------------------------------------------------------------
# rank-consistent control files
# ---------------------------------------------------------------------------
def _read_ctl(path: str) -> int:
    try:
        with open(path) as f:
            s = f.read().strip().split()
        return int(s[0]) if s else 0
    except Exception:
        return 0


def begin_pass() -> None:
    """Once per replayed extend pass (all ranks, same order): rank 0 reads the control files (cached 0.5 s) and
    broadcasts them on the private gloo group."""
    from sglang.srt.runtime_context import get_parallel

    tp = get_parallel().tp_group
    if tp.world_size == 1 or _gloo is None:
        return
    t = torch.zeros(2, dtype=torch.int64)
    if tp.rank_in_group == 0:
        now = time.monotonic()
        if now - _file_cache["t"] >= 0.5:
            _file_cache["t"] = now
            _file_cache["v"] = (_read_ctl(CTL_SP), _read_ctl(CTL_BUNDLE))
        t[0], t[1] = _file_cache["v"]
    torch.distributed.broadcast(t, src=tp.ranks[0], group=_gloo)
    new = (int(t[0]), int(t[1]))
    if new != (_state["sp"], _state["bundle"]):
        logger.info("ns spresid control: sp=%d bundle=%d (replays so far by variant %s)", *new, dict(_counts))
    _state["sp"], _state["bundle"] = new


def replay_variant(size: int) -> Optional[str]:
    """Shape-key label for this replay, None for the default graph."""
    if not ENABLED:
        return None
    sp = _state["sp"]
    lab = None
    if sp > 0 and size >= sp and (size, "sp") in _captured:
        lab = LABEL["sp"]
    elif _state["bundle"] and (size, "bundle") in _captured:
        lab = LABEL["bundle"]
    return lab


def note_replay(label: Optional[str]) -> None:
    _counts[label] = _counts.get(label, 0) + 1


def init_for_capture() -> None:
    """Collective on the TP group, before any graph capture: private gloo group for the control broadcast and the
    symmetric buffers."""
    global _gloo, ENABLED, _SIZES
    if not ENABLED:
        return
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().attn_dp_size > 1:
        # The variants assume every TP rank replays every extend pass (per-pass control broadcast, TP-wide collectives).
        logger.warning("SGLANG_OPT_NEMOTRON_SHORTCUT_SPV is ignored under attention DP")
        ENABLED = False
        _SIZES = set()
        return
    if _gloo is None:
        _gloo = torch.distributed.new_group(ranks=get_parallel().tp_group.ranks, backend="gloo")
    if "sp" in KINDS:
        ctx()


# ---------------------------------------------------------------------------
# symmetric buffers and collectives
# ---------------------------------------------------------------------------
class _Ctx:
    def __init__(self, hidden: int, maxm: int):
        from torch._C._distributed_c10d import _SymmetricMemory

        from sglang.kernels.ops.communication import sp_collective
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            V2_PUSH_SLOT,
            WorkspaceRequest,
            finalize_symm_workspaces,
            request_group_workspace,
        )
        from sglang.srt.runtime_context import get_parallel

        tp = get_parallel().tp_group
        self.tp = tp
        self.ws = tp.world_size
        self.rank = tp.rank_in_group
        self.H = hidden
        self.maxm = maxm
        self.sp = sp_collective
        lease = request_group_workspace(
            tp, WorkspaceRequest(owner="ns_spresid", push_slot_bytes=V2_PUSH_SLOT, semaphores=1)
        )
        assert lease is not None and lease.has_multicast, "ns spresid needs a multicast symmetric workspace"
        sp_collective.register_comm(lease.get_communicator, world_size=self.ws)
        finalize_symm_workspaces()
        gname = tp.cpu_group.group_name
        dev = torch.device("cuda", torch.cuda.current_device())

        def symm(width, dtype=torch.bfloat16):
            with torch.inference_mode(False):
                r = _SymmetricMemory.empty_strided_p2p((maxm * width,), [1], dtype, dev, gname).view(maxm, width)
            h = _SymmetricMemory.rendezvous(r)
            assert h is not None and h.multicast_ptr != 0
            return r, int(h.multicast_ptr)

        self.rs_in, self.rs_mc = symm(hidden)
        self.ag_q, self.ag_q_mc = symm(hidden // 4)  # fp4 bytes (H/2 per row) viewed as bf16
        pcols = (hidden // 16 + 3) // 4 * 4
        self.pcols = pcols
        self.ag_sf, self.ag_sf_mc = symm(pcols // 2)  # e4m3 scales viewed as bf16
        self.ag_bf = [symm(hidden), symm(hidden)]
        mib = sum(t.numel() * 2 for t in (self.rs_in, self.ag_q, self.ag_sf, self.ag_bf[0][0], self.ag_bf[1][0])) / 2**20
        logger.info("ns spresid: tp=%d rows<=%d symmetric buffers %.0f MiB", self.ws, maxm, mib)

    def reduce_scatter(self, x: torch.Tensor) -> torch.Tensor:
        """x: this rank's bf16 [M, H] partial (any tensor; copied into the symmetric input) -> [M/tp, H] summed shard."""
        M = x.shape[0]
        buf = self.rs_in[:M]
        buf.copy_(x)
        out = torch.empty(M // self.ws, self.H, dtype=torch.bfloat16, device=x.device)
        self.sp.reduce_scatter_pull(
            self.ws, buf, out, None, input_mc_ptr=self.rs_mc, tuning=self.sp.Tuning(*_RS_TUNING)
        )
        return out

    def _ag(self, shard: torch.Tensor, buf: torch.Tensor, mc: int, M: int) -> torch.Tensor:
        out = buf[:M]
        self.sp.all_gather_direct(
            self.ws, shard.view(torch.bfloat16), out, output_mc_ptr=mc, tuning=self.sp.Tuning(*_AG_TUNING)
        )
        return out

    def gather_bf16(self, shard: torch.Tensor, slot: int) -> torch.Tensor:
        M = shard.shape[0] * self.ws
        buf, mc = self.ag_bf[slot]
        return self._ag(shard, buf, mc, M)

    def gather_act(self, act, slot: int):
        """Fp4Act (packed fp4 [Ms, H/2], scales [Ms, pcols]) or bf16 [Ms, H] shard -> full-row operand."""
        from sglang.srt.models.nemotron_shortcut_fused import Fp4Act

        if not isinstance(act, tuple):
            return self.gather_bf16(act, slot)
        q, sf = act
        M = q.shape[0] * self.ws
        qf = self._ag(q, self.ag_q, self.ag_q_mc, M).view(torch.uint8)
        sff = self._ag(sf.view(torch.uint8).contiguous(), self.ag_sf, self.ag_sf_mc, M).view(torch.uint8)
        return Fp4Act((qf, sff.view(torch.float8_e4m3fn)))


def ctx(hidden: int = 5632) -> _Ctx:
    global _ctx
    if _ctx is None:
        from sglang.srt.runtime_context import get_schedule

        maxm = int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_SP_MAXM", "0") or 0) or int(get_schedule().chunked_prefill_size or 16384)
        _ctx = _Ctx(hidden, maxm)
    return _ctx
