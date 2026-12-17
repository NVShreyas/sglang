# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Sharded K/V attention for SDSA (SGLANG_OPT_NEMOTRON_SHORTCUT_DCP=1).

Each attention-TP rank stores K/V only for the KV-slot pages it owns (owner = (slot // 64) % world, the rule the sharded
index keys already use). Per layer, for the top-2048 slots (identical on every rank after the sharded select):

  q push -> owner filter (global slots -> local slots + count) -> attention of ALL heads over the owned tokens
  (trtllm-gen sparse decode, return_lse) -> push (o, lse) of each head group to its rank -> in-kernel wait + combine
  (base-2 lse, exp2) -> the existing o_proj + all-reduce.

Decode/verify (CUDA graph safe): symmetric-memory arenas, one per layer (a rank may run a layer ahead of its peers), flags
that the consumer resets (shidx pattern). Extend/prefill (eager): NCCL all_gather of q and all_to_all of (o, lse).
A rank that owns none of a row's tokens contributes lse = -inf (its single filler key is never used).
"""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention import ns_ext_glue as _EG
from sglang.srt.layers.attention.sdsa_decode_select import _bar, _send_rel, _tid

# Watchdog for the in-graph spin waits: a flag that does not arrive within WD_NS (globaltimer ns) means a peer rank is stuck or
# gone; the waiter executes `trap` so the process dies loudly (CUDA error in the log, scheduler watchdog / sigquit) instead of
# hanging forever. Healthy waits last microseconds; 30 s is far above any legitimate rank skew.
WD_NEMOTRON_SHORTCUT_DEFAULT = 30_000_000_000


@triton.jit
def _wait_acq_wd(addrs, WD_NS: tl.constexpr):
    tmo = tl.full(addrs.shape, WD_NS, tl.int64)
    tl.inline_asm_elementwise(
        """
    { .reg .u32 %t<1>; .reg .u64 %g<2>; .reg .pred %p<2>;
      mov.u64 %g0, %globaltimer;
      w_l: atom.global.sys.acquire.cas.b32 %t0, [$1], 1, 0;
      setp.eq.u32 %p0, %t0, 1; @%p0 bra w_d;
      mov.u64 %g1, %globaltimer; sub.u64 %g1, %g1, %g0; setp.gt.u64 %p1, %g1, $2;
      @%p1 trap;
      bra w_l;
      w_d: }""",
        "=r, l, l", [addrs, tmo], dtype=tl.int32, is_pure=False, pack=1,
    )

D = 256  # head_dim
HQ = 8  # q heads per rank (32 / 4)
_D = tl.constexpr(D)
_HQ = tl.constexpr(HQ)


@triton.jit
def _q_push(q, peers, MY: tl.constexpr, G: tl.constexpr, QW: tl.constexpr, QROW: tl.constexpr, Q_OFF: tl.constexpr,
            QF_OFF: tl.constexpr):
    # q: [rows, _HQ, _D] fp8 viewed as int32 [rows, QW]. Receiver layout: int32 [row, G * QW] (sender-major).
    row = tl.program_id(0)
    j = tl.arange(0, QW)
    v = tl.load(q + row * QW + j)
    for m in tl.static_range(G):
        pb = tl.load(peers + m).to(tl.pointer_type(tl.int32))
        tl.store(pb + Q_OFF // 4 + row * QROW + MY * QW + j, v)
    _bar()
    t = tl.arange(0, G)
    if _tid() < G:
        pbs = tl.load(peers + t).to(tl.pointer_type(tl.int32))
        _send_rel(pbs + QF_OFF // 4 + row * 4 + MY)


@triton.jit
def _own_filter(slots, bt, nr, nre, peers, pmap, RANK: tl.constexpr, G: tl.constexpr, LG: tl.constexpr, QF_OFF: tl.constexpr,
                K: tl.constexpr, KB: tl.constexpr, WAIT: tl.constexpr, HAS_PMAP: tl.constexpr = False,
                WD_NS: tl.constexpr = WD_NEMOTRON_SHORTCUT_DEFAULT, pos_out=None, HAS_POS: tl.constexpr = False):
    # Global winners -> this rank's local slots (compacted to the front of the block table, local slot 0 as filler: the
    # attention kernel reads valid slots past seq_len), their count, and (WAIT) the q flags of the G senders.
    row = tl.program_id(0)
    j = tl.arange(0, KB)
    m = j < K
    s = tl.load(slots + row * K + j, mask=m, other=-1)
    own = m & (s >= 0) & (((s >> 6) & (G - 1)) == RANK)
    loc = ((s >> (6 + LG)) << 6) | (s & 63)
    if HAS_PMAP:
        # NVFP4 extend scratch: local page -> page of the per-forward FP8 scratch (see SdsaAttnBackend._plan_ext_dequant)
        loc = (tl.load(pmap + (loc >> 6), mask=own, other=0) << 6) | (loc & 63)
    pos = tl.cumsum(own.to(tl.int32), 0) - 1
    base = bt + row * 2 * K
    tl.store(base + pos, loc, mask=own)
    tl.store(base + K + pos, loc, mask=own)
    n = tl.sum(own.to(tl.int32), 0)
    tl.store(nr + row, n)
    tl.store(nre + row, tl.maximum(n, 1))
    pad = m & (j >= n)
    tl.store(base + j, 0, mask=pad)
    tl.store(base + K + j, 0, mask=pad)
    if HAS_POS:
        # contiguous copy for FlashInfer Cake (positions: valid keys first, then -1)
        tl.store(pos_out + row * K + pos, loc, mask=own)
        tl.store(pos_out + row * K + j, -1, mask=pad)
    if WAIT:
        pb = tl.load(peers + RANK).to(tl.pointer_type(tl.int32))
        t = tl.arange(0, G)
        if _tid() < G:
            _wait_acq_wd(pb + QF_OFF // 4 + row * 4 + t, WD_NS)
        _bar()


@triton.jit
def _o_push(o, lse, nr, peers, MY: tl.constexpr, G: tl.constexpr, OW: tl.constexpr, O_OFF: tl.constexpr,
            LSE_OFF: tl.constexpr, OF_OFF: tl.constexpr):
    # o: [rows, G*_HQ, _D] bf16 as int32 [rows, G*OW] (OW = _HQ*_D/2 int32 per head group); group m goes to rank m.
    row = tl.program_id(0)
    j = tl.arange(0, OW)
    h = tl.arange(0, _HQ)
    n = tl.load(nr + row)
    for m in tl.static_range(G):
        v = tl.load(o + row * (G * OW) + m * OW + j)
        lv = tl.load(lse + row * (G * _HQ) + m * _HQ + h)
        lv = tl.where(n > 0, lv, float("-inf"))
        pb = tl.load(peers + m).to(tl.pointer_type(tl.int32))
        tl.store(pb + O_OFF // 4 + (row * G + MY) * OW + j, v)
        tl.store(pb + LSE_OFF // 4 + (row * G + MY) * _HQ + h, lv.to(tl.int32, bitcast=True))
    _bar()
    t = tl.arange(0, G)
    if _tid() < G:
        pbs = tl.load(peers + t).to(tl.pointer_type(tl.int32))
        _send_rel(pbs + OF_OFF // 4 + row * 4 + MY)


@triton.jit
def _combine(out, peers, RANK: tl.constexpr, G: tl.constexpr, O_OFF: tl.constexpr, LSE_OFF: tl.constexpr,
             OF_OFF: tl.constexpr, WD_NS: tl.constexpr = WD_NEMOTRON_SHORTCUT_DEFAULT):
    row = tl.program_id(0)
    pb = tl.load(peers + RANK).to(tl.pointer_type(tl.int32))
    t = tl.arange(0, G)
    if _tid() < G:
        _wait_acq_wd(pb + OF_OFF // 4 + row * 4 + t, WD_NS)
    _bar()
    h = tl.arange(0, _HQ)
    d = tl.arange(0, _D)
    lbase = (pb + LSE_OFF // 4).to(tl.pointer_type(tl.float32))
    obase = (pb + O_OFF // 4).to(tl.pointer_type(tl.bfloat16))
    mx = tl.load(lbase + (row * G) * _HQ + h)
    for s in tl.static_range(1, G):
        mx = tl.maximum(mx, tl.load(lbase + (row * G + s) * _HQ + h))
    mx = tl.where(mx > float("-inf"), mx, 0.0)
    den = tl.zeros([_HQ], dtype=tl.float32)
    acc = tl.zeros([_HQ, _D], dtype=tl.float32)
    for s in tl.static_range(G):
        l = tl.load(lbase + (row * G + s) * _HQ + h)
        w = tl.where(l > float("-inf"), tl.exp2(l - mx), 0.0)
        den += w
        ov = tl.load(obase + (row * G + s) * (_HQ * _D) + h[:, None] * _D + d[None, :]).to(tl.float32)
        acc += tl.where(w[:, None] > 0.0, w[:, None] * ov, 0.0)
    den = tl.maximum(den, 1e-30)
    tl.store(out + row * (_HQ * _D) + h[:, None] * _D + d[None, :], (acc / den[:, None]).to(tl.bfloat16))


@triton.jit
def _combine_eager(out, ro, rl, n, G: tl.constexpr):
    # ro: bf16 [G, n, HQ, D] partials of my heads from the G ranks, rl: fp32 [G, n, HQ] base-2 lse (-inf = no tokens); out: bf16 [n, HQ*D]
    row = tl.program_id(0)
    h = tl.arange(0, _HQ)
    d = tl.arange(0, _D)
    mx = tl.load(rl + row * _HQ + h)
    for s in tl.static_range(1, G):
        mx = tl.maximum(mx, tl.load(rl + (s * n + row) * _HQ + h))
    mx = tl.where(mx > float("-inf"), mx, 0.0)
    den = tl.zeros([_HQ], dtype=tl.float32)
    acc = tl.zeros([_HQ, _D], dtype=tl.float32)
    for s in tl.static_range(G):
        l = tl.load(rl + (s * n + row) * _HQ + h)
        w = tl.where(l > float("-inf"), tl.exp2(l - mx), 0.0)
        den += w
        ov = tl.load(ro + ((s * n + row) * _HQ + h[:, None]) * _D + d[None, :]).to(tl.float32)
        acc += tl.where(w[:, None] > 0.0, w[:, None] * ov, 0.0)
    den = tl.maximum(den, 1e-30)
    tl.store(out + row * (_HQ * _D) + h[:, None] * _D + d[None, :], (acc / den[:, None]).to(tl.bfloat16))


@triton.jit(do_not_specialize=["pts", "W", "ql"])
def _draft_filter(pt, pts, seqlens, bt, W, nr, nre, peers, ql, RANK: tl.constexpr, G: tl.constexpr, LG: tl.constexpr,
                  QF_OFF: tl.constexpr, PB: tl.constexpr, WAIT: tl.constexpr, WD_NS: tl.constexpr = WD_NEMOTRON_SHORTCUT_DEFAULT):
    # Dense (draft) layer, K/V sharded by physical page (owner = page % G). Row r = query row of request r // ql (row i = r % ql
    # sees the first L_i = seqlens[b] - (ql - 1 - i) keys). Compacts the pages of the request this rank owns (page table order,
    # local page = page >> LG) into bt[row] and counts the owned keys of the first L_i. Only the last owned page can be partial,
    # so reading n tokens in compacted order is exactly the owned keys of the row. A rank that owns none gets page 0 as filler
    # (never used: its lse is -inf in the exchange). WAIT: also waits for the q flags of the G senders (as _own_filter).
    row = tl.program_id(0)
    b = row // ql
    i = row % ql
    L = tl.maximum(tl.load(seqlens + b).to(tl.int32) - (ql - 1 - i), 0)
    npg = (L + 63) // 64
    cnt = tl.sum(tl.zeros([PB], tl.int32), 0)
    tok = tl.sum(tl.zeros([PB], tl.int32), 0)
    prow = pt + b.to(tl.int64) * pts
    brow = bt + row.to(tl.int64) * W
    for s in range(0, npg, PB):
        j = s + tl.arange(0, PB)
        m = j < npg
        p = tl.load(prow + j, mask=m, other=0)
        own = m & ((p & (G - 1)) == RANK)
        oi = own.to(tl.int32)
        pos = cnt + tl.cumsum(oi, 0) - 1
        tl.store(brow + pos, p >> LG, mask=own)
        tok += tl.sum(tl.where(own, tl.minimum(L - j * 64, 64), 0), 0)
        cnt += tl.sum(oi, 0)
    tl.store(brow, 0, mask=cnt == 0)
    tl.store(nr + row, tok)
    tl.store(nre + row, tl.maximum(tok, 1))
    if WAIT:
        pb = tl.load(peers + RANK).to(tl.pointer_type(tl.int32))
        t = tl.arange(0, G)
        if _tid() < G:
            _wait_acq_wd(pb + QF_OFF // 4 + row * 4 + t, WD_NS)
        _bar()


@triton.jit
def _stage_pages(src_pages, peers, out_k, out_v, v_off, LG: tl.constexpr, G: tl.constexpr, PAGE_I32: tl.constexpr):
    # One program per staged page: copy the K and V rows (PAGE_I32 int32 each) of global page src_pages[i] from the rank that
    # owns it (peers = base pointers of that rank's fused [2, rows, 1, D] K/V buffer, v_off = byte offset of V).
    i = tl.program_id(0)
    pg = tl.load(src_pages + i).to(tl.int64)
    base = tl.load(peers + (pg & (G - 1)))
    off = (pg >> LG) * (PAGE_I32 * 4)
    kp = (base + off).to(tl.pointer_type(tl.int32))
    vp = (base + v_off + off).to(tl.pointer_type(tl.int32))
    c = tl.arange(0, PAGE_I32)
    o = i.to(tl.int64) * PAGE_I32 + c
    tl.store(out_k + o, tl.load(kp + c))
    tl.store(out_v + o, tl.load(vp + c))


def _al(x: int) -> int:
    return (x + 255) // 256 * 256


class DcpExchange:
    """Per-layer symmetric arenas + kernels for the sharded-K/V attention of one TP group."""

    def __init__(self, group, rank: int, world: int, num_layers: int, topk: int, device, max_rows: int):
        import torch.distributed._symmetric_memory as symm_mem

        if world & (world - 1) or world > 4 or world < 2:
            raise ValueError(f"SGLANG_OPT_NEMOTRON_SHORTCUT_DCP needs attention TP 2 or 4, got {world}")
        self.group, self.rank, self.G, self.device, self.K = group, rank, world, device, topk
        self.LG = world.bit_length() - 1
        self.RM = max_rows
        self.HQG = world * HQ
        G, RM = world, max_rows
        lay, p = {}, 0
        for name, sz in (
            ("Q", RM * self.HQG * D),
            ("QF", RM * 16),
            ("O", RM * G * HQ * D * 2),
            ("LSE", RM * G * HQ * 4),
            ("OF", RM * 16),
        ):
            lay[name] = p
            p += _al(sz)
        lay["total"] = p
        self.lay = lay
        self.arena, self.peers = [], []
        for _ in range(num_layers):
            b = symm_mem.empty(lay["total"], dtype=torch.uint8, device=device)
            b.zero_()
            hdl = symm_mem.rendezvous(b, group=group)
            self.arena.append(b)
            self.peers.append(torch.tensor(list(hdl.buffer_ptrs), dtype=torch.int64, device=device))
        # Per-rank scratch shared by all layers (consumed in stream order within the layer).
        self.bt = torch.zeros(RM, 2, topk, dtype=torch.int32, device=device)
        self.nr = torch.zeros(RM, dtype=torch.int32, device=device)
        self.nre = torch.ones(RM, dtype=torch.int32, device=device)
        self.o = torch.zeros(RM, self.HQG, D, dtype=torch.bfloat16, device=device)
        self.lse = torch.zeros(RM, self.HQG, dtype=torch.float32, device=device)
        self._warm = False
        _EG.warmup(device, G, HQ, D, topk)

    # ---------------- decode / verify (graph safe) ----------------
    def push_q(self, q: torch.Tensor, layer_slot: int) -> None:
        """q: [rows, HQ, D] fp8, contiguous. Sends it to every rank's arena of this layer."""
        rows = q.shape[0]
        lay = self.lay
        qv = q.view(torch.int32).view(rows, HQ * D // 4)
        _q_push[(rows,)](
            qv, self.peers[layer_slot], MY=self.rank, G=self.G, QW=HQ * D // 4, QROW=self.HQG * D // 4,
            Q_OFF=lay["Q"], QF_OFF=lay["QF"], num_warps=4,
        )

    def attend(self, rows: int, slots: torch.Tensor, kv_cache, layer_slot: int, call) -> torch.Tensor:
        """slots: int32 [rows, K] global winners. call(q_all, bt, nre, out, lse) runs the sparse trtllm-gen decode on the
        local K/V. Returns the combined o for this rank's heads, bf16 [rows, HQ * D]."""
        lay, pe = self.lay, self.peers[layer_slot]
        K = self.K
        want_pos = getattr(call, "needs_pos", False)
        if want_pos and getattr(self, "pos", None) is None:
            self.pos = torch.empty(self.RM, K, dtype=torch.int32, device=self.device)
        _own_filter[(rows,)](
            slots, self.bt, self.nr, self.nre, pe, pe, RANK=self.rank, G=self.G, LG=self.LG, QF_OFF=lay["QF"], K=K,
            KB=triton.next_power_of_2(K), WAIT=True, num_warps=8, pos_out=self.pos if want_pos else None, HAS_POS=want_pos,
        )
        ar = self.arena[layer_slot]
        qa = ar[lay["Q"] : lay["Q"] + self.RM * self.HQG * D].view(torch.float8_e4m3fn).view(self.RM, self.HQG, D)
        if want_pos:
            call(qa[:rows], self.bt[:rows], self.nre[:rows], self.o[:rows], self.lse[:rows], pos=self.pos[:rows])
        else:
            call(qa[:rows], self.bt[:rows], self.nre[:rows], self.o[:rows], self.lse[:rows])
        _o_push[(rows,)](
            self.o.view(torch.int32), self.lse, self.nr, pe, MY=self.rank, G=self.G, OW=HQ * D // 2,
            O_OFF=lay["O"], LSE_OFF=lay["LSE"], OF_OFF=lay["OF"], num_warps=8,
        )
        out = torch.empty(rows, HQ * D, dtype=torch.bfloat16, device=self.device)
        _combine[(rows,)](out, pe, RANK=self.rank, G=self.G, O_OFF=lay["O"], LSE_OFF=lay["LSE"], OF_OFF=lay["OF"],
                          num_warps=8)
        return out

    def warm(self) -> None:
        """Eager, collective: compile the exchange kernels (a capture cannot) with one empty row."""
        if self._warm:
            return
        self._warm = True
        if os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_NVFP4_PAGE_LAYOUT", "0") == "1" and getattr(self, "pos", None) is None:
            self.pos = torch.empty(self.RM, self.K, dtype=torch.int32, device=self.device)  # Cake positions, allocated before any capture
        q = torch.zeros(1, HQ, D, dtype=torch.float8_e4m3fn, device=self.device)
        slots = torch.full((1, self.K), -1, dtype=torch.int32, device=self.device)

        def call(qa, bt, nre, o, lse):
            o.zero_()
            lse.zero_()

        self.push_q(q, 0)
        self.attend(1, slots, None, 0, call)
        torch.cuda.synchronize()


    # ---------------- dense (draft) layer, decode-shaped rows (graph safe) ----------------
    def ensure_dense(self, width: int) -> None:
        """Eager: the per-row compacted page table scratch ([max_rows, width] int32) the dense filter writes."""
        if getattr(self, "_dbt", None) is None or self._dbt.shape[1] != width:
            self._dbt = torch.zeros(self.RM, width, dtype=torch.int32, device=self.device)

    def attend_dense(self, rows: int, page_table: torch.Tensor, seqlens: torch.Tensor, ql: int, call,
                     layer_slot: int = 0) -> torch.Tensor:
        """page_table: int32 [bs, W] global page ids (rows = bs * ql); seqlens: int32 [bs] key count incl. the ql new tokens.
        The q rows were pushed with push_q(q, layer_slot). call(q_all, bt, nre, o, lse) runs the dense paged trtllm-gen decode
        (q_len 1, return_lse) on this rank's local pages. Returns the combined o for this rank's heads, bf16 [rows, HQ * D]."""
        lay, pe = self.lay, self.peers[layer_slot]
        W = page_table.shape[1]
        _draft_filter[(rows,)](
            page_table, page_table.stride(0), seqlens, self._dbt, W, self.nr, self.nre, pe, ql, RANK=self.rank, G=self.G,
            LG=self.LG, QF_OFF=lay["QF"], PB=1024, WAIT=True, num_warps=8,
        )
        ar = self.arena[layer_slot]
        qa = ar[lay["Q"] : lay["Q"] + self.RM * self.HQG * D].view(torch.float8_e4m3fn).view(self.RM, self.HQG, D)
        call(qa[:rows], self._dbt[:rows], self.nre[:rows], self.o[:rows], self.lse[:rows])
        _o_push[(rows,)](
            self.o.view(torch.int32), self.lse, self.nr, pe, MY=self.rank, G=self.G, OW=HQ * D // 2,
            O_OFF=lay["O"], LSE_OFF=lay["LSE"], OF_OFF=lay["OF"], num_warps=8,
        )
        out = torch.empty(rows, HQ * D, dtype=torch.bfloat16, device=self.device)
        _combine[(rows,)](out, pe, RANK=self.rank, G=self.G, O_OFF=lay["O"], LSE_OFF=lay["LSE"], OF_OFF=lay["OF"],
                          num_warps=8)
        return out

    def warm_dense(self, width: int = 64) -> None:
        """Eager, collective: compile the dense filter + exchange kernels with one empty row (a capture cannot)."""
        self.ensure_dense(width)
        q = torch.zeros(1, HQ, D, dtype=torch.float8_e4m3fn, device=self.device)
        pt = torch.zeros(1, width, dtype=torch.int32, device=self.device)
        sl = torch.ones(1, dtype=torch.int32, device=self.device)

        def call(qa, bt, nre, o, lse):
            o.zero_()
            lse.zero_()

        self.push_q(q, 0)
        self.attend_dense(1, pt, sl, 1, call, 0)
        torch.cuda.synchronize()

    # ---------------- extend / prefill (eager, NCCL) ----------------
    def attend_eager(self, q: torch.Tensor, slots: torch.Tensor, call) -> torch.Tensor:
        """q: [n, HQ, D] fp8; slots: int32 [n, K] global winners. All ranks call this with the same n, in the same order."""
        return self.finish_eager(self.start_eager(q, slots, call))

    def eager_begin(self, q: torch.Tensor):
        """q: [N, HQ, D] fp8 of all rows of the layer. One all_gather for the whole layer; returns the state used by
        eager_chunk / eager_end. All ranks must call with the same N in the same order."""
        import torch.distributed as dist

        n, G, dev = q.shape[0], self.G, self.device
        qa = torch.empty(G, n, HQ, D, dtype=torch.uint8, device=dev)
        dist.all_gather_into_tensor(qa, q.view(torch.uint8).contiguous(), group=self.group)
        return {
            "n": n,
            "q_all": (_EG.swap01(qa.view(G, n, HQ * D)).view(torch.float8_e4m3fn).view(n, self.HQG, D) if _EG.on() else qa.view(torch.float8_e4m3fn).permute(1, 0, 2, 3).reshape(n, self.HQG, D)),
            "o": torch.empty(n, self.HQG, D, dtype=torch.bfloat16, device=dev),
            "lse": torch.empty(n, self.HQG, dtype=torch.float32, device=dev),
            "nr": torch.empty(n, dtype=torch.int32, device=dev),
        }

    def eager_chunk(self, st, start: int, end: int, slots: torch.Tensor, call, pmap: torch.Tensor | None = None) -> None:
        """Owner filter + local-K/V attention of rows [start, end) into the layer's partial o / lse."""
        n, K, dev = end - start, self.K, self.device
        bt = torch.empty(n, 2, K, dtype=torch.int32, device=dev)
        nre = torch.empty(n, dtype=torch.int32, device=dev)
        nr = st["nr"][start:end]
        want_pos = getattr(call, "needs_pos", False)
        pos = torch.empty(n, K, dtype=torch.int32, device=dev) if want_pos else None
        _own_filter[(n,)](
            slots.contiguous(), bt, nr, nre, nr, nr if pmap is None else pmap, RANK=self.rank, G=self.G, LG=self.LG, QF_OFF=0, K=K,
            KB=triton.next_power_of_2(K), WAIT=False, HAS_PMAP=pmap is not None, num_warps=8, pos_out=pos, HAS_POS=want_pos,
        )
        if want_pos:
            call(st["q_all"][start:end], bt, nre, st["o"][start:end], st["lse"][start:end], pos=pos)
        else:
            call(st["q_all"][start:end], bt, nre, st["o"][start:end], st["lse"][start:end])

    def eager_end(self, st) -> torch.Tensor:
        """One o/lse exchange + combine for the whole layer; returns bf16 [N, HQ * D]."""
        import torch.distributed as dist

        n, G = st["n"], self.G
        if _EG.on():
            so = _EG.swap01(st["o"].view(n, G, HQ * D)).view(G, n, HQ, D)
            sl = _EG.lse_perm(st["lse"], st["nr"], G, HQ)
        else:
            lse = torch.where((st["nr"] > 0)[:, None], st["lse"], torch.full_like(st["lse"], float("-inf")))
            so = st["o"].view(n, G, HQ, D).permute(1, 0, 2, 3).contiguous()
            sl = lse.view(n, G, HQ).permute(1, 0, 2).contiguous()
        ro, rl = torch.empty_like(so), torch.empty_like(sl)
        dist.all_to_all_single(ro, so, group=self.group)
        dist.all_to_all_single(rl, sl, group=self.group)
        out = torch.empty(n, HQ * D, dtype=torch.bfloat16, device=self.device)
        _combine_eager[(n,)](out, ro, rl, n, G=G, num_warps=4)
        return out

    def attend_eager(self, q: torch.Tensor, slots: torch.Tensor, call) -> torch.Tensor:
        st = self.eager_begin(q)
        self.eager_chunk(st, 0, q.shape[0], slots, call)
        return self.eager_end(st)
