# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Sharded K/V attention for SDSA (--dcp-size > 1).

Each attention-TP rank stores K/V only for the KV-slot pages it owns (owner =
``(slot // 64) % world``, the rule the sharded index keys use). Per layer, for the
Top-K slots (identical on every rank after the sharded select):

  q exchange -> owner filter (global slots -> local slots and their count)
  -> attention of ALL heads over the owned tokens (trtllm-gen sparse decode with the
  log-sum-exp) -> exchange of (o, lse) of each head group with its rank
  -> combine of the partials of the ranks -> the usual o_proj and all-reduce.

The combine is the split-softmax merge: with the base-2 lse l_s of each rank's partial
o_s, m = max_s l_s, w_s = 2^(l_s - m) and o = sum_s w_s o_s / sum_s w_s. A rank that owns
none of a row's tokens reports lse = -inf and gets weight 0.

Decode and verify run under CUDA graphs: symmetric-memory arenas (one per layer, since
a rank may run a layer ahead of its peers) and per-row flags that the consumer resets.
Extend runs eagerly with NCCL: an all_gather of q and an all_to_all of (o, lse).
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.layers.attention.sdsa_decode_select import _bar, _send_rel, _tid

# A flag that does not arrive within this time (globaltimer ns) means a peer rank is stuck
# or gone: the waiter traps, so the process fails with a CUDA error instead of hanging.
# Healthy waits last microseconds.
_WAIT_TIMEOUT_NS = tl.constexpr(30_000_000_000)

# Head dim of the model and query heads per rank the kernels are written for.
HEAD_DIM = 256
HEADS_PER_RANK = 8
_D = tl.constexpr(HEAD_DIM)
_HQ = tl.constexpr(HEADS_PER_RANK)
# Largest attention-TP size (one flag word per sender in a 16-byte row of flags).
_MAX_WORLD = 4


@triton.jit
def _wait_acq_timeout(addrs, TIMEOUT_NS: tl.constexpr):
    timeout = tl.full(addrs.shape, TIMEOUT_NS, tl.int64)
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
        "=r, l, l",
        [addrs, timeout],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _q_push(
    q,
    peers,
    MY: tl.constexpr,
    G: tl.constexpr,
    QW: tl.constexpr,
    QROW: tl.constexpr,
    Q_OFF: tl.constexpr,
    QF_OFF: tl.constexpr,
):
    # q: [rows, HQ, D] fp8 viewed as int32 [rows, QW]. Receiver layout: int32
    # [row, G * QW] (sender-major), one release flag per row and sender.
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
def _own_filter(
    slots,
    bt,
    nr,
    nre,
    peers,
    RANK: tl.constexpr,
    G: tl.constexpr,
    LG: tl.constexpr,
    QF_OFF: tl.constexpr,
    K: tl.constexpr,
    KB: tl.constexpr,
    WAIT: tl.constexpr,
):
    # Global winners -> this rank's local slots, compacted to the front of the block
    # table (local slot 0 as filler: the attention kernel reads valid slots past
    # seq_len), their count, and (WAIT) the q flags of the G senders.
    row = tl.program_id(0)
    j = tl.arange(0, KB)
    m = j < K
    s = tl.load(slots + row * K + j, mask=m, other=-1)
    own = m & (s >= 0) & (((s >> 6) & (G - 1)) == RANK)
    loc = ((s >> (6 + LG)) << 6) | (s & 63)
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
    if WAIT:
        pb = tl.load(peers + RANK).to(tl.pointer_type(tl.int32))
        t = tl.arange(0, G)
        if _tid() < G:
            _wait_acq_timeout(pb + QF_OFF // 4 + row * 4 + t, _WAIT_TIMEOUT_NS)
        _bar()


@triton.jit
def _o_push(
    o,
    lse,
    nr,
    peers,
    MY: tl.constexpr,
    G: tl.constexpr,
    OW: tl.constexpr,
    O_OFF: tl.constexpr,
    LSE_OFF: tl.constexpr,
    OF_OFF: tl.constexpr,
):
    # o: [rows, G*HQ, D] bf16 as int32 [rows, G*OW] (OW = HQ*D/2 int32 per head group);
    # head group m goes to rank m.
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
        tl.store(
            pb + LSE_OFF // 4 + (row * G + MY) * _HQ + h,
            lv.to(tl.int32, bitcast=True),
        )
    _bar()
    t = tl.arange(0, G)
    if _tid() < G:
        pbs = tl.load(peers + t).to(tl.pointer_type(tl.int32))
        _send_rel(pbs + OF_OFF // 4 + row * 4 + MY)


@triton.jit
def _combine(
    out,
    peers,
    RANK: tl.constexpr,
    G: tl.constexpr,
    O_OFF: tl.constexpr,
    LSE_OFF: tl.constexpr,
    OF_OFF: tl.constexpr,
):
    row = tl.program_id(0)
    pb = tl.load(peers + RANK).to(tl.pointer_type(tl.int32))
    t = tl.arange(0, G)
    if _tid() < G:
        _wait_acq_timeout(pb + OF_OFF // 4 + row * 4 + t, _WAIT_TIMEOUT_NS)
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
        lv = tl.load(lbase + (row * G + s) * _HQ + h)
        w = tl.where(lv > float("-inf"), tl.exp2(lv - mx), 0.0)
        den += w
        ov = tl.load(
            obase + (row * G + s) * (_HQ * _D) + h[:, None] * _D + d[None, :]
        ).to(tl.float32)
        acc += tl.where(w[:, None] > 0.0, w[:, None] * ov, 0.0)
    den = tl.maximum(den, 1e-30)
    tl.store(
        out + row * (_HQ * _D) + h[:, None] * _D + d[None, :],
        (acc / den[:, None]).to(tl.bfloat16),
    )


@triton.jit
def _combine_eager(out, ro, rl, n, G: tl.constexpr):
    # ro: bf16 [G, n, HQ, D] partials of my heads from the G ranks; rl: fp32 [G, n, HQ]
    # base-2 lse (-inf = no tokens); out: bf16 [n, HQ*D].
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
        lv = tl.load(rl + (s * n + row) * _HQ + h)
        w = tl.where(lv > float("-inf"), tl.exp2(lv - mx), 0.0)
        den += w
        ov = tl.load(ro + ((s * n + row) * _HQ + h[:, None]) * _D + d[None, :]).to(
            tl.float32
        )
        acc += tl.where(w[:, None] > 0.0, w[:, None] * ov, 0.0)
    den = tl.maximum(den, 1e-30)
    tl.store(
        out + row * (_HQ * _D) + h[:, None] * _D + d[None, :],
        (acc / den[:, None]).to(tl.bfloat16),
    )


@triton.jit(do_not_specialize=["pts", "W", "ql"])
def _draft_filter(
    pt,
    pts,
    seqlens,
    bt,
    W,
    nr,
    nre,
    peers,
    ql,
    RANK: tl.constexpr,
    G: tl.constexpr,
    LG: tl.constexpr,
    QF_OFF: tl.constexpr,
    PB: tl.constexpr,
    WAIT: tl.constexpr,
):
    # Dense layer (the MTP draft), K/V sharded by page (owner = page % G). Row r is query
    # row i = r % ql of request b = r // ql; it sees the first
    # L_i = seqlens[b] - (ql - 1 - i) keys. Compacts the pages of the request this rank owns
    # (in page table order, at local page = page >> LG) into bt[row] and counts the owned
    # keys among the first L_i. Only the last owned page can be partial, so reading n
    # tokens in compacted order is exactly the owned keys of the row. A rank that owns
    # none gets page 0 as filler (its lse is -inf in the exchange, weight 0). WAIT: also
    # waits for the q flags of the G senders, as _own_filter does.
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
            _wait_acq_timeout(pb + QF_OFF // 4 + row * 4 + t, _WAIT_TIMEOUT_NS)
        _bar()


@triton.jit
def _stage_pages(
    src_pages,
    peers,
    out_k,
    out_v,
    v_off,
    LG: tl.constexpr,
    G: tl.constexpr,
    PAGE_I32: tl.constexpr,
):
    # One program per staged page: copies the K and V rows (PAGE_I32 int32 each) of global
    # page src_pages[i] from the rank that owns it. peers holds the base pointers of each
    # rank's fused [2, rows, heads, dim] K/V buffer, v_off the byte offset of V in it.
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


def _align(x: int) -> int:
    return (x + 255) // 256 * 256


class DcpExchange:
    """Per-layer symmetric arenas and kernels for the sharded-K/V attention of one
    attention-TP group."""

    def __init__(
        self,
        group,
        rank: int,
        world: int,
        num_layers: int,
        topk: int,
        device,
        max_rows: int,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        if world & (world - 1) or world < 2 or world > _MAX_WORLD:
            raise ValueError(
                f"Sharded K/V storage needs an attention-TP size of 2 or 4, got {world}."
            )
        self.group, self.rank, self.G, self.device, self.K = (
            group,
            rank,
            world,
            device,
            topk,
        )
        self.LG = world.bit_length() - 1
        self.RM = max_rows
        self.HQG = world * HEADS_PER_RANK
        G, RM = world, max_rows
        layout, offset = {}, 0
        for name, size in (
            ("Q", RM * self.HQG * HEAD_DIM),
            ("QF", RM * 16),
            ("O", RM * G * HEADS_PER_RANK * HEAD_DIM * 2),
            ("LSE", RM * G * HEADS_PER_RANK * 4),
            ("OF", RM * 16),
        ):
            layout[name] = offset
            offset += _align(size)
        layout["total"] = offset
        self.lay = layout
        self.arena, self.peers = [], []
        for _ in range(num_layers):
            buf = symm_mem.empty(layout["total"], dtype=torch.uint8, device=device)
            buf.zero_()
            handle = symm_mem.rendezvous(buf, group=group)
            self.arena.append(buf)
            self.peers.append(
                torch.tensor(list(handle.buffer_ptrs), dtype=torch.int64, device=device)
            )
        # Per-rank scratch shared by all layers (consumed in stream order within a layer).
        self.bt = torch.zeros(RM, 2, topk, dtype=torch.int32, device=device)
        self.nr = torch.zeros(RM, dtype=torch.int32, device=device)
        self.nre = torch.ones(RM, dtype=torch.int32, device=device)
        self.o = torch.zeros(
            RM, self.HQG, HEAD_DIM, dtype=torch.bfloat16, device=device
        )
        self.lse = torch.zeros(RM, self.HQG, dtype=torch.float32, device=device)
        self._warm = False

    # ---------------- decode / verify (graph safe) ----------------
    def push_q(self, q: torch.Tensor, layer_slot: int) -> None:
        """q: [rows, HQ, D] fp8, contiguous. Sends it to every rank's arena of this layer."""
        rows = q.shape[0]
        lay = self.lay
        qv = q.view(torch.int32).view(rows, HEADS_PER_RANK * HEAD_DIM // 4)
        _q_push[(rows,)](
            qv,
            self.peers[layer_slot],
            MY=self.rank,
            G=self.G,
            QW=HEADS_PER_RANK * HEAD_DIM // 4,
            QROW=self.HQG * HEAD_DIM // 4,
            Q_OFF=lay["Q"],
            QF_OFF=lay["QF"],
            num_warps=4,
        )

    def attend(
        self, rows: int, slots: torch.Tensor, layer_slot: int, call
    ) -> torch.Tensor:
        """slots: int32 [rows, K] global winners. ``call(q_all, bt, nre, out, lse)`` runs
        the sparse decode on the local K/V. Returns the combined o of this rank's heads,
        bf16 [rows, HQ * D]."""
        lay, peers = self.lay, self.peers[layer_slot]
        topk = self.K
        _own_filter[(rows,)](
            slots,
            self.bt,
            self.nr,
            self.nre,
            peers,
            RANK=self.rank,
            G=self.G,
            LG=self.LG,
            QF_OFF=lay["QF"],
            K=topk,
            KB=triton.next_power_of_2(topk),
            WAIT=True,
            num_warps=8,
        )
        arena = self.arena[layer_slot]
        q_all = (
            arena[lay["Q"] : lay["Q"] + self.RM * self.HQG * HEAD_DIM]
            .view(torch.float8_e4m3fn)
            .view(self.RM, self.HQG, HEAD_DIM)
        )
        call(
            q_all[:rows],
            self.bt[:rows],
            self.nre[:rows],
            self.o[:rows],
            self.lse[:rows],
        )
        _o_push[(rows,)](
            self.o.view(torch.int32),
            self.lse,
            self.nr,
            peers,
            MY=self.rank,
            G=self.G,
            OW=HEADS_PER_RANK * HEAD_DIM // 2,
            O_OFF=lay["O"],
            LSE_OFF=lay["LSE"],
            OF_OFF=lay["OF"],
            num_warps=8,
        )
        out = torch.empty(
            rows, HEADS_PER_RANK * HEAD_DIM, dtype=torch.bfloat16, device=self.device
        )
        _combine[(rows,)](
            out,
            peers,
            RANK=self.rank,
            G=self.G,
            O_OFF=lay["O"],
            LSE_OFF=lay["LSE"],
            OF_OFF=lay["OF"],
            num_warps=8,
        )
        return out

    def warm(self) -> None:
        """Eager and collective: compile the exchange kernels (a capture cannot) with one
        empty row."""
        if self._warm:
            return
        self._warm = True
        q = torch.zeros(
            1, HEADS_PER_RANK, HEAD_DIM, dtype=torch.float8_e4m3fn, device=self.device
        )
        slots = torch.full((1, self.K), -1, dtype=torch.int32, device=self.device)

        def call(q_all, bt, nre, o, lse):
            o.zero_()
            lse.zero_()

        self.push_q(q, 0)
        self.attend(1, slots, 0, call)
        torch.cuda.synchronize()

    # ---------------- dense (draft) layer, decode-shaped rows (graph safe) ----------------
    def ensure_dense(self, width: int) -> None:
        """Eager: the per-row compacted page table scratch ([max_rows, width] int32) that
        the dense filter writes. It only grows, so a CUDA graph that captured it keeps a
        valid pointer; call it with the widest page table before any capture."""
        if getattr(self, "_dbt", None) is None or self._dbt.shape[1] < width:
            self._dbt = torch.zeros(
                self.RM, width, dtype=torch.int32, device=self.device
            )

    def attend_dense(
        self,
        rows: int,
        page_table: torch.Tensor,
        seqlens: torch.Tensor,
        ql: int,
        call,
        layer_slot: int = 0,
    ) -> torch.Tensor:
        """page_table: int32 [bs, W] global page ids (rows = bs * ql); seqlens: int32 [bs]
        key counts including the ql new tokens. The q rows were pushed with
        ``push_q(q, layer_slot)``. ``call(q_all, bt, nre, out, lse)`` runs the dense paged
        decode (one query token per row, with the log-sum-exp) on this rank's local pages.
        Returns the combined o of this rank's heads, bf16 [rows, HQ * D]."""
        lay, peers = self.lay, self.peers[layer_slot]
        width = self._dbt.shape[1]
        assert page_table.shape[1] <= width, (
            "call ensure_dense with the widest page table"
        )
        _draft_filter[(rows,)](
            page_table,
            page_table.stride(0),
            seqlens,
            self._dbt,
            width,
            self.nr,
            self.nre,
            peers,
            ql,
            RANK=self.rank,
            G=self.G,
            LG=self.LG,
            QF_OFF=lay["QF"],
            PB=1024,
            WAIT=True,
            num_warps=8,
        )
        arena = self.arena[layer_slot]
        q_all = (
            arena[lay["Q"] : lay["Q"] + self.RM * self.HQG * HEAD_DIM]
            .view(torch.float8_e4m3fn)
            .view(self.RM, self.HQG, HEAD_DIM)
        )
        call(
            q_all[:rows],
            self._dbt[:rows],
            self.nre[:rows],
            self.o[:rows],
            self.lse[:rows],
        )
        _o_push[(rows,)](
            self.o.view(torch.int32),
            self.lse,
            self.nr,
            peers,
            MY=self.rank,
            G=self.G,
            OW=HEADS_PER_RANK * HEAD_DIM // 2,
            O_OFF=lay["O"],
            LSE_OFF=lay["LSE"],
            OF_OFF=lay["OF"],
            num_warps=8,
        )
        out = torch.empty(
            rows, HEADS_PER_RANK * HEAD_DIM, dtype=torch.bfloat16, device=self.device
        )
        _combine[(rows,)](
            out,
            peers,
            RANK=self.rank,
            G=self.G,
            O_OFF=lay["O"],
            LSE_OFF=lay["LSE"],
            OF_OFF=lay["OF"],
            num_warps=8,
        )
        return out

    def warm_dense(self, width: int = 64) -> None:
        """Eager and collective: compile the dense filter and the exchange kernels (a
        capture cannot) with one empty row."""
        self.ensure_dense(width)
        q = torch.zeros(
            1, HEADS_PER_RANK, HEAD_DIM, dtype=torch.float8_e4m3fn, device=self.device
        )
        page_table = torch.zeros(1, width, dtype=torch.int32, device=self.device)
        seqlens = torch.ones(1, dtype=torch.int32, device=self.device)

        def call(q_all, bt, nre, o, lse):
            o.zero_()
            lse.zero_()

        self.push_q(q, 0)
        self.attend_dense(1, page_table, seqlens, 1, call, 0)
        torch.cuda.synchronize()

    # ---------------- extend (eager, NCCL) ----------------
    def eager_begin(self, q: torch.Tensor) -> dict:
        """q: [N, HQ, D] fp8 of all rows of the layer. One all_gather for the whole layer;
        returns the state of eager_chunk / eager_end. All ranks call it with the same N,
        in the same order."""
        n, G, dev = q.shape[0], self.G, self.device
        gathered = torch.empty(
            G, n, HEADS_PER_RANK, HEAD_DIM, dtype=torch.uint8, device=dev
        )
        dist.all_gather_into_tensor(
            gathered, q.view(torch.uint8).contiguous(), group=self.group
        )
        return {
            "n": n,
            "q_all": gathered.view(torch.float8_e4m3fn)
            .permute(1, 0, 2, 3)
            .reshape(n, self.HQG, HEAD_DIM),
            "o": torch.empty(n, self.HQG, HEAD_DIM, dtype=torch.bfloat16, device=dev),
            "lse": torch.empty(n, self.HQG, dtype=torch.float32, device=dev),
            "nr": torch.empty(n, dtype=torch.int32, device=dev),
        }

    def eager_chunk(
        self, state: dict, start: int, end: int, slots: torch.Tensor, call
    ) -> None:
        """Owner filter and local-K/V attention of rows [start, end) into the layer's
        partial o and lse."""
        n, topk, dev = end - start, self.K, self.device
        bt = torch.empty(n, 2, topk, dtype=torch.int32, device=dev)
        nre = torch.empty(n, dtype=torch.int32, device=dev)
        nr = state["nr"][start:end]
        _own_filter[(n,)](
            slots.contiguous(),
            bt,
            nr,
            nre,
            nr,
            RANK=self.rank,
            G=self.G,
            LG=self.LG,
            QF_OFF=0,
            K=topk,
            KB=triton.next_power_of_2(topk),
            WAIT=False,
            num_warps=8,
        )
        call(
            state["q_all"][start:end],
            bt,
            nre,
            state["o"][start:end],
            state["lse"][start:end],
        )

    def eager_end(self, state: dict) -> torch.Tensor:
        """One o/lse exchange and combine for the whole layer; bf16 [N, HQ * D]."""
        n, G = state["n"], self.G
        lse = torch.where(
            (state["nr"] > 0)[:, None],
            state["lse"],
            torch.full_like(state["lse"], float("-inf")),
        )
        send_o = (
            state["o"]
            .view(n, G, HEADS_PER_RANK, HEAD_DIM)
            .permute(1, 0, 2, 3)
            .contiguous()
        )
        send_lse = lse.view(n, G, HEADS_PER_RANK).permute(1, 0, 2).contiguous()
        recv_o, recv_lse = torch.empty_like(send_o), torch.empty_like(send_lse)
        dist.all_to_all_single(recv_o, send_o, group=self.group)
        dist.all_to_all_single(recv_lse, send_lse, group=self.group)
        out = torch.empty(
            n, HEADS_PER_RANK * HEAD_DIM, dtype=torch.bfloat16, device=self.device
        )
        _combine_eager[(n,)](out, recv_o, recv_lse, n, G=G, num_warps=4)
        return out
