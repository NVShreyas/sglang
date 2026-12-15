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
"""Fused-glue Top-K selection for SDSA decode and target-verify rows.

The generic path per layer gathers ``req_to_token[req_pool_indices]`` (a
``[B, context_len]`` int32 copy, ~64 MB at a 1M-token pool row), launches one scorer
group per row (each verify row re-reads its request's keys) and runs a generic Top-K
whose cost scales with the full score width. This path:

1. builds the per-forward tables once (page table = strided columns of ``req_to_token``,
   group lengths, flat-table offsets) and shares them across layers;
2. scores with ONE group per request (R = 1..8 rows share one key stream): the group
   length is the longest row, per-row lengths mask the extra causal keys in step 3;
3. takes the exact Top-K with FlashInfer's length-aware cluster radix kernel in ragged
   mode, with ``offset = slot * row_width`` so that its output indexes the flat
   ``req_to_token``;
4. maps flat index -> KV slot (-1 padded) with one tiny Triton kernel.

Everything is device-side and graph-capture safe (fixed shapes, no host sync, no
per-call allocation beyond the score matrix the generic path also allocates). The
selected set is exact up to the order of ties at the cutoff. ``applicable`` returns
False when its conditions are not met and the caller falls back to the generic path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Eager calls take the fast path only when every request has at least this many keys
# (graph-captured calls rely on the device-side clamps in ``prep``).
MIN_CTX = 2048
# Rows per cluster Top-K launch; bounds the overflow buffer (96 rows = 1.5 GB at a 1M
# score width). The kernel is bound by cluster-sync latency, so one launch of up to 96
# rows with 4 clusters beats several smaller launches.
TOPK_CHUNK_ROWS = 96
NUM_CLUSTERS = 4
# The grouped scorer and the key layout are specialised for 1..8 rows per request.
MAX_ROWS_PER_REQUEST = 8


@triton.jit
def _map_slots_kernel(flat_ptr, table_ptr, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    f = tl.load(flat_ptr + i, mask=m, other=-1)
    v = tl.load(table_ptr + f, mask=m & (f >= 0), other=-1)
    tl.store(out_ptr + i, v, mask=m)


class SdsaDecodeSelect:
    def __init__(
        self, req_to_token: torch.Tensor, score_width: int, top_k: int, device
    ):
        self.req_to_token = req_to_token
        self.table_flat = req_to_token.view(-1)
        self.row_width = req_to_token.shape[1]
        self.score_width = score_width
        self.top_k = top_k
        self.device = device
        self.num_cached = None
        # int32 flat offsets slot * row_width must not overflow.
        self.ok = req_to_token.numel() < 2**31 and top_k <= 2048
        self._overflow = None
        self._warm = set()

    def _overflow_buf(self):
        if self._overflow is None:
            self._overflow = torch.empty(
                TOPK_CHUNK_ROWS,
                4 * self.score_width,
                dtype=torch.int32,
                device=self.device,
            )
        return self._overflow

    def applicable(
        self, index_q, index_keys, num_rows: int, batch: int, forward_batch=None
    ) -> bool:
        if not self.ok or batch <= 0 or num_rows % batch:
            return False
        if not index_q.is_contiguous() or index_q.shape[0] != num_rows:
            return False
        if torch.cuda.is_current_stream_capturing():
            return True  # no host data in capture; prep() clamps device-side
        self._warm_up(index_q, index_keys, num_rows // batch)
        lens = getattr(forward_batch, "seq_lens_cpu", None)
        # Eager: unknown lengths or any short request -> generic path (host data only).
        if lens is None or lens.numel() == 0 or int(lens.min()) < MIN_CTX:
            return False
        r = num_rows // batch
        return (
            1 <= r <= MAX_ROWS_PER_REQUEST
            and index_q.dtype == torch.bfloat16
            and index_keys.dtype == torch.bfloat16
            and index_q.shape[-1] == 128
        )

    def _warm_up(self, index_q, index_keys, r: int) -> None:
        """Compile the grouped scorer variant (and the Top-K / map kernels) once per group
        size, eagerly: CUDA graph capture cannot compile, and the eager warmup before it
        may take the generic path, which compiles a different scorer variant."""
        if (
            r in self._warm
            or not 1 <= r <= MAX_ROWS_PER_REQUEST
            or index_q.dtype != torch.bfloat16
        ):
            return
        self._warm.add(r)
        dev = index_q.device
        page_table = torch.zeros(
            1, (self.row_width + 63) // 64, dtype=torch.int32, device=dev
        )
        one = torch.ones(1, dtype=torch.int32, device=dev)
        prep = (
            page_table,
            one,
            torch.zeros(1, dtype=torch.int32, device=dev),
            torch.zeros(r, dtype=torch.int32, device=dev),
            torch.ones(r, dtype=torch.int32, device=dev),
        )
        self.select(index_q[:r].contiguous(), index_keys, prep, r)

    def prep(self, req_pool_indices: torch.Tensor, context_lens: torch.Tensor, r: int):
        """Per-forward tables shared by all layers."""
        batch = req_pool_indices.shape[0]
        slots = req_pool_indices.to(torch.int64)
        page_table = (self.req_to_token[:, ::64][slots] // 64).contiguous()
        # Padded / dummy graph rows can carry arbitrary lengths: keep every length in range.
        context_lens = context_lens.clamp(0, self.row_width)
        group_lens = context_lens.view(batch, r).amax(dim=1)
        group_req = torch.arange(batch, dtype=torch.int32, device=self.device)
        offsets = (slots * self.row_width).to(torch.int32).repeat_interleave(r)
        return page_table, group_lens, group_req, offsets, context_lens

    def get_prep(self, forward_batch, rows, r: int):
        """``prep`` once per forward, shared by the layers. The cache must not leak between
        the eager warmup and the graph capture of the same ForwardBatch (the captured graph
        would then read stale tables that are never recomputed on replay), nor across
        in-place updates of the batch tensors."""
        rpi = forward_batch.req_pool_indices
        key = (
            rows.context_lens.shape[0],
            torch.cuda.is_current_stream_capturing(),
            tuple(
                (t.data_ptr(), t._version)
                for t in (
                    rpi,
                    getattr(forward_batch, "seq_lens", None),
                    getattr(forward_batch, "positions", None),
                )
                if t is not None
            ),
        )
        cache = getattr(forward_batch, "_sdsa_dec_prep", None)
        if cache is None or cache[0] != key:
            cache = (key, self.prep(rpi, rows.context_lens, r))
            forward_batch._sdsa_dec_prep = cache
        return cache[1]

    def select(self, index_q, index_keys, prep, r: int) -> torch.Tensor:
        """Exact Top-K KV slots of every row: int32 ``[rows, top_k]``, -1 padded."""
        from flashinfer.sdsa import indexer_scores
        from flashinfer.topk import get_num_cached_for_topk, get_topk_module

        if self.num_cached is None:
            self.num_cached = get_num_cached_for_topk(self.device, self.top_k)
        page_table, group_lens, group_req, offsets, context_lens = prep
        rows = index_q.shape[0]
        k = self.top_k
        scores = torch.empty(
            rows, self.score_width, dtype=torch.float32, device=index_q.device
        )
        indexer_scores(
            index_q,
            index_keys,
            page_table,
            group_lens,
            requests=group_req,
            scores=scores,
        )
        flat = torch.empty(rows, k, dtype=torch.int32, device=index_q.device)
        ov = self._overflow_buf()
        mod = get_topk_module()
        for s in range(0, rows, TOPK_CHUNK_ROWS):
            e = min(rows, s + TOPK_CHUNK_ROWS)
            mod.fast_topk_clusters_exact_ragged_transform(
                scores[s:e],
                flat[s:e],
                context_lens[s:e],
                offsets[s:e],
                None,
                ov[: e - s],
                k,
                self.num_cached,
                NUM_CLUSTERS,
                False,
            )
        out = torch.empty_like(flat)
        n = flat.numel()
        _map_slots_kernel[(triton.cdiv(n, 1024),)](
            flat, self.table_flat, out, n, BLOCK=1024
        )
        return out


# ----------------------------------------------------------------------------------------------
# Sharded decode select.
#
# Index keys are replicated on every attention-TP rank, so the generic path makes each of the N
# ranks read and score ALL keys. Here rank r scores pages [r*Pq, (r+1)*Pq) of every request
# (Pq = ceil(pages / N)), takes its local exact Top-K, pushes {score, global position} of its K
# candidates into the receive buffers of all N ranks (symmetric memory, one release flag per
# (row, sender)), and every rank merges the N*K candidates with the same cluster Top-K kernel.
# The merged set is the exact global Top-K (every global Top-K element is in the Top-K of its
# shard); equal scores at the cutoff are resolved arbitrarily, as in the generic path. Flags
# reset themselves (the consumer CAS 1 -> 0) and buffers are per layer, so graph replays need
# no epoch counter.
# ----------------------------------------------------------------------------------------------

# Most rows (requests x rows per request) one sharded step can carry; sizes the exchange buffers.
SHARDED_MAX_ROWS = 256
# From this many rows on, the local Top-K is ONE launch with one CTA per row instead of
# TOPK_CHUNK_ROWS-row chunks: chunks leave 2-3 launches per layer whose cluster-sync tails
# serialize, while rows x 1 CTA fits one wave of the GPU. Same kernel, same exact sets; costs a
# larger overflow buffer (SHARDED_MAX_ROWS x 4 x shard width int32).
ONE_CHUNK_MIN_ROWS = 96


@triton.jit
def _tid():
    return tl.inline_asm_elementwise(
        "mov.u32 $0, %tid.x;", "=r", [], dtype=tl.uint32, is_pure=True, pack=1
    )


@triton.jit
def _bar():
    tl.inline_asm_elementwise(
        "bar.sync 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _send_rel(addrs):
    tl.inline_asm_elementwise(
        """
    { .reg .u32 %t<1>; .reg .pred %p<1>;
      s_l: atom.global.release.sys.cas.b32 %t0, [$1], 0, 1;
      setp.eq.u32 %p0, %t0, 0; @!%p0 bra s_l; }""",
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_acq(addrs):
    tl.inline_asm_elementwise(
        """
    { .reg .u32 %t<1>; .reg .pred %p<1>;
      w_l: atom.global.sys.acquire.cas.b32 %t0, [$1], 1, 0;
      setp.eq.u32 %p0, %t0, 1; @!%p0 bra w_l; }""",
        "=r, l",
        [addrs],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _pack_push_kernel(
    flat,
    scores,
    start,
    peers,
    ld_s,
    rpr,
    wp,
    RANK: tl.constexpr,
    NR: tl.constexpr,
    K: tl.constexpr,
    NCC: tl.constexpr,
    S_OFF: tl.constexpr,
    P_OFF: tl.constexpr,
    F_OFF: tl.constexpr,
    BLOCK: tl.constexpr,
    STORE: tl.constexpr,
):
    """One CTA per row: gather the local Top-K scores, convert the local positions to global
    ones (``start`` = first global key of this rank's shard of the row), write both into slot
    RANK of every peer's receive buffer, then release the (row, RANK) flag on every peer.
    With sharded key storage (STORE) ``start`` is instead the global slot base of each page
    this rank owns (``wp`` per request, ``rpr`` rows per request) and the payload is the KV slot."""
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    m = j < K
    idx = tl.load(flat + row * K + j, mask=m, other=-1)
    ok = m & (idx >= 0)
    sc = tl.load(scores + row.to(tl.int64) * ld_s + idx, mask=ok, other=float("-inf"))
    if STORE:
        sb = tl.load(start + (row // rpr) * wp + (idx >> 6), mask=ok, other=-1)
        gp = tl.where(ok & (sb >= 0), sb + (idx & 63), -1)
    else:
        gp = tl.where(ok, tl.load(start + row) + idx, -1)
    sci = sc.to(tl.int32, bitcast=True)
    for r in tl.static_range(NR):
        pb = tl.load(peers + r).to(tl.pointer_type(tl.int32))
        tl.store(pb + S_OFF + row * NCC + RANK * K + j, sci, mask=m)
        tl.store(pb + P_OFF + row * NCC + RANK * K + j, gp, mask=m)
    _bar()
    t = tl.arange(0, NR)
    if _tid() < NR:
        pbs = tl.load(peers + t).to(tl.pointer_type(tl.int32))
        _send_rel(pbs + F_OFF + row * NR + RANK)


@triton.jit
def _wait_all_kernel(peers, RANK: tl.constexpr, NR: tl.constexpr, F_OFF: tl.constexpr):
    row = tl.program_id(0)
    t = tl.arange(0, NR)
    pb = tl.load(peers + RANK).to(tl.pointer_type(tl.int32))
    if _tid() < NR:
        _wait_acq(pb + F_OFF + row * NR + t)
    _bar()


@triton.jit
def _final_map_kernel(
    midx,
    cp,
    table,
    off,
    out,
    K: tl.constexpr,
    NC: tl.constexpr,
    BLOCK: tl.constexpr,
    STORE: tl.constexpr,
):
    """One CTA per row. Maps merged candidate -> KV slot and COMPACTS the valid slots to the
    front (-1 padded): rows with fewer than K keys must list their keys first, the attention
    kernel reads ``seq_len`` entries."""
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    m = j < K
    ci = tl.load(midx + row * K + j, mask=m, other=-1)
    ok = m & (ci >= 0)
    p = tl.load(cp + row * NC + ci, mask=ok, other=-1)
    ok = ok & (p >= 0)
    if STORE:
        v = p  # the candidate already carries its KV slot
    else:
        v = tl.load(table + tl.load(off + row) + p, mask=ok, other=-1)
    tl.store(out + row * K + j, tl.full([BLOCK], -1, tl.int32), mask=m)
    _bar()
    pos = tl.cumsum(ok.to(tl.int32), axis=0) - 1
    tl.store(out + row * K + pos, v, mask=ok)


@triton.jit
def _prep_shard_store_kernel(
    pt,
    group_lens,
    ctx_lens,
    pt_loc,
    slotbase,
    glen,
    rl,
    wf,
    wp,
    RANK: tl.constexpr,
    WS: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per request: compact the pages this rank owns, and the local key counts
    of the group and of each of its R rows (same integers as
    ``ShardedIndexer.prep_shard_store``'s torch path)."""
    b = tl.program_id(0)
    gl = tl.load(group_lens + b)
    npg = (gl + 63) // 64
    # limits (in pages) up to which owned pages are counted for the group length and each row
    fpg = gl // 64
    lim0 = tl.minimum(fpg, npg)
    carry = tl.sum(tl.zeros((1,), dtype=tl.int32), 0)
    cnt_g = tl.sum(tl.zeros((1,), dtype=tl.int32), 0)
    cnt_r = tl.zeros((R,), dtype=tl.int32)
    rr = tl.arange(0, R)
    cl = tl.load(ctx_lens + b * R + rr)
    lim_r = tl.minimum(cl // 64, npg)
    for j0 in range(0, wf, BLOCK):
        j = j0 + tl.arange(0, BLOCK)
        jm = j < wf
        pg = tl.load(pt + b * wf + j, mask=jm, other=0)
        own = jm & (j < npg) & ((pg % WS) == RANK)
        o = own.to(tl.int32)
        cs = tl.cumsum(o, 0) + carry
        dest = cs - 1
        keep = own & (dest < wp)
        tl.store(pt_loc + b * wp + dest, pg // WS, mask=keep)
        tl.store(slotbase + b * wp + dest, pg * 64, mask=keep)
        cnt_g += tl.sum(o * (j < lim0).to(tl.int32), 0)
        cnt_r += tl.sum(o[None, :] * (j[None, :] < lim_r[:, None]).to(tl.int32), 1)
        carry = carry + tl.sum(o, 0)
    # zero the unfilled tail [total, wp)
    for c0 in range(0, wp, BLOCK):
        c = c0 + tl.arange(0, BLOCK)
        z = (c < wp) & (c >= carry)
        tl.store(pt_loc + b * wp + c, tl.zeros((BLOCK,), dtype=tl.int32), mask=z)
        tl.store(slotbase + b * wp + c, tl.zeros((BLOCK,), dtype=tl.int32), mask=z)
    cap = wp * 64
    remg = gl % 64
    pgg = tl.load(pt + b * wf + tl.minimum(fpg, wf - 1))
    partg = tl.where((remg > 0) & ((pgg % WS) == RANK), remg, 0)
    tl.store(glen + b, tl.minimum(cnt_g * 64 + partg, cap))
    remr = cl % 64
    fpr = tl.minimum(cl // 64, wf - 1)
    pgr = tl.load(pt + b * wf + fpr)
    partr = tl.where((remr > 0) & ((pgr % WS) == RANK), remr, 0)
    tl.store(rl + b * R + rr, tl.minimum(cnt_r * 64 + partr, cap))


class ShardedIndexer:
    """Rank-sharded replacement of ``SdsaDecodeSelect.select`` for decode / verify rows.

    ``world`` must be a power of two (the flag-release kernel indexes peers with
    ``tl.arange(0, world)``)."""

    def __init__(
        self,
        sel: SdsaDecodeSelect,
        group,
        rank: int,
        world: int,
        num_layers: int,
        device,
        store: bool = False,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        self.sel, self.rank, self.ws, self.device = sel, rank, world, device
        self.k = sel.top_k
        self.nc = world * self.k
        self.rm = SHARDED_MAX_ROWS
        # store: the keys are stored sharded by KV slot page (page % world owns it), so a rank
        # scores the pages it owns instead of a contiguous slice of every request.
        self.store = store
        pages = sel.score_width // 64
        if store:
            # Slot-page ownership is not exactly balanced: 25% headroom (20+ sigma at 1M context).
            self.wsh = (int(-(-pages // world) * 1.25) + 8) * 64
        else:
            self.wsh = ((pages + world - 1) // world) * 64
        self.s_off, self.p_off, self.f_off = 0, self.rm * self.nc, 2 * self.rm * self.nc
        self.bufs = []
        for _ in range(num_layers):
            b = symm_mem.empty(
                2 * self.rm * self.nc + self.rm * world,
                dtype=torch.int32,
                device=device,
            )
            b.zero_()
            hdl = symm_mem.rendezvous(b, group=group)
            peers = torch.tensor(
                list(hdl.buffer_ptrs), dtype=torch.int64, device=device
            )
            self.bufs.append((b, hdl, peers))
        self.ov_loc = None
        self.ov_mrg = None
        self._warm = set()

    def prep_shard(self, prep, r: int):
        """Per-forward shard tables (device ops only; captured with the graph):
        this rank's page-table slice, its group / row lengths and the global position of its
        first key."""
        page_table, group_lens, _, _, context_lens = prep
        ws, dev = self.ws, self.device
        rows = context_lens.shape[0]
        rows_b = torch.arange(rows, device=dev) // r
        npg = (group_lens + 63) // 64
        pq = (npg + ws - 1) // ws
        start_pg = (self.rank * pq).clamp(max=npg)
        wp = (self.wsh + 63) // 64
        ar = torch.arange(wp, device=dev, dtype=torch.int32)
        idx = (
            (start_pg[:, None] + ar[None, :]).clamp(max=page_table.shape[1] - 1).long()
        )
        pt = page_table.gather(1, idx).contiguous()
        cap = pq * 64
        start_tok = start_pg * 64
        glen = torch.minimum((group_lens - start_tok).clamp(min=0), cap).int()
        rl = torch.minimum(
            (context_lens - start_tok[rows_b]).clamp(min=0), cap[rows_b]
        ).int()
        return pt, glen, rl, start_tok[rows_b].int()

    def prep_shard_store(self, prep, r: int):
        """Per-forward tables when the keys are stored sharded by KV slot page (owner =
        page % world): the owned pages of every request compacted to the front, their local
        page ids and global slot bases, and the local (prefix) key counts of the group and of
        every row. Device ops only (captured with the graph)."""
        page_table, group_lens, _, _, context_lens = prep
        ws, dev, rank = self.ws, self.device, self.rank
        bsz, wf = page_table.shape
        rows = context_lens.shape[0]
        wp = self.wsh // 64
        if (
            rows == bsz * r
            and (r & (r - 1)) == 0
            and page_table.dtype == torch.int32
            and page_table.is_contiguous()
            and group_lens.dtype == torch.int32
            and context_lens.dtype == torch.int32
        ):
            pt_loc = torch.empty(bsz, wp, dtype=torch.int32, device=dev)
            slotbase = torch.empty(bsz, wp, dtype=torch.int32, device=dev)
            glen = torch.empty(bsz, dtype=torch.int32, device=dev)
            rl = torch.empty(rows, dtype=torch.int32, device=dev)
            _prep_shard_store_kernel[(bsz,)](
                page_table,
                group_lens.contiguous(),
                context_lens.contiguous(),
                pt_loc,
                slotbase,
                glen,
                rl,
                wf,
                wp,
                RANK=rank,
                WS=ws,
                R=r,
                BLOCK=1024,
                num_warps=8,
            )
            return pt_loc, glen, rl, slotbase
        rows_b = torch.arange(rows, device=dev) // r
        npg = (group_lens + 63) // 64
        j = torch.arange(wf, device=dev)
        own = (j[None, :] < npg[:, None]) & ((page_table % ws) == rank)
        cs = own.cumsum(1, dtype=torch.int32)
        dest = torch.where(own, cs - 1, wp).long().clamp(max=wp)
        ptg = torch.zeros(bsz, wp + 1, dtype=page_table.dtype, device=dev)
        ptg.scatter_(1, dest, page_table)
        ptg = ptg[:, :wp].contiguous()
        pt_loc = (ptg // ws).contiguous()

        def own_len(L, b):
            L = L.long()
            fp = L // 64
            rem = L % 64
            cnt = torch.where(
                fp > 0,
                cs[b, (fp - 1).clamp(0, wf - 1)],
                torch.zeros_like(fp, dtype=torch.int32),
            )
            part = torch.where(
                (rem > 0) & ((page_table[b, fp.clamp(max=wf - 1)] % ws) == rank),
                rem,
                torch.zeros_like(rem),
            )
            return (cnt.long() * 64 + part).clamp(max=wp * 64).int()

        glen = own_len(group_lens, torch.arange(bsz, device=dev))
        rl = own_len(context_lens, rows_b)
        slotbase = (ptg.int() * 64).contiguous()
        return pt_loc, glen, rl, slotbase

    def shard_tables(self, prep, r: int):
        return (
            self.prep_shard_store(prep, r) if self.store else self.prep_shard(prep, r)
        )

    def get_prep_shard(self, forward_batch, prep, r: int):
        c = getattr(forward_batch, "_sdsa_dec_shprep", None)
        if c is None or c[0] is not prep:
            c = (prep, self.shard_tables(prep, r))
            forward_batch._sdsa_dec_shprep = c
        return c[1]

    def _bufs(self):
        if self.ov_loc is None:
            ch = max(TOPK_CHUNK_ROWS, self.rm)
            self.ov_loc = torch.empty(
                ch, 4 * self.wsh, dtype=torch.int32, device=self.device
            )
            self.ov_mrg = torch.empty(
                TOPK_CHUNK_ROWS, 4 * self.nc, dtype=torch.int32, device=self.device
            )
            self.zero_off = torch.zeros(self.rm, dtype=torch.int32, device=self.device)
            self.mlens = torch.full(
                (self.rm,), self.nc, dtype=torch.int32, device=self.device
            )

    def applicable(self, rows: int) -> bool:
        return rows <= self.rm

    def select(
        self, index_q, index_keys, prep, prep_s, r: int, slot: int
    ) -> torch.Tensor:
        """Exact Top-K KV slots of every row (int32 ``[rows, top_k]``, -1 padded), identical
        on every rank. ``slot`` is the layer's index into the exchange buffers."""
        from flashinfer.sdsa import indexer_scores
        from flashinfer.topk import get_topk_module

        sel = self.sel
        if sel.num_cached is None:
            from flashinfer.topk import get_num_cached_for_topk

            sel.num_cached = get_num_cached_for_topk(sel.device, sel.top_k)
        _, _, group_req, offsets, _ = prep
        pt, glen, rowlen, start_row = prep_s
        rows, k, nc, dev = index_q.shape[0], self.k, self.nc, index_q.device
        self._bufs()
        scores = torch.empty(rows, self.wsh, dtype=torch.float32, device=dev)
        indexer_scores(index_q, index_keys, pt, glen, requests=group_req, scores=scores)
        mod = get_topk_module()
        flat = torch.empty(rows, k, dtype=torch.int32, device=dev)
        chunk, ncl = (
            (rows, 1) if rows >= ONE_CHUNK_MIN_ROWS else (TOPK_CHUNK_ROWS, NUM_CLUSTERS)
        )
        for s in range(0, rows, chunk):
            e = min(rows, s + chunk)
            mod.fast_topk_clusters_exact_ragged_transform(
                scores[s:e],
                flat[s:e],
                rowlen[s:e],
                self.zero_off[s:e],
                None,
                self.ov_loc[: e - s],
                k,
                sel.num_cached,
                ncl,
                False,
            )
        b, _, peers = self.bufs[slot]
        out = torch.empty(rows, k, dtype=torch.int32, device=dev)
        _pack_push_kernel[(rows,)](
            flat,
            scores,
            start_row,
            peers,
            self.wsh,
            r,
            self.wsh // 64,
            RANK=self.rank,
            NR=self.ws,
            K=k,
            NCC=nc,
            S_OFF=self.s_off,
            P_OFF=self.p_off,
            F_OFF=self.f_off,
            BLOCK=triton.next_power_of_2(k),
            num_warps=8,
            STORE=self.store,
        )
        _wait_all_kernel[(rows,)](
            peers, RANK=self.rank, NR=self.ws, F_OFF=self.f_off, num_warps=1
        )
        cs = b[self.s_off : self.s_off + rows * nc].view(torch.float32).view(rows, nc)
        cp = b[self.p_off : self.p_off + rows * nc].view(rows, nc)
        midx = torch.empty(rows, k, dtype=torch.int32, device=dev)
        for s in range(0, rows, TOPK_CHUNK_ROWS):
            e = min(rows, s + TOPK_CHUNK_ROWS)
            mod.fast_topk_clusters_exact_ragged_transform(
                cs[s:e],
                midx[s:e],
                self.mlens[s:e],
                self.zero_off[s:e],
                None,
                self.ov_mrg[: e - s],
                k,
                sel.num_cached,
                NUM_CLUSTERS,
                False,
            )
        _final_map_kernel[(rows,)](
            midx,
            cp,
            sel.table_flat,
            offsets,
            out,
            K=k,
            NC=nc,
            BLOCK=triton.next_power_of_2(k),
            num_warps=8,
            STORE=self.store,
        )
        return out

    def warm(self, index_q, index_keys, r: int) -> None:
        """Eager compile of the sharded kernels once per group size (collective: all ranks
        call it, before any graph capture)."""
        if r in self._warm or not 1 <= r <= MAX_ROWS_PER_REQUEST:
            return
        self._warm.add(r)
        sel, dev = self.sel, index_q.device
        page_table = torch.zeros(
            1, (sel.row_width + 63) // 64, dtype=torch.int32, device=dev
        )
        prep = (
            page_table,
            torch.full((1,), 2048, dtype=torch.int32, device=dev),
            torch.zeros(1, dtype=torch.int32, device=dev),
            torch.zeros(r, dtype=torch.int32, device=dev),
            torch.full((r,), 2048, dtype=torch.int32, device=dev),
        )
        self.select(
            index_q[:r].contiguous(),
            index_keys,
            prep,
            self.shard_tables(prep, r),
            r,
            0,
        )
