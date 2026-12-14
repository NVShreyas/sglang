# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Fused sparse-prefill Top-K selection for SDSA (``SGLANG_NEMOTRON_SHORTCUT_SDSA_PREFILL_SELECT``).

The default extend path scores every query row against every key
(``indexer_scores``, an FP32 ``[rows, width]`` matrix in HBM) and then runs a generic
Top-K over it. This path instead uses FlashInfer's tiled select, which scores a
128-row query tile against each key tile once, keeps only keys above a per-row
threshold, and finishes with an exact Top-K over the few candidates:

1. ``gather_key_sample``: a fixed-density random sample of each request's keys.
2. a plain GEMM of the queries against the sample, ``torch.topk`` -> per-row threshold
   (``thresholds_from_sample``). The threshold only decides how often the select's
   repair pass runs: the selected set is exact for any threshold.
3. ``indexer_threshold_select`` (+ repair) and ``top_k_from_candidates``: the exact
   Top-K keys of each row (ties at the cutoff in any order).
4. keys -> KV slots through ``req_to_token`` (-1 padded, as top_k_page_table_transform).

Everything is device-side and takes no host sync; the host builds the tile layout once
per forward in ``plan`` (the SDSA layers share it).

Steps 2 and 4 around the FlashInfer calls are small integer / copy / -inf-store
operations. They are written as three Triton kernels (``mask_tail``, ``top_prep``,
``keys_to_slots``) in place of about 14 tiny torch launches per layer; each is
bit-identical to the torch expression in its docstring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

TILE = 128
PAGE = 64
SAMPLES_PER_PAGE = 2  # sample density: keys per 64-key page
SIGMAS = 5.5
CAP_FACTOR = 3.0


@triton.jit
def _mask_tail_k(ss, valid, stride, cap, P, RB: tl.constexpr, CB: tl.constexpr):
    # RB rows per program; writes -inf only into [valid, cap) of each row (valid grows ~2 per 64 rows, so the tail is a few hundred columns).
    rows = tl.program_id(0) * RB + tl.arange(0, RB)
    rm = rows < P
    v = tl.load(valid + rows, mask=rm, other=2147483647)
    start = (tl.min(v, axis=0) // CB) * CB
    for c0 in range(start, cap, CB):
        cols = c0 + tl.arange(0, CB)
        m = rm[:, None] & (cols[None, :] >= v[:, None]) & (cols[None, :] < cap)
        tl.store(ss + rows[:, None].to(tl.int64) * stride + cols[None, :], float("-inf"), mask=m)


def mask_tail(sample_scores: torch.Tensor, sample_valid: torch.Tensor) -> None:
    """sample_scores.masked_fill_(arange(cap)[None, :] >= sample_valid[:, None], -inf)"""
    P, cap = sample_scores.shape
    _mask_tail_k[(triton.cdiv(P, 8),)](sample_scores, sample_valid, sample_scores.stride(0), cap, P, RB=8, CB=64)


@triton.jit
def _top_prep_k(top, rank, out, R, tstride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    base = top + row.to(tl.int64) * tstride
    first = tl.load(base)
    v = tl.load(base + cols, mask=cols < R, other=0)
    r = tl.load(rank + row)
    o = tl.where(cols < r, v, first)
    tl.store(out + row.to(tl.int64) * R + cols, o.to(tl.int32), mask=cols < R)


def top_prep(top: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    """torch.where(arange(R)[None, :] < rank[:, None], top, top[:, :1]).int()"""
    P, R = top.shape
    out = torch.empty(P, R, dtype=torch.int32, device=top.device)
    _top_prep_k[(P,)](top, rank, out, R, top.stride(0), BLOCK=triton.next_power_of_2(R))
    return out


@triton.jit
def _keys_slots_k(keys, dst, rreq, tt, out, K, tt_stride, HAS_DST: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    src = tl.load(dst + row).to(tl.int64) if HAS_DST else row.to(tl.int64)
    req = tl.load(rreq + src).to(tl.int64)
    m = cols < K
    k = tl.load(keys + src * K + cols, mask=m, other=-1)
    slot = tl.load(tt + req * tt_stride + tl.maximum(k, 0).to(tl.int64), mask=m & (k >= 0), other=-1)
    tl.store(out + row.to(tl.int64) * K + cols, tl.where(k >= 0, slot, -1), mask=m)


def keys_to_slots(keys: torch.Tensor, dst, row_requests: torch.Tensor, token_table: torch.Tensor, rows: int) -> torch.Tensor:
    """keys int32 [P, K] (contiguous); dst int64 [rows] or None (identity); returns token_table.dtype [rows, K].

    keys = keys[dst]; req = row_requests[dst]
    slots = token_table[req, keys.clamp(min=0)]; torch.where(keys >= 0, slots, -1)
    """
    K = keys.shape[1]
    out = torch.empty(rows, K, dtype=token_table.dtype, device=keys.device)
    BLOCK = min(1024, triton.next_power_of_2(K))
    _keys_slots_k[(rows, triton.cdiv(K, BLOCK))](
        keys, dst if dst is not None else keys, row_requests, token_table, out, K, token_table.stride(0), HAS_DST=dst is not None, BLOCK=BLOCK
    )
    return out


@dataclass
class SelectPlan:
    tiles: int
    rows: int  # real rows
    padded: int  # 128 * tiles
    identity: bool  # padded == rows (no gather/scatter)
    src: Optional[torch.Tensor]  # [padded] int64 padded row -> real row
    dst: Optional[torch.Tensor]  # [rows] int64 real row -> padded row
    tile_requests: torch.Tensor  # [tiles] int32
    row_requests: torch.Tensor  # [padded] int32 (request of each padded row)
    row_ends: torch.Tensor  # [padded] int32 (0 for padding)
    sample_capacity: int
    sample_ends: torch.Tensor  # [requests] int32
    sample_valid: torch.Tensor  # [padded] int32 valid samples per row
    rank: torch.Tensor  # [padded] int64 per-row sample rank
    rank_max: int
    max_context: int
    tile_requests_cpu: Optional[list] = None
    token_table: Optional[torch.Tensor] = None  # filled on first select of the forward
    page_table: Optional[torch.Tensor] = None


class SdsaPrefillSelect:
    def __init__(self, top_k: int, device, capacity_factor: float = CAP_FACTOR):
        self.top_k = top_k
        self.device = device
        self.cand_cap = max(top_k - 1, int(capacity_factor * top_k))
        g = torch.Generator(device="cpu").manual_seed(1234)
        # One random offset per sample slot, fixed for the process.
        self._offsets = torch.randint(PAGE, (1 << 16,), dtype=torch.uint8, generator=g)
        self._offsets = self._offsets.to(device)
        self._buf: dict[str, torch.Tensor] = {}

    def _get(self, name, shape, dtype, zero=False):
        n = math.prod(shape)
        b = self._buf.get(name)
        if b is None or b.numel() < n or b.dtype != dtype:
            b = (torch.zeros if zero else torch.empty)(n, dtype=dtype, device=self.device)
            self._buf[name] = b
        return b[:n].view(shape)

    # ------------------------------------------------------------------
    def plan(
        self, extend_lens: Sequence[int], prefix_lens: Sequence[int]
    ) -> SelectPlan:
        """Host-side layout for one forward: requests' extend rows are contiguous
        and in request order; row j of request i sees prefix_i + j + 1 keys."""
        top_k = self.top_k
        tiles_per, ends, req_rows, src, dst = [], [], [], [], []
        row0, pad0 = 0, 0
        for i, (n, pre) in enumerate(zip(extend_lens, prefix_lens)):
            t = -(-n // TILE) if n > 0 else 0
            tiles_per.append(t)
            e = torch.zeros(t * TILE, dtype=torch.int32)
            e[:n] = torch.arange(pre + 1, pre + n + 1, dtype=torch.int32)
            ends.append(e)
            req_rows.append(torch.full((t * TILE,), i, dtype=torch.int32))
            s = torch.zeros(t * TILE, dtype=torch.int64)
            s[:n] = torch.arange(row0, row0 + n)
            src.append(s)
            dst.append(torch.arange(pad0, pad0 + n))
            row0 += n
            pad0 += t * TILE
        tiles = sum(tiles_per)
        ends = torch.cat(ends)
        padded = tiles * TILE
        identity = padded == row0
        totals = [p + n for p, n in zip(prefix_lens, extend_lens)]
        max_total = max(totals)
        capacity = TILE * -(-(-(-max_total // PAGE) * SAMPLES_PER_PAGE) // TILE)
        capacity = max(capacity, TILE)
        sample_ends = torch.tensor(
            [min(capacity, (t // PAGE) * SAMPLES_PER_PAGE) for t in totals],
            dtype=torch.int32,
        )
        valid = (ends // PAGE) * SAMPLES_PER_PAGE
        valid = torch.minimum(valid, torch.full_like(valid, capacity))
        ctx = ends.clamp(min=1).double()
        mean = top_k * valid.double() / ctx
        rank = torch.ceil(mean + SIGMAS * mean.sqrt() + 2).long()
        rank = torch.where(ends > top_k, rank, torch.ones_like(rank))
        rank = rank.clamp(max=capacity)
        rank_max = int(rank.max())
        dev = self.device
        mv = lambda x: x.to(dev, non_blocking=True)
        return SelectPlan(
            tiles=tiles,
            rows=row0,
            padded=padded,
            identity=identity,
            src=None if identity else mv(torch.cat(src)),
            dst=None if identity else mv(torch.cat(dst)),
            tile_requests=mv(
                torch.repeat_interleave(
                    torch.arange(len(tiles_per), dtype=torch.int32),
                    torch.tensor(tiles_per),
                )
            ),
            row_requests=mv(torch.cat(req_rows)),
            row_ends=mv(ends),
            sample_capacity=capacity,
            sample_ends=mv(sample_ends),
            sample_valid=mv(valid.int()),
            rank=mv(rank),
            rank_max=rank_max,
            max_context=max_total,
            tile_requests_cpu=torch.repeat_interleave(
                torch.arange(len(tiles_per)), torch.tensor(tiles_per)
            ).tolist(),
        )

    @staticmethod
    def _multi_mm(plan, q, sample_keys, out):
        # One GEMM per request over its tiles (tiles of a request are contiguous).
        tr = plan.tile_requests_cpu
        start = 0
        for r in range(sample_keys.shape[0]):
            cnt = tr.count(r)
            lo, hi = start * TILE, (start + cnt) * TILE
            if cnt:
                torch.mm(q[lo:hi], sample_keys[r].T, out_dtype=torch.float32, out=out[lo:hi])
            start += cnt

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def select(
        self,
        plan: SelectPlan,
        index_q: torch.Tensor,  # [rows, 128] bf16
        index_keys: torch.Tensor,  # [pages, 64, 128] bf16
        req_to_token: torch.Tensor,  # [pool rows, tokens] int32 (KV slots)
        req_pool_indices: torch.Tensor,  # [requests] pool row of each request
    ) -> torch.Tensor:
        from flashinfer.sdsa import (
            gather_key_sample,
            indexer_threshold_select,
            thresholds_from_sample,
            top_k_from_candidates,
        )

        if plan.token_table is None:
            # Once per forward: the layers share the requests' slot and page tables.
            plan.token_table = req_to_token[req_pool_indices]
            plan.page_table = plan.token_table[:, ::PAGE] // PAGE
        token_table, page_table = plan.token_table, plan.page_table
        top_k, P = self.top_k, plan.padded
        nreq = plan.sample_ends.shape[0]
        cap = plan.sample_capacity
        q = index_q if plan.identity else index_q[plan.src]
        q = q.contiguous()
        # 1. sample
        sample_keys = self._get("sk", (nreq, cap, 128), torch.bfloat16)
        gather_key_sample(
            index_keys,
            page_table,
            self._offsets,
            plan.sample_ends,
            sample_keys=sample_keys,
            samples_per_run=SAMPLES_PER_PAGE,
            pages_per_run=1,
        )
        # 2. thresholds
        # Thresholds are only a hint (any value stays exact), so a plain GEMM scores the
        # sample; samples beyond a row's causal range are masked.
        sample_scores = self._get("ss", (P, cap), torch.float32)
        if nreq == 1:
            torch.mm(
                q,
                sample_keys.view(-1, 128).T,
                out_dtype=torch.float32,
                out=sample_scores,
            )
        else:
            self._multi_mm(plan, q, sample_keys, sample_scores)
        mask_tail(sample_scores, plan.sample_valid)
        top = torch.topk(sample_scores, plan.rank_max, dim=1, sorted=True).indices
        top = top_prep(top, plan.rank)
        thresholds = self._get("th", (P,), torch.float32)
        counters = self._get("ct", (P, 2), torch.int32)
        thresholds_from_sample(sample_scores, top, thresholds=thresholds, counters=counters)
        # 3. select + repair + exact top-k
        candidates = self._get("cand", (P, top_k + self.cand_cap, 2), torch.int32)
        arrivals = self._get("arr", (plan.tiles,), torch.int32, zero=True)
        ranges = self._get("rng", (2, P), torch.int32)
        indexer_threshold_select(
            q,
            index_keys,
            plan.row_ends,
            plan.tile_requests,
            page_table,
            thresholds=thresholds,
            counters=counters,
            candidates=candidates,
            max_context=plan.max_context,
            top_k=top_k,
            arrivals=arrivals,
            ranges=ranges,
        )
        keys = self._get("keys", (P, top_k), torch.int32)
        top_k_from_candidates(candidates, ranges, top_keys=keys)
        # 4. keys -> slots
        return keys_to_slots(
            keys,
            None if plan.identity else plan.dst,
            plan.row_requests,
            token_table,
            plan.rows,
        )
