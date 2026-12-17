# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Fused sparse-prefill Top-K selection for SDSA (opt-in: SGLANG_SDSA_PREFILL_SELECT=1).

The default extend path scores every query row against every key
(``indexer_scores``, an FP32 ``[rows, width]`` matrix in HBM) and then runs a generic
Top-K over it. This path instead uses FlashInfer's tiled select, which scores a
128-row query tile against each key tile once, keeps only keys above a per-row
threshold, and finishes with an exact Top-K over the few candidates:

1. ``gather_key_sample``: a fixed-density random sample of each request's keys.
2. ``indexer_scores`` on the sample, ``torch.topk`` -> per-row threshold
   (``thresholds_from_sample``). The threshold only decides how often the select's
   repair pass runs: the selected set is exact for any threshold.
3. ``indexer_threshold_select`` (+ repair) and ``top_k_from_candidates``: the exact
   Top-K keys of each row (ties at the cutoff in any order).
4. keys -> KV slots through ``req_to_token`` (-1 padded, as top_k_page_table_transform).

Everything is device-side and takes no host sync; the host builds the tile layout once
per forward in ``plan`` (the 12 SDSA layers share it).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from sglang.srt.layers.attention import ns_ext_glue as _EG

TILE = 128
PAGE = 64
SAMPLES_PER_PAGE = int(os.environ.get("SGLANG_SDSA_PS_SPP", "2"))  # sample density: SPP keys per 64
SIGMAS = float(os.environ.get("SGLANG_SDSA_PS_SIGMAS", "5.5"))
CAP_FACTOR = float(os.environ.get("SGLANG_SDSA_PS_CAP", "3.0"))
# SGLANG_OPT_NEMOTRON_SHORTCUT_EXT_COLL (default off): the per-row sample top-k that sets the threshold uses flashinfer.top_k (radix, sorted) instead of
# torch.topk (mbtopk: 4 digit passes + gather). Same sorted values => same thresholds => same exact selection (ties at the cutoff in any order).
#   1 = on, ctl = on/off from the file /tmp/ns_ext_coll (same-server A/B; no collective is involved, ranks may differ for a call).
_EXT_MODE = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_EXT_COLL", "0")
EXT_COLL = _EXT_MODE == "1"
GRAPH_SAFE = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_EXT_COLL_GRAPH_SAFE", "0") == "1"  # the extend select is eager (the staged-key path refuses capture); graph-safe top_k is 2x slower
_ctl = {"t": 0.0, "v": False}


def _ext_coll_on() -> bool:
    if _EXT_MODE != "ctl":
        return EXT_COLL
    import time

    now = time.monotonic()
    if now - _ctl["t"] > 0.05:
        _ctl["t"] = now
        try:
            with open("/tmp/ns_ext_coll") as f:
                _ctl["v"] = f.read().strip() == "1"
        except OSError:
            _ctl["v"] = False
    return _ctl["v"]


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
            tile_requests_cpu=torch.repeat_interleave(torch.arange(len(tiles_per)), torch.tensor(tiles_per)).tolist(),
        )

    def _cols(self, cap):
        c = self._buf.get("cols")
        if c is None or c.numel() < cap:
            c = torch.arange(max(cap, 1 << 15), dtype=torch.int32, device=self.device)
            self._buf["cols"] = c
        return c[:cap]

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
        page_table: torch.Tensor,  # [requests, blocks] int32 (index-key pages)
        token_table: torch.Tensor,  # [requests, tokens] int32 (KV slots)
    ) -> torch.Tensor:
        from flashinfer.sdsa import (
            gather_key_sample,
            indexer_scores,
            indexer_threshold_select,
            thresholds_from_sample,
            top_k_from_candidates,
        )

        top_k, P = self.top_k, plan.padded
        dev = index_q.device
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
        torch.mm(q, sample_keys.view(-1, 128).T, out_dtype=torch.float32, out=sample_scores) if nreq == 1 else self._multi_mm(plan, q, sample_keys, sample_scores)
        if _EG.on():
            _EG.mask_tail(sample_scores, plan.sample_valid)
        else:
            sample_scores.masked_fill_(self._cols(cap)[None, :] >= plan.sample_valid[:, None], float("-inf"))
        if _ext_coll_on():
            import flashinfer

            top = flashinfer.top_k(sample_scores, plan.rank_max, sorted=True, dsa_graph_safe=GRAPH_SAFE)[1]
        else:
            top = torch.topk(sample_scores, plan.rank_max, dim=1, sorted=True).indices
        if _EG.on():
            top = _EG.top_prep(top, plan.rank)
        else:
            ar = torch.arange(plan.rank_max, device=dev)
            top = torch.where(ar[None, :] < plan.rank[:, None], top, top[:, :1]).int()
        if getattr(self, 'debug', None) is not None:
            self.debug['top_sc'] = sample_scores.gather(1, top.long()).clone()
        thresholds = self._get("th", (P,), torch.float32)
        counters = self._get("ct", (P, 2), torch.int32)
        thresholds_from_sample(sample_scores, top, thresholds=thresholds, counters=counters)
        # 3. select + repair + exact top-k
        candidates = self._get("cand", (P, top_k + self.cand_cap, 2), torch.int32)
        arrivals = self._get("arr", (plan.tiles,), torch.int32, zero=True)
        ranges = self._get("rng", (2, P), torch.int32)
        if getattr(self, 'debug', None) is not None:
            self.debug['th0'] = thresholds.clone()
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
        if getattr(self, 'debug', None) is not None:
            self.debug.update(th1=thresholds.clone(), counters=counters.clone(), ranges=ranges.clone())
        keys = self._get("keys", (P, top_k), torch.int32)
        top_k_from_candidates(candidates, ranges, top_keys=keys)
        # 4. keys -> slots
        if _EG.on():
            return _EG.keys_to_slots(keys, None if plan.identity else plan.dst, plan.row_requests, token_table, plan.rows)
        if not plan.identity:
            keys = keys[plan.dst]
        req = plan.row_requests if plan.identity else plan.row_requests[plan.dst]
        slots = token_table[req.long()[:, None], keys.clamp(min=0).long()]
        return torch.where(keys >= 0, slots, torch.full_like(slots, -1))
