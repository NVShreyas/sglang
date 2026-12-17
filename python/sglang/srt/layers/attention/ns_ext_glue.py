"""Extend-pass (prefill select) glue, fused (SGLANG_OPT_NEMOTRON_SHORTCUT_EXTGLUE, default off).

The 16k extend pass runs 12 sparse-attention layers eagerly (breakable CUDA graph). Around the select kernels each layer launches ~14
tiny torch ops on [rows, cap] / [rows, 2048] tensors; this file replaces them with 3 Triton launches + a once-per-forward table hoist.
Every replacement is integer / copy / -inf-store logic: bit-identical to the torch ops (Q1). No collective is touched.

  mask_tail   : `sample_scores.masked_fill_(cols >= valid[:, None], -inf)`  (arange-compare [P,cap] bool + masked_fill over [P,cap] f32)
                -> one kernel that stores -inf only into the invalid tail of each row.
  top_prep    : `torch.where(arange(R)[None] < rank[:, None], top, top[:, :1]).int()` (arange, lt, where, int)
  keys_slots  : `keys[dst]; token_table[req, keys.clamp(0).long()]; where(keys >= 0, slots, -1)` (6-8 launches over [rows, 2048] int64)
  tables      : `req_to_token[req_pool_indices]` and the page table, built once per forward instead of once per layer.
  swap01 / lse_perm: the DCP exchange layout copies (q all_gather result [G,n,..] -> [n,G*HQ,D]; o and lse [n,G,..] -> [G,n,..] before the all_to_all), pure copies on 4-byte words.

Modes: SGLANG_OPT_NEMOTRON_SHORTCUT_EXTGLUE=1 on; =ctl on/off from the file /tmp/ns_extglue (content 1 = on), same-server A/B.
"""

import os
import time

import torch
import triton
import triton.language as tl

_MODE = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_EXTGLUE", "0")
_ctl = {"t": 0.0, "v": False}


def on() -> bool:
    if _MODE != "ctl":
        return _MODE == "1"
    now = time.monotonic()
    if now - _ctl["t"] > 0.05:
        _ctl["t"] = now
        try:
            with open("/tmp/ns_extglue") as f:
                _ctl["v"] = f.read().strip() == "1"
        except OSError:
            _ctl["v"] = False
    return _ctl["v"]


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
    """keys int32 [P, K] (contiguous); dst int64 [rows] or None (identity); returns token_table.dtype [rows, K]."""
    K = keys.shape[1]
    out = torch.empty(rows, K, dtype=token_table.dtype, device=keys.device)
    BLOCK = min(1024, triton.next_power_of_2(K))
    _keys_slots_k[(rows, triton.cdiv(K, BLOCK))](
        keys, dst if dst is not None else keys, row_requests, token_table, out, K, token_table.stride(0), HAS_DST=dst is not None, BLOCK=BLOCK
    )
    return out


def tables(backend, forward_batch, page: int):
    """token_table / page_table of the forward's requests, shared by the layers (key follows tensor identity)."""
    r = forward_batch.req_pool_indices
    key = (r.data_ptr(), r._version, r.shape[0])
    c = getattr(forward_batch, "_ns_eg_tabs", None)
    if c is None or c[0] != key:
        tt = backend.req_to_token[r]
        c = forward_batch._ns_eg_tabs = (key, tt, tt[:, ::page] // page)
    return c[1], c[2]


# ---------------- DCP exchange layout copies + q cast (extend only) ----------------
@triton.jit
def _swap01_k(x, y, A, B, W: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0).to(tl.int64)
    a = p // B
    b = p % B
    cols = tl.arange(0, BLOCK)
    m = cols < W
    tl.store(y + (b * A + a) * W + cols, tl.load(x + (a * B + b) * W + cols, mask=m), mask=m)


def swap01(x: torch.Tensor) -> torch.Tensor:
    """x [A, B, F] contiguous, F * itemsize % 4 == 0 -> contiguous y [B, A, F] (y[b, a] = x[a, b]); a pure copy done on 4-byte words."""
    A, B, F = x.shape
    assert x.is_contiguous() and (F * x.element_size()) % 4 == 0
    W = F * x.element_size() // 4
    y = torch.empty(B, A, F, dtype=x.dtype, device=x.device)
    _swap01_k[(A * B,)](x.view(torch.int32), y.view(torch.int32), A, B, W=W, BLOCK=triton.next_power_of_2(W), num_warps=4)
    return y


@triton.jit
def _lse_perm_k(lse, nr, out, n, G: tl.constexpr, HQ: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, BLOCK)
    m = o < G * HQ
    v = tl.load(lse + i * (G * HQ) + o, mask=m, other=0.0)
    v = tl.where(tl.load(nr + i) > 0, v, float("-inf"))
    tl.store(out + ((o // HQ) * n + i) * HQ + (o % HQ), v, mask=m)


def lse_perm(lse: torch.Tensor, nr: torch.Tensor, G: int, HQ: int) -> torch.Tensor:
    """where(nr > 0, lse, -inf) of [n, G*HQ] f32, laid out as [G, n, HQ] contiguous."""
    n = lse.shape[0]
    out = torch.empty(G, n, HQ, dtype=lse.dtype, device=lse.device)
    _lse_perm_k[(n,)](lse, nr, out, n, G=G, HQ=HQ, BLOCK=triton.next_power_of_2(G * HQ))
    return out


_warm = {"done": False}


def warmup(device, G: int, HQ: int, D: int, K: int) -> None:
    """Compile every Triton variant once at server start (first call on a request would pay ~0.3 s JIT each).
    Variants = constexprs (BLOCK / W / HAS_DST) x the runtime-int specializations (== 1, % 16 == 0, other) the extend path can hit."""
    if _warm["done"] or not on():
        return
    if torch.cuda.is_current_stream_capturing():
        print("shortcut-extglue modes: warmup=SKIPPED (stream capturing)", flush=True)
        return
    _warm["done"] = True
    t0 = time.monotonic()
    try:
        with torch.cuda.device(device):
            # mask_tail
            for cap in (7296, 7295):
                for P in (1, 16, 17):
                    mask_tail(torch.zeros(P, cap, dtype=torch.float32, device=device), torch.full((P,), cap // 2, dtype=torch.int32, device=device))
            # top_prep: BLOCK = next_pow2(R); int64 (torch.topk) and int32 (flashinfer) inputs
            for b in (64, 128, 256, 512, 1024, 2048):
                for R in (b, b - 1):
                    for dt in (torch.int64, torch.int32):
                        top_prep(torch.zeros(16, R, dtype=dt, device=device), torch.full((16,), R // 2, dtype=torch.int64, device=device))
            # keys_to_slots: with / without dst
            tt = torch.zeros(4, 4096, dtype=torch.int32, device=device)
            keys = torch.zeros(16, K, dtype=torch.int32, device=device)
            rr = torch.zeros(16, dtype=torch.int32, device=device)
            keys_to_slots(keys, None, rr, tt, 16)
            keys_to_slots(keys, torch.arange(16, dtype=torch.int64, device=device), rr, tt, 16)
            # swap01: fp8 q rows (F = HQ*D bytes) and bf16 o rows; lse_perm
            for n in (1, 16, 17):
                swap01(torch.zeros(G, n, HQ * D, dtype=torch.uint8, device=device))
                swap01(torch.zeros(G, n, HQ * D, dtype=torch.bfloat16, device=device))
                lse_perm(torch.zeros(n, G * HQ, dtype=torch.float32, device=device), torch.ones(n, dtype=torch.int32, device=device), G, HQ)
            torch.cuda.synchronize(device)
        print(f"shortcut-extglue modes: EXTGLUE={_MODE} warmup=ok {time.monotonic() - t0:.1f}s", flush=True)
    except Exception as e:  # a failed warmup must not stop the server; the kernels then JIT on first use
        import traceback

        traceback.print_exc()
        print(f"shortcut-extglue modes: EXTGLUE={_MODE} warmup=FAILED {e!r}", flush=True)
