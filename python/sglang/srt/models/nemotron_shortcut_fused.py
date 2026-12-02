# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Fused glue kernels for the Nemotron Shortcut wide-residual stack (Triton).

Enabled with SGLANG_NS_FUSE_GLUE=1 (default off; the unfused path is untouched).

Per shortcut-MoE layer the unfused code launches ~45 small torch kernels plus 3
fp32 gemv (wide-residual read) and 2 large fp32 elementwise passes per write.
Here a whole "sync point" is one kernel:

  wide_step        optional write  Y_k = gamma_k * X_k + w_k * u  (u = bf16(u1 [+ u2]))
                   then up to two reads  bf16(sum_k f_k Y_k) -> RMSNorm(weight)
  route_logit_topk router epilogue: topk(logits + bias) + sigmoid + renorm
  clamped_relu2    soft-clamped squared ReLU (bf16 in/out, fp32 clamp)
  clamp_decay      min(a.float(), bound).to(a.dtype)

Parameter-only math (sigmoid(logit), retention, ...) is evaluated once with the same
torch ops as the reference and cached, so it is bit-identical.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

FUSE_GLUE = os.environ.get("SGLANG_NS_FUSE_GLUE", "0") == "1"
# Variants, selected against torch on real hardware.
_FMA_WRITE = os.environ.get("SGLANG_NS_FUSE_FMA_WRITE", "1") == "1"
_READ_ORDER = int(os.environ.get("SGLANG_NS_FUSE_READ_ORDER", "0"))
_WARPS = int(os.environ.get("SGLANG_NS_FUSE_WARPS", "4"))


@triton.jit
def _read_norm(y0, y1, y2, F, NW, OUT, row, offs, m, H, eps, READ_ORDER: tl.constexpr):
    f0 = tl.load(F)
    f1 = tl.load(F + 1)
    f2 = tl.load(F + 2)
    if READ_ORDER == 0:  # fma chain, k ascending
        r = tl.fma(f2, y2, tl.fma(f1, y1, f0 * y0))
    elif READ_ORDER == 1:  # separate mul/add, k ascending
        r = (f0 * y0 + f1 * y1) + f2 * y2
    else:  # fma chain, k descending
        r = tl.fma(f0, y0, tl.fma(f1, y1, f2 * y2))
    xb = r.to(tl.bfloat16).to(tl.float32)
    var = tl.sum(xb * xb, axis=0) / H
    rstd = libdevice.rsqrt(var + eps)
    w = tl.load(NW + offs, mask=m, other=0.0).to(tl.float32)
    o = ((xb * rstd) * w).to(tl.bfloat16)
    tl.store(OUT + row * H + offs, o, mask=m)


@triton.jit
def _wide_step_kernel(
    S,
    SO,
    U1,
    U2,
    GAM,
    WGT,
    F0,
    NW0,
    O0,
    F1,
    NW1,
    O1,
    H: tl.constexpr,
    eps,
    HAS_WRITE: tl.constexpr,
    HAS_U2: tl.constexpr,
    HAS_RET: tl.constexpr,
    NREAD: tl.constexpr,
    FMA_WRITE: tl.constexpr,
    READ_ORDER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < H
    base = S + row * 3 * H
    x0 = tl.load(base + offs, mask=m, other=0.0)
    x1 = tl.load(base + H + offs, mask=m, other=0.0)
    x2 = tl.load(base + 2 * H + offs, mask=m, other=0.0)
    if HAS_WRITE:
        u = tl.load(U1 + row * H + offs, mask=m, other=0.0).to(tl.float32)
        if HAS_U2:
            u2 = tl.load(U2 + row * H + offs, mask=m, other=0.0).to(tl.float32)
            u = (u + u2).to(tl.bfloat16).to(tl.float32)
        if HAS_RET:
            x0 = x0 * tl.load(GAM)
            x1 = x1 * tl.load(GAM + 1)
            x2 = x2 * tl.load(GAM + 2)
        w0 = tl.load(WGT)
        w1 = tl.load(WGT + 1)
        w2 = tl.load(WGT + 2)
        if FMA_WRITE:
            x0 = tl.fma(u, w0, x0)
            x1 = tl.fma(u, w1, x1)
            x2 = tl.fma(u, w2, x2)
        else:
            x0 = x0 + u * w0
            x1 = x1 + u * w1
            x2 = x2 + u * w2
        so = SO + row * 3 * H
        tl.store(so + offs, x0, mask=m)
        tl.store(so + H + offs, x1, mask=m)
        tl.store(so + 2 * H + offs, x2, mask=m)
    if NREAD >= 1:
        _read_norm(x0, x1, x2, F0, NW0, O0, row, offs, m, H, eps, READ_ORDER)
    if NREAD >= 2:
        _read_norm(x0, x1, x2, F1, NW1, O1, row, offs, m, H, eps, READ_ORDER)


def wide_step(
    streams: torch.Tensor,
    *,
    eps: float,
    reads=(),
    write=None,
):
    """streams: (M, 3H) fp32. write = (u1, u2_or_None, gamma_or_None, wgt) -> new streams.
    reads = [(f[3] fp32, norm_weight[H] bf16), ...] (<=2): bf16 RMSNorm outputs.
    Returns (streams, [outs])."""
    M, H3 = streams.shape
    H = H3 // 3
    nread = len(reads)
    assert nread <= 2
    outs = [
        torch.empty(M, H, dtype=torch.bfloat16, device=streams.device) for _ in reads
    ]
    if write is not None:
        u1, u2, gamma, wgt = write
        so = torch.empty_like(streams)
    else:
        u1 = u2 = gamma = wgt = None
        so = streams
    dummy = streams
    f0, w0, o0 = (
        (reads[0][0], reads[0][1], outs[0]) if nread > 0 else (dummy, dummy, dummy)
    )
    f1, w1, o1 = (
        (reads[1][0], reads[1][1], outs[1]) if nread > 1 else (dummy, dummy, dummy)
    )
    if M > 0:
        _wide_step_kernel[(M,)](
            streams,
            so,
            u1 if u1 is not None else dummy,
            u2 if u2 is not None else dummy,
            gamma if gamma is not None else dummy,
            wgt if wgt is not None else dummy,
            f0,
            w0,
            o0,
            f1,
            w1,
            o1,
            H,
            eps,
            HAS_WRITE=write is not None,
            HAS_U2=u2 is not None,
            HAS_RET=gamma is not None,
            NREAD=nread,
            FMA_WRITE=_FMA_WRITE,
            READ_ORDER=_READ_ORDER,
            BLOCK=triton.next_power_of_2(H),
            num_warps=_WARPS,
            enable_fp_fusion=False,
        )
    return so, outs


# ----------------------------------------------------------------------------
# router: topk(logits + bias, k, sorted=False) ; w = sigmoid(logits[ids]) ; renorm
# ----------------------------------------------------------------------------
@triton.jit
def _route_kernel(
    L,
    B,
    W,
    IDS,
    E,
    stride_l,
    TOPK: tl.constexpr,
    RENORM: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_E)
    m = offs < E
    lg = tl.load(L + row * stride_l + offs, mask=m, other=0.0)
    s = tl.where(m, lg + tl.load(B + offs, mask=m, other=0.0), float("-inf"))
    wsum = 0.0
    for j in tl.static_range(TOPK):
        mx = tl.max(s, axis=0)
        # NaN rows (uninitialised padding rows in CUDA-graph capture) must still yield
        # an in-range id: torch.topk ranks NaN highest; `s == NaN` never matches, which
        # would return BLOCK_E (>= E) and make the MoE index out of bounds.
        hit = (s == mx) | ((mx != mx) & (s != s))
        idx = tl.minimum(tl.min(tl.where(hit, offs, BLOCK_E), axis=0), E - 1)
        sel = offs == idx
        v = tl.sum(tl.where(sel, lg, 0.0), axis=0)
        w = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-v))
        tl.store(W + row * TOPK + j, w)
        tl.store(IDS + row * TOPK + j, idx.to(tl.int32))
        wsum += w
        s = tl.where(sel, float("-inf"), s)
    if RENORM:
        d = wsum + 1e-20
        for j in tl.static_range(TOPK):
            w = tl.load(W + row * TOPK + j)
            tl.store(W + row * TOPK + j, libdevice.div_rn(w, d))


def route_logit_topk(
    logits: torch.Tensor, bias: torch.Tensor, topk: int, renormalize: bool
):
    M, E = logits.shape
    w = torch.empty(M, topk, dtype=torch.float32, device=logits.device)
    ids = torch.empty(M, topk, dtype=torch.int32, device=logits.device)
    if M > 0:
        _route_kernel[(M,)](
            logits,
            bias,
            w,
            ids,
            E,
            logits.stride(0),
            TOPK=topk,
            RENORM=renormalize,
            BLOCK_E=triton.next_power_of_2(E),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return w, ids


# ----------------------------------------------------------------------------
# soft-clamped relu2 and GDP decay clamp (elementwise)
# ----------------------------------------------------------------------------
@triton.jit
def _relu2_kernel(X, Y, n, clamp, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    t = libdevice.tanh(libdevice.div_rn(x, clamp))
    y = (clamp * t).to(tl.bfloat16)
    r = tl.maximum(y, 0.0).to(tl.float32)
    tl.store(Y + offs, (r * r).to(tl.bfloat16), mask=m)


def clamped_relu2_fused(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    if n:
        _relu2_kernel[(triton.cdiv(n, 2048),)](
            x, y, n, float(clamp_value), BLOCK=2048, num_warps=4, enable_fp_fusion=False
        )
    return y


@triton.jit
def _clamp_decay_kernel(A, BND, OUT, M, NH, stride_a, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    m = offs < NH
    a = tl.load(A + row * stride_a + offs, mask=m, other=0.0).to(tl.float32)
    b = tl.load(BND + offs, mask=m, other=0.0)
    tl.store(OUT + row * NH + offs, tl.minimum(a, b).to(tl.bfloat16), mask=m)


def clamp_decay_fused(a: torch.Tensor, bound: torch.Tensor) -> torch.Tensor:
    assert a.dtype == torch.bfloat16 and a.stride(-1) == 1
    M, NH = a.shape
    out = torch.empty(M, NH, dtype=torch.bfloat16, device=a.device)
    if M:
        _clamp_decay_kernel[(M,)](
            a,
            bound,
            out,
            M,
            NH,
            a.stride(0),
            BLOCK=triton.next_power_of_2(NH),
            num_warps=1,
        )
    return out


# ----------------------------------------------------------------------------
# cached parameter-only coefficients (same torch ops as the reference => bit-identical)
# ----------------------------------------------------------------------------
def read_coeff(logit: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logit).to(torch.float32).contiguous()


def write_coeffs(conn):
    wgt = (2.0 * torch.sigmoid(conn.write_logit)).to(torch.float32).contiguous()
    gamma = None
    if conn.retention_logit is not None:
        gamma = (
            (1.0 - conn.max_forget * torch.sigmoid(-conn.retention_logit))
            .to(torch.float32)
            .contiguous()
        )
    return gamma, wgt


def decay_bound(A_log, dt_bias, clamp_value):
    bound = torch.expm1(clamp_value * torch.exp(-A_log))
    upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
    return (upper - dt_bias).contiguous()
