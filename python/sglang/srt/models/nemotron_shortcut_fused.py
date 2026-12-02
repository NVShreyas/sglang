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

from sglang.srt.models.nemotron_shortcut_quant import (
    _zero_pad_rows,
    nvfp4_quant_block,
    quant_shape,
)

FUSE_GLUE = os.environ.get("SGLANG_NS_FUSE_GLUE", "0") == "1"
# Variants, selected against torch on real hardware.
_FMA_WRITE = os.environ.get("SGLANG_NS_FUSE_FMA_WRITE", "1") == "1"
_READ_ORDER = int(os.environ.get("SGLANG_NS_FUSE_READ_ORDER", "0"))
_WARPS = int(os.environ.get("SGLANG_NS_FUSE_WARPS", "4"))


@triton.jit
def _read_norm(
    y0,
    y1,
    y2,
    F,
    NW,
    OUT,
    row,
    offs,
    m,
    H,
    eps,
    READ_ORDER: tl.constexpr,
    GS,
    Q,
    SF,
    M,
    PADM,
    QUANT: tl.constexpr,
    STORE: tl.constexpr,
    BLOCK: tl.constexpr,
    PCOLS: tl.constexpr,
):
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
    if STORE:
        tl.store(OUT + row * H + offs, o, mask=m)
    if QUANT:
        # NVFP4-quantize the bf16-rounded activation for the next GEMM (the stand-alone
        # fp4_quantize launch it replaces sees the same stored tensor).
        xq = tl.reshape(o.to(tl.float32), [BLOCK // 16, 16])
        nvfp4_quant_block(xq, tl.load(GS), row, Q, SF, H, H // 16, BLOCK // 16, PCOLS)
        _zero_pad_rows(SF, M, PADM, H // 16, BLOCK // 16, PCOLS)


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
    GS0,
    Q0,
    SF0,
    GS1,
    Q1,
    SF1,
    M,
    PADM,
    HAS_WRITE: tl.constexpr,
    HAS_U2: tl.constexpr,
    HAS_RET: tl.constexpr,
    NREAD: tl.constexpr,
    FMA_WRITE: tl.constexpr,
    READ_ORDER: tl.constexpr,
    BLOCK: tl.constexpr,
    QUANT0: tl.constexpr = False,
    STORE0: tl.constexpr = True,
    QUANT1: tl.constexpr = False,
    STORE1: tl.constexpr = True,
    PCOLS: tl.constexpr = 0,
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
        _read_norm(
            x0,
            x1,
            x2,
            F0,
            NW0,
            O0,
            row,
            offs,
            m,
            H,
            eps,
            READ_ORDER,
            GS0,
            Q0,
            SF0,
            M,
            PADM,
            QUANT0,
            STORE0,
            BLOCK,
            PCOLS,
        )
    if NREAD >= 2:
        _read_norm(
            x0,
            x1,
            x2,
            F1,
            NW1,
            O1,
            row,
            offs,
            m,
            H,
            eps,
            READ_ORDER,
            GS1,
            Q1,
            SF1,
            M,
            PADM,
            QUANT1,
            STORE1,
            BLOCK,
            PCOLS,
        )


class Fp4Act(tuple):
    """(packed fp4 [M, K/2], e4m3 scales [padM, K/16 padded]) produced in-register by a
    fused producer; accepted by NVFP4 linears with _accepts_prequantized_fp4."""

    @property
    def shape(self):
        return (self[0].shape[0], self[0].shape[1] * 2)


def wide_step(
    streams: torch.Tensor,
    *,
    eps: float,
    reads=(),
    write=None,
):
    """streams: (M, 3H) fp32. write = (u1, u2_or_None, gamma_or_None, wgt) -> new streams.
    reads = [(f[3] fp32, norm_weight[H] bf16[, gs fp32[1], store_bf16]), ...] (<=2).
    A read with gs also emits the NVFP4 quantization of its output as an Fp4Act (and no
    bf16 tensor when store_bf16 is False). Returns (streams, [outs])."""
    M, H3 = streams.shape
    H = H3 // 3
    nread = len(reads)
    assert nread <= 2
    outs = []
    qs = []
    for r in reads:
        gs = r[2] if len(r) > 2 else None
        store = r[3] if len(r) > 3 else True
        qs.append(gs)
        if gs is None:
            outs.append(torch.empty(M, H, dtype=torch.bfloat16, device=streams.device))
        else:
            padm, nb, pcols = quant_shape(M, H)
            q = torch.empty(M, H // 2, dtype=torch.uint8, device=streams.device)
            sf = torch.empty(padm, pcols, dtype=torch.uint8, device=streams.device)
            bf = (
                torch.empty(M, H, dtype=torch.bfloat16, device=streams.device)
                if store
                else None
            )
            outs.append((Fp4Act((q, sf.view(torch.float8_e4m3fn))), bf))
    if write is not None:
        u1, u2, gamma, wgt = write
        so = torch.empty_like(streams)
    else:
        u1 = u2 = gamma = wgt = None
        so = streams
    dummy = streams

    def parts(i):
        if i >= nread:
            return dummy, dummy, dummy, dummy, dummy, False, True
        r = reads[i]
        if qs[i] is None:
            return r[0], r[1], outs[i], dummy, dummy, False, True
        act, bf = outs[i]
        return (
            r[0],
            r[1],
            bf if bf is not None else dummy,
            qs[i],
            (act[0], act[1].view(torch.uint8)),
            True,
            bf is not None,
        )

    f0, w0, o0, gs0, qq0, quant0, store0 = parts(0)
    f1, w1, o1, gs1, qq1, quant1, store1 = parts(1)
    q0, sf0 = qq0 if quant0 else (dummy, dummy)
    q1, sf1 = qq1 if quant1 else (dummy, dummy)
    pcols = 0
    padm = 0
    if quant0 or quant1:
        padm, _, pcols = quant_shape(M, H)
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
            gs0,
            q0,
            sf0,
            gs1,
            q1,
            sf1,
            M,
            padm,
            HAS_WRITE=write is not None,
            HAS_U2=u2 is not None,
            HAS_RET=gamma is not None,
            NREAD=nread,
            FMA_WRITE=_FMA_WRITE,
            READ_ORDER=_READ_ORDER,
            BLOCK=triton.next_power_of_2(H),
            QUANT0=quant0,
            STORE0=store0,
            QUANT1=quant1,
            STORE1=store1,
            PCOLS=pcols,
            num_warps=_WARPS,
            enable_fp_fusion=False,
        )
    res = []
    for i in range(nread):
        o = outs[i]
        res.append(o if qs[i] is None else (o[0] if o[1] is None else o))
    return so, res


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


@triton.jit
def _relu2_fp4_kernel(
    X,
    GS,
    Q,
    SF,
    M,
    PADM,
    clamp,
    N: tl.constexpr,
    TILE: tl.constexpr,
    NBFULL: tl.constexpr,
    PCOLS: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * TILE + tl.arange(0, TILE)
    m = offs < N
    x = tl.load(X + row.to(tl.int64) * N + offs, mask=m, other=0.0).to(tl.float32)
    t = libdevice.tanh(libdevice.div_rn(x, clamp))
    y = (clamp * t).to(tl.bfloat16)
    r = tl.maximum(y, 0.0).to(tl.float32)
    o = (r * r).to(tl.bfloat16)
    xq = tl.reshape(o.to(tl.float32), [TILE // 16, 16])
    nvfp4_quant_block(
        xq, tl.load(GS), row, Q, SF, N, N // 16, TILE // 16, PCOLS, tile * (TILE // 16)
    )
    if tile == 0:
        _zero_pad_rows(SF, M, PADM, N // 16, NBFULL, PCOLS)


def clamped_relu2_fp4(x: torch.Tensor, clamp_value: float, gs: torch.Tensor):
    """clamped_relu2_fused + NVFP4 quantization of its output for the next GEMM (one kernel)."""
    assert x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[-1] % 64 == 0
    M, N = x.shape
    padm, nb, pcols = quant_shape(M, N)
    q = torch.empty(M, N // 2, dtype=torch.uint8, device=x.device)
    sf = torch.empty(padm, pcols, dtype=torch.uint8, device=x.device)
    TILE = 512
    if M:
        _relu2_fp4_kernel[(M, triton.cdiv(N, TILE))](
            x,
            gs,
            q,
            sf,
            M,
            padm,
            float(clamp_value),
            N=N,
            TILE=TILE,
            NBFULL=triton.next_power_of_2(nb),
            PCOLS=pcols,
            num_warps=2,
            enable_fp_fusion=False,
        )
    return Fp4Act((q, sf.view(torch.float8_e4m3fn)))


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
