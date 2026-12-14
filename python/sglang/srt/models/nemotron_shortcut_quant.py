# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""In-register NVFP4 activation quantization for fused Nemotron Shortcut glue (Triton).

Used by the fused glue kernels when `--enable-shortcut-fused-glue-quant` is set.
`nvfp4_quant_block` reproduces
FlashInfer's `fp4_quantize` (CuTe-DSL NVFP4 swizzled kernel, static global scale) bit for
bit: same fast-math scale (gs * (amax * rcp.approx(6))), same E4M3 scale round, same
output scale rcp(sf * rcp(gs)) through the f16x2 decode path, same e2m1x2 convert, same
128x4 swizzled scale layout with zeroed padding rows. Producers (wide-residual read,
relu2) call it on the bf16-rounded activation they already hold, so the stand-alone
quant launch before the next GEMM disappears.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rcp_ftz(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _cvt_e4m3(x):
    return tl.inline_asm_elementwise(
        "{ .reg .b16 p; .reg .f32 z; mov.f32 z, 0f00000000; "
        "cvt.rn.satfinite.e4m3x2.f32 p, z, $1; cvt.u32.u16 $0, p; }",
        "=r,f",
        [x],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _out_scale(sf8, gs):
    return tl.inline_asm_elementwise(
        "{ .reg .pred pz; .reg .b16 fp8_pair; .reg .b32 h2_32; .reg .b16 h_lo, h_hi; "
        ".reg .f32 scale_f32, rcp_gs, product, result; "
        "cvt.u16.u32 fp8_pair, $1; cvt.rn.f16x2.e4m3x2 h2_32, fp8_pair; "
        "mov.b32 {h_lo, h_hi}, h2_32; cvt.f32.f16 scale_f32, h_lo; "
        "rcp.approx.ftz.f32 rcp_gs, $2; mul.f32 product, scale_f32, rcp_gs; "
        "rcp.approx.ftz.f32 result, product; "
        "setp.eq.f32 pz, scale_f32, 0f00000000; selp.f32 $0, 0f00000000, result, pz; }",
        "=f,r,f",
        [sf8, gs],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _e2m1x2(even, odd):
    r = tl.inline_asm_elementwise(
        "{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, $2, $1; cvt.u32.u8 $0, b; }",
        "=r,f,f",
        [even, odd],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    return r.to(tl.uint8)


@triton.jit
def nvfp4_quant_block(
    x,
    gs,
    row,
    Q,
    SF,
    K: tl.constexpr,
    NB: tl.constexpr,
    BLOCK_NB: tl.constexpr,
    PCOLS: tl.constexpr,
    blk0=0,
):
    """x: [BLOCK_NB, 16] fp32 (bf16-exact) activations of blocks blk0.. of one row.
    Writes packed fp4 of row `row` to Q [M, K/2] and the swizzled E4M3 scales to SF."""
    blk = blk0 + tl.arange(0, BLOCK_NB)
    amax = tl.max(tl.abs(x), axis=1)
    rcp6 = _rcp_ftz(tl.full([BLOCK_NB], 6.0, tl.float32))
    scale_float = gs * (amax * rcp6)
    sf8 = _cvt_e4m3(scale_float)
    osc = _out_scale(sf8, tl.full([BLOCK_NB], 0.0, tl.float32) + gs)
    xs = x * osc[:, None]
    pr = tl.reshape(xs, [BLOCK_NB, 8, 2])
    ev, od = tl.split(pr)
    packed = _e2m1x2(ev, od)  # [BLOCK_NB, 8]
    j = tl.arange(0, 8)
    m = (blk < NB)[:, None]
    tl.store(Q + row * (K // 2) + blk[:, None] * 8 + j[None, :], packed, mask=m)
    # swizzled 128x4 scale layout
    r = row
    off = (
        (blk % 4)
        + (blk // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (r // 128) * (128 * PCOLS)
    )
    tl.store(SF + off, sf8.to(tl.uint8), mask=blk < NB)


@triton.jit
def _zero_pad_rows(
    SF, M, PADM, NB: tl.constexpr, BLOCK_NB: tl.constexpr, PCOLS: tl.constexpr
):
    """Zero the swizzled scale entries of rows [M, PADM) (program p takes rows M+p, M+p+M, ...)."""
    p = tl.program_id(0)
    blk = tl.arange(0, BLOCK_NB)
    r = M + p
    while r < PADM:
        off = (
            (blk % 4)
            + (blk // 4) * 512
            + (r % 32) * 16
            + ((r % 128) // 32) * 4
            + (r // 128) * (128 * PCOLS)
        )
        tl.store(SF + off, tl.zeros([BLOCK_NB], tl.uint8), mask=blk < NB)
        r += M


@triton.jit
def _quant_rows_kernel(
    X,
    GS,
    Q,
    SF,
    M,
    PADM,
    stride_x,
    K: tl.constexpr,
    NB: tl.constexpr,
    BLOCK_NB: tl.constexpr,
    PCOLS: tl.constexpr,
):
    row = tl.program_id(0)
    blk = tl.arange(0, BLOCK_NB)
    e = tl.arange(0, 16)
    offs = blk[:, None] * 16 + e[None, :]
    x = tl.load(
        X + row.to(tl.int64) * stride_x + offs, mask=(blk < NB)[:, None], other=0.0
    ).to(tl.float32)
    gs = tl.load(GS)
    nvfp4_quant_block(x, gs, row, Q, SF, K, NB, BLOCK_NB, PCOLS)
    _zero_pad_rows(SF, M, PADM, NB, BLOCK_NB, PCOLS)


def quant_shape(M: int, K: int):
    padm = (M + 127) // 128 * 128
    nb = K // 16
    pcols = (nb + 3) // 4 * 4
    return padm, nb, pcols


def nvfp4_quant_rows(x: torch.Tensor, gs: torch.Tensor):
    """Stand-alone (test) wrapper: x [M, K] bf16 -> (fp4 [M, K/2] u8, sf [padM, pcols] e4m3)."""
    M, K = x.shape
    padm, nb, pcols = quant_shape(M, K)
    q = torch.empty(M, K // 2, dtype=torch.uint8, device=x.device)
    sf = torch.empty(padm, pcols, dtype=torch.uint8, device=x.device)
    _quant_rows_kernel[(M,)](
        x,
        gs,
        q,
        sf,
        M,
        padm,
        x.stride(0),
        K=K,
        NB=nb,
        BLOCK_NB=triton.next_power_of_2(nb),
        PCOLS=pcols,
        num_warps=4,
    )
    return q, sf.view(torch.float8_e4m3fn)
