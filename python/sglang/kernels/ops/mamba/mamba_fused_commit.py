# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Single-launch commit of the accepted mamba state after an MTP verify.

Replaces three launches of the default tail of a verify step (SSM scatter, SSM track
scatter and the conv-window scatter of all layers) by one launch: grid = (requests [main +
track], layer split); each program checks its row once and then loops over its layers.
Invalid rows (padding, no track) cost one small CTA instead of layers x blocks CTAs.
The copies and their sources are the same as in the default path (bit-identical).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_flat(src, dst, n, BLOCK: tl.constexpr):
    for s in range(0, n, BLOCK):
        o = s + tl.arange(0, BLOCK)
        m = o < n
        tl.store(dst + o, tl.load(src + o, mask=m), mask=m)


@triton.jit
def _commit_kernel(
    ssm_dst,
    ssm_src,
    conv_dst,
    conv_src,
    idx1,
    step1,
    idx2,
    step2,
    n1,
    src_req_size,
    src_step_size,
    dst_req_size,
    ssm_elems,
    s_sl,
    s_sr,
    s_ss,
    s_dl,
    s_dr,
    conv_elems,
    c_sl,
    c_sr,
    c_ss,
    c_sd,
    c_sw,
    c_dl,
    c_dr,
    NL: tl.constexpr,
    LSPLIT: tl.constexpr,
    KM1: tl.constexpr,
    SBLOCK: tl.constexpr,
    CBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    ls = tl.program_id(1)
    is2 = pid >= n1
    off = tl.where(is2, pid - n1, pid)
    step = tl.load(tl.where(is2, step2 + off, step1 + off)).to(tl.int64)
    if step < 0:
        return
    dst_idx = tl.load(tl.where(is2, idx2 + off, idx1 + off)).to(tl.int64)
    # Row i of the main (track) request list reads scratch row i.
    src_idx = off.to(tl.int64)
    if not (
        (dst_idx >= 0)
        & (dst_idx < dst_req_size)
        & (src_idx < src_req_size)
        & (step < src_step_size)
    ):
        return
    for layer in range(ls, NL, LSPLIT):
        lo = ls.to(tl.int64) + (layer - ls)
        _copy_flat(
            ssm_src + lo * s_sl + src_idx * s_sr + step * s_ss,
            ssm_dst + lo * s_dl + dst_idx * s_dr,
            ssm_elems,
            SBLOCK,
        )
    for layer in range(ls, NL, LSPLIT):
        lo = ls.to(tl.int64) + (layer - ls)
        sb = conv_src + lo * c_sl + src_idx * c_sr + step * c_ss
        db = conv_dst + lo * c_dl + dst_idx * c_dr
        for s in range(0, conv_elems, CBLOCK):
            e = s + tl.arange(0, CBLOCK)
            m = e < conv_elems
            dd = e // KM1
            w = e % KM1
            tl.store(
                db + e,
                tl.load(sb + dd.to(tl.int64) * c_sd + w * c_sw, mask=m),
                mask=m,
            )


def commit_after_verify(
    ssm,
    inter_ssm,
    conv,
    conv_win,
    dst_idx,
    last_step,
    track_idx,
    track_step,
    sblock=8192,
    cblock=4096,
    warps=8,
):
    """ssm [L, cache, ...] live; inter_ssm [L, rows, T, ...] scratch (source row = position in the
    request list); conv [L, cache, dim, K-1] live; conv_win [L, rows, T, dim, K-1] (strided view
    allowed); index tensors int32 [B]. Entries are flat-copied, so the trailing state dims
    of ssm and inter_ssm and the trailing two dims of conv must be contiguous."""
    dst_idx, last_step = (
        dst_idx.to(torch.int32).contiguous(),
        last_step.to(torch.int32).contiguous(),
    )
    if track_step is not None:
        track_idx = track_idx.to(torch.int32).contiguous()
        track_step = track_step.to(torch.int32).contiguous()
    B = last_step.shape[0]
    n2 = 0 if track_step is None else track_step.shape[0]
    L = ssm.shape[0]
    ssm_elems = ssm.numel() // (ssm.shape[0] * ssm.shape[1])
    idx2, st2 = (track_idx, track_step) if n2 else (dst_idx, last_step)
    _commit_kernel[(B + n2, L)](
        ssm,
        inter_ssm,
        conv,
        conv_win,
        dst_idx,
        last_step,
        idx2,
        st2,
        B,
        inter_ssm.shape[1],
        inter_ssm.shape[2],
        ssm.shape[1],
        ssm_elems,
        inter_ssm.stride(0),
        inter_ssm.stride(1),
        inter_ssm.stride(2),
        ssm.stride(0),
        ssm.stride(1),
        conv.shape[2] * conv.shape[3],
        conv_win.stride(0),
        conv_win.stride(1),
        conv_win.stride(2),
        conv_win.stride(3),
        conv_win.stride(4),
        conv.stride(0),
        conv.stride(1),
        NL=L,
        LSPLIT=L,
        KM1=conv.shape[3],
        SBLOCK=sblock,
        CBLOCK=cblock,
        num_warps=warps,
    )
