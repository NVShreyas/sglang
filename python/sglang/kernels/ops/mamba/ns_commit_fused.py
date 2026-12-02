"""Single-launch commit of the accepted mamba state after an MTP verify (chain draft, one SSM + one conv type).

Replaces, per decode step, three launches of the stock tail (SSM scatter, SSM track scatter, conv-window
multi scatter) by one persistent-style launch: grid = (requests [main + track], LSPLIT);
each program checks its row once and then loops over its layers. Invalid rows (padding, no track) cost one tiny CTA
instead of layers x blocks CTAs.

SGLANG_NS_COMMIT_FUSED=1: bit-identical copies, same sources as stock.
SGLANG_NS_COMMIT_FUSED=2 (needs SGLANG_NS_GDP_VERIFY_KERNEL=2 and the ns_cake_verify in-place store): the verify kernel already wrote the state
of the LAST draft token into the live pool slot, so
  - main SSM rows with accepted step == T-1 need no copy (live == snapshot T-1), only the rejected rows are restored
    from scratch[row, step];
  - track SSM rows with step == T-1 copy from the live slot (the only copy of that state), others from scratch.
The conv window scatter is unchanged (full copy; conv state is not updated in place).
"""

import os

import torch
import triton
import triton.language as tl

COMMIT_MODE = int(os.environ.get("SGLANG_NS_COMMIT_FUSED", "0"))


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
    HAS_CONV: tl.constexpr,
    INPLACE: tl.constexpr,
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
    src_idx = off.to(tl.int64)
    if not (
        (dst_idx >= 0)
        & (dst_idx < dst_req_size)
        & (src_idx < src_req_size)
        & (step < src_step_size)
    ):
        return
    # SSM: INPLACE leaves the last-step state in the live slot (written by the verify kernel)
    do_ssm = step >= 0
    from_live = step < 0
    if INPLACE:
        last = step == src_step_size - 1
        from_live = last & is2
        do_ssm = (~last) | is2
    if do_ssm:
        live = tl.load(idx1 + off).to(tl.int64)
        for lay in range(ls, NL, LSPLIT):
            lo = lay.to(tl.int64)
            d = ssm_dst + lo * s_dl + dst_idx * s_dr
            if from_live:
                _copy_flat(ssm_dst + lo * s_dl + live * s_dr, d, ssm_elems, SBLOCK)
            else:
                _copy_flat(
                    ssm_src + lo * s_sl + src_idx * s_sr + step * s_ss,
                    d,
                    ssm_elems,
                    SBLOCK,
                )
    if HAS_CONV:
        for lay in range(ls, NL, LSPLIT):
            lo = lay.to(tl.int64)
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
    inplace=False,
    lsplit=None,
    sblock=8192,
    cblock=4096,
    warps=8,
):
    """ssm [L, cache, ...] fp32 live; inter_ssm [L, rows, T, ...] scratch (src row = batch position);
    conv [L, cache, dim, K-1] bf16 live; conv_win [L, rows, T, dim, K-1] (strided view); indices int32 [B]."""
    dst_idx, last_step = (
        dst_idx.to(torch.int32).contiguous(),
        last_step.to(torch.int32).contiguous(),
    )
    if track_step is not None:
        track_idx, track_step = (
            track_idx.to(torch.int32).contiguous(),
            track_step.to(torch.int32).contiguous(),
        )
    B = last_step.shape[0]
    n2 = 0 if track_step is None else track_step.shape[0]
    L = ssm.shape[0]
    ssm_elems = ssm.numel() // (ssm.shape[0] * ssm.shape[1])
    lsplit = lsplit or L
    has_conv = conv is not None
    cd = conv if has_conv else ssm
    cw = conv_win if has_conv else inter_ssm
    km1 = cd.shape[3] if has_conv else 1
    idx2, st2 = (track_idx, track_step) if n2 else (dst_idx, last_step)
    _commit_kernel[(B + n2, lsplit)](
        ssm,
        inter_ssm,
        cd,
        cw,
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
        (cd.shape[2] * cd.shape[3]) if has_conv else 0,
        cw.stride(0),
        cw.stride(1),
        cw.stride(2),
        cw.stride(3) if has_conv else 0,
        cw.stride(4) if has_conv else 0,
        cd.stride(0),
        cd.stride(1),
        NL=L,
        LSPLIT=lsplit,
        KM1=km1,
        HAS_CONV=has_conv,
        INPLACE=inplace,
        SBLOCK=sblock,
        CBLOCK=cblock,
        num_warps=warps,
    )
