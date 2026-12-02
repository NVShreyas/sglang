# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Fused GDP target-verify glue (Nemotron Shortcut).

Enabled with SGLANG_NS_FUSE_GDP_VERIFY=1 (default off). Per GDP layer the stock verify
path launches ~21 small torch kernels around the conv and Cake launches: the padded
in_proj slice copy, mixed_qkv/z .contiguous(), ~14 index/mask kernels for the scratch
slots, a gather + index_put seed copy of the live state, and 5 repack copies inside the
FlashInfer wrapper (flatten of k/v, non-dense a/b/q). Here:

  verify_prep   once per forward (all GDP layers share it): scratch read/scatter slots
  conv_split    the conv writes dense q / k / v directly (causal_conv1d_update split_out)
  gates_prep    a-clamp and the b gather in one kernel (dense a, b)
  seed_state    live state -> scratch row, one kernel, skips padding rows

All bit-identical to the stock path (copies, same conv arithmetic and stores).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.mamba.ns_commit_fused import COMMIT_MODE

FUSE_GDP_VERIFY = os.environ.get("SGLANG_NS_FUSE_GDP_VERIFY", "0") == "1"
# SGLANG_NS_DECODE_BUNDLE=1: gates_prep, seed_state and the cake output zero-fill run as extra
# programs of the conv launch (causal_conv1d_update glue=...), 4 launches -> 1 per GDP layer.
# (The same switch also merges each layer's closing residual write with the next layer's reads in
# nemotron_shortcut.py; that part needs only SGLANG_NS_FUSE_GLUE.)
DECODE_BUNDLE = (
    FUSE_GDP_VERIFY and os.environ.get("SGLANG_NS_DECODE_BUNDLE", "0") == "1"
)
# SGLANG_NS_GDP_VERIFY_KERNEL=1: cake verify runs the patched kernel (ns_cake_verify.py: 16 B snapshot stores, bit-identical);
# =2: also reads the live state slot directly (no seed copy). =2 needs SGLANG_NS_DECODE_BUNDLE=1, because the
# seedless glue lives in the bundled conv launch; this is checked at import time.
VERIFY_KERNEL_MODE = (
    int(os.environ.get("SGLANG_NS_GDP_VERIFY_KERNEL", "0")) if FUSE_GDP_VERIFY else 0
)
if VERIFY_KERNEL_MODE not in (0, 1, 2):
    raise ValueError(
        f"SGLANG_NS_GDP_VERIFY_KERNEL must be 0, 1 or 2, got {VERIFY_KERNEL_MODE}"
    )
if VERIFY_KERNEL_MODE >= 2 and not DECODE_BUNDLE:
    raise ValueError("SGLANG_NS_GDP_VERIFY_KERNEL=2 needs SGLANG_NS_DECODE_BUNDLE=1")
# SGLANG_NS_COMMIT_FUSED=1: one launch commits the accepted mamba state after verify (bit-identical
# copies, kernels/ops/mamba/ns_commit_fused.py). =2: the verify kernel also writes the last draft
# token's state straight into the live slot, and the commit only restores rejected rows; =2 needs
# SGLANG_NS_GDP_VERIFY_KERNEL=2 (checked at import time).
if COMMIT_MODE not in (0, 1, 2):
    raise ValueError(f"SGLANG_NS_COMMIT_FUSED must be 0, 1 or 2, got {COMMIT_MODE}")
if COMMIT_MODE >= 2 and VERIFY_KERNEL_MODE < 2:
    raise ValueError("SGLANG_NS_COMMIT_FUSED=2 needs SGLANG_NS_GDP_VERIFY_KERNEL=2")
_PENDING = {}


@triton.jit
def _verify_prep_kernel(SLOTS, SROWS, RD, SC, B, T: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < B
    slot = tl.load(SLOTS + i, mask=m, other=-1)
    base = tl.load(SROWS + i, mask=m, other=0).to(tl.int64) * T
    tl.store(RD + i, tl.where(slot >= 0, base, -1).to(tl.int32), mask=m)
    for t in tl.static_range(T):
        tl.store(SC + i * T + t, (base + t).to(tl.int32), mask=m)


def verify_prep(slots: torch.Tensor, scratch_rows: torch.Tensor, T: int):
    """Read-slot table [B] (-1 = padding row) and per-token scatter table [B, T]."""
    B = slots.shape[0]
    rd = torch.empty(B, dtype=torch.int32, device=slots.device)
    sc = torch.empty(B, T, dtype=torch.int32, device=slots.device)
    _verify_prep_kernel[(triton.cdiv(B, 128),)](
        slots, scratch_rows, rd, sc, B, T=T, BLOCK=128, num_warps=1
    )
    return rd, sc


@triton.jit
def _seed_kernel(SSM, FLAT, SLOTS, SROWS, s_ssm, s_flat, T, ELEMS, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    slot = tl.load(SLOTS + b)
    if slot < 0:
        return
    row = tl.load(SROWS + b).to(tl.int64) * T
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < ELEMS
    v = tl.load(SSM + slot.to(tl.int64) * s_ssm + offs, mask=m)
    tl.store(FLAT + row * s_flat + offs, v, mask=m)


def seed_state(ssm: torch.Tensor, flat: torch.Tensor, slots, scratch_rows, T: int):
    B = slots.shape[0]
    elems = ssm[0].numel()
    assert ssm[0].is_contiguous() and flat[0].is_contiguous()
    _seed_kernel[(B, triton.cdiv(elems, 4096))](
        ssm,
        flat,
        slots,
        scratch_rows,
        ssm.stride(0),
        flat.stride(0),
        T,
        elems,
        BLOCK=4096,
        num_warps=4,
    )


@triton.jit
def _gates_kernel(A, BND, BIN, AO, BO, NH, NB, stride_a, stride_b, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    a = tl.load(A + row * stride_a + offs, mask=offs < NH, other=0.0).to(tl.float32)
    bnd = tl.load(BND + offs, mask=offs < NH, other=0.0)
    tl.store(AO + row * NH + offs, tl.minimum(a, bnd).to(tl.bfloat16), mask=offs < NH)
    bb = tl.load(BIN + row * stride_b + offs, mask=offs < NB, other=0.0)
    tl.store(BO + row * NB + offs, bb, mask=offs < NB)


def gates_prep(a: torch.Tensor, b: torch.Tensor, bound: torch.Tensor):
    """clamp_decay (min(a, bound)) fused with the dense copy of b."""
    M, NH = a.shape
    NB = b.shape[1]
    ao = torch.empty(M, NH, dtype=torch.bfloat16, device=a.device)
    bo = torch.empty(M, NB, dtype=b.dtype, device=a.device)
    _gates_kernel[(M,)](
        a,
        bound,
        b,
        ao,
        bo,
        NH,
        NB,
        a.stride(0),
        b.stride(0),
        BLOCK=triton.next_power_of_2(max(NH, NB)),
        num_warps=1,
    )
    return ao, bo


def gates_defer(a: torch.Tensor, b: torch.Tensor, bound: torch.Tensor):
    """gates_prep without the launch: returns the dense (a, b) buffers, to be filled by the
    conv launch inside verify_cake (the same call site picks them up by identity)."""
    M, NH = a.shape
    ao = torch.empty(M, NH, dtype=torch.bfloat16, device=a.device)
    bo = torch.empty(M, b.shape[1], dtype=b.dtype, device=a.device)
    _PENDING["p"] = (ao, bo, a, b, bound)
    return ao, bo


def verify_cake(
    backend,
    layer,
    forward_batch,
    mixed_qkv: torch.Tensor,  # [M, conv_dim], row-strided view allowed
    a: torch.Tensor,  # [M, H] dense
    b: torch.Tensor,  # [M, n*H] dense
):
    """Target verify of T chained draft tokens per row (stock semantics, fused glue)."""
    from flashinfer import cake_gated_delta_product_mtp

    from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
    from sglang.srt.layers.attention.linear.utils import (
        select_verify_intermediate_state_indices,
    )

    md = backend.forward_metadata
    if md.retrieve_parent_token is not None:
        raise NotImplementedError("GDP verify supports chain drafts (topk=1) only.")
    lc = backend.state_layer_cache(layer.layer_id)
    cache_indices = md.mamba_cache_indices
    T = forward_batch.spec_info.draft_token_num
    M = mixed_qkv.shape[0]
    B = M // T
    g2 = getattr(backend, "_g2", None)
    # The prep tables are shared by the GDP layers of ONE forward. The CUDA graph runner
    # runs eager warmups and then the capture on the same ForwardBatch without a metadata
    # reset in between, so a table cached by a warmup would be reused by the capture, the
    # prep kernel would never be recorded, and replays would read warmup-time slots. Key on
    # capture state, and on layer order (a layer id that does not increase = new forward).
    capturing = torch.cuda.is_current_stream_capturing()
    if (
        g2 is None
        or g2.fb is not forward_batch
        or g2.B != B
        or g2.capturing != capturing
        or layer.layer_id <= g2.last_layer
    ):
        slots = cache_indices[:B]
        rows = select_verify_intermediate_state_indices(
            backend.verify_intermediate_state_indices,
            forward_batch.req_pool_indices,
            lambda: slots >= 0,
            backend.req_to_token_pool.size,
        )[:B]
        rd, sc = verify_prep(slots, rows, T)
        g2 = backend._g2 = SimpleNamespace(
            fb=forward_batch,
            B=B,
            rows=rows,
            rd=rd,
            sc=sc,
            capturing=capturing,
            last_layer=-1,
            live=slots if slots.dtype == torch.int32 else slots.to(torch.int32),
        )
    g2.last_layer = layer.layer_id
    n, H = backend.num_householder, layer.num_v_heads
    K, V = layer.head_k_dim, layer.head_v_dim
    pend = _PENDING.pop("p", None)
    if pend is not None and not (pend[0] is a and pend[1] is b):
        raise RuntimeError("deferred gates buffers do not match the verify_cake inputs")
    glue = None
    ov = torch.empty(B, T, n * H * V, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    ok = torch.empty(B, T, n * H * K, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    oq = torch.empty(B, T, H * K, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    flat = lc.intermediate_ssm.view(-1, *lc.intermediate_ssm.shape[2:])
    cout = None
    if pend is not None:
        cout = torch.empty(B, T, H, V, dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        glue = dict(
            a=pend[2],
            b=pend[3],
            bound=pend[4],
            ao=a,
            bo=b,
            ssm=lc.temporal,
            flat=flat,
            out=cout,
            seed=VERIFY_KERNEL_MODE < 2,
        )
    causal_conv1d_update(
        mixed_qkv.view(B, T, -1).transpose(1, 2),
        lc.conv[0],
        layer.conv_weights,
        layer.bias,
        layer.activation,
        conv_state_indices=cache_indices[:B],
        intermediate_conv_window=lc.intermediate_conv_window[0],
        intermediate_state_indices=g2.rows,
        split_out=(ov, ok, oq),
        glue=glue,
    )
    if glue is None and VERIFY_KERNEL_MODE < 2:
        seed_state(lc.temporal, flat, cache_indices[:B], g2.rows, T)
    if VERIFY_KERNEL_MODE:
        from sglang.srt.layers.attention.linear.ns_cake_verify import cake_verify

        if cout is None:
            cout = torch.zeros(
                B, T, H, V, dtype=mixed_qkv.dtype, device=mixed_qkv.device
            )
        if VERIFY_KERNEL_MODE >= 2:
            if glue is None:
                raise RuntimeError(
                    "SGLANG_NS_GDP_VERIFY_KERNEL=2 needs the bundled conv launch "
                    "(SGLANG_NS_DECODE_BUNDLE=1 with the fused GDP mixer path)"
                )
            live_idx = g2.live
        cake_verify(
            oq.view(B, T, H, K),
            ok.view(B, T, n, H, K),
            ov.view(B, T, n, H, V),
            flat,
            layer.A_log,
            a.view(B, T, H),
            layer.dt_bias,
            b.view(B, T, n, H),
            cout,
            live_idx if VERIFY_KERNEL_MODE >= 2 else g2.rd,
            g2.sc,
            float(K**-0.5),
            state_src=lc.temporal if VERIFY_KERNEL_MODE >= 2 else None,
            inplace=COMMIT_MODE >= 2,
        )
        return cout.view(M, H, V)
    out, _ = cake_gated_delta_product_mtp(
        output=cout,
        q=oq.view(B, T, H, K),
        k=ok.view(B, T, n, H, K),
        v=ov.view(B, T, n, H, V),
        initial_state=flat,
        initial_state_indices=g2.rd,
        A_log=layer.A_log,
        a=a.view(B, T, H),
        dt_bias=layer.dt_bias,
        b=b.view(B, T, n, H),
        ssm_state_indices=g2.sc,
        disable_state_update=False,
        use_qk_l2norm=True,
    )
    return out.view(M, H, V)
