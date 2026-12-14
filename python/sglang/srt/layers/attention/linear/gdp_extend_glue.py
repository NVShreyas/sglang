"""Fewer torch glue launches in the GDP extend that runs inside the breakable prefill graph.

Per GDP layer and 3k-token pass the default path (GDPAttnBackend._forward_extend_in_graph)
spends, besides the conv and the FlashInfer call, on
  * ``mixed_vkq.contiguous()`` so the conv can read it,
  * the value and key ``reshape`` copies, because the conv output rows are [V | K | Q] channels,
  * 11 tiny torch kernels for the gates (alpha = exp(-exp(A_log) * softplus(a + dt)), beta = sigmoid(b)),
  * ``z.contiguous()`` before the gated norm.
Here the conv reads the strided projection in place and writes V, K and Q as three dense
planes (the views are free), the gates are one Triton kernel (libdevice exp and log1p, and
``div.rn.f32``: the CUDA math torch uses, fp32 operation order unchanged) and z is read in
place. The values are the same bits as the default path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn
from sglang.kernels.ops.mamba.gdn_prefill_track import gdn_track_conv_window
from sglang.srt.layers.attention.linear.gdp_prefill_graph import gdp_track_conv_pre


@triton.jit
def _gdp_gates_kernel(
    A,
    B,
    NEG_EXPA,
    DT,
    ALPHA,
    BETA,
    M,
    NH,
    NBH,
    stride_a,
    stride_b,
    ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    row0 = tl.program_id(0) * ROWS
    rows = row0 + tl.arange(0, ROWS)
    rmask = rows < M
    r64 = rows.to(tl.int64)
    # alpha = exp((-exp(A_log)) * softplus(a + dt_bias)) in fp32, softplus(beta=1, threshold=20) as ATen.
    hc = tl.arange(0, BLOCK_H)
    hm = hc < NH
    m = rmask[:, None] & hm[None, :]
    a = tl.load(A + r64[:, None] * stride_a + hc[None, :], mask=m, other=0.0).to(
        tl.float32
    )
    dt = tl.load(DT + hc, mask=hm, other=0.0)
    ne = tl.load(NEG_EXPA + hc, mask=hm, other=0.0)
    x = a + dt[None, :]
    sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    la = ne[None, :] * sp
    tl.store(ALPHA + r64[:, None] * NH + hc[None, :], libdevice.exp(la), mask=m)
    # beta = sigmoid(b.float()) = 1 / (1 + exp(-b))
    bc = tl.arange(0, BLOCK_B)
    bm = bc < NBH
    mb = rmask[:, None] & bm[None, :]
    bv = tl.load(B + r64[:, None] * stride_b + bc[None, :], mask=mb, other=0.0).to(
        tl.float32
    )
    den = 1.0 + libdevice.exp(-bv)
    one = tl.full(den.shape, 1.0, tl.float32)
    # div.rn.f32 without .ftz: libdevice's div_rn flushes denormal results, while ATen's
    # sigmoid(b < -87.3) is denormal.
    sig = tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [one, den],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(BETA + r64[:, None] * NBH + bc[None, :], sig, mask=mb)


def gdp_gates_fused(layer, a: torch.Tensor, b: torch.Tensor, num_householder: int):
    """Same values as gdp_backend.gdp_gates: (alpha [T, H] fp32, beta [T * n, H] fp32)."""
    M, nh = a.shape
    nbh = b.shape[1]
    assert nbh == num_householder * nh and a.stride(-1) == 1 and b.stride(-1) == 1
    ne = layer.__dict__.get("_gate_neg_expa")
    if ne is None:  # parameter-only: the same torch ops as the default path, evaluated once
        ne = layer.__dict__["_gate_neg_expa"] = (-layer.A_log.float().exp()).contiguous()
        layer.__dict__["_gate_dt"] = layer.dt_bias.float().contiguous()
    alpha = torch.empty(M, nh, dtype=torch.float32, device=a.device)
    beta = torch.empty(M * num_householder, nh, dtype=torch.float32, device=a.device)
    if M:
        rows = 16
        _gdp_gates_kernel[(triton.cdiv(M, rows),)](
            a,
            b,
            ne,
            layer.__dict__["_gate_dt"],
            alpha,
            beta,
            M,
            nh,
            nbh,
            a.stride(0),
            b.stride(0),
            ROWS=rows,
            BLOCK_H=triton.next_power_of_2(nh),
            BLOCK_B=triton.next_power_of_2(nbh),
            num_warps=4,
        )
    return alpha, beta


def forward_extend_in_graph(backend, layer, mixed_qkv, a, b, out_buf) -> torch.Tensor:
    """GDPAttnBackend._forward_extend_in_graph with the glue above."""
    meta = backend.prefill_graph_metadata
    conv_states = backend.state_layer_cache(layer.layer_id).conv[0]
    if meta.track:
        gdp_track_conv_pre(
            conv_states, meta.pre_mode, meta.cache_indices, meta.track_dst
        )
        gdn_track_conv_window(
            conv_pool=conv_states,
            x=mixed_qkv,
            track_mode=meta.track_mode,
            track_conv_start=meta.track_conv_start,
            track_dst=meta.track_dst,
            num_tokens=meta.num_logical_tokens,
        )
    dims = backend._layer_dims(layer)
    n, h, kd, vd = (
        dims["num_householder"],
        dims["num_heads"],
        dims["head_k_dim"],
        dims["head_v_dim"],
    )
    T = mixed_qkv.shape[0]
    w0, w1 = n * h * vd, n * h * kd
    buf = causal_conv1d_fn(
        mixed_qkv.transpose(0, 1),
        layer.conv_weights,
        layer.bias,
        activation=layer.activation,
        conv_states=conv_states,
        has_initial_state=meta.has_initial_state,
        cache_indices=meta.cache_indices,
        query_start_loc=meta.cu_seqlens,
        seq_lens_cpu=None,
        block_table=meta.conv_block_table,
        split3=(w0, w1),
    )
    value = buf[: T * w0].view(T * n, h, vd)
    key = buf[T * w0 : T * (w0 + w1)].view(T * n, h, kd)
    query = buf[T * (w0 + w1) :].view(T, h, kd)
    alpha, beta = gdp_gates_fused(layer, a, b, n)
    if out_buf is None:
        out = query.new_zeros(T, h, vd)
    else:
        out = out_buf.view(T, h, vd)
        out.zero_()  # padded rows stay zero
    backend._gdp_prefill_break(query, key, value, alpha, beta, out, layer.layer_id)
    return out.unsqueeze(0)
