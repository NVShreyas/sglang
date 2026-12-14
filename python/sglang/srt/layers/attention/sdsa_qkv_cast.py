# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""One launch for the bf16 -> fp8 (e4m3fn) casts of q, k and v of an SDSA attention layer.

With an fp8 KV cache the default path casts k and v when they are written to the cache and q
before the attention kernel, three `Tensor.to(torch.float8_e4m3fn)` launches per layer.
Here one Triton launch writes the three dense fp8 tensors. The result is bit-identical to
`Tensor.to`: both round to nearest even and saturate at 448 (checked over all 65536 bf16 bit
patterns).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _cast(x):
    return x.to(tl.float32).to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def _qkv_fp8_kernel(
    q,
    k,
    v,
    qo,
    ko,
    vo,
    sq,
    sk,
    sv,
    QC: tl.constexpr,
    KC: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    oq = tl.arange(0, BQ)
    mq = oq < QC
    tl.store(
        qo + r * QC + oq, _cast(tl.load(q + r * sq + oq, mask=mq, other=0.0)), mask=mq
    )
    ok = tl.arange(0, BK)
    mk = ok < KC
    tl.store(
        ko + r * KC + ok, _cast(tl.load(k + r * sk + ok, mask=mk, other=0.0)), mask=mk
    )
    tl.store(
        vo + r * KC + ok, _cast(tl.load(v + r * sv + ok, mask=mk, other=0.0)), mask=mk
    )


def qkv_to_fp8(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """q: [N, QC] (any shape flattening to that, inner stride 1), k and v: [N, KC].
    Returns dense fp8 q, k, v with the input shapes."""
    n = q.shape[0]
    qc = q.numel() // n
    kc = k.numel() // n
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
    assert k.shape == v.shape
    qo = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
    ko = torch.empty(k.shape, dtype=torch.float8_e4m3fn, device=q.device)
    vo = torch.empty(v.shape, dtype=torch.float8_e4m3fn, device=q.device)
    _qkv_fp8_kernel[(n,)](
        q,
        k,
        v,
        qo.view(torch.uint8),
        ko.view(torch.uint8),
        vo.view(torch.uint8),
        q.stride(0),
        k.stride(0),
        v.stride(0),
        QC=qc,
        KC=kc,
        BQ=triton.next_power_of_2(qc),
        BK=triton.next_power_of_2(kc),
        num_warps=4,
    )
    return qo, ko, vo
