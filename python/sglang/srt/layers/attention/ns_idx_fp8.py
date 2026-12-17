"""FP8 (e4m3) per-token-scaled index keys for the SDSA scorer (SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8, default off). PROTOTYPE.

Storage: keys[pages, 64, 128] float8_e4m3fn + scales[pages, 64] float32 (s = amax(|k|)/448, per token).
Math: keys widen to BF16 EXACTLY (e4m3 is a subset of bf16), q stays BF16, MMA accumulates in FP32 (same
precision as the bf16 scorer), then the per-key scale multiplies the FP32 accumulator.
So score = s_k * (q . k8)  ==  q . (s_k * k8) up to fp32 rounding of the scale product: storage-only (Q4).
Same page-table / group interface as flashinfer.sdsa.indexer_scores (one group per request, R rows).
"""
import os

import torch
import triton
import triton.language as tl

PAGE, DIM = 64, 128
# Opt-in, default OFF; nothing in the engine reads it yet (prototype kernels + microbench only).
NEMOTRON_SHORTCUT_IDX_FP8 = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8", "0") == "1" and os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_NVFP4", "0") != "1"  # NVFP4 supersedes the fp8 mix


def quantize_keys(k: torch.Tensor):
    """k: bf16 [..., 128] -> (e4m3 [..., 128], fp32 scale [...])."""
    kf = k.float()
    s = (kf.abs().amax(-1, keepdim=True) / 448.0).clamp_min(1e-12)
    return (kf / s).to(torch.float8_e4m3fn), s.squeeze(-1)


@triton.jit
def _fp8_scorer(q_ptr, q_stride, k_ptr, k_page_stride, s_ptr, s_page_stride, bt_ptr, bt_stride, len_ptr, req_ptr,
                out_ptr, out_stride, ROWS: tl.constexpr, PPP: tl.constexpr, STAGES: tl.constexpr, F16: tl.constexpr = 0):
    group, pg0 = tl.program_id(0), tl.program_id(1) * PPP
    length = tl.load(len_ptr + group)
    request = tl.load(req_ptr + group).to(tl.int64)
    row, key, dim = tl.arange(0, 16), tl.arange(0, 64), tl.arange(0, 128)
    rows = group.to(tl.int64) * ROWS + row
    used = row[:, None] < ROWS
    q = tl.load(q_ptr + rows[:, None] * q_stride + dim[None, :], mask=used, other=0.0)
    for j in tl.range(0, PPP, num_stages=STAGES):
        page = pg0 + j
        ok = page * 64 < length
        blk = tl.load(bt_ptr + request * bt_stride + page, mask=ok, other=0).to(tl.int64)
        k8 = tl.load(k_ptr + blk * k_page_stride + key[:, None] * 128 + dim[None, :], mask=ok, other=0.0)
        sc = tl.load(s_ptr + blk * s_page_stride + key, mask=ok, other=0.0)
        if F16 == 2:
            acc = tl.dot(q, tl.trans(k8.to(tl.float16).to(tl.bfloat16)))
        elif F16 == 1:
            acc = tl.dot(q, tl.trans(k8.to(tl.float16)))  # q is fp16 (power-of-2 prescaled bf16): exact products
        else:
            acc = tl.dot(q, tl.trans(k8.to(tl.bfloat16)))  # BF16 MMA, FP32 accumulate
        acc = acc * sc[None, :]
        kk = page * 64 + key
        tl.store(out_ptr + rows[:, None] * out_stride + kk[None, :], acc, mask=used & (kk[None, :] < length) & ok)


def fp8_indexer_scores(query, key8, key_scale, block_table, context_lengths, *, requests, scores, ppp=4, stages=3, num_warps=4, f16=0):
    batch, width = requests.shape[0], block_table.shape[1]
    rows = scores.shape[0] // batch
    max_context = scores.shape[1]
    grid = (batch, triton.cdiv(triton.cdiv(max_context, PAGE), ppp))
    _fp8_scorer[grid](query, query.stride(0), key8, key8.stride(0), key_scale, key_scale.stride(0), block_table,
                      block_table.stride(0), context_lengths, requests, scores, scores.stride(0),
                      ROWS=rows, PPP=ppp, STAGES=stages, F16=f16, num_warps=num_warps)


@triton.jit
def _fp8_scorer_fma(q_ptr, q_stride, k_ptr, k_page_stride, s_ptr, s_page_stride, bt_ptr, bt_stride, len_ptr, req_ptr,
                    out_ptr, out_stride, ROWS: tl.constexpr, PPP: tl.constexpr, KB: tl.constexpr):
    """CUDA-core variant (no MMA): R<=8 query rows, bf16*bf16 products are exact in fp32, fp32 accumulate.
    One program = PPP consecutive 64-key pages of one request group; KB keys per inner step."""
    group, pg0 = tl.program_id(0), tl.program_id(1) * PPP
    length = tl.load(len_ptr + group)
    request = tl.load(req_ptr + group).to(tl.int64)
    key, dim = tl.arange(0, KB), tl.arange(0, 128)
    qrow = group.to(tl.int64) * ROWS
    for j in range(PPP * (64 // KB)):
        k0 = pg0 * 64 + j * KB
        ok = k0 < length
        page = k0 // 64
        blk = tl.load(bt_ptr + request * bt_stride + page, mask=ok, other=0).to(tl.int64)
        koff = (k0 % 64) + key
        k8 = tl.load(k_ptr + blk * k_page_stride + koff[:, None] * 128 + dim[None, :], mask=ok, other=0.0).to(tl.float32)
        sc = tl.load(s_ptr + blk * s_page_stride + koff, mask=ok, other=0.0)
        kk = k0 + key
        for r in tl.static_range(ROWS):
            qv = tl.load(q_ptr + (qrow + r) * q_stride + dim).to(tl.float32)
            acc = tl.sum(k8 * qv[None, :], axis=1) * sc
            tl.store(out_ptr + (qrow + r) * out_stride + kk, acc, mask=ok & (kk < length))


def fp8_indexer_scores_fma(query, key8, key_scale, block_table, context_lengths, *, requests, scores, ppp=4, kb=32, num_warps=4):
    batch = requests.shape[0]
    rows = scores.shape[0] // batch
    grid = (batch, triton.cdiv(triton.cdiv(scores.shape[1], PAGE), ppp))
    _fp8_scorer_fma[grid](query, query.stride(0), key8, key8.stride(0), key_scale, key_scale.stride(0), block_table,
                          block_table.stride(0), context_lengths, requests, scores, scores.stride(0),
                          ROWS=rows, PPP=ppp, KB=kb, num_warps=num_warps)


@triton.jit
def _fp8_scorer_t(q_ptr, q_stride, k_ptr, k_page_stride, s_ptr, s_page_stride, bt_ptr, bt_stride, len_ptr, req_ptr,
                  out_ptr, out_stride, ROWS: tl.constexpr, PPP: tl.constexpr, STAGES: tl.constexpr, MODE: tl.constexpr):
    """Keys as the MMA A operand: S^T[keys,16] = K[64,128] @ Q^T[128,16]. MODE 0 = real, 1 = load+reduce only (bandwidth probe)."""
    group, pg0 = tl.program_id(0), tl.program_id(1) * PPP
    length = tl.load(len_ptr + group)
    request = tl.load(req_ptr + group).to(tl.int64)
    row, key, dim = tl.arange(0, 16), tl.arange(0, 64), tl.arange(0, 128)
    rows = group.to(tl.int64) * ROWS + row
    qT = tl.load(q_ptr + rows[None, :] * q_stride + dim[:, None], mask=row[None, :] < ROWS, other=0.0)
    for j in tl.range(0, PPP, num_stages=STAGES):
        page = pg0 + j
        ok = page * 64 < length
        blk = tl.load(bt_ptr + request * bt_stride + page, mask=ok, other=0).to(tl.int64)
        k8 = tl.load(k_ptr + blk * k_page_stride + key[:, None] * 128 + dim[None, :], mask=ok, other=0.0)
        sc = tl.load(s_ptr + blk * s_page_stride + key, mask=ok, other=0.0)
        kk = page * 64 + key
        if MODE == 0:
            acc = tl.dot(k8.to(tl.bfloat16), qT)  # [64,16]
            acc = acc * sc[:, None]
            tl.store(out_ptr + rows[None, :] * out_stride + kk[:, None], acc, mask=(row[None, :] < ROWS) & (kk[:, None] < length) & ok)
        else:
            a = tl.sum(k8.to(tl.float32), axis=1) * sc
            tl.store(out_ptr + (group.to(tl.int64) * ROWS) * out_stride + kk, a, mask=(kk < length) & ok)


def fp8_indexer_scores_t(query, key8, key_scale, block_table, context_lengths, *, requests, scores, ppp=4, stages=2, num_warps=4, mode=0):
    batch = requests.shape[0]
    rows = scores.shape[0] // batch
    grid = (batch, triton.cdiv(triton.cdiv(scores.shape[1], PAGE), ppp))
    _fp8_scorer_t[grid](query, query.stride(0), key8, key8.stride(0), key_scale, key_scale.stride(0), block_table,
                        block_table.stride(0), context_lengths, requests, scores, scores.stride(0),
                        ROWS=rows, PPP=ppp, STAGES=stages, MODE=mode, num_warps=num_warps)


# ----------------------------------------------------------------------------------------------------------
# Pooled layout (= IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES): one uint8 row per 64-key page,
# [64 x 128 e4m3 keys][64 x fp32 scales] = 8448 B (132 B/token vs 256 B bf16; 16 B aligned). Views, no copies.
# ----------------------------------------------------------------------------------------------------------
PAGE_BYTES = PAGE * DIM + PAGE * 4


def pool_views(pool: torch.Tensor):
    """pool: uint8 [pages, 8448] -> (e4m3 keys view [pages, 8448], fp32 scales view [pages, 2112]); scale of key i of a page is
    scales[page, 2048 + i], key bytes are keys[page, 128*i : 128*i+128]."""
    return pool.view(torch.float8_e4m3fn), pool.view(torch.float32)


@triton.jit(do_not_specialize=["bt_stride"])
def _fp8_scorer_pool(q_ptr, q_stride, k_ptr, s_ptr, bt_ptr, bt_stride, len_ptr, req_ptr, out_ptr, out_stride,
                     ROWS: tl.constexpr, G: tl.constexpr, STAGES: tl.constexpr):
    """Scorer on the pooled layout. q: bf16 [rows,128] (CURRENT math: bf16 x bf16 -> fp32 MMA). e4m3 -> f16 (exact) -> bf16 (exact).
    Fixed grid (group, G): program pid scores pages pid, pid+G, ... of its group (the score matrix is sized for the 1M-token context, the
    real lengths are ~1/8 of that: a grid sized by the matrix width would launch 8x empty programs)."""
    group, pid = tl.program_id(0), tl.program_id(1)
    length = tl.load(len_ptr + group)
    request = tl.load(req_ptr + group).to(tl.int64)
    row, key, dim = tl.arange(0, 16), tl.arange(0, 64), tl.arange(0, 128)
    rows = group.to(tl.int64) * ROWS + row
    used = row[:, None] < ROWS
    q = tl.load(q_ptr + rows[:, None] * q_stride + dim[None, :], mask=used, other=0.0)
    npg = (length + 63) // 64
    for j in tl.range(0, (npg - pid + G - 1) // G, num_stages=STAGES):
        page = pid + j * G
        blk = tl.load(bt_ptr + request * bt_stride + page).to(tl.int64)
        k8 = tl.load(k_ptr + blk * 8448 + key[:, None] * 128 + dim[None, :])
        sc = tl.load(s_ptr + blk * 2112 + 2048 + key)
        acc = tl.dot(q, tl.trans(k8.to(tl.float16).to(tl.bfloat16))) * sc[None, :]
        kk = page * 64 + key
        tl.store(out_ptr + rows[:, None] * out_stride + kk[None, :], acc, mask=used & (kk[None, :] < length))


def fp8_pool_scores(query, pool, block_table, context_lengths, *, requests, scores, g=64, stages=2, num_warps=2):
    kv, sv = pool_views(pool)
    batch = requests.shape[0]
    rows = scores.shape[0] // batch
    _fp8_scorer_pool[(batch, g)](query, query.stride(0), kv, sv, block_table, block_table.stride(0), context_lengths, requests,
                                 scores, scores.stride(0), ROWS=rows, G=g, STAGES=stages, num_warps=num_warps)


@triton.jit
def _fp8_store_kernel(pool_ptr, src_ptr, loc_ptr, trash, RANK: tl.constexpr, WORLD: tl.constexpr, PAGE_: tl.constexpr):
    """Fused quantize + owner-filtered store of one key (replaces _ns_idx_store_kernel): per-token amax/448 scale, e4m3 keys + fp32
    scale into the pooled page row. Non-owned keys go to the trash page (same trick as the bf16 store)."""
    r = tl.program_id(0)
    l = tl.load(loc_ptr + r).to(tl.int64)
    pg = l // PAGE_
    off = l % PAGE_
    own = (pg % WORLD) == RANK
    dpg = tl.where(own, pg // WORLD, trash // PAGE_)
    c = tl.arange(0, 128)
    v = tl.load(src_ptr + r * 128 + c).to(tl.float32)
    s = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-12)
    q = (v / s).to(tl.float8e4nv)
    base = pool_ptr + dpg * 8448
    tl.store(base + off * 128 + c, q.to(tl.uint8, bitcast=True))
    tl.store((base + 8192).to(tl.pointer_type(tl.float32)) + off, s)


def fp8_store(pool, src, loc, trash_page, rank=0, world=1):
    _fp8_store_kernel[(loc.numel(),)](pool, src, loc, trash_page * PAGE, RANK=rank, WORLD=world, PAGE_=PAGE, num_warps=1)


@triton.jit
def _gather_pages_fp8_kernel(src_pages, peers, out, layer_off, WORLD: tl.constexpr):
    """Staging gather for the fp8 pool: one program per staged page; reads the 8448 B page row of KV slot page `src_pages[i]` from its
    owner rank (P2P) and writes s * k8 as bf16 [64, 128] into out[i] (extend/prefill scorers and top-k keep their bf16 inputs)."""
    i = tl.program_id(0)
    pg = tl.load(src_pages + i).to(tl.int64)
    base = tl.load(peers + pg % WORLD) + layer_off + (pg // WORLD) * 8448
    key, dim = tl.arange(0, 64), tl.arange(0, 128)
    k8 = tl.load(base.to(tl.pointer_type(tl.uint8)) + key[:, None] * 128 + dim[None, :]).to(tl.float8e4nv, bitcast=True)
    sc = tl.load((base + 8192).to(tl.pointer_type(tl.float32)) + key)
    v = (k8.to(tl.float32) * sc[:, None]).to(tl.bfloat16)
    tl.store(out + i.to(tl.int64) * 8192 + key[:, None] * 128 + dim[None, :], v)


def gather_pages_fp8(src_pages, peers, out, layer_off, world):
    _gather_pages_fp8_kernel[(src_pages.numel(),)](src_pages, peers, out, layer_off, WORLD=world, num_warps=4)
