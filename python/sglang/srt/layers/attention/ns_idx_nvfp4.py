"""NVFP4 index keys for the SDSA scorer (SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_NVFP4=1), the vLLM / FlashInfer format.

Pool row = one 64-key page = 4608 B: [64 keys x 64 B packed E2M1][64 keys x 8 B E4M3 scales (one per 16 values, amax/6)].
No global scale. q is quantized the same way and scored fp4 x fp4 by FlashInfer's `indexer_scores`.
Needs SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_SHARD_STORE=1 (like the FP8 mix). Writes go through one `quantize_write_index_qk_nvfp4` launch for k and q;
a key the rank does not own gets slot -1 (skipped by the kernel), so no trash page is written.
"""
import os

import torch
import triton
import triton.language as tl

NEMOTRON_SHORTCUT_IDX_NVFP4 = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_NVFP4", "0") == "1"
PAGE, DIM = 64, 128
KEY_BYTES = PAGE * 64  # 4096
PAGE_BYTES = PAGE * 72  # 4608


def pool_views(layer_pool: torch.Tensor):
    """layer_pool: uint8 [pages, 4608] -> (key_cache u8 [pages,64,64], key_scales e4m3 [pages,64,8]); views, page stride 4608 B."""
    pages = layer_pool.shape[0]
    kc = layer_pool.as_strided((pages, PAGE, 64), (PAGE_BYTES, 64, 1))
    # storage_offset is absolute in as_strided: a layer row of the [layers, pages, 4608] pool starts at layer_pool.storage_offset()
    ks = layer_pool.view(torch.float8_e4m3fn).as_strided((pages, PAGE, 8), (PAGE_BYTES, 8, 1), layer_pool.storage_offset() + KEY_BYTES)
    return kc, ks


@triton.jit
def _local_slots_kernel(loc, out, n, RANK: tl.constexpr, WORLD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    l = tl.load(loc + i, mask=m, other=0).to(tl.int64)
    pg = l // 64
    own = (pg % WORLD) == RANK
    tl.store(out + i, tl.where(own, (pg // WORLD) * 64 + l % 64, -1), mask=m)


_ar = {}


def _arange(n, dev):
    dev = torch.device(dev)
    dev = (dev.type, dev.index if dev.index is not None else torch.cuda.current_device())
    a = _ar.get(dev)
    if a is None or a.numel() < n:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("ns_idx_nvfp4: row-id vector too small inside a graph capture")
        a = _ar[dev] = torch.arange(max(n, 1 << 17), dtype=torch.int64, device=f"{dev[0]}:{dev[1]}")
    return a[:n]


def write(layer_pool, loc, index_k, index_q, rank, world, layer_id=None):
    """Quantize + store this rank's keys and quantize all q rows, one launch. loc: global KV slots [n]; index_k [n,128] bf16;
    index_q [m,128] bf16 or None. Returns (packed_q [m,64] u8, q_scales [m,8] e4m3) (m = 0 -> dummies of 1 row)."""
    from flashinfer.sdsa import quantize_write_index_qk_nvfp4

    dev = layer_pool.device
    n = loc.numel()
    slots = torch.empty(n, dtype=torch.int64, device=dev)
    if n:
        _local_slots_kernel[(triton.cdiv(n, 256),)](loc.contiguous(), slots, n, RANK=rank, WORLD=world, BLOCK=256, num_warps=1)
    if index_q is None:
        index_q = index_k[:0]
    m = index_q.shape[0]
    pq = torch.empty(max(m, 1), 64, dtype=torch.uint8, device=dev)
    qs = torch.empty(max(m, 1), 8, dtype=torch.float8_e4m3fn, device=dev)
    kc, ks = pool_views(layer_pool)
    quantize_write_index_qk_nvfp4(
        index_k.reshape(-1, DIM).contiguous(), slots, index_q.reshape(-1, DIM).contiguous(), _arange(m, dev),
        key_cache=kc, key_scales=ks, packed_query=pq, query_scales=qs,
    )
    return pq, qs


def quantize_q(index_q):
    """q only (no key write): (packed_q, q_scales)."""
    from flashinfer.sdsa import quantize_write_index_qk_nvfp4

    dev = index_q.device
    m = index_q.shape[0]
    pq = torch.empty(m, 64, dtype=torch.uint8, device=dev)
    qs = torch.empty(m, 8, dtype=torch.float8_e4m3fn, device=dev)
    kd = torch.zeros(1, PAGE, 64, dtype=torch.uint8, device=dev)
    ksd = torch.zeros(1, PAGE, 8, dtype=torch.float8_e4m3fn, device=dev)
    quantize_write_index_qk_nvfp4(
        index_q[:0].reshape(-1, DIM), torch.empty(0, dtype=torch.int64, device=dev), index_q.reshape(-1, DIM).contiguous(), _arange(m, dev),
        key_cache=kd, key_scales=ksd, packed_query=pq, query_scales=qs,
    )
    return pq, qs


def scores(nvq, layer_pool, block_table, lens, requests, out):
    """Grouped decode scorer on the pool: fp4 q x fp4 keys (FlashInfer CuTe)."""
    from flashinfer.sdsa import indexer_scores

    pq, qs = nvq
    kc, ks = pool_views(layer_pool)
    indexer_scores(pq, kc, block_table, lens, requests=requests, scores=out, query_scales=qs, key_scales=ks)


@triton.jit
def _val(c):
    e = (c >> 1) & 3
    mm = (c & 1).to(tl.float32)
    mag = tl.where(e == 0, 0.5 * mm, (2.0 + mm) * tl.exp2((e - 2).to(tl.float32)))
    return tl.where((c & 8) != 0, -mag, mag)


@triton.jit
def _dequant_page_kernel(base_ptr, out_ptr):
    """base_ptr: u8 pointer of one 4608 B page; out: bf16 [64,128] of that page."""
    key, byte = tl.arange(0, 64), tl.arange(0, 64)
    b = tl.load(base_ptr + key[:, None] * 64 + byte[None, :]).to(tl.int32)
    sc = tl.load(base_ptr + 4096 + key[:, None] * 8 + (byte[None, :] // 8)).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    lo, hi = b & 15, b >> 4

    v0 = _val(lo) * sc
    v1 = _val(hi) * sc
    o = out_ptr + key[:, None] * 128 + byte[None, :] * 2
    tl.store(o, v0.to(tl.bfloat16))
    tl.store(o + 1, v1.to(tl.bfloat16))


@triton.jit
def _gather_dequant_kernel(src_pages, peers, out, layer_off, WORLD: tl.constexpr):
    i = tl.program_id(0)
    pg = tl.load(src_pages + i).to(tl.int64)
    base = tl.load(peers + pg % WORLD) + layer_off + (pg // WORLD) * 4608
    _dequant_page_kernel(base.to(tl.pointer_type(tl.uint8)), out + i.to(tl.int64) * 8192)


def gather_pages_dequant(src_pages, peers, out, layer_off, world):
    """Staging gather: out[i] (bf16 [64,128]) = dequantized keys of KV slot page src_pages[i], read P2P from its owner."""
    _gather_dequant_kernel[(src_pages.numel(),)](src_pages, peers, out, layer_off, WORLD=world, num_warps=4)


def dequant_pool_pages(layer_pool, pages, out):
    """Local (single-rank) dequant of pool pages -> bf16 [n,64,128] (tests / probe)."""
    peers = torch.tensor([layer_pool.data_ptr()], dtype=torch.int64, device=layer_pool.device)
    gather_pages_dequant(pages.to(torch.int32), peers, out, 0, 1)
