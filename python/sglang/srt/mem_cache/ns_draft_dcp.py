# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Draft (MTP) layer K/V sharded like the target layers (SGLANG_NS_DCP_DRAFT=1, needs SGLANG_NS_DCP=1).

The one dense draft attention layer keeps K/V only for the KV-slot pages the rank owns (owner = page % world, local page =
page // world, other ranks' writes go to a trash page), as SdsaTokenToKVPool does for the 12 target layers. Reads:
  * draft_extend_v2 (the per-step graph path, 2 rows per request): the dense decode kernel on the owned pages, one row per
    query token, then the o + lse exchange of the target layers (DcpExchange.attend_dense, arena of its own);
  * draft prefill extends (eager): the owned pages of the whole batch are gathered from their owners (P2P, the K/V buffers are
    symmetric memory) into a staging buffer and the unchanged dense kernel runs on it: bit-identical to the replicated draft.
Default OFF: the flag unset leaves every code path as before.
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import GB, HybridLinearKVPool, MHATokenToKVPool

PAGE = 64


def draft_dcp_enabled() -> bool:
    from sglang.srt.mem_cache.sdsa_kv_pool import DCP

    return DCP and os.environ.get("SGLANG_NS_DCP_DRAFT", "0") == "1"


def make_symm_mha_cls(group):
    """MHATokenToKVPool whose per-layer fused [2, rows, heads, dim] K/V buffer is symmetric memory (P2P readable)."""

    class SymmMHATokenToKVPool(MHATokenToKVPool):
        symm_group = group

        def _create_buffers_normal(self):
            import torch.distributed._symmetric_memory as symm_mem

            k_shape, v_shape = self._kv_buffer_shapes()
            assert k_shape == v_shape and not self.use_hnd, "draft DCP needs the NHD layout with equal K/V shapes"
            rows = k_shape[0]
            assert rows % self.page_size == 0
            self.symm_fused, self.symm_hdl = [], []
            with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
                with (
                    torch.cuda.use_mem_pool(self.custom_mem_pool)
                    if self.enable_custom_mem_pool
                    else nullcontext()
                ):
                    for _ in range(self.layer_num):
                        b = symm_mem.empty((2, rows, *k_shape[1:]), dtype=self.store_dtype, device=self.device)
                        b.zero_()
                        self.symm_hdl.append(symm_mem.rendezvous(b, group=self.symm_group))
                        self.symm_fused.append(b)
            self.k_buffer = [b[0] for b in self.symm_fused]
            self.v_buffer = [b[1] for b in self.symm_fused]

    return SymmMHATokenToKVPool


class NSDraftDcpKVPool(HybridLinearKVPool):
    """The MTP draft's hybrid KV pool with its (single) attention layer's K/V sharded by page owner."""

    @staticmethod
    def draft_bytes_per_token(*, kv_bytes_replicated: int, world: int) -> int:
        return kv_bytes_replicated // world

    def __init__(self, *, size: int, page_size: int, full_kv_pool_class: Optional[type] = None, **kw):
        from sglang.srt.distributed.parallel_state import get_attn_tp_group

        grp = get_attn_tp_group()
        world = grp.world_size
        if world < 2 or world & (world - 1) or world > 4:
            raise ValueError(f"SGLANG_NS_DCP_DRAFT needs attention TP 2 or 4, got {world}")
        if page_size != PAGE:
            raise ValueError("SGLANG_NS_DCP_DRAFT=1 needs --page-size 64")
        if kw.get("use_mla") or kw.get("quant_method") is not None or kw.get("post_capture_active"):
            raise ValueError("SGLANG_NS_DCP_DRAFT supports the plain MHA fp8 draft pool only")
        from sglang.srt.runtime_context import get_spec

        if get_spec().speculative_num_steps != 1:
            raise ValueError("SGLANG_NS_DCP_DRAFT supports --speculative-num-steps 1 (no draft decode graph path)")
        self.kv_shard = (grp.rank_in_group, world)
        self.kv_world = world
        # Same arithmetic as SdsaTokenToKVPool: the pool holds ceil(pages / world) pages + the trash page.
        pages = -(-(size + page_size) // PAGE)
        kv_size = -(-pages // world) * PAGE
        self.kv_trash_slot = kv_size
        super().__init__(
            size=kv_size, page_size=page_size, full_kv_pool_class=make_symm_mha_cls(grp.device_group), **kw
        )
        self.size = size  # allocator slot space; the K/V buffers hold kv_size (+ trash) slots
        fp = self.full_kv_pool
        fk, fv = fp.get_kv_size_bytes()
        fp.host_capacity_bytes = int((fk + fv) * world)  # the host mirror stays whole (hicache sizing sees replicated bytes)
        fp.dcp_shard = self.kv_shard
        self.mem_usage = (fk + fv) / GB
        # P2P pointers of the fused K/V buffer of the one draft layer, in rank order.
        hdl = fp.symm_hdl[0]
        dev = fp.device
        self.symm_peers = torch.tensor(list(hdl.buffer_ptrs), dtype=torch.int64, device=dev)
        self.symm_v_off = int(fp.v_buffer[0].data_ptr() - fp.k_buffer[0].data_ptr())
        self.symm_page_i32 = PAGE * int(fp.head_num) * int(fp.head_dim) * fp.store_dtype.itemsize // 4
        self._hdl = hdl
        # Exchange for the draft rows (1 layer, own arena); kernels compiled now (collective, eager).
        from sglang.srt.layers.attention import sdsa_decode_select as dsel
        from sglang.srt.layers.attention.sdsa_dcp import DcpExchange

        self.exchange = DcpExchange(grp.device_group, grp.rank_in_group, world, 1, 4, dev, dsel.SHARDED_MAX_ROWS)
        self.exchange.warm_dense()

    # Global-slot copies (retraction CPU backup, branch tail copy) would touch other ranks' pages: refuse instead of corrupting.
    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        raise RuntimeError("SGLANG_NS_DCP_DRAFT=1: retraction CPU copy of the draft K/V is not DCP-aware")

    def load_cpu_copy(self, cache_cpu, indices, mamba_indices=None, req_pool_index=None):
        raise RuntimeError("SGLANG_NS_DCP_DRAFT=1: retraction CPU copy of the draft K/V is not DCP-aware")

    def move_kv_cache(self, tgt_loc, src_loc):
        raise RuntimeError("SGLANG_NS_DCP_DRAFT=1: draft K/V slot moves are not DCP-aware (needs --speculative-eagle-topk 1)")

    def kv_local_loc(self, loc: torch.Tensor) -> torch.Tensor:
        """Global KV slots -> this rank's local slots; pages another rank owns go to the trash page."""
        rank, world = self.kv_shard
        l = loc.long()
        pg = l // PAGE
        off = l % PAGE
        local = (pg // world) * PAGE + off
        return torch.where((pg % world) == rank, local, self.kv_trash_slot + off)

    def stage_pages(self, page_table: torch.Tensor, seq_lens_cpu: list, page_size: int):
        """Collective (barrier). Gather every page of every request from its owner. Returns (k_stage, v_stage, staged page
        table int32 [bs, W]) shaped like the pool's raw K/V rows ([pages * 64, heads, dim]) so the dense kernels run unchanged."""
        from sglang.srt.layers.attention.sdsa_dcp import _stage_pages

        fp = self.full_kv_pool
        bs, W = page_table.shape
        npages = torch.tensor([-(-int(n) // PAGE) for n in seq_lens_cpu[:bs]], dtype=torch.int64, device=page_table.device)
        ar = torch.arange(W, device=page_table.device)
        mask = ar[None, :] < npages[:, None]
        src = page_table[mask].to(torch.int32).contiguous()
        offs = torch.cumsum(npages, 0) - npages
        staged_pt = torch.where(mask, offs[:, None] + ar[None, :], torch.zeros_like(mask, dtype=torch.int64)).to(torch.int32)
        n = int(src.numel())
        k = torch.empty(max(n, 1) * PAGE, fp.head_num, fp.head_dim, dtype=fp.store_dtype, device=fp.device)
        v = torch.empty_like(k)
        self._hdl.barrier()  # every rank's own writes of this forward are visible
        if n:
            _stage_pages[(n,)](
                src, self.symm_peers, k.view(torch.int32), v.view(torch.int32), self.symm_v_off, LG=self.kv_world.bit_length() - 1, G=self.kv_world,
                PAGE_I32=self.symm_page_i32, num_warps=8,
            )
        return k, v, staged_pt
