# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""HiCache host mirror of the SDSA NVFP4 K/V pool (--kv-cache-dtype nvfp4 with SGLANG_OPT_NEMOTRON_SHORTCUT_DCP=1), packed FP8 MTP draft layer included.

Device side (per target layer): K data [slots, 1, 128] u8, K block scales [pages, 1, 64, 16] (TRT-LLM native layout), V data, V scales.
The V scales are 4-token interleaved, so a scale row is NOT addressable by token: this pool moves WHOLE 64-token pages only.
Host side: one fused row per page, [page_num, page_bytes] u8 (page_first). Per page the layers follow each other; a target layer
is 18,432 B (K data 8192 | K scales 1024 | V data 8192 | V scales 1024), the packed FP8 draft layer 32,768 B (K 16384 | V 16384).
FP8 KV costs 32,768 B per layer and page, so a host page holds 1.8x fewer bytes per target layer than the FP8 pool.

Sharding follows ns_dcp_host.ShardedKVPoolHost: a rank backs up / loads only the device pages it owns (owner = page % world, local
page = page // world); host rows stay whole and shared (SGLANG_OPT_NEMOTRON_SHORTCUT_HOST_SHARE=1), so every host page is written by exactly one rank.
The draft layer must be sharded the same way (SGLANG_OPT_NEMOTRON_SHORTCUT_DCP_DRAFT=1).
"""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.common import ALLOC_MEMORY_FUNCS

logger = logging.getLogger(__name__)

NSEG = 4  # segments per layer: K data, K scales, V data, V scales (the draft layer uses 2: K, V)
PAGE = 64


@triton.jit
def _page_copy_kernel(
    host_base, dev_ptrs, seg_bytes, host_off, host_pages, dev_pages, HOST_PAGE_BYTES, LOAD: tl.constexpr, BLOCK: tl.constexpr
):
    # grid (pages, layers * NSEG). Segment s of layer l: device page `dev_pages[j]` of tensor dev_ptrs[s] <-> host row `host_pages[j]` at host_off[s].
    j = tl.program_id(0)
    s = tl.program_id(1)
    nb = tl.load(seg_bytes + s)
    if nb > 0:
        dp = tl.load(dev_pages + j).to(tl.int64)
        hp = tl.load(host_pages + j).to(tl.int64)
        dev = (tl.load(dev_ptrs + s) + dp * nb).to(tl.pointer_type(tl.int64))
        host = (host_base + hp * HOST_PAGE_BYTES + tl.load(host_off + s)).to(tl.pointer_type(tl.int64))
        w = tl.arange(0, BLOCK)
        for i in range(0, nb // 8, BLOCK):
            m = (i + w) < nb // 8
            if LOAD:
                tl.store(dev + i + w, tl.load(host + i + w, mask=m), mask=m)
            else:
                tl.store(host + i + w, tl.load(dev + i + w, mask=m), mask=m)


class SdsaNvfp4KVPoolHost(HostKVCache):
    # l2_transfer / ns_host_share.owner_filter must not apply the host-page split: this pool splits by device page owner itself.
    dcp_own_filter = True

    def __init__(
        self,
        kv_pool,
        host_to_device_ratio: float,
        host_size: float,
        page_size: int,
        layout: str,
        pin_memory: bool = True,
        device: str = "cpu",
        allocator_type: str = "default",
        *,
        device_capacity_tokens: int,
        start_layer: int,
        end_layer: int,
        draft_pools=(),
        shard: tuple[int, int],
        pool_label: str = "kv",
    ):
        if layout != "page_first":
            raise NotImplementedError(f"NVFP4 SDSA host pool needs --hicache-mem-layout page_first, got {layout}")
        if page_size != PAGE:
            raise NotImplementedError(f"NVFP4 SDSA host pool needs page size {PAGE}, got {page_size}")
        self.shard = shard
        from sglang.srt.mem_cache.ns_draft_dcp import draft_dcp_enabled

        if draft_pools and shard[1] > 1 and not draft_dcp_enabled():
            raise NotImplementedError("HiCache with an NVFP4 target and a packed draft layer needs SGLANG_OPT_NEMOTRON_SHORTCUT_DCP_DRAFT=1 (sharded draft K/V)")
        # Per layer: up to NSEG (device tensor, bytes per page) segments.
        layers = []
        for i in range(kv_pool.layer_num):
            if getattr(kv_pool, "page_buffer", None) is not None:
                # page-interleaved device layout: one [pages, 2, 64, 144] tensor = K data | K scales | V data | V scales,
                # byte-identical to the four-segment host row below
                layers.append([kv_pool.page_buffer[i], None, None, None])
                continue
            layers.append(
                [
                    kv_pool.k_buffer[i],
                    kv_pool.native_k_scale_buffer[i],
                    kv_pool.v_buffer[i],
                    kv_pool.native_v_scale_buffer[i],
                ]
            )
        self.target_layer_num = kv_pool.layer_num
        for dp in draft_pools:
            if dp.layer_num != 1:
                raise ValueError("packed draft pools must have exactly one layer")
            layers.append([dp.k_buffer[0], dp.v_buffer[0], None, None])
        self.layer_num = len(layers)
        self._transfer_device = kv_pool.k_buffer[0].device
        self._dev_ptrs, self._seg_bytes, self._host_off = [], [], []
        off = 0
        for segs in layers:
            for t in segs:
                if t is None:
                    self._dev_ptrs.append(0), self._seg_bytes.append(0), self._host_off.append(off)
                    continue
                if not t.is_contiguous():
                    raise ValueError("NVFP4 SDSA host pool needs contiguous device buffers")
                nbytes = t.numel() * t.element_size()
                # bytes per 64-token page: K/V data and draft rows are [slots, ...], native scales are already [pages, ...]
                pages = (t.shape[0] // PAGE) if t.dim() == 3 else t.shape[0]
                self._dev_ptrs.append(t.data_ptr()), self._seg_bytes.append(nbytes // pages), self._host_off.append(off)
                off += nbytes // pages
        self.page_bytes = off
        if self.page_bytes % 8:
            raise ValueError("page bytes must be a multiple of 8")
        self.device_num_pages = (kv_pool.page_buffer[0].shape[0] if getattr(kv_pool, "page_buffer", None) is not None else kv_pool.k_buffer[0].shape[0] // PAGE)
        super().__init__(
            dtype=torch.uint8,
            device_capacity_tokens=device_capacity_tokens,
            size_per_token=self.page_bytes // PAGE,
            start_layer=start_layer,
            end_layer=end_layer,
            host_to_device_ratio=host_to_device_ratio,
            host_size=host_size,
            page_size=page_size,
            layout=layout,
            pin_memory=pin_memory,
            device=device,
            allocator_type=allocator_type,
            pool_label=pool_label,
        )
        dev = self._transfer_device
        self._t_dev_ptrs = torch.tensor(self._dev_ptrs, dtype=torch.int64, device=dev)
        self._t_seg_bytes = torch.tensor(self._seg_bytes, dtype=torch.int64, device=dev)
        self._t_host_off = torch.tensor(self._host_off, dtype=torch.int64, device=dev)
        logger.info(
            "NVFP4 SDSA host pool: %d target layers x %d B + %d draft layer(s), %d B per page, %d pages, %.2f GB",
            self.target_layer_num, 18432, self.layer_num - self.target_layer_num, self.page_bytes, self.page_num,
            self.page_num * self.page_bytes / 1e9,
        )
        self._warm()

    # ----- layout --------------------------------------------------------------
    def get_size_per_token(self):
        return self.page_bytes // PAGE

    def get_ksize_per_token(self):
        return self.get_size_per_token() // 2

    def init_kv_buffer(self):
        alloc_func = ALLOC_MEMORY_FUNCS[self._transfer_device.type]
        return alloc_func(
            (self.page_num, self.page_bytes),
            dtype=torch.uint8,
            device=self.device,
            pin_memory=self.pin_memory,
            allocator=self.allocator,
            registration_granularity_bytes=self.page_bytes,
        )

    def get_hybrid_pool_buffer(self):
        return [self.kv_buffer]

    # ----- transfers -----------------------------------------------------------
    def _own(self, host_indices, device_indices):
        """Pages this rank owns on the device: (host page ids, LOCAL device page ids)."""
        rank, world = self.shard
        d = device_indices.reshape(-1, PAGE)
        h = host_indices.reshape(-1, PAGE)
        pg = d[:, 0] // PAGE
        own = (pg % world) == rank
        local = (pg // world)[own]
        hp = (h[own.to(h.device), 0] // PAGE)
        return hp, local

    def _copy(self, lo: int, hi: int, host_pages, dev_pages, load: bool) -> None:
        n = int(host_pages.numel())
        if n == 0:
            return
        s0, s1 = lo * NSEG, hi * NSEG
        _page_copy_kernel[(n, s1 - s0)](
            self.kv_buffer.data_ptr(), self._t_dev_ptrs[s0:s1], self._t_seg_bytes[s0:s1], self._t_host_off[s0:s1],
            host_pages.to(self._transfer_device, torch.int64), dev_pages.to(self._transfer_device, torch.int64), self.page_bytes,
            LOAD=load, BLOCK=1024, num_warps=8,
        )

    def _warm(self) -> None:
        """Compile both kernel variants now (page 0 on both sides, before anything is stored: all zeros)."""
        self.kv_buffer[0].zero_()
        z = torch.zeros(1, dtype=torch.int64, device=self._transfer_device)
        for load in (False, True):
            self._copy(0, self.layer_num, z, z, load)
        torch.cuda.synchronize()

    def backup_from_device_all_layer(self, device_pool, host_indices, device_indices, io_backend):
        if io_backend != "kernel":
            raise NotImplementedError("NVFP4 SDSA host pool needs --hicache-io-backend kernel")
        if host_indices.numel() == 0:
            return
        hp, dp = self._own(host_indices, device_indices)
        self._copy(0, self.layer_num, hp, dp, load=False)

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft: bool = False
    ):
        if io_backend != "kernel":
            raise NotImplementedError("NVFP4 SDSA host pool needs --hicache-io-backend kernel")
        if host_indices.numel() == 0:
            return
        # layer_id indexes target layers first, then the packed draft layer(s) (is_draft), as in MHATokenToKVPoolHost.
        if not 0 <= layer_id < self.layer_num or (not is_draft and layer_id >= self.target_layer_num):
            return
        hp, dp = self._own(host_indices, device_indices)
        self._copy(layer_id, layer_id + 1, hp, dp, load=True)

    # ----- flat pages (L3 storage is not used with this pool) -----------------------
    def get_data_page(self, index, flat: bool = True) -> torch.Tensor:
        page = self.kv_buffer[int(index) // PAGE]
        return page.flatten() if flat else page

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.zeros(self.page_bytes, dtype=torch.uint8, device=self.device, pin_memory=self.pin_memory)

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        self.kv_buffer[int(index) // PAGE] = data_page.reshape(self.page_bytes)

    def get_page_buffer_meta(self, indices):
        raise NotImplementedError("NVFP4 SDSA host pool has no L3 storage path")

    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        return self.kv_buffer.data_ptr() % page_size_bytes == 0 and self.page_bytes % page_size_bytes == 0
