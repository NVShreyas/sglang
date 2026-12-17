"""Host mirror of SHARDED K/V storage (SGLANG_OPT_NEMOTRON_SHORTCUT_DCP=1).

The host KV pool stays whole (one row per KV page, shared by the TP ranks with SGLANG_OPT_NEMOTRON_SHORTCUT_HOST_SHARE=1), but each rank's
device K/V buffers hold only the pages it owns: owner(KV slot page) = page % world, local page = page // world. So for
the 12 target layers a rank backs up and loads only its own pages (its device slots remapped to local slots); the other
ranks fill the rest of the shared host rows (the write-through ack is MIN-reduced over the TP group before a node is
published). The packed MTP draft layer keeps replicated K/V unless SGLANG_OPT_NEMOTRON_SHORTCUT_DCP_DRAFT=1 (then it follows the target rule
exactly): replicated, it is moved with global slots, split by host page owner on write and loaded whole by every rank.
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer as jit_transfer_hicache_all_layer,
)


def make_sharded_kv_host_cls(base: type) -> type:
    class ShardedKVPoolHost(base):
        # l2_transfer / ns_host_share.owner_filter must not apply the host-page split to the target layers.
        dcp_own_filter = True

        def __init__(self, *a, shard: tuple[int, int], **kw):
            super().__init__(*a, **kw)
            self.shard = shard
            from sglang.srt.mem_cache.ns_draft_dcp import draft_dcp_enabled

            self.draft_sharded = draft_dcp_enabled()
            if self.layout != "page_first":
                raise NotImplementedError(f"SGLANG_OPT_NEMOTRON_SHORTCUT_DCP host pool needs the page_first layout, got {self.layout}")

        def _own(self, host_indices, device_indices):
            """Pages this rank owns on the device: (host indices, LOCAL device slots)."""
            rank, world = self.shard
            ps = self.page_size
            d = device_indices.reshape(-1, ps)
            h = host_indices.reshape(-1, ps)
            pg = d[:, 0] // ps
            own = (pg % world) == rank
            local = (pg // world)[own]
            off = torch.arange(ps, dtype=local.dtype, device=local.device)
            d_out = (local[:, None] * ps + off).reshape(-1)
            h_out = h[own.to(h.device)].reshape(-1)
            return h_out, d_out

        def _host_owner(self, host_indices, device_indices):
            """Draft layer (replicated device K/V): one writer per host page, as ns_host_share.owner_filter."""
            from sglang.srt.mem_cache.ns_host_share import _group

            rank, size, _ = _group()
            mask = ((host_indices // self.page_size) % size) == rank
            return host_indices[mask], device_indices[mask.to(device_indices.device)]

        def _d2h(self, lo, hi, h, d):
            jit_transfer_hicache_all_layer(
                page_size=self.page_size,
                k_ptr_dst=self.k_data_ptrs[lo:hi],
                v_ptr_dst=self.v_data_ptrs[lo:hi],
                indices_dst=h.to(d.device),
                k_ptr_src=self.device_k_data_ptrs[lo:hi],
                v_ptr_src=self.device_v_data_ptrs[lo:hi],
                indices_src=d,
                kv_cache_dst_stride_bytes=self.layout_dim,
                kv_cache_src_stride_bytes=self.device_row_stride_bytes,
                element_size=self.element_dim * self.dtype.itemsize,
            )

        def backup_from_device_all_layer(self, device_pool, host_indices, device_indices, io_backend):
            if io_backend != "kernel":
                raise NotImplementedError("SGLANG_OPT_NEMOTRON_SHORTCUT_DCP host pool needs --hicache-io-backend kernel")
            if host_indices.numel() == 0:
                return
            nt = self.target_layer_num
            h, d = self._own(host_indices, device_indices)
            if self.draft_sharded:
                # SGLANG_OPT_NEMOTRON_SHORTCUT_DCP_DRAFT: the draft layer's device K/V is sharded by the same page owner rule.
                if h.numel():
                    self._d2h(0, self.layer_num, h, d)
                return
            if h.numel():
                self._d2h(0, nt, h, d)
            if self.layer_num > nt:
                h2, d2 = self._host_owner(host_indices, device_indices)
                if h2.numel():
                    self._d2h(nt, self.layer_num, h2, d2)

        def load_to_device_per_layer(
            self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft: bool = False
        ):
            if (is_draft or layer_id >= self.target_layer_num) and not self.draft_sharded:
                return super().load_to_device_per_layer(
                    device_pool, host_indices, device_indices, layer_id, io_backend, is_draft=is_draft
                )
            if host_indices.numel() == 0:
                return
            h, d = self._own(host_indices, device_indices)
            if h.numel():
                super().load_to_device_per_layer(device_pool, h, d, layer_id, io_backend, is_draft=is_draft)

    ShardedKVPoolHost.__name__ = "Sharded" + base.__name__
    return ShardedKVPoolHost
