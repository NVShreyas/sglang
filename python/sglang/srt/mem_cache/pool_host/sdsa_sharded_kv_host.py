"""Host mirror of sharded SDSA K/V storage (--dcp-size > 1).

The host pool stays whole (one row per KV page), but each rank's device K/V buffers
hold only the pages it owns: owner(KV slot page) = page % world, local device page =
page // world. A rank therefore backs up and loads only the pages it owns, with its
device slots rewritten to local slots; its host rows of other ranks' pages stay unused.

A packed MTP draft layer keeps replicated device K/V on global slots: it is moved
whole, with the unfiltered indices. When the host buffer is shared by the ranks
(--hicache-share-host-pool) the target pages are written by their owners into the one
buffer and each rank loads its own pages back; the draft layers hold the same bytes on
every rank, so each draft page is written by the rank with host page % world == rank.
"""

from __future__ import annotations

import torch

from sglang.kernels.ops.kvcache.hicache import (
    transfer_hicache_all_layer as jit_transfer_hicache_all_layer,
)
from sglang.srt.mem_cache.pool_host.shared import split_by_page_owner


def make_sharded_kv_host_cls(base: type) -> type:
    class ShardedKVPoolHost(base):
        # Each rank moves only the target pages it owns, so a shared host buffer
        # needs no second owner split on top.
        splits_pages_by_owner = True

        def __init__(self, *args, shard: tuple[int, int], **kwargs):
            super().__init__(*args, **kwargs)
            self.shard = shard
            if self.layout != "page_first":
                raise NotImplementedError(
                    f"Sharded K/V storage needs the page_first host layout, got {self.layout}."
                )

        def _own(
            self, host_indices: torch.Tensor, device_indices: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """The page-aligned (host, device) slot pairs this rank owns, with the
            device slots rewritten to the rank's local pages."""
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

        def _backup_layers(self, lo, hi, host_indices, device_indices):
            if not self.can_use_jit or self.device_rows_packed:
                raise NotImplementedError(
                    "Sharded K/V storage needs the JIT HiCache kernels and unpacked device rows."
                )
            jit_transfer_hicache_all_layer(
                page_size=self.page_size,
                k_ptr_dst=self.k_data_ptrs[lo:hi],
                v_ptr_dst=self.v_data_ptrs[lo:hi],
                indices_dst=host_indices.to(device_indices.device),
                k_ptr_src=self.device_k_data_ptrs[lo:hi],
                v_ptr_src=self.device_v_data_ptrs[lo:hi],
                indices_src=device_indices,
                kv_cache_dst_stride_bytes=self.layout_dim,
                kv_cache_src_stride_bytes=self.device_row_stride_bytes,
                element_size=self.element_dim * self.dtype.itemsize,
            )

        def backup_from_device_all_layer(
            self, device_pool, host_indices, device_indices, io_backend
        ):
            if io_backend != "kernel":
                raise NotImplementedError(
                    "Sharded K/V storage needs --hicache-io-backend kernel."
                )
            if host_indices.numel() == 0:
                return
            target = self.target_layer_num
            h, d = self._own(host_indices, device_indices)
            if h.numel():
                self._backup_layers(0, target, h, d)
            if self.layer_num > target:
                dh, dd = host_indices, device_indices
                if self.shares_host_buffer:
                    rank, world = self.shard
                    dh, dd = split_by_page_owner(
                        dh, dd, page_size=self.page_size, rank=rank, size=world
                    )
                if dh.numel():
                    self._backup_layers(target, self.layer_num, dh, dd)

        def load_to_device_per_layer(
            self,
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            *,
            is_draft: bool = False,
        ):
            if is_draft or layer_id >= self.target_layer_num:
                return super().load_to_device_per_layer(
                    device_pool,
                    host_indices,
                    device_indices,
                    layer_id,
                    io_backend,
                    is_draft=is_draft,
                )
            if host_indices.numel() == 0:
                return
            h, d = self._own(host_indices, device_indices)
            if h.numel():
                super().load_to_device_per_layer(
                    device_pool, h, d, layer_id, io_backend, is_draft=is_draft
                )

    ShardedKVPoolHost.__name__ = "Sharded" + base.__name__
    return ShardedKVPoolHost
