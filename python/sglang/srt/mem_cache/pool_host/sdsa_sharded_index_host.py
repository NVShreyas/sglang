"""Host mirror of sharded SDSA index-key storage (--dcp-size > 1).

The host side stays whole (one row per KV page), but each rank's device buffer holds only
the key pages it owns: owner(KV slot page) = page % world, local device page = page // world.
A rank therefore backs up and loads only the pages it owns; the other ranks' pages come from
their own transfers into the same host rows. With a shared host buffer (--hicache-share-host-pool)
those rows are one buffer for all ranks and the owner is the same device page owner as for the
K/V shards, so a page's K/V rows and key row are always written by the same rank.
"""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.pool_host.qsa import QSAIndexerPoolHost


class ShardedKeyRowsPoolHost(QSAIndexerPoolHost):
    splits_pages_by_owner = True

    def __init__(self, buffer_info, *, shard: tuple[int, int], **kwargs):
        super().__init__(buffer_info, **kwargs)
        self.shard = shard

    def _own(
        self, host_indices: torch.Tensor, device_indices: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The page-aligned (host, device) slot pairs this rank owns, with the device
        slots rewritten to the rank's local pages."""
        rank, world = self.shard
        ps = self.slot_page_size
        d = device_indices.reshape(-1, ps)
        h = host_indices.reshape(-1, ps)
        pg = d[:, 0] // ps
        own = (pg % world) == rank
        local = (pg // world)[own]
        off = torch.arange(ps, dtype=local.dtype, device=local.device)
        d_out = (local[:, None] * ps + off).reshape(-1)
        h_out = h[own.to(h.device)].reshape(-1)
        return h_out, d_out

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        h, d = self._own(host_indices, device_indices)
        if h.numel():
            super().backup_from_device_all_layer(device_pool, h, d, io_backend)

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
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        h, d = self._own(host_indices, device_indices)
        if h.numel():
            super().load_to_device_per_layer(
                device_pool, h, d, layer_id, io_backend, is_draft=is_draft
            )
