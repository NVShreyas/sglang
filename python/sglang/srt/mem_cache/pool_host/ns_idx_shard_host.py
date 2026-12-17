"""Host mirror of SHARDED index-key storage (SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_SHARD_STORE=1).

The host side stays whole (one row per KV page, shared across the TP ranks when SGLANG_OPT_NEMOTRON_SHORTCUT_HOST_SHARE=1), but each
rank's device buffer holds only the key pages it owns: owner(KV slot page) = page % world, local page = page // world.
So a rank backs up and loads only the pages it owns; the other ranks' pages come from their own transfers into the
same shared host rows (the write-through ack is MIN-reduced over the TP group before a node is published).
"""

from __future__ import annotations

import torch

from sglang.srt.mem_cache.pool_host.qsa import QSAIndexerPoolHost


class ShardedKeyRowsPoolHost(QSAIndexerPoolHost):
    def __init__(self, buffer_info, *, shard: tuple[int, int], dev2host: dict[int, int] | None = None, **kw):
        super().__init__(buffer_info, **kw)
        self.shard = shard
        # Mixed fp8/bf16 index pool (SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8_LAYERS_BF16): this host mirrors only some device layers, one buffer row each.
        # backup_from_device_all_layer walks the rows in order (= device_buffers order); the per-layer load gets a DEVICE layer id.
        self.dev2host = dev2host
        # The owner split here is by DEVICE page owner, not by host page (ns_host_share.owner_filter).
        self.ns_share = False

    def _own(self, host_indices, device_indices):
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

    def backup_from_device_all_layer(self, device_pool, host_indices, device_indices, io_backend):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        h, d = self._own(host_indices, device_indices)
        if h.numel():
            super().backup_from_device_all_layer(device_pool, h, d, io_backend)

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend, *, is_draft: bool = False
    ):
        if not self._has_transfer_indices(host_indices, device_indices):
            return
        h, d = self._own(host_indices, device_indices)
        if self.dev2host is not None and not is_draft:
            if layer_id not in self.dev2host:
                return
            layer_id = self.dev2host[layer_id]
        if h.numel():
            super().load_to_device_per_layer(device_pool, h, d, layer_id, io_backend, is_draft=is_draft)
