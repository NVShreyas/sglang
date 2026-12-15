# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MTP draft layer K/V sharded like the target layers (``--dcp-size > 1``).

The draft's one dense attention layer keeps K/V only for the KV-slot pages the rank owns
(owner = ``page % world``, local page = ``page // world``; writes of tokens another rank
owns go to a trash page), the rule ``SdsaTokenToKVPool`` uses for the target layers.
Reads:

* Draft rows with one query token each (``draft_extend_v2`` rows, and the decode steps of
  a multi-step draft, one row per request):
  the dense decode kernel on the owned pages, then the (o, lse) exchange and combine of
  the target layers (``DcpExchange.attend_dense``, an arena of its own).
* Draft prefill extends (eager): the pages of the whole batch are gathered from their
  owners with P2P loads (the K/V buffers are symmetric memory) into a staging buffer and
  the unchanged dense kernel runs on it, so the result equals the replicated draft's.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.memory_pool import GB, HybridLinearKVPool, MHATokenToKVPool
from sglang.srt.mem_cache.sdsa_kv_pool import (
    SDSA_INDEX_PAGE,
    kv_store_world,
    sharded_kv_pool_size,
)

PAGE = SDSA_INDEX_PAGE


def draft_kv_store_world() -> int:
    """Number of attention-TP ranks the draft layer's K/V is stored over (1 = replicated):
    the draft follows the target."""
    return kv_store_world()


def make_symm_mha_cls(group):
    """An MHATokenToKVPool whose fused per-layer [2, rows, heads, dim] K/V buffer is
    symmetric memory, so other ranks can read its pages with P2P loads."""

    class SymmMHATokenToKVPool(MHATokenToKVPool):
        symm_group = group

        def _create_buffers_normal(self):
            import torch.distributed._symmetric_memory as symm_mem

            k_shape, v_shape = self._kv_buffer_shapes()
            if k_shape != v_shape or self.use_hnd or self.kv_cache_layout != "nhd":
                raise ValueError(
                    "Sharded draft K/V storage needs the NHD layout and equal K and V shapes."
                )
            rows = k_shape[0]
            assert rows % self.page_size == 0
            fused, self.symm_hdl = [], []
            with self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
                with (
                    torch.cuda.use_mem_pool(self.custom_mem_pool)
                    if self.enable_custom_mem_pool
                    else nullcontext()
                ):
                    for _ in range(self.layer_num):
                        buf = symm_mem.empty(
                            (2, rows, *k_shape[1:]),
                            dtype=self.store_dtype,
                            device=self.device,
                        )
                        buf.zero_()
                        self.symm_hdl.append(
                            symm_mem.rendezvous(buf, group=self.symm_group)
                        )
                        fused.append(buf)
            self.k_buffer = [buf[0] for buf in fused]
            self.v_buffer = [buf[1] for buf in fused]
            self._kv_fused, self._kv_rows = fused, rows

    return SymmMHATokenToKVPool


class SdsaShardedDraftKVPool(HybridLinearKVPool):
    """The MTP draft's hybrid KV pool with its (single) attention layer's K/V sharded by
    page owner."""

    def __init__(
        self,
        *,
        size: int,
        page_size: int,
        full_kv_pool_class: Optional[type] = None,
        **kwargs,
    ):
        from sglang.srt.distributed.parallel_state import get_attn_tp_group
        from sglang.srt.layers.attention import sdsa_decode_select as select
        from sglang.srt.layers.attention.sdsa_dcp import HEAD_DIM, DcpExchange

        group = get_attn_tp_group()
        world = group.world_size
        if (
            kwargs.get("use_mla")
            or kwargs.get("quant_method") is not None
            or kwargs.get("post_capture_active")
        ):
            raise ValueError(
                "--dcp-size > 1 supports the plain MHA FP8 draft pool only."
            )
        if kwargs["head_dim"] != HEAD_DIM:
            raise ValueError(
                f"--dcp-size > 1 needs a draft head dimension of {HEAD_DIM}."
            )
        self.kv_shard = (group.rank_in_group, world)
        kv_size = sharded_kv_pool_size(size, world)
        self.kv_trash_slot = kv_size
        super().__init__(
            size=kv_size,
            page_size=page_size,
            full_kv_pool_class=make_symm_mha_cls(group.device_group),
            **kwargs,
        )
        # The allocator's slot space; the K/V buffers hold kv_size (+ trash) slots.
        self.size = size
        pool = self.full_kv_pool
        k_bytes, v_bytes = pool.get_kv_size_bytes()
        self.mem_usage = (k_bytes + v_bytes) / GB
        # The host mirror stays whole: sized, and indexed, by the allocator's slots.
        pool.kv_shard = self.kv_shard
        pool.host_capacity_tokens = size
        pool.host_capacity_bytes = int((k_bytes + v_bytes) * world)
        # Base pointers of the fused K/V buffer of the one draft layer, in rank order.
        handle = pool.symm_hdl[0]
        self._handle = handle
        self.symm_peers = torch.tensor(
            list(handle.buffer_ptrs), dtype=torch.int64, device=pool.device
        )
        self.symm_v_offset = int(
            pool.v_buffer[0].data_ptr() - pool.k_buffer[0].data_ptr()
        )
        self.symm_page_i32 = (
            PAGE
            * int(pool.head_num)
            * int(pool.head_dim)
            * pool.store_dtype.itemsize
            // 4
        )
        # Exchange for the draft rows (one layer, an arena of its own). Created and
        # compiled now: it is collective and cannot happen during a graph capture.
        self.exchange = DcpExchange(
            group.device_group,
            group.rank_in_group,
            world,
            1,
            4,
            pool.device,
            select.SHARDED_MAX_ROWS,
        )
        self.exchange.warm_dense()

    # Global-slot copies (retraction CPU backup, slot moves) would touch other ranks'
    # pages: refuse instead of corrupting them.
    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        raise NotImplementedError(
            "Retraction CPU backup is not supported with sharded draft K/V storage."
        )

    def load_cpu_copy(
        self, cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        raise NotImplementedError(
            "Retraction CPU backup is not supported with sharded draft K/V storage."
        )

    def move_kv_cache(self, tgt_loc, src_loc):
        raise NotImplementedError(
            "Slot moves are not supported with sharded draft K/V storage "
            "(use --speculative-eagle-topk 1)."
        )

    def kv_local_loc(self, loc: torch.Tensor) -> torch.Tensor:
        """Global KV slots to this rank's local slots; the slots of pages another rank
        owns go to the trash page."""
        rank, world = self.kv_shard
        loc = loc.long()
        page = loc // PAGE
        offset = loc % PAGE
        local = (page // world) * PAGE + offset
        return torch.where(page % world == rank, local, self.kv_trash_slot + offset)

    def stage_pages(self, page_table: torch.Tensor, seq_lens_cpu: list, page_size: int):
        """Collective (barrier). Gathers every page of every request from its owner.
        Returns (k_stage, v_stage, staged page table int32 [bs, W]); the staged buffers
        are shaped like the pool's raw K/V rows ([pages * 64, heads, dim]), so the dense
        kernels run on them unchanged."""
        from sglang.srt.layers.attention.sdsa_dcp import _stage_pages

        pool = self.full_kv_pool
        bs, width = page_table.shape
        device = page_table.device
        num_pages = torch.tensor(
            [-(-int(n) // PAGE) for n in seq_lens_cpu[:bs]],
            dtype=torch.int64,
            device=device,
        )
        arange = torch.arange(width, device=device)
        mask = arange[None, :] < num_pages[:, None]
        src = page_table[mask].to(torch.int32).contiguous()
        offsets = torch.cumsum(num_pages, 0) - num_pages
        staged_table = torch.where(
            mask,
            offsets[:, None] + arange[None, :],
            torch.zeros_like(mask, dtype=torch.int64),
        ).to(torch.int32)
        n = int(src.numel())
        k = torch.empty(
            max(n, 1) * PAGE,
            pool.head_num,
            pool.head_dim,
            dtype=pool.store_dtype,
            device=pool.device,
        )
        v = torch.empty_like(k)
        self._handle.barrier()  # every rank's own writes of this forward are visible
        if n:
            _stage_pages[(n,)](
                src,
                self.symm_peers,
                k.view(torch.int32),
                v.view(torch.int32),
                self.symm_v_offset,
                LG=self.kv_shard[1].bit_length() - 1,
                G=self.kv_shard[1],
                PAGE_I32=self.symm_page_i32,
                num_warps=8,
            )
        return k, v, staged_table
