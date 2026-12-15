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
"""KV pool carrying the index keys that SDSA's indexer scores.

Every full-attention layer keeps one BF16 index key per KV slot, so a key's
cache row is its KV slot and its lifecycle rides the KV allocator and radix
tree. With a KV page of 64 tokens the cache reads as FlashInfer SDSA's
``[pages, 64, index_head_dim]`` key layout. HiCache offload carries the keys as
an INDEXER sidecar of the KV host pool, one 64-key page row per KV page. PD
transfer does not (create_sdsa_backend rejects it).

With ``--dcp-size > 1`` the keys are stored sharded over the
attention-TP ranks: rank r owns the key pages with ``page % world == r`` and keeps
them at local page ``page // world`` of a symmetric-memory buffer (plus one trash
page that absorbs the writes of keys another rank owns), so a rank holds 1/world of
the index keys. The sharded select reads only the owner's pages; the generic path
gathers the pages it needs from their owners (``gather_index_pages``).
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    IndexKeyBufferInfo,
    IndexKeyLayout,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.memory_pool import GB, HybridLinearKVPool, MambaPool
from sglang.srt.runtime_context import get_parallel

SDSA_INDEX_DTYPE = torch.bfloat16
# FlashInfer's SDSA indexer reads keys in pages of 64.
SDSA_INDEX_PAGE = 64


def kv_store_world() -> int:
    """Number of attention-TP ranks the K/V cache is stored over (1 = replicated)."""
    if get_parallel().dcp_size <= 1:
        return 1
    from sglang.srt.distributed.parallel_state import get_attn_tp_group

    return get_attn_tp_group().world_size


def sharded_kv_pool_size(size: int, world: int) -> int:
    """Token slots one rank stores when the K/V of ``size`` slots is sharded by page:
    ceil(pages / world) pages, where the pages include the pool's padding page. One more
    page of slots (the pool's own padding) follows them as the trash page."""
    pages = -(-(size + SDSA_INDEX_PAGE) // SDSA_INDEX_PAGE)
    return -(-pages // world) * SDSA_INDEX_PAGE


def idx_store_world() -> int:
    """Number of attention-TP ranks the index keys are stored over (1 = replicated)."""
    if get_parallel().dcp_size <= 1:
        return 1
    from sglang.srt.distributed.parallel_state import get_attn_tp_group

    return get_attn_tp_group().world_size


@triton.jit
def _store_keys_kernel(
    buf,
    src,
    loc,
    trash,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    PAGE: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per token: write its key to the local page if this rank owns the KV
    slot's page, else to the trash page."""
    r = tl.program_id(0)
    slot = tl.load(loc + r).to(tl.int64)
    pg = slot // PAGE
    off = slot % PAGE
    own = (pg % WORLD) == RANK
    dst = tl.where(own, (pg // WORLD) * PAGE + off, trash + off)
    c = tl.arange(0, BLOCK)
    m = c < DIM
    v = tl.load(src + r * DIM + c, mask=m)
    tl.store(buf + dst * DIM + c, v, mask=m)


@triton.jit
def _gather_pages_kernel(
    src_pages,
    peers,
    out,
    layer_off,
    WORLD: tl.constexpr,
    PAGE_ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One program per staged page: read the 64 keys of KV slot page `src_pages[i]`
    # from the rank that owns it.
    i = tl.program_id(0)
    pg = tl.load(src_pages + i).to(tl.int64)
    base = tl.load(peers + pg % WORLD)
    ptr = (base + layer_off + (pg // WORLD) * (PAGE_ELEMS * 2)).to(
        tl.pointer_type(tl.bfloat16)
    )
    offs = tl.arange(0, BLOCK)
    for s in tl.static_range(PAGE_ELEMS // BLOCK):
        v = tl.load(ptr + s * BLOCK + offs)
        tl.store(out + i.to(tl.int64) * PAGE_ELEMS + s * BLOCK + offs, v)


class SdsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid full/linear KV pool plus a per-slot SDSA index-key cache."""

    # (rank, world) when the index keys are sharded by KV slot page, else None.
    idx_shard = None
    # (rank, world) when the K/V is sharded by KV slot page, else None.
    kv_shard = None

    @staticmethod
    def sdsa_bytes_per_token(*, index_head_dim: int, num_layers: int) -> int:
        # Sharded storage: a rank keeps 1/world of the keys (pool sizing sees per-rank bytes).
        return (
            index_head_dim * SDSA_INDEX_DTYPE.itemsize * num_layers // idx_store_world()
        )

    def __init__(
        self,
        *,
        size: int,
        dtype: torch.dtype,
        page_size: int,
        head_num: int,
        head_dim: int,
        full_attention_layer_ids: List[int],
        device: str,
        mamba_pool: MambaPool,
        sdsa_index_head_dim: int,
        enable_memory_saver: bool = False,
        enable_kv_cache_copy: bool = False,
        start_layer: Optional[int] = None,
        full_kv_pool_class: Optional[type] = None,
        quant_method=None,
        post_capture_active: bool = False,
    ):
        if page_size % SDSA_INDEX_PAGE != 0:
            raise ValueError(
                f"SDSA needs a KV page size that is a multiple of {SDSA_INDEX_PAGE} "
                f"(FlashInfer's SDSA key pages), got {page_size}."
            )
        # super().__init__ sizes mem_usage through the overridden
        # get_kv_size_bytes, so the index buffers need a placeholder first.
        self.sdsa_index_k_buffer_pool: list[torch.Tensor] = []
        # (rank, world) when K/V is sharded by KV slot page, else None. Pages are owned
        # page % world and stored at local page page // world.
        self.kv_shard = None
        kv_size = size
        if kv_store_world() > 1:
            if post_capture_active:
                raise ValueError(
                    "--dcp-size > 1 needs a KV pool that is not sized after graph "
                    "capture."
                )
            from sglang.srt.distributed.parallel_state import get_attn_tp_group

            grp = get_attn_tp_group()
            self.kv_shard = (grp.rank_in_group, grp.world_size)
            # The pool's own padding page, after kv_size, is the trash page that absorbs
            # the writes of tokens another rank owns.
            kv_size = sharded_kv_pool_size(size, grp.world_size)
            self.kv_trash_slot = kv_size
        super().__init__(
            size=kv_size,
            dtype=dtype,
            page_size=page_size,
            head_num=head_num,
            head_dim=head_dim,
            full_attention_layer_ids=full_attention_layer_ids,
            device=device,
            mamba_pool=mamba_pool,
            enable_memory_saver=enable_memory_saver,
            enable_kv_cache_copy=enable_kv_cache_copy,
            use_mla=False,
            start_layer=start_layer,
            full_kv_pool_class=full_kv_pool_class,
            quant_method=quant_method,
            post_capture_active=post_capture_active,
        )
        # The slot space of the allocator; sharded K/V buffers hold kv_size (+ trash) slots.
        self.size = size
        self.sdsa_index_head_dim = sdsa_index_head_dim
        # Same slot space as the KV buffers (slot 0 is the padding slot).
        num_slots = size + page_size
        # (rank, world) when the keys are sharded by KV slot page, else None.
        self.idx_shard = None
        n_buf_slots = num_slots
        if idx_store_world() > 1:
            from sglang.srt.distributed.parallel_state import get_attn_tp_group

            grp = get_attn_tp_group()
            self.idx_shard = (grp.rank_in_group, grp.world_size)
            self._idx_group = grp.device_group
            pages = -(-num_slots // SDSA_INDEX_PAGE)
            # +1: the trash page that absorbs the writes of keys another rank owns.
            n_buf_slots = (-(-pages // grp.world_size) + 1) * SDSA_INDEX_PAGE
        allocation_pool = self.full_kv_pool
        with (
            allocation_pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(allocation_pool.custom_mem_pool)
                if allocation_pool.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            shape = (len(full_attention_layer_ids), n_buf_slots, sdsa_index_head_dim)
            if self.idx_shard is None:
                self.sdsa_index_k_flat = torch.zeros(
                    shape, dtype=SDSA_INDEX_DTYPE, device=device
                )
            else:
                # Symmetric memory: other ranks' pages are read with plain P2P loads.
                import torch.distributed._symmetric_memory as symm_mem

                self.sdsa_index_k_flat = symm_mem.empty(
                    *shape, dtype=SDSA_INDEX_DTYPE, device=device
                )
                self.sdsa_index_k_flat.zero_()
                hdl = symm_mem.rendezvous(self.sdsa_index_k_flat, group=self._idx_group)
                self._idx_hdl = hdl
                self.idx_peers = torch.tensor(
                    list(hdl.buffer_ptrs), dtype=torch.int64, device=device
                )
                self.idx_layer_stride_bytes = (
                    n_buf_slots * sdsa_index_head_dim * SDSA_INDEX_DTYPE.itemsize
                )
                self.idx_trash_slot = n_buf_slots - SDSA_INDEX_PAGE
        self.sdsa_index_k_buffer_pool = list(self.sdsa_index_k_flat.unbind(0))
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB
        if self.kv_shard is not None:
            # The host mirror is whole: it is sized, and indexed, by the allocator's slots.
            kv_pool = self.full_kv_pool
            kv_pool.kv_shard = self.kv_shard
            kv_pool.host_capacity_tokens = size
            kv_pool.host_capacity_bytes = (
                sum(kv_pool.get_kv_size_bytes()) * (self.kv_shard[1])
            )

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        # The copy is indexed by global slots, which are other ranks' pages here.
        if self.kv_shard is not None:
            raise NotImplementedError(
                "Retraction CPU backup is not supported with sharded K/V storage."
            )
        return super().get_cpu_copy(indices, mamba_indices, req_pool_index)

    def load_cpu_copy(
        self, cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        if self.kv_shard is not None:
            raise NotImplementedError(
                "Retraction CPU backup is not supported with sharded K/V storage."
            )
        return super().load_cpu_copy(cache_cpu, indices, mamba_indices, req_pool_index)

    def kv_local_loc(self, loc: torch.Tensor) -> torch.Tensor:
        """Sharded K/V: global KV slots to this rank's local slots; the slots of pages
        another rank owns go to the trash page."""
        rank, world = self.kv_shard
        loc = loc.long()
        page = loc // SDSA_INDEX_PAGE
        offset = loc % SDSA_INDEX_PAGE
        local = (page // world) * SDSA_INDEX_PAGE + offset
        return torch.where(page % world == rank, local, self.kv_trash_slot + offset)

    def get_device_pool_infos(self) -> tuple[DevicePoolInfo, ...]:
        # Full KV is supplied by full_kv_pool. The index keys ride its slots and
        # page rows, one key per token (compress_ratio 1), as [slots, 1, dim] rows.
        return (
            DevicePoolInfo(
                pool_name=PoolName.INDEXER,
                indices_from_pool=PoolName.KV,
                layer_ids=tuple(self.full_attention_layer_id_mapping),
                buffer_info=IndexKeyBufferInfo(
                    page_size=self.page_size,
                    compress_ratio=1,
                    key_layout=IndexKeyLayout.KEY_ROWS,
                    buffers=tuple(
                        b.unsqueeze(1) for b in self.sdsa_index_k_buffer_pool
                    ),
                ),
            ),
        )

    def gather_index_pages(
        self, layer_id: int, src_pages: torch.Tensor, out: torch.Tensor
    ) -> None:
        """Sharded storage: ``out[i]`` = the 64 keys of KV slot page ``src_pages[i]`` (int32
        global page ids), read P2P from the owner. Collective (barrier): every rank must call
        it for the same layer, after its own writes of that layer."""
        self._wait_for_layer(layer_id)
        idx = self._transfer_full_attention_id(layer_id)
        self._idx_hdl.barrier()
        n = src_pages.numel()
        if n:
            _gather_pages_kernel[(n,)](
                src_pages,
                self.idx_peers,
                out,
                idx * self.idx_layer_stride_bytes,
                WORLD=self.idx_shard[1],
                PAGE_ELEMS=SDSA_INDEX_PAGE * self.sdsa_index_head_dim,
                BLOCK=2048,
                num_warps=4,
            )

    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        """``[num_slots, index_head_dim]``, indexed by KV slot."""
        self._wait_for_layer(layer_id)
        return self.sdsa_index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]

    def set_index_k_buffer(
        self, layer_id: int, loc: torch.Tensor, index_k: torch.Tensor
    ) -> None:
        buffer = self.sdsa_index_k_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]
        if self.idx_shard is not None:
            rank, world = self.idx_shard
            if (
                index_k.dtype == buffer.dtype
                and index_k.is_contiguous()
                and loc.is_contiguous()
                and index_k.numel() == loc.numel() * buffer.shape[-1]
            ):
                dim = buffer.shape[-1]
                _store_keys_kernel[(loc.numel(),)](
                    buffer,
                    index_k,
                    loc,
                    int(self.idx_trash_slot),
                    RANK=rank,
                    WORLD=world,
                    PAGE=SDSA_INDEX_PAGE,
                    DIM=dim,
                    BLOCK=triton.next_power_of_2(dim),
                    num_warps=1,
                )
                return
            loc = loc.long()
            pg = loc // SDSA_INDEX_PAGE
            local = (pg // world) * SDSA_INDEX_PAGE + loc % SDSA_INDEX_PAGE
            loc = torch.where(
                (pg % world) == rank, local, self.idx_trash_slot + loc % SDSA_INDEX_PAGE
            )
            buffer[loc] = index_k.to(buffer.dtype)
            return
        buffer[loc.long()] = index_k.to(buffer.dtype)

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        index_size = sum(
            t.numel() * t.element_size() for t in self.sdsa_index_k_buffer_pool
        )
        return k_size + index_size, v_size
