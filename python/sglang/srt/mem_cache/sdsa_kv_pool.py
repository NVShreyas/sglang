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
"""

from __future__ import annotations

import os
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

SDSA_INDEX_DTYPE = torch.bfloat16
# SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8=1 (default off; needs IDX_SHARD_STORE): index keys stored as e4m3 + per-token fp32 scale (storage only, Q4),
# one 8448 B page row per 64 keys = 132 B/token instead of 256 B . Off = the unmodified layout, byte for byte.
from sglang.srt.layers.attention.ns_idx_fp8 import NEMOTRON_SHORTCUT_IDX_FP8, PAGE_BYTES as FP8_PAGE_BYTES
# SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_NVFP4=1 (needs IDX_SHARD_STORE; supersedes the FP8 mix): index keys as NVFP4 (E2M1 + E4M3 scale per 16), 4608 B per 64-key page
# = 72 B/token, one pool for all index layers; q is quantized the same way (FlashInfer SDSA format).
from sglang.srt.layers.attention.ns_idx_nvfp4 import NEMOTRON_SHORTCUT_IDX_NVFP4, PAGE_BYTES as NVFP4_PAGE_BYTES
# FlashInfer's SDSA indexer reads keys in pages of 64.
SDSA_INDEX_PAGE = 64


def idx_bf16_layers() -> tuple[int, ...]:
    """SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8_LAYERS_BF16="13,17" (default empty): model layer ids whose index keys stay bf16 while the others are fp8
    (only with SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8=1; accuracy fallback). Empty = every layer fp8, byte for byte the all-fp8 pool."""
    if not NEMOTRON_SHORTCUT_IDX_FP8:
        return ()
    return tuple(sorted({int(x) for x in os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8_LAYERS_BF16", "").replace(" ", "").split(",") if x}))

# INDEX_STORE_FUSE (SGLANG_OPT_NEMOTRON_SHORTCUT_INDEX_STORE_FUSE bitmask): 1 = one Triton launch for the sharded index-key store (replaces ~12 torch index-math
# kernels + index_put per sparse layer), 2 = prep_shard_store as one kernel (sdsa_decode_select.py).
NEMOTRON_SHORTCUT_INDEX_STORE_FUSE = int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_INDEX_STORE_FUSE", "0"))


@triton.jit
def _ns_idx_store_kernel(buf, src, loc, trash, RANK: tl.constexpr, WORLD: tl.constexpr, PAGE: tl.constexpr,
                         DIM: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    l = tl.load(loc + r).to(tl.int64)
    pg = l // PAGE
    off = l % PAGE
    own = (pg % WORLD) == RANK
    dst = tl.where(own, (pg // WORLD) * PAGE + off, trash + off)
    c = tl.arange(0, BLOCK)
    m = c < DIM
    v = tl.load(src + r * DIM + c, mask=m)
    tl.store(buf + dst * DIM + c, v, mask=m)
# Opt-in (SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_SHARD_STORE=1, needs SGLANG_SDSA_SHARDED_INDEXER + DECODE_SELECT): each attention-TP rank
# stores only the index-key pages it owns, owner(KV slot) = (slot // 64) % world.
IDX_SHARD_STORE = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_SHARD_STORE", "0") == "1"


# Opt-in (SGLANG_OPT_NEMOTRON_SHORTCUT_DCP=1, needs IDX_SHARD_STORE): K/V is sharded the same way (owner(KV slot) = (slot // 64) % world), so a
# rank stores K/V only for the pages it owns; decode/verify/extend attend each rank's owned tokens and combine (sdsa_dcp.py).
DCP = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_DCP", "0") == "1"


def idx_layer_maps(layer_ids) -> tuple[list[int], list[int]]:
    """Per index layer: its pool (0 = main pool, fp8 under IDX_FP8; 1 = the small bf16 pool of idx_bf16_layers()) and its row in that pool."""
    layer_ids = list(layer_ids)
    bf16_ids = set(idx_bf16_layers())
    unknown = bf16_ids - set(layer_ids)
    if unknown:
        raise ValueError(f"SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8_LAYERS_BF16 {sorted(unknown)} are not index layers {layer_ids}")
    pool = [1 if l in bf16_ids else 0 for l in layer_ids]
    return pool, [pool[:i].count(pool[i]) for i in range(len(pool))]


def kv_shard_world() -> int:
    """Number of ranks the K/V storage is sharded over (1 = replicated)."""
    if not DCP:
        return 1
    from sglang.srt.distributed.parallel_state import get_attn_tp_group

    return get_attn_tp_group().world_size


def idx_store_world() -> int:
    """Number of ranks the index-key storage is sharded over (1 = replicated)."""
    if not IDX_SHARD_STORE:
        return 1
    from sglang.srt.distributed.parallel_state import get_attn_tp_group

    return get_attn_tp_group().world_size


@triton.jit
def _gather_pages_kernel(src_pages, peers, out, layer_off, WORLD: tl.constexpr, PAGE_ELEMS: tl.constexpr,
                         BLOCK: tl.constexpr):
    # One program per staged page: read the 64 keys of KV slot page `src_pages[i]` from the rank that owns it.
    i = tl.program_id(0)
    pg = tl.load(src_pages + i).to(tl.int64)
    base = tl.load(peers + pg % WORLD)
    ptr = (base + layer_off + (pg // WORLD) * (PAGE_ELEMS * 2)).to(tl.pointer_type(tl.bfloat16))
    offs = tl.arange(0, BLOCK)
    for s in tl.static_range(PAGE_ELEMS // BLOCK):
        v = tl.load(ptr + s * BLOCK + offs)
        tl.store(out + i.to(tl.int64) * PAGE_ELEMS + s * BLOCK + offs, v)


class SdsaTokenToKVPool(HybridLinearKVPool):
    """Hybrid full/linear KV pool plus a per-slot SDSA index-key cache."""

    @staticmethod
    def sdsa_bytes_per_token(*, index_head_dim: int, num_layers: int) -> int:
        # Sharded storage: a rank keeps 1/world of the keys (pool sizing sees the per-rank bytes).
        if NEMOTRON_SHORTCUT_IDX_NVFP4:
            return (NVFP4_PAGE_BYTES // SDSA_INDEX_PAGE) * num_layers // idx_store_world()
        if NEMOTRON_SHORTCUT_IDX_FP8:
            n_bf16 = len(idx_bf16_layers())
            per_tok = (FP8_PAGE_BYTES // SDSA_INDEX_PAGE) * (num_layers - n_bf16) + index_head_dim * SDSA_INDEX_DTYPE.itemsize * n_bf16
            return per_tok // idx_store_world()
        return index_head_dim * SDSA_INDEX_DTYPE.itemsize * num_layers // idx_store_world()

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
        # (rank, world) when K/V is sharded by slot page (SGLANG_OPT_NEMOTRON_SHORTCUT_DCP), else None.
        self.kv_shard = None
        kv_size = size
        if DCP:
            from sglang.srt.distributed.parallel_state import get_attn_tp_group

            grp = get_attn_tp_group()
            if grp.world_size > 1:
                if not IDX_SHARD_STORE:
                    raise ValueError("SGLANG_OPT_NEMOTRON_SHORTCUT_DCP=1 needs SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_SHARD_STORE=1")
                if page_size != SDSA_INDEX_PAGE or post_capture_active:
                    raise ValueError("SGLANG_OPT_NEMOTRON_SHORTCUT_DCP=1 needs --page-size 64 and no post-capture KV sizing")
                self.kv_shard = (grp.rank_in_group, grp.world_size)
                # Pages are owned page % world; local page = page // world. The pool holds ceil(pages / world) pages
                # (+ the pool's own padding page, which becomes the trash page that absorbs other ranks' writes).
                pages = -(-(size + page_size) // SDSA_INDEX_PAGE)
                kv_size = -(-pages // grp.world_size) * SDSA_INDEX_PAGE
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
        self.size = size  # slot space of the allocator; the K/V buffers hold kv_size (+ trash) slots when sharded
        self.sdsa_index_head_dim = sdsa_index_head_dim
        # Same slot space as the KV buffers (slot 0 is the padding slot).
        num_slots = size + page_size
        # (rank, world) when the keys are sharded by slot page, else None.
        self.idx_shard = None
        n_buf_slots = num_slots
        if IDX_SHARD_STORE:
            from sglang.srt.distributed.parallel_state import get_attn_tp_group

            grp = get_attn_tp_group()
            if grp.world_size > 1:
                self.idx_shard = (grp.rank_in_group, grp.world_size)
                self._idx_group = grp.device_group
                pages = -(-num_slots // SDSA_INDEX_PAGE)
                # +1: trash page that absorbs the writes of keys another rank owns.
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
            # Mixed pools (SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8_LAYERS_BF16): per index layer, (pool, row in that pool); pool 0 = fp8, 1 = bf16.
            self._idx_layer_pool, self._idx_layer_row = idx_layer_maps(full_attention_layer_ids)
            n_fp8 = self._idx_layer_pool.count(0)
            n_bf16 = self._idx_layer_pool.count(1)
            self.sdsa_index_k_flat_bf16 = None
            if NEMOTRON_SHORTCUT_IDX_NVFP4:
                # attention TP == 1 (attention DP, DEP4): the keys are local and unsharded (idx_shard stays None).
                if sdsa_index_head_dim != 128 or (self.idx_shard is None and IDX_SHARD_STORE):
                    raise ValueError("SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_NVFP4=1 needs index head dim 128 and, with SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_SHARD_STORE=1, attention TP > 1")
                shape = (n_fp8, n_buf_slots // SDSA_INDEX_PAGE, NVFP4_PAGE_BYTES)
            elif NEMOTRON_SHORTCUT_IDX_FP8:
                if self.idx_shard is None or sdsa_index_head_dim != 128:
                    raise ValueError("SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8=1 needs SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_SHARD_STORE=1 (attention TP > 1) and index head dim 128")
                shape = (n_fp8, n_buf_slots // SDSA_INDEX_PAGE, FP8_PAGE_BYTES)
            if self.idx_shard is None:
                self.sdsa_index_k_flat = torch.zeros(shape, dtype=torch.uint8 if NEMOTRON_SHORTCUT_IDX_NVFP4 else SDSA_INDEX_DTYPE, device=device)
                if NEMOTRON_SHORTCUT_IDX_NVFP4:
                    # Local NVFP4 keys: the extend staging gather reads this one rank's own buffer (world 1, no barrier, no trash page).
                    self.idx_peers = torch.tensor([self.sdsa_index_k_flat.data_ptr()], dtype=torch.int64, device=device)
                    self.idx_layer_stride_bytes = (n_buf_slots // SDSA_INDEX_PAGE) * NVFP4_PAGE_BYTES
            else:
                # Symmetric memory: the extend path gathers the pages other ranks own with plain P2P loads.
                import torch.distributed._symmetric_memory as symm_mem

                self.sdsa_index_k_flat = symm_mem.empty(*shape, dtype=torch.uint8 if (NEMOTRON_SHORTCUT_IDX_FP8 or NEMOTRON_SHORTCUT_IDX_NVFP4) else SDSA_INDEX_DTYPE, device=device)
                self.sdsa_index_k_flat.zero_()
                self._idx_hdl = symm_mem.rendezvous(self.sdsa_index_k_flat, group=self._idx_group)
                self.idx_peers = torch.tensor(list(self._idx_hdl.buffer_ptrs), dtype=torch.int64, device=device)
                self.idx_layer_stride_bytes = (
                    (n_buf_slots // SDSA_INDEX_PAGE) * NVFP4_PAGE_BYTES
                    if NEMOTRON_SHORTCUT_IDX_NVFP4
                    else (n_buf_slots // SDSA_INDEX_PAGE) * FP8_PAGE_BYTES
                    if NEMOTRON_SHORTCUT_IDX_FP8
                    else n_buf_slots * sdsa_index_head_dim * SDSA_INDEX_DTYPE.itemsize
                )
                self.idx_trash_slot = n_buf_slots - SDSA_INDEX_PAGE
                if n_bf16:
                    # Second, small pool: the bf16 layers, same sharding and trash-page scheme as the main pool.
                    self.sdsa_index_k_flat_bf16 = symm_mem.empty(n_bf16, n_buf_slots, sdsa_index_head_dim, dtype=SDSA_INDEX_DTYPE, device=device)
                    self.sdsa_index_k_flat_bf16.zero_()
                    self._idx_hdl_bf16 = symm_mem.rendezvous(self.sdsa_index_k_flat_bf16, group=self._idx_group)
                    self.idx_peers_bf16 = torch.tensor(list(self._idx_hdl_bf16.buffer_ptrs), dtype=torch.int64, device=device)
                    self.idx_layer_stride_bytes_bf16 = n_buf_slots * sdsa_index_head_dim * SDSA_INDEX_DTYPE.itemsize
        if idx_bf16_layers():
            print("ns index keys: bf16 mix -- index keys bf16 on layers %s, fp8 on the other %d; per-rank index bytes %.2f GB (fp8 pool %.2f + bf16 pool %.2f)" % (
                list(idx_bf16_layers()), len(full_attention_layer_ids) - len(idx_bf16_layers()),
                (self.sdsa_index_k_flat.nbytes + self.sdsa_index_k_flat_bf16.nbytes) / 1e9,
                self.sdsa_index_k_flat.nbytes / 1e9, self.sdsa_index_k_flat_bf16.nbytes / 1e9), flush=True)
        flat8 = list(self.sdsa_index_k_flat.unbind(0))
        flat16 = list(self.sdsa_index_k_flat_bf16.unbind(0)) if self.sdsa_index_k_flat_bf16 is not None else []
        self.sdsa_index_k_buffer_pool = [
            (flat16 if p else flat8)[r] for p, r in zip(self._idx_layer_pool, self._idx_layer_row)
        ]
        self._index_layer_ids = tuple(full_attention_layer_ids)
        self.idx_local_nvfp4 = bool(NEMOTRON_SHORTCUT_IDX_NVFP4 and self.idx_shard is None)
        if NEMOTRON_SHORTCUT_IDX_NVFP4:  # persistent row-id vector for the q rows of the write kernel (must exist before any graph capture)
            from sglang.srt.layers.attention.ns_idx_nvfp4 import _arange

            _arange(1 << 17, torch.device(device))
        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB
        if self.kv_shard is not None:
            # Host sizing (hicache split between K/V and mamba) sees the replicated-equivalent K/V bytes, as without DCP.
            fk, fv = self.full_kv_pool.get_kv_size_bytes()
            self.full_kv_pool.host_capacity_bytes = int((fk + fv) * self.kv_shard[1])
            self.full_kv_pool.dcp_shard = self.kv_shard  # read by the HiCache host builder
        elif self.idx_local_nvfp4 and getattr(self.full_kv_pool, "native_k_scale_buffer", None) is not None:
            # Attention DP (attention TP == 1): the NVFP4 host pool (whole-page rows) with the identity shard, so every page is owned.
            self.full_kv_pool.dcp_shard = (0, 1)

    def _index_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.sdsa_index_k_buffer_pool)

    # Retraction CPU backup (PD decode only: aggregated retraction frees the KV and re-prefills) copies full_kv_pool rows by
    # GLOBAL slot, which under DCP are other ranks' pages (trash page here): it would silently save and restore wrong K/V.
    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        if DCP:
            raise RuntimeError("SGLANG_OPT_NEMOTRON_SHORTCUT_DCP=1: retraction CPU copy (get_cpu_copy) is not DCP-aware; refusing to save wrong K/V")
        return super().get_cpu_copy(indices, mamba_indices=mamba_indices, req_pool_index=req_pool_index)

    def load_cpu_copy(self, cache_cpu, indices, mamba_indices=None, req_pool_index=None):
        if DCP:
            raise RuntimeError("SGLANG_OPT_NEMOTRON_SHORTCUT_DCP=1: retraction CPU copy (load_cpu_copy) is not DCP-aware; refusing to restore wrong K/V")
        return super().load_cpu_copy(cache_cpu, indices, mamba_indices=mamba_indices, req_pool_index=req_pool_index)

    def kv_local_loc(self, loc: torch.Tensor) -> torch.Tensor:
        """Sharded K/V: global KV slots -> this rank's local slots; pages another rank owns go to the trash page."""
        rank, world = self.kv_shard
        l = loc.long()
        pg = l // SDSA_INDEX_PAGE
        off = l % SDSA_INDEX_PAGE
        local = (pg // world) * SDSA_INDEX_PAGE + off
        return torch.where((pg % world) == rank, local, self.kv_trash_slot + off)

    def get_device_pool_infos(self) -> tuple[DevicePoolInfo, ...]:
        # Full KV is supplied by full_kv_pool. The index keys ride its slots and
        # page rows, one key per token (compress_ratio 1), as [slots, 1, dim] rows.
        ids = tuple(self.full_attention_layer_id_mapping)
        pool = self.sdsa_index_k_buffer_pool
        # Mixed layouts (SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_FP8_LAYERS_BF16) are two sidecars: the fp8 page rows (INDEXER) and the bf16 key rows
        # (PoolName.INDEXER_SCALE, borrowed: unused by this model, and no hicache_storage.py edit), each over its own layers and host layout.
        fp8_pos = [i for i, p in enumerate(self._idx_layer_pool) if p == 0]
        bf16_pos = [i for i, p in enumerate(self._idx_layer_pool) if p == 1]
        infos = []
        if fp8_pos:
            infos.append(
                DevicePoolInfo(
                    pool_name=PoolName.INDEXER,
                    indices_from_pool=PoolName.KV,
                    layer_ids=tuple(ids[i] for i in fp8_pos),
                    buffer_info=IndexKeyBufferInfo(
                        page_size=self.page_size,
                        compress_ratio=1,
                        key_layout=(
                            IndexKeyLayout.PAGED_NVFP4_KEYS_WITH_SCALES if NEMOTRON_SHORTCUT_IDX_NVFP4
                            else IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES if NEMOTRON_SHORTCUT_IDX_FP8 else IndexKeyLayout.KEY_ROWS
                        ),
                        buffers=(
                            tuple(pool[i] for i in fp8_pos)
                            if (NEMOTRON_SHORTCUT_IDX_FP8 or NEMOTRON_SHORTCUT_IDX_NVFP4)
                            else tuple(pool[i].unsqueeze(1) for i in fp8_pos)
                        ),
                    ),
                )
            )
        if bf16_pos:
            infos.append(
                DevicePoolInfo(
                    pool_name=PoolName.INDEXER_SCALE,
                    indices_from_pool=PoolName.KV,
                    layer_ids=tuple(ids[i] for i in bf16_pos),
                    buffer_info=IndexKeyBufferInfo(
                        page_size=self.page_size,
                        compress_ratio=1,
                        key_layout=IndexKeyLayout.KEY_ROWS,
                        buffers=tuple(pool[i].unsqueeze(1) for i in bf16_pos),
                    ),
                )
            )
        return tuple(infos)

    def gather_index_pages(self, layer_id: int, src_pages: torch.Tensor, out: torch.Tensor) -> None:
        """Sharded storage: out[i] = the 64 keys of KV slot page src_pages[i] (int32 global page ids), P2P from the owner.
        Collective (barrier): every rank must call it for the same layer, after its own writes of that layer."""
        self._wait_for_layer(layer_id)
        idx = self._transfer_full_attention_id(layer_id)
        bf16 = self._idx_layer_pool[idx] == 1
        world = self.idx_shard[1] if self.idx_shard is not None else 1
        if self.idx_shard is not None:
            (self._idx_hdl_bf16 if bf16 else self._idx_hdl).barrier()
        n = src_pages.numel()
        if n and bf16:
            _gather_pages_kernel[(n,)](
                src_pages, self.idx_peers_bf16, out,
                self._idx_layer_row[idx] * self.idx_layer_stride_bytes_bf16,
                WORLD=self.idx_shard[1], PAGE_ELEMS=SDSA_INDEX_PAGE * self.sdsa_index_head_dim, BLOCK=2048,
                num_warps=4,
            )
        elif n and NEMOTRON_SHORTCUT_IDX_NVFP4:
            from sglang.srt.layers.attention.ns_idx_nvfp4 import gather_pages_dequant

            gather_pages_dequant(
                src_pages, self.idx_peers, out,
                self._idx_layer_row[idx] * self.idx_layer_stride_bytes, world,
            )
        elif n and NEMOTRON_SHORTCUT_IDX_FP8:
            from sglang.srt.layers.attention.ns_idx_fp8 import gather_pages_fp8

            gather_pages_fp8(
                src_pages, self.idx_peers, out,
                self._idx_layer_row[idx] * self.idx_layer_stride_bytes, self.idx_shard[1],
            )
        elif n:
            _gather_pages_kernel[(n,)](
                src_pages, self.idx_peers, out,
                self._idx_layer_row[idx] * self.idx_layer_stride_bytes,
                WORLD=self.idx_shard[1], PAGE_ELEMS=SDSA_INDEX_PAGE * self.sdsa_index_head_dim, BLOCK=2048,
                num_warps=4,
            )

    def get_index_k_buffer(self, layer_id: int) -> torch.Tensor:
        """``[num_slots, index_head_dim]``, indexed by KV slot."""
        self._wait_for_layer(layer_id)
        return self.sdsa_index_k_buffer_pool[self._transfer_full_attention_id(layer_id)]

    def set_index_k_buffer(
        self, layer_id: int, loc: torch.Tensor, index_k: torch.Tensor, index_q: Optional[torch.Tensor] = None
    ):
        """NVFP4 pool: one launch quantizes + stores this rank's keys and quantizes index_q (all rows); returns (packed_q, q_scales).
        Other pools: store only (returns None)."""
        buffer = self.sdsa_index_k_buffer_pool[
            self._transfer_full_attention_id(layer_id)
        ]
        if NEMOTRON_SHORTCUT_IDX_NVFP4:
            from sglang.srt.layers.attention.ns_idx_nvfp4 import write

            rank, world = self.idx_shard if self.idx_shard is not None else (0, 1)
            return write(buffer, loc, index_k, index_q, rank, world, layer_id)
        if NEMOTRON_SHORTCUT_IDX_FP8 and buffer.dtype == torch.uint8:  # bf16 layers of a mixed pool fall through to the store below
            from sglang.srt.layers.attention.ns_idx_fp8 import PAGE, fp8_store

            rank, world = self.idx_shard
            fp8_store(
                buffer, index_k.reshape(-1, 128).contiguous(), loc.contiguous(),
                self.idx_trash_slot // PAGE, rank=rank, world=world,
            )
            return
        if (
            NEMOTRON_SHORTCUT_INDEX_STORE_FUSE & 1
            and self.idx_shard is not None
            and index_k.dtype == buffer.dtype
            and index_k.is_contiguous()
            and buffer.is_contiguous()
            and loc.is_contiguous()
            and index_k.numel() == loc.numel() * buffer.shape[-1]
        ):
            dim = buffer.shape[-1]
            rank, world = self.idx_shard
            _ns_idx_store_kernel[(loc.numel(),)](
                buffer, index_k, loc, int(self.idx_trash_slot), RANK=rank, WORLD=world, PAGE=SDSA_INDEX_PAGE,
                DIM=dim, BLOCK=triton.next_power_of_2(dim), num_warps=1,
            )
            return
        loc = loc.long()
        if self.idx_shard is not None:
            rank, world = self.idx_shard
            pg = loc // SDSA_INDEX_PAGE
            own = (pg % world) == rank
            local = (pg // world) * SDSA_INDEX_PAGE + loc % SDSA_INDEX_PAGE
            loc = torch.where(own, local, self.idx_trash_slot + loc % SDSA_INDEX_PAGE)
        buffer[loc] = index_k.to(buffer.dtype)

    def get_kv_size_bytes(self):
        k_size, v_size = super().get_kv_size_bytes()
        index_size = sum(
            t.numel() * t.element_size() for t in self.sdsa_index_k_buffer_pool
        )
        return k_size + index_size, v_size
