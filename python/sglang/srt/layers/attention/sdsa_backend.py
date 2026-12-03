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
"""SDSA sparse attention for Nemotron Shortcut, on FlashInfer's SDSA kernels.

An indexer selects each query's Top-K keys (``index_topk``, by the plain dot
product of its one-head index query with the cached index keys), and an MQA
core attends to them:

1. ``flashinfer.sdsa.indexer_scores``: FP32 scores against ``[pages, 64, d]``
   index keys, one query row per group.
2. ``flashinfer.top_k_page_table_transform``: top-k positions mapped through
   ``req_to_token`` to KV slots (-1 padded).
3. ``trtllm_batch_decode_with_kv_cache(sparse_top_k=...)``: token-sparse MQA,
   one query row per request over one-token KV pages, in BF16 or FP8.

With at most ``index_topk`` causal keys every key is kept, so this is exact for
short contexts too. Decode always takes the sparse path (one graph-safe
program); extend runs the dense TRT-LLM path unless some row sees more keys.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import os

import msgspec
import torch

from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.mem_cache.sdsa_kv_pool import SDSA_INDEX_PAGE, SdsaTokenToKVPool
from sglang.srt.layers.attention import ns_ext_glue as _EG
from sglang.srt.distributed.parallel_state import get_attn_tp_group
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_disagg, get_parallel

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.model_runner import ModelRunner

# Opt-in fused sparse-prefill selection (see sdsa_prefill_select.py).
_PREFILL_SELECT = os.environ.get("SGLANG_SDSA_PREFILL_SELECT", "0") == "1"
_PREFILL_SELECT_MIN_CTX = int(os.environ.get("SGLANG_SDSA_PREFILL_SELECT_MIN_CTX", "4096"))
_PREFILL_SELECT_MIN_ROWS = int(os.environ.get("SGLANG_SDSA_PREFILL_SELECT_MIN_ROWS", "1024"))

# Bound on the FP32 score matrix of one sparse-prefill chunk; arbitrary.
_SCORE_CHUNK_BYTES = 1 << 30
# With the fused select there is no score matrix: run the sparse attention kernel over this many
# rows per launch instead of the score-bound chunk (0 = keep the score-bound chunk).
_EXT_ROWS = int(os.environ.get("SGLANG_NS_SDSA_EXT_ROWS", "0"))
# ns: build the layer-invariant verify rows (arange, // draft_tokens, positions + 1, int32 cast) once per forward, not once per attention layer. Bit-identical, default off.
_ATTNGLUE_HOIST = os.environ.get("SGLANG_NS_ATTNGLUE_HOIST", "0") == "1"
# Host-floor fixes (SGLANG_NS_HOSTFLOOR=1): sync-free repeat_interleave in _extend_rows.
_HOSTFLOOR = os.environ.get("SGLANG_NS_HOSTFLOOR", "0") == "1"

# Opt-in decode/verify select without per-layer table gathers (see sdsa_decode_select.py).
_DECODE_SELECT = os.environ.get("SGLANG_SDSA_DECODE_SELECT", "0") == "1"
# Sharded index-key storage: cap of the per-forward staging buffer that gathers a batch's keys from the owner ranks.
_IDX_STAGE_MAX_BYTES = int(float(os.environ.get("SGLANG_NS_IDX_STAGE_MAX_GB", "5.0")) * (1 << 30))


class SdsaRows(msgspec.Struct, frozen=True):
    """One query row per token: its request (row of the batch's page tables)
    and its number of causal keys."""

    requests: torch.Tensor  # int32 [rows]
    context_lens: torch.Tensor  # int32 [rows]


def create_sdsa_backend(runner: ModelRunner, full_attn_backend):
    """Full-attention backend for a Nemotron Shortcut hybrid: SDSA for the target
    model, the configured one for the dense MTP draft."""
    from sglang.srt.configs.nemotron_shortcut import sdsa_index_head_dim

    if sdsa_index_head_dim(runner.model_config.hf_config) is None:
        return full_attn_backend
    if not isinstance(full_attn_backend, TRTLLMHAAttnBackend):
        raise ValueError(
            "Nemotron Shortcut SDSA attention runs on FlashInfer's TRT-LLM kernels; "
            f"use --attention-backend trtllm_mha (got {type(full_attn_backend).__name__})."
        )
    # The index-key cache is not part of PD transfer. HiCache offload carries it
    # as the INDEXER sidecar (SdsaTokenToKVPool.get_device_pool_infos).
    if get_disagg().disaggregation_mode != "null":
        raise NotImplementedError("SDSA does not support PD disaggregation yet.")
    return SdsaAttnBackend(runner)


class SdsaAttnBackend(TRTLLMHAAttnBackend):
    """TRT-LLM MHA backend whose layers attend to their SDSA top-k keys."""

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        model_config = model_runner.model_config
        if self.data_type not in (model_config.dtype, torch.float8_e4m3fn):
            raise NotImplementedError(
                f"SDSA needs a {model_config.dtype} or fp8_e4m3 KV cache, "
                f"got {self.data_type}."
            )
        # Top-k slots index one-token pages of a single KV head.
        num_kv_heads = model_config.get_num_kv_heads(get_parallel().attn_tp_size)
        if num_kv_heads != 1:
            raise NotImplementedError(
                f"SDSA needs one KV head per rank, got {num_kv_heads}."
            )
        self.index_topk = model_config.hf_text_config.index_topk
        if self.index_topk % 4 != 0:
            raise ValueError(
                f"SDSA index_topk must be a multiple of 4, got {self.index_topk}"
            )
        pool = model_runner.token_to_kv_pool
        if not isinstance(pool, SdsaTokenToKVPool):
            raise TypeError(
                f"SDSA needs an SdsaTokenToKVPool, got {type(pool).__name__}"
            )
        self.index_pool = pool
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        # Score columns covered by the 64-key page table of a req_to_token row.
        self.score_width = (
            -(-self.req_to_token.shape[1] // SDSA_INDEX_PAGE) * SDSA_INDEX_PAGE
        )
        self.extend_rows: Optional[SdsaRows] = None
        self.extend_is_sparse = False
        # SGLANG_NS_DCP: K/V is stored sharded (pool.kv_shard); attention runs on owned tokens and combines (sdsa_dcp.py).
        self.dcp_on = pool.kv_shard is not None
        self._dcp = None
        self.prefill_select = None
        self.prefill_plan = None

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    def init_forward_metadata(self, forward_batch: ForwardBatch):
        super().init_forward_metadata(forward_batch)
        mode = forward_batch.forward_mode
        self.extend_rows = None
        self.extend_is_sparse = False
        self.prefill_plan = None
        if not mode.is_extend() or mode.is_target_verify():
            return
        max_len = max(forward_batch.seq_lens_cpu.tolist(), default=0)
        # Sharded K/V: the dense short-context path reads every token's K/V, which no rank holds. Always sparse.
        self.extend_is_sparse = max_len > self.index_topk or self.dcp_on
        if self.extend_is_sparse:
            self.extend_rows = self._extend_rows(forward_batch)
            if _PREFILL_SELECT:
                self._plan_prefill_select(forward_batch, max_len)

    def _plan_prefill_select(self, forward_batch: ForwardBatch, max_len: int) -> None:
        """Tile layout for the fused prefill select, when the extend is big enough
        (long context, enough rows, little 128-row tile padding). Draft extends and
        small batches keep the generic path."""
        mode = forward_batch.forward_mode
        lens = forward_batch.extend_seq_lens_cpu
        pre = forward_batch.extend_prefix_lens_cpu
        if (
            lens is None
            or pre is None
            or mode.is_draft_extend_v2()
            or max_len < _PREFILL_SELECT_MIN_CTX
        ):
            return
        rows = sum(lens)
        padded = sum(-(-n // 128) * 128 for n in lens if n > 0)
        if rows < _PREFILL_SELECT_MIN_ROWS or padded > 1.5 * rows:
            return
        if self.prefill_select is None:
            from sglang.srt.layers.attention.sdsa_prefill_select import (
                SdsaPrefillSelect,
            )

            self.prefill_select = SdsaPrefillSelect(self.index_topk, self.device)
        self.prefill_plan = self.prefill_select.plan(list(lens), list(pre))

    @staticmethod
    def _extend_rows(forward_batch: ForwardBatch) -> SdsaRows:
        batch = torch.arange(
            forward_batch.batch_size,
            dtype=torch.int32,
            device=forward_batch.seq_lens.device,
        )
        # Without output_size repeat_interleave copies the sum to the host (hidden D2H sync).
        out_size = (
            sum(forward_batch.extend_seq_lens_cpu)
            if _HOSTFLOOR and forward_batch.extend_seq_lens_cpu is not None
            else None
        )
        requests = torch.repeat_interleave(
            batch, forward_batch.extend_seq_lens, output_size=out_size
        )
        # Positions are token indices (NoPE), so position + 1 keys are causal.
        context_lens = (forward_batch.positions + 1).to(torch.int32)
        return SdsaRows(requests=requests, context_lens=context_lens)

    @staticmethod
    def _verify_rows(forward_batch: ForwardBatch, num_rows: int) -> SdsaRows:
        # Chain drafts: each request's draft_token_num rows are contiguous; the
        # integer division keeps this free of host syncs for CUDA graphs.
        draft_tokens = forward_batch.spec_info.draft_token_num
        rows = torch.arange(
            num_rows, dtype=torch.int32, device=forward_batch.positions.device
        )
        return SdsaRows(
            requests=rows // draft_tokens,
            context_lens=(forward_batch.positions[:num_rows] + 1).to(torch.int32),
        )

    @staticmethod
    def _verify_rows_once(forward_batch: ForwardBatch, num_rows: int) -> SdsaRows:
        """_verify_rows shared by all layers of one forward. The key follows the tensor identity, so a graph capture never reuses an eager warmup's result."""
        if not _ATTNGLUE_HOIST:
            return SdsaAttnBackend._verify_rows(forward_batch, num_rows)
        pos = forward_batch.positions
        key = (torch.cuda.is_current_stream_capturing(), pos.data_ptr(), pos._version, num_rows)
        c = getattr(forward_batch, "_ns_verify_rows", None)
        if c is None or c[0] != key:
            c = (key, SdsaAttnBackend._verify_rows(forward_batch, num_rows))
            forward_batch._ns_verify_rows = c
        return c[1]

    def _qkv_fp8_once(self, q, k, v, layer):
        """One launch for the q / k / v fp8 casts of this layer (ns_attn_glue.py), when the stock path would cast them one by one
        (fp8 KV cache, no per-tensor scales). The casts after this see fp8 inputs and skip. Bit-identical."""
        if (
            not _ATTNGLUE_HOIST
            or self.data_type != torch.float8_e4m3fn
            or layer.k_scale is not None
            or layer.v_scale is not None
            or q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or q.dim() < 2
        ):
            return q, k, v
        n = q.shape[0]
        if q.numel() % n or k.numel() % n or not (q.stride(-1) == k.stride(-1) == v.stride(-1) == 1):
            return q, k, v
        from sglang.srt.layers.attention.ns_attn_glue import qkv_to_fp8

        qo, ko, vo = qkv_to_fp8(q.reshape(n, -1), k, v)
        return qo.view(q.shape), ko, vo

    @staticmethod
    def _decode_rows(forward_batch: ForwardBatch) -> SdsaRows:
        seq_lens = forward_batch.seq_lens
        return SdsaRows(
            requests=torch.arange(
                seq_lens.shape[0], dtype=torch.int32, device=seq_lens.device
            ),
            context_lens=seq_lens.to(torch.int32),
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        sdsa_index_q: torch.Tensor,
        sdsa_index_k: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        q, k, v = self._qkv_fp8_once(q, k, v, layer)
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, sdsa_index_k)
        return self._sparse_attention(
            q, layer, forward_batch, sdsa_index_q, self._decode_rows(forward_batch)
        )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        *,
        sdsa_index_q: torch.Tensor,
        sdsa_index_k: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_target_verify():
            # Always sparse: verify runs under a captured graph, and the sparse
            # path is exact for short contexts too.
            q, k, v = self._qkv_fp8_once(q, k, v, layer)
            if save_kv_cache:
                self._store(layer, forward_batch, k, v, sdsa_index_k)
            return self._sparse_attention(
                q,
                layer,
                forward_batch,
                sdsa_index_q,
                self._verify_rows_once(forward_batch, q.shape[0]),
            )
        if not self.extend_is_sparse:
            # Every row sees at most index_topk keys: dense attention is exact.
            if save_kv_cache:
                self.index_pool.set_index_k_buffer(
                    layer.layer_id, forward_batch.out_cache_loc, sdsa_index_k
                )
            return super().forward_extend(
                q, k, v, layer, forward_batch, save_kv_cache, **kwargs
            )
        if save_kv_cache:
            self._store(layer, forward_batch, k, v, sdsa_index_k)
        return self._sparse_attention(
            q, layer, forward_batch, sdsa_index_q, self.extend_rows
        )

    def _store(self, layer, forward_batch, k, v, index_k) -> None:
        # The current tokens are causal keys of their own rows: write them first.
        write_loc = KVWriteLoc.for_batch(
            forward_batch,
            window_locs=window_write_locs(
                self.runner_ids, self.forward_metadata.swa_out_cache_loc
            ),
        )
        if self.dcp_on:
            write_loc = self._dcp_write_loc(forward_batch, write_loc)
        self.kv_layers.layer(layer.layer_id).store(
            layer,
            write_loc,
            k,
            v,
            *self._kv_write_scales(layer),
        )
        self.index_pool.set_index_k_buffer(
            layer.layer_id, forward_batch.out_cache_loc, index_k
        )

    def _dcp_write_loc(self, forward_batch, write_loc):
        """Sharded K/V: this rank's local slot of every token (other ranks' pages go to the trash page); built once per
        forward and shared by the layers. The key follows the tensor identity so a graph capture never reuses an eager
        warmup's result."""
        loc = forward_batch.out_cache_loc
        key = (torch.cuda.is_current_stream_capturing(), loc.data_ptr(), loc._version, loc.shape[0])
        c = getattr(forward_batch, "_ns_dcp_loc", None)
        if c is None or c[0] != key:
            c = (key, self.index_pool.kv_local_loc(loc).contiguous())
            forward_batch._ns_dcp_loc = c
        return KVWriteLoc(c[1], physical=write_loc.physical, window_locs=write_loc.window_locs)

    def _get_dcp(self, create: bool):
        if self._dcp is None and create:
            from sglang.srt.layers.attention import sdsa_decode_select as dsel
            from sglang.srt.layers.attention.sdsa_dcp import DcpExchange

            grp = get_attn_tp_group()
            self._dcp = DcpExchange(
                grp.device_group, grp.rank_in_group, grp.world_size,
                len(self.index_pool.sdsa_index_k_buffer_pool), self.index_topk, self.workspace_buffer.device, dsel.SHARDED_MAX_ROWS,
            )
        return self._dcp

    def _dcp_call(self, kv_cache, bmm1_scale, bmm2_scale):
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        topk = self.index_topk

        def call(q_all, bt, nre, o, lse):
            trtllm_batch_decode_with_kv_cache(
                query=q_all, kv_cache=kv_cache, workspace_buffer=self.workspace_buffer, block_tables=bt, seq_lens=nre,
                max_seq_len=topk, bmm1_scale=bmm1_scale, bmm2_scale=bmm2_scale, out_dtype=torch.bfloat16,
                kv_layout="HND", backend="trtllm-gen", uses_shared_paged_kv_idx=False, sparse_top_k=topk,
                return_lse=True, out=o, lse=lse,
            )

        return call

    def _sparse_attention(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        index_q: torch.Tensor,
        rows: SdsaRows,
    ) -> torch.Tensor:
        from flashinfer import top_k_page_table_transform
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.sdsa import indexer_scores

        num_rows = q.shape[0]
        num_heads, head_dim = layer.tp_q_head_num, layer.head_dim
        # q may arrive already fp8 (SGLANG_NS_ATTNGLUE_HOIST casts it once per layer): the activation dtype is then bf16.
        out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        q = q.reshape(num_rows, num_heads, head_dim)
        if self.data_type == torch.float8_e4m3fn:
            # trtllm-gen takes the query in the cache's FP8.
            q = q.to(torch.float8_e4m3fn)
        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        # One-token HND pages of the single KV head.
        kv_cache = (
            k_cache.view(-1, 1, 1, head_dim),
            v_cache.view(-1, 1, 1, head_dim),
        )
        index_keys = self.index_pool.get_index_k_buffer(layer.layer_id)
        if index_keys.dtype != torch.uint8:  # uint8 = fp8 pool (SGLANG_NS_IDX_FP8): page rows, read by the fp8 scorer / staged gather
            index_keys = index_keys.view(-1, SDSA_INDEX_PAGE, index_q.shape[-1])
        if _DECODE_SELECT and rows is not self.extend_rows:
            fast = self._decode_select_attention(
                q, kv_cache, layer, forward_batch, index_q, index_keys, rows, out_dtype
            )
            if fast is not None:
                return fast
        token_table = None
        if rows is self.extend_rows and _EG.on():
            token_table, page_table = _EG.tables(self, forward_batch, SDSA_INDEX_PAGE)
        else:
            # Only the page column is gathered per layer; top-k maps positions through
            # the pool's req_to_token rows in place.
            page_table = (
                self.req_to_token[:, ::SDSA_INDEX_PAGE][forward_batch.req_pool_indices]
                // SDSA_INDEX_PAGE
            )
        if self.index_pool.idx_shard is not None:
            # Keys are stored sharded: gather the request pages from their owner ranks into a staging buffer.
            index_keys, page_table = self._stage_index_keys(layer, forward_batch, page_table, index_q.shape[-1])
        topk = self.index_topk
        bmm1_scale, bmm2_scale = self._get_bmm_scales(layer, 1.0)

        out = torch.empty(
            num_rows, num_heads * head_dim, dtype=out_dtype, device=q.device
        )
        chunk = max(1, min(num_rows, _SCORE_CHUNK_BYTES // (4 * self.score_width)))
        fused_slots = None
        if rows is self.extend_rows and self.prefill_plan is not None:
            # Exact Top-K slots of every row, without the [rows, width] score matrix.
            if token_table is None:
                token_table = self.req_to_token[forward_batch.req_pool_indices]
            fused_slots = self.prefill_select.select(
                self.prefill_plan, index_q, index_keys, page_table, token_table
            )
            if _EXT_ROWS > 0:
                chunk = max(chunk, min(num_rows, _EXT_ROWS))
        dcp_state = None
        for start in range(0, num_rows, chunk):
            end = min(num_rows, start + chunk)
            requests = rows.requests[start:end]
            context_lens = rows.context_lens[start:end]
            if fused_slots is not None:
                slots = fused_slots[start:end]
            else:
                scores = torch.empty(
                    (end - start, self.score_width),
                    dtype=torch.float32,
                    device=q.device,
                )
                indexer_scores(
                    index_q[start:end].contiguous(),
                    index_keys,
                    page_table,
                    context_lens,
                    requests=requests,
                    scores=scores,
                )
                if token_table is not None:
                    slots = top_k_page_table_transform(
                        scores,
                        token_table,
                        context_lens,
                        topk,
                        row_to_batch=requests,
                        dsa_graph_safe=True,
                    )
                else:
                    slots = top_k_page_table_transform(
                        scores,
                        self.req_to_token,
                        context_lens,
                        topk,
                        row_to_batch=forward_batch.req_pool_indices[requests].to(
                            torch.int32
                        ),
                        dsa_graph_safe=True,
                    )
            if self.dcp_on:
                if q.dtype != torch.float8_e4m3fn or out_dtype != torch.bfloat16:
                    raise NotImplementedError("SGLANG_NS_DCP needs fp8 K/V and bf16 activations")
                dcp = self._get_dcp(create=True)
                if dcp_state is None:
                    dcp_state = dcp.eager_begin(q)  # one q all_gather for the whole layer
                dcp.eager_chunk(dcp_state, start, end, slots, self._dcp_call(kv_cache, bmm1_scale, bmm2_scale))
                continue
            else:
                o = trtllm_batch_decode_with_kv_cache(
                    query=q[start:end],
                    kv_cache=kv_cache,
                    workspace_buffer=self.workspace_buffer,
                    block_tables=torch.stack([slots, slots], dim=1),
                    seq_lens=context_lens.clamp(max=topk),
                    max_seq_len=topk,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    out_dtype=out_dtype,
                    kv_layout="HND",
                    backend="trtllm-gen",
                    uses_shared_paged_kv_idx=False,
                    sparse_top_k=topk,
                )
            out[start:end] = o.reshape(end - start, -1)
        if dcp_state is not None:
            return self._get_dcp(create=True).eager_end(dcp_state)
        return out

    def _stage_index_keys(self, layer, forward_batch, page_table, dim):
        """SGLANG_NS_IDX_SHARD_STORE: eager only. Staging buffer [N, 64, dim] holding every page of every request in
        the batch (page order = request-major) plus the page table remapped onto it; the table and buffer are built
        once per forward, the P2P gather runs per layer (after the owners wrote the layer's keys)."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("sharded index-key storage: generic select path reached under graph capture")
        c = getattr(forward_batch, "_ns_idx_stage", None)
        if c is None:
            dev = page_table.device
            # + draft rows of a verify batch can reach a few keys past seq_lens
            npg = (forward_batch.seq_lens.to(torch.int64) + 8 + SDSA_INDEX_PAGE - 1) // SDSA_INDEX_PAGE
            width = page_table.shape[1]
            valid = torch.arange(width, device=dev)[None, :] < npg[:, None]
            src = page_table[valid].to(torch.int32).contiguous()
            n = src.numel()
            if n * SDSA_INDEX_PAGE * dim * 2 > _IDX_STAGE_MAX_BYTES:
                raise RuntimeError(f"sharded index-key staging needs {n} pages, over the {_IDX_STAGE_MAX_BYTES} B cap")
            staged = torch.zeros_like(page_table)
            staged[valid] = torch.arange(n, dtype=page_table.dtype, device=dev)
            buf = torch.empty(n, SDSA_INDEX_PAGE, dim, dtype=torch.bfloat16, device=dev)
            c = forward_batch._ns_idx_stage = (src, staged, buf)
        src, staged, buf = c
        self.index_pool.gather_index_pages(layer.layer_id, src, buf)
        return buf, staged

    def _get_sharded_indexer(self, sel, create: bool):
        """Rank-sharded scorer (SGLANG_SDSA_SHARDED_INDEXER=1): needs the attention-TP group > 1."""
        if not hasattr(self, "_shidx") and create:
            self._shidx = None
            from sglang.srt.layers.attention import sdsa_decode_select as dsel

            grp = get_attn_tp_group()
            if dsel.SHARDED_INDEXER and grp.world_size > 1:
                self._shidx = dsel.ShardedIndexer(
                    sel, grp.device_group, grp.rank_in_group, grp.world_size,
                    len(self.index_pool.sdsa_index_k_buffer_pool), sel.device,
                    store=self.index_pool.idx_shard is not None,
                )
        return getattr(self, "_shidx", None)

    def _decode_select_attention(
        self, q, kv_cache, layer, forward_batch, index_q, index_keys, rows, out_dtype
    ):
        """Decode/verify rows: grouped scorer + cluster Top-K, tables built once per
        forward (SGLANG_SDSA_DECODE_SELECT=1). Returns None to use the generic path."""
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache

        sel = getattr(self, "_decode_sel", None)
        if sel is None:
            from sglang.srt.layers.attention.sdsa_decode_select import SdsaDecodeSelect

            sel = self._decode_sel = SdsaDecodeSelect(
                self.req_to_token, self.score_width, self.index_topk, q.device
            )
        num_rows = q.shape[0]
        batch = forward_batch.req_pool_indices.shape[0]
        capturing = torch.cuda.is_current_stream_capturing()
        # Sharded scorer: created and compiled eagerly (collective rendezvous), never inside a capture.
        shidx = self._get_sharded_indexer(sel, create=not capturing)
        if shidx is not None and not capturing and batch > 0 and num_rows % batch == 0:
            if index_q.dtype == torch.bfloat16 and index_q.is_contiguous():
                shidx.warm(index_q, index_keys, num_rows // batch)
        if self.dcp_on and not capturing and batch > 0 and num_rows % batch == 0:
            # Collective: arenas + kernel compile, before any graph capture (all ranks take this path together).
            self._get_dcp(create=True).warm()
        store_sharded = self.index_pool.idx_shard is not None
        if store_sharded and shidx is None and not capturing:
            raise RuntimeError("SGLANG_NS_IDX_SHARD_STORE=1 needs SGLANG_SDSA_SHARDED_INDEXER=1 (attention TP > 1)")
        if not sel.applicable(index_q, index_keys, num_rows, batch, forward_batch):
            return None
        r = num_rows // batch
        prep = sel.get_prep(forward_batch, rows, r)
        dcp = None
        if self.dcp_on:
            if shidx is None or not shidx.applicable(num_rows):
                if capturing:
                    raise RuntimeError("SGLANG_NS_DCP: decode/verify needs the sharded select inside a graph")
                return None  # eager generic path: staged keys + NCCL combine
            if q.dtype != torch.float8_e4m3fn or out_dtype != torch.bfloat16:
                raise NotImplementedError("SGLANG_NS_DCP needs fp8 K/V and bf16 activations")
            dcp = self._get_dcp(create=False)
            if dcp is None:
                raise RuntimeError("SGLANG_NS_DCP: exchange arenas not created before this call (eager warmup missing)")
            dcp.push_q(q, self.index_pool._transfer_full_attention_id(layer.layer_id))
        if shidx is not None and shidx.applicable(num_rows):
            slots = shidx.select(
                index_q, index_keys, prep, shidx.get_prep_shard(forward_batch, prep, r), r,
                self.index_pool._transfer_full_attention_id(layer.layer_id),
            )
        elif store_sharded:
            return None  # eager only: generic path stages the keys
        else:
            slots = sel.select(index_q, index_keys, prep, r)
        topk = self.index_topk
        bmm1_scale, bmm2_scale = self._get_bmm_scales(layer, 1.0)
        if dcp is not None:
            return dcp.attend(
                num_rows, slots, kv_cache, self.index_pool._transfer_full_attention_id(layer.layer_id),
                self._dcp_call(kv_cache, bmm1_scale, bmm2_scale),
            )
        o = trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=kv_cache,
            workspace_buffer=self.workspace_buffer,
            block_tables=torch.stack([slots, slots], dim=1),
            seq_lens=rows.context_lens.clamp(max=topk),
            max_seq_len=topk,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            out_dtype=out_dtype,
            kv_layout="HND",
            backend="trtllm-gen",
            uses_shared_paged_kv_idx=False,
            sparse_top_k=topk,
        )
        return o.reshape(num_rows, -1)
