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
"""Gated DeltaProduct (GDP) linear-attention backend (Nemotron Shortcut).

Each token applies one per-head decay and then ``n`` beta-gated Householder
updates to an FP32 ``[H, V, K]`` state; its query reads the state after the
last update. The conv input row is packed Householder-major as
``[V_0..V_{n-1}, K_0..K_{n-1}, Q]``; ``b`` is ``[b_0..b_{n-1}]`` per head.
"""

from __future__ import annotations

import os
from typing import Optional

import msgspec
import torch
import torch.nn.functional as F

from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.kernels.ops.mamba.gdn_prefill_track import gdn_track_conv_window
from sglang.srt.layers.attention.linear.gdp_prefill_graph import (
    GDPPrefillGraphMetadata,
    gdp_track_conv_pre,
)
from sglang.srt.layers.attention.linear.gdp_verify_fused import (
    FUSE_GDP_VERIFY,
    verify_cake,
)
from sglang.srt.layers.attention.linear.utils import (
    build_verify_intermediate_state_indices,
    select_verify_intermediate_state_indices,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.runtime_context import get_exec, mamba_cache_chunk_size
from sglang.srt.utils.log_utils import rank0_log

# SGLANG_OPT_NEMOTRON_SHORTCUT_EXTGRAPH=1: GDP extend inside the breakable prefill graph (gdp_prefill_graph.py).
_EXTGRAPH = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_EXTGRAPH", "0") == "1"
# SGLANG_OPT_NEMOTRON_SHORTCUT_GDP_GLUE=1: fewer torch glue launches in the GDP extend (gdp_extend_glue.py); the mixer then passes strided projections.
_GDP_GLUE = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_GDP_GLUE", "0") == "1"


def gdp_split_conv_output(
    mixed: torch.Tensor,
    *,
    num_householder: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Views of a ``[T, conv_dim]`` conv output as q ``[T, H, K]``,
    k ``[T, n, H, K]`` and v ``[T, n, H, V]``."""
    num_tokens = mixed.shape[0]
    value_dim = num_householder * num_heads * head_v_dim
    key_dim = num_householder * num_heads * head_k_dim
    value = mixed[:, :value_dim].view(
        num_tokens, num_householder, num_heads, head_v_dim
    )
    key = mixed[:, value_dim : value_dim + key_dim].view(
        num_tokens, num_householder, num_heads, head_k_dim
    )
    query = mixed[:, value_dim + key_dim :].view(num_tokens, num_heads, head_k_dim)
    return query, key, value


def gdp_gates(
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    num_householder: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear-space decay alpha ``[T, H]`` and post-sigmoid beta ``[T * n, H]``,
    both FP32, matching the HF reference's FP32 gate math."""
    log_alpha = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = b.float().sigmoid().reshape(-1, A_log.shape[0])
    assert beta.shape[0] == a.shape[0] * num_householder
    return log_alpha.exp(), beta


def gdp_prefill_flashinfer(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    backend: str,
) -> torch.Tensor:
    """FlashInfer ``chunk_gated_delta_product``; reads and writes the pool
    slots in place."""
    from flashinfer import chunk_gated_delta_product

    num_tokens, n, num_heads, head_k_dim = key.shape
    out = chunk_gated_delta_product(
        q=query,
        k=key.reshape(num_tokens * n, num_heads, head_k_dim),
        v=value.reshape(num_tokens * n, num_heads, value.shape[-1]),
        g=alpha,
        beta=beta,
        num_householder=n,
        initial_state=ssm_states,
        output_final_state=True,
        output_state=ssm_states,
        cu_seqlens=query_start_loc.to(torch.int32),
        use_qk_l2norm_in_kernel=True,
        state_indices=cache_indices.to(torch.int32).contiguous(),
        backend=backend,
    )
    return out[0] if isinstance(out, tuple) else out


def gdp_decode_flashinfer(
    *,
    layer: RadixLinearAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
) -> torch.Tensor:
    """One token per row through FlashInfer's Cake GDP decode kernel, which
    fuses the gates; padding rows carry a negative slot and are skipped."""
    from flashinfer import cake_gated_delta_product_mtp

    batch, n, num_heads, _ = key.shape
    out, _ = cake_gated_delta_product_mtp(
        q=query.unsqueeze(1),
        k=key.unsqueeze(1),
        v=value.unsqueeze(1),
        initial_state=ssm_states,
        initial_state_indices=cache_indices,
        A_log=layer.A_log,
        a=a.view(batch, 1, num_heads),
        dt_bias=layer.dt_bias,
        b=b.view(batch, 1, n, num_heads),
        use_qk_l2norm=True,
    )
    return out.squeeze(1)


def gdp_verify_flashinfer(
    *,
    layer: RadixLinearAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    scratch: torch.Tensor,
    scratch_rows: torch.Tensor,
    num_draft_tokens: int,
) -> torch.Tensor:
    """Target verify of ``T`` chained draft tokens per row. The state after
    token ``t`` lands in ``scratch[scratch_rows[b], t]``; the live pool slot is
    left for the post-verify commit of the accepted step."""
    from flashinfer import cake_gated_delta_product_mtp

    num_tokens, n, num_heads, head_k_dim = key.shape
    batch = num_tokens // num_draft_tokens
    head_v_dim = value.shape[-1]
    flat = scratch.view(-1, *scratch.shape[2:])
    base = scratch_rows[:batch].to(torch.int64) * num_draft_tokens
    slots = cache_indices[:batch]
    # Seed step 0 with the live state: the kernel reads a row's state before it
    # writes that row's token-0 state over it.
    flat[base] = ssm_states[slots.clamp(min=0).long()]
    steps = torch.arange(num_draft_tokens, device=base.device)
    out, _ = cake_gated_delta_product_mtp(
        q=query.view(batch, num_draft_tokens, num_heads, head_k_dim),
        k=key.view(batch, num_draft_tokens, n, num_heads, head_k_dim),
        v=value.view(batch, num_draft_tokens, n, num_heads, head_v_dim),
        initial_state=flat,
        initial_state_indices=torch.where(slots >= 0, base, -1).to(torch.int32),
        A_log=layer.A_log,
        a=a.view(batch, num_draft_tokens, num_heads),
        dt_bias=layer.dt_bias,
        b=b.view(batch, num_draft_tokens, n, num_heads),
        ssm_state_indices=(base[:, None] + steps).to(torch.int32),
        disable_state_update=False,
        use_qk_l2norm=True,
    )
    return out.view(num_tokens, num_heads, head_v_dim)


def _gdp_prefill_backend(device: torch.device) -> str:
    """FlashInfer's GDP prefill engine for this GPU: cuDNN on SM100-family
    parts, Cake on SM90; the Cake decode kernel covers both."""
    major, _ = torch.cuda.get_device_capability(device)
    if major == 10:
        return "cudnn"
    if major == 9:
        return "cake"
    raise NotImplementedError(
        f"Nemotron Shortcut GDP needs an SM90 or SM100-family GPU, got SM{major}x."
    )


class GDPTrackPlan(msgspec.Struct, frozen=True):
    """Extend-time state snapshots for the extra_buffer radix cache. Each tracked
    row snapshots its state after ``T`` extend tokens; a row with 0 < T < len
    runs as two prefill passes split at T, with the snapshot copied in between.
    Slot tensors are pool indices; token tensors index the flattened extend."""

    conv_dst: torch.Tensor
    pre_src: Optional[torch.Tensor]  # T == 0: snapshot is the incoming state
    pre_dst: Optional[torch.Tensor]
    post_src: Optional[torch.Tensor]  # T == len: snapshot is the final state
    post_dst: Optional[torch.Tensor]
    first_tokens: Optional[torch.Tensor]  # None: no split row, one pass
    first_cu_seqlens: Optional[torch.Tensor]
    split_src: Optional[torch.Tensor]
    split_dst: Optional[torch.Tensor]
    second_tokens: Optional[torch.Tensor]
    second_cu_seqlens: Optional[torch.Tensor]


def build_gdp_track_plan(
    *,
    track_rows: list[int],
    track_seqlens: list[int],
    extend_lens: list[int],
    prefix_lens: list[int],
    chunk_size: int,
    cache_indices: torch.Tensor,
    track_dst: torch.Tensor,
) -> GDPTrackPlan:
    device = cache_indices.device

    def rows_tensor(rows: list[int]) -> Optional[torch.Tensor]:
        return torch.tensor(rows, dtype=torch.int64).to(device) if rows else None

    def slots(rows):
        idx = rows_tensor(rows)
        if idx is None:
            return None, None
        return cache_indices.index_select(0, idx), track_dst.index_select(0, idx)

    starts = [0]
    for length in extend_lens:
        starts.append(starts[-1] + length)
    pre, post, split = [], [], {}
    for row in track_rows:
        # Same floor as ForwardBatch.mamba_track_aligned_lens.
        cut = (track_seqlens[row] - prefix_lens[row]) // chunk_size * chunk_size
        if cut <= 0:
            pre.append(row)
        elif cut >= extend_lens[row]:
            post.append(row)
        else:
            split[row] = cut

    first_tokens = first_cu = second_tokens = second_cu = None
    if split:
        first, first_lens, second, second_lens = [], [], [], []
        for row, length in enumerate(extend_lens):
            cut = split.get(row, length)
            first.append(torch.arange(starts[row], starts[row] + cut))
            first_lens.append(cut)
            if row in split:
                second.append(torch.arange(starts[row] + cut, starts[row + 1]))
                second_lens.append(length - cut)

        def cu(lens):
            return torch.tensor([0] + lens, dtype=torch.int32).cumsum(0).to(device)

        first_tokens = torch.cat(first).to(device)
        first_cu = cu(first_lens).to(torch.int32)
        second_tokens = torch.cat(second).to(device)
        second_cu = cu(second_lens).to(torch.int32)
    split_rows = list(split)
    pre_src, pre_dst = slots(pre)
    post_src, post_dst = slots(post)
    split_src, split_dst = slots(split_rows)
    return GDPTrackPlan(
        conv_dst=track_dst.index_select(0, rows_tensor(track_rows)),
        pre_src=pre_src,
        pre_dst=pre_dst,
        post_src=post_src,
        post_dst=post_dst,
        first_tokens=first_tokens,
        first_cu_seqlens=first_cu,
        split_src=split_src,
        split_dst=split_dst,
        second_tokens=second_tokens,
        second_cu_seqlens=second_cu,
    )


class _ExtState:
    """Per-pass host state the eager break reads when the captured graph replays."""

    __slots__ = ("meta", "bs", "real", "plan", "cut", "idx32")

    def __init__(self, meta, bs, real, plan, cut, idx32):
        self.meta, self.bs, self.real, self.plan, self.cut, self.idx32 = meta, bs, real, plan, cut, idx32


class GDPAttnBackend(MambaAttnBackendBase):
    """Attention backend for Nemotron Shortcut's Gated DeltaProduct layers."""

    needs_cpu_seq_lens: bool = False
    # Set while a breakable prefill graph captures or replays a bucket (SGLANG_OPT_NEMOTRON_SHORTCUT_EXTGRAPH).
    prefill_graph_metadata: Optional[GDPPrefillGraphMetadata] = None

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.prefill_graph_max_seqs = min(self.req_to_token_pool.size, 32)
        self._eg: Optional["_ExtState"] = None
        text_config = model_runner.model_config.hf_text_config
        self.num_householder = text_config.gdp_num_householder
        self.conv_states_shape = self.state_pool.mamba_cache.conv[0].shape
        self.prefill_backend = _gdp_prefill_backend(torch.device(self.device))
        # Scratch row of each verify batch row (request slot i owns row i).
        self.verify_intermediate_state_indices = (
            build_verify_intermediate_state_indices(
                self.req_to_token_pool.size, model_runner.device
            )
        )
        self.track_plan: Optional[GDPTrackPlan] = None

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self.track_plan = None
        self._g2 = None

    # ---- extend inside breakable prefill CUDA graphs (SGLANG_OPT_NEMOTRON_SHORTCUT_EXTGRAPH) ----
    def supports_prefill_graph_extend(self) -> bool:
        mamba_cache = self.state_pool.mamba_cache
        ok = (
            _EXTGRAPH
            and not self.is_draft_worker
            and self.prefill_backend == "cudnn"
            and all(conv.is_contiguous() for conv in mamba_cache.conv)
            and mamba_cache.temporal.is_contiguous()
        )
        rank0_log(f"GDP extend inside breakable prefill CUDA graphs: {'on' if ok else 'off'}")
        return ok

    def prefill_graph_extend_active(self) -> bool:
        return self.prefill_graph_metadata is not None

    def init_prefill_graph_metadata(self, forward_batch: ForwardBatch) -> GDPPrefillGraphMetadata:
        cache_indices = self._eg_cache_indices(forward_batch)
        meta = GDPPrefillGraphMetadata.allocate(
            num_tokens=forward_batch.positions.shape[0],
            max_seqs_cap=self.prefill_graph_max_seqs,
            track=get_exec().mamba.enable_mamba_extra_buffer,
            cache_index_dtype=cache_indices.dtype,
            device=self.device,
        )
        self._eg_fill(meta, forward_batch, cache_indices)
        return meta

    def refresh_prefill_graph_metadata(self, meta: GDPPrefillGraphMetadata, forward_batch: ForwardBatch) -> None:
        self._eg_fill(meta, forward_batch, self._eg_cache_indices(forward_batch))

    def _eg_cache_indices(self, forward_batch: ForwardBatch):
        cache_indices = self._translate_mamba_indices(
            self.req_to_token_pool.get_mamba_indices(forward_batch.req_pool_indices)
        )
        real_bs = forward_batch._original_batch_size
        if real_bs is not None and real_bs < cache_indices.shape[0]:
            cache_indices = cache_indices.clone()
            cache_indices[real_bs:] = -1
        return cache_indices

    def _eg_fill(self, meta: GDPPrefillGraphMetadata, forward_batch: ForwardBatch, cache_indices: torch.Tensor) -> None:
        if forward_batch.mamba_track_indices is not None:
            forward_batch.mamba_track_indices = self._translate_mamba_indices(forward_batch.mamba_track_indices)
        lens = list(forward_batch.extend_seq_lens_cpu)
        bs = len(lens)
        tracked, plan, cut = [], None, None
        if forward_batch.mamba_track_mask is not None:
            assert meta.track, "track batch replayed on a bucket captured without track tables"
            if self._has_cpu_prefill_track_metadata(forward_batch):
                mask = list(forward_batch.mamba_prefill_track_mask_cpu)
                tsl = list(forward_batch.mamba_track_seqlens_cpu)
                prefix = list(forward_batch.extend_prefix_lens_cpu)
            else:
                mask = forward_batch.mamba_track_mask[:bs].tolist()
                tsl = forward_batch.mamba_track_seqlens[:bs].tolist()
                prefix = forward_batch.extend_prefix_lens[:bs].tolist()
            chunk = mamba_cache_chunk_size()
            tracked = [(r, (tsl[r] - prefix[r]) // chunk * chunk) for r, m in enumerate(mask) if m]
        meta.fill(
            extend_seq_lens=lens,
            cache_indices=cache_indices,
            extend_prefix_lens=forward_batch.extend_prefix_lens,
            tracked=tracked,
            conv_len=self.conv_states_shape[-1],
            track_dst=forward_batch.mamba_track_indices,
        )
        if tracked:
            plan = build_gdp_track_plan(
                track_rows=[r for r, _ in tracked],
                track_seqlens=tsl,
                extend_lens=lens,
                prefix_lens=prefix,
                chunk_size=chunk,
                cache_indices=meta.cache_indices,
                track_dst=forward_batch.mamba_track_indices,
            )
            if plan.first_tokens is not None and bs == 1:
                cut = tracked[0][1]
        self._eg = _ExtState(meta=meta, bs=bs, real=sum(lens), plan=plan, cut=cut, idx32=meta.cache_idx32[:bs])
        self.prefill_graph_metadata = meta
        self.forward_metadata = ForwardMetadata(
            query_start_loc=meta.cu_seqlens,
            mamba_cache_indices=meta.cache_indices,
            mamba_track_indices=None
            if forward_batch.mamba_track_indices is None
            else meta.track_dst[: forward_batch.batch_size],
        )

    def _forward_extend_in_graph(self, layer, mixed_qkv, a, b, out_buf) -> torch.Tensor:
        """Everything of forward_extend that does not depend on the real token count, on the
        bucket's static tables; the FlashInfer call is one eager break (_gdp_prefill_break)."""
        meta = self.prefill_graph_metadata
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        if meta.track:
            gdp_track_conv_pre(conv_states, meta.pre_mode, meta.cache_indices, meta.track_dst)
            gdn_track_conv_window(
                conv_pool=conv_states,
                x=mixed_qkv,
                track_mode=meta.track_mode,
                track_conv_start=meta.track_conv_start,
                track_dst=meta.track_dst,
                num_tokens=meta.num_logical_tokens,
            )
        mixed = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            layer.conv_weights,
            layer.bias,
            activation=layer.activation,
            conv_states=conv_states,
            has_initial_state=meta.has_initial_state,
            cache_indices=meta.cache_indices,
            query_start_loc=meta.cu_seqlens,
            seq_lens_cpu=None,
            block_table=meta.conv_block_table,
        ).transpose(0, 1)[: mixed_qkv.shape[0]]
        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
        alpha, beta = gdp_gates(
            A_log=layer.A_log, dt_bias=layer.dt_bias, a=a, b=b, num_householder=self.num_householder
        )
        n = self.num_householder
        key = key.reshape(-1, key.shape[2], key.shape[3])
        value = value.reshape(-1, value.shape[2], value.shape[3])
        if out_buf is None:
            out = query.new_zeros(query.shape[0], value.shape[1], value.shape[2])
        else:
            out = out_buf.view(query.shape[0], value.shape[1], value.shape[2])
            out.zero_()
        self._gdp_prefill_break(query, key, value, alpha, beta, out, layer.layer_id)
        return out.unsqueeze(0)

    @eager_on_graph
    def _gdp_prefill_break(self, query, key, value, alpha, beta, out, layer_id) -> None:
        """The shape-dependent part of the extend, on the batch's real rows: SSM snapshot
        copies and the FlashInfer GDP pass(es). Padded rows of ``out`` stay zero."""
        st = self._eg
        n = self.num_householder
        real, bs, plan = st.real, st.bs, st.plan
        ssm_states = self.state_layer_cache(layer_id).temporal
        if plan is not None and plan.pre_src is not None:
            ssm_states[plan.pre_dst] = ssm_states[plan.pre_src]
        if plan is None or plan.first_tokens is None:
            self._gdp_call(query[:real], key[: real * n], value[: real * n], alpha[:real], beta[: real * n],
                           out[:real], ssm_states, st.idx32, st.meta.cu_seqlens[: bs + 1])
        elif st.cut is not None:
            cut = st.cut
            self._gdp_call(query[:cut], key[: cut * n], value[: cut * n], alpha[:cut], beta[: cut * n],
                           out[:cut], ssm_states, st.idx32, plan.first_cu_seqlens)
            ssm_states[plan.split_dst] = ssm_states[plan.split_src]
            self._gdp_call(query[cut:real], key[cut * n : real * n], value[cut * n : real * n], alpha[cut:real],
                           beta[cut * n : real * n], out[cut:real], ssm_states, st.idx32, plan.second_cu_seqlens)
        else:
            res = self._prefill_split(
                query[:real],
                key[: real * n].view(real, n, *key.shape[1:]),
                value[: real * n].view(real, n, *value.shape[1:]),
                alpha[:real],
                beta[: real * n],
                ssm_states,
                st.meta.cache_indices[:bs],
                plan,
            )
            out[:real].copy_(res)
        if plan is not None and plan.post_src is not None:
            ssm_states[plan.post_dst] = ssm_states[plan.post_src]

    def _gdp_call(self, q, k, v, alpha, beta, out, ssm_states, state_idx, cu_seqlens) -> None:
        from flashinfer import chunk_gated_delta_product

        chunk_gated_delta_product(
            q=q,
            k=k,
            v=v,
            g=alpha,
            beta=beta,
            num_householder=self.num_householder,
            initial_state=ssm_states,
            output_final_state=True,
            output_state=ssm_states,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            state_indices=state_idx,
            backend=self.prefill_backend,
            output=out,
        )

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        # An eager forward never runs on a graph bucket's tables.
        self.prefill_graph_metadata = None
        super().init_forward_metadata(forward_batch)
        self.track_plan = None
        self._g2 = None
        metadata = self.forward_metadata
        mode = forward_batch.forward_mode
        if (
            self.is_draft_worker
            or not metadata.has_mamba_track_mask
            or not mode.is_extend()
            or mode.is_target_verify()
        ):
            return
        if forward_batch.mamba_prefill_track_mask_cpu is not None:
            mask = forward_batch.mamba_prefill_track_mask_cpu
        else:
            mask = forward_batch.mamba_track_mask.tolist()
        self.track_plan = build_gdp_track_plan(
            track_rows=[i for i, tracked in enumerate(mask) if tracked],
            track_seqlens=(
                forward_batch.mamba_track_seqlens_cpu
                if forward_batch.mamba_track_seqlens_cpu is not None
                else forward_batch.mamba_track_seqlens.tolist()
            ),
            extend_lens=forward_batch.extend_seq_lens_cpu,
            prefix_lens=forward_batch.extend_prefix_lens_cpu,
            chunk_size=mamba_cache_chunk_size(),
            cache_indices=metadata.mamba_cache_indices,
            track_dst=forward_batch.mamba_track_indices,
        )

    def _layer_dims(self, layer: RadixLinearAttention) -> dict:
        return dict(
            num_householder=self.num_householder,
            num_heads=layer.num_v_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
        )

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        cache_indices = self.forward_metadata.mamba_cache_indices

        mixed = causal_conv1d_update(
            mixed_qkv,
            conv_states,
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices,
        )
        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
        out = gdp_decode_flashinfer(
            layer=layer,
            query=query,
            key=key,
            value=value,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
        )
        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices, layer.layer_id
        )
        return out.unsqueeze(0)

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_target_verify():
            return self._forward_target_verify(
                layer, forward_batch, mixed_qkv, a, b
            ).unsqueeze(0)
        if self.prefill_graph_metadata is not None:
            if _GDP_GLUE:
                from sglang.srt.layers.attention.linear.gdp_extend_glue import forward_extend_in_graph

                return forward_extend_in_graph(self, layer, mixed_qkv, a, b, kwargs.get("linear_attn_output"))
            return self._forward_extend_in_graph(
                layer, mixed_qkv, a, b, kwargs.get("linear_attn_output")
            )
        if _GDP_GLUE:
            mixed_qkv = mixed_qkv.contiguous()  # the mixer passes the strided projection; eager paths keep the stock layout
        metadata = self.forward_metadata
        plan = self.track_plan
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        cache_indices = metadata.mamba_cache_indices
        query_start_loc = metadata.query_start_loc

        if plan is not None:
            # The conv window ending at each snapshot point, from raw inputs.
            conv_states[plan.conv_dst] = mixed_qkv[
                metadata.track_conv_indices
            ].transpose(1, 2)
            if plan.pre_src is not None:
                # T == 0: no extend token precedes the snapshot, so the window is
                # the incoming one, read before causal_conv1d_fn updates it.
                conv_states[plan.pre_dst] = conv_states[plan.pre_src]
        mixed = causal_conv1d_fn(
            mixed_qkv.transpose(0, 1),
            layer.conv_weights,
            layer.bias,
            activation=layer.activation,
            conv_states=conv_states,
            has_initial_state=forward_batch.extend_prefix_lens > 0,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
        ).transpose(0, 1)[: mixed_qkv.shape[0]]
        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
        alpha, beta = gdp_gates(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            a=a,
            b=b,
            num_householder=self.num_householder,
        )
        if plan is not None and plan.pre_src is not None:
            ssm_states[plan.pre_dst] = ssm_states[plan.pre_src]
        if plan is None or plan.first_tokens is None:
            out = self._prefill(
                query,
                key,
                value,
                alpha,
                beta,
                ssm_states,
                cache_indices,
                query_start_loc,
            )
        else:
            out = self._prefill_split(
                query, key, value, alpha, beta, ssm_states, cache_indices, plan
            )
        if plan is not None and plan.post_src is not None:
            ssm_states[plan.post_dst] = ssm_states[plan.post_src]
        return out.unsqueeze(0)

    def _forward_target_verify(self, layer, forward_batch, mixed_qkv, a, b):
        if FUSE_GDP_VERIFY and mixed_qkv.stride(-1) == 1 and a.is_contiguous() and b.is_contiguous():
            return verify_cake(self, layer, forward_batch, mixed_qkv, a, b)
        metadata = self.forward_metadata
        if metadata.retrieve_parent_token is not None:
            raise NotImplementedError("GDP verify supports chain drafts (topk=1) only.")
        layer_cache = self.state_layer_cache(layer.layer_id)
        cache_indices = metadata.mamba_cache_indices
        num_draft_tokens = forward_batch.spec_info.draft_token_num
        batch = mixed_qkv.shape[0] // num_draft_tokens
        scratch_rows = select_verify_intermediate_state_indices(
            self.verify_intermediate_state_indices,
            forward_batch.req_pool_indices,
            cache_indices[:batch] >= 0,
            self.req_to_token_pool.size,
        )
        mixed = causal_conv1d_update(
            mixed_qkv.view(batch, num_draft_tokens, -1).transpose(1, 2),
            layer_cache.conv[0],
            layer.conv_weights,
            layer.bias,
            layer.activation,
            conv_state_indices=cache_indices[:batch],
            intermediate_conv_window=layer_cache.intermediate_conv_window[0],
            intermediate_state_indices=scratch_rows[:batch],
        )
        mixed = mixed.transpose(1, 2).reshape(mixed_qkv.shape[0], -1)
        query, key, value = gdp_split_conv_output(mixed, **self._layer_dims(layer))
        return gdp_verify_flashinfer(
            layer=layer,
            query=query,
            key=key,
            value=value,
            a=a,
            b=b,
            ssm_states=layer_cache.temporal,
            cache_indices=cache_indices,
            scratch=layer_cache.intermediate_ssm,
            scratch_rows=scratch_rows,
            num_draft_tokens=num_draft_tokens,
        )

    def _prefill(
        self, query, key, value, alpha, beta, ssm_states, cache_indices, cu_seqlens
    ) -> torch.Tensor:
        return gdp_prefill_flashinfer(
            query=query,
            key=key,
            value=value,
            alpha=alpha,
            beta=beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=cu_seqlens,
            backend=self.prefill_backend,
        )

    def _prefill_split(
        self, query, key, value, alpha, beta, ssm_states, cache_indices, plan
    ) -> torch.Tensor:
        beta = beta.view(query.shape[0], self.num_householder, -1)

        def run(tokens, slots, cu_seqlens):
            return self._prefill(
                query.index_select(0, tokens),
                key.index_select(0, tokens),
                value.index_select(0, tokens),
                alpha.index_select(0, tokens),
                beta.index_select(0, tokens).flatten(0, 1),
                ssm_states,
                slots,
                cu_seqlens,
            )

        out = query.new_empty(query.shape[0], value.shape[2], value.shape[3])
        out[plan.first_tokens] = run(
            plan.first_tokens, cache_indices, plan.first_cu_seqlens
        )
        ssm_states[plan.split_dst] = ssm_states[plan.split_src]
        out[plan.second_tokens] = run(
            plan.second_tokens, plan.split_src, plan.second_cu_seqlens
        )
        return out
