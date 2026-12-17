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
"""Nemotron Shortcut: the GDP / SDSA hybrid text stack and the Pixtral vision tower.

Tensor parallel shards GDP and attention by head and the experts by intermediate
size, or by expert under --ep-size; the SDSA indexer, the MoE router and latent
projections are replicated. Under attention DP, GDP, attention and the dense MLPs
shard over the attention-TP group, and the MoE gathers every DP rank's tokens.
"""

from __future__ import annotations

import functools
import logging
import os
from array import array
from collections.abc import Iterable
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.srt.configs.nemotron_shortcut import (
    GDP_LAYER_TYPES,
    MOE_LAYER_TYPES,
    gdp_conv_dim,
    gdp_key_dim,
    gdp_value_dim,
)
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.layers.dp_attention import (
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_dp_attention_enabled,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import TopK
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import general_mm_embed_routine, pad_mm_tokens
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.nemotron_shortcut_vision import (
    NemotronShortcutMultiModalProjector,
    nemotron_shortcut_image_features,
)
from sglang.srt.models.pixtral import PixtralHFVisionModel
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# Fused wide-residual / router / relu2 glue kernels (default off).
from sglang.srt.layers.attention.linear import gdp_verify_fused as _gv  # noqa: E402
from sglang.srt.models import nemotron_shortcut_quant as _fq  # noqa: E402
from sglang.srt.models import nemotron_shortcut_fused as _fz  # noqa: E402
from sglang.srt.models import nemotron_shortcut_sp as _sp  # noqa: E402

_FUSE = _fz.FUSE_GLUE
_FUSE_GDP_VERIFY = _gv.FUSE_GDP_VERIFY and _FUSE
_FUSE_QUANT = _fq.FUSE_DECODE_QUANT and _FUSE
_QUANT_MAX_ROWS = 1024  # decode / verify sized steps only; prefill keeps the stock quant
# SGLANG_OPT_NEMOTRON_SHORTCUT_DECODE_BUNDLE=1: bit-exact decode launch merges (F3: each layer's closing wide_step write
# runs in the same launch as the next layer's reads; GDP verify glue folded into the conv launch, see
# gdp_verify_fused.py). Needs SGLANG_OPT_NEMOTRON_SHORTCUT_FUSE_GLUE=1. Default off.
_DECODE_BUNDLE = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_DECODE_BUNDLE", "0") == "1" and _FUSE
# Run the independent small GEMM chains of a MoE block concurrently inside the decode CUDA
# graph (router || fc1, shared expert || routed experts). Same kernels, same inputs, so
# bit-identical; only the graph topology changes. Default off.
# SGLANG_OPT_NEMOTRON_SHORTCUT_GEMM_OVERLAP bitmask: 1 = fc1 beside router+topk, 2 = shared expert beside the routed branch
# (4 = SDSA indexer q/k projections beside qkv; 8 = router/top-k/fc1 of the routed branch beside the
# mixer, which only needs the block input; 14 is the recommended setting).
_GEMM_OVERLAP_MASK = int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_GEMM_OVERLAP", "0") or 0) & 15
_GEMM_OVERLAP = _GEMM_OVERLAP_MASK != 0 and _FUSE
# Breakable prefill CUDA graph for the target (see NemotronShortcutModel.layers).
_PREFILL_PCG = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_PREFILL_PCG", "0") == "1"
_GATED_NORM_QUANT = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_GATED_NORM_QUANT", "0") == "1"  # gated norm + NVFP4 quant for out_proj in one launch (layernorm_gated.py), decode verify only
_K1_LOGGED: list = []
_GDP_GLUE = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_GDP_GLUE", "0") == "1"  # strided GDP projections (gdp_extend_glue.py)
_OV_STREAMS: dict = {}


def _ov_streams():
    dev = torch.cuda.current_device()
    st = _OV_STREAMS.get(dev)
    if st is None:
        st = _OV_STREAMS[dev] = (torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.Stream())
    return st


def _decode_like(forward_batch) -> bool:
    """Full-CUDA-graph step kinds (decode, target-verify, draft-extend). Prefill is captured piecewise,
    where a fork/join could straddle graph pieces, so it never overlaps."""
    fm = getattr(forward_batch, "forward_mode", None)
    if fm is None:
        return False
    return any(
        bool(getattr(fm, n)()) for n in ("is_decode_or_idle", "is_target_verify", "is_draft_extend_v2") if hasattr(fm, n)
    )


def _row_partial(lin, x):
    """RowParallelLinear.forward up to (excluding) the all-reduce, for the non-DP-attention
    TP layout; the matching reduction is `_row_reduce`."""
    from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
    from sglang.srt.layers.dp_attention import is_allocation_symmetric

    with use_symmetric_memory(
        get_parallel().tp_group,
        disabled=lin.tp_group is None or not is_allocation_symmetric(),
    ):
        return lin.quant_method.apply(lin, x, bias=None)


def _row_reduce(lin, out):
    from sglang.srt.distributed.utils import get_group_rank_size
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce

    _, tp_size = get_group_rank_size(lin.tp_group)
    if ((lin.reduce_results and tp_size > 1) or lin.use_decode_attn_tp) and not should_skip_mlp_all_reduce():
        if lin.parallel_group == "tp":
            return get_parallel().tp_group.all_reduce(out)
        return tensor_model_parallel_all_reduce(out)
    return out


def _fp4_gs(lin) -> Optional[torch.Tensor]:
    """The activation global scale of an NVFP4 W4A4 linear that can take an in-register
    quantized (Fp4Act) input, else None."""
    c = lin.__dict__.get("_ns_gs", 0)
    if isinstance(c, int):
        from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod

        qm = getattr(lin, "quant_method", None)
        ok = (
            isinstance(qm, ModelOptFp4LinearMethod)
            and qm.quant_mode == "w4a4"
            and not qm.quant_config.is_awq
            and not get_fp4_gemm_runner_backend().is_marlin()
            and lin.input_size_per_partition % 64 == 0
            and getattr(lin, "weights_padding_cols", 0) == 0
        )
        c = lin.input_scale_inv if ok else None
        if ok:
            lin._accepts_prequantized_fp4 = True
        lin.__dict__["_ns_gs"] = c
    return c


def _dp_attention_active() -> bool:
    return is_dp_attention_enabled() and get_parallel().attn_dp_size > 1


# SGLANG_OPT_NEMOTRON_SHORTCUT_DP_FUSE_LAYERS=1 (default off): keep the fused wide-residual layer path under attention DP.
# Ranks with zero rows (idle) and the shared-expert quantized read stay on the unfused path.
_DP_FUSE_LAYERS = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_DP_FUSE_LAYERS", "0") == "1"


# SGLANG_OPT_NEMOTRON_SHORTCUT_DP_MOE_RS=1 (default off, attention DP only): gather just the routed input, reduce-scatter the
# routed latent back to the owner ranks, and run fc2 and the shared expert on each rank's own rows (the shared
# expert shards over the attention-TP group, so changing the flag changes the weight layout). Default: the
# whole MoE block runs on every rank's gathered tokens.
_DP_MOE_RS = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_DP_MOE_RS", "0") == "1"


def _fuse_layers(rows: Optional[int] = None) -> bool:
    """Fused wide-residual layer path; falls back to the unfused path under DP
    attention (per-rank row counts differ and idle ranks have no rows) unless
    SGLANG_OPT_NEMOTRON_SHORTCUT_DP_FUSE_LAYERS=1, which keeps it for ranks that have rows."""
    if not _dp_attention_active():
        return _FUSE
    return _FUSE and _DP_FUSE_LAYERS and rows is not None and rows > 0


def clamped_relu2(x: torch.Tensor, clamp_value: float) -> torch.Tensor:
    """Soft-clamped squared ReLU, relu(c * tanh(x / c))^2, with the soft clamp
    taken in FP32 as in the reference."""
    if _FUSE and clamp_value is not None and x.dtype == torch.bfloat16 and x.is_contiguous():
        return _fz.clamped_relu2_fused(x, clamp_value)
    if clamp_value is not None:
        x = (clamp_value * torch.tanh(x.float() / clamp_value)).to(x.dtype)
    return torch.square(F.relu(x))


# ---------------------------------------------------------------------------
# Wide (multi-stream) residual
# ---------------------------------------------------------------------------


def _split_streams(streams: torch.Tensor, num_streams: int) -> torch.Tensor:
    # Explicit width: an idle attention-DP rank passes zero rows.
    return streams.view(streams.shape[0], num_streams, streams.shape[1] // num_streams)


class NemotronShortcutWideResidualRead(nn.Module):
    """sum_k sigmoid(logit_k) * stream_k; the shortcut-MoE routed read and
    the final readout."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.logit = nn.Parameter(torch.empty(self.num_streams, dtype=torch.float32))
        # Branches run in the model dtype also when the streams are FP32.
        self.out_dtype = torch.get_default_dtype()

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(self.logit).to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)

    def fused_coeff(self) -> torch.Tensor:
        c = self.__dict__.get("_fz_coeff")
        if c is None:
            c = self.__dict__["_fz_coeff"] = _fz.read_coeff(self.logit.data)
        return c


class NemotronShortcutWideResidualConnection(nn.Module):
    """Branch read with its own coefficients; write Y_k = gamma_k X_k + 2 sigmoid(w_k) U."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.max_forget = config.wide_residual_retention_max_forget
        shape = (self.num_streams,)
        self.read_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.write_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.retention_logit = nn.Parameter(torch.empty(shape, dtype=torch.float32))
        self.out_dtype = torch.get_default_dtype()

    def fused_read_coeff(self) -> torch.Tensor:
        c = self.__dict__.get("_fz_rc")
        if c is None:
            c = self.__dict__["_fz_rc"] = _fz.read_coeff(self.read_logit.data)
        return c

    def fused_write_coeffs(self):
        c = self.__dict__.get("_fz_wc")
        if c is None:
            c = self.__dict__["_fz_wc"] = _fz.write_coeffs(self)
        return c

    def read(self, streams: torch.Tensor) -> torch.Tensor:
        factors = torch.sigmoid(self.read_logit).to(streams.dtype)
        read = torch.matmul(factors, _split_streams(streams, self.num_streams))
        return read.to(self.out_dtype)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        split = _split_streams(streams, self.num_streams)
        write = (2.0 * torch.sigmoid(self.write_logit)).to(streams.dtype)
        retention = 1.0 - self.max_forget * torch.sigmoid(-self.retention_logit)
        split = split * retention.to(streams.dtype).view(1, -1, 1)
        out = torch.addcmul(
            split, update.to(streams.dtype).unsqueeze(1), write.view(1, -1, 1)
        )
        return out.view(streams.shape)


# ---------------------------------------------------------------------------
# Branches
# ---------------------------------------------------------------------------


class NemotronShortcutMLP(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        intermediate_size: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        parallel_group: Optional[str] = None,
    ):
        super().__init__()
        self.clamp_value = config.activation_clamp_value
        self.up_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=intermediate_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            prefix=add_prefix("up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group=parallel_group,
            use_dp_attention_reduce=(
                parallel_group == "attn_tp" and is_dp_attention_enabled()
            ),
            prefix=add_prefix("down_proj", prefix),
        )

    def forward_partial(self, x: torch.Tensor) -> torch.Tensor:
        """up -> relu2 (+ NVFP4 quant) -> down, without the TP all-reduce (see _row_reduce)."""
        x, _ = self.up_proj(x)
        if (
            _FUSE_QUANT
            and self.clamp_value is not None
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.shape[0] <= _QUANT_MAX_ROWS
            and (gs := _fp4_gs(self.down_proj)) is not None
        ):
            return _row_partial(self.down_proj, _fz.clamped_relu2_fp4(x, self.clamp_value, gs))
        return _row_partial(self.down_proj, clamped_relu2(x, self.clamp_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 0:  # idle DP rank
            return x
        x, _ = self.up_proj(x)
        if (
            _FUSE_QUANT
            and self.clamp_value is not None
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.shape[0] <= _QUANT_MAX_ROWS
            and (gs := _fp4_gs(self.down_proj)) is not None
        ):
            x, _ = self.down_proj(_fz.clamped_relu2_fp4(x, self.clamp_value, gs))
            return x
        x, _ = self.down_proj(clamped_relu2(x, self.clamp_value))
        return x


class _Conv1dWeight(nn.Module):
    """Holds the depthwise conv weight under the checkpoint's `conv1d.weight` name."""

    def __init__(self, conv_dim: int, kernel: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(conv_dim, 1, kernel))


class NemotronShortcutGDPMixer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        n = config.gdp_num_householder
        tp_size = get_parallel().attn_tp_size
        # This rank's heads; every per-head block of in_proj and conv1d is
        # sharded on its own (gdp_in_proj_blocks).
        self.num_heads = config.gdp_num_heads // tp_size
        self.value_dim = gdp_value_dim(config) // tp_size
        self.conv_dim = gdp_conv_dim(config) // tp_size
        self.g_clamp_value = config.gdp_g_clamp_value
        # in_proj rows: [z, V_0..V_{n-1}, K_0..K_{n-1}, Q, b_0..b_{n-1}, a].
        self.split_sizes = [
            self.value_dim,
            self.conv_dim,
            n * self.num_heads,
            self.num_heads,
        ]
        self.in_proj = ColumnParallelLinear(
            input_size=config.hidden_size,
            output_size=sum(rows for rows, _ in gdp_in_proj_blocks(config)),
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("in_proj", prefix),
        )
        # Verify consumes in_proj's padded-N output through strided views (no slice copy).
        self.in_proj._ns_view_out = _FUSE_GDP_VERIFY
        self.conv1d = _Conv1dWeight(self.conv_dim, config.gdp_conv_kernel)
        # FP32 so FlashInfer's decode kernel reads them in place.
        self.A_log = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(self.num_heads, dtype=torch.float32))
        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.gdp_norm_eps,
            group_size=config.gdp_head_dim,
            norm_before_gate=False,
            activation="swish",
        )
        self.out_proj = RowParallelLinear(
            input_size=gdp_value_dim(config),
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("out_proj", prefix),
        )
        self.attn = RadixLinearAttention(
            layer_id=layer_id,
            num_q_heads=self.num_heads,
            num_k_heads=self.num_heads,
            num_v_heads=self.num_heads,
            head_q_dim=config.gdp_key_head_dim,
            head_k_dim=config.gdp_key_head_dim,
            head_v_dim=config.gdp_head_dim,
            conv_weights=self.conv1d.weight.view(self.conv_dim, -1),
            bias=None,
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch, skip_reduce: bool = False
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:  # idle DP rank
            return hidden_states
        projected, _ = self.in_proj(hidden_states)
        z, mixed_vkq, b, a = projected.split(self.split_sizes, dim=-1)
        if (
            _FUSE_GDP_VERIFY
            and self.g_clamp_value is not None
            and a.dtype == torch.bfloat16
            and a.stride(-1) == 1
            and b.stride(-1) == 1
            and forward_batch.forward_mode.is_target_verify()
        ):
            # Verify glue fused (gdp_verify_fused.py): strided q/k/v/z consumed in place.
            gates = _gv.gates_defer if _gv.DECODE_BUNDLE else _gv.gates_prep
            a, b = gates(a, b, self._decay_bound())
            core = self.attn(forward_batch, mixed_qkv=mixed_vkq, a=a, b=b)
            core = core.reshape(-1, self.value_dim)
            if _GATED_NORM_QUANT and (gs := _fp4_gs(self.out_proj)) is not None:
                from sglang.kernels.ops.attention.fla.layernorm_gated import ns_gated_rmsnorm_fp4

                r = ns_gated_rmsnorm_fp4(core, self.norm.weight, z, self.norm.eps, self.norm.group_size, gs)
                if r is not None:
                    if not _K1_LOGGED:
                        _K1_LOGGED.append(1)
                        print("NEMOTRON_SHORTCUT_GATED_NORM_QUANT gated-norm+fp4 fused path active", flush=True)
                    return self.out_proj(_fz.Fp4Act((r[0], r[1].view(torch.float8_e4m3fn))))[0]
            return self.out_proj(self.norm(core, z))[0]
        if self.g_clamp_value is not None:
            a = self._clamp_decay_input(a)
        fm = forward_batch.forward_mode
        if _GDP_GLUE and fm.is_extend() and not fm.is_target_verify():  # strided projection read in place (gdp_extend_glue.py); the eager GDP paths make their own copy
            core = self.attn(forward_batch, mixed_qkv=mixed_vkq, a=a, b=b)
            core = core.reshape(-1, self.value_dim)
            core = self.norm(core, z)
        else:
            core = self.attn(forward_batch, mixed_qkv=mixed_vkq.contiguous(), a=a, b=b)
            core = core.reshape(-1, self.value_dim)
            core = self.norm(core, z.contiguous())
        out, _ = self.out_proj(core, skip_all_reduce=skip_reduce)
        return out

    def _decay_bound(self) -> torch.Tensor:
        b = self.__dict__.get("_fz_bound")
        if b is None:
            b = self.__dict__["_fz_bound"] = _fz.decay_bound(
                self.A_log.data, self.dt_bias.data, self.g_clamp_value
            )
        return b

    def _clamp_decay_input(self, a: torch.Tensor) -> torch.Tensor:
        """g.clamp_min(-c) applied through a: the kernels form
        g = -exp(A_log) * softplus(a + dt_bias), so g >= -c is exactly
        a <= log(expm1(c * exp(-A_log))) - dt_bias."""
        if _FUSE and a.dtype == torch.bfloat16 and a.stride(-1) == 1:
            b = self.__dict__.get("_fz_bound")
            if b is None:
                b = self.__dict__["_fz_bound"] = _fz.decay_bound(
                    self.A_log.data, self.dt_bias.data, self.g_clamp_value
                )
            return _fz.clamp_decay_fused(a, b)
        bound = torch.expm1(self.g_clamp_value * torch.exp(-self.A_log))
        upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
        return torch.minimum(a.float(), upper - self.dt_bias).to(a.dtype)


def gdp_in_proj_blocks(config: PretrainedConfig) -> list[tuple[int, int]]:
    """in_proj's full-size row blocks as (rows, num_householder): each
    householder slot of a block is head-major and sharded on its own."""
    n = config.gdp_num_householder
    heads = config.gdp_num_heads
    return [
        (gdp_value_dim(config), 1),
        (n * gdp_value_dim(config), n),
        (n * gdp_key_dim(config), n),
        (gdp_key_dim(config), 1),
        (n * heads, n),
        (heads, 1),
    ]


def shard_gdp_rows(
    loaded_weight: torch.Tensor, blocks: list[tuple[int, int]], rank: int, size: int
) -> torch.Tensor:
    """This rank's heads from every householder slot of every block."""
    shards = []
    offset = 0
    for rows, householder in blocks:
        per_slot = rows // householder
        shard = per_slot // size
        for slot in range(householder):
            start = offset + slot * per_slot + rank * shard
            shards.append(loaded_weight[start : start + shard])
        offset += rows
    return torch.cat(shards, dim=0)


class NemotronShortcutAttention(nn.Module):
    """NoPE attention: position information only enters the model through the
    GDP mixers."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        use_sdsa: bool = True,
    ):
        super().__init__()
        tp_size = get_parallel().attn_tp_size
        self.head_dim = config.head_dim
        # This rank's query heads; the one KV head is replicated.
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            config.num_key_value_heads,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            input_size=config.num_attention_heads * self.head_dim,
            output_size=config.hidden_size,
            bias=False,
            quant_config=quant_config,
            parallel_group="attn_tp",
            use_dp_attention_reduce=is_dp_attention_enabled(),
            prefix=add_prefix("o_proj", prefix),
        )
        # SDSA: the indexer's one-head query/key pick each query's top-k keys
        # (layers/attention/sdsa_backend.py).
        self.indexer = (
            NemotronShortcutIndexer(
                config, quant_config=quant_config, prefix=add_prefix("indexer", prefix)
            )
            if use_sdsa
            else None
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch, skip_reduce: bool = False
    ) -> torch.Tensor:
        if hidden_states.shape[0] == 0:  # idle DP rank
            return hidden_states
        ov = (
            _GEMM_OVERLAP_MASK & 4
            and self.indexer is not None
            and _decode_like(forward_batch)
            and 0 < hidden_states.shape[0] <= _QUANT_MAX_ROWS
            and torch.cuda.is_current_stream_capturing()
        )
        if ov:  # indexer q / k projections beside the qkv chain (independent, same input)
            cur = torch.cuda.current_stream()
            s1, s2, s3 = _ov_streams()
            s1.wait_stream(cur)
            s2.wait_stream(cur)
            with torch.cuda.stream(s1):
                index_q, _ = self.indexer.q_proj(hidden_states)
            with torch.cuda.stream(s2):
                index_k, _ = self.indexer.k_proj(hidden_states)
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.indexer is None:
            out = self.attn(q, k, v, forward_batch)
        else:
            if ov:
                cur.wait_stream(s1)
                cur.wait_stream(s2)
            else:
                index_q, _ = self.indexer.q_proj(hidden_states)
                index_k, _ = self.indexer.k_proj(hidden_states)
            out = self.attn(
                q, k, v, forward_batch, sdsa_index_q=index_q, sdsa_index_k=index_k
            )
        out, _ = self.o_proj(out, skip_all_reduce=skip_reduce)
        return out


class NemotronShortcutIndexer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.q_proj = ReplicatedLinear(
            config.hidden_size,
            config.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("q_proj", prefix),
        )
        self.k_proj = ReplicatedLinear(
            config.hidden_size,
            config.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("k_proj", prefix),
        )


def route_logit_space(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select topk(logits + bias), weight by the unbiased sigmoid scores
    (routed_scaling_factor is applied by the caller)."""
    logits = gating_output.float()
    topk_ids = torch.topk(logits + bias, k=topk, dim=-1, sorted=False)[1]
    topk_weights = logits.gather(1, topk_ids).sigmoid()
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_weights, topk_ids.to(torch.int32)


def route_logit_space_fused(
    *,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """route_logit_space as one kernel (selection order differs: descending)."""
    return _fz.route_logit_topk(
        gating_output.float().contiguous(), bias, topk, renormalize
    )


def _check_clamped_relu2_backend() -> None:
    """The experts' soft-clamped squared ReLU runs on FlashInfer's CuTe-DSL
    NVFP4 / MXFP8 MoE and on Triton (BF16 experts, as in the MTP head)."""
    backend = get_moe_runner_backend()
    if backend.is_flashinfer_cutedsl() or backend.is_triton():
        return
    raise ValueError(
        "Nemotron Shortcut experts use a soft-clamped squared ReLU; launch with "
        "--moe-runner-backend flashinfer_cutedsl (triton for BF16 experts) "
        "and --speculative-moe-runner-backend triton."
    )


class NemotronShortcutMoE(nn.Module):
    """Latent MoE: route at model width, run the experts in the latent space,
    RMSNorm the latent sum, project back; the shared expert reads its own input."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        _check_clamped_relu2_backend()
        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            reduce_results=False,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            gemm1_clamp_limit=config.activation_clamp_value,
            layer_id=layer_id,
            is_gated=False,
            routing_method_type=RoutingMethodType.DeepSeekV3,
            routed_scaling_factor=self.routed_scaling_factor,
        )
        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=config.num_experts_per_tok > 1,
            scoring_func="sigmoid",
            custom_routing_function=functools.partial(
                route_logit_space_fused if _FUSE else route_logit_space,
                bias=self.gate.e_score_correction_bias,
            ),
            routed_scaling_factor=self.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=(
                self.experts.should_fuse_routed_scaling_factor_in_topk
            ),
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )
        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc1_latent_proj", prefix),
        )
        self.fc2_norm = RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
        self.fc2_latent_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc2_latent_proj", prefix),
        )
        self.shared_experts = NemotronShortcutMLP(
            config,
            intermediate_size=config.moe_shared_expert_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
            parallel_group="attn_tp" if (_DP_MOE_RS and get_parallel().attn_dp_size > 1) else None,
        )
        # Each rank's experts give a partial latent sum, reduced before fc2_norm.
        self.reduce_routed = get_parallel().tp_size > 1
        # The experts and shared expert span the whole TP group, so under
        # attention DP every DP rank's tokens are gathered around them.
        self.gather_tokens = get_parallel().attn_dp_size > 1
        self.dp_rs = self.gather_tokens and _DP_MOE_RS

    def routed_prep(self, routed_input: torch.Tensor):
        """Router + top-k + fc1 latent projection: everything of the routed branch before the experts."""
        # Megatron routes in FP32; BF16 operands with FP32 accumulation match it.
        router_logits = torch.mm(
            routed_input, self.gate.weight.t(), out_dtype=torch.float32
        )
        topk_output = self.topk(routed_input, router_logits)
        latent, _ = self.fc1_latent_proj(routed_input)
        return latent, topk_output

    def _routed_latent(self, routed_input: torch.Tensor) -> torch.Tensor:
        """This rank's partial sum over its experts for the given rows."""
        latent, topk_output = self.routed_prep(routed_input)
        return self.experts(latent, topk_output)

    def overlap_ok(self, rows: int, forward_batch=None) -> bool:
        return (
            _GEMM_OVERLAP
            and not self.gather_tokens
            and _decode_like(forward_batch)
            and self.shared_experts is not None
            and 0 < rows <= _QUANT_MAX_ROWS
            and torch.cuda.is_current_stream_capturing()
        )

    def forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        defer_shared_add: bool = False,
        pre=None,
    ):
        if self.dp_rs:
            return self._forward_dp_rs(routed_input, shared_input, forward_batch, defer_shared_add)
        if self.gather_tokens:
            # Attention DP: the whole block runs on every DP rank's tokens, then each
            # rank keeps its own rows. With defer_shared_add (SGLANG_OPT_NEMOTRON_SHORTCUT_DP_FUSE_LAYERS)
            # the shared expert is added here, as in the unfused path, and None is
            # returned in its place.
            same_input = shared_input is routed_input
            routed_input = _gather_dp_tokens(routed_input, forward_batch)
            shared_input = (
                routed_input
                if same_input
                else _gather_dp_tokens(shared_input, forward_batch)
            )
            out = self._forward(routed_input, shared_input)
            local = get_local_dp_buffer(get_parallel().tp_group)
            dp_scatter(
                local_tokens=local, global_tokens=out, forward_batch=forward_batch
            )
            return (local, None) if defer_shared_add else local
        return self._forward(routed_input, shared_input, forward_batch, defer_shared_add, pre)

    def _forward_dp_rs(self, routed_input, shared_input, forward_batch, defer_shared_add: bool):
        """SGLANG_OPT_NEMOTRON_SHORTCUT_DP_MOE_RS: one gather (routed input) and one reduce-scatter (latent) per MoE block;
        fc2 and the shared expert see only this rank's rows."""
        rows = routed_input.shape[0]
        global_input = _gather_dp_tokens(routed_input, forward_batch)
        partial = self._routed_latent(global_input)
        local = get_local_dp_buffer(get_parallel().tp_group, hidden_size=partial.shape[-1])
        dp_reduce_scatter_tensor(local, partial)
        routed = local[:rows]
        if rows == 0:  # idle DP rank
            empty = routed_input.new_empty((0, routed_input.shape[-1]))
            return (empty, None) if defer_shared_add else empty
        if self.fc2_norm is not None:
            routed = self.fc2_norm(routed)
        out, _ = self.fc2_latent_proj(routed)
        shared = (
            self.shared_experts(shared_input) if self.shared_experts is not None else None
        )
        if defer_shared_add:
            return out, shared
        return out if shared is None else out + shared

    def _forward(
        self,
        routed_input: torch.Tensor,
        shared_input: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        defer_shared_add: bool = False,
        pre=None,
    ):
        if defer_shared_add and self.overlap_ok(routed_input.shape[0], forward_batch):
            return self._forward_overlap(routed_input, shared_input, pre)
        routed = self._routed_latent(routed_input)
        if self.reduce_routed:
            routed = tensor_model_parallel_all_reduce(routed)
        if self.fc2_norm is not None:
            routed = self.fc2_norm(routed)
        out, _ = self.fc2_latent_proj(routed)
        shared = (
            self.shared_experts(shared_input) if self.shared_experts is not None else None
        )
        if defer_shared_add:
            return out, shared
        if shared is not None:
            out = out + shared
        return out

    def forward_sp(self, routed_input: torch.Tensor, shared_input):
        """Extend SP residual (nemotron_shortcut_sp.py): the routed branch is unchanged (its latent all-reduce stays);
        returns (fc2 output, replicated, and this rank's shared-expert partial, not reduced)."""
        routed = self._routed_latent(routed_input)
        if self.reduce_routed:
            routed = tensor_model_parallel_all_reduce(routed)
        if self.fc2_norm is not None:
            routed = self.fc2_norm(routed)
        out, _ = self.fc2_latent_proj(routed)
        shared = self.shared_experts.forward_partial(shared_input) if self.shared_experts is not None else None
        return out, shared

    def _forward_overlap(self, routed_input: torch.Tensor, shared_input: torch.Tensor, pre=None):
        """Decode-graph topology: the shared expert (side stream 2) runs beside the whole routed
        branch, and fc1 (side stream 1) beside the router + top-k. Kernels, operands and all-reduce
        order are unchanged (no collective runs off the main stream)."""
        cur = torch.cuda.current_stream()
        s1, s2, s3 = _ov_streams()
        ov_fc1, ov_shared = bool(_GEMM_OVERLAP_MASK & 1), bool(_GEMM_OVERLAP_MASK & 2)
        if ov_shared:
            s2.wait_stream(cur)
            with torch.cuda.stream(s2):
                shared_partial = self.shared_experts.forward_partial(shared_input)
        if pre is not None:  # prepared beside the mixer on s3 (see ShortcutMoELayer._forward_fused)
            cur.wait_stream(s3)
            latent, topk_output = pre
        else:
            if ov_fc1:
                s1.wait_stream(cur)
                with torch.cuda.stream(s1):
                    latent, _ = self.fc1_latent_proj(routed_input)
            else:
                latent, _ = self.fc1_latent_proj(routed_input)
            router_logits = torch.mm(routed_input, self.gate.weight.t(), out_dtype=torch.float32)
            topk_output = self.topk(routed_input, router_logits)
            if ov_fc1:
                cur.wait_stream(s1)
        routed = self.experts(latent, topk_output)
        if self.reduce_routed:
            routed = tensor_model_parallel_all_reduce(routed)
        if self.fc2_norm is not None:
            routed = self.fc2_norm(routed)
        out, _ = self.fc2_latent_proj(routed)
        if ov_shared:
            cur.wait_stream(s2)
        else:
            shared_partial = self.shared_experts.forward_partial(shared_input)
        shared = _row_reduce(self.shared_experts.down_proj, shared_partial)
        return out, shared


def _gather_dp_tokens(
    local_tokens: torch.Tensor, forward_batch: ForwardBatch
) -> torch.Tensor:
    global_tokens = get_global_dp_buffer(get_parallel().tp_group)
    dp_gather_replicate(
        global_tokens=global_tokens,
        local_tokens=local_tokens,
        forward_batch=forward_batch,
    )
    return global_tokens


# ---------------------------------------------------------------------------
# Blocks
# ---------------------------------------------------------------------------


def _build_mixer(config, layer_type, layer_id, quant_config, prefix) -> nn.Module:
    if layer_type in GDP_LAYER_TYPES:
        return NemotronShortcutGDPMixer(
            config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
        )
    return NemotronShortcutAttention(
        config, layer_id, quant_config, prefix=add_prefix("self_attn", prefix)
    )


class NemotronShortcutSingleBranchLayer(nn.Module):
    """linear_attention and mlp blocks: read, norm, branch, write."""

    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_connection = NemotronShortcutWideResidualConnection(config)
        self.is_mlp = layer_type == "mlp"
        self.uses_gdp = not self.is_mlp
        if self.is_mlp:
            # Local tokens: no DP gather, so the MLP shards over attention TP.
            self.mlp = NemotronShortcutMLP(
                config,
                intermediate_size=config.intermediate_size,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group="attn_tp",
            )
        else:
            self.mixer = NemotronShortcutGDPMixer(
                config, layer_id, quant_config, prefix=add_prefix("mixer", prefix)
            )

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_idle():
            return streams
        if _fuse_layers(streams.shape[0]) and streams.dtype == torch.float32 and streams.is_contiguous():
            return self._forward_fused(streams, forward_batch)
        branch_input = self.input_layernorm(self.residual_connection.read(streams))
        if self.is_mlp:
            update = self.mlp(branch_input)
        else:
            update = self.mixer(branch_input, forward_batch)
        return self.residual_connection.write(streams, update)

    def bundle_ok(self, streams):
        return _fuse_layers(streams.shape[0]) and streams.dtype == torch.float32 and streams.is_contiguous()

    def first_reads(self, rows):
        rc = self.residual_connection
        ln = self.input_layernorm
        read = (rc.fused_read_coeff(), ln.weight.data)
        if _FUSE_QUANT and rows <= _QUANT_MAX_ROWS and (self.uses_gdp or self.is_mlp):
            gs = _fp4_gs(self.mlp.up_proj if self.is_mlp else self.mixer.in_proj)
            if gs is not None:
                read = read + (gs, False)
        return ln.variance_epsilon, [read]

    def forward_sp(self, streams, forward_batch, c, pend):
        """streams: this rank's row shard [M/tp, 3H] fp32; pend: previous layer's closing write (shard)."""
        rc = self.residual_connection
        ln = self.input_layernorm
        read = (rc.fused_read_coeff(), ln.weight.data)
        if self.uses_gdp or self.is_mlp:
            gs = _fp4_gs(self.mlp.up_proj if self.is_mlp else self.mixer.in_proj)
            if gs is not None:
                read = read + (gs, False)
        streams, (shard_in,) = _fz.wide_step(streams, eps=ln.variance_epsilon, write=pend, reads=[read])
        x = c.gather_act(shard_in, 1)
        if self.is_mlp:
            partial = self.mlp.forward_partial(x)
        else:
            partial = self.mixer(x, forward_batch, skip_reduce=True)
        u = c.reduce_scatter(partial.to(torch.bfloat16))
        gamma, wgt = rc.fused_write_coeffs()
        return streams, (u, None, gamma, wgt)

    def _forward_fused(self, streams, forward_batch, pre_reads=None, defer_write=False):
        rc = self.residual_connection
        ln = self.input_layernorm
        if pre_reads is None:
            eps, reads = self.first_reads(streams.shape[0])
            _, (branch_input,) = _fz.wide_step(streams, eps=eps, reads=reads)
        else:
            (branch_input,) = pre_reads
        if self.is_mlp:
            update = self.mlp(branch_input)
        else:
            update = self.mixer(branch_input, forward_batch)
        gamma, wgt = rc.fused_write_coeffs()
        write = (update.to(torch.bfloat16).contiguous(), None, gamma, wgt)
        if defer_write:
            return streams, write
        streams, _ = _fz.wide_step(streams, eps=ln.variance_epsilon, write=write)
        return streams


class ShortcutMoELayer(nn.Module):
    """Mixer + latent MoE. The routed branch reads the block input (before the
    mixer); the shared branch reads the post-mixer streams."""

    def __init__(self, config, layer_type, layer_id, quant_config, prefix):
        super().__init__()
        self.shortcut_read = NemotronShortcutWideResidualRead(config)
        self.shortcut_input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer_residual_connection = NemotronShortcutWideResidualConnection(config)
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )
        self.moe_residual_connection = NemotronShortcutWideResidualConnection(config)
        self.uses_gdp = layer_type == "shortcut_moe_gdp"
        # Checkpoint names: `mixer` for GDP, `self_attn` for attention.
        mixer = _build_mixer(config, layer_type, layer_id, quant_config, prefix)
        if self.uses_gdp:
            self.mixer = mixer
        else:
            self.self_attn = mixer

    def bundle_ok(self, streams):
        return (
            _fuse_layers(streams.shape[0])
            and streams.dtype == torch.float32
            and streams.is_contiguous()
        )

    def first_reads(self, rows):
        quant = _FUSE_QUANT and rows <= _QUANT_MAX_ROWS
        mixer_read = (self.mixer_residual_connection.fused_read_coeff(), self.input_layernorm.weight.data)
        if quant and self.uses_gdp and (gs := _fp4_gs(self.mixer.in_proj)) is not None:
            mixer_read = mixer_read + (gs, False)
        return self.input_layernorm.variance_epsilon, [
            (self.shortcut_read.fused_coeff(), self.shortcut_input_layernorm.weight.data),
            mixer_read,
        ]

    def forward_sp(self, streams, forward_batch, c, pend):
        eps = self.input_layernorm.variance_epsilon
        mixer = self.mixer if self.uses_gdp else self.self_attn
        mixer_read = (self.mixer_residual_connection.fused_read_coeff(), self.input_layernorm.weight.data)
        if self.uses_gdp and (gs := _fp4_gs(self.mixer.in_proj)) is not None:
            mixer_read = mixer_read + (gs, False)
        reads = [(self.shortcut_read.fused_coeff(), self.shortcut_input_layernorm.weight.data), mixer_read]
        streams, (routed_sh, mixer_sh) = _fz.wide_step(streams, eps=eps, write=pend, reads=reads)
        routed_input = c.gather_bf16(routed_sh, 0)
        mixer_input = c.gather_act(mixer_sh, 1)
        mixer_out = c.reduce_scatter(mixer(mixer_input, forward_batch, skip_reduce=True).to(torch.bfloat16))
        gamma, wgt = self.mixer_residual_connection.fused_write_coeffs()
        shared_read = (self.moe_residual_connection.fused_read_coeff(), self.pre_moe_layernorm.weight.data)
        if self.moe.shared_experts is not None:
            gs = _fp4_gs(self.moe.shared_experts.up_proj)
            if gs is not None:
                shared_read = shared_read + (gs, False)
        streams, (shared_sh,) = _fz.wide_step(
            streams, eps=eps, write=(mixer_out, None, gamma, wgt), reads=[shared_read]
        )
        update, shared = self.moe.forward_sp(routed_input, c.gather_act(shared_sh, 1))
        Ms = streams.shape[0]
        update_sh = update[c.rank * Ms : (c.rank + 1) * Ms].to(torch.bfloat16).contiguous()
        shared_sh = None if shared is None else c.reduce_scatter(shared.to(torch.bfloat16))
        gamma, wgt = self.moe_residual_connection.fused_write_coeffs()
        return streams, (update_sh, shared_sh, gamma, wgt)

    def _forward_fused(self, streams, forward_batch, pre_reads=None, defer_write=False):
        eps = self.input_layernorm.variance_epsilon
        quant = _FUSE_QUANT and streams.shape[0] <= _QUANT_MAX_ROWS and (not self.moe.gather_tokens or self.moe.dp_rs)  # the plain DP path gathers a bf16 shared input
        if pre_reads is None:
            _, reads = self.first_reads(streams.shape[0])
            _, (routed_input, mixer_input) = _fz.wide_step(streams, eps=eps, reads=reads)
        else:
            routed_input, mixer_input = pre_reads
        mixer = self.mixer if self.uses_gdp else self.self_attn
        pre = None
        if _GEMM_OVERLAP_MASK & 8 and self.moe.overlap_ok(routed_input.shape[0], forward_batch):
            # routed branch up to the experts needs only the block input: run it beside the mixer
            cur = torch.cuda.current_stream()
            s3 = _ov_streams()[2]
            s3.wait_stream(cur)
            with torch.cuda.stream(s3):
                pre = self.moe.routed_prep(routed_input)
        mixer_out = mixer(mixer_input, forward_batch).to(torch.bfloat16).contiguous()
        gamma, wgt = self.mixer_residual_connection.fused_write_coeffs()
        shared_read = (self.moe_residual_connection.fused_read_coeff(), self.pre_moe_layernorm.weight.data)
        if quant and self.moe.shared_experts is not None:
            gs = _fp4_gs(self.moe.shared_experts.up_proj)
            if gs is not None:
                shared_read = shared_read + (gs, False)
        streams, (shared_input,) = _fz.wide_step(
            streams,
            eps=eps,
            write=(mixer_out, None, gamma, wgt),
            reads=[shared_read],
        )
        update, shared = self.moe(
            routed_input, shared_input, forward_batch, defer_shared_add=True, **({"pre": pre} if pre is not None else {})
        )
        gamma, wgt = self.moe_residual_connection.fused_write_coeffs()
        write = (
            update.to(torch.bfloat16).contiguous(),
            None if shared is None else shared.to(torch.bfloat16).contiguous(),
            gamma,
            wgt,
        )
        if defer_write:
            return streams, write
        streams, _ = _fz.wide_step(streams, eps=eps, write=write)
        return streams

    def forward(
        self, streams: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if (
            _fuse_layers(streams.shape[0])
            and streams.dtype == torch.float32
            and streams.is_contiguous()
        ):
            return self._forward_fused(streams, forward_batch)
        routed_input = self.shortcut_input_layernorm(self.shortcut_read(streams))
        mixer_input = self.input_layernorm(self.mixer_residual_connection.read(streams))
        mixer = self.mixer if self.uses_gdp else self.self_attn
        # An idle attention-DP rank has no tokens, but joins the MoE gather.
        if not forward_batch.forward_mode.is_idle():
            streams = self.mixer_residual_connection.write(
                streams, mixer(mixer_input, forward_batch)
            )
        shared_input = self.pre_moe_layernorm(
            self.moe_residual_connection.read(streams)
        )
        update = self.moe(routed_input, shared_input, forward_batch)
        return self.moe_residual_connection.write(streams, update)


class NemotronShortcutMoEAttentionLayer(nn.Module):
    """Attention then latent MoE on a plain residual: the MTP block. Routed and
    shared experts both read the post-attention state; the attention is dense."""

    def __init__(self, config, layer_id, quant_config, prefix):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = NemotronShortcutAttention(
            config,
            layer_id,
            quant_config,
            prefix=add_prefix("self_attn", prefix),
            use_sdsa=False,
        )
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = NemotronShortcutMoE(
            config, layer_id, quant_config, prefix=add_prefix("moe", prefix)
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if not forward_batch.forward_mode.is_idle():
            hidden_states = hidden_states + self.self_attn(
                self.input_layernorm(hidden_states), forward_batch
            )
        moe_input = self.pre_moe_layernorm(hidden_states)
        return hidden_states + self.moe(moe_input, moe_input, forward_batch)


class NemotronShortcutTextModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.config = config
        self.num_streams = config.wide_residual_num_streams
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )
        layers = []
        for layer_id, layer_type in enumerate(config.layer_types):
            layer_cls = (
                ShortcutMoELayer
                if layer_type in MOE_LAYER_TYPES
                else NemotronShortcutSingleBranchLayer
            )
            layers.append(
                layer_cls(
                    config,
                    layer_type,
                    layer_id,
                    quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                )
            )
        self.layers = nn.ModuleList(layers)
        self.residual_readout = NemotronShortcutWideResidualRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        if (
            _sp.capture_variant() == "sp"
            and _fuse_layers(input_embeds.shape[0])
            and input_embeds.dtype == torch.bfloat16
            and input_embeds.is_contiguous()
            and input_embeds.shape[0] % 512 == 0
            and forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
        ):
            return self._forward_sp(input_embeds, forward_batch)
        if _GDP_GLUE and input_embeds.dtype == torch.bfloat16 and input_embeds.is_contiguous():
            # one cast-and-broadcast launch instead of repeat + float (bit-identical); explicit width: an idle attention-DP rank has zero rows
            streams = input_embeds.unsqueeze(1).expand(-1, self.num_streams, -1).to(torch.float32).reshape(input_embeds.shape[0], self.num_streams * input_embeds.shape[-1])
        else:
            # The wide residual streams are carried in FP32.
            streams = input_embeds.repeat(1, self.num_streams).float()
        if (
            _DECODE_BUNDLE
            and (streams.shape[0] <= _QUANT_MAX_ROWS or _sp.capture_variant() == "bundle")
            and _fuse_layers(streams.shape[0])
            and streams.dtype == torch.float32
            and streams.is_contiguous()
        ):
            return self._forward_bundled(streams, forward_batch)
        for layer in self.layers:
            streams = layer(streams, forward_batch)
        if _fuse_layers(streams.shape[0]) and streams.dtype == torch.float32 and streams.is_contiguous():
            _, (out,) = _fz.wide_step(
                streams,
                eps=self.norm.variance_epsilon,
                reads=[(self.residual_readout.fused_coeff(), self.norm.weight.data)],
            )
            return out
        return self.norm(self.residual_readout(streams))


    def _forward_sp(self, input_embeds: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
        """Extend pass with the row-sharded residual (nemotron_shortcut_sp.py)."""
        c = _sp.ctx(self.config.hidden_size)
        M = input_embeds.shape[0]
        Ms = M // c.ws
        emb = input_embeds[c.rank * Ms : (c.rank + 1) * Ms]
        streams = emb.unsqueeze(1).expand(-1, self.num_streams, -1).to(torch.float32).reshape(Ms, -1)
        pend = None
        for layer in self.layers:
            streams, pend = layer.forward_sp(streams, forward_batch, c, pend)
        _, (out,) = _fz.wide_step(
            streams,
            eps=self.norm.variance_epsilon,
            write=pend,
            reads=[(self.residual_readout.fused_coeff(), self.norm.weight.data)],
        )
        return c.gather_bf16(out, 0)

    def _forward_bundled(self, streams: torch.Tensor, forward_batch: ForwardBatch) -> torch.Tensor:
        """Layer loop with F3: a layer's closing wide_step write and the next layer's first reads
        are one launch (the kernel keeps the written streams in registers; the stored values and
        the read arithmetic are the same as store-then-reload, so the result is bit-identical)."""
        rows = streams.shape[0]
        pend = None
        pre = None
        for layer in self.layers:
            ok = hasattr(layer, "bundle_ok") and layer.bundle_ok(streams)
            if ok and pend is not None:
                eps, reads = layer.first_reads(rows)
                streams, pre = _fz.wide_step(streams, eps=eps, write=pend, reads=reads)
                pend = None
            elif pend is not None:
                streams, _ = _fz.wide_step(streams, eps=self.norm.variance_epsilon, write=pend)
                pend = None
            if ok:
                streams, pend = layer._forward_fused(streams, forward_batch, pre_reads=pre, defer_write=True)
                pre = None
            else:
                streams = layer(streams, forward_batch)
        if pend is not None:
            _, (out,) = _fz.wide_step(
                streams,
                eps=self.norm.variance_epsilon,
                write=pend,
                reads=[(self.residual_readout.fused_coeff(), self.norm.weight.data)],
            )
            return out
        _, (out,) = _fz.wide_step(
            streams,
            eps=self.norm.variance_epsilon,
            reads=[(self.residual_readout.fused_coeff(), self.norm.weight.data)],
        )
        return out


class NemotronShortcutModel(nn.Module):
    """Mirrors the checkpoint's `model.{language_model,vision_tower,
    multi_modal_projector}` nesting; vision_config None builds the text stack only."""

    def __init__(self, text_config, quant_config, prefix, vision_parent_config=None):
        super().__init__()
        self.language_model = NemotronShortcutTextModel(
            text_config, quant_config, prefix=add_prefix("language_model", prefix)
        )
        if vision_parent_config is not None:
            # The vision tower and projector are unquantized in the checkpoint.
            self.vision_tower = PixtralHFVisionModel(
                vision_parent_config.vision_config,
                None,
                prefix=add_prefix("vision_tower", prefix),
            )
            self.multi_modal_projector = NemotronShortcutMultiModalProjector(
                vision_parent_config
            )

    # Prefill graph (breakable CUDA graph) adapter, SGLANG_OPT_NEMOTRON_SHORTCUT_PREFILL_PCG=1. The
    # runner looks for the module that owns `.layers` and calls it as
    # forward(input_ids, positions, forward_batch, input_embeds=...); this wrapper
    # exposes that surface over the text stack (text-only, no vision).
    @property
    def layers(self):
        if not _PREFILL_PCG:
            raise AttributeError("layers")
        return self.language_model.layers

    @property
    def supports_hybrid_prefill_graph(self) -> bool:
        return _PREFILL_PCG

    @property
    def hybrid_prefill_graph_dense_layers(self):
        return {
            i
            for i, t in enumerate(self.language_model.config.layer_types)
            if t == "mlp"
        }

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return self.language_model(input_ids, forward_batch, input_embeds)


class NemotronShortcutForConditionalGeneration(nn.Module):
    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}
    # the target model: its prefill graph is captured once more per extend variant (nemotron_shortcut_sp.py)
    ns_sp_variants = True

    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        text_config = config.get_text_config()
        _check_parallel_layout()
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.has_vision = not config.language_model_only
        self.model = NemotronShortcutModel(
            text_config,
            quant_config,
            prefix=add_prefix("model", prefix),
            vision_parent_config=config if self.has_vision else None,
        )
        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=quant_config,
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(text_config)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.language_model.embed_tokens

    def get_embed_and_head(self):
        return self.model.language_model.embed_tokens.weight, self.lm_head.weight

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        return nemotron_shortcut_image_features(
            vision_tower=self.model.vision_tower,
            projector=self.model.multi_modal_projector,
            items=items,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if _PREFILL_PCG and not forward_batch.contains_mm_inputs():
            # The prefill graph replaces self.model.forward; route through it (not language_model directly).
            if input_embeds is None:
                input_embeds = self.model.language_model.embed_tokens(input_ids)
            hidden_states = self.model(input_ids, positions, forward_batch, input_embeds=input_embeds)
        elif self.has_vision and input_embeds is None:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model.language_model,
                multimodal_model=self,
            )
        else:
            hidden_states = self.model.language_model(
                input_ids, forward_batch, input_embeds
            )
        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch
        )

    def _skip_weight(self, name: str) -> bool:
        is_vision = name.startswith(
            ("model.vision_tower.", "model.multi_modal_projector.")
        )
        return (
            (is_vision and not self.has_vision)
            or ".mtp." in name
            # NVFP4 KV-cache global scales; an FP8 KV cache runs at scale 1.
            or name.endswith(".k_scale")
            or name.endswith(".v_scale")
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expert_params_mapping = nemotron_shortcut_expert_params_mapping(
            self.text_config.n_routed_experts
        )
        params_dict = dict(self.named_parameters())
        head_sharded = gdp_head_sharded_params(self, self.text_config)
        loaded: set[str] = set()
        vision_tower_weights = []
        for name, loaded_weight in weights:
            if self._skip_weight(name):
                continue
            if name.startswith("model.vision_tower."):
                vision_tower_weights.append(
                    (name.removeprefix("model.vision_tower."), loaded_weight)
                )
                continue
            load_nemotron_shortcut_weight(
                params_dict,
                name,
                loaded_weight,
                loaded,
                expert_params_mapping,
                head_sharded=head_sharded,
            )

        if vision_tower_weights:
            self.model.vision_tower.load_weights(vision_tower_weights)
            loaded.update(
                name for name in params_dict if name.startswith("model.vision_tower.")
            )
        warn_unloaded_params(params_dict, loaded)


_STACKED_QKV = (
    ("qkv_proj", "q_proj", "q"),
    ("qkv_proj", "k_proj", "k"),
    ("qkv_proj", "v_proj", "v"),
)

# Experts stacked into one [num_experts, out, in] tensor per projection (the
# MXFP8 checkpoint, and its BF16 MTP experts): FusedMoE param and shard.
_FUSED_EXPERT_TENSORS = {
    "up_proj": ("w13_weight", "w1"),
    "up_proj_scale": ("w13_weight_scale_inv", "w1"),
    "down_proj": ("w2_weight", "w2"),
    "down_proj_scale": ("w2_weight_scale_inv", "w2"),
}


def _check_parallel_layout() -> None:
    """Attention is tensor parallel, optionally with attention DP. The experts
    shard by intermediate size and, with --ep-size, by expert, but every rank
    runs its experts on every token (gathered across attention-DP ranks): the
    routed partial sums then add up in one all-reduce over the TP group."""
    parallel = get_parallel()
    unsupported = []
    if parallel.attn_cp_size != 1:
        unsupported.append("context-parallel attention")
    if parallel.attn_dcp_size != 1:
        unsupported.append("decode context parallel")
    if parallel.moe_dp_size != 1:
        unsupported.append("MoE data parallel")
    if parallel.moe_ep_size > 1 and not get_moe_a2a_backend().is_none():
        unsupported.append("an MoE all-to-all backend")
    if parallel.attn_dp_size > 1 and os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_DCP", "0") == "1":
        # The sharded-K/V kernels fix 8 query heads per rank (32 heads over TP4).
        unsupported.append("SGLANG_OPT_NEMOTRON_SHORTCUT_DCP (sharded K/V) with attention DP")
    if unsupported:
        raise NotImplementedError(
            f"Nemotron Shortcut does not support {', '.join(unsupported)}."
        )


def nemotron_shortcut_expert_params_mapping(num_experts: int):
    # Non-gated experts: the checkpoint's up_proj is FusedMoE's w1.
    return FusedMoE.make_expert_params_mapping(
        ckpt_gate_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
        ckpt_up_proj_name="",
        num_experts=num_experts,
    )


def gdp_head_sharded_params(
    model: nn.Module, config: PretrainedConfig
) -> dict[str, list[tuple[int, int]]]:
    """GDP parameters loaded through shard_gdp_rows under TP, with their
    full-size row blocks: in_proj and the block scales that follow its rows,
    conv1d, and the per-head A_log, dt_bias and gated-norm weight."""
    if get_parallel().attn_tp_size == 1:
        return {}
    in_proj_blocks = gdp_in_proj_blocks(config)
    heads = [(config.gdp_num_heads, 1)]
    sharded = {}
    for prefix, module in model.named_modules():
        if not isinstance(module, NemotronShortcutGDPMixer):
            continue
        rows = module.in_proj.weight.shape[0]
        for name, param in module.in_proj.named_parameters():
            if param.dim() == 2 and param.shape[0] == rows:
                sharded[f"{prefix}.in_proj.{name}"] = in_proj_blocks
        sharded[f"{prefix}.conv1d.weight"] = in_proj_blocks[1:4]
        sharded[f"{prefix}.A_log"] = heads
        sharded[f"{prefix}.dt_bias"] = heads
        sharded[f"{prefix}.norm.weight"] = [(gdp_value_dim(config), 1)]
    return sharded


def _fp8_linear_scale_name(params_dict, name: str) -> str:
    """MXFP8 linear block scales: the checkpoint's weight_scale is
    Fp8LinearMethod's weight_scale_inv."""
    if name.endswith(".weight_scale") and name not in params_dict:
        return name + "_inv"
    return name


def load_nemotron_shortcut_weight(
    params_dict,
    name,
    loaded_weight,
    loaded,
    expert_params_mapping,
    head_sharded: Optional[dict[str, list[tuple[int, int]]]] = None,
) -> None:
    """Load one checkpoint tensor whose name already matches the module tree,
    stacking q/k/v into qkv_proj and routing per-expert tensors into FusedMoE."""
    if ".self_attn." in name and ".indexer." not in name:
        for param_name, weight_name, shard_id in _STACKED_QKV:
            if f".{weight_name}." in name:
                mapped = _fp8_linear_scale_name(
                    params_dict, name.replace(weight_name, param_name)
                )
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded.add(mapped)
                return
    if ".moe.experts." in name:
        module, _, tensor = name.rpartition(".moe.experts.")
        if tensor in _FUSED_EXPERT_TENSORS:
            param_suffix, shard_id = _FUSED_EXPERT_TENSORS[tensor]
            mapped = f"{module}.moe.experts.{param_suffix}"
            param = params_dict[mapped]
            for expert_id in range(loaded_weight.shape[0]):
                param.weight_loader(
                    param,
                    loaded_weight[expert_id],
                    mapped,
                    shard_id=shard_id,
                    expert_id=expert_id,
                )
            loaded.add(mapped)
            return
        for param_name, weight_name, expert_id, shard_id in expert_params_mapping:
            if weight_name in name:
                mapped = name.replace(weight_name, param_name)
                param = params_dict[mapped]
                param.weight_loader(
                    param, loaded_weight, mapped, shard_id=shard_id, expert_id=expert_id
                )
                loaded.add(mapped)
                return
        raise KeyError(f"Unmapped Nemotron Shortcut expert weight: {name}")
    name = _fp8_linear_scale_name(params_dict, name)
    if name not in params_dict:
        raise KeyError(f"Unexpected Nemotron Shortcut checkpoint weight: {name}")
    param = params_dict[name]
    if head_sharded and name in head_sharded:
        param.data.copy_(
            shard_gdp_rows(
                loaded_weight,
                head_sharded[name],
                rank=get_parallel().attn_tp_rank,
                size=get_parallel().attn_tp_size,
            ).view(param.shape)
        )
        loaded.add(name)
        return
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded_weight)
    loaded.add(name)


def warn_unloaded_params(params_dict, loaded) -> None:
    missing = sorted(set(params_dict) - loaded)
    if missing:
        logger.warning(
            "Nemotron Shortcut: %d parameters not loaded from the checkpoint, e.g. %s",
            len(missing),
            missing[:8],
        )


class Nemotron4ForConditionalGeneration(NemotronShortcutForConditionalGeneration):
    """The checkpoint's architecture name."""


EntryClass = [Nemotron4ForConditionalGeneration]
