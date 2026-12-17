"""GDP extend inside breakable prefill CUDA graphs (SGLANG_OPT_NEMOTRON_SHORTCUT_EXTGRAPH=1).

Without this every GDP layer breaks the graph and runs its whole extend eagerly:
~35 torch/Triton launches and ~2.3 ms of host time per layer (conv with host-built
tables, the gates as 15 torch ops, the FlashInfer GDP call, and when the extend
crosses a prefix-cache tracking boundary two passes with ten ``index_select``s).
Here everything that does not depend on the real token count runs in the graph on
static per-bucket tables (as gdn_prefill_graph.py does for GDN); only the
FlashInfer GDP call and the SSM state snapshot copies stay in one eager break per
layer (gdp_backend.py ``_gdp_prefill_break``).

Tables (``max_seqs`` sequences, ``max_conv_blocks = cdiv(bucket, BLOCK_M) + max_seqs``
conv blocks) are rebuilt before every replay from the batch's CPU lengths with one
pinned host-to-device copy; padded rows point past their sequence or carry
``PAD_SLOT_ID`` and return in the kernels.
"""

from __future__ import annotations

import msgspec
import numpy as np
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    CAUSAL_CONV1D_FWD_BLOCK_M,
    PAD_SLOT_ID,
)

TRACK_ROW = 1


@triton.jit
def _gdp_pre_conv_kernel(
    conv_pool,  # [slots, dim, STATE_LEN] contiguous per slot
    pre_mode,  # [rows] int32: 1 = snapshot is the incoming conv window
    cache_indices,  # [rows] live slot of the row
    track_dst,  # [rows] int64 track slot
    stride_slot,
    numel,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    if tl.load(pre_mode + r) == 0:
        return
    src = tl.load(cache_indices + r).to(tl.int64)
    dst = tl.load(track_dst + r).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    val = tl.load(conv_pool + src * stride_slot + offs, mask=mask)
    tl.store(conv_pool + dst * stride_slot + offs, val, mask=mask)


def gdp_track_conv_pre(conv_pool, pre_mode, cache_indices, track_dst) -> None:
    """Tracked rows whose snapshot point is the start of the extend (T == 0) keep the
    incoming conv window: it must be copied before the conv kernel updates the slot."""
    rows = pre_mode.shape[0]
    numel = conv_pool[0].numel()
    assert conv_pool[0].is_contiguous()
    block = 1024
    _gdp_pre_conv_kernel[(rows, triton.cdiv(numel, block))](
        conv_pool, pre_mode, cache_indices, track_dst, conv_pool.stride(0), numel, BLOCK=block
    )


class GDPPrefillGraphMetadata(msgspec.Struct, frozen=True):
    """Static per-bucket tables read by the captured GDP extend."""

    num_tokens: int
    max_seqs: int
    max_conv_blocks: int
    track: bool

    packed: torch.Tensor  # one int32 device buffer, one H2D copy per replay
    cu_seqlens: torch.Tensor  # [max_seqs + 1]
    conv_block_table: torch.Tensor  # [max_conv_blocks, 2]
    track_mode: torch.Tensor  # [max_seqs] 1: snapshot the conv window ending at track_conv_start + conv_len
    track_conv_start: torch.Tensor  # [max_seqs]
    pre_mode: torch.Tensor  # [max_seqs] 1: snapshot is the incoming conv window
    num_logical_tokens: torch.Tensor  # [1]
    host: np.ndarray

    cache_indices: torch.Tensor  # [max_seqs], PAD_SLOT_ID past the batch
    has_initial_state: torch.Tensor  # [max_seqs] bool
    track_dst: torch.Tensor  # [max_seqs] int64
    cache_idx32: torch.Tensor  # [max_seqs] int32 live slots for the FlashInfer call

    @classmethod
    def allocate(cls, *, num_tokens, max_seqs_cap, track, cache_index_dtype, device) -> "GDPPrefillGraphMetadata":
        max_seqs = max(1, min(num_tokens, max_seqs_cap))
        max_conv_blocks = triton.cdiv(num_tokens, CAUSAL_CONV1D_FWD_BLOCK_M) + max_seqs
        sizes = [max_seqs + 1, 2 * max_conv_blocks, max_seqs, max_seqs, max_seqs, 1]
        packed = torch.zeros(sum(sizes), dtype=torch.int32, device=device)
        v = torch.split(packed, sizes)
        return cls(
            num_tokens=num_tokens,
            max_seqs=max_seqs,
            max_conv_blocks=max_conv_blocks,
            track=track,
            packed=packed,
            cu_seqlens=v[0],
            conv_block_table=v[1].view(max_conv_blocks, 2),
            track_mode=v[2],
            track_conv_start=v[3],
            pre_mode=v[4],
            num_logical_tokens=v[5],
            host=np.zeros(sum(sizes), dtype=np.int32),
            cache_indices=torch.full((max_seqs,), PAD_SLOT_ID, dtype=cache_index_dtype, device=device),
            has_initial_state=torch.zeros(max_seqs, dtype=torch.bool, device=device),
            track_dst=torch.zeros(max_seqs, dtype=torch.int64, device=device),
            cache_idx32=torch.zeros(max_seqs, dtype=torch.int32, device=device),
        )

    def can_fit(self, lens) -> bool:
        return len(lens) <= self.max_seqs and sum(lens) <= self.num_tokens

    def fill(self, *, extend_seq_lens, cache_indices, extend_prefix_lens, tracked, conv_len, track_dst) -> None:
        """``tracked``: list of (row, cut) for every tracked row, cut = the eager plan's
        aligned length (<= 0: the snapshot is the incoming state)."""
        bs = len(extend_seq_lens)
        assert self.can_fit(extend_seq_lens), f"batch {bs}/{sum(extend_seq_lens)} exceeds {self.max_seqs}/{self.num_tokens}"
        lens = np.asarray(extend_seq_lens, dtype=np.int64)
        total = int(lens.sum())
        h = self.host
        cu = np.empty(self.max_seqs + 1, dtype=np.int64)
        cu[0] = 0
        np.cumsum(lens, out=cu[1 : bs + 1])
        cu[bs + 1 :] = total
        o = 0
        h[o : o + cu.shape[0]] = cu
        o += cu.shape[0]
        n_blocks = (lens + CAUSAL_CONV1D_FWD_BLOCK_M - 1) // CAUSAL_CONV1D_FWD_BLOCK_M
        table = h[o : o + 2 * self.max_conv_blocks].reshape(self.max_conv_blocks, 2)
        n = int(n_blocks.sum())
        if n:
            table[:n, 0] = np.repeat(np.arange(bs), n_blocks)
            table[:n, 1] = np.arange(n) - np.repeat(np.cumsum(n_blocks) - n_blocks, n_blocks)
        table[n:, 0] = PAD_SLOT_ID
        table[n:, 1] = 0
        o += 2 * self.max_conv_blocks
        mode = np.zeros(self.max_seqs, dtype=np.int64)
        start = np.zeros(self.max_seqs, dtype=np.int64)
        pre = np.zeros(self.max_seqs, dtype=np.int64)
        for row, cut in tracked:
            if cut <= 0:
                pre[row] = 1
            else:
                mode[row] = TRACK_ROW
                start[row] = cu[row] + cut - conv_len
        for arr in (mode, start, pre):
            h[o : o + self.max_seqs] = arr
            o += self.max_seqs
        h[o] = total
        o += 1
        assert o == h.shape[0]
        self.packed.copy_(torch.from_numpy(h).pin_memory(), non_blocking=True)
        self.cache_indices[:bs].copy_(cache_indices[:bs])
        self.cache_indices[bs:].fill_(PAD_SLOT_ID)
        self.cache_idx32[:bs].copy_(cache_indices[:bs])
        torch.gt(extend_prefix_lens[:bs], 0, out=self.has_initial_state[:bs])
        self.has_initial_state[bs:].fill_(False)
        if track_dst is not None:
            self.track_dst[:bs].copy_(track_dst[:bs])
