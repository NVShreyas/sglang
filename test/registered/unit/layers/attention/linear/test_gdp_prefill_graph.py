"""GDP extend inside the breakable prefill CUDA graph on CPU: the static
per-bucket tables built for each replay, and when the backend declines to
capture its extend."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    CAUSAL_CONV1D_FWD_BLOCK_M,
    PAD_SLOT_ID,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear import gdp_backend
from sglang.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
from sglang.srt.layers.attention.linear.gdp_prefill_graph import (
    GDPPrefillGraphMetadata,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CONV_LEN = 3


def _meta(num_tokens=64, max_seqs_cap=4, track=True) -> GDPPrefillGraphMetadata:
    return GDPPrefillGraphMetadata.allocate(
        num_tokens=num_tokens,
        max_seqs_cap=max_seqs_cap,
        track=track,
        cache_index_dtype=torch.int64,
        device="cpu",
    )


def _fill(meta, lens, tracked=()):
    bs = len(lens)
    # The tables go through one pinned copy; a CPU-only build cannot pin.
    with patch.object(torch.Tensor, "pin_memory", lambda self: self):
        meta.fill(
            extend_seq_lens=lens,
            cache_indices=torch.arange(10, 10 + bs),
            extend_prefix_lens=torch.tensor([0, 5, 0, 0][:bs]),
            tracked=list(tracked),
            conv_len=CONV_LEN,
            track_dst=torch.arange(20, 20 + bs),
        )


class TestPrefillGraphTables(CustomTestCase):
    def test_bucket_bounds_sequences_and_conv_blocks(self):
        meta = _meta(num_tokens=64, max_seqs_cap=4)
        self.assertEqual(meta.max_seqs, 4)
        self.assertEqual(
            meta.max_conv_blocks, -(-64 // CAUSAL_CONV1D_FWD_BLOCK_M) + 4
        )
        # A bucket of one token holds one sequence whatever the cap.
        self.assertEqual(_meta(num_tokens=1).max_seqs, 1)

    def test_can_fit(self):
        meta = _meta(num_tokens=64, max_seqs_cap=2)
        self.assertTrue(meta.can_fit([30, 34]))
        self.assertFalse(meta.can_fit([30, 35]))
        self.assertFalse(meta.can_fit([1, 1, 1]))

    def test_sequence_tables_and_padding(self):
        meta = _meta()
        _fill(meta, [20, 10])
        self.assertEqual(meta.cu_seqlens.tolist(), [0, 20, 30, 30, 30])
        self.assertEqual(meta.num_logical_tokens.tolist(), [30])
        block = CAUSAL_CONV1D_FWD_BLOCK_M
        table = meta.conv_block_table.tolist()
        used = -(-20 // block) + -(-10 // block)
        self.assertEqual(table[0], [0, 0])
        self.assertEqual(table[1], [0, 1])
        self.assertEqual(table[used - 1][0], 1)
        # Blocks past the batch return in the kernel.
        self.assertTrue(all(row == [PAD_SLOT_ID, 0] for row in table[used:]))
        self.assertEqual(meta.cache_indices.tolist(), [10, 11] + [PAD_SLOT_ID] * 2)
        self.assertEqual(meta.has_initial_state.tolist(), [False, True, False, False])

    def test_tracked_rows_snapshot_at_their_cut(self):
        meta = _meta()
        # Row 0 snapshots after 8 of its 20 tokens; row 1 before any token.
        _fill(meta, [20, 10], tracked=[(0, 8), (1, 0)])
        self.assertEqual(meta.track_mode.tolist(), [1, 0, 0, 0])
        self.assertEqual(meta.track_conv_start[0].item(), 0 + 8 - CONV_LEN)
        self.assertEqual(meta.pre_mode.tolist(), [0, 1, 0, 0])
        self.assertEqual(meta.track_dst[:2].tolist(), [20, 21])

    def test_untracked_replay_resets_the_snapshot_modes(self):
        meta = _meta()
        _fill(meta, [20], tracked=[(0, 8)])
        _fill(meta, [20])
        self.assertEqual(meta.track_mode.tolist(), [0, 0, 0, 0])
        self.assertEqual(meta.pre_mode.tolist(), [0, 0, 0, 0])


class TestSupportsPrefillGraphExtend(CustomTestCase):
    def _backend(self, **overrides):
        state = dict(
            is_draft_worker=False,
            prefill_backend="cudnn",
            state_pool=SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    conv=[torch.zeros(2, 4, 3)], temporal=torch.zeros(2, 4)
                )
            ),
        )
        state.update(overrides)
        backend = object.__new__(GDPAttnBackend)
        for key, value in state.items():
            setattr(backend, key, value)
        return backend

    def _supports(self, backend) -> bool:
        with patch.object(gdp_backend, "rank0_log"):
            return backend.supports_prefill_graph_extend()

    def test_target_on_cudnn_is_captured(self):
        self.assertTrue(self._supports(self._backend()))

    def test_draft_worker_keeps_eager_break(self):
        self.assertFalse(self._supports(self._backend(is_draft_worker=True)))

    def test_other_prefill_engine_keeps_eager_break(self):
        self.assertFalse(self._supports(self._backend(prefill_backend="cake")))

    def test_non_contiguous_state_keeps_eager_break(self):
        conv = torch.zeros(4, 2, 3).transpose(0, 1)
        state_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(conv=[conv], temporal=torch.zeros(2, 4))
        )
        self.assertFalse(self._supports(self._backend(state_pool=state_pool)))

    def test_kill_switch(self):
        with envs.SGLANG_DISABLE_GDP_PREFILL_GRAPH_EXTEND.override(True):
            self.assertFalse(self._supports(self._backend()))

    def test_inactive_until_tables_are_installed(self):
        backend = self._backend()
        self.assertFalse(backend.prefill_graph_extend_active())
        backend.prefill_graph_metadata = _meta()
        self.assertTrue(backend.prefill_graph_extend_active())


if __name__ == "__main__":
    unittest.main()
