"""CPU-only unit tests for the state-checkpoint decisions (`mem_cache/ns_state.py`).

The module has no torch dependency; the switches are read at import time, so
the tests reload it under a patched environment.
"""

import importlib
import os
import unittest
from unittest.mock import patch

from sglang.srt.mem_cache import ns_state
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

SWITCHES = (
    "SGLANG_NS_STATE_END_BACKOFF",
    "SGLANG_NS_STATE_BRANCH_MIN",
    "SGLANG_NS_NO_DECODE_STATES",
)


def _reload(**env):
    clean = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    clean.update(env)
    with patch.dict(os.environ, clean, clear=True):
        return importlib.reload(ns_state)


def _base_boundary(prefix_len, extend_len, grid):
    # The behavior before the switches existed.
    if extend_len < grid:
        return None
    return prefix_len + extend_len // grid * grid


def _base_branch(prefix_len, branching_seqlen, track_seqlen, chunk):
    if branching_seqlen is None:
        return None
    if (
        prefix_len < branching_seqlen < track_seqlen
        and (branching_seqlen - prefix_len) % chunk == 0
    ):
        return branching_seqlen
    return None


class TestCheckpointBoundary(unittest.TestCase):
    def test_grid_alignment(self):
        self.assertEqual(ns_state.checkpoint_boundary(0, 200, 64), 192)
        self.assertEqual(ns_state.checkpoint_boundary(128, 200, 64), 128 + 192)
        self.assertEqual(ns_state.checkpoint_boundary(0, 64, 64), 64)

    def test_none_when_nothing_fits(self):
        self.assertIsNone(ns_state.checkpoint_boundary(0, 63, 64))
        self.assertIsNone(ns_state.checkpoint_boundary(512, 0, 64))

    def test_backoff_moves_back_one_step_at_the_edge(self):
        # Extend ends exactly on the grid: without backoff the checkpoint is
        # at the end, with backoff it moves a whole step back.
        self.assertEqual(ns_state.checkpoint_boundary(0, 256, 64), 256)
        self.assertEqual(ns_state.checkpoint_boundary(0, 256, 64, backoff=1), 192)
        self.assertEqual(ns_state.checkpoint_boundary(0, 256, 64, backoff=64), 192)
        self.assertEqual(ns_state.checkpoint_boundary(0, 256, 64, backoff=65), 128)

    def test_backoff_extra_reprefill_is_bounded(self):
        # The saved depth is at most backoff + grid - 1 tokens short of the end.
        grid, backoff = 64, 64
        for extend_len in range(1, 600):
            b = ns_state.checkpoint_boundary(0, extend_len, grid, backoff)
            if b is not None:
                self.assertLessEqual(b, extend_len - backoff)
                self.assertLess(extend_len - b, backoff + grid)
                self.assertEqual(b % grid, 0)

    def test_backoff_none_when_extend_too_short(self):
        self.assertIsNone(ns_state.checkpoint_boundary(0, 100, 64, backoff=64))
        self.assertEqual(ns_state.checkpoint_boundary(0, 128, 64, backoff=64), 64)

    def test_prefix_offset_is_kept(self):
        self.assertEqual(ns_state.checkpoint_boundary(1000, 300, 64, backoff=64), 1192)


class TestBranchDepth(unittest.TestCase):
    def test_none_without_branch(self):
        self.assertIsNone(ns_state.branch_depth(0, None, 1000, 64))

    def test_must_be_strictly_inside_extend(self):
        self.assertIsNone(ns_state.branch_depth(128, 128, 1000, 64))
        self.assertIsNone(ns_state.branch_depth(128, 1000, 1000, 64))
        self.assertIsNone(ns_state.branch_depth(128, 64, 1000, 64))
        self.assertEqual(ns_state.branch_depth(128, 192, 1000, 64), 192)

    def test_must_be_on_chunk_grid_past_prefix(self):
        self.assertIsNone(ns_state.branch_depth(128, 200, 1000, 64))
        self.assertEqual(ns_state.branch_depth(100, 164, 1000, 64), 164)

    def test_min_gap(self):
        # one grid step past the prefix
        self.assertEqual(ns_state.branch_depth(128, 192, 1000, 64, min_gap=0), 192)
        self.assertEqual(ns_state.branch_depth(128, 192, 1000, 64, min_gap=64), 192)
        self.assertIsNone(ns_state.branch_depth(128, 192, 1000, 64, min_gap=65))
        self.assertEqual(ns_state.branch_depth(128, 320, 1000, 64, min_gap=192), 320)


class TestSwitchesOffEqualsBase(unittest.TestCase):
    def tearDown(self):
        _reload()

    def test_defaults(self):
        m = _reload()
        self.assertEqual(m.END_BACKOFF, 0)
        self.assertEqual(m.BRANCH_MIN, 0)
        self.assertFalse(m.NO_DECODE_STATES)

    def test_boundary_matches_base(self):
        m = _reload()
        for prefix in (0, 64, 100, 1000):
            for extend in range(0, 400):
                for grid in (16, 64, 128):
                    self.assertEqual(
                        m.checkpoint_boundary(prefix, extend, grid, m.END_BACKOFF),
                        _base_boundary(prefix, extend, grid),
                    )
                    self.assertEqual(
                        m.checkpoint_boundary(prefix, extend, grid),
                        _base_boundary(prefix, extend, grid),
                    )

    def test_branch_matches_base(self):
        m = _reload()
        for prefix in (0, 64, 100):
            for branch in (None, 0, 64, 100, 128, 164, 192, 1000):
                for track in (64, 192, 1000):
                    self.assertEqual(
                        m.branch_depth(prefix, branch, track, 64, m.BRANCH_MIN),
                        _base_branch(prefix, branch, track, 64),
                    )

    def test_env_values_are_read(self):
        m = _reload(
            SGLANG_NS_STATE_END_BACKOFF="64",
            SGLANG_NS_STATE_BRANCH_MIN="128",
            SGLANG_NS_NO_DECODE_STATES="1",
        )
        self.assertEqual(m.END_BACKOFF, 64)
        self.assertEqual(m.BRANCH_MIN, 128)
        self.assertTrue(m.NO_DECODE_STATES)

    def test_no_decode_states_only_for_exact_one(self):
        self.assertFalse(_reload(SGLANG_NS_NO_DECODE_STATES="0").NO_DECODE_STATES)
        self.assertFalse(_reload(SGLANG_NS_NO_DECODE_STATES="").NO_DECODE_STATES)


if __name__ == "__main__":
    unittest.main()
