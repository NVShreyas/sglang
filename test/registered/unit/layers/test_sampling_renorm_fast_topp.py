"""Gating checks for the opt-in fast top-p renorm (SGLANG_NS_FAST_TOPP), on CPU.

The CUDA kernel needs a GPU and a JIT build and is mocked here. These tests only cover the
Python wrapper: the switch is off by default, the fast path is taken only when it is on, the
renorm is deterministic and the probs are a CUDA tensor, the wrapper declines unsupported
inputs, the workspace size follows the formula, and a failed build falls back for good.
"""

import sys
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.layers import sampling_renorm as sr  # noqa: E402


def _cuda_probs():
    p = MagicMock()
    p.is_cuda = True
    return p


class TestFastTopPDefaults(unittest.TestCase):
    def test_off_by_default(self):
        self.assertFalse(sr._FAST_TOPP)

    def test_module_builder_does_nothing_when_off(self):
        with patch.object(sr, "_fast_mod", None), patch.object(sr, "_FAST_TOPP", False):
            self.assertIsNone(sr._fast_topp_module())


class TestDispatch(unittest.TestCase):
    def _run(self, fast_on, deterministic, is_cuda=True, fast_result="fast"):
        probs = _cuda_probs()
        probs.is_cuda = is_cuda
        fi = MagicMock()
        fi.top_p_renorm_probs.return_value = "flashinfer"
        plat = MagicMock()
        plat.top_p_renorm_prob.return_value = "platform"
        with (
            patch.object(sr, "_FAST_TOPP", fast_on),
            patch.object(sr, "_fast_top_p_renorm", return_value=fast_result) as fast,
            patch.object(sr, "_flashinfer_sampling", fi),
            patch.object(sr, "_FI_TOP_P_DETERMINISTIC", True),
            patch.object(sr, "_platform", plat),
        ):
            out = sr._top_p_renorm_prob(probs, 0.9, deterministic=deterministic)
        return out, fast.called

    def test_fast_path_taken_when_on_deterministic_cuda(self):
        self.assertEqual(self._run(True, True), ("fast", True))

    def test_switch_off_uses_deterministic_flashinfer(self):
        self.assertEqual(self._run(False, True), ("flashinfer", False))

    def test_nondeterministic_never_uses_fast_path(self):
        self.assertEqual(self._run(True, False), ("platform", False))

    def test_non_cuda_never_uses_fast_path(self):
        self.assertEqual(self._run(True, True, is_cuda=False), ("platform", False))

    def test_declined_input_falls_back_to_deterministic_flashinfer(self):
        self.assertEqual(self._run(True, True, fast_result=None), ("flashinfer", True))


class TestWrapper(unittest.TestCase):
    def _call(self, probs, top_p, mod=None):
        mod = mod or MagicMock()
        with patch.object(sr, "_fast_topp_module", return_value=mod):
            return sr._fast_top_p_renorm(probs, top_p), mod

    def test_declines_when_no_module(self):
        with patch.object(sr, "_fast_topp_module", return_value=None):
            self.assertIsNone(sr._fast_top_p_renorm(torch.zeros(2, 8), torch.ones(2)))

    def test_declines_non_fp32_non_contiguous_and_scalar_top_p(self):
        top_p = torch.full((2,), 0.9)
        out, mod = self._call(torch.zeros(2, 8, dtype=torch.float16), top_p)
        self.assertIsNone(out)
        out, _ = self._call(torch.zeros(8, 2).t(), top_p)
        self.assertIsNone(out)
        out, _ = self._call(torch.zeros(2, 8), 0.9)
        self.assertIsNone(out)
        mod.top_p_renorm_probs.assert_not_called()

    def test_workspace_size_and_call_arguments(self):
        bs, vocab = 3, 1000
        probs = torch.rand(bs, vocab)
        top_p = torch.full((bs,), 0.8, dtype=torch.float16)
        out, mod = self._call(probs, top_p)
        self.assertEqual(out.shape, probs.shape)
        args = mod.top_p_renorm_probs.call_args.args
        self.assertIs(args[0], probs)
        self.assertIs(args[1], out)
        self.assertEqual(args[2].dtype, torch.float32)
        self.assertEqual((args[3], args[4]), (0.0, True))

        def a(x):
            return ((x + 255) // 256) * 256

        buf = max(a(vocab // 32), 256)
        expected = (
            a(384 * bs) + a(8 * 2048 * bs) + a(4 * 2048 * bs) + 2 * a(4 * buf * bs)
        )
        self.assertEqual(args[5].numel(), expected)
        self.assertEqual(args[5].dtype, torch.uint8)


class TestBuildFailure(unittest.TestCase):
    def test_failed_build_disables_switch_and_returns_none(self):
        # `flashinfer.jit` missing (or any build error) must not break serving.
        with (
            patch.object(sr, "_fast_mod", None),
            patch.object(sr, "_FAST_TOPP", True),
            patch.dict(sys.modules, {"flashinfer.jit": None}),
        ):
            self.assertIsNone(sr._fast_topp_module())
            self.assertFalse(sr._FAST_TOPP)


if __name__ == "__main__":
    unittest.main()
