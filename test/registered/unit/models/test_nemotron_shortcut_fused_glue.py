"""Dispatch conditions of the fused wide-residual glue path (SGLANG_NS_FUSE_GLUE) on CPU.

The Triton kernels themselves need a GPU and are not run here; these tests cover which
path each layer takes and how the fused hooks are called, with the kernels mocked.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models import nemotron_shortcut as ns  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MODULE = "sglang.srt.models.nemotron_shortcut"


class TestFuseSwitch(CustomTestCase):
    def test_default_is_off(self):
        self.assertFalse(ns._fz.FUSE_GLUE)
        self.assertFalse(ns._FUSE)


class TestClampedRelu2Dispatch(CustomTestCase):
    def setUp(self):
        self.x = torch.randn(4, 8).to(torch.bfloat16)

    def test_unfused_path_matches_reference_formula(self):
        with patch(f"{_MODULE}._FUSE", False), patch(f"{_MODULE}._fz") as fz:
            out = ns.clamped_relu2(self.x, 3.0)
        fz.clamped_relu2_fused.assert_not_called()
        y = (3.0 * torch.tanh(self.x.float() / 3.0)).to(self.x.dtype)
        torch.testing.assert_close(out, torch.square(torch.relu(y)))

    def test_fused_kernel_only_for_contiguous_bf16_with_a_clamp(self):
        with patch(f"{_MODULE}._FUSE", True), patch(f"{_MODULE}._fz") as fz:
            ns.clamped_relu2(self.x, 3.0)
            fz.clamped_relu2_fused.assert_called_once_with(self.x, 3.0)
            fz.reset_mock()
            ns.clamped_relu2(self.x.float(), 3.0)
            ns.clamped_relu2(self.x.t(), 3.0)
            ns.clamped_relu2(self.x, None)
            fz.clamped_relu2_fused.assert_not_called()


class TestRouterDispatch(CustomTestCase):
    def test_fused_router_passes_fp32_contiguous_logits(self):
        logits = torch.randn(3, 8).to(torch.bfloat16)
        bias = torch.zeros(8)
        with patch(f"{_MODULE}._fz") as fz:
            fz.route_logit_topk.return_value = ("w", "ids")
            out = ns.route_logit_space_fused(
                hidden_states=torch.zeros(3, 4),
                gating_output=logits,
                topk=2,
                renormalize=True,
                bias=bias,
            )
        self.assertEqual(out, ("w", "ids"))
        args = fz.route_logit_topk.call_args.args
        self.assertEqual(args[0].dtype, torch.float32)
        self.assertTrue(args[0].is_contiguous())
        self.assertIs(args[1], bias)
        self.assertEqual(args[2:], (2, True))


def _fused_layer(cls, **attrs):
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.__dict__.update(attrs)
    layer._forward_fused = MagicMock(return_value="fused")
    return layer


class TestLayerDispatch(CustomTestCase):
    def setUp(self):
        self.streams = torch.zeros(2, 12, dtype=torch.float32)

    def test_single_branch_layer_takes_fused_path_only_when_enabled(self):
        layer = _fused_layer(ns.NemotronShortcutSingleBranchLayer)
        with patch(f"{_MODULE}._FUSE", True):
            self.assertEqual(layer.forward(self.streams, None), "fused")
        layer._forward_fused.assert_called_once()

        layer._forward_fused.reset_mock()
        layer.input_layernorm = MagicMock(side_effect=RuntimeError("unfused"))
        layer.residual_connection = MagicMock()
        for streams, fuse in (
            (self.streams, False),  # switch off
            (self.streams.to(torch.bfloat16), True),  # not fp32 streams
            (torch.zeros(12, 2).t(), True),  # not contiguous
        ):
            with patch(f"{_MODULE}._FUSE", fuse):
                with self.assertRaisesRegex(RuntimeError, "unfused"):
                    layer.forward(streams, None)
            layer._forward_fused.assert_not_called()

    def test_moe_layer_needs_wide_read_and_no_post_norm(self):
        base = dict(shortcut_read=MagicMock(), shortcut_post_norm=None)
        layer = _fused_layer(ns.ShortcutMoELayer, **base)
        with patch(f"{_MODULE}._FUSE", True):
            self.assertEqual(layer.forward(self.streams, None), "fused")

        # No wide-residual read (plain residual) or a post-norm: the unfused path runs.
        for override in ({"shortcut_read": None}, {"shortcut_post_norm": object()}):
            layer = _fused_layer(ns.ShortcutMoELayer, **{**base, **override})
            layer.shortcut_input_layernorm = MagicMock(
                side_effect=RuntimeError("unfused")
            )
            with patch(f"{_MODULE}._FUSE", True):
                with self.assertRaisesRegex(RuntimeError, "unfused"):
                    layer.forward(self.streams, None)
            layer._forward_fused.assert_not_called()


class TestDeferredSharedAdd(CustomTestCase):
    def _moe(self, shared):
        moe = ns.NemotronShortcutMoE.__new__(ns.NemotronShortcutMoE)
        torch.nn.Module.__init__(moe)
        moe.gate = SimpleNamespace(weight=torch.zeros(4, 4))
        moe.topk = MagicMock(return_value="topk")
        moe.fc1_latent_proj = MagicMock(return_value=(torch.zeros(2, 4), None))
        moe.experts = MagicMock(return_value=torch.zeros(2, 4))
        moe.reduce_routed = False
        moe.fc2_norm = None
        moe.fc2_latent_proj = MagicMock(return_value=(torch.ones(2, 4), None))
        moe.shared_experts = None if shared is None else MagicMock(return_value=shared)
        return moe

    def test_shared_output_is_returned_separately_when_deferred(self):
        shared = torch.full((2, 4), 2.0)
        x = torch.zeros(2, 4)
        with patch(f"{_MODULE}.torch.mm", return_value=x):
            out, got = self._moe(shared).forward(x, x, defer_shared_add=True)
        torch.testing.assert_close(out, torch.ones(2, 4))
        self.assertIs(got, shared)

    def test_default_adds_the_shared_output(self):
        x = torch.zeros(2, 4)
        with patch(f"{_MODULE}.torch.mm", return_value=x):
            out = self._moe(torch.full((2, 4), 2.0)).forward(x, x)
        torch.testing.assert_close(out, torch.full((2, 4), 3.0))

    def test_no_shared_expert(self):
        x = torch.zeros(2, 4)
        moe = self._moe(None)
        with patch(f"{_MODULE}.torch.mm", return_value=x):
            out, shared = moe.forward(x, x, defer_shared_add=True)
            plain = moe.forward(x, x)
        self.assertIsNone(shared)
        torch.testing.assert_close(plain, out)


class TestCoefficientCache(CustomTestCase):
    def test_coefficients_are_computed_once_with_the_reference_ops(self):
        read = ns.NemotronShortcutWideResidualRead.__new__(
            ns.NemotronShortcutWideResidualRead
        )
        torch.nn.Module.__init__(read)
        read.logit = torch.nn.Parameter(torch.randn(3))
        c = read.fused_coeff()
        torch.testing.assert_close(
            c, torch.sigmoid(read.logit.data).to(torch.float32), rtol=0, atol=0
        )
        self.assertIs(read.fused_coeff(), c)


if __name__ == "__main__":
    unittest.main()
