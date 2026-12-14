"""Nemotron Shortcut fused glue: cached coefficients against the layer math (CPU),
fused kernels against torch references (SM100)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models import nemotron_shortcut as ns  # noqa: E402

try:
    from sglang.srt.models import nemotron_shortcut_fused as fz
    from sglang.srt.models import nemotron_shortcut_quant as fq
except ImportError:  # no triton
    fz = fq = None

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")

H, S = 256, 3


def _config():
    return SimpleNamespace(
        wide_residual_num_streams=S, wide_residual_retention_max_forget=0.25
    )


def _connection(seed=0):
    g = torch.Generator().manual_seed(seed)
    conn = ns.NemotronShortcutWideResidualConnection(_config())
    for p in (conn.read_logit, conn.write_logit, conn.retention_logit):
        p.data.copy_(torch.randn(S, generator=g))
    return conn


def _rms(x, w, eps):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)) * w.float()


def _has_sm100() -> bool:
    return (
        fz is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] == 10
    )


class TestFusedLayersUnderDP(CustomTestCase):
    """The fused layer path follows the glue flag, also under attention DP."""

    def test_follows_flag_under_dp(self):
        dp = SimpleNamespace(attn_dp_size=4)
        for glue in (True, False):
            with (
                mock.patch.object(ns, "_glue_flags", return_value=(glue, False)),
                mock.patch.object(ns, "get_parallel", return_value=dp),
                mock.patch.object(ns, "is_dp_attention_enabled", return_value=True),
            ):
                self.assertEqual(ns._fused_layers_enabled(), glue)


@unittest.skipIf(fz is None, "needs triton")
class TestCachedCoefficients(CustomTestCase):
    """The parameter-only coefficients equal what the unfused layer computes."""

    def test_write_matches_layer(self):
        conn = _connection()
        gamma, wgt = conn.fused_write_coeffs()
        x = torch.randn(5, S * H)
        u = torch.randn(5, H).to(torch.bfloat16)
        ref = conn.write(x, u)
        split = x.view(5, S, H)
        out = split * gamma.view(1, S, 1) + u.float().unsqueeze(1) * wgt.view(1, S, 1)
        torch.testing.assert_close(out.view(5, S * H), ref, rtol=1e-6, atol=1e-6)

    def test_read_matches_layer(self):
        conn = _connection(1)
        f = conn.fused_read_coeff()
        x = torch.randn(5, S * H)
        ref = conn.read(x).float()
        out = (f.view(1, S, 1) * x.view(5, S, H)).sum(1)
        torch.testing.assert_close(
            out.to(torch.bfloat16).float(), ref, rtol=1e-2, atol=1e-2
        )

    def test_coefficients_are_cached(self):
        conn = _connection()
        self.assertIs(conn.fused_read_coeff(), conn.fused_read_coeff())
        self.assertIs(conn.fused_write_coeffs(), conn.fused_write_coeffs())

    def test_decay_bound_matches_clamp(self):
        g = torch.Generator().manual_seed(2)
        nh, c = 16, 8.0
        a_log = torch.randn(nh, generator=g)
        dt_bias = torch.randn(nh, generator=g)
        a = (torch.randn(7, nh, generator=g) * 20).to(torch.bfloat16)
        bound = fz.decay_bound(a_log, dt_bias, c)
        fused_ref = torch.minimum(a.float(), bound).to(a.dtype)
        # The layer's own expression.
        upper = torch.log(
            torch.expm1(c * torch.exp(-a_log)).clamp_min(
                torch.finfo(torch.float32).tiny
            )
        )
        ref = torch.minimum(a.float(), upper - dt_bias).to(a.dtype)
        self.assertTrue(torch.equal(fused_ref, ref))


class TestQuantShape(CustomTestCase):
    @unittest.skipIf(fq is None, "needs triton")
    def test_swizzled_scale_shape(self):
        self.assertEqual(fq.quant_shape(1, 4096), (128, 256, 256))
        self.assertEqual(fq.quant_shape(129, 1856), (256, 116, 116))
        self.assertEqual(fq.quant_shape(4, 80), (128, 5, 8))


@unittest.skipUnless(_has_sm100(), "needs an SM100 GPU")
class TestFusedKernels(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_wide_step_write_and_reads(self):
        for m in (1, 7, 64):
            conn = _connection(m)
            read = ns.NemotronShortcutWideResidualRead(_config())
            read.logit.data.copy_(torch.randn(S))
            conn, read = conn.cuda(), read.cuda()
            nw = torch.randn(H, device="cuda").to(torch.bfloat16)
            x = torch.randn(m, S * H, device="cuda")
            u1 = torch.randn(m, H, device="cuda").to(torch.bfloat16)
            u2 = torch.randn(m, H, device="cuda").to(torch.bfloat16)
            gamma, wgt = conn.fused_write_coeffs()
            reads = [
                (conn.fused_read_coeff(), nw),
                (read.fused_coeff(), nw),
            ]
            out, (r0, r1) = fz.wide_step(
                x, eps=1e-5, write=(u1, u2, gamma, wgt), reads=reads
            )
            ref = conn.write(x, u1 + u2)
            torch.testing.assert_close(out, ref, rtol=1e-6, atol=1e-6)
            for got, rd in ((r0, conn), (r1, read)):
                want = _rms(rd.read(ref) if rd is conn else rd(ref), nw, 1e-5)
                torch.testing.assert_close(
                    got.float(), want.to(torch.bfloat16).float(), rtol=2e-2, atol=2e-2
                )

    def test_route_matches_reference(self):
        e, k = 512, 22
        logits = torch.randn(33, e, device="cuda")
        bias = torch.randn(e, device="cuda")
        w, ids = fz.route_logit_topk(logits, bias, k, True)
        rw, rids = ns.route_logit_space(
            hidden_states=logits,
            gating_output=logits,
            topk=k,
            renormalize=True,
            bias=bias,
        )
        self.assertTrue(
            torch.equal(ids.long().sort(-1).values, rids.long().sort(-1).values)
        )
        order = ids.long().argsort(-1)
        rorder = rids.long().argsort(-1)
        torch.testing.assert_close(
            w.gather(1, order), rw.gather(1, rorder), rtol=1e-6, atol=1e-7
        )

    def test_relu2_matches_reference(self):
        x = (torch.randn(9, 2048, device="cuda") * 30).to(torch.bfloat16)
        ref = ns.clamped_relu2(x, 8.0)
        torch.testing.assert_close(
            fz.clamped_relu2_fused(x, 8.0), ref, rtol=0, atol=0.5
        )

    def test_clamp_decay_matches_reference(self):
        a = (torch.randn(9, 96, device="cuda") * 20).to(torch.bfloat16)
        bound = torch.randn(96, device="cuda")
        ref = torch.minimum(a.float(), bound).to(a.dtype)
        self.assertTrue(torch.equal(fz.clamp_decay_fused(a, bound), ref))

    def test_quant_matches_flashinfer(self):
        from flashinfer import fp4_quantize

        for m in (1, 5, 130):
            x = torch.randn(m, 1856, device="cuda").to(torch.bfloat16)
            gs = torch.tensor([300.0], device="cuda")
            q, sf = fq.nvfp4_quant_rows(x, gs)
            rq, rsf = fp4_quantize(x, gs)
            self.assertTrue(torch.equal(q, rq))
            self.assertTrue(
                torch.equal(
                    sf.view(torch.uint8).flatten(), rsf.view(torch.uint8).flatten()
                )
            )

    def test_relu2_fp4_matches_two_step(self):
        from flashinfer import fp4_quantize

        x = (torch.randn(6, 2048, device="cuda") * 10).to(torch.bfloat16)
        gs = torch.tensor([200.0], device="cuda")
        act = fz.clamped_relu2_fp4(x, 8.0, gs)
        rq, rsf = fp4_quantize(fz.clamped_relu2_fused(x, 8.0), gs)
        self.assertTrue(torch.equal(act[0], rq))
        self.assertTrue(
            torch.equal(
                act[1].view(torch.uint8).flatten(), rsf.view(torch.uint8).flatten()
            )
        )


if __name__ == "__main__":
    unittest.main()
