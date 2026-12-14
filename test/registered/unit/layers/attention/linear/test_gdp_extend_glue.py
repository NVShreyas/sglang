"""GDP extend glue: the split three-plane conv output and the fused gates against the
default path (CUDA), and the stream broadcast against repeat + float (CPU)."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")


class TestStreamBroadcast(CustomTestCase):
    def test_expand_cast_matches_repeat_float(self):
        x = torch.randn(7, 64).to(torch.bfloat16)
        want = x.repeat(1, 3).float()
        got = (
            x.unsqueeze(1)
            .expand(-1, 3, -1)
            .to(torch.float32)
            .reshape(x.shape[0], 3 * x.shape[-1])
        )
        self.assertTrue(torch.equal(got, want))

    def test_zero_rows(self):
        x = torch.empty(0, 64, dtype=torch.bfloat16)
        got = (
            x.unsqueeze(1)
            .expand(-1, 3, -1)
            .to(torch.float32)
            .reshape(x.shape[0], 3 * x.shape[-1])
        )
        self.assertEqual(tuple(got.shape), (0, 192))


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestGlueKernels(CustomTestCase):
    def test_split3_conv_matches_default_layout(self):
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_fn

        torch.manual_seed(0)
        w0, w1, w2, width = 512, 256, 128, 4
        dim, lens = w0 + w1 + w2, [5, 1, 9]
        T = sum(lens)
        proj = torch.randn(T, dim + 96, device="cuda").to(torch.bfloat16)
        x = proj[:, :dim]  # strided column slice of a wider projection
        weight = torch.randn(dim, width, device="cuda").to(torch.bfloat16)
        pool = torch.randn(4, dim, width - 1, device="cuda").to(torch.bfloat16)
        qsl = torch.tensor([0, 5, 6, 15], dtype=torch.int32, device="cuda")
        idx = torch.tensor([0, 2, 3], dtype=torch.int32, device="cuda")
        has = torch.tensor([True, False, True], device="cuda")

        def run(inp, **kw):
            return causal_conv1d_fn(
                inp.transpose(0, 1),
                weight,
                None,
                activation="silu",
                conv_states=pool.clone(),
                has_initial_state=has,
                cache_indices=idx,
                query_start_loc=qsl,
                seq_lens_cpu=lens,
                **kw,
            )

        want = run(x.contiguous()).transpose(0, 1)  # [T, dim]
        buf = run(x, split3=(w0, w1))
        self.assertEqual(buf.numel(), T * dim)
        self.assertTrue(torch.equal(buf[: T * w0].view(T, w0), want[:, :w0]))
        self.assertTrue(
            torch.equal(buf[T * w0 : T * (w0 + w1)].view(T, w1), want[:, w0 : w0 + w1])
        )
        self.assertTrue(torch.equal(buf[T * (w0 + w1) :].view(T, w2), want[:, w0 + w1 :]))

    def test_gates_match_default(self):
        from sglang.srt.layers.attention.linear.gdp_backend import gdp_gates
        from sglang.srt.layers.attention.linear.gdp_extend_glue import gdp_gates_fused

        torch.manual_seed(1)
        nh, n, M = 48, 2, 37
        layer = SimpleNamespace(
            A_log=torch.randn(nh, device="cuda"),
            dt_bias=torch.randn(nh, device="cuda"),
        )
        a = (torch.randn(M, nh + 8, device="cuda") * 30).to(torch.bfloat16)[:, :nh]
        b = (torch.randn(M, n * nh + 8, device="cuda") * 30).to(torch.bfloat16)[
            :, : n * nh
        ]
        want_a, want_b = gdp_gates(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            a=a,
            b=b.contiguous(),
            num_householder=n,
        )
        got_a, got_b = gdp_gates_fused(layer, a, b, n)
        self.assertTrue(torch.equal(got_a, want_a))
        self.assertTrue(torch.equal(got_b, want_b))

    def test_fused_clamped_relu2_matches_torch(self):
        from sglang.srt.models.nemotron_shortcut_fused import clamped_relu2_fused

        x = (torch.randn(33, 1792, device="cuda") * 20).to(torch.bfloat16)
        c = 7.0
        clamped = (c * torch.tanh(x.float() / c)).to(x.dtype)
        want = torch.square(torch.relu(clamped))
        self.assertTrue(torch.equal(clamped_relu2_fused(x, c), want))


if __name__ == "__main__":
    unittest.main()
