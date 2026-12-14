"""Nemotron Shortcut decode small-kernel bundle: each fused kernel against the kernels it
replaces (GPU). The conv glue and the fp8 cast need any CUDA GPU, the gated-norm quantization
needs SM100 and FlashInfer."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")


def _sm() -> int:
    return torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestBundledConvLaunch(CustomTestCase):
    """The gate prep, the state seed copy and the output zero fill inside the conv launch
    equal the standalone kernels, and the conv outputs are unchanged."""

    def test_matches_separate_kernels(self):
        from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
        from sglang.srt.layers.attention.linear import gdp_verify_fused as gv

        torch.manual_seed(0)
        dev = "cuda"
        B, T, H, V, K, n, W = 3, 2, 2, 64, 128, 3, 4
        dimv, dimk, dimq = n * H * V, n * H * K, H * K
        dim = dimv + dimk + dimq
        x_all = torch.randn(B * T, dim + 8, dtype=torch.bfloat16, device=dev)
        x = x_all[:, :dim].view(B, T, -1).transpose(1, 2)
        weight = torch.randn(dim, W, dtype=torch.bfloat16, device=dev)
        conv0 = torch.randn(8, dim, W - 1, dtype=torch.bfloat16, device=dev)
        slots = torch.tensor([5, 2, -1], dtype=torch.int32, device=dev)
        rows = torch.tensor([1, 0, 3], dtype=torch.int32, device=dev)
        window = torch.zeros(4, T, dim, W - 1, dtype=torch.bfloat16, device=dev)

        def run(glue):
            conv = conv0.clone()
            outs = [
                torch.zeros(B, T, d, dtype=torch.bfloat16, device=dev)
                for d in (dimv, dimk, dimq)
            ]
            causal_conv1d_update(
                x,
                conv,
                weight,
                None,
                "silu",
                conv_state_indices=slots,
                intermediate_conv_window=window.clone(),
                intermediate_state_indices=rows,
                split_out=tuple(outs),
                glue=glue,
            )
            return outs[0], outs[1], outs[2], conv

        nh, nb = H, n * H
        a = torch.randn(B * T, nh + 3, dtype=torch.bfloat16, device=dev)[:, :nh]
        b = torch.randn(B * T, nb + 3, dtype=torch.bfloat16, device=dev)[:, :nb]
        bound = torch.randn(nh, dtype=torch.float32, device=dev)
        ssm = torch.randn(8, H, V, K, dtype=torch.float32, device=dev)
        flat0 = torch.randn(4 * T, H, V, K, dtype=torch.float32, device=dev)

        ref = run(None)
        ao_ref, bo_ref = gv.gates_prep(a, b, bound)
        flat_ref = flat0.clone()
        gv.seed_state(ssm, flat_ref, slots, rows, T)

        ao, bo = torch.empty_like(ao_ref), torch.empty_like(bo_ref)
        flat = flat0.clone()
        out = torch.ones(B, T, H, V, dtype=torch.bfloat16, device=dev)
        got = run(
            dict(a=a, b=b, bound=bound, ao=ao, bo=bo, ssm=ssm, flat=flat, out=out)
        )
        for r, g in zip(ref, got):
            self.assertTrue(torch.equal(r.view(torch.int16), g.view(torch.int16)))
        self.assertTrue(torch.equal(ao, ao_ref))
        self.assertTrue(torch.equal(bo, bo_ref))
        self.assertTrue(torch.equal(flat, flat_ref))
        self.assertFalse(out.any().item())


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestQkvFp8Cast(CustomTestCase):
    def test_matches_tensor_to_over_all_bf16_values(self):
        from sglang.srt.layers.attention.sdsa_qkv_cast import qkv_to_fp8

        bits = torch.arange(65536, dtype=torch.int32, device="cuda").to(torch.int16)
        x = bits.view(torch.bfloat16)
        x = x[~torch.isnan(x)]
        x = x[: x.numel() // 256 * 256].view(-1, 256)
        q, k, v = x.clone(), x[:, :128].clone(), x[:, 128:].clone()
        qo, ko, vo = qkv_to_fp8(q, k, v)
        for got, ref in ((qo, q), (ko, k), (vo, v)):
            self.assertTrue(
                torch.equal(
                    got.view(torch.uint8), ref.to(torch.float8_e4m3fn).view(torch.uint8)
                )
            )

    def test_row_strided_inputs(self):
        from sglang.srt.layers.attention.sdsa_qkv_cast import qkv_to_fp8

        big = torch.randn(8, 300, dtype=torch.bfloat16, device="cuda")
        qo, ko, vo = qkv_to_fp8(big[:, :192], big[:, 192:240], big[:, 240:288])
        for got, ref in (
            (qo, big[:, :192]),
            (ko, big[:, 192:240]),
            (vo, big[:, 240:288]),
        ):
            self.assertTrue(
                torch.equal(
                    got.view(torch.uint8), ref.to(torch.float8_e4m3fn).view(torch.uint8)
                )
            )


@unittest.skipUnless(_sm() == 10, "needs an SM100 GPU")
class TestGatedNormQuant(CustomTestCase):
    def test_matches_norm_then_fp4_quantize(self):
        from flashinfer import fp4_quantize

        from sglang.kernels.ops.attention.fla.layernorm_gated import (
            RMSNorm,
            gated_rmsnorm_fp4,
        )

        group, heads = 128, 5
        norm = RMSNorm(
            group * heads,
            eps=1e-6,
            group_size=group,
            norm_before_gate=False,
            device="cuda",
            dtype=torch.bfloat16,
        )
        norm.weight.data.normal_()
        gs = torch.tensor([300.0], device="cuda")
        for m in (1, 7, 57):
            core = torch.randn(m, group * heads, device="cuda").to(torch.bfloat16)
            z = torch.randn(m, group * heads, device="cuda").to(torch.bfloat16)
            res = gated_rmsnorm_fp4(core, norm.weight, z, norm.eps, group, gs)
            self.assertIsNotNone(res)
            rq, rsf = fp4_quantize(norm(core, z), gs)
            self.assertTrue(torch.equal(res[0], rq))
            self.assertTrue(
                torch.equal(res[1].flatten(), rsf.view(torch.uint8).flatten())
            )


if __name__ == "__main__":
    unittest.main()
