"""Fused post-verify mamba state commit against the default scatter kernels (GPU) and
against a torch reference."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")


def _caches(device, L=3, slots=9, rows=5, T=3, ssm_shape=(2, 4, 8), dim=12, km1=3):
    g = torch.Generator(device="cpu").manual_seed(0)

    def rnd(*shape, dtype):
        return torch.randn(*shape, generator=g).to(dtype).to(device)

    # the window buffer is stored (..., window, dim) and viewed as (..., dim, window)
    window = rnd(L, rows, T, km1, dim, dtype=torch.bfloat16).transpose(3, 4)
    return SimpleNamespace(
        temporal=rnd(L, slots, *ssm_shape, dtype=torch.float32),
        intermediate_ssm=rnd(L, rows, T, *ssm_shape, dtype=torch.float32),
        conv=[rnd(L, slots, dim, km1, dtype=torch.bfloat16)],
        intermediate_conv_window=[window],
    )


def _reference(c, dst, step, track_dst, track_step):
    ssm, conv = c.temporal.clone(), c.conv[0].clone()
    for idx, st in ((dst, step), (track_dst, track_step)):
        if idx is None:
            continue
        for i in range(idx.numel()):
            s, d = int(st[i]), int(idx[i])
            if s < 0 or d < 0:
                continue
            ssm[:, d] = c.intermediate_ssm[:, i, s]
            conv[:, d] = c.intermediate_conv_window[0][:, i, s]
    return ssm, conv


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestFusedCommit(CustomTestCase):
    def _run(self, with_track):
        from sglang.kernels.ops.mamba.mamba_fused_commit import commit_after_verify

        dev = "cuda"
        c = _caches(dev)
        dst = torch.tensor([4, 1, -1, 7, 2], dtype=torch.int32, device=dev)
        step = torch.tensor([2, -1, 0, 1, 2], dtype=torch.int32, device=dev)
        t_dst = torch.tensor([8, 0, 3], dtype=torch.int32, device=dev)
        t_step = torch.tensor([1, 2, -1], dtype=torch.int32, device=dev)
        if not with_track:
            t_dst = t_step = None
        ssm_ref, conv_ref = _reference(c, dst, step, t_dst, t_step)
        commit_after_verify(
            c.temporal,
            c.intermediate_ssm,
            c.conv[0],
            c.intermediate_conv_window[0],
            dst,
            step,
            t_dst,
            t_step,
        )
        self.assertTrue(torch.equal(c.temporal, ssm_ref))
        self.assertTrue(torch.equal(c.conv[0], conv_ref))

    def test_matches_reference(self):
        self._run(with_track=False)

    def test_matches_reference_with_track_slots(self):
        self._run(with_track=True)

    def test_matches_default_scatter(self):
        from sglang.kernels.ops.mamba import mamba_state_scatter_triton as m

        dev = "cuda"
        dst = torch.tensor([4, 1, -1, 7, 2], dtype=torch.int32, device=dev)
        step = torch.tensor([2, -1, 0, 1, 2], dtype=torch.int32, device=dev)
        t_dst = torch.tensor([8, 0, 3, 5, 6], dtype=torch.int32, device=dev)
        t_step = torch.tensor([1, 2, -1, 0, 0], dtype=torch.int32, device=dev)
        outs = []
        for fused in (False, True):
            c = _caches(dev)
            kernel = SimpleNamespace(enable_fused_mamba_verify_commit=fused)
            exec_cfg = SimpleNamespace(kernel=kernel)
            from unittest.mock import patch

            with patch("sglang.srt.runtime_context.get_exec", return_value=exec_cfg):
                m.scatter_mamba_states_after_mtp_verify(c, dst, step, t_dst, t_step)
            outs.append((c.temporal, c.conv[0]))
        self.assertTrue(torch.equal(outs[0][0], outs[1][0]))
        self.assertTrue(torch.equal(outs[0][1], outs[1][1]))


if __name__ == "__main__":
    unittest.main()
