"""Nemotron Shortcut decode GEMM overlap: gating and reduction wiring (CPU), side-stream
fork/join under CUDA graph capture (GPU)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models import nemotron_shortcut as ns  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")


def _mode(**kw):
    names = ("is_decode_or_idle", "is_target_verify", "is_draft_extend_v2")
    return SimpleNamespace(**{n: (lambda v=kw.get(n, False): v) for n in names})


class TestOverlapGate(CustomTestCase):
    def _ok(self, rows, mode, capturing=True, sp=False):
        fb = SimpleNamespace(forward_mode=mode)
        with (
            mock.patch.object(
                ns.torch.cuda, "is_current_stream_capturing", return_value=capturing
            ),
            mock.patch.object(
                ns, "get_forward", return_value=SimpleNamespace(sp_active=sp)
            ),
        ):
            return ns._overlap_ok(rows, fb)

    def test_graph_step_kinds_only(self):
        self.assertTrue(self._ok(8, _mode(is_decode_or_idle=True)))
        self.assertTrue(self._ok(8, _mode(is_target_verify=True)))
        self.assertTrue(self._ok(8, _mode(is_draft_extend_v2=True)))
        self.assertFalse(self._ok(8, _mode()))  # prefill / extend

    def test_needs_capture_rows_and_no_sp(self):
        m = _mode(is_decode_or_idle=True)
        self.assertFalse(self._ok(8, m, capturing=False))
        self.assertFalse(self._ok(0, m))
        self.assertFalse(self._ok(ns._QUANT_MAX_ROWS + 1, m))
        self.assertFalse(self._ok(8, m, sp=True))


class TestRowReduce(CustomTestCase):
    def _lin(self, reduce_results=True, group="tp"):
        return SimpleNamespace(
            tp_group=object(),
            reduce_results=reduce_results,
            use_decode_attn_tp=False,
            parallel_group=group,
        )

    def _run(self, lin, tp_size, skip=False):
        x = torch.ones(2, 4)
        tp = mock.Mock()
        tp.all_reduce.side_effect = lambda t: t * tp_size
        with (
            mock.patch.object(ns, "get_group_rank_size", return_value=(0, tp_size)),
            mock.patch.object(ns, "should_skip_mlp_all_reduce", return_value=skip),
            mock.patch.object(
                ns, "get_parallel", return_value=SimpleNamespace(tp_group=tp)
            ),
            mock.patch.object(
                ns, "tensor_model_parallel_all_reduce", side_effect=lambda t: t * 10
            ),
        ):
            return ns._row_reduce(lin, x)

    def test_reduces_like_row_parallel(self):
        self.assertEqual(self._run(self._lin(), 4)[0, 0].item(), 4.0)
        self.assertEqual(self._run(self._lin(group="attn_tp"), 4)[0, 0].item(), 10.0)

    def test_no_reduce_cases(self):
        self.assertEqual(self._run(self._lin(), 1)[0, 0].item(), 1.0)
        self.assertEqual(
            self._run(self._lin(reduce_results=False), 4)[0, 0].item(), 1.0
        )
        self.assertEqual(self._run(self._lin(), 4, skip=True)[0, 0].item(), 1.0)


class TestMlpPartial(CustomTestCase):
    def test_partial_skips_the_reduce_only(self):
        calls = []

        class Down:
            def __call__(self, x, skip_all_reduce=False):
                calls.append(skip_all_reduce)
                return x, None

        mlp = ns.NemotronShortcutMLP.__new__(ns.NemotronShortcutMLP)
        torch.nn.Module.__init__(mlp)
        mlp.down_proj = Down()
        mlp._down_input = lambda x: x + 1
        x = torch.zeros(2, 3)
        self.assertEqual(mlp.forward(x)[0, 0].item(), 1.0)
        self.assertEqual(mlp.forward_partial(x)[0, 0].item(), 1.0)
        self.assertEqual(calls, [False, True])


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestForkJoinCapture(CustomTestCase):
    def test_side_streams_in_graph_match_serial(self):
        dev = torch.device("cuda")
        a = torch.randn(32, 256, device=dev, dtype=torch.bfloat16)
        w = [torch.randn(256, 256, device=dev, dtype=torch.bfloat16) for _ in range(3)]
        s1, s2, s3 = ns._ov_streams()

        def step():
            cur = torch.cuda.current_stream()
            for s in (s1, s2, s3):
                s.wait_stream(cur)
            outs = []
            for s, wi in zip((s1, s2, s3), w):
                with torch.cuda.stream(s):
                    outs.append(a @ wi)
            for s in (s1, s2, s3):
                cur.wait_stream(s)
            return outs[0] + outs[1] + outs[2]

        ref = a @ w[0] + a @ w[1] + a @ w[2]
        step()  # warm up
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = step()
        for _ in range(50):
            g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, ref))


if __name__ == "__main__":
    unittest.main()
