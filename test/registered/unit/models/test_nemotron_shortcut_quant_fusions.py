"""Dispatch and plumbing checks for the NVFP4 quant fusions on CPU.

Covers SGLANG_NS_FUSE_DECODE_QUANT (which reads of the fused wide-residual step carry a
quant argument, how wide_step packs the in-register quant outputs, the relu2 + quant
dispatch) and SGLANG_NS_GATED_NORM_QUANT (the GDP verify branch). The Triton kernels need a
GPU and are mocked: nothing here checks quant numerics, only which path is taken and which
arguments reach the kernels. SGLANG_NS_GDP_GLUE (a one-kernel relu2 in the Triton MoE path)
has no CPU-testable decision beyond its switch and is not covered.
"""

import importlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models import nemotron_shortcut as ns  # noqa: E402
from sglang.srt.models import nemotron_shortcut_fused as fz  # noqa: E402
from sglang.srt.models import nemotron_shortcut_quant as fq  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MODULE = "sglang.srt.models.nemotron_shortcut"
_GS = torch.ones(1)


def _layer(cls, **attrs):
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.__dict__.update(attrs)
    return layer


class TestDefaultsAreOff(CustomTestCase):
    def test_switches(self):
        self.assertFalse(fq.FUSE_DECODE_QUANT)
        self.assertFalse(ns._FUSE_QUANT)
        self.assertFalse(ns._GATED_NORM_QUANT)

    def test_quant_needs_the_fused_glue(self):
        # _FUSE_QUANT is the switch AND the fused glue; both are off here.
        self.assertFalse(ns._FUSE)


class TestQuantShape(CustomTestCase):
    def test_padded_rows_and_scale_columns(self):
        self.assertEqual(fq.quant_shape(1, 2048), (128, 128, 128))
        self.assertEqual(fq.quant_shape(128, 2048), (128, 128, 128))
        self.assertEqual(fq.quant_shape(129, 2048), (256, 128, 128))
        self.assertEqual(fq.quant_shape(4, 80), (128, 5, 8))  # 5 blocks -> 8 columns


class TestFp4Gs(CustomTestCase):
    def _make(self, qm, k=128, pad=0):
        lin = torch.nn.Module()
        lin.input_size_per_partition = k
        lin.input_scale_inv = _GS
        lin.quant_method = qm
        lin.weights_padding_cols = pad
        return lin

    def _call(self, lin, mode="w4a4", awq=False, marlin=False):
        class FakeMethod:
            def __init__(self):
                self.quant_mode = mode
                self.quant_config = SimpleNamespace(is_awq=awq)

        runner = MagicMock()
        runner.is_marlin.return_value = marlin
        if isinstance(lin.quant_method, str):
            lin.quant_method = FakeMethod()
        modelopt = importlib.import_module(
            "sglang.srt.layers.quantization.modelopt_quant"
        )
        fp4_utils = importlib.import_module("sglang.srt.layers.quantization.fp4_utils")
        with (
            patch.object(modelopt, "ModelOptFp4LinearMethod", FakeMethod),
            patch.object(fp4_utils, "get_fp4_gemm_runner_backend", return_value=runner),
        ):
            return ns._fp4_gs(lin)

    def test_supported_linear_returns_scale_and_opts_in(self):
        lin = self._make("fp4")
        self.assertIs(self._call(lin), _GS)
        self.assertTrue(lin._accepts_prequantized_fp4)

    def test_unsupported_linears_return_none(self):
        for kw in (
            {"mode": "w4a16"},
            {"awq": True},
            {"marlin": True},
        ):
            lin = self._make("fp4")
            self.assertIsNone(self._call(lin, **kw), kw)
            self.assertFalse(getattr(lin, "_accepts_prequantized_fp4", False))
        self.assertIsNone(self._call(self._make("fp4", k=96)))  # K % 64
        self.assertIsNone(self._call(self._make("fp4", pad=16)))  # padded weight
        self.assertIsNone(self._call(self._make(MagicMock())))  # not an NVFP4 method

    def test_result_is_cached_per_linear(self):
        lin = self._make("fp4")
        self.assertIs(self._call(lin), _GS)
        lin.quant_method = None  # a second evaluation would now return None
        self.assertIs(ns._fp4_gs(lin), _GS)


class TestFirstReads(CustomTestCase):
    def _single(self, mlp, gdp):
        rc = MagicMock()
        rc.fused_read_coeff.return_value = "rc"
        return _layer(
            ns.NemotronShortcutSingleBranchLayer,
            input_layernorm=SimpleNamespace(
                variance_epsilon=1e-5, weight=SimpleNamespace(data="w")
            ),
            residual_connection=rc,
            is_mlp=mlp,
            uses_gdp=gdp,
            mlp=SimpleNamespace(up_proj="up"),
            mixer=SimpleNamespace(in_proj="in"),
        )

    def _moe(self, gdp):
        return _layer(
            ns.ShortcutMoELayer,
            input_layernorm=SimpleNamespace(
                variance_epsilon=1e-5, weight=SimpleNamespace(data="w")
            ),
            shortcut_input_layernorm=SimpleNamespace(weight=SimpleNamespace(data="sw")),
            shortcut_read=SimpleNamespace(fused_coeff=lambda: "sc"),
            mixer_residual_connection=SimpleNamespace(fused_read_coeff=lambda: "rc"),
            uses_gdp=gdp,
            mixer=SimpleNamespace(in_proj="in"),
        )

    def _run(self, layer, rows, quant=True, gs=_GS):
        with (
            patch(f"{_MODULE}._FUSE_QUANT", quant),
            patch(f"{_MODULE}._fp4_gs", return_value=gs) as f,
        ):
            return layer.first_reads(rows), f

    def test_single_branch_mlp_and_gdp_carry_the_quant_item(self):
        for mlp, gdp, lin in ((True, False, "up"), (False, True, "in")):
            (eps, reads), f = self._run(self._single(mlp, gdp), 8)
            self.assertEqual(reads, [("rc", "w", _GS, False)])
            f.assert_called_once_with(lin)

    def test_single_branch_attention_is_never_quantized(self):
        (_, reads), f = self._run(self._single(False, False), 8)
        self.assertEqual(reads, [("rc", "w")])
        f.assert_not_called()

    def test_off_large_step_or_unsupported_linear_keeps_the_plain_read(self):
        layer = self._single(True, False)
        for rows, quant, gs in (
            (8, False, _GS),
            (ns._QUANT_MAX_ROWS + 1, True, _GS),
            (8, True, None),
        ):
            (_, reads), _ = self._run(layer, rows, quant, gs)
            self.assertEqual(reads, [("rc", "w")], (rows, quant, gs))

    def test_rows_limit_is_inclusive(self):
        (_, reads), _ = self._run(self._single(True, False), ns._QUANT_MAX_ROWS)
        self.assertEqual(len(reads[0]), 4)

    def test_moe_layer_quantizes_only_the_gdp_mixer_read(self):
        (_, reads), _ = self._run(self._moe(True), 8)
        self.assertEqual(reads[0], ("sc", "sw"))  # routed read stays bf16
        self.assertEqual(reads[1], ("rc", "w", _GS, False))
        (_, reads), f = self._run(self._moe(False), 8)
        self.assertEqual(reads[1], ("rc", "w"))
        f.assert_not_called()
        (_, reads), _ = self._run(self._moe(True), 8, quant=False)
        self.assertEqual(reads[1], ("rc", "w"))


class TestMoeSharedRead(CustomTestCase):
    def _layer(self, shared):
        rc = MagicMock()
        rc.fused_write_coeffs.return_value = ("g", "w")
        moe = MagicMock(return_value=(torch.zeros(2, 4), None))
        moe.shared_experts = SimpleNamespace(up_proj="shared_up") if shared else None
        moe.overlap_ok.return_value = False
        return _layer(
            ns.ShortcutMoELayer,
            input_layernorm=SimpleNamespace(variance_epsilon=1e-5),
            uses_gdp=True,
            mixer=MagicMock(return_value=torch.zeros(2, 4)),
            moe=moe,
            mixer_residual_connection=rc,
            moe_residual_connection=SimpleNamespace(
                fused_read_coeff=lambda: "mrc", fused_write_coeffs=lambda: ("g", "w")
            ),
            pre_moe_layernorm=SimpleNamespace(weight=SimpleNamespace(data="pw")),
        )

    def _shared_reads(self, layer, rows=2, quant=True, gs=_GS):
        streams = torch.zeros(rows, 12)
        calls = []

        def wide_step(s, eps, write=None, reads=()):
            calls.append(list(reads))
            return s, ["x"] * len(reads)

        with (
            patch(f"{_MODULE}._FUSE_QUANT", quant),
            patch(f"{_MODULE}._fp4_gs", return_value=gs) as f,
            patch(f"{_MODULE}._fz") as fzm,
            patch(f"{_MODULE}._GEMM_OVERLAP_MASK", 0),
        ):
            fzm.wide_step.side_effect = wide_step
            layer._forward_fused(streams, None, pre_reads=("r", "m"))
        return calls[0], f

    def test_shared_expert_read_carries_the_quant_item(self):
        reads, f = self._shared_reads(self._layer(True))
        self.assertEqual(reads, [("mrc", "pw", _GS, False)])
        f.assert_called_once_with("shared_up")

    def test_no_shared_expert_off_large_step_or_unsupported(self):
        cases = (
            (self._layer(False), 2, True, _GS),
            (self._layer(True), 2, False, _GS),
            (self._layer(True), ns._QUANT_MAX_ROWS + 1, True, _GS),
            (self._layer(True), 2, True, None),
        )
        for layer, rows, quant, gs in cases:
            reads, _ = self._shared_reads(layer, rows, quant, gs)
            self.assertEqual(reads, [("mrc", "pw")])


class TestBundledLoopPassesRows(CustomTestCase):
    def test_first_reads_gets_the_row_count(self):
        layer = MagicMock()
        layer.bundle_ok.return_value = True
        layer.first_reads.return_value = (1e-5, ["r"])
        layer._forward_fused.return_value = ("s", "pend")
        model = ns.NemotronShortcutTextModel.__new__(ns.NemotronShortcutTextModel)
        torch.nn.Module.__init__(model)
        model.layers = [layer, layer]
        model.norm = SimpleNamespace(
            variance_epsilon=1e-5, weight=SimpleNamespace(data="nw")
        )
        model.residual_readout = SimpleNamespace(fused_coeff=lambda: "ro")
        with patch(f"{_MODULE}._fz") as fzm:
            fzm.wide_step.return_value = ("w", ["pre"])
            model._forward_bundled(torch.zeros(5, 12), None)
        layer.first_reads.assert_called_once_with(5)


class TestMlpRelu2Quant(CustomTestCase):
    def _mlp(self, clamp=3.0):
        mlp = _layer(ns.NemotronShortcutMLP, clamp_value=clamp)
        mlp.up_proj = MagicMock(
            return_value=(torch.zeros(2, 64, dtype=torch.bfloat16), None)
        )
        mlp.down_proj = MagicMock(return_value=("out", None))
        return mlp

    def _run(self, mlp, partial, quant=True, gs=_GS, x_dtype=None):
        if x_dtype is not None:
            mlp.up_proj.return_value = (torch.zeros(2, 64, dtype=x_dtype), None)
        with (
            patch(f"{_MODULE}._FUSE_QUANT", quant),
            patch(f"{_MODULE}._fp4_gs", return_value=gs),
            patch(f"{_MODULE}._fz.clamped_relu2_fp4", return_value="fp4") as q,
            patch(f"{_MODULE}.clamped_relu2", return_value="bf16") as plain,
            patch(f"{_MODULE}._row_partial", side_effect=lambda lin, x: ("partial", x)),
        ):
            out = mlp.forward_partial(None) if partial else mlp.forward(None)
        return out, q, plain, mlp

    def test_quantized_relu2_feeds_down_proj(self):
        out, q, plain, mlp = self._run(self._mlp(), partial=False)
        self.assertEqual(out, "out")
        mlp.down_proj.assert_called_once_with("fp4")
        q.assert_called_once()
        self.assertEqual(q.call_args.args[1:], (3.0, _GS))
        plain.assert_not_called()

    def test_partial_form_quantizes_too(self):
        out, q, plain, _ = self._run(self._mlp(), partial=True)
        self.assertEqual(out, ("partial", "fp4"))
        plain.assert_not_called()

    def test_stock_relu2_otherwise(self):
        cases = (
            {"quant": False},
            {"gs": None},
            {"x_dtype": torch.float32},
        )
        for kw in cases:
            for partial in (False, True):
                _, q, plain, _ = self._run(self._mlp(), partial, **kw)
                q.assert_not_called()
                plain.assert_called_once()
        _, q, plain, _ = self._run(self._mlp(clamp=None), False)
        q.assert_not_called()

    def test_large_steps_keep_the_stock_path(self):
        mlp = self._mlp()
        mlp.up_proj.return_value = (
            torch.zeros(ns._QUANT_MAX_ROWS + 1, 64, dtype=torch.bfloat16),
            None,
        )
        _, q, plain, _ = self._run(mlp, False)
        q.assert_not_called()
        plain.assert_called_once()


def _stub_module(name, **attrs):
    mod = MagicMock()
    for k, v in attrs.items():
        setattr(mod, k, v)
    return patch.dict(sys.modules, {name: mod})


class TestGatedNormQuantBranch(CustomTestCase):
    def _mixer(self):
        z, mixed, b, a = 4, 6, 3, 1
        mixer = _layer(ns.NemotronShortcutGDPMixer)
        projected = torch.zeros(2, z + mixed + b + a, dtype=torch.bfloat16)
        mixer.__dict__.update(
            split_sizes=[z, mixed, b, a],
            value_dim=z,
            g_clamp_value=3.0,
            in_proj=MagicMock(return_value=(projected, None)),
            attn=MagicMock(return_value=torch.zeros(2, 2, 2)),
            out_proj=MagicMock(return_value=("out", None)),
            _decay_bound=MagicMock(return_value="bound"),
        )
        norm = MagicMock(return_value="normed")
        norm.weight, norm.eps, norm.group_size = "nw", 1e-5, 2
        mixer.norm = norm
        return mixer

    def _run(self, gated, gs=_GS, result="ok"):
        mixer = self._mixer()
        q = torch.zeros(2, 2, dtype=torch.uint8)
        sf = torch.zeros(128, 4, dtype=torch.uint8)
        fn = MagicMock(return_value=(q, sf) if result == "ok" else None)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_target_verify=lambda: True)
        )
        with (
            patch(f"{_MODULE}._FUSE_GDP_VERIFY", True),
            patch(f"{_MODULE}._GATED_NORM_QUANT", gated),
            patch(f"{_MODULE}._fp4_gs", return_value=gs),
            patch(f"{_MODULE}._gv") as gvm,
            _stub_module(
                "sglang.kernels.ops.attention.fla.layernorm_gated",
                ns_gated_rmsnorm_fp4=fn,
            ),
        ):
            gvm.DECODE_BUNDLE = False
            gvm.gates_prep.return_value = ("a", "b")
            out = mixer.forward(torch.zeros(2, 8), batch)
        return out, mixer, fn

    def test_fused_norm_and_quant_feed_out_proj(self):
        out, mixer, fn = self._run(True)
        self.assertEqual(out, "out")
        mixer.norm.assert_not_called()
        arg = mixer.out_proj.call_args.args[0]
        self.assertIsInstance(arg, fz.Fp4Act)
        self.assertEqual(arg[1].dtype, torch.float8_e4m3fn)
        args = fn.call_args.args  # (core, weight, z, eps, group_size, gs)
        self.assertEqual(args[1], "nw")
        self.assertEqual(args[3:], (1e-5, 2, _GS))

    def test_stock_norm_when_off_unsupported_or_declined(self):
        for kw in (
            {"gated": False},
            {"gated": True, "gs": None},
            {"gated": True, "result": "none"},
        ):
            out, mixer, _ = self._run(**kw)
            self.assertEqual(out, "out")
            mixer.norm.assert_called_once()
            self.assertEqual(mixer.out_proj.call_args.args[0], "normed")


class TestWideStepQuantPlumbing(CustomTestCase):
    def _run(self, reads, M=3, H=64):
        streams = torch.zeros(M, 3 * H)
        with patch.object(fz, "_wide_step_kernel") as kern:
            _, outs = fz.wide_step(streams, eps=1e-5, reads=reads)
        launch = kern.__getitem__.return_value
        return outs, launch

    def test_plain_reads_are_unchanged(self):
        outs, launch = self._run([("f", "w")])
        self.assertEqual(outs[0].dtype, torch.bfloat16)
        self.assertEqual(tuple(outs[0].shape), (3, 64))
        kw = launch.call_args.kwargs
        self.assertFalse(kw["QUANT0"])
        self.assertFalse(kw["QUANT1"])
        self.assertTrue(kw["STORE0"])
        self.assertEqual(kw["PCOLS"], 0)

    def test_quant_read_returns_fp4_act_without_a_bf16_tensor(self):
        outs, launch = self._run([("f", "w", _GS, False)])
        act = outs[0]
        self.assertIsInstance(act, fz.Fp4Act)
        self.assertEqual(act[0].dtype, torch.uint8)
        self.assertEqual(tuple(act[0].shape), (3, 32))
        self.assertEqual(act[1].dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(act[1].shape), (128, 4))  # padded rows, K/16 columns
        self.assertEqual(act.shape, (3, 64))
        kw = launch.call_args.kwargs
        self.assertTrue(kw["QUANT0"])
        self.assertFalse(kw["STORE0"])
        self.assertEqual(kw["PCOLS"], 4)
        args = launch.call_args.args
        self.assertIs(args[14], _GS)  # GS0, ahead of Q0 and SF0
        self.assertEqual(args[20:22], (3, 128))  # M, PADM

    def test_store_bf16_returns_both(self):
        outs, launch = self._run([("f", "w", _GS, True)])
        act, bf = outs[0]
        self.assertIsInstance(act, fz.Fp4Act)
        self.assertEqual(bf.dtype, torch.bfloat16)
        self.assertTrue(launch.call_args.kwargs["STORE0"])

    def test_mixed_reads_quantize_one_slot_only(self):
        outs, launch = self._run([("f0", "w0"), ("f1", "w1", _GS, False)])
        self.assertEqual(outs[0].dtype, torch.bfloat16)
        self.assertIsInstance(outs[1], fz.Fp4Act)
        kw = launch.call_args.kwargs
        self.assertFalse(kw["QUANT0"])
        self.assertTrue(kw["QUANT1"])

    def test_empty_batch_launches_nothing(self):
        streams = torch.zeros(0, 192)
        with patch.object(fz, "_wide_step_kernel") as kern:
            outs = fz.wide_step(streams, eps=1e-5, reads=[("f", "w", _GS, False)])[1]
        kern.__getitem__.return_value.assert_not_called()
        self.assertEqual(outs[0][0].shape[0], 0)


class TestRelu2Fp4Plumbing(CustomTestCase):
    def test_shapes_grid_and_arguments(self):
        x = torch.zeros(3, 1024, dtype=torch.bfloat16)
        with patch.object(fz, "_relu2_fp4_kernel") as kern:
            act = fz.clamped_relu2_fp4(x, 2.5, _GS)
        launch = kern.__getitem__
        launch.assert_called_once_with((3, 2))  # rows x ceil(1024 / 512) tiles
        self.assertIsInstance(act, fz.Fp4Act)
        self.assertEqual(tuple(act[0].shape), (3, 512))
        self.assertEqual(tuple(act[1].shape), (128, 64))
        self.assertEqual(act[1].dtype, torch.float8_e4m3fn)
        args = launch.return_value.call_args.args
        self.assertIs(args[1], _GS)
        self.assertEqual(args[4:7], (3, 128, 2.5))

    def test_rejects_unsupported_inputs(self):
        with self.assertRaises(AssertionError):
            fz.clamped_relu2_fp4(torch.zeros(2, 64, dtype=torch.float32), 2.5, _GS)
        with self.assertRaises(AssertionError):
            fz.clamped_relu2_fp4(torch.zeros(2, 96, dtype=torch.bfloat16), 2.5, _GS)


if __name__ == "__main__":
    unittest.main()
