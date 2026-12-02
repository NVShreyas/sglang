"""Dispatch and dependency checks for the decode bundle and the fused GDP verify glue on CPU.

Covers SGLANG_NS_DECODE_BUNDLE, SGLANG_NS_FUSE_GDP_VERIFY and SGLANG_NS_GDP_VERIFY_KERNEL:
which path each layer / mixer / backend takes, the switch dependency check, the launch
order of the bundled layer loop and the reuse rules of the per-forward verify tables.
The Triton and CUDA kernels need a GPU and are not run here; they are mocked.
"""

import importlib.util
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.linear import gdp_verify_fused as gv  # noqa: E402
from sglang.srt.models import nemotron_shortcut as ns  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MODULE = "sglang.srt.models.nemotron_shortcut"


def _load_verify_module(env):
    """A fresh copy of gdp_verify_fused evaluated under the given environment."""
    spec = importlib.util.spec_from_file_location("_gv_fresh", gv.__file__)
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ, env, clear=False):
        spec.loader.exec_module(mod)
    return mod


class TestSwitchDependencies(CustomTestCase):
    def test_defaults_are_off(self):
        self.assertFalse(gv.FUSE_GDP_VERIFY)
        self.assertFalse(gv.DECODE_BUNDLE)
        self.assertEqual(gv.VERIFY_KERNEL_MODE, 0)
        self.assertFalse(ns._FUSE_GDP_VERIFY)
        self.assertFalse(ns._DECODE_BUNDLE)

    def test_verify_kernel_2_needs_the_bundle(self):
        base = {"SGLANG_NS_FUSE_GDP_VERIFY": "1", "SGLANG_NS_GDP_VERIFY_KERNEL": "2"}
        with self.assertRaisesRegex(ValueError, "needs SGLANG_NS_DECODE_BUNDLE=1"):
            _load_verify_module({**base, "SGLANG_NS_DECODE_BUNDLE": "0"})
        mod = _load_verify_module({**base, "SGLANG_NS_DECODE_BUNDLE": "1"})
        self.assertEqual(mod.VERIFY_KERNEL_MODE, 2)
        self.assertTrue(mod.DECODE_BUNDLE)

    def test_verify_kernel_1_does_not_need_the_bundle(self):
        mod = _load_verify_module(
            {
                "SGLANG_NS_FUSE_GDP_VERIFY": "1",
                "SGLANG_NS_GDP_VERIFY_KERNEL": "1",
                "SGLANG_NS_DECODE_BUNDLE": "0",
            }
        )
        self.assertEqual(mod.VERIFY_KERNEL_MODE, 1)
        self.assertFalse(mod.DECODE_BUNDLE)

    def test_unknown_kernel_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be 0, 1 or 2"):
            _load_verify_module(
                {"SGLANG_NS_FUSE_GDP_VERIFY": "1", "SGLANG_NS_GDP_VERIFY_KERNEL": "3"}
            )

    def test_kernel_and_bundle_switches_are_inert_without_fused_verify(self):
        mod = _load_verify_module(
            {
                "SGLANG_NS_FUSE_GDP_VERIFY": "0",
                "SGLANG_NS_GDP_VERIFY_KERNEL": "2",
                "SGLANG_NS_DECODE_BUNDLE": "0",
            }
        )
        self.assertEqual(mod.VERIFY_KERNEL_MODE, 0)
        self.assertFalse(mod.DECODE_BUNDLE)


def _mixer(z=4, mixed=6, b=3, a=1):
    """in_proj rows are [z, mixed_vkq, b, a]."""
    mixer = ns.NemotronShortcutGDPMixer.__new__(ns.NemotronShortcutGDPMixer)
    torch.nn.Module.__init__(mixer)
    projected = torch.zeros(2, z + mixed + b + a, dtype=torch.bfloat16)
    mixer.__dict__.update(
        split_sizes=[z, mixed, b, a],
        value_dim=z,
        g_clamp_value=3.0,
        in_proj=MagicMock(return_value=(projected, None)),
        attn=MagicMock(return_value=torch.zeros(2, 2, 2)),
        norm=MagicMock(return_value="normed"),
        out_proj=MagicMock(return_value=("out", None)),
        _decay_bound=MagicMock(return_value="bound"),
        _clamp_decay_input=MagicMock(side_effect=lambda x: x),
    )
    return mixer


def _batch(verify):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: verify)
    )


class TestMixerVerifyDispatch(CustomTestCase):
    def test_verify_takes_the_fused_glue_when_enabled(self):
        mixer = _mixer()
        gates = (torch.zeros(2, 1, dtype=torch.bfloat16), torch.zeros(2, 3))
        with patch(f"{_MODULE}._FUSE_GDP_VERIFY", True), patch(f"{_MODULE}._gv") as gvm:
            gvm.DECODE_BUNDLE = False
            gvm.gates_prep.return_value = gates
            out = mixer.forward(torch.zeros(2, 8), _batch(True))
        self.assertEqual(out, "out")
        gvm.gates_prep.assert_called_once()
        gvm.gates_defer.assert_not_called()
        mixer._clamp_decay_input.assert_not_called()
        kwargs = mixer.attn.call_args.kwargs
        self.assertIs(kwargs["a"], gates[0])
        self.assertIs(kwargs["b"], gates[1])
        # strided view of the projection is passed in place (no .contiguous() copy)
        self.assertFalse(kwargs["mixed_qkv"].is_contiguous())

    def test_bundle_defers_the_gates_into_the_conv_launch(self):
        mixer = _mixer()
        with patch(f"{_MODULE}._FUSE_GDP_VERIFY", True), patch(f"{_MODULE}._gv") as gvm:
            gvm.DECODE_BUNDLE = True
            gvm.gates_defer.return_value = ("a", "b")
            mixer.forward(torch.zeros(2, 8), _batch(True))
        gvm.gates_defer.assert_called_once()
        gvm.gates_prep.assert_not_called()

    def test_stock_path_otherwise(self):
        for fuse, verify in ((False, True), (True, False)):
            mixer = _mixer()
            with (
                patch(f"{_MODULE}._FUSE_GDP_VERIFY", fuse),
                patch(f"{_MODULE}._gv") as gvm,
            ):
                mixer.forward(torch.zeros(2, 8), _batch(verify))
            gvm.gates_prep.assert_not_called()
            gvm.gates_defer.assert_not_called()
            mixer._clamp_decay_input.assert_called_once()
            self.assertTrue(mixer.attn.call_args.kwargs["mixed_qkv"].is_contiguous())

    def test_no_clamp_value_keeps_the_stock_path(self):
        mixer = _mixer()
        mixer.g_clamp_value = None
        with patch(f"{_MODULE}._FUSE_GDP_VERIFY", True), patch(f"{_MODULE}._gv") as gvm:
            mixer.forward(torch.zeros(2, 8), _batch(True))
        gvm.gates_prep.assert_not_called()
        gvm.gates_defer.assert_not_called()

    def test_decay_bound_is_cached(self):
        mixer = ns.NemotronShortcutGDPMixer.__new__(ns.NemotronShortcutGDPMixer)
        torch.nn.Module.__init__(mixer)
        mixer.A_log = torch.nn.Parameter(torch.zeros(2))
        mixer.dt_bias = torch.nn.Parameter(torch.zeros(2))
        mixer.g_clamp_value = 3.0
        with patch(f"{_MODULE}._fz.decay_bound", return_value="bound") as fn:
            self.assertEqual(mixer._decay_bound(), "bound")
            self.assertEqual(mixer._decay_bound(), "bound")
        fn.assert_called_once()


def _layer(cls, **attrs):
    layer = cls.__new__(cls)
    torch.nn.Module.__init__(layer)
    layer.__dict__.update(attrs)
    return layer


class TestBundleEligibility(CustomTestCase):
    def setUp(self):
        self.ok = torch.zeros(2, 12, dtype=torch.float32)

    def test_single_branch_layer(self):
        layer = _layer(ns.NemotronShortcutSingleBranchLayer)
        self.assertTrue(layer.bundle_ok(self.ok))
        self.assertFalse(layer.bundle_ok(self.ok.to(torch.bfloat16)))
        self.assertFalse(layer.bundle_ok(torch.zeros(12, 2).t()))

    def test_moe_layer_needs_wide_read_and_no_post_norm(self):
        layer = _layer(
            ns.ShortcutMoELayer, shortcut_read=MagicMock(), shortcut_post_norm=None
        )
        self.assertTrue(layer.bundle_ok(self.ok))
        layer.shortcut_read = None
        self.assertFalse(layer.bundle_ok(self.ok))
        layer.shortcut_read = MagicMock()
        layer.shortcut_post_norm = object()
        self.assertFalse(layer.bundle_ok(self.ok))
        layer.shortcut_post_norm = None
        self.assertFalse(layer.bundle_ok(self.ok.to(torch.bfloat16)))


class TestDeferredWrite(CustomTestCase):
    def _layer(self):
        rc = MagicMock()
        rc.fused_read_coeff.return_value = "rc"
        rc.fused_write_coeffs.return_value = ("gamma", "wgt")
        return _layer(
            ns.NemotronShortcutSingleBranchLayer,
            input_layernorm=SimpleNamespace(
                variance_epsilon=1e-5, weight=SimpleNamespace(data="w")
            ),
            residual_connection=rc,
            is_mlp=True,
            uses_gdp=False,
            mlp=MagicMock(return_value=torch.zeros(2, 4)),
        )

    def test_default_reads_then_writes(self):
        layer = self._layer()
        streams = torch.zeros(2, 12)
        with patch(f"{_MODULE}._fz") as fz:
            fz.wide_step.side_effect = [(streams, ["branch"]), ("new", [])]
            out = layer._forward_fused(streams, None)
        self.assertEqual(out, "new")
        self.assertEqual(fz.wide_step.call_count, 2)
        layer.mlp.assert_called_once_with("branch")

    def test_pre_reads_skip_the_read_launch_and_defer_returns_the_write(self):
        layer = self._layer()
        streams = torch.zeros(2, 12)
        with patch(f"{_MODULE}._fz") as fz:
            out_streams, write = layer._forward_fused(
                streams, None, pre_reads=["pre"], defer_write=True
            )
        fz.wide_step.assert_not_called()
        layer.mlp.assert_called_once_with("pre")
        self.assertIs(out_streams, streams)
        self.assertEqual(write[1:], (None, "gamma", "wgt"))
        self.assertEqual(write[0].dtype, torch.bfloat16)


class TestBundledLayerLoop(CustomTestCase):
    def _model(self, layers):
        model = ns.NemotronShortcutTextModel.__new__(ns.NemotronShortcutTextModel)
        torch.nn.Module.__init__(model)
        model.layers = layers
        model.norm = SimpleNamespace(
            variance_epsilon=1e-5, weight=SimpleNamespace(data="nw")
        )
        model.residual_readout = SimpleNamespace(fused_coeff=lambda: "ro")
        return model

    def test_closing_write_and_next_reads_share_one_launch(self):
        log = []

        def fused_layer(name, ok=True):
            layer = MagicMock()
            layer.bundle_ok.return_value = ok
            layer.first_reads.return_value = (1e-5, [f"reads_{name}"])

            def run(streams, fb, pre_reads=None, defer_write=False):
                log.append((name, "layer", pre_reads, defer_write))
                return f"s_{name}", f"pend_{name}"

            layer._forward_fused.side_effect = run
            layer.side_effect = lambda streams, fb: (
                log.append((name, "plain")) or f"plain_{name}"
            )
            return layer

        layers = [fused_layer("a"), fused_layer("b"), fused_layer("c", ok=False)]
        layers.append(fused_layer("d"))
        model = self._model(layers)

        def wide_step(streams, eps, write=None, reads=()):
            log.append(("wide", streams, write, tuple(reads)))
            return f"w{len(log)}", [f"out{len(log)}"]

        with patch(f"{_MODULE}._fz") as fz:
            fz.wide_step.side_effect = wide_step
            out = model._forward_bundled(torch.zeros(2, 12), None)

        kinds = [e[0] if e[0] != "wide" else "W" for e in log]
        # a: first layer, own reads; b: merged (write of a + reads of b); c: not eligible, so
        # b's write is flushed alone; d: eligible, but nothing is pending, so own reads;
        # then the readout merges d's write.
        self.assertEqual(kinds, ["a", "W", "b", "W", "c", "d", "W"])
        merged = log[1]
        self.assertEqual(merged[2], "pend_a")
        self.assertEqual(merged[3], ("reads_b",))
        self.assertEqual(log[2][2], [f"out{2}"])  # b consumes the merged launch's reads
        flush = log[3]
        self.assertEqual(flush[2], "pend_b")
        self.assertEqual(flush[3], ())
        self.assertEqual(log[5][2], None)  # d reads by itself
        final = log[6]
        self.assertEqual(final[2], "pend_d")
        self.assertEqual(final[3], (("ro", "nw"),))
        self.assertEqual(out, "out7")


class TestTextModelDispatch(CustomTestCase):
    def _model(self):
        model = ns.NemotronShortcutTextModel.__new__(ns.NemotronShortcutTextModel)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(residual_in_fp32=True)
        model.num_streams = 3
        model.layers = []
        model.norm = MagicMock(return_value="plain")
        model.residual_readout = MagicMock()
        model._forward_bundled = MagicMock(return_value="bundled")
        return model

    def _run(self, rows, dtype=torch.bfloat16, bundle=True):
        model = self._model()
        x = torch.zeros(rows, 4, dtype=dtype)
        with (
            patch(f"{_MODULE}._DECODE_BUNDLE", bundle),
            patch(f"{_MODULE}._FUSE", False),
        ):
            return model.forward(None, None, input_embeds=x), model

    def test_decode_sized_steps_take_the_bundled_loop(self):
        out, model = self._run(8)
        self.assertEqual(out, "bundled")
        streams = model._forward_bundled.call_args.args[0]
        self.assertEqual(streams.dtype, torch.float32)
        self.assertEqual(tuple(streams.shape), (8, 12))

    def test_switch_off_or_large_step_keeps_the_plain_loop(self):
        for rows, bundle in ((8, False), (ns._BUNDLE_MAX_ROWS + 1, True)):
            out, model = self._run(rows, bundle=bundle)
            self.assertEqual(out, "plain")
            model._forward_bundled.assert_not_called()


class TestVerifyPrepReuse(CustomTestCase):
    """The prep tables are shared by the GDP layers of one forward, but a graph warmup and the
    capture that follows on the same batch must not share them."""

    def _call(self, backend, fb, layer_id, capturing, B=2, T=2):
        layer = SimpleNamespace(
            layer_id=layer_id,
            num_v_heads=1,
            head_k_dim=4,
            head_v_dim=4,
            conv_weights=None,
            bias=None,
            activation="silu",
            A_log=None,
            dt_bias=None,
        )
        fb.spec_info = SimpleNamespace(draft_token_num=T)
        M = B * T
        out = torch.zeros(B, T, 1, 4)
        with (
            patch.dict(sys.modules, {"flashinfer": MagicMock()}),
            patch("sglang.kernels.ops.mamba.causal_conv1d_triton.causal_conv1d_update"),
            patch(
                "sglang.srt.layers.attention.linear.utils."
                "select_verify_intermediate_state_indices",
                return_value=torch.arange(B + 1),
            ),
            patch.object(
                gv, "verify_prep", return_value=(torch.zeros(B), torch.zeros(B, T))
            ) as prep,
            patch.object(
                gv.torch.cuda, "is_current_stream_capturing", return_value=capturing
            ),
            patch.object(gv, "seed_state"),
            patch.object(gv, "VERIFY_KERNEL_MODE", 0),
        ):
            import flashinfer

            flashinfer.cake_gated_delta_product_mtp.return_value = (out, None)
            gv.verify_cake(
                backend,
                layer,
                fb,
                torch.zeros(M, 12, dtype=torch.bfloat16),
                torch.zeros(M, 1, dtype=torch.bfloat16),
                torch.zeros(M, 3, dtype=torch.bfloat16),
            )
        return prep.call_count

    def _backend(self):
        lc = SimpleNamespace(
            conv=[torch.zeros(1)],
            intermediate_conv_window=[torch.zeros(1)],
            intermediate_ssm=torch.zeros(4, 2, 1, 4, 4),
            temporal=torch.zeros(4, 1, 4, 4),
        )
        return SimpleNamespace(
            forward_metadata=SimpleNamespace(
                retrieve_parent_token=None,
                mamba_cache_indices=torch.tensor([0, 1, 2], dtype=torch.int32),
            ),
            state_layer_cache=lambda layer_id: lc,
            verify_intermediate_state_indices=None,
            req_to_token_pool=SimpleNamespace(size=8),
            num_householder=3,
        )

    def test_tables_are_built_once_per_forward(self):
        backend, fb = self._backend(), SimpleNamespace(req_pool_indices=None)
        self.assertEqual(self._call(backend, fb, 0, False), 1)
        self.assertEqual(self._call(backend, fb, 1, False), 0)
        self.assertEqual(self._call(backend, fb, 5, False), 0)

    def test_capture_after_warmup_rebuilds(self):
        backend, fb = self._backend(), SimpleNamespace(req_pool_indices=None)
        self.assertEqual(self._call(backend, fb, 0, False), 1)
        self.assertEqual(
            self._call(backend, fb, 1, True), 1
        )  # same batch, now capturing
        self.assertEqual(self._call(backend, fb, 2, True), 0)

    def test_new_forward_rebuilds(self):
        backend, fb = self._backend(), SimpleNamespace(req_pool_indices=None)
        self.assertEqual(self._call(backend, fb, 3, False), 1)
        self.assertEqual(
            self._call(backend, fb, 0, False), 1
        )  # layer id did not increase
        other = SimpleNamespace(req_pool_indices=None)
        self.assertEqual(
            self._call(backend, other, 4, False), 1
        )  # another batch object

    def test_kernel_mode_2_without_glue_fails_clearly(self):
        backend, fb = self._backend(), SimpleNamespace(req_pool_indices=None)
        layer = SimpleNamespace(
            layer_id=0,
            num_v_heads=1,
            head_k_dim=4,
            head_v_dim=4,
            conv_weights=None,
            bias=None,
            activation="silu",
            A_log=None,
            dt_bias=None,
        )
        fb.spec_info = SimpleNamespace(draft_token_num=2)
        with (
            patch.dict(sys.modules, {"flashinfer": MagicMock()}),
            patch("sglang.kernels.ops.mamba.causal_conv1d_triton.causal_conv1d_update"),
            patch(
                "sglang.srt.layers.attention.linear.utils."
                "select_verify_intermediate_state_indices",
                return_value=torch.arange(3),
            ),
            patch.object(
                gv, "verify_prep", return_value=(torch.zeros(2), torch.zeros(2, 2))
            ),
            patch.object(
                gv.torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            patch.object(gv, "seed_state"),
            patch.object(gv, "VERIFY_KERNEL_MODE", 2),
        ):
            with self.assertRaisesRegex(RuntimeError, "DECODE_BUNDLE"):
                gv.verify_cake(
                    backend,
                    layer,
                    fb,
                    torch.zeros(4, 12, dtype=torch.bfloat16),
                    torch.zeros(4, 1, dtype=torch.bfloat16),
                    torch.zeros(4, 3, dtype=torch.bfloat16),
                )


class TestBackendVerifyDispatch(CustomTestCase):
    def _backend(self):
        from sglang.srt.layers.attention.linear import gdp_backend

        backend = gdp_backend.GDPAttnBackend.__new__(gdp_backend.GDPAttnBackend)
        backend.forward_metadata = SimpleNamespace(retrieve_parent_token="tree")
        return gdp_backend, backend

    def test_fused_verify_only_for_row_strided_inputs_and_dense_gates(self):
        gdp_backend, backend = self._backend()
        mixed = torch.zeros(4, 12)
        a, b = torch.zeros(4, 2), torch.zeros(4, 6)
        with (
            patch.object(gdp_backend, "FUSE_GDP_VERIFY", True),
            patch.object(gdp_backend, "verify_cake", return_value="fused") as vc,
        ):
            self.assertEqual(
                backend._forward_target_verify("layer", "fb", mixed, a, b), "fused"
            )
            vc.assert_called_once_with(backend, "layer", "fb", mixed, a, b)
            vc.reset_mock()
            # stock path (here: stopped at its first check) for non-dense inputs
            for args in (
                (mixed.t(), a, b),
                (mixed, torch.zeros(2, 4).t(), b),
                (mixed, a, torch.zeros(6, 4).t()),
            ):
                with self.assertRaises(NotImplementedError):
                    backend._forward_target_verify("layer", "fb", *args)
            vc.assert_not_called()

    def test_off_by_default(self):
        gdp_backend, backend = self._backend()
        self.assertFalse(gdp_backend.FUSE_GDP_VERIFY)
        with patch.object(gdp_backend, "verify_cake") as vc:
            with self.assertRaises(NotImplementedError):
                backend._forward_target_verify(
                    "layer",
                    "fb",
                    torch.zeros(4, 12),
                    torch.zeros(4, 2),
                    torch.zeros(4, 6),
                )
        vc.assert_not_called()


if __name__ == "__main__":
    unittest.main()
