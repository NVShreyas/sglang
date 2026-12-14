"""Dispatch checks for the decode bundle and the fused GDP verify glue on CPU.

Covers --enable-shortcut-decode-bundle, --enable-shortcut-fused-gdp-verify and
--enable-shortcut-gated-norm-quant: which path each layer / mixer / backend takes, the launch
order of the bundled layer loop and the reuse rules of the per-forward verify tables.
The Triton and CUDA kernels need a GPU and are not run here; they are mocked.
"""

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


def _kernel_args(**flags):
    names = (
        "enable_shortcut_fused_glue",
        "enable_shortcut_fused_glue_quant",
        "enable_shortcut_fused_gdp_verify",
        "enable_shortcut_decode_bundle",
        "enable_shortcut_gated_norm_quant",
    )
    kernel = SimpleNamespace(**{n: flags.get(n, False) for n in names})
    return SimpleNamespace(kernel=kernel)


class TestSwitchDependencies(CustomTestCase):
    def _flags(self, **flags):
        with patch(f"{_MODULE}.get_exec", return_value=_kernel_args(**flags)):
            return ns._decode_flags()

    def test_defaults_are_off(self):
        self.assertEqual(self._flags(), (False, False, False))

    def test_everything_needs_the_fused_glue(self):
        self.assertEqual(
            self._flags(
                enable_shortcut_fused_gdp_verify=True,
                enable_shortcut_decode_bundle=True,
                enable_shortcut_fused_glue_quant=True,
                enable_shortcut_gated_norm_quant=True,
            ),
            (False, False, False),
        )

    def test_bundle_and_verify_are_independent(self):
        glue = {"enable_shortcut_fused_glue": True}
        self.assertEqual(
            self._flags(**glue, enable_shortcut_decode_bundle=True),
            (False, True, False),
        )
        self.assertEqual(
            self._flags(**glue, enable_shortcut_fused_gdp_verify=True),
            (True, False, False),
        )

    def test_gated_norm_quant_needs_verify_glue_and_quant(self):
        glue = {
            "enable_shortcut_fused_glue": True,
            "enable_shortcut_gated_norm_quant": True,
        }
        self.assertFalse(self._flags(**glue, enable_shortcut_fused_glue_quant=True)[2])
        self.assertFalse(self._flags(**glue, enable_shortcut_fused_gdp_verify=True)[2])
        self.assertTrue(
            self._flags(
                **glue,
                enable_shortcut_fused_glue_quant=True,
                enable_shortcut_fused_gdp_verify=True,
            )[2]
        )


def _mixer(z=4, mixed=6, b=3, a=1):
    """in_proj rows are [z, mixed_vkq, b, a]."""
    mixer = ns.NemotronShortcutGDPMixer.__new__(ns.NemotronShortcutGDPMixer)
    torch.nn.Module.__init__(mixer)
    projected = torch.zeros(2, z + mixed + b + a, dtype=torch.bfloat16)
    mixer.__dict__.update(
        split_sizes=[z, mixed, b, a],
        value_dim=z,
        g_clamp_value=3.0,
        fuse_verify=True,
        defer_gates=False,
        fuse_gated_quant=False,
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
        with patch(f"{_MODULE}._gdp_verify") as get_gv:
            gvm = get_gv.return_value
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
        mixer.defer_gates = True
        with patch(f"{_MODULE}._gdp_verify") as get_gv:
            gvm = get_gv.return_value
            gvm.gates_defer.return_value = ("a", "b")
            mixer.forward(torch.zeros(2, 8), _batch(True))
        gvm.gates_defer.assert_called_once()
        gvm.gates_prep.assert_not_called()

    def test_stock_path_otherwise(self):
        for fuse, verify in ((False, True), (True, False)):
            mixer = _mixer()
            mixer.fuse_verify = fuse
            with patch(f"{_MODULE}._gdp_verify") as get_gv:
                gvm = get_gv.return_value
                mixer.forward(torch.zeros(2, 8), _batch(verify))
            gvm.gates_prep.assert_not_called()
            gvm.gates_defer.assert_not_called()
            mixer._clamp_decay_input.assert_called_once()
            self.assertTrue(mixer.attn.call_args.kwargs["mixed_qkv"].is_contiguous())

    def test_decay_bound_is_cached(self):
        mixer = ns.NemotronShortcutGDPMixer.__new__(ns.NemotronShortcutGDPMixer)
        torch.nn.Module.__init__(mixer)
        mixer.A_log = torch.nn.Parameter(torch.zeros(2))
        mixer.dt_bias = torch.nn.Parameter(torch.zeros(2))
        mixer.g_clamp_value = 3.0
        with patch(f"{_MODULE}._fz") as fz:
            fn = fz.return_value.decay_bound
            fn.return_value = "bound"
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
        self.fb = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))

    def test_layers_need_the_fused_layer_path_and_fp32_streams(self):
        for cls in (ns.NemotronShortcutSingleBranchLayer, ns.ShortcutMoELayer):
            layer = _layer(cls, fuse_layer=True)
            self.assertTrue(layer.bundle_ok(self.ok, self.fb))
            self.assertFalse(layer.bundle_ok(self.ok.to(torch.bfloat16), self.fb))
            self.assertFalse(layer.bundle_ok(torch.zeros(12, 2).t(), self.fb))
            layer.fuse_layer = False
            self.assertFalse(layer.bundle_ok(self.ok, self.fb))

    def test_idle_batches_are_not_bundled(self):
        layer = _layer(ns.ShortcutMoELayer, fuse_layer=True)
        idle = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: True))
        self.assertFalse(layer.bundle_ok(self.ok, idle))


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
            first_reads=lambda rows: (1e-5, ["reads"]),
            mlp=MagicMock(return_value=torch.zeros(2, 4)),
        )

    def test_default_reads_then_writes(self):
        layer = self._layer()
        streams = torch.zeros(2, 12)
        with patch(f"{_MODULE}._fz") as get_fz:
            fz = get_fz.return_value
            fz.wide_step.side_effect = [(streams, ["branch"]), ("new", [])]
            out = layer._forward_fused(streams, None)
        self.assertEqual(out, "new")
        self.assertEqual(fz.wide_step.call_count, 2)
        layer.mlp.assert_called_once_with("branch")

    def test_pre_reads_skip_the_read_launch_and_defer_returns_the_write(self):
        layer = self._layer()
        streams = torch.zeros(2, 12)
        with patch(f"{_MODULE}._fz") as get_fz:
            out_streams, write = layer._forward_fused(
                streams, None, pre_reads=["pre"], defer_write=True
            )
        get_fz.return_value.wide_step.assert_not_called()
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

        with patch(f"{_MODULE}._fz") as get_fz:
            get_fz.return_value.wide_step.side_effect = wide_step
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
        model.num_streams = 3
        model.layers = []
        model.norm = MagicMock(return_value="plain")
        model.residual_readout = MagicMock()
        model._forward_bundled = MagicMock(return_value="bundled")
        model.bundle_layers = True
        return model

    def _run(self, rows, dtype=torch.bfloat16, bundle=True):
        model = self._model()
        model.bundle_layers = bundle
        x = torch.zeros(rows, 4, dtype=dtype)
        return model.forward(None, None, input_embeds=x), model

    def test_decode_sized_steps_take_the_bundled_loop(self):
        out, model = self._run(8)
        self.assertEqual(out, "bundled")
        streams = model._forward_bundled.call_args.args[0]
        self.assertEqual(streams.dtype, torch.float32)
        self.assertEqual(tuple(streams.shape), (8, 12))

    def test_switch_off_or_large_step_keeps_the_plain_loop(self):
        for rows, bundle in ((8, False), (ns._QUANT_MAX_ROWS + 1, True)):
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


class TestBackendVerifyDispatch(CustomTestCase):
    def _backend(self):
        from sglang.srt.layers.attention.linear import gdp_backend

        backend = gdp_backend.GDPAttnBackend.__new__(gdp_backend.GDPAttnBackend)
        backend.forward_metadata = SimpleNamespace(retrieve_parent_token="tree")
        backend.fuse_verify = False
        return gdp_backend, backend

    def test_fused_verify_only_for_row_strided_inputs_and_dense_gates(self):
        gdp_backend, backend = self._backend()
        mixed = torch.zeros(4, 12)
        a, b = torch.zeros(4, 2), torch.zeros(4, 6)
        backend.fuse_verify = True
        with patch.object(gdp_backend, "verify_cake", return_value="fused") as vc:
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
        self.assertFalse(backend.fuse_verify)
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
