"""Dispatch and decision checks for four default-off decode-path switches, on CPU.

Covers SGLANG_NS_GEMM_OVERLAP (when the side-stream topology is taken and in what order the
streams are forked and joined), SGLANG_NS_ATTNGLUE_HOIST (the once-per-forward verify rows and
when the single-launch q/k/v cast applies), SGLANG_NS_COMMIT_FUSED (mode validation and the
choice between the fused and the stock commit) and the in-place variant of the patched verify
kernel's source transform. Kernels need a GPU and are mocked; no numerics are checked here.
"""

import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.kernels.ops.mamba import ns_commit_fused as cf  # noqa: E402
from sglang.srt.layers.attention import sdsa_backend as sb  # noqa: E402
from sglang.srt.layers.attention.linear import gdp_verify_fused as gv  # noqa: E402
from sglang.srt.layers.attention.linear import ns_cake_verify as ck  # noqa: E402
from sglang.srt.layers.moe.moe_runner import flashinfer_cutedsl as cd  # noqa: E402
from sglang.srt.models import nemotron_shortcut as ns  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_MODULE = "sglang.srt.models.nemotron_shortcut"
_SDSA = "sglang.srt.layers.attention.sdsa_backend"


def _mode(**flags):
    names = ("is_decode_or_idle", "is_target_verify", "is_draft_extend_v2")
    return SimpleNamespace(**{n: (lambda v=flags.get(n, False): v) for n in names})


def _batch(**flags):
    return SimpleNamespace(forward_mode=_mode(**flags))


class TestDefaultsAreOff(CustomTestCase):
    def test_switches(self):
        self.assertEqual(ns._GEMM_OVERLAP_MASK, 0)
        self.assertFalse(ns._GEMM_OVERLAP)
        self.assertFalse(sb._ATTNGLUE_HOIST)
        self.assertEqual(cf.COMMIT_MODE, 0)
        self.assertEqual(gv.COMMIT_MODE, 0)
        self.assertFalse(cd._NOSWAP_EXT)


class TestDecodeLike(CustomTestCase):
    def test_graph_step_kinds_overlap_and_prefill_does_not(self):
        for kind in ("is_decode_or_idle", "is_target_verify", "is_draft_extend_v2"):
            self.assertTrue(ns._decode_like(_batch(**{kind: True})), kind)
        self.assertFalse(ns._decode_like(_batch()))
        self.assertFalse(ns._decode_like(None))


def _moe(shared=True):
    moe = ns.NemotronShortcutMoE.__new__(ns.NemotronShortcutMoE)
    torch.nn.Module.__init__(moe)
    moe.__dict__.update(
        shared_experts=MagicMock() if shared else None,
        reduce_routed=False,
        fc2_norm=None,
        gate=SimpleNamespace(weight=torch.zeros(4, 3)),
        topk=MagicMock(return_value="topk"),
        fc1_latent_proj=MagicMock(return_value=("latent", None)),
        experts=MagicMock(return_value="routed"),
        fc2_latent_proj=MagicMock(return_value=("out", None)),
    )
    return moe


_DECODE = _batch(is_decode_or_idle=True)


def _capturing(value):
    """torch.cuda.is_current_stream_capturing, which a CPU-only torch build cannot answer."""
    return patch("torch.cuda.is_current_stream_capturing", return_value=value)


class TestOverlapDispatch(CustomTestCase):
    def _ok(self, moe, rows=8, fb=_DECODE, mask_on=True, capturing=True):
        with (
            patch(f"{_MODULE}._GEMM_OVERLAP", mask_on),
            _capturing(capturing),
        ):
            return moe.overlap_ok(rows, fb)

    def test_taken_only_inside_a_decode_graph_capture(self):
        moe = _moe()
        self.assertTrue(self._ok(moe))
        self.assertFalse(self._ok(moe, mask_on=False))
        self.assertFalse(self._ok(moe, capturing=False))
        self.assertFalse(self._ok(moe, fb=_batch()))  # prefill / extend
        self.assertFalse(self._ok(moe, fb=None))
        self.assertFalse(self._ok(moe, rows=0))
        self.assertFalse(self._ok(moe, rows=ns._BUNDLE_MAX_ROWS + 1))
        self.assertTrue(self._ok(moe, rows=ns._BUNDLE_MAX_ROWS))
        self.assertFalse(self._ok(_moe(shared=False)))

    def test_forward_stays_sequential_unless_deferred_and_ok(self):
        moe = _moe()
        moe.shared_experts.return_value = "shared"
        fb = _batch(is_decode_or_idle=True)
        with (
            patch.object(moe, "overlap_ok", return_value=True),
            patch.object(moe, "_forward_overlap", return_value=("o", "s")) as ov,
        ):
            self.assertEqual(
                moe(torch.zeros(2, 3), "sh", fb, defer_shared_add=True, pre="p"),
                ("o", "s"),
            )
            ov.assert_called_once()
            self.assertEqual(ov.call_args.args[2], "p")
            # without defer_shared_add the stock sequential path runs
            with patch(f"{_MODULE}.torch.mm"):
                out = moe(torch.zeros(2, 3), "sh", fb)
            self.assertEqual(ov.call_count, 1)
            self.assertEqual(out, "outshared")  # shared output added to the routed one
        moe.shared_experts.assert_called_once_with("sh")
        moe.experts.assert_called_once_with("latent", "topk")

    def test_routed_prep_order(self):
        moe = _moe()
        log = []
        with patch(f"{_MODULE}.torch.mm", side_effect=lambda *a, **k: log.append("mm")):
            moe.topk.side_effect = lambda *a: log.append("topk") or "topk"
            moe.fc1_latent_proj.side_effect = lambda x: log.append("fc1") or (
                "latent",
                None,
            )
            self.assertEqual(moe.routed_prep(torch.zeros(2, 3)), ("latent", "topk"))
        self.assertEqual(log, ["mm", "topk", "fc1"])


class _Streams:
    """Records fork / join edges and which stream each op was issued on."""

    def __init__(self):
        self.log = []
        self.cur = MagicMock(name="main")
        self.s = [MagicMock(name=f"s{i}") for i in (1, 2, 3)]
        self.on = "main"
        self.cur.wait_stream.side_effect = lambda o: self.log.append(
            ("join", o._mock_name)
        )
        for st in self.s:
            st.wait_stream.side_effect = lambda o, st=st: self.log.append(
                ("fork", st._mock_name)
            )

    def stream_ctx(self, st):
        outer = self

        class Ctx:
            def __enter__(self):
                self.prev, outer.on = outer.on, st._mock_name

            def __exit__(self, *a):
                outer.on = self.prev

        return Ctx()

    def patches(self):
        return (
            patch(f"{_MODULE}._ov_streams", return_value=tuple(self.s)),
            patch("torch.cuda.current_stream", return_value=self.cur),
            patch("torch.cuda.stream", side_effect=self.stream_ctx),
        )


class TestForwardOverlapTopology(CustomTestCase):
    def _run(self, mask, pre=None):
        moe = _moe()
        st = _Streams()
        ops = []

        def tag(name, ret):
            return lambda *a, **k: ops.append((name, st.on)) or ret

        moe.shared_experts.forward_partial.side_effect = tag("shared", "partial")
        moe.fc1_latent_proj.side_effect = tag("fc1", ("latent", None))
        moe.topk.side_effect = tag("topk", "topk")
        moe.experts.side_effect = tag("experts", "routed")
        moe.fc2_latent_proj.side_effect = tag("fc2", ("out", None))
        p1, p2, p3 = st.patches()
        with (
            patch(f"{_MODULE}._GEMM_OVERLAP_MASK", mask),
            p1,
            p2,
            p3,
            patch(f"{_MODULE}.torch.mm", side_effect=tag("router", "logits")),
            patch(f"{_MODULE}._row_reduce", side_effect=tag("reduce", "red")),
        ):
            out = moe._forward_overlap(torch.zeros(2, 3), "sh", pre)
        return out, ops, st.log

    def test_shared_expert_beside_the_routed_branch_and_fc1_beside_router(self):
        out, ops, edges = self._run(3)
        self.assertEqual(out, ("out", "red"))
        on = dict(ops)
        self.assertEqual(on["shared"], "s2")
        self.assertEqual(on["fc1"], "s1")
        for name in ("router", "topk", "experts", "fc2", "reduce"):
            self.assertEqual(on[name], "main", name)
        # forks precede the side work, joins precede the first consumer
        self.assertEqual(edges[0], ("fork", "s2"))
        self.assertEqual(edges[1], ("fork", "s1"))
        self.assertLess(edges.index(("join", "s1")), len(edges))
        self.assertEqual(edges[-1], ("join", "s2"))
        self.assertEqual(
            [n for n, _ in ops],
            ["shared", "fc1", "router", "topk", "experts", "fc2", "reduce"],
        )

    def test_mask_2_keeps_fc1_on_the_main_stream(self):
        _, ops, edges = self._run(2)
        self.assertEqual(dict(ops)["fc1"], "main")
        self.assertNotIn(("fork", "s1"), edges)

    def test_mask_8_style_prepared_inputs_join_stream_3(self):
        _, ops, edges = self._run(14, pre=("pre_latent", "pre_topk"))
        names = [n for n, _ in ops]
        self.assertNotIn("fc1", names)
        self.assertNotIn("router", names)
        self.assertIn(("join", "s3"), edges)
        # prepared inputs are joined from stream 3, then only the experts, fc2 and the reduce remain
        self.assertEqual(names, ["shared", "experts", "fc2", "reduce"])

    def test_mask_without_shared_bit_runs_shared_after_fc2_on_main(self):
        _, ops, edges = self._run(1)
        self.assertEqual(dict(ops)["shared"], "main")
        self.assertEqual([n for n, _ in ops][-2:], ["shared", "reduce"])
        self.assertNotIn(("fork", "s2"), edges)


def _moe_layer(moe):
    layer = ns.ShortcutMoELayer.__new__(ns.ShortcutMoELayer)
    torch.nn.Module.__init__(layer)
    rc = MagicMock()
    rc.fused_read_coeff.return_value = "rc"
    rc.fused_write_coeffs.return_value = ("gamma", "wgt")
    layer.__dict__.update(
        shortcut_read=MagicMock(fused_coeff=MagicMock(return_value="rc0")),
        shortcut_input_layernorm=SimpleNamespace(weight=SimpleNamespace(data="w0")),
        input_layernorm=SimpleNamespace(
            variance_epsilon=1e-5, weight=SimpleNamespace(data="w")
        ),
        pre_moe_layernorm=SimpleNamespace(weight=SimpleNamespace(data="w2")),
        mixer_residual_connection=rc,
        moe_residual_connection=rc,
        uses_gdp=False,
        self_attn=MagicMock(return_value=torch.zeros(2, 4)),
        moe=moe,
    )
    return layer


class TestLayerPreparesRoutedBranchBesideMixer(CustomTestCase):
    def _run(self, mask, ok):
        moe = MagicMock()
        moe.overlap_ok.return_value = ok
        moe.routed_prep.return_value = ("lat", "tk")
        moe.return_value = (torch.zeros(2, 4), None)
        layer = _moe_layer(moe)
        st = _Streams()
        p1, p2, p3 = st.patches()
        with (
            patch(f"{_MODULE}._GEMM_OVERLAP_MASK", mask),
            patch(f"{_MODULE}._fz") as fz,
            p1,
            p2,
            p3,
        ):
            routed = torch.zeros(2, 3)
            fz.wide_step.side_effect = [
                ("s", [routed, "mixer"]),
                ("s", ["shared"]),
                ("s", []),
            ]
            layer._forward_fused(torch.zeros(2, 12), "fb")
        return moe, st

    def test_mask_8_hands_prepared_inputs_to_the_moe(self):
        moe, st = self._run(8, True)
        moe.routed_prep.assert_called_once()
        self.assertEqual(moe.routed_prep.call_args.args[0].shape, (2, 3))
        self.assertEqual(moe.call_args.kwargs["pre"], ("lat", "tk"))
        self.assertTrue(moe.call_args.kwargs["defer_shared_add"])
        self.assertIn(("fork", "s3"), st.log)

    def test_no_bit_8_or_not_ok_keeps_the_stock_call(self):
        for mask, ok in ((6, True), (8, False), (0, True)):
            moe, st = self._run(mask, ok)
            moe.routed_prep.assert_not_called()
            self.assertNotIn("pre", moe.call_args.kwargs, (mask, ok))
            self.assertEqual(st.log, [])


class TestAttentionIndexerOverlap(CustomTestCase):
    def _attn(self):
        attn = ns.NemotronShortcutAttention.__new__(ns.NemotronShortcutAttention)
        torch.nn.Module.__init__(attn)
        attn.__dict__.update(
            q_size=2,
            kv_size=1,
            indexer=SimpleNamespace(
                q_proj=MagicMock(return_value=("iq", None)),
                k_proj=MagicMock(return_value=("ik", None)),
            ),
            qkv_proj=MagicMock(return_value=(torch.zeros(2, 4), None)),
            attn=MagicMock(return_value=torch.zeros(2, 2)),
            o_proj=MagicMock(return_value=("o", None)),
        )
        return attn

    def _run(self, mask, capturing=True, fb=None):
        attn = self._attn()
        st = _Streams()
        p1, p2, p3 = st.patches()
        fb = _batch(is_target_verify=True) if fb is None else fb
        with (
            patch(f"{_MODULE}._GEMM_OVERLAP_MASK", mask),
            patch(f"{_MODULE}._FUSE", True),
            _capturing(capturing),
            p1,
            p2,
            p3,
        ):
            out = attn(torch.zeros(2, 3), fb)
        return attn, st, out

    def test_bit_4_in_a_graph_runs_the_index_projections_beside_qkv(self):
        attn, st, out = self._run(4)
        self.assertEqual(out, "o")
        self.assertEqual(st.log[:2], [("fork", "s1"), ("fork", "s2")])
        self.assertEqual(st.log[2:], [("join", "s1"), ("join", "s2")])
        self.assertEqual(
            attn.attn.call_args.kwargs, {"sdsa_index_q": "iq", "sdsa_index_k": "ik"}
        )

    def test_otherwise_sequential(self):
        for kwargs in (
            {"mask": 0},
            {"mask": 4, "capturing": False},
            {"mask": 4, "fb": _batch()},
        ):
            attn, st, _ = self._run(**kwargs)
            self.assertEqual(st.log, [], kwargs)
            attn.indexer.q_proj.assert_called_once()
            attn.indexer.k_proj.assert_called_once()


class TestVerifyRowsOnce(CustomTestCase):
    def _batch(self, positions, draft=3):
        return SimpleNamespace(
            positions=positions, spec_info=SimpleNamespace(draft_token_num=draft)
        )

    def test_rows_match_the_stock_construction(self):
        pos = torch.arange(10, 16)
        fb = self._batch(pos)
        rows = sb.SdsaAttnBackend._verify_rows(fb, 6)
        self.assertEqual(rows.requests.tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(rows.context_lens.tolist(), [11, 12, 13, 14, 15, 16])
        self.assertEqual(rows.context_lens.dtype, torch.int32)
        with patch(f"{_SDSA}._ATTNGLUE_HOIST", True), _capturing(False):
            once = sb.SdsaAttnBackend._verify_rows_once(fb, 6)
        self.assertTrue(torch.equal(once.requests, rows.requests))
        self.assertTrue(torch.equal(once.context_lens, rows.context_lens))

    def test_off_builds_every_call_and_caches_nothing(self):
        fb = self._batch(torch.arange(6))
        a = sb.SdsaAttnBackend._verify_rows_once(fb, 6)
        b = sb.SdsaAttnBackend._verify_rows_once(fb, 6)
        self.assertIsNot(a, b)
        self.assertFalse(hasattr(fb, "_ns_verify_rows"))

    def test_on_builds_once_per_forward_and_rebuilds_on_change(self):
        pos = torch.arange(6)
        fb = self._batch(pos)
        with patch(f"{_SDSA}._ATTNGLUE_HOIST", True), _capturing(False):
            a = sb.SdsaAttnBackend._verify_rows_once(fb, 6)
            self.assertIs(sb.SdsaAttnBackend._verify_rows_once(fb, 6), a)
            # in-place update of the positions (new forward, same buffer)
            pos.add_(1)
            c = sb.SdsaAttnBackend._verify_rows_once(fb, 6)
            self.assertIsNot(c, a)
            self.assertEqual(c.context_lens.tolist(), [2, 3, 4, 5, 6, 7])
            # another row count
            self.assertIsNot(sb.SdsaAttnBackend._verify_rows_once(fb, 3), c)
            # graph capture after an eager warmup must not reuse the warmup's rows
            d = sb.SdsaAttnBackend._verify_rows_once(fb, 3)
            with _capturing(True):
                self.assertIsNot(sb.SdsaAttnBackend._verify_rows_once(fb, 3), d)


class TestQkvCastDispatch(CustomTestCase):
    def _backend(self, dtype=torch.float8_e4m3fn):
        be = sb.SdsaAttnBackend.__new__(sb.SdsaAttnBackend)
        be.data_type = dtype
        return be

    def _call(self, be, q, k, v, layer=None, hoist=True):
        layer = layer or SimpleNamespace(k_scale=None, v_scale=None)
        fake = MagicMock(
            return_value=(
                torch.zeros(q.shape[0], q.shape[-1], dtype=torch.float8_e4m3fn),
                "ko",
                "vo",
            )
        )
        with (
            patch(f"{_SDSA}._ATTNGLUE_HOIST", hoist),
            patch("sglang.srt.layers.attention.ns_attn_glue.qkv_to_fp8", fake),
        ):
            out = be._qkv_fp8_once(q, k, v, layer)
        return out, fake

    def test_one_launch_when_the_stock_path_would_cast_three_times(self):
        q = torch.zeros(4, 8, dtype=torch.bfloat16)
        k = torch.zeros(4, 2, dtype=torch.bfloat16)
        (qo, ko, vo), fake = self._call(self._backend(), q, k, k.clone())
        fake.assert_called_once()
        self.assertEqual((ko, vo), ("ko", "vo"))
        self.assertEqual(qo.dtype, torch.float8_e4m3fn)
        self.assertEqual(qo.shape, q.shape)

    def test_stock_path_otherwise(self):
        q = torch.zeros(4, 8, dtype=torch.bfloat16)
        k = torch.zeros(4, 2, dtype=torch.bfloat16)
        cases = {
            "switch off": dict(hoist=False),
            "bf16 cache": dict(be=self._backend(torch.bfloat16)),
            "k scale": dict(layer=SimpleNamespace(k_scale=0.5, v_scale=None)),
            "v scale": dict(layer=SimpleNamespace(k_scale=None, v_scale=0.5)),
            "fp16 q": dict(q=q.half()),
            "strided k": dict(k=torch.zeros(4, 4, dtype=torch.bfloat16)[:, ::2]),
        }
        for name, over in cases.items():
            args = dict(
                be=self._backend(), q=q, k=k, v=k.clone(), layer=None, hoist=True
            )
            args.update(over)
            out, fake = self._call(
                args["be"],
                args["q"],
                args["k"],
                args["v"],
                args["layer"],
                args["hoist"],
            )
            fake.assert_not_called()
            self.assertIs(out[0], args["q"], name)


class TestCommitModeValidation(CustomTestCase):
    def _load(self, commit, verify="2", bundle="1"):
        spec = importlib.util.spec_from_file_location("_gv_fresh", gv.__file__)
        mod = importlib.util.module_from_spec(spec)
        env = {
            "SGLANG_NS_FUSE_GDP_VERIFY": "1",
            "SGLANG_NS_GDP_VERIFY_KERNEL": verify,
            "SGLANG_NS_DECODE_BUNDLE": bundle,
        }
        with (
            patch.dict(os.environ, env, clear=False),
            patch.object(cf, "COMMIT_MODE", commit),
        ):
            spec.loader.exec_module(mod)
        return mod

    def test_mode_2_needs_the_in_place_verify_kernel(self):
        with self.assertRaisesRegex(ValueError, "needs SGLANG_NS_GDP_VERIFY_KERNEL=2"):
            self._load(2, verify="1")
        self.assertEqual(self._load(2).COMMIT_MODE, 2)

    def test_mode_1_is_independent_of_the_verify_kernel(self):
        self.assertEqual(self._load(1, verify="0", bundle="0").COMMIT_MODE, 1)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be 0, 1 or 2"):
            self._load(3)


class TestCommitSelection(CustomTestCase):
    """scatter_mamba_states_after_mtp_verify: fused commit vs the stock tail (kernels mocked)."""

    def _caches(self, n_conv=1):
        return SimpleNamespace(
            temporal=torch.zeros(2, 4, 3),
            intermediate_ssm=torch.zeros(2, 4, 2, 3),
            conv=[torch.zeros(2, 4, 5, 3) for _ in range(n_conv)],
            intermediate_conv_window=[
                torch.zeros(2, 4, 2, 5, 3) for _ in range(n_conv)
            ],
        )

    def _run(self, mode, **kw):
        from sglang.kernels.ops.mamba import mamba_state_scatter_triton as ms

        idx = torch.tensor([0, 1], dtype=torch.int32)
        step = torch.tensor([1, 0], dtype=torch.int32)
        args = dict(skip_ssm=False, src_indices_raw=None)
        args.update(kw)
        m = "sglang.kernels.ops.mamba.mamba_state_scatter_triton"
        with (
            patch.object(cf, "COMMIT_MODE", mode),
            patch.object(cf, "commit_after_verify") as fused,
            patch(f"{m}.fused_mamba_state_scatter_with_mask") as ssm,
            patch(f"{m}.fused_conv_window_scatter_multi") as conv,
            patch(f"{m}._conv_multi_eligible", return_value=True),
        ):
            ms.scatter_mamba_states_after_mtp_verify(
                self._caches(), idx, step, None, None, **args
            )
        return fused, ssm, conv

    def test_off_keeps_the_stock_tail(self):
        fused, ssm, conv = self._run(0)
        fused.assert_not_called()
        ssm.assert_called_once()
        conv.assert_called_once()

    def test_mode_1_is_one_launch_without_in_place(self):
        fused, ssm, conv = self._run(1)
        fused.assert_called_once()
        self.assertFalse(fused.call_args.kwargs["inplace"])
        ssm.assert_not_called()
        conv.assert_not_called()

    def test_mode_2_is_in_place(self):
        fused, _, _ = self._run(2)
        self.assertTrue(fused.call_args.kwargs["inplace"])

    def test_skip_ssm_keeps_the_stock_tail(self):
        fused, _, conv = self._run(2, skip_ssm=True)
        fused.assert_not_called()
        conv.assert_called_once()


def _synthetic_kernel():
    """Minimal text with the shapes the patch asserts on: one anchor line, 128 snapshot stores
    in groups of four (offsets e, e+1, e', e'+1), 32 state reads and the kernel signature."""
    lines = [
        "long long snap_base = (long long)safe_slot * state_stride_p0 + head_rows_off;"
    ]
    for g in range(32):
        a, b = 100 + 10 * g, 105 + 10 * g
        offs = [f"{a}", f"{a} + 1", f"{b}", f"{b} + 1"]
        for j, off in enumerate(offs):
            lines.append(
                'asm volatile( "{ .reg .pred p_; setp.ne.b32 p_, %2, 0; @p_ st.global.f32 [%0], %1; }" :: '
                f'"l"( reinterpret_cast<uint64_t>(&state[snap_base + {off}])), '
                f'"f"(S2[{g * 4 + j}].x), "r"((unsigned int)(snap_valid != 0)) : "memory");'
            )
    lines += ["x = state + read_rows_base;"] * 32
    lines.append(
        "long long out_stride_p0, long long out_stride_p1, long long out_stride_p2) {"
    )
    return "\n".join(lines) + "\n"


class TestVerifyKernelPatch(CustomTestCase):
    def test_default_patch_does_not_touch_the_live_slot(self):
        t = ck.patch(_synthetic_kernel(), vec=True, src=True)
        self.assertNotIn("st_w", t)
        self.assertEqual(t.count("st.global.v4.f32"), 32)

    def test_inplace_patch_redirects_the_last_token_to_the_live_slot(self):
        base = ck.patch(_synthetic_kernel(), vec=True, src=True)
        t = ck.patch(_synthetic_kernel(), vec=True, src=True, inplace=True)
        self.assertEqual(t.count("float* st_w = state;"), 1)
        self.assertIn("t_1 == num_tokens - 1", t)
        self.assertEqual(t.count("&st_w["), 32)
        self.assertNotIn("&state[", t)
        # only the store target and the one anchor line differ from the default patch
        self.assertEqual(
            t.replace("&st_w[", "&state[").replace(
                " float* st_w = state; if (t_1 == num_tokens - 1) { st_w = state_src;"
                " snap_base = read_rows_base; snap_valid = 1; }",
                "",
            ),
            base,
        )

    def test_inplace_needs_the_vector_and_source_patches(self):
        with self.assertRaises(AssertionError):
            ck.patch(_synthetic_kernel(), vec=False, src=True, inplace=True)

    def test_variants_are_cached_apart(self):
        calls = []
        with (
            patch.object(ck, "_MODS", {}),
            patch.object(ck, "_src_path", return_value=__file__),
            patch.object(ck, "patch", side_effect=lambda *a: calls.append(a) or "x"),
            patch("builtins.open", MagicMock()),
            patch.object(ck.os, "makedirs"),
            patch.object(ck.os.path, "exists", return_value=True),
            patch.object(ck.fcntl, "flock"),
            patch.object(
                ck,
                "_drv",
                return_value=MagicMock(
                    **{
                        "cuModuleLoad.return_value": 0,
                        "cuModuleGetFunction.return_value": 0,
                        "cuFuncSetAttribute.return_value": 0,
                    }
                ),
            ),
        ):
            ck._load(True, True, False)
            ck._load(True, True, True)
            ck._load(True, True, True)
        self.assertEqual([c[-1] for c in calls], [False, True])


class TestNoswapMoeSelection(CustomTestCase):
    def _qi(self, noswap=True, per_token=True):
        wrapper = SimpleNamespace(**({"_noswap": "ns"} if noswap else {}))
        wrapper.name = "default"
        return SimpleNamespace(wrapper=wrapper, use_per_token_activation=per_token)

    def _select(self, qi, rows, enabled=True, min_m=6144):
        with (
            patch.object(cd, "_NOSWAP_EXT", enabled),
            patch.object(cd, "_NOSWAP_MIN_M", min_m),
            patch.object(cd, "_NOSWAP_TACTIC", ("tactic",)),
        ):
            return cd._select_wrapper(qi, rows)

    def test_default_wrapper_and_no_extra_arguments_when_off(self):
        qi = self._qi()
        for rows in (1, 6144, 16384):
            w, extra = self._select(qi, rows, enabled=False)
            self.assertIs(w, qi.wrapper)
            self.assertEqual(extra, {})

    def test_non_swap_wrapper_from_the_threshold_up(self):
        qi = self._qi()
        self.assertIs(self._select(qi, 6143)[0], qi.wrapper)
        self.assertEqual(self._select(qi, 6143)[1], {})
        self.assertEqual(self._select(qi, 6144), ("ns", {"tactic": ("tactic",)}))
        self.assertEqual(self._select(qi, 16384)[0], "ns")

    def test_default_wrapper_without_the_second_wrapper_or_per_token_quant(self):
        for qi in (self._qi(noswap=False), self._qi(per_token=False)):
            w, extra = self._select(qi, 16384)
            self.assertIs(w, qi.wrapper)
            self.assertEqual(extra, {})

    def test_fixed_tactic_does_not_depend_on_any_table(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_NS_MOE_NOSWAP_TACTIC", None)
            t = cd._noswap_tactic()
        self.assertEqual(
            t, (128, ((128, 256), (1, 1), False), ((128, 128), (1, 2), False))
        )

    def test_tactic_override_and_none(self):
        with patch.dict(os.environ, {"SGLANG_NS_MOE_NOSWAP_TACTIC": "none"}):
            self.assertIsNone(cd._noswap_tactic())
        with patch.dict(os.environ, {"SGLANG_NS_MOE_NOSWAP_TACTIC": "[1, [2, 3]]"}):
            self.assertEqual(cd._noswap_tactic(), (1, (2, 3)))


if __name__ == "__main__":
    unittest.main()
