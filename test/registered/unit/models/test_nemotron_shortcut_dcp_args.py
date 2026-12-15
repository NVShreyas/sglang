"""--dcp-size on Nemotron Shortcut: startup checks and the generic DCP gate (CPU)."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt import runtime_context
from sglang.srt.arg_groups import nemotron_shortcut_hook as hook
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

OK = dict(
    dcp_size=4,
    attn_tp_size=4,
    attn_dp_size=1,
    disaggregation_mode="null",
    enable_hisparse=False,
    decode_select=True,
    sdsa=True,
    page_size=64,
    speculative_algorithm=None,
    speculative_num_steps=None,
)


def _check(**over):
    hook.validate_dcp_launch(**{**OK, **over})


class TestValidateDcpLaunch(CustomTestCase):
    def test_accepts_the_supported_launch(self):
        _check()
        _check(dcp_size=2, attn_tp_size=2)
        _check(speculative_algorithm="NEXTN", speculative_num_steps=1)
        _check(dcp_size=1, attn_tp_size=4, decode_select=False)  # off: no checks

    def test_rejections(self):
        for over, text in (
            (dict(attn_tp_size=8), "must equal the attention-TP size"),
            (dict(dcp_size=2), "must equal the attention-TP size"),
            (dict(dcp_size=3, attn_tp_size=3), "power of two"),
            (dict(dcp_size=8, attn_tp_size=8), "largest group"),
            (dict(page_size=128), "--page-size 64"),
            (
                dict(speculative_algorithm="NEXTN", speculative_num_steps=3),
                "--speculative-num-steps 1",
            ),
            (dict(attn_dp_size=2), "attention data parallelism"),
            (dict(disaggregation_mode="decode"), "PD disaggregation"),
            (dict(enable_hisparse=True), "hisparse"),
            (dict(decode_select=False), "DECODE_SELECT"),
            (dict(sdsa=False), "SDSA attention"),
        ):
            with self.subTest(over=over):
                with self.assertRaisesRegex(ValueError, text):
                    _check(**over)


class TestGenericDcpGate(CustomTestCase):
    """The generic DCP machinery stays off for a model that shards by itself."""

    cfg = SimpleNamespace(
        tp_size=4,
        attn_cp_size=1,
        attn_dp_size=1,
        ep_size=1,
        moe_dp_size=1,
        dcp_size=4,
    )

    def test_model_shards_itself(self):
        with mock.patch.object(hook, "shards_kv_over_dcp", return_value=True):
            widths = runtime_context.parallel_widths_of(self.cfg)
        self.assertFalse(widths["dcp_enabled"])
        self.assertEqual(widths["attn_dcp_size"], 1)

    def test_other_models_keep_generic_dcp(self):
        with mock.patch.object(hook, "shards_kv_over_dcp", return_value=False):
            widths = runtime_context.parallel_widths_of(self.cfg)
        self.assertTrue(widths["dcp_enabled"])
        self.assertEqual(widths["attn_dcp_size"], 4)


if __name__ == "__main__":
    unittest.main()
