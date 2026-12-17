import unittest

from sglang.srt.managers.prefill_delayer import (
    CoalesceParams,
    CoalesceState,
    GangStats,
    decide_coalesce,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

G = CoalesceParams(
    dp_size=4, chunk=8192, interval=0, stall_ticks=10, ttft_ticks=200, max_hold_ms=500
)


def tick(state, params=G, prefillable=(1, 0, 0, 0), pending=(2000, 0, 0, 0), hold_ms=(0,) * 4):
    return decide_coalesce(
        state, params, armed=False, prefillable=prefillable, running=(50,) * 4,
        pending=pending, queue=(1, 0, 0, 0), partial=(0,) * 4, kv_high=(0,) * 4,
        hold_ms=hold_ms,
    )


class TestGang(CustomTestCase):
    def test_one_rank_with_work_holds(self):
        _, allow, reason = tick(CoalesceState())
        self.assertEqual((allow, reason), (False, "align"))

    def test_hold_ms_cap_fires(self):
        _, allow, reason = tick(CoalesceState(), hold_ms=(0, 120, 499, 0))
        self.assertFalse(allow)
        _, allow, reason = tick(CoalesceState(), hold_ms=(0, 0, 500, 0))
        self.assertEqual((allow, reason), (True, "hold_ms"))

    def test_all_ranks_ready_waits_for_stall_not_ms(self):
        s, allow, _ = tick(CoalesceState(), prefillable=(1,) * 4, pending=(2000,) * 4)
        self.assertFalse(allow)

    def test_min_ranks_opens_align_gate(self):
        p = CoalesceParams(dp_size=4, chunk=8192, interval=0, min_ranks=2)
        s = CoalesceState()
        s, allow, _ = tick(s, p, prefillable=(1, 1, 0, 0), pending=(2000, 2000, 0, 0))
        self.assertFalse(allow)  # aligned enough, still filling
        for _ in range(p.stall_ticks):
            s, allow, reason = tick(s, p, prefillable=(1, 1, 0, 0), pending=(2000, 2000, 0, 0))
        self.assertEqual((allow, reason), (True, "stall"))

    def test_off_by_default(self):
        p = CoalesceParams(dp_size=4, chunk=8192, interval=0)
        _, allow, _ = tick(CoalesceState(), p, hold_ms=(10**6,) * 4)
        self.assertFalse(allow)

    def test_ranks_agree(self):
        # decision depends only on gathered values: same inputs -> same output
        a = tick(CoalesceState(), hold_ms=(0, 600, 0, 0))
        b = tick(CoalesceState(), hold_ms=(0, 600, 0, 0))
        self.assertEqual(a, b)

    def test_stats_lk_share(self):
        st = GangStats(period_s=1e9)
        t = st.last_t
        for i in range(10):
            st.observe(t + 0.03 * (i + 1), armed=i % 2 == 0, allow=True, reason="fill",
                       num_prefillable=4, hold_ms=100)
        self.assertAlmostEqual(st.ext_wall / st.wall, 0.5)
        self.assertEqual(st.releases, 10)


if __name__ == "__main__":
    unittest.main()
