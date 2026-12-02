import unittest
from types import SimpleNamespace

from sglang.srt.managers import ns_keepfresh
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def reqs(n):
    return [SimpleNamespace(rid=i) for i in range(n)]


class TestNsKeepfresh(CustomTestCase):
    def test_first_sight_is_stamped_not_touched(self):
        rs = reqs(3)
        self.assertEqual(ns_keepfresh.due_reqs(rs, 100, steps=10, burst=6), [])
        self.assertTrue(all(r._kf_ct == 100 for r in rs))

    def test_due_after_steps_oldest_first_and_capped(self):
        rs = reqs(4)
        for r, ct in zip(rs, [50, 10, 30, 95]):
            r._kf_ct = ct
        due = ns_keepfresh.due_reqs(rs, 100, steps=40, burst=2)
        self.assertEqual([r.rid for r in due], [1, 2])

    def test_step_touches_and_restamps(self):
        rs = reqs(2)
        rs[0]._kf_ct = 0
        rs[1]._kf_ct = 90
        touched = []
        n = ns_keepfresh.step(rs, 64, touched.append, scan=16, steps=32, burst=6)
        self.assertEqual((n, [r.rid for r in touched]), (1, [0]))
        self.assertEqual(rs[0]._kf_ct, 64)
        # Not due again right away.
        self.assertEqual(ns_keepfresh.step(rs, 80, touched.append, scan=16, steps=32), 0)

    def test_step_skips_off_scan_steps(self):
        rs = reqs(1)
        rs[0]._kf_ct = 0
        touched = []
        self.assertEqual(ns_keepfresh.step(rs, 65, touched.append, scan=16, steps=1), 0)
        self.assertEqual(touched, [])

    def test_touch_prompt_path_uses_touch_prefix(self):
        from unittest import mock

        cache = mock.Mock()
        req = SimpleNamespace(origin_input_ids=[1, 2, 3])
        with mock.patch(
            "sglang.srt.mem_cache.common._req_radix_key", return_value="KEY"
        ) as key_fn:
            ns_keepfresh.touch_prompt_path(req, cache)
        key_fn.assert_called_once_with(cache, req, [1, 2, 3])
        cache.touch_prefix.assert_called_once_with("KEY")


if __name__ == "__main__":
    unittest.main()
