import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers import ns_coalesce
from sglang.srt.managers.ns_coalesce import hold_decision
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HOLD_S = 0.010
TOKENS = 8000


class TestHoldDecision(CustomTestCase):
    def test_no_hold_when_queue_exceeds_token_threshold(self):
        self.assertFalse(hold_decision(TOKENS, 0.0, 8, HOLD_S, TOKENS))
        self.assertFalse(hold_decision(TOKENS * 3, 0.0, 8, HOLD_S, TOKENS))

    def test_hold_only_up_to_time_limit(self):
        self.assertTrue(hold_decision(100, 0.0, 8, HOLD_S, TOKENS))
        self.assertTrue(hold_decision(100, HOLD_S - 1e-6, 8, HOLD_S, TOKENS))
        self.assertFalse(hold_decision(100, HOLD_S, 8, HOLD_S, TOKENS))
        self.assertFalse(hold_decision(100, 10 * HOLD_S, 8, HOLD_S, TOKENS))

    def test_bounded_wait(self):
        # Simulate one decode step per 1 ms: the request is released once its age reaches the hold time.
        age, steps = 0.0, 0
        while hold_decision(100, age, 8, HOLD_S, TOKENS):
            age += 0.001
            steps += 1
            self.assertLess(steps, 1000)
        self.assertLessEqual(age, HOLD_S + 0.001)

    def test_no_hold_when_disabled_or_idle(self):
        self.assertFalse(hold_decision(100, 0.0, 8, 0.0, TOKENS))
        self.assertFalse(hold_decision(100, 0.0, 0, HOLD_S, TOKENS))

    def test_same_decision_for_identical_inputs(self):
        # Every rank evaluates the same pure function; the scheduler additionally broadcasts rank 0's answer.
        for tokens in (0, 100, TOKENS, TOKENS + 1):
            for age in (0.0, HOLD_S / 2, HOLD_S, 2 * HOLD_S):
                results = {hold_decision(tokens, age, 4, HOLD_S, TOKENS) for _ in range(8)}
                self.assertEqual(len(results), 1)


class TestQueuedTokens(CustomTestCase):
    def test_every_request_is_matched_without_early_break(self):
        calls = []

        class Cache:
            def match_prefix(self, params):
                calls.append(params.key)
                return SimpleNamespace(device_prefix_len=0, host_hit_length=0)

        reqs = [
            SimpleNamespace(origin_input_ids=[0] * 5000, output_ids=[]) for _ in range(5)
        ]
        with patch.object(ns_coalesce, "_req_radix_key", lambda cache, r, ids: ids):
            total = ns_coalesce._queued_tokens(reqs, Cache())
            self.assertEqual(total, 25000)  # well above the threshold after two requests
            self.assertEqual(len(calls), 5)  # but every request was still matched
            ns_coalesce._queued_tokens(reqs, Cache())
            self.assertEqual(len(calls), 5)  # a request is matched only once

    def test_uncached_count_excludes_prefix_hits(self):
        class Cache:
            def match_prefix(self, params):
                return SimpleNamespace(device_prefix_len=900, host_hit_length=50)

        req = SimpleNamespace(origin_input_ids=[0] * 1000, output_ids=[])
        with patch.object(ns_coalesce, "_req_radix_key", lambda cache, r, ids: ids):
            self.assertEqual(ns_coalesce._queued_tokens([req], Cache()), 50)


if __name__ == "__main__":
    unittest.main()
