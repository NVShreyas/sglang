import unittest

from sglang.srt.managers.data_parallel_controller import (
    DPBudget,
    LoadBalanceMethod,
    prefix_hash,
)


class TestPrefixHash(unittest.TestCase):
    def test_enum(self):
        self.assertEqual(
            LoadBalanceMethod.from_str("prefix_hash"), LoadBalanceMethod.PREFIX_HASH
        )

    def test_same_prefix_same_rank(self):
        a = list(range(300))
        b = a[:256] + [999] * 50  # same first 256 tokens, different tail
        self.assertEqual(prefix_hash(a, 256) % 4, prefix_hash(b, 256) % 4)

    def test_spread(self):
        ranks = {prefix_hash([i] * 8, 256) % 4 for i in range(64)}
        self.assertEqual(len(ranks), 4)

    def test_budget_dispatch_noop(self):
        self.assertIsNone(DPBudget(4).dispatch(LoadBalanceMethod.PREFIX_HASH))

    def test_sticky_table_balances_sessions(self):
        from types import SimpleNamespace

        from sglang.srt.managers.data_parallel_controller import DataParallelController

        c = SimpleNamespace(dp_budget=DPBudget(4))
        active = [0, 1, 2, 3]
        place = DataParallelController._sticky_target
        note = DataParallelController._sticky_note
        c._sticky_target = lambda h, a, t: place(c, h, a, t)
        c._sticky_note = lambda h, r: note(c, h, r)
        ranks = []
        for h in range(16):
            r = c._sticky_target(h, active, 900)
            c._sticky_note(h, r)
            ranks.append(r)
        self.assertEqual([ranks.count(i) for i in active], [4, 4, 4, 4])
        self.assertEqual(c._sticky_target(3, active, 900), ranks[3])


if __name__ == "__main__":
    unittest.main()
