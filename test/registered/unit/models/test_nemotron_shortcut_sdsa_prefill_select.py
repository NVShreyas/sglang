"""SDSA fused sparse-prefill select: tile layout (CPU) and kernels vs torch references (SM100)."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")

try:
    from sglang.srt.layers.attention import sdsa_prefill_select as sps
except ImportError:  # no triton
    sps = None


def _has_sdsa() -> bool:
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10):
        return False
    try:
        import flashinfer.sdsa  # noqa: F401
    except ImportError:
        return False
    return sps is not None


TOPK, INDEX_DIM, PAGE = 2048, 128, 64


@unittest.skipIf(sps is None, "needs triton")
class TestSelectPlan(CustomTestCase):
    """The host-side tile layout, on CPU."""

    def test_layout(self):
        extend, prefix = [300, 128, 5], [4000, 0, 7000]
        plan = sps.SdsaPrefillSelect(TOPK, "cpu").plan(extend, prefix)
        self.assertEqual(plan.rows, sum(extend))
        self.assertEqual(plan.tiles, 3 + 1 + 1)
        self.assertEqual(plan.padded, 5 * 128)
        self.assertFalse(plan.identity)
        self.assertEqual(plan.tile_requests.tolist(), [0, 0, 0, 1, 2])
        ends = plan.row_ends
        # Row j of request i sees prefix_i + j + 1 keys; padding rows see none.
        self.assertEqual(ends[0].item(), 4001)
        self.assertEqual(ends[299].item(), 4300)
        self.assertEqual(ends[300].item(), 0)
        self.assertEqual(ends[3 * 128].item(), 1)
        self.assertEqual(ends[4 * 128 + 4].item(), 7005)
        self.assertEqual(ends[4 * 128 + 5].item(), 0)
        # src / dst are inverse maps between real rows and padded rows.
        self.assertEqual(plan.dst.tolist()[:3], [0, 1, 2])
        self.assertEqual(plan.dst[300].item(), 3 * 128)
        self.assertEqual(plan.dst[-1].item(), 4 * 128 + 4)
        self.assertTrue(torch.equal(plan.src[plan.dst], torch.arange(plan.rows)))
        self.assertEqual(plan.max_context, 7005)
        self.assertEqual(plan.sample_capacity % 128, 0)

    def test_identity(self):
        plan = sps.SdsaPrefillSelect(TOPK, "cpu").plan([256], [5000])
        self.assertTrue(plan.identity)
        self.assertIsNone(plan.src)
        self.assertIsNone(plan.dst)


def _ref_mask_tail(scores, valid):
    out = scores.clone()
    cols = torch.arange(scores.shape[1], device=scores.device)
    return out.masked_fill_(cols[None, :] >= valid[:, None], float("-inf"))


def _ref_top_prep(top, rank):
    ar = torch.arange(top.shape[1], device=top.device)
    return torch.where(ar[None, :] < rank[:, None], top, top[:, :1]).int()


def _ref_keys_to_slots(keys, dst, row_requests, token_table):
    if dst is not None:
        keys = keys[dst]
        req = row_requests[dst]
    else:
        req = row_requests
    slots = token_table[req.long()[:, None], keys.clamp(min=0).long()]
    return torch.where(keys >= 0, slots, torch.full_like(slots, -1))


@unittest.skipUnless(_has_sdsa(), "needs SM100 and FlashInfer with sdsa")
class TestSelectGlueKernels(CustomTestCase):
    """The three Triton kernels are bit-identical to the torch expressions."""

    def test_mask_tail(self):
        torch.manual_seed(0)
        for cap, rows in ((7296, 300), (7295, 17), (128, 1)):
            scores = torch.randn(rows, cap, device="cuda")
            valid = torch.randint(0, cap + 1, (rows,), device="cuda", dtype=torch.int32)
            valid[0] = cap
            ref = _ref_mask_tail(scores, valid)
            sps.mask_tail(scores, valid)
            self.assertTrue(torch.equal(scores, ref))

    def test_top_prep(self):
        torch.manual_seed(0)
        for r in (64, 100, 1024, 2047):
            for dtype in (torch.int64, torch.int32):
                top = torch.randint(0, 5000, (33, r), device="cuda", dtype=dtype)
                rank = torch.randint(1, r + 1, (33,), device="cuda")
                self.assertTrue(
                    torch.equal(sps.top_prep(top, rank), _ref_top_prep(top, rank))
                )

    def test_keys_to_slots(self):
        torch.manual_seed(0)
        token_table = torch.randint(
            0, 1 << 20, (3, 5000), device="cuda", dtype=torch.int32
        )
        padded, rows = 384, 300
        keys = torch.randint(-1, 5000, (padded, TOPK), device="cuda", dtype=torch.int32)
        row_requests = torch.randint(0, 3, (padded,), device="cuda", dtype=torch.int32)
        dst = torch.randperm(padded, device="cuda")[:rows]
        for d, n in ((dst, rows), (None, padded)):
            out = sps.keys_to_slots(keys, d, row_requests, token_table, n)
            ref = _ref_keys_to_slots(keys, d, row_requests, token_table)
            self.assertTrue(torch.equal(out, ref))


@unittest.skipUnless(_has_sdsa(), "needs SM100 and FlashInfer with sdsa")
class TestSelectMatchesExactTopK(CustomTestCase):
    """The fused select picks a Top-K set with the same scores as an exact Top-K."""

    def test_scores_of_selected_keys(self):
        torch.manual_seed(0)
        extend, prefix = [200, 150], [4500, 3000]
        totals = [e + p for e, p in zip(extend, prefix)]
        pool_rows = [2, 0]
        pages = sum(-(-t // PAGE) for t in totals) + 1
        index_keys = torch.randn(
            pages, PAGE, INDEX_DIM, device="cuda", dtype=torch.bfloat16
        )
        # Request pages in shuffled order; slot = page * PAGE + offset.
        order = (torch.randperm(pages - 1) + 1).tolist()
        width = -(-max(totals) // PAGE) * PAGE
        req_to_token = torch.zeros(3, width, dtype=torch.int32, device="cuda")
        position_of = {}
        for row, t in zip(pool_rows, totals):
            own = torch.tensor([order.pop() for _ in range(-(-t // PAGE))])
            toks = (own[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)[:t]
            req_to_token[row, :t] = toks.to(torch.int32)
            position_of[row] = toks
        flat = index_keys.view(-1, INDEX_DIM)
        q = torch.randn(sum(extend), INDEX_DIM, device="cuda", dtype=torch.bfloat16)

        sel = sps.SdsaPrefillSelect(TOPK, "cuda")
        plan = sel.plan(extend, prefix)
        slots = sel.select(
            plan,
            q,
            index_keys,
            req_to_token,
            torch.tensor(pool_rows, device="cuda"),
        )
        self.assertEqual(slots.shape, (sum(extend), TOPK))

        row = 0
        for i, (n, p) in enumerate(zip(extend, prefix)):
            table = req_to_token[pool_rows[i]].long()
            for j in (0, n // 2, n - 1):
                ctx = p + j + 1
                scores = q[row + j].float() @ flat[table[:ctx]].float().T
                k = min(TOPK, ctx)
                ref = scores.topk(k).values.sort(descending=True).values
                got_slots = slots[row + j]
                got_slots = got_slots[got_slots >= 0].long()
                self.assertEqual(got_slots.numel(), k)
                got = (q[row + j].float() @ flat[got_slots].float().T).sort(
                    descending=True
                ).values
                # Same multiset of scores (ties at the cutoff may pick other keys).
                torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
                self.assertTrue(torch.isin(got_slots, table[:ctx]).all())
            row += n


if __name__ == "__main__":
    unittest.main()
