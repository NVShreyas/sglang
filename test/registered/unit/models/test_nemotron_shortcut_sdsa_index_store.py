"""SDSA sharded index-key storage: ownership maps, store math and host mirror (CPU), kernels (SM100)."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")

try:
    from sglang.srt.layers.attention import sdsa_decode_select as sds
    from sglang.srt.mem_cache.pool_host.sdsa_sharded_index_host import (
        ShardedKeyRowsPoolHost,
    )
except ImportError:  # no triton
    sds = None

PAGE, WORLD = 64, 4


def _indexer(rank, width):
    sh = sds.ShardedIndexer.__new__(sds.ShardedIndexer)
    sh.rank, sh.ws, sh.device, sh.store = rank, WORLD, "cpu", True
    pages = width // PAGE
    sh.wsh = (int(-(-pages // WORLD) * 1.25) + 8) * PAGE
    return sh


@unittest.skipIf(sds is None, "needs triton")
class TestShardStoreTables(CustomTestCase):
    def test_owned_pages_partition_every_request(self):
        torch.manual_seed(0)
        lens = [2100, 5000, 640, 9000]
        r, width = 3, 9216
        n = len(lens)
        # KV slot pages of every request: distinct, shuffled page ids.
        ids = torch.randperm(n * width // PAGE + 1)[1:].view(n, -1).int()
        ctx = torch.tensor(
            [[ln - (r - 1 - j) for j in range(r)] for ln in lens], dtype=torch.int32
        ).reshape(-1)
        group_lens = ctx.view(n, r).amax(dim=1)
        prep = (ids, group_lens, None, None, ctx)
        got = [_indexer(rank, width).prep_shard_store(prep, r) for rank in range(WORLD)]
        for b, ln in enumerate(lens):
            npg = -(-int(group_lens[b]) // PAGE)
            owned = []
            for rank, (pt_loc, glen, rl, slotbase) in enumerate(got):
                k = int((ids[b, :npg] % WORLD == rank).sum())
                mine = ids[b, :npg][ids[b, :npg] % WORLD == rank]
                # compacted to the front, in request order, as local page ids and slot bases
                self.assertEqual(pt_loc[b, :k].tolist(), (mine // WORLD).tolist())
                self.assertEqual(slotbase[b, :k].tolist(), (mine * PAGE).tolist())
                self.assertTrue((pt_loc[b, k:] == 0).all())
                owned += mine.tolist()
            self.assertEqual(sorted(owned), sorted(ids[b, :npg].tolist()))
            # per-row local key counts add up to the row's context length
            for j in range(r):
                row = b * r + j
                self.assertEqual(
                    sum(int(g[2][row]) for g in got), int(ctx[row]), (b, j)
                )
            self.assertEqual(sum(int(g[1][b]) for g in got), int(group_lens[b]))


@unittest.skipIf(sds is None, "needs triton")
class TestShardedHostMirror(CustomTestCase):
    def test_a_rank_transfers_only_its_pages(self):
        host = ShardedKeyRowsPoolHost.__new__(ShardedKeyRowsPoolHost)
        host.shard, host.slot_page_size = (1, WORLD), PAGE
        pages = [5, 6, 9, 12, 13]  # owner = page % 4 -> ranks 1, 2, 1, 0, 1
        dev = (torch.tensor(pages)[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
        hst = torch.arange(len(pages) * PAGE)
        h, d = host._own(hst, dev)
        self.assertEqual(h.tolist(), hst.view(-1, PAGE)[[0, 2, 4]].reshape(-1).tolist())
        # local device pages 5 // 4, 9 // 4, 13 // 4
        want = (torch.tensor([1, 2, 3])[:, None] * PAGE + torch.arange(PAGE)).reshape(
            -1
        )
        self.assertEqual(d.tolist(), want.tolist())


def _has_sm100(num_gpus: int) -> bool:
    return (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= num_gpus
        and torch.cuda.get_device_capability()[0] == 10
        and sds is not None
    )


@unittest.skipUnless(_has_sm100(1), "needs an SM100 GPU")
class TestStoreKernels(CustomTestCase):
    def test_fused_prep_equals_torch_prep(self):
        torch.manual_seed(1)
        lens = [2100, 5000, 640, 9000]
        width, dev = 9216, "cuda"
        for r in (1, 2, 4):  # power-of-two rows take the fused kernel
            n = len(lens)
            ids = (torch.randperm(n * width // PAGE + 1)[1:].view(n, -1).int()).to(dev)
            ctx = torch.tensor(
                [[ln - (r - 1 - j) for j in range(r)] for ln in lens],
                dtype=torch.int32,
                device=dev,
            ).reshape(-1)
            group_lens = ctx.view(n, r).amax(dim=1)
            for rank in range(WORLD):
                sh = _indexer(rank, width)
                sh.device = dev
                prep = (ids, group_lens, None, None, ctx)
                fused = sh.prep_shard_store(prep, r)
                # the torch path, forced by a non-contiguous page table
                wide = torch.zeros(n, ids.shape[1] * 2, dtype=torch.int32, device=dev)
                wide[:, ::2] = ids
                ref = sh.prep_shard_store(
                    (wide[:, ::2], group_lens, None, None, ctx), r
                )
                for a, b in zip(fused, ref):
                    self.assertTrue(torch.equal(a, b), (r, rank))

    def test_store_kernel_matches_index_put(self):
        from sglang.srt.mem_cache import sdsa_kv_pool as pool_mod

        torch.manual_seed(2)
        slots, dim, rank = 40 * PAGE, 128, 2
        buf = torch.zeros(
            (slots // WORLD) + 2 * PAGE, dim, dtype=torch.bfloat16, device="cuda"
        )
        ref = buf.clone()
        trash = buf.shape[0] - PAGE
        loc = torch.randperm(slots, device="cuda")[:500].to(torch.int32)
        key = torch.randn(500, dim, dtype=torch.bfloat16, device="cuda")
        pool_mod._store_keys_kernel[(500,)](
            buf, key, loc, trash, RANK=rank, WORLD=WORLD, PAGE=PAGE, DIM=dim, BLOCK=128
        )
        slot = loc.long()
        pg = slot // PAGE
        dst = torch.where(
            pg % WORLD == rank, (pg // WORLD) * PAGE + slot % PAGE, trash + slot % PAGE
        )
        ref[dst] = key
        owned = (pg % WORLD == rank).nonzero().squeeze(1)
        self.assertTrue(torch.equal(buf[dst[owned]], ref[dst[owned]]))
        self.assertTrue(torch.equal(buf[:trash], ref[:trash]))


if __name__ == "__main__":
    unittest.main()
