"""SDSA sharded decode select: shard tables (CPU) and 4-GPU equality with the unsharded select (SM100)."""

import os
import unittest

import torch
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")

try:
    from sglang.srt.layers.attention import sdsa_decode_select as sds
except ImportError:  # no triton
    sds = None


def _has_sdsa(num_gpus: int) -> bool:
    if not (
        torch.cuda.is_available()
        and torch.cuda.device_count() >= num_gpus
        and torch.cuda.get_device_capability()[0] == 10
    ):
        return False
    try:
        import flashinfer.sdsa  # noqa: F401
        from flashinfer.topk import get_num_cached_for_topk  # noqa: F401
    except ImportError:
        return False
    return sds is not None


TOPK, INDEX_DIM, PAGE, WORLD = 2048, 128, 64, 4


def _shard_tables(world, width, lens, r):
    """prep_shard of every rank, on CPU, for requests of the given lengths."""
    n = len(lens)
    page_table = torch.arange(n * (width // PAGE), dtype=torch.int32).view(n, -1)
    ctx = torch.tensor(
        [[ln - (r - 1 - j) for j in range(r)] for ln in lens], dtype=torch.int32
    ).reshape(-1)
    group_lens = ctx.view(n, r).amax(dim=1)
    prep = (page_table, group_lens, None, None, ctx)
    out = []
    for rank in range(world):
        sh = sds.ShardedIndexer.__new__(sds.ShardedIndexer)
        sh.rank, sh.ws, sh.device = rank, world, "cpu"
        sh.wsh = ((width // PAGE + world - 1) // world) * PAGE
        out.append(sh.prep_shard(prep, r))
    return prep, out


@unittest.skipIf(sds is None, "needs triton")
class TestShardTables(CustomTestCase):
    """Every key of a request is owned by exactly one rank (CPU)."""

    def test_partition(self):
        lens = [2100, 5000, 640, 20000]
        width = 20480
        r = 2
        prep, shards = _shard_tables(WORLD, width, lens, r)
        page_table, group_lens, _, _, ctx = prep
        for i, ln in enumerate(lens):
            seen = []
            for rank, (pt, glen, rl, start) in enumerate(shards):
                self.assertEqual(start[i * r].item() % PAGE, 0)
                # the rank's local lengths never exceed its shard width
                self.assertLessEqual(glen[i].item(), pt.shape[1] * PAGE)
                # local length + start offset = number of the row's keys it covers
                for j in range(r):
                    row = i * r + j
                    lo = start[row].item()
                    seen.append((lo, lo + rl[row].item(), j, rank))
            for j in range(r):
                spans = sorted((a, b) for a, b, jj, _ in seen if jj == j and b > a)
                # contiguous spans starting at 0 and ending at the row's context length
                self.assertEqual(spans[0][0], 0)
                for (a0, b0), (a1, b1) in zip(spans, spans[1:]):
                    self.assertEqual(b0, a1)
                self.assertEqual(spans[-1][1], int(ctx[i * r + j]))

    def test_page_slices_follow_page_table(self):
        _, shards = _shard_tables(WORLD, 8192, [8192], 1)
        pages = 8192 // PAGE
        pq = -(-pages // WORLD)
        for rank, (pt, glen, rl, start) in enumerate(shards):
            self.assertEqual(start[0].item(), rank * pq * PAGE)
            self.assertEqual(pt[0, 0].item(), rank * pq)  # page_table[0, j] == j


def _worker(rank, world, port):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.manual_seed(0)  # identical inputs on every rank (keys are replicated)
    lens = [3000, 9000, 2100, 20000]
    width = 20480
    num_pages = sum(-(-n // PAGE) for n in lens) + 1
    pages = (torch.randperm(num_pages - 1) + 1).tolist()
    r2t = torch.zeros(len(lens), width, dtype=torch.int32)
    for row, n in enumerate(lens):
        own = torch.tensor([pages.pop() for _ in range(-(-n // PAGE))])
        toks = (own[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)[:n]
        r2t[row, :n] = toks.to(torch.int32)
    r2t = r2t.cuda()
    keys = torch.randn(num_pages * PAGE, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
    keys = keys.view(-1, PAGE, INDEX_DIM)
    dev = torch.device("cuda", rank)
    sel = sds.SdsaDecodeSelect(r2t, width, TOPK, dev)
    sh = sds.ShardedIndexer(sel, dist.group.WORLD, rank, world, 1, dev)
    batch = len(lens)
    for r in (1, 3):
        ctx = (
            torch.tensor(lens, device="cuda", dtype=torch.int32)[:, None]
            + torch.arange(r, device="cuda", dtype=torch.int32)[None, :]
            - (r - 1)
        ).reshape(-1)
        q = torch.randn(batch * r, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        dist.broadcast(q, 0)
        prep = sel.prep(torch.arange(batch, device="cuda"), ctx, r)
        ref = sel.select(q, keys, prep, r)
        got = sh.select(q, keys, prep, sh.prep_shard(prep, r), r, 0)
        for i in range(batch * r):
            a = {s for s in ref[i].tolist() if s >= 0}
            b = {s for s in got[i].tolist() if s >= 0}
            assert len(a) == len(b), (r, i, len(a), len(b))
            assert len(a & b) >= len(a) - 4, (r, i, len(a & b))  # ties at the cutoff
    dist.destroy_process_group()


@unittest.skipUnless(
    _has_sdsa(WORLD), "needs 4 SM100 GPUs and FlashInfer SDSA + cluster Top-K"
)
class TestShardedSelectGpu(CustomTestCase):
    def test_matches_unsharded(self):
        mp.spawn(_worker, args=(WORLD, 29571), nprocs=WORLD, join=True)


if __name__ == "__main__":
    unittest.main()
