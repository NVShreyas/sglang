"""MTP draft layer K/V sharded over the attention-TP ranks: ownership maps, token budget,
host mirror routing and option checks (CPU); the dense page filter and the page staging
(1 GPU); the dense exchange against attention over the whole pool (4 GPUs)."""

import math
import os
import types
import unittest
from unittest import mock

import torch
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")

try:
    from sglang.srt.layers.attention import sdsa_dcp
    from sglang.srt.mem_cache import sdsa_sharded_draft_kv_pool as draft_pool
    from sglang.srt.mem_cache.pool_host.sdsa_sharded_kv_host import (
        make_sharded_kv_host_cls,
    )
except ImportError:  # no triton
    sdsa_dcp = None

PAGE, WORLD = 64, 4
HQ, D = 8, 256


def _pool(rank, world, size):
    """A pool object with only the K/V shard state (no device buffers)."""
    pool = draft_pool.SdsaShardedDraftKVPool.__new__(draft_pool.SdsaShardedDraftKVPool)
    pool.kv_shard = (rank, world)
    pool.kv_trash_slot = draft_pool.sharded_kv_pool_size(size, world)
    return pool


@unittest.skipIf(sdsa_dcp is None, "needs triton")
class TestOwnershipMaps(CustomTestCase):
    SIZE = 64 * 1000

    def test_every_slot_has_one_owner_and_a_unique_local_slot(self):
        slots = torch.arange(self.SIZE + PAGE)
        seen = set()
        for rank in range(WORLD):
            pool = _pool(rank, WORLD, self.SIZE)
            local = pool.kv_local_loc(slots)
            owned = (slots // PAGE) % WORLD == rank
            self.assertTrue((local[owned] < pool.kv_trash_slot).all())
            self.assertTrue(
                (
                    (local[~owned] >= pool.kv_trash_slot)
                    & (local[~owned] < pool.kv_trash_slot + PAGE)
                ).all()
            )
            self.assertEqual(len(set(local[owned].tolist())), int(owned.sum()))
            for slot in slots[owned].tolist():
                self.assertNotIn(slot, seen)
                seen.add(slot)
        self.assertEqual(len(seen), self.SIZE + PAGE)

    def test_same_rule_as_the_target_layers(self):
        from sglang.srt.mem_cache import sdsa_kv_pool as kvp

        slots = torch.arange(PAGE * 300)
        for rank in range(WORLD):
            target = kvp.SdsaTokenToKVPool.__new__(kvp.SdsaTokenToKVPool)
            target.kv_shard = (rank, WORLD)
            target.kv_trash_slot = kvp.sharded_kv_pool_size(PAGE * 300, WORLD)
            self.assertTrue(
                torch.equal(
                    target.kv_local_loc(slots),
                    _pool(rank, WORLD, PAGE * 300).kv_local_loc(slots),
                )
            )

    def test_cpu_copy_and_slot_moves_are_refused(self):
        pool = _pool(0, WORLD, PAGE * 10)
        with self.assertRaises(NotImplementedError):
            pool.get_cpu_copy(torch.zeros(1))
        with self.assertRaises(NotImplementedError):
            pool.load_cpu_copy(None, torch.zeros(1))
        with self.assertRaises(NotImplementedError):
            pool.move_kv_cache(torch.zeros(1), torch.zeros(1))


@unittest.skipIf(sdsa_dcp is None, "needs triton")
class TestTokenBudget(CustomTestCase):
    def test_draft_is_priced_as_one_layer_of_kv_over_the_world(self):
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        kvc = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                get_num_kv_heads=lambda tp, dcp: 1, head_dim=256, v_head_dim=256
            ),
            kv_cache_dtype=torch.float8_e4m3fn,
        )
        parallel = types.SimpleNamespace(attn_tp_size=4)
        charged = 12345  # what the replicated pricing charged, index keys included
        for world in (1, 2, 4):
            with (
                mock.patch.object(
                    draft_pool,
                    "draft_kv_store_world",
                    return_value=world,
                ),
                mock.patch(
                    "sglang.srt.model_executor.pool_configurator.get_parallel",
                    return_value=parallel,
                ),
            ):
                got = DefaultPoolConfigurator._sharded_draft_kv_cell(kvc, charged)
            self.assertEqual(got, charged if world == 1 else (256 + 256) // world)


class _Base:
    page_size = PAGE
    target_layer_num = 2
    layer_num = 3

    def load_to_device_per_layer(
        self, device_pool, host, device, layer_id, io_backend, *, is_draft=False
    ):
        self.loads.append((layer_id, host.clone(), device.clone()))


@unittest.skipIf(sdsa_dcp is None, "needs triton")
class TestHostRouting(CustomTestCase):
    def _host(self, rank, draft_sharded):
        host_cls = make_sharded_kv_host_cls(_Base)
        obj = host_cls.__new__(host_cls)
        obj.loads = []
        obj.shard = (rank, WORLD)
        obj.draft_sharded = draft_sharded
        obj.backups = []
        obj._backup_layers = lambda lo, hi, h, d: obj.backups.append(
            (lo, hi, h.clone(), d.clone())
        )
        return obj

    def setUp(self):
        self.pages = torch.tensor([5, 6, 7, 8, 9, 10])
        self.device = (self.pages[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
        self.host = torch.arange(self.device.numel()) + 1000

    def test_replicated_draft_is_moved_whole(self):
        obj = self._host(1, False)
        obj.backup_from_device_all_layer(None, self.host, self.device, "kernel")
        self.assertEqual([(lo, hi) for lo, hi, _, _ in obj.backups], [(0, 2), (2, 3)])
        self.assertTrue(torch.equal(obj.backups[1][2], self.host))
        self.assertTrue(torch.equal(obj.backups[1][3], self.device))
        obj.load_to_device_per_layer(None, self.host, self.device, 2, "kernel")
        self.assertTrue(torch.equal(obj.loads[0][2], self.device))

    def test_sharded_draft_follows_the_target_rule(self):
        for rank in range(WORLD):
            obj = self._host(rank, True)
            obj.backup_from_device_all_layer(None, self.host, self.device, "kernel")
            self.assertEqual([(lo, hi) for lo, hi, _, _ in obj.backups], [(0, 3)])
            own = self.pages[self.pages % WORLD == rank]
            want = ((own // WORLD)[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
            self.assertTrue(torch.equal(obj.backups[0][3], want))
            obj.load_to_device_per_layer(
                None, self.host, self.device, 2, "kernel", is_draft=True
            )
            if own.numel():
                self.assertTrue(torch.equal(obj.loads[0][2], want))
            else:
                self.assertEqual(obj.loads, [])


class TestDraftStoreWorld(CustomTestCase):
    def test_follows_the_target(self):
        for world in (1, WORLD):
            with mock.patch.object(draft_pool, "kv_store_world", return_value=world):
                self.assertEqual(draft_pool.draft_kv_store_world(), world)


def _have_cuda(n=1):
    return (
        sdsa_dcp is not None
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= n
    )


def _filter_reference(pt, sl, ql, rank, world):
    lg = world.bit_length() - 1
    rows = pt.shape[0] * ql
    bt = torch.zeros(rows, pt.shape[1], dtype=torch.int32)
    nr = torch.zeros(rows, dtype=torch.int32)
    for row in range(rows):
        b, i = divmod(row, ql)
        length = max(int(sl[b]) - (ql - 1 - i), 0)
        npg = -(-length // PAGE)
        pages = pt[b, :npg]
        own = pages % world == rank
        mine = (pages[own] >> lg).int()
        bt[row, : mine.numel()] = mine
        nr[row] = sum(min(length - j * PAGE, PAGE) for j in range(npg) if bool(own[j]))
    return bt, nr


@unittest.skipUnless(_have_cuda(1), "needs a GPU and triton")
class TestKernelsOneGpu(CustomTestCase):
    def test_dense_filter_matches_reference(self):
        torch.manual_seed(0)
        width, bs = 40, 7
        for world in (2, 4):
            for ql in (1, 2, 4):
                # key counts include the ql new tokens; one request fits in one page
                lens = [ql, 5 + ql, 64, 65, 700, 1500, 2000]
                pt = torch.stack([torch.randperm(500)[:width] for _ in range(bs)]).int()
                sl = torch.tensor(lens, dtype=torch.int32)
                for rank in range(world):
                    bt = torch.zeros(bs * ql, width, dtype=torch.int32, device="cuda")
                    nr = torch.zeros(bs * ql, dtype=torch.int32, device="cuda")
                    nre = torch.zeros_like(nr)
                    sdsa_dcp._draft_filter[(bs * ql,)](
                        pt.cuda(),
                        pt.stride(0),
                        sl.cuda(),
                        bt,
                        width,
                        nr,
                        nre,
                        nr,
                        ql,
                        RANK=rank,
                        G=world,
                        LG=world.bit_length() - 1,
                        QF_OFF=0,
                        PB=1024,
                        WAIT=False,
                        num_warps=8,
                    )
                    want_bt, want_nr = _filter_reference(pt, sl, ql, rank, world)
                    self.assertTrue(torch.equal(nr.cpu(), want_nr))
                    self.assertTrue(torch.equal(nre.cpu(), want_nr.clamp(min=1)))
                    for row in range(bs * ql):
                        n = -(-int(want_nr[row]) // PAGE)
                        self.assertTrue(
                            torch.equal(bt[row, :n].cpu(), want_bt[row, :n]),
                            (world, ql, rank, row),
                        )
                        if want_nr[row] == 0:
                            self.assertEqual(int(bt[row, 0]), 0)  # filler page

    def test_stage_pages_copies_whole_pages(self):
        # One rank owns every page (world 1): staging is a gather of whole K and V pages.
        pages, heads = 9, 1
        fused = torch.randint(
            0, 255, (2, pages * PAGE, heads, D), dtype=torch.uint8, device="cuda"
        )
        peers = torch.tensor([fused.data_ptr()], dtype=torch.int64, device="cuda")
        src = torch.tensor([7, 2, 2, 5], dtype=torch.int32, device="cuda")
        out_k = torch.empty(4 * PAGE, heads, D, dtype=torch.uint8, device="cuda")
        out_v = torch.empty_like(out_k)
        sdsa_dcp._stage_pages[(4,)](
            src,
            peers,
            out_k.view(torch.int32),
            out_v.view(torch.int32),
            int(fused[1].data_ptr() - fused[0].data_ptr()),
            LG=0,
            G=1,
            PAGE_I32=PAGE * heads * D // 4,
            num_warps=8,
        )
        kp, vp = (
            fused[0].view(pages, PAGE, heads, D),
            fused[1].view(pages, PAGE, heads, D),
        )
        for i, page in enumerate(src.tolist()):
            self.assertTrue(torch.equal(out_k.view(4, PAGE, heads, D)[i], kp[page]))
            self.assertTrue(torch.equal(out_v.view(4, PAGE, heads, D)[i], vp[page]))


def _attention(q, k, v, scale):
    """q [H, D], k/v [n, D] fp32: (o [H, D], lse base 2 [H])."""
    s = (q @ k.T) * scale
    return torch.softmax(s, -1) @ v, torch.logsumexp(s, -1) / math.log(2.0)


def _worker(rank, world, port):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = torch.device("cuda", rank)
    width, bs, ql, num_pages = 16, 5, 2, 300
    rows = bs * ql
    ex = sdsa_dcp.DcpExchange(dist.group.WORLD, rank, world, 1, 4, dev, 16)
    ex.warm_dense()
    ex.ensure_dense(width)  # the scratch only grows
    scale = 1.0 / 16.0

    def seeded(seed, *shape):
        return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))

    # The whole pool every rank knows; each rank keeps only the pages it owns.
    k_full = seeded(1, num_pages, PAGE, D).bfloat16().float()
    v_full = seeded(2, num_pages, PAGE, D).bfloat16().float()
    own = torch.arange(rank, num_pages, world)
    k_local, v_local = k_full[own].to(dev), v_full[own].to(dev)

    def call(q_all, bt, nre, o, lse):
        for r in range(q_all.shape[0]):
            n = int(nre[r])
            pages = bt[r, : -(-n // PAGE)].long()
            k = k_local[pages].reshape(-1, D)[:n]
            v = v_local[pages].reshape(-1, D)[:n]
            o_r, lse_r = _attention(q_all[r].float(), k, v, scale)
            o[r] = o_r.bfloat16()
            lse[r] = lse_r

    for step in range(3):  # the flags reset themselves: repeated calls agree
        g = torch.Generator().manual_seed(100 + step)
        # key counts include the ql new tokens; rank-less requests (one page) included
        lens = torch.tensor([2, 63 + ql, 64, 65 + ql, 700 + step], dtype=torch.int32)
        pt = torch.stack(
            [torch.randperm(num_pages, generator=g)[:width] for _ in range(bs)]
        ).int()
        qs = [
            seeded(10 * step + s, rows, HQ, D).to(torch.float8_e4m3fn)
            for s in range(world)
        ]
        ex.push_q(qs[rank].to(dev), 0)
        out = ex.attend_dense(rows, pt.to(dev), lens.to(dev), ql, call)
        torch.cuda.synchronize()
        for r in range(rows):
            b, i = divmod(r, ql)
            n = int(lens[b]) - (ql - 1 - i)
            pages = pt[b, : -(-n // PAGE)].long()
            k = k_full[pages].reshape(-1, D)[:n]
            v = v_full[pages].reshape(-1, D)[:n]
            q = torch.cat([qs[s][r].float() for s in range(world)])  # all heads
            want, _ = _attention(q, k, v, scale)
            want = want[rank * HQ : (rank + 1) * HQ].reshape(-1)
            got = out[r].float().cpu()
            assert torch.allclose(got, want, atol=3e-2, rtol=3e-2), (step, r)
    dist.destroy_process_group()


@unittest.skipUnless(_have_cuda(WORLD), "needs 4 GPUs and triton")
class TestDenseExchangeFourGpus(CustomTestCase):
    def test_sharded_rows_equal_attention_over_the_whole_pool(self):
        mp.spawn(_worker, args=(WORLD, 29583), nprocs=WORLD, join=True)


if __name__ == "__main__":
    unittest.main()
