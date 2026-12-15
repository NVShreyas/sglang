"""SDSA sharded K/V storage: ownership maps, token budget, host mirror, store world and the
split-softmax reference (CPU); combine and owner-filter kernels (1 GPU); the 4-rank exchange (4 GPUs)."""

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
    from sglang.srt.mem_cache import sdsa_kv_pool as kvp
    from sglang.srt.mem_cache.pool_host.sdsa_sharded_kv_host import (
        make_sharded_kv_host_cls,
    )
except ImportError:  # no triton
    sdsa_dcp = None

PAGE, WORLD = 64, 4
HQ, D = 8, 256


def _pool(rank, world, size):
    """A pool object with only the K/V shard state (no device buffers)."""
    pool = kvp.SdsaTokenToKVPool.__new__(kvp.SdsaTokenToKVPool)
    pool.kv_shard = (rank, world)
    pool.kv_trash_slot = kvp.sharded_kv_pool_size(size, world)
    return pool


@unittest.skipIf(sdsa_dcp is None, "needs triton")
class TestOwnershipMaps(CustomTestCase):
    SIZE = 64 * 1000

    def test_every_slot_has_one_owner_and_a_unique_local_slot(self):
        slots = torch.arange(self.SIZE + PAGE)
        seen = {}
        for rank in range(WORLD):
            local = _pool(rank, WORLD, self.SIZE).kv_local_loc(slots)
            trash = _pool(rank, WORLD, self.SIZE).kv_trash_slot
            owned = (slots // PAGE) % WORLD == rank
            # owned tokens land inside the rank's buffer, the others in its trash page
            self.assertTrue((local[owned] < trash).all())
            self.assertTrue(
                ((local[~owned] >= trash) & (local[~owned] < trash + PAGE)).all()
            )
            # one local slot per owned token, in page order
            self.assertEqual(len(set(local[owned].tolist())), int(owned.sum()))
            for s, loc in zip(slots[owned].tolist(), local[owned].tolist()):
                self.assertNotIn(s, seen)
                seen[s] = (rank, loc)
        self.assertEqual(len(seen), self.SIZE + PAGE)

    def test_same_page_rule_as_index_keys(self):
        # The sharded index keys store KV slot s at local page (s // 64) // world of rank
        # (s // 64) % world: the K/V shard must use the same rule so one owner filter serves both.
        slots = torch.randint(0, self.SIZE + PAGE, (4096,))
        for rank in range(WORLD):
            local = _pool(rank, WORLD, self.SIZE).kv_local_loc(slots)
            own = (slots // PAGE) % WORLD == rank
            key_local = ((slots // PAGE) // WORLD) * PAGE + slots % PAGE
            self.assertTrue(torch.equal(local[own], key_local[own]))

    def test_pool_size_covers_every_page_of_every_rank(self):
        for size in (64, 640, 64 * 1000, 64 * 1001, 1_000_000):
            for world in (2, 4):
                per_rank = kvp.sharded_kv_pool_size(size, world)
                pages = -(-(size + PAGE) // PAGE)
                self.assertEqual(per_rank % PAGE, 0)
                self.assertGreaterEqual(per_rank // PAGE * world, pages)
                self.assertLess((per_rank // PAGE - 1) * world, pages)


@unittest.skipIf(sdsa_dcp is None, "needs triton")
class TestTokenBudget(CustomTestCase):
    def test_rank_stores_one_world_th_of_the_target_kv(self):
        from sglang.srt.model_executor.pool_configurator import DefaultPoolConfigurator

        kvc = types.SimpleNamespace(
            model_config=types.SimpleNamespace(
                get_num_kv_heads=lambda tp, dcp: 1, head_dim=256, v_head_dim=256
            ),
            kv_cache_dtype=torch.float8_e4m3fn,
        )
        layers = 12
        full = 1 * (256 + 256) * layers * 1  # bytes per token, FP8
        parallel = types.SimpleNamespace(attn_tp_size=4)
        for world in (1, 2, 4):
            with (
                mock.patch.object(kvp, "kv_store_world", return_value=world),
                mock.patch(
                    "sglang.srt.model_executor.pool_configurator.get_parallel",
                    return_value=parallel,
                ),
            ):
                saved = DefaultPoolConfigurator._sharded_kv_savings(kvc, layers)
            self.assertEqual(full - saved, full // world)


class _Base:
    page_size = PAGE


@unittest.skipIf(sdsa_dcp is None, "needs triton")
class TestHostOwnerFilter(CustomTestCase):
    def test_owned_pages_map_to_local_device_slots(self):
        host_cls = make_sharded_kv_host_cls(_Base)
        pages = torch.tensor([5, 6, 7, 8, 9, 10])
        device = (pages[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
        host = torch.arange(device.numel()) + 1000
        got_host = []
        for rank in range(WORLD):
            obj = host_cls.__new__(host_cls)
            obj.shard = (rank, WORLD)
            h, d = obj._own(host, device)
            own = pages[pages % WORLD == rank]
            want_d = ((own // WORLD)[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
            self.assertTrue(torch.equal(d, want_d))
            # the host rows follow the device pages they pair with
            pair = host.view(-1, PAGE)[pages % WORLD == rank].reshape(-1)
            self.assertTrue(torch.equal(h, pair))
            got_host.append(h)
        # together the ranks move every host row exactly once
        self.assertEqual(sorted(torch.cat(got_host).tolist()), sorted(host.tolist()))


class TestStoreWorld(CustomTestCase):
    def _world(self, dcp_size):
        with (
            mock.patch.object(
                kvp,
                "get_parallel",
                return_value=types.SimpleNamespace(dcp_size=dcp_size),
            ),
            mock.patch(
                "sglang.srt.distributed.parallel_state.get_attn_tp_group",
                return_value=types.SimpleNamespace(world_size=WORLD),
            ),
        ):
            return kvp.kv_store_world()

    def test_sharded_over_the_attention_tp_group(self):
        self.assertEqual(self._world(WORLD), WORLD)

    def test_replicated_without_dcp(self):
        self.assertEqual(self._world(1), 1)


def _combine_reference(o, lse):
    """o: [G, n, HQ, D] partials, lse: [G, n, HQ] base-2 (-inf = no tokens); fp32 result."""
    o, lse = o.float(), lse.float()
    mx = lse.amax(dim=0)
    mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    w = torch.where(torch.isfinite(lse), torch.exp2(lse - mx), torch.zeros_like(lse))
    return (w[..., None] * o).sum(0) / w.sum(0).clamp(min=1e-30)[..., None]


class TestSplitSoftmaxReference(CustomTestCase):
    """The combine rule (documented in sdsa_dcp.py) reproduces softmax attention over the union of shards."""

    def test_combine_equals_attention_over_all_keys(self):
        torch.manual_seed(0)
        n_keys, shards, d = 300, 4, 16
        q = torch.randn(d, dtype=torch.float64)
        k = torch.randn(n_keys, d, dtype=torch.float64)
        v = torch.randn(n_keys, d, dtype=torch.float64)
        scale = d**-0.5
        logits = (k @ q) * scale
        want = torch.softmax(logits, 0) @ v
        owner = torch.randint(0, shards, (n_keys,))
        owner[owner == 3] = 0  # shard 3 owns nothing: lse = -inf
        partial_o, partial_lse = [], []
        for s in range(shards):
            m = owner == s
            if not m.any():
                partial_o.append(torch.zeros(d, dtype=torch.float64))
                partial_lse.append(torch.tensor(float("-inf"), dtype=torch.float64))
                continue
            lg = logits[m]
            partial_o.append(torch.softmax(lg, 0) @ v[m])
            partial_lse.append(
                torch.logsumexp(lg, 0)
                / torch.log(torch.tensor(2.0, dtype=torch.float64))
            )
        got = _combine_reference(
            torch.stack(partial_o)[:, None, None, :],
            torch.stack(partial_lse)[:, None, None],
        )
        self.assertTrue(torch.allclose(got.reshape(-1).double(), want, atol=1e-5))


def _have_cuda(n=1):
    return (
        sdsa_dcp is not None
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= n
    )


@unittest.skipUnless(_have_cuda(1), "needs a GPU and triton")
class TestKernelsOneGpu(CustomTestCase):
    def test_combine_eager_matches_reference(self):
        torch.manual_seed(0)
        G, n = 4, 37
        o = torch.randn(G, n, HQ, D, device="cuda").bfloat16()
        lse = torch.randn(G, n, HQ, device="cuda") * 3
        lse[1, :5] = float("-inf")  # a rank without tokens
        lse[:, 5] = float("-inf")  # a row no rank has tokens for
        out = torch.empty(n, HQ * D, dtype=torch.bfloat16, device="cuda")
        sdsa_dcp._combine_eager[(n,)](out, o, lse, n, G=G, num_warps=4)
        want = _combine_reference(o.cpu(), lse.cpu()).reshape(n, -1)
        self.assertTrue(torch.allclose(out.float().cpu(), want, atol=2e-2, rtol=2e-2))

    def test_owner_filter_matches_reference(self):
        torch.manual_seed(1)
        K, rows, G = 2048, 9, 4
        slots = torch.randint(0, 64 * 4000, (rows, K), dtype=torch.int32)
        slots[:, 1500:] = -1
        slots[3] = -1
        slots[4, :K] = (1 + 4 * torch.randint(0, 900, (K,))) * 64 + torch.randint(
            0, 64, (K,)
        )  # all owned by rank 1
        for rank in range(G):
            bt = torch.empty(rows, 2, K, dtype=torch.int32, device="cuda")
            nr = torch.empty(rows, dtype=torch.int32, device="cuda")
            nre = torch.empty(rows, dtype=torch.int32, device="cuda")
            sdsa_dcp._own_filter[(rows,)](
                slots.cuda(),
                bt,
                nr,
                nre,
                nr,
                RANK=rank,
                G=G,
                LG=2,
                QF_OFF=0,
                K=K,
                KB=K,
                WAIT=False,
                num_warps=8,
            )
            for r in range(rows):
                s = slots[r].long()
                own = (s >= 0) & (((s >> 6) & (G - 1)) == rank)
                want = (((s[own] >> 8) << 6) | (s[own] & 63)).int()
                n = int(own.sum())
                self.assertEqual(int(nr[r]), n)
                self.assertEqual(int(nre[r]), max(n, 1))
                self.assertTrue(torch.equal(bt[r, 0, :n].cpu(), want))
                self.assertTrue(torch.equal(bt[r, 1, :n].cpu(), want))
                self.assertTrue((bt[r, :, n:] == 0).all())


def _worker(rank, world, port):
    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = torch.device("cuda", rank)
    K, rows = 128, 6
    ex = sdsa_dcp.DcpExchange(dist.group.WORLD, rank, world, 1, K, dev, 8)
    ex.warm()

    def seeded(seed, *shape):
        g = torch.Generator().manual_seed(seed)
        return torch.randn(*shape, generator=g)

    # What every rank holds, known to all: the q of each sender, the winners, and each rank's
    # partial (o, lse) of all heads.
    qs = [
        seeded(10 + s, rows, HQ, D).to(dev).to(torch.float8_e4m3fn)
        for s in range(world)
    ]
    g = torch.Generator().manual_seed(5)
    slots = torch.randint(0, 64 * 500, (rows, K), generator=g, dtype=torch.int32)
    slots[:, 100:] = -1
    slots[2] = (1 + 4 * torch.randint(0, 100, (K,), generator=g)) * 64 + torch.randint(
        0, 64, (K,), generator=g
    )  # owned by rank 1 only: the other ranks report lse = -inf
    owned = [
        ((slots >= 0) & (((slots >> 6) & (world - 1)) == s)).sum(1)
        for s in range(world)
    ]
    part_o = [
        seeded(20 + s, rows, world * HQ, D).to(dev).bfloat16() for s in range(world)
    ]
    part_lse = [seeded(30 + s, rows, world * HQ).to(dev) * 2 for s in range(world)]
    seen = {}

    def call(q_all, bt, nre, o, lse):
        seen["q"] = q_all.clone()
        o.copy_(part_o[rank])
        lse.copy_(part_lse[rank])

    for _ in range(
        3
    ):  # the flags reset themselves: repeated calls give the same result
        ex.push_q(qs[rank], 0)
        out = ex.attend(rows, slots.to(dev), 0, call)
        torch.cuda.synchronize()
        want_q = torch.cat([q.float() for q in qs], dim=1)
        assert torch.equal(seen["q"].float(), want_q), "q exchange"
        heads = slice(rank * HQ, (rank + 1) * HQ)
        lse = torch.stack(
            [
                torch.where(
                    (owned[s] > 0).to(dev)[:, None],
                    part_lse[s][:, heads],
                    torch.full_like(part_lse[s][:, heads], float("-inf")),
                )
                for s in range(world)
            ]
        )
        o = torch.stack([part_o[s][:, heads] for s in range(world)])
        want = _combine_reference(o.cpu(), lse.cpu()).reshape(rows, -1)
        assert torch.allclose(out.float().cpu(), want, atol=2e-2, rtol=2e-2), "combine"
    dist.destroy_process_group()


@unittest.skipUnless(_have_cuda(WORLD), "needs 4 GPUs and triton")
class TestExchangeFourGpus(CustomTestCase):
    def test_q_exchange_owner_filter_and_combine(self):
        mp.spawn(_worker, args=(WORLD, 29581), nprocs=WORLD, join=True)


if __name__ == "__main__":
    unittest.main()
