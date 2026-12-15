"""Multi-rank GPU test of the sharded MTP draft layer at draft length >= 2: after the extend rows
(query length DL + 1) the draft runs DL - 1 sequential decode steps (query length 1), each writing its
K/V first. It runs the ops of the draft layer on the real exchange (DcpExchange: q push, dense page
filter, dense trtllm-gen decode on the owned pages, o/lse push and combine) and the pool's own
``kv_local_loc`` store rule.

T1 sharded vs replicated (full pool, one kernel call, the unsharded draft path) and vs fp32 torch for
   draft lengths 2, 3 and 7; the K/V bytes of every owned page equal the full pool's
T2 CUDA graph capture of the whole sequence vs eager
T3 arena stress: many graph replays, mixed batch sizes and lengths (some ranks own no page of a
   request), random rank skew (ITERS replays, default 60)
T4 host round trip of the draft pages by the owner rule of the host pool, then attention again
T5 the draft pool's slot-move and CPU-copy entry points refuse

Needs 2 or 4 GPUs (one rank per GPU) and FlashInfer's trtllm-gen decode.
"""

import os
import random
import types
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="extra-b", runner_config="4-gpu-b200")

PAGE, D, HQ = 64, 256, 8
SCALE = 1.0 / 16.0


def _worker(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    from sglang.srt.layers.attention.sdsa_dcp import DcpExchange
    from sglang.srt.mem_cache.pool_host.sdsa_sharded_kv_host import (
        make_sharded_kv_host_cls,
    )
    from sglang.srt.mem_cache.sdsa_sharded_draft_kv_pool import SdsaShardedDraftKVPool
    import flashinfer

    G = world
    ex = DcpExchange(dist.group.WORLD, rank, G, 1, 4, dev, 256)
    NP = 1320  # global pages (>= 33 requests x W pages: requests never share a page, as in the engine)
    LPG = -(-NP // G)  # local pages (+ the trash page)
    trash_slot = LPG * PAGE
    g = torch.Generator(device="cpu").manual_seed(
        1234
    )  # identical on every rank: the "model" K/V

    def rnd(*shape, gen=g):
        return (torch.randn(*shape, generator=gen) * 2).to(torch.float8_e4m3fn).to(dev)

    kfull, vfull = (
        rnd(NP, 1, PAGE, D),
        rnd(NP, 1, PAGE, D),
    )  # replicated draft pool (HND pages)
    ws = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
    cnt = torch.zeros(1 << 22, dtype=torch.uint8, device=dev)
    pool_stub = types.SimpleNamespace(kv_shard=(rank, G), kv_trash_slot=trash_slot)

    def local_loc(loc):
        return SdsaShardedDraftKVPool.kv_local_loc(pool_stub, loc)

    W = 40  # page table width (pages)
    ex.ensure_dense(W)

    def fresh_local():
        kl = torch.zeros(LPG + 1, 1, PAGE, D, dtype=torch.float8_e4m3fn, device=dev)
        vl = torch.zeros_like(kl)
        own = torch.arange(rank, NP, G, device=dev)
        kl[: own.numel()], vl[: own.numel()] = kfull[own], vfull[own]
        return kl, vl

    def kernel(q_all, kc, vc, bt, sl, o, lse):
        flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q_all,
            kv_cache=(kc, vc),
            workspace_buffer=ws,
            block_tables=bt,
            seq_lens=sl,
            max_seq_len=W * PAGE,
            bmm1_scale=SCALE,
            bmm2_scale=1.0,
            out_dtype=torch.bfloat16,
            kv_layout="HND",
            backend="trtllm-gen",
            return_lse=True,
            out=o,
            lse=lse,
            multi_ctas_kv_counter_buffer=cnt,
        )

    def store(
        kl, vl, loc_global, kt, vt
    ):  # the draft layer store with the kv_local_loc rule (non-owners hit the trash page)
        ll = local_loc(loc_global)
        kl.view(-1, D)[ll] = kt
        vl.view(-1, D)[ll] = vt

    def sharded(kl, vl, q, pt, sl, ql):
        rows = q.shape[0]
        ex.push_q(q.contiguous(), 0)

        def call(q_all, bt, nre, o, lse):
            kernel(q_all, kl, vl, bt, nre, o, lse)

        return ex.attend_dense(rows, pt, sl, ql, call)

    def replicated(
        q, pt, sl, ql
    ):  # stock path: whole pool, one q row per (request, token), key count = seqlen - (ql-1-i)
        rows = q.shape[0]
        b = torch.arange(rows, device=dev) // ql
        i = torch.arange(rows, device=dev) % ql
        n = (sl[b] - (ql - 1 - i)).int()
        o = torch.empty(rows, HQ, D, dtype=torch.bfloat16, device=dev)
        lse = torch.empty(rows, HQ, dtype=torch.float32, device=dev)
        kernel(q, kfull_cur, vfull_cur, pt[b].contiguous(), n, o, lse)
        return o.view(rows, HQ * D)

    def torch_ref(q, pt, sl, ql):
        rows = q.shape[0]
        out = torch.empty(rows, HQ * D, dtype=torch.float32, device=dev)
        for r in range(rows):
            b, i = r // ql, r % ql
            n = int(sl[b]) - (ql - 1 - i)
            pages = pt[b, : (n + PAGE - 1) // PAGE].long()
            kk = kfull_cur[pages, 0].reshape(-1, D)[:n].float()
            vv = vfull_cur[pages, 0].reshape(-1, D)[:n].float()
            s = (q[r].float() @ kk.T) * SCALE
            out[r] = (torch.softmax(s, -1) @ vv).reshape(-1)
        return out

    def rel(a, b):
        a, b = a.float(), b.float()
        return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()

    def make_batch(bs, lens, seed):
        gg = torch.Generator(device="cpu").manual_seed(seed)  # same on all ranks
        pt = torch.zeros(bs, W, dtype=torch.int32)
        perm = torch.randperm(NP, generator=gg).int()
        for b in range(bs):
            pt[b] = perm[b * W : (b + 1) * W]
        return pt.to(dev), torch.tensor(lens, dtype=torch.int32, device=dev), gg

    def slots_of(pt, b, pos):
        return int(pt[b, pos // PAGE]) * PAGE + pos % PAGE

    # ---------------------------------------------------------------- T1
    res = {}
    for DL in (2, 3, 7):
        T = DL + 1
        kl, vl = fresh_local()
        kfull_cur, vfull_cur = kfull.clone(), vfull.clone()
        bs = 6
        L0 = [5, 70, 130, 64, 1000, 2000][
            :bs
        ]  # includes a request that fits in one page (3 of 4 ranks own nothing of it)
        pt, _, gg = make_batch(bs, L0, 7 + DL)
        gq = torch.Generator(device="cpu").manual_seed(99 + rank)
        worst = 0.0
        # extend rows: T tokens per request at positions L0..L0+T-1
        locs, kt, vt = [], rnd(bs * T, D, gen=gg), rnd(bs * T, D, gen=gg)
        for b in range(bs):
            for j in range(T):
                locs.append(slots_of(pt, b, L0[b] + j))
        locs_t = torch.tensor(locs, dtype=torch.int64, device=dev)
        store(kl, vl, locs_t, kt, vt)
        kfull_cur.view(-1, D)[locs_t] = kt
        vfull_cur.view(-1, D)[locs_t] = vt
        sl = torch.tensor([x + T for x in L0], dtype=torch.int32, device=dev)
        q = rnd(bs * T, HQ, D, gen=gq)
        o_s = sharded(kl, vl, q, pt, sl, T)
        o_r = replicated(q, pt, sl, T)
        o_t = torch_ref(q, pt, sl, T)
        worst = max(worst, rel(o_s, o_r), rel(o_s, o_t))
        base_rt = rel(o_r, o_t)
        # DL - 1 sequential decode steps
        for j in range(DL - 1):
            pos = [x + T + j for x in L0]
            locs_t = torch.tensor(
                [slots_of(pt, b, pos[b]) for b in range(bs)],
                dtype=torch.int64,
                device=dev,
            )
            kt, vt = rnd(bs, D, gen=gg), rnd(bs, D, gen=gg)
            store(kl, vl, locs_t, kt, vt)
            kfull_cur.view(-1, D)[locs_t] = kt
            vfull_cur.view(-1, D)[locs_t] = vt
            sl = torch.tensor([p + 1 for p in pos], dtype=torch.int32, device=dev)
            q = rnd(bs, HQ, D, gen=gq)
            o_s = sharded(kl, vl, q, pt, sl, 1)
            o_r = replicated(q, pt, sl, 1)
            o_t = torch_ref(q, pt, sl, 1)
            e = max(rel(o_s, o_r), rel(o_s, o_t))
            assert e < 3e-2, f"DL={DL} step {j}: sharded vs replicated/torch rel {e}"
            worst = max(worst, e)
            base_rt = max(base_rt, rel(o_r, o_t))
        assert worst < 3e-2, (DL, worst)
        # K/V bytes: every owned page of the shard equals the full pool; the other ranks' writes only reached the trash page
        for p in range(NP):
            if p % G == rank:
                assert torch.equal(
                    kl[p // G].view(torch.uint8), kfull_cur[p].view(torch.uint8)
                ), f"K page {p}"
                assert torch.equal(
                    vl[p // G].view(torch.uint8), vfull_cur[p].view(torch.uint8)
                ), f"V page {p}"
        res[DL] = worst
        if rank == 0:
            print(
                f"[T1] DL={DL} (T={T}): extend ql={T} + {DL - 1} decode steps, {bs} requests: sharded vs replicated/torch max rel {worst:.2e} (stock replicated path vs torch fp32: {base_rt:.2e}); K/V pages equal",
                flush=True,
            )
        dist.barrier()

    # ---------------------------------------------------------------- T2 / T3 graph + stress
    S = 6  # DL = 7
    BSG = (1, 8, 33)
    static = {}
    graphs = {}
    kl, vl = fresh_local()
    kfull_cur, vfull_cur = kfull.clone(), vfull.clone()
    for bs in BSG:
        st = dict(
            pt=torch.zeros(bs, W, dtype=torch.int32, device=dev),
            sl0=torch.zeros(bs, dtype=torch.int32, device=dev),
            q=torch.zeros(S, bs, HQ, D, dtype=torch.float8_e4m3fn, device=dev),
            kt=torch.zeros(S, bs, D, dtype=torch.float8_e4m3fn, device=dev),
            vt=torch.zeros(S, bs, D, dtype=torch.float8_e4m3fn, device=dev),
            out=torch.zeros(S, bs, HQ * D, dtype=torch.bfloat16, device=dev),
        )
        static[bs] = st

        def seq(st=st):
            for j in range(S):
                sl = st["sl0"] + j + 1
                pos = sl - 1
                b = torch.arange(sl.shape[0], device=dev)
                loc = (
                    st["pt"][b, (pos // PAGE).long()].long() * PAGE + pos.long() % PAGE
                )
                store(kl, vl, loc, st["kt"][j], st["vt"][j])
                st["out"][j] = sharded(kl, vl, st["q"][j], st["pt"], sl, 1)

        st["seq"] = seq
        st["pt"].copy_(
            torch.arange(W, dtype=torch.int32, device=dev)[None].expand(bs, W)
        )
        st["sl0"].fill_(100)
        seq()  # eager warm-up (also compiles everything)
        torch.cuda.synchronize()
        dist.barrier()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            seq()
        graphs[bs] = gr
    k0, v0 = (
        fresh_local()
    )  # the eager warm-up wrote junk (all rows share pages 0..W-1) into the shard only: reset it to the reference pool
    kl.copy_(k0)
    vl.copy_(v0)
    if rank == 0:
        print(
            f"[T2] captured {S}-step sharded draft sequences (bs {BSG}) with the exchange kernels in CUDA graphs",
            flush=True,
        )

    def fill(bs, seed):
        st = static[bs]
        rr = random.Random(seed)
        lens = [rr.choice([1, 3, 60, 64, 65, 127, 500, 1500, 2300]) for _ in range(bs)]
        pt, _, gg = make_batch(bs, lens, seed)
        st["pt"].copy_(pt)
        st["sl0"].copy_(torch.tensor(lens, dtype=torch.int32))
        gq = torch.Generator(device="cpu").manual_seed(seed * 1000 + rank)
        st["q"].copy_(rnd(S, bs, HQ, D, gen=gq))
        st["kt"].copy_(rnd(S, bs, D, gen=gg))
        st["vt"].copy_(rnd(S, bs, D, gen=gg))
        return lens

    skew = random.Random(5 + rank)  # rank-specific: skew only
    pick = random.Random(77)  # same on all ranks: batch size choice
    iters = int(os.environ.get("ITERS", "60"))
    maxerr = 0.0
    n_graph_vs_eager = 0
    ge_max = ee_max = far_max = 0.0
    nfar = 0
    for it in range(iters):
        bs = BSG[it % 3] if it % 7 else BSG[pick.randrange(3)]
        seed = 10_000 + it
        fill(bs, seed)
        st = static[bs]
        if skew.random() < 0.3:
            torch.cuda._sleep(
                skew.randrange(1, 4_000_000)
            )  # rank skew in front of the replay
        graphs[bs].replay()
        og = st["out"].clone()
        if it % 5 == 0:  # graph vs eager on the same inputs (the writes are idempotent)
            st["seq"]()
            eg = st["out"].clone()
            st["seq"]()
            e2 = st[
                "out"
            ].clone()  # eager twice: the kernel's own run-to-run spread (split-KV reduction order)
            gap, base = rel(og, eg), rel(eg, e2)
            ge_max, ee_max = max(ge_max, gap), max(ee_max, base)
            assert gap < 3e-2, f"it {it}: graph != eager, rel {gap}"
            n_graph_vs_eager += 1
        sl0 = st["sl0"]
        for j in range(
            S
        ):  # the replicated pool receives the same writes (all steps; the shard got them in the replay)
            b = torch.arange(bs, device=dev)
            pos = sl0 + j
            loc = st["pt"][b, (pos // PAGE).long()].long() * PAGE + pos.long() % PAGE
            kfull_cur.view(-1, D)[loc] = st["kt"][j]
            vfull_cur.view(-1, D)[loc] = st["vt"][j]
        if (
            it % 25 == 0
        ):  # shard bytes == full pool on every owned page, then the replicated stock path on the full pool
            own = torch.arange(rank, NP, G, device=dev)
            badp = (
                (
                    kl[: own.numel()].view(torch.uint8)
                    != kfull_cur[own].view(torch.uint8)
                )
                .flatten(1)
                .any(1)
                .nonzero()
                .flatten()
            )
            badv = (
                (
                    vl[: own.numel()].view(torch.uint8)
                    != vfull_cur[own].view(torch.uint8)
                )
                .flatten(1)
                .any(1)
                .nonzero()
                .flatten()
            )
            assert not (badp.numel() or badv.numel()), (
                f"rank {rank} it {it}: shard != full pool on {badp.numel()} K / {badv.numel()} V pages"
            )
            for j in range(S):
                o_r = replicated(st["q"][j], st["pt"], sl0 + j + 1, 1)
                e = rel(og[j], o_r)
                maxerr = max(maxerr, e)
                if (
                    e >= 3e-2
                ):  # the fp8 kernels differ from fp32 by ~2e-2 themselves: the sharded path must be as close to fp32 as the stock one
                    o_t = torch_ref(st["q"][j], st["pt"], sl0 + j + 1, 1)
                    es, er = rel(og[j], o_t), rel(o_r, o_t)
                    assert es <= max(1.5 * er, 3e-2), (
                        f"it {it} step {j} bs {bs}: sharded vs fp32 {es}, replicated vs fp32 {er} (rank {rank})"
                    )
                    nfar += 1
                    far_max = max(far_max, es / max(er, 1e-9))
        if it % 200 == 0 and rank == 0:
            print(f"   stress it {it}/{iters} bs {bs}", flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(
            f"[T2] graph vs eager on {n_graph_vs_eager} replays: max rel {ge_max:.2e} (eager vs eager run-to-run {ee_max:.2e}; same accuracy class)",
            flush=True,
        )
        print(
            f"[T3] arena stress: {iters} graph replays x {S} steps, mixed bs {BSG} and lengths, random rank skew: no hang/trap, max rel vs replicated {maxerr:.2e} ({nfar} rows-sets >3e-2 re-checked vs fp32: sharded/stock error ratio max {far_max:.2f})",
            flush=True,
        )

    # ---------------------------------------------------------------- T4 HiCache host round trip (owner rule of the host pool)
    Host = make_sharded_kv_host_cls(object)
    hp = Host.__new__(Host)
    hp.shard, hp.page_size = (rank, G), PAGE
    bs, lens = 4, [300, 777, 64, 2000]
    pt, sl0, gg = make_batch(bs, lens, 4242)
    kl, vl = fresh_local()
    kfull_cur, vfull_cur = kfull.clone(), vfull.clone()
    pos = [x + 3 for x in lens]
    for j in range(3):  # three draft steps written through the shard rule
        loc = torch.tensor(
            [slots_of(pt, b, lens[b] + j) for b in range(bs)],
            dtype=torch.int64,
            device=dev,
        )
        kt, vt = rnd(bs, D, gen=gg), rnd(bs, D, gen=gg)
        store(kl, vl, loc, kt, vt)
        kfull_cur.view(-1, D)[loc] = kt
        vfull_cur.view(-1, D)[loc] = vt
    sl = torch.tensor(pos, dtype=torch.int32, device=dev)
    gq = torch.Generator(device="cpu").manual_seed(31 + rank)
    q = rnd(bs, HQ, D, gen=gq)
    before = sharded(kl, vl, q, pt, sl, 1).clone()
    # back up every page of these requests: host row = global page, device slots = global slots (the engine passes global slots)
    pages = sorted(
        {int(p) for b in range(bs) for p in pt[b, : (pos[b] + PAGE - 1) // PAGE]}
    )
    host_k = torch.zeros(NP, PAGE, D, dtype=torch.float8_e4m3fn, pin_memory=True)
    host_v = torch.zeros_like(host_k)
    hidx = torch.tensor(
        [p * PAGE + o for p in pages for o in range(PAGE)], dtype=torch.int64
    )
    didx = hidx.clone().to(dev)
    h, d = hp._own(hidx, didx)  # (host slots, LOCAL device slots) this rank owns
    host_k.view(-1, D)[h] = kl.view(-1, D)[d.long()].cpu()
    host_v.view(-1, D)[h] = vl.view(-1, D)[d.long()].cpu()
    kl.zero_()
    vl.zero_()  # evict from the device
    kl.view(-1, D)[d.long()] = host_k.view(-1, D)[h].to(dev)
    vl.view(-1, D)[d.long()] = host_v.view(-1, D)[h].to(dev)
    after = sharded(kl, vl, q, pt, sl, 1)
    assert torch.equal(before, after), (
        "HiCache round trip changed the draft attention output"
    )
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(
            f"[T4] draft pages (prefix + 3 multi-step draft tokens) backed up by the owner rule, evicted, reloaded: attention output bit-identical ({len(pages)} pages)",
            flush=True,
        )

    # ---------------------------------------------------------------- T5 guards
    if rank == 0:
        for name, args in (
            ("move_kv_cache", (torch.zeros(1), torch.zeros(1))),
            ("get_cpu_copy", (torch.zeros(1),)),
            ("load_cpu_copy", (None, torch.zeros(1))),
        ):
            try:
                getattr(SdsaShardedDraftKVPool, name)(pool_stub, *args)
                raise AssertionError(name + " did not refuse")
            except NotImplementedError:
                pass
        print("[T5] draft pool slot-move / CPU-copy entry points refuse", flush=True)
        print("ALL PASS", flush=True)
    dist.barrier()
    dist.destroy_process_group()


def _have_gpus(n):
    return torch.cuda.is_available() and torch.cuda.device_count() >= n


@unittest.skipUnless(_have_gpus(2), "needs 2 GPUs")
class TestShardedDraftMultiStepTwoRanks(CustomTestCase):
    def test_multistep_draft(self):
        mp.spawn(_worker, args=(2, 29584), nprocs=2, join=True)


@unittest.skipUnless(_have_gpus(4), "needs 4 GPUs")
class TestShardedDraftMultiStepFourRanks(CustomTestCase):
    def test_multistep_draft(self):
        mp.spawn(_worker, args=(4, 29585), nprocs=4, join=True)


if __name__ == "__main__":
    unittest.main()
