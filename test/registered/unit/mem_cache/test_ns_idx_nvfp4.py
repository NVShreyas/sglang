"""GPU unit tests of the NVFP4 indexer-K pool (SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_NVFP4): real write / P2P gather / scorer / HiCache host code, one GB300 (SM103), no model.
T1 write+gather+scorer (single layer), T2 ownership, T3 sizing + device pool info, T4 host sidecar round trip, T5 CUDA graph,
T6/T7 MULTI-LAYER pool ([layers, pages, 4608]; the scale-view offset bug was invisible to single-layer tests).
Run: python test/registered/unit/mem_cache/test_ns_idx_nvfp4.py   (or pytest; skipped without CUDA / FlashInfer sdsa)."""
import os
import unittest

import torch

os.environ.update(SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_NVFP4="1", SGLANG_OPT_NEMOTRON_SHORTCUT_IDX_SHARD_STORE="1", SGLANG_OPT_NEMOTRON_SHORTCUT_DCP="1")


def _have():
    try:
        import flashinfer.sdsa  # noqa: F401
    except Exception:
        return False
    return torch.cuda.is_available()


def run():
    dev = "cuda"; torch.manual_seed(0)
    from sglang.srt.layers.attention import ns_idx_nvfp4 as nv
    E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=dev)
    def unpack(p, s):
        v = torch.stack([p & 0xF, p >> 4], -1).view(*p.shape[:-1], 128)
        mag = E2M1[(v & 7).long()]; val = torch.where((v & 8) > 0, -mag, mag)
        return (val.view(*p.shape[:-1], 8, 16) * s.float()[..., None]).view(*p.shape[:-1], 128)
    WORLD = 2; PAGES = 40; LP = PAGES // WORLD + 1  # local pages incl. one spare
    N = PAGES * 64
    k = (torch.randn(N, 128, device=dev) * torch.exp(torch.randn(128, device=dev) * .6)).bfloat16(); q = torch.randn(64, 128, device=dev).bfloat16()
    loc = torch.arange(N, device=dev, dtype=torch.int64)
    pools = [torch.zeros(LP, nv.PAGE_BYTES, dtype=torch.uint8, device=dev) for _ in range(WORLD)]
    nvq = None
    for r in range(WORLD):
        out = nv.write(pools[r], loc, k, q, r, WORLD)
        if r == 0: nvq = out
    torch.cuda.synchronize()
    # T1: gather (P2P-style, peers = both pools) dequantised pages == unpack of the stored bytes
    peers = torch.tensor([p.data_ptr() for p in pools], dtype=torch.int64, device=dev)
    src = torch.arange(PAGES, dtype=torch.int32, device=dev); buf = torch.empty(PAGES, 64, 128, dtype=torch.bfloat16, device=dev)
    nv.gather_pages_dequant(src, peers, buf, 0, WORLD)
    exp = torch.empty(PAGES, 64, 128, device=dev)
    for pg in range(PAGES):
        raw = pools[pg % WORLD][pg // WORLD]; kc = raw[:4096].view(64, 64); ks = raw[4096:].view(torch.float8_e4m3fn).view(64, 8)
        exp[pg] = unpack(kc, ks)
    assert torch.equal(buf.float(), exp), "gather+dequant != unpack of stored bytes"
    rel = ((buf.float().view(-1, 128) - k.float()).pow(2).mean() / k.float().pow(2).mean()).sqrt().item()
    print(f"[T1] write + P2P gather/dequant == torch unpack of stored bytes (bit-exact), {PAGES} pages over {WORLD} ranks; key rel RMS vs bf16 {rel:.3f}")
    # scorer on rank-0's own pages (local ids) vs dequantised matmul
    own = [pg for pg in range(PAGES) if pg % WORLD == 0]; nl = len(own)
    bt = torch.arange(nl, dtype=torch.int32, device=dev)[None]; lens = torch.tensor([nl * 64], dtype=torch.int32, device=dev); req = torch.zeros(1, dtype=torch.int32, device=dev)
    sc = torch.zeros(8, nl * 64, device=dev)
    nv.scores((nvq[0][:8], nvq[1][:8]), pools[0], bt, lens, req, sc)
    qdq = unpack(nvq[0][:8], nvq[1][:8]); kd = exp[own].reshape(-1, 128)
    ref = qdq @ kd.T
    err = ((sc - ref).abs().max() / ref.abs().max()).item()
    assert err < 1e-5, err
    print(f"[T1] FlashInfer indexer_scores on the pool views == dequantised matmul (max rel {err:.1e}, 8 q rows x {nl*64} keys)")
    # T2 ownership
    for r in range(WORLD):
        opg = [pg // WORLD for pg in range(PAGES) if pg % WORLD == r]
        assert not pools[r][len(opg):].any(), "wrote beyond owned pages (spare/trash page touched)"
        assert pools[r][:len(opg)].any(dim=1).all()
    print("[T2] each rank wrote exactly its owned pages; spare page untouched (negative slots skipped)")
    # T3 sizing + device pool info
    from sglang.srt.mem_cache import sdsa_kv_pool as sp
    sp.idx_store_world = lambda: 4
    bpt = sp.SdsaTokenToKVPool.sdsa_bytes_per_token(index_head_dim=128, num_layers=12)
    assert bpt == 72 * 12 // 4 == 216, bpt
    print(f"[T3] index bytes/token/rank (world 4, 12 layers): {bpt} (today's fp8 mix 458, bf16 768)")
    LAYERS = [5, 9, 13, 17, 21, 25, 29, 34, 38, 42, 46, 50]
    fake = object.__new__(sp.SdsaTokenToKVPool); fake.page_size = 64
    fake.full_attention_layer_id_mapping = {l: i for i, l in enumerate(LAYERS)}; fake._idx_layer_pool = [0] * 12; fake._idx_layer_row = list(range(12))
    flat = torch.randint(0, 256, (12, 8, nv.PAGE_BYTES), dtype=torch.uint8, device=dev); fake.sdsa_index_k_buffer_pool = list(flat.unbind(0))
    infos = fake.get_device_pool_infos(); assert len(infos) == 1 and infos[0].pool_name.value == "indexer" and infos[0].layer_ids == tuple(LAYERS)
    infos[0].buffer_info.validate(layer_ids=infos[0].layer_ids)
    assert infos[0].buffer_info.key_layout.value == "paged_nvfp4_keys_with_scales" and infos[0].buffer_info.page_bytes == 4608
    print("[T3] one INDEXER sidecar over 12 layers, layout paged_nvfp4_keys_with_scales, page_bytes 4608, validate OK (no second pool)")
    # T4 host round trip
    from sglang.srt.mem_cache.pool_host.ns_idx_shard_host import ShardedKeyRowsPoolHost
    from sglang.srt.mem_cache.hybrid_cache.host_pool_config import _prepare_sidecar
    rank, world = 1, 4
    cfg = _prepare_sidecar(infos[0], (), model_layer_ids=tuple(LAYERS), owned_layer_range=(0, 12), layer_mapping={i: i for i in range(12)})
    host = ShardedKeyRowsPoolHost(cfg.buffer_info, shard=(rank, world), dev2host=dict(cfg.device_to_host_layer), num_host_pages=16, layout="layer_first", device="cpu", pin_memory=True, allocator_type="default")
    glob_pages = [p for p in range(40) if p % world == rank][:4]
    dev_idx = torch.cat([torch.arange(p * 64, (p + 1) * 64) for p in glob_pages]).cuda(); host_idx = torch.cat([torch.arange(hp * 64, (hp + 1) * 64) for hp in (3, 4, 5, 6)]).cuda()
    snap = [b.clone() for b in cfg.buffer_info.buffers]
    host.backup_from_device_all_layer(None, host_idx, dev_idx, "kernel"); torch.cuda.synchronize()
    for b in cfg.buffer_info.buffers: b.zero_()
    for dl in sorted(cfg.device_to_host_layer): host.load_to_device_per_layer(None, host_idx, dev_idx, dl, "kernel")
    torch.cuda.synchronize()
    for b, s0 in zip(cfg.buffer_info.buffers, snap):
        assert torch.equal(b[:4], s0[:4]), "host round trip mismatch"; assert not b[4:].any(), "wrote outside the owned local pages"
    print(f"[T4] host sidecar round trip byte-exact: 12 layers x 4 owned pages x 4608 B/page (host row bytes {host.item_bytes if hasattr(host,'item_bytes') else 'n/a'}); only owned local pages touched")
    # T5 graph
    pool = torch.zeros(LP, nv.PAGE_BYTES, dtype=torch.uint8, device=dev)
    kk = k[:128].clone(); qq = q[:8].clone(); ll = torch.arange(128, device=dev, dtype=torch.int64) * 1  # pages 0,1 (rank 0 owns page 0)
    bt1 = torch.zeros(1, 4, dtype=torch.int32, device=dev); lens1 = torch.full((1,), 64, dtype=torch.int32, device=dev); sc1 = torch.zeros(8, 256, device=dev)
    def step():
        pq = nv.write(pool, ll, kk, qq, 0, 2); nv.scores(pq, pool, bt1, lens1, req, sc1)
    step(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): step()
    kk.copy_(k[256:384]); qq.copy_(q[8:16]); g.replay(); torch.cuda.synchronize()
    raw = pool[0]; kd = unpack(raw[:4096].view(64, 64), raw[4096:].view(torch.float8_e4m3fn).view(64, 8))
    pq0, pqs0 = nv.quantize_q(qq); ref = unpack(pq0, pqs0) @ kd.T
    assert ((sc1[:, :64] - ref).abs().max() / ref.abs().max()).item() < 1e-5
    print("[T5] write + score captured in a CUDA graph, replay with new keys/queries matches the dequantised matmul")

    # T6 (added after the real-pool check): a layer row of a [layers, pages, 4608] pool must keep its keys AND scales inside its own row (scales view offset)
    flat6 = torch.zeros(3, 8, nv.PAGE_BYTES, dtype=torch.uint8, device=dev)
    k6 = (torch.randn(64, 128, device=dev) * 2).bfloat16()
    for lyr in (0, 1, 2):
        nv.write(flat6[lyr], torch.arange(64, device=dev, dtype=torch.int64) + 64, k6 * (lyr + 1), None, 0, 1)
    assert not flat6[0][0].any() and flat6[0][1].any() and flat6[1][1].any() and flat6[2][1].any()
    outs = []
    for lyr in (0, 1, 2):
        o = torch.empty(1, 64, 128, dtype=torch.bfloat16, device=dev); nv.dequant_pool_pages(flat6[lyr], torch.tensor([1], device=dev), o); outs.append(o[0].float())
    assert (outs[1] - 2 * outs[0]).abs().max() < 1e-2 * outs[1].abs().max() and outs[2].abs().sum() > 0, "layer rows share scales"
    print("[T6] multi-layer pool: each layer row keeps its own scales")

    # T7: multi-layer pool, the layout the real SdsaTokenToKVPool allocates ([layers, pages, 4608] per rank). Every layer gets different data; each layer's
    # stored bytes, P2P gather+dequant and FlashInfer scorer must match that layer's OWN keys (the scale-view offset bug only showed for layer rows > 0).
    NL = 4
    pl = [torch.zeros(NL, LP, nv.PAGE_BYTES, dtype=torch.uint8, device=dev) for _ in range(WORLD)]
    ks_l = [(torch.randn(N, 128, device=dev) * torch.exp(torch.randn(128, device=dev) * .6) * (1 + 3 * l)).bfloat16() for l in range(NL)]
    qs_l = [torch.randn(64, 128, device=dev).bfloat16() for _ in range(NL)]
    nvq_l = []
    for l in range(NL):
        for r in range(WORLD):
            o = nv.write(pl[r][l], loc, ks_l[l], qs_l[l], r, WORLD)
            if r == 0: nvq_l.append(o)
    torch.cuda.synchronize()
    for l in range(NL):
        pools_l = [pl[r][l] for r in range(WORLD)]
        peers_l = torch.tensor([p.data_ptr() for p in pools_l], dtype=torch.int64, device=dev)
        buf_l = torch.empty(PAGES, 64, 128, dtype=torch.bfloat16, device=dev)
        nv.gather_pages_dequant(src, peers_l, buf_l, 0, WORLD)
        exp_l = torch.empty(PAGES, 64, 128, device=dev)
        for pg in range(PAGES):
            raw = pools_l[pg % WORLD][pg // WORLD]; exp_l[pg] = unpack(raw[:4096].view(64, 64), raw[4096:].view(torch.float8_e4m3fn).view(64, 8))
        assert torch.equal(buf_l.float(), exp_l), f"layer {l}: gather+dequant != stored bytes"
        rel_l = ((buf_l.float().view(-1, 128) - ks_l[l].float()).pow(2).mean() / ks_l[l].float().pow(2).mean()).sqrt().item()
        assert rel_l < 0.2, f"layer {l}: dequantised keys are not this layer's keys (rel RMS {rel_l:.3f})"
        sc_l = torch.zeros(8, nl * 64, device=dev)
        nv.scores((nvq_l[l][0][:8], nvq_l[l][1][:8]), pools_l[0], bt, lens, req, sc_l)
        ref_l = unpack(nvq_l[l][0][:8], nvq_l[l][1][:8]) @ exp_l[own].reshape(-1, 128).T
        assert ((sc_l - ref_l).abs().max() / ref_l.abs().max()).item() < 1e-5, f"layer {l}: scorer != dequantised matmul"
    # Selection quality sanity against the raw bf16 keys on the last layer (guards a silent scale mix-up that stays bit-consistent with itself)
    top_ref = (qs_l[-1][:8].float() @ ks_l[-1][own_tok := torch.cat([torch.arange(pg * 64, (pg + 1) * 64) for pg in own]).to(dev)].float().T).topk(64, dim=1).indices
    top_got = sc_l.topk(64, dim=1).indices
    ov = torch.tensor([len(set(a.tolist()) & set(b.tolist())) / 64 for a, b in zip(top_ref, top_got)]).mean().item()
    assert ov > 0.6, f"top-64 overlap with bf16 only {ov:.2f}"
    print(f"[T7] {NL}-layer pool [layers, pages, 4608]: per-layer stored bytes, gather/dequant and scorer exact; last-layer top-64 overlap vs bf16 {ov:.2f}")


class TestNsIdxNvfp4(unittest.TestCase):
    @unittest.skipUnless(_have(), "needs CUDA + flashinfer.sdsa")
    def test_pool(self):
        run()


if __name__ == "__main__":
    run(); print("ALL OK")
