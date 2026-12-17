"""shortcut-keepfresh: keep the prompt path of every RUNNING request fresh in the prefix cache (SGLANG_OPT_NEMOTRON_SHORTCUT_KEEPFRESH=1, default off).

Why: a running request locks its prompt path on the DEVICE tier only (req.lock -> lock_ref). The host-only GDN checkpoint
states of that path (SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT, 606-slot host mamba pool, host LRU) and the Full host copies
hold no lock while the request decodes, and their LRU position is bumped only by a match (match_prefix / touch_prefix).
A request that decodes 30k+ tokens (450-1500 s) therefore lets its own prompt-end GDN state age out of the host LRU; the
next turn then finds no state on its prefix and re-prefills the whole prompt (cache_read 0).
What: every STEPS forward passes (forward_ct, identical on all TP ranks, so LRU order stays rank-consistent), touch the
prompt path of each running request with tree_cache.touch_prefix (a tree walk, same LRU refresh as a match, no alloc or
load). Keyed on request state and age in steps only (origin_input_ids, last-touch step); never on max_new_tokens or output length.
Cost: scan every SCAN steps, touch at most BURST due requests per scan (walk + key build ~1 ms for a 200k prompt).
SGLANG_OPT_NEMOTRON_SHORTCUT_KEEPFRESH_STEPS (default 2048 ~ 25-30 s at decode ~12-14 ms/step), _SCAN (16), _BURST (6), SGLANG_OPT_NEMOTRON_SHORTCUT_KEEPFRESH_LOG=1.
"""
import os

ENABLED = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_KEEPFRESH", "0") == "1"
STEPS = int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_KEEPFRESH_STEPS", "2048"))
SCAN = int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_KEEPFRESH_SCAN", "16"))
BURST = int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_KEEPFRESH_BURST", "6"))
LOG = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_KEEPFRESH_LOG", "0") == "1"
COUNTERS = {"scans": 0, "touches": 0}


def due_reqs(reqs, forward_ct, steps=STEPS, burst=BURST):
    """Running reqs whose last touch is >= steps ago, oldest first, at most burst. Pure function of request order and counters."""
    due = []
    for r in reqs:
        last = getattr(r, "_kf_ct", None)
        if last is None:
            r._kf_ct = forward_ct  # the match at admission already touched it
        elif forward_ct - last >= steps:
            due.append(r)
    due.sort(key=lambda r: r._kf_ct)  # stable: ties keep batch order, identical on every rank
    return due[:burst]


def step(reqs, forward_ct, touch, scan=SCAN, steps=STEPS, burst=BURST):
    """Call once per forward launch. touch(req) walks the req's prompt path. Returns the number of touches."""
    if forward_ct % scan:
        return 0
    COUNTERS["scans"] += 1
    n = 0
    for r in due_reqs(reqs, forward_ct, steps, burst):
        touch(r)
        r._kf_ct = forward_ct
        n += 1
    COUNTERS["touches"] += n
    if LOG and n and COUNTERS["touches"] // 20 != (COUNTERS["touches"] - n) // 20:
        print(f"shortcut-keepfresh: forward_ct={forward_ct} touches={COUNTERS['touches']} scans={COUNTERS['scans']}", flush=True)
    return n


def touch_prompt_path(req, tree_cache):
    from sglang.srt.mem_cache.common import _req_radix_key

    tree_cache.touch_prefix(_req_radix_key(tree_cache, req, req.origin_input_ids))
