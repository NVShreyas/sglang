"""Keep the prompt path of every running request fresh in the prefix cache (SGLANG_NS_KEEPFRESH=1, default off).

Why: a running request locks its prompt path on the device tier only. The host-only hybrid-state checkpoints of that
path and the host copies of the KV hold no lock while the request decodes, and their host LRU position is bumped only
by a match (match_prefix / touch_prefix). A request that decodes for a long time can therefore let its own prompt-end
state age out of the host LRU; the next turn then finds no state on its prefix and re-prefills the whole prompt.
What: every STEPS forward passes (forward_ct is identical on all TP ranks, so LRU order stays rank-consistent), touch
the prompt path of each running request with tree_cache.touch_prefix (a tree walk, same LRU refresh as a match, no
alloc or load). Keyed on request state and age in steps only; never on max_new_tokens or output length.
Cost: scan every SCAN steps, touch at most BURST due requests per scan.
Knobs: SGLANG_NS_KEEPFRESH_STEPS (default 2048), _SCAN (16), _BURST (6), SGLANG_NS_KEEPFRESH_LOG=1.
The host-LRU bump of host-only checkpoints on a touch is a separate switch, SGLANG_NS_KEEPFRESH_HOSTLRU=1
(see MambaComponent.refresh_lru and the radix-tree core); without it a touch only refreshes device-tier entries.
"""
import os

ENABLED = os.environ.get("SGLANG_NS_KEEPFRESH", "0") == "1"
STEPS = int(os.environ.get("SGLANG_NS_KEEPFRESH_STEPS", "2048"))
SCAN = int(os.environ.get("SGLANG_NS_KEEPFRESH_SCAN", "16"))
BURST = int(os.environ.get("SGLANG_NS_KEEPFRESH_BURST", "6"))
LOG = os.environ.get("SGLANG_NS_KEEPFRESH_LOG", "0") == "1"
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
        print(
            f"keepfresh: forward_ct={forward_ct} touches={COUNTERS['touches']} scans={COUNTERS['scans']}",
            flush=True,
        )
    return n


def touch_prompt_path(req, tree_cache):
    from sglang.srt.mem_cache.common import _req_radix_key

    tree_cache.touch_prefix(_req_radix_key(tree_cache, req, req.origin_input_ids))
