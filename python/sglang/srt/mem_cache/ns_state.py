"""State-checkpoint switches (default off; no torch import so CPU-only tools can load this file).

Why: a replayed next turn shares only `in - delta` tokens with the previous prompt (delta ~ 20-100: the chat template's generation-prompt suffix is
rendered differently once the answer is appended). The prompt-end state at floor64(in) is therefore often DEEPER than the shared prefix (56% of requests
in the 3600 s level-3b run: k=1 block) and cannot be resumed from; the next request falls back to the state one request older and re-prefills the whole
previous turn (the 'lost class': 26% of requests, 1.7k tokens/request).

SGLANG_OPT_NEMOTRON_SHORTCUT_STATE_END_BACKOFF=64   the LAST prefill chunk of a request checkpoints at floor64(prompt_end - backoff) instead of floor64(prompt_end), so the
                                 state sits behind the divergence point (cost: <= backoff+63 extra re-prefill tokens per request). Non-last chunks unchanged.
SGLANG_OPT_NEMOTRON_SHORTCUT_STATE_BRANCH_MIN=n     a branch point replaces the extend's own checkpoint only if it is >= n tokens past the resume depth (default 0 = always).
                                 With END_BACKOFF a one-block 'branch' (br - prefix = 64) would otherwise replace the end state on every request.
"""
import os
from typing import Optional

END_BACKOFF = int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_STATE_END_BACKOFF", "0"))
BRANCH_MIN = int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_STATE_BRANCH_MIN", "0"))


def checkpoint_boundary(prefix_len: int, extend_len: int, grid: int, backoff: int = 0) -> Optional[int]:
    """Last whole `grid` multiple past the prefix, `backoff` tokens short of the extend end; None if none fits."""
    n = extend_len - backoff
    if n < grid:
        return None
    return prefix_len + n // grid * grid


def branch_depth(
    prefix_len: int, branching_seqlen: Optional[int], track_seqlen: int, chunk: int, min_gap: int = 0
) -> Optional[int]:
    if branching_seqlen is None:
        return None
    if (
        prefix_len < branching_seqlen < track_seqlen
        and (branching_seqlen - prefix_len) % chunk == 0
        and branching_seqlen - prefix_len >= min_gap
    ):
        return branching_seqlen
    return None
