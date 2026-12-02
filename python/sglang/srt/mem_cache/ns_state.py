"""Hybrid (mamba/attention) cache state-checkpoint switches, all default off.

No torch import, so this file can be loaded by CPU-only tools and tests.

Why: with a chat template, a replayed next turn often shares only `len(prompt) - delta` tokens with the previous prompt
(delta is typically tens of tokens: the generation-prompt suffix is rendered differently once the answer is appended).
The state saved at the prompt end is then deeper than the shared prefix and cannot be resumed from, so the next
request falls back to an older state and re-prefills the whole previous turn.

SGLANG_NS_STATE_END_BACKOFF=n    the LAST prefill chunk of a request checkpoints at the grid point at or below
                                 (prompt_end - n) instead of at or below prompt_end, so the saved state sits behind the
                                 divergence point (cost: at most n + grid - 1 extra re-prefill tokens per request).
                                 Non-last chunks are unchanged.
SGLANG_NS_STATE_BRANCH_MIN=n     a branch point replaces the extend's own checkpoint only if it is at least n tokens past
                                 the resume depth (default 0 = always). With END_BACKOFF a one-grid-step "branch" would
                                 otherwise replace the end state on every request.
SGLANG_NS_NO_DECODE_STATES=1     a finished request donates its decode-tracked state only if that state lies on the
                                 prompt path (depth <= len(prompt)); a state on the generated path is dropped.
"""
import os
from typing import Optional

END_BACKOFF = int(os.environ.get("SGLANG_NS_STATE_END_BACKOFF", "0"))
BRANCH_MIN = int(os.environ.get("SGLANG_NS_STATE_BRANCH_MIN", "0"))
NO_DECODE_STATES = os.environ.get("SGLANG_NS_NO_DECODE_STATES", "0") == "1"


def checkpoint_boundary(
    prefix_len: int, extend_len: int, grid: int, backoff: int = 0
) -> Optional[int]:
    """Last whole `grid` multiple past the prefix, `backoff` tokens short of the extend end; None if none fits."""
    n = extend_len - backoff
    if n < grid:
        return None
    return prefix_len + n // grid * grid


def branch_depth(
    prefix_len: int,
    branching_seqlen: Optional[int],
    track_seqlen: int,
    chunk: int,
    min_gap: int = 0,
) -> Optional[int]:
    """The branch depth an extend tracks instead of its own checkpoint, or None.

    It must lie strictly inside the extend (prefix_len < depth < track_seqlen), on the `chunk` grid past the prefix,
    and at least `min_gap` tokens past the prefix."""
    if branching_seqlen is None:
        return None
    if (
        prefix_len < branching_seqlen < track_seqlen
        and (branching_seqlen - prefix_len) % chunk == 0
        and branching_seqlen - prefix_len >= min_gap
    ):
        return branching_seqlen
    return None
