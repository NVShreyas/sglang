"""State-checkpoint option (default off).
SGLANG_OPT_NEMOTRON_SHORTCUT_NO_DECODE_STATES=1  a finished request donates its decode-tracked mamba state only if that state lies on the PROMPT path
                              (depth <= len(prompt)); a state on the generated path (never reused by a replayed next turn) is dropped.
"""
import os

NO_DECODE_STATES = os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_NO_DECODE_STATES", "0") == "1"
