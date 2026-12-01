"""Host-state experiment switches and in-server readouts (default off).
SGLANG_NS_NO_DECODE_STATES=1  a finished request donates its decode-tracked mamba state only if that state lies on the PROMPT path
                              (depth <= len(prompt)); a state on the generated path (never reused by a replayed next turn) is dropped.
SGLANG_NS_HOST_MAMBA_MULT=m   host mamba pool size = m x the hicache split share (host RAM only; the device pools do not change).
SGLANG_NS_HOST_STATE_LOG=1           every 5 s per scheduler process: /tmp/l3b_stats_tp<gpu>.jsonl with torch allocator stats, CUDA free memory, counters.
"""
import json
import os
import threading
import time

NO_DECODE_STATES = os.environ.get("SGLANG_NS_NO_DECODE_STATES", "0") == "1"
HOST_MAMBA_MULT = float(os.environ.get("SGLANG_NS_HOST_MAMBA_MULT", "1"))
LOG = os.environ.get("SGLANG_NS_HOST_STATE_LOG", "0") == "1"
COUNTERS: dict = {}
_started = False


def count(name: str, n: int = 1) -> None:
    if LOG:
        COUNTERS[name] = COUNTERS.get(name, 0) + n


def _loop(dev: int) -> None:
    import torch

    path = f"/tmp/l3b_stats_tp{dev}.jsonl"
    while True:
        try:
            free, total = torch.cuda.mem_get_info(dev)
            st = torch.cuda.memory_stats(dev)
            rec = {
                "t": time.time(),
                "free_mib": free // 2**20,
                "alloc_mib": st.get("allocated_bytes.all.current", 0) // 2**20,
                "reserved_mib": st.get("reserved_bytes.all.current", 0) // 2**20,
                "inactive_split_mib": st.get("inactive_split_bytes.all.current", 0) // 2**20,
                "max_alloc_mib": st.get("allocated_bytes.all.peak", 0) // 2**20,
                "retries": st.get("num_alloc_retries", 0),
                "c": dict(COUNTERS),
            }
            if dev == 0:
                try:
                    with open("/sys/fs/cgroup/memory.current") as f:
                        rec["cgroup_mib"] = int(f.read()) // 2**20
                except OSError:
                    pass
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass
        time.sleep(5)


def start() -> None:
    global _started
    if _started or not LOG:
        return
    _started = True
    import torch

    threading.Thread(target=_loop, args=(torch.cuda.current_device(),), daemon=True).start()
