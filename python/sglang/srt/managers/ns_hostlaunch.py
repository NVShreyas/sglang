"""ns-hostlaunch: per-rank host-launch vs GPU timing of every extend-like forward (SGLANG_NS_HOSTLAUNCH=1, default off).

Monkeypatches (installed from scheduler.py import, nothing else is edited):
  ModelRunner.forward          -> one record per non-decode forward (target extend, draft extend, mixed)
  BreakableCUDAGraph.replay    -> times each graph segment replay and each eager break (grouped by break function)
Record (jsonl per rank, /tmp/ns_hl_tp<rank>.jsonl): tl0/tl1 = wall-clock ns at forward entry/exit on the host (CLOCK_REALTIME,
comparable across ranks), gpu_ms = CUDA-event span of the forward on the forward stream (includes starvation), t_ge = host
wall-clock ns at which the end event was seen complete (helper thread, no extra sync on the main thread), seg/brk = per-group
[calls, ns] inside BreakableCUDAGraph.replay, run_delay = ns this thread waited on a runqueue during the forward
(/proc/thread-self/schedstat), cpu0/cpu1 = CPU the thread ran on at entry/exit, ntok, nseq.
Overhead: ~4 perf_counter + 2 schedstat reads per forward and 2 per graph segment / break (about 0.2 ms per 2000-launch pass).
"""
import ctypes
import functools
import json
import os
import queue
import threading
import time

ENABLED = os.environ.get("SGLANG_NS_HOSTLAUNCH", "0") == "1"
_libc = None
_cur = None  # live record dict of the forward in flight on this thread (None outside)
_names = {}


def _cpu():
    global _libc
    try:
        if _libc is None:
            _libc = ctypes.CDLL("libc.so.6")
        return _libc.sched_getcpu()
    except Exception:
        return -1


def _sched():
    try:
        with open("/proc/thread-self/schedstat") as f:
            a = f.read().split()
        return int(a[1])  # run_delay ns
    except Exception:
        return 0


def _bname(fn):
    k = id(fn)
    n = _names.get(k)
    if n is None:
        f = fn.func if isinstance(fn, functools.partial) else fn
        n = getattr(f, "__qualname__", "?")
        for c in getattr(f, "__closure__", None) or ():
            try:
                v = c.cell_contents
            except ValueError:
                continue
            if callable(v) and hasattr(v, "__qualname__") and v.__qualname__ != "run":
                n = v.__module__.split(".")[-1] + ":" + v.__qualname__
                break
        _names[k] = n
    return n


def install():
    if not ENABLED:
        return
    import torch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import breakable_cuda_graph as bcg

    q = queue.Queue()
    out = {}

    def helper():
        while True:
            rec, e0, e1, f = q.get()
            e1.synchronize()
            rec["t_ge"] = time.time_ns()
            rec["gpu_ms"] = round(e0.elapsed_time(e1), 3)
            f.write(json.dumps(rec) + "\n")
            f.flush()

    threading.Thread(target=helper, daemon=True).start()
    orig_fwd = ModelRunner.forward
    seq = {}

    def fwd(self, forward_batch, *a, **k):
        global _cur
        m = forward_batch.forward_mode
        if m.is_decode() or m.is_idle() or m.is_target_verify() or _cur is not None:
            return orig_fwd(self, forward_batch, *a, **k)
        rank = getattr(self, "tp_rank", None)
        if rank is None:
            rank = getattr(self, "gpu_id", 0)
        f = out.get(rank)
        if f is None:
            f = out[rank] = open(f"/tmp/ns_hl_tp{rank}.jsonl", "a")
        key = (rank, bool(self.is_draft_worker))
        seq[key] = seq.get(key, 0) + 1
        try:
            ntok = int(getattr(forward_batch, "extend_num_tokens", 0) or forward_batch.input_ids.shape[0])
        except Exception:
            ntok = -1
        rec = {"rank": rank, "draft": int(self.is_draft_worker), "seq": seq[key], "mode": int(m), "ntok": ntok,
               "nseq": int(forward_batch.batch_size), "seg": [0, 0], "brk": {}, "cpu0": _cpu(), "rd0": _sched()}
        _cur = rec
        st = torch.cuda.current_stream()
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        rec["tl0"] = time.time_ns()
        p0 = time.perf_counter_ns()
        e0.record(st)
        try:
            return orig_fwd(self, forward_batch, *a, **k)
        finally:
            e1.record(st)
            rec["host_ns"] = time.perf_counter_ns() - p0
            rec["tl1"] = time.time_ns()
            rec["cpu1"] = _cpu()
            rec["run_delay_ns"] = _sched() - rec.pop("rd0")
            _cur = None
            q.put((rec, e0, e1, f))

    ModelRunner.forward = fwd

    orig_replay = bcg.BreakableCUDAGraph.replay

    def replay(self):
        rec = _cur
        if rec is None:
            return orig_replay(self)
        stream = bcg.get_device_module().current_stream()
        token = bcg._current_stream_var.set(stream)
        pc = time.perf_counter_ns
        seg = rec["seg"]
        brk = rec["brk"]
        t_start = pc()
        try:
            if self._hicache_graph_events is not None:
                self._hicache_graph_events.bind(self._segments, self._hicache_wait_nodes)
            nb = len(self._break_fns)
            for i, s in enumerate(self._segments):
                t0 = pc()
                s.replay()
                t1 = pc()
                seg[0] += 1
                seg[1] += t1 - t0
                if i < nb:
                    fn = self._break_fns[i]
                    fn()
                    t2 = pc()
                    g = brk.setdefault(_bname(fn), [0, 0])
                    g[0] += 1
                    g[1] += t2 - t1
        finally:
            bcg._current_stream_var.reset(token)
            rec["replay_ns"] = rec.get("replay_ns", 0) + pc() - t_start

    bcg.BreakableCUDAGraph.replay = replay
