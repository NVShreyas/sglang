"""One HiCache host KV pool per node, shared by the TP ranks (SGLANG_OPT_NEMOTRON_SHORTCUT_HOST_SHARE=1).

TP4 replicates the 1-KV-head cache, so every rank's host pool holds identical pages. This allocator backs the KV and
index-key host pools by ONE memfd mapping that all ranks map (rank 0 creates it, the others open /proc/<pid>/fd/<n>).
Every rank still cudaHostRegisters and reads the shared bytes over its own link, so loads are unchanged. Writes
(D2H backup) are split by page owner (host page % tp_size == tp_rank). The write-through ack is MIN-reduced over the TP
group before a node is published, so a page is only read after its owner finished writing it.
Mamba host state is head-sharded per rank and keeps its private allocator.
"""

from __future__ import annotations

import ctypes
import glob
import logging
import math
import mmap
import os
import platform
import uuid

import torch

from sglang.srt.mem_cache.pool_host.common import HostTensorAllocator

logger = logging.getLogger(__name__)

ALLOCATOR_TYPE = "ns_share"


def enabled() -> bool:
    return os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_HOST_SHARE", "0") == "1"


def size_multiplier() -> int:
    """Host KV pool tokens relative to a per-rank pool (one copy is shared, so a x2 multiplier still uses less RAM than per-rank pools)."""
    return max(1, int(os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_HOST_SHARE_MULT", "2")))


def _group():
    # The ranks that hold identical (replicated) pages: the attention-TP group (= the TP group without attention DP).
    from sglang.srt.distributed.parallel_state import get_attn_tp_group

    grp = get_attn_tp_group()
    return grp.rank_in_group, grp.world_size, grp


def interleave_enabled() -> bool:
    return os.environ.get("SGLANG_OPT_NEMOTRON_SHORTCUT_HOST_INTERLEAVE", "1") == "1"


def _memory_nodes() -> list:
    nodes = []
    for p in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
        try:
            with open(p + "/meminfo") as f:
                for line in f:
                    if "MemTotal" in line and int(line.split()[3]) > 0:
                        nodes.append(int(os.path.basename(p)[4:]))
        except (OSError, ValueError, IndexError):
            pass
    return nodes


def _alloc_shm_interleaved(dims: tuple, dtype: torch.dtype):
    """alloc_shm with the pages spread over every NUMA node that has memory (mbind MPOL_INTERLEAVE before the prefault).

    The scheduler processes may run under numactl --membind. The creator (rank 0) prefaulting the whole shared pool would then put
    all of it on one NUMA node: any other allocation on that node (JIT compile workers, page cache) can trigger a node-level OOM
    kill although the other nodes are mostly free."""
    n_bytes = math.prod(dims) * torch.empty([], dtype=dtype).element_size()
    alloc_bytes = -(-n_bytes // mmap.PAGESIZE) * mmap.PAGESIZE
    fd = os.memfd_create(f"sglang_host_pool_{uuid.uuid4().hex}", getattr(os, "MFD_CLOEXEC", 1))
    try:
        os.ftruncate(fd, alloc_bytes)
        mm = mmap.mmap(fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        nodes = _memory_nodes()
        if len(nodes) > 1:
            libc = ctypes.CDLL(None, use_errno=True)
            mask = (ctypes.c_ulong * 2)()
            for n in nodes:
                mask[n // 64] |= 1 << (n % 64)
            sys_mbind = {"aarch64": 235, "x86_64": 237}.get(platform.machine())
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            r = libc.syscall(sys_mbind, ctypes.c_void_p(addr), ctypes.c_ulong(alloc_bytes), 3, mask, ctypes.c_ulong(129), 0) if sys_mbind else -1
            if r != 0:
                logger.warning("ns_share: mbind(INTERLEAVE %s) failed errno %d; pool placed by the process policy", nodes, ctypes.get_errno())
            else:
                logger.info("ns_share: shared host pool interleaved over NUMA nodes %s", nodes)
        mm.madvise(23)  # MADV_POPULATE_WRITE: prefault now (cudaHostRegister needs real pages)
    except BaseException:
        os.close(fd)
        raise
    return torch.frombuffer(mm, dtype=dtype, count=math.prod(dims)).reshape(dims), fd, mm


class NSShareHostTensorAllocator(HostTensorAllocator):
    shared_across_ranks = True

    def __init__(self):
        super().__init__()
        self.fds = []
        self.mms = []

    @property
    def fd(self):
        return self.fds[0] if self.fds else None

    @classmethod
    def supports_hugetlb(cls) -> bool:
        return False

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu"
        from sglang.srt.mem_cache.storage.mmap import alloc_shm

        self.dtype, self.dims = dtype, dims
        rank, size, tp_group = _group()
        numel = math.prod(dims)
        nbytes = -(-numel * torch.empty([], dtype=dtype).element_size() // mmap.PAGESIZE) * mmap.PAGESIZE
        cpu_group = tp_group.cpu_group
        src = tp_group.ranks[0]
        if rank == 0:
            tensor, fd, mm = (_alloc_shm_interleaved if interleave_enabled() else alloc_shm)(dims, dtype)  # memfd, prefaulted by rank 0 only
            info = [os.getpid(), fd, nbytes]
        else:
            info = [None, None, None]
        box = [info]
        torch.distributed.broadcast_object_list(box, src=src, group=cpu_group)
        pid, fd0, nb = box[0]
        assert nb == nbytes, f"ns_share: rank {rank} wants {nbytes} B, rank 0 made {nb} B (pool build order diverged)"
        if rank != 0:
            fd = os.open(f"/proc/{pid}/fd/{fd0}", os.O_RDWR)
            mm = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            tensor = torch.frombuffer(mm, dtype=dtype, count=numel).reshape(dims)
        torch.distributed.barrier(group=cpu_group)
        self.fds.append(fd)
        self.mms.append(mm)
        logger.info("ns_share: rank %d/%d mapped shared host buffer %.2f GB (creator pid %s fd %s)", rank, size, nbytes / 1e9, pid, fd0)
        return tensor

    def __del__(self):
        for fd in getattr(self, "fds", []):
            try:
                os.close(fd)
            except OSError:
                pass


def scale_mapping_lengths(allocator, lengths):
    """Preflight books each rank for 1/tp_size of a shared mapping (the memory exists once per node)."""
    if getattr(allocator, "shared_across_ranks", False):
        _, size, _ = _group()
        return [-(-n // size) for n in lengths]
    return lengths


def owner_filter(host_pool, host_indices: torch.Tensor, device_indices: torch.Tensor):
    """Keep only the tokens of host pages this rank owns (shared pools write each page once)."""
    if not getattr(host_pool, "ns_share", False) or host_indices.numel() == 0:
        return host_indices, device_indices
    if getattr(host_pool, "dcp_own_filter", False):  # SGLANG_OPT_NEMOTRON_SHORTCUT_DCP: the pool splits by device page owner itself
        return host_indices, device_indices
    rank, size, _ = _group()
    page = host_pool.page_size
    mask = ((host_indices // page) % size) == rank
    if bool(mask.all()):
        return host_indices, device_indices
    return host_indices[mask], device_indices[mask.to(device_indices.device)]
