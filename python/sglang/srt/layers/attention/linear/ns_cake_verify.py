"""Patched Cake GDP verify kernel (nemotron_shortcut, n=3 route, K=128, V=64).
Source of truth = flashinfer's installed generated kernel; this file patches its text at first use:
  1. the per-token snapshot stores (`st.global.f32` x4 per 16 B, 25% sector use per instruction) become one
     predicated `st.global.v4.f32` (same bytes stored: bit-identical results);
  2. (SRC mode) the initial state is read from a separate `state_src` pointer (the live pool), so the seed copy
     live->scratch is not needed. Slot validity uses max(pool sizes) passed as state_size_p0.
  3. (inplace mode, SGLANG_NS_COMMIT_FUSED=2) the snapshot of the LAST draft token is stored to the live pool slot.
Built with nvcc -cubin (sm_100a), launched with cuLaunchKernel on the current torch stream (graph-capturable)."""

import ctypes
import fcntl
import glob
import hashlib
import os
import re
import subprocess

import torch

_MODS = {}
_cuda = None


def _drv():
    global _cuda
    if _cuda is None:
        _cuda = ctypes.CDLL("libcuda.so.1")
    return _cuda


def _src_path():
    """The installed generated kernel source, `cake_gdp_<id>_kernel.cu` (the kernel symbol is
    `kernel_cake_gdp_<id>`)."""
    import flashinfer

    found = glob.glob(
        os.path.join(
            os.path.dirname(flashinfer.__file__),
            "cake_gdp_backend",
            "csrc",
            "cake_gdp_*_kernel.cu",
        )
    )
    assert len(found) == 1, found
    return found[0]


def _kernel_name(src_path):
    return "kernel_" + os.path.basename(src_path)[: -len("_kernel.cu")]


_ST = re.compile(
    r'asm volatile\(\s*"\{ \.reg \.pred p_; setp\.ne\.b32 p_, %2, 0; @p_ st\.global\.f32 \[%0\], %1; \}" ::\s*"l"\(\s*reinterpret_cast<uint64_t>\(&state\[(snap_base[^\]]*)\]\)\),\s*"f"\((S2\[\d+\]\.[xy])\), "r"\(\(unsigned int\)\(snap_valid != 0\)\)\s*: "memory"\);\s*'
)


def patch(text, vec=True, src=True, inplace=False):
    t = text
    if vec:
        ms = list(_ST.finditer(t))
        assert len(ms) == 128, len(ms)
        out = []
        pos = 0
        for i in range(0, 128, 4):
            g = ms[i : i + 4]
            assert all(g[j].end() == ms[i + j + 1].start() for j in range(3))
            e = [x.group(1).replace(" ", "") for x in g]
            assert e[1] == e[0] + "+1" and e[2] + "+1" == e[3], e
            out.append(t[pos : g[0].start()])
            pos = g[3].end()
            vals = ", ".join(f'"f"({x.group(2)})' for x in g)
            out.append(
                'asm volatile("{ .reg .pred p_; setp.ne.b32 p_, %5, 0; @p_ st.global.v4.f32 [%0], {%1, %2, %3, %4}; }" :: "l"(reinterpret_cast<uint64_t>(&'
                + ("st_w" if inplace else "state")
                + "["
                + g[0].group(1)
                + "])), "
                + vals
                + ', "r"((unsigned int)(snap_valid != 0)) : "memory");\n'
            )
        out.append(t[pos:])
        t = "".join(out)
    if src:
        n0 = t.count("state + read_rows_base")
        assert n0 == 32, n0
        t = t.replace("state + read_rows_base", "state_src + read_rows_base")
        t = t.replace(
            "long long out_stride_p0, long long out_stride_p1, long long out_stride_p2) {",
            "long long out_stride_p0, long long out_stride_p1, long long out_stride_p2, float* __restrict__ state_src) {",
            1,
        )
        assert "state_src) {" in t
    if inplace:
        # In-place commit: the LAST token's snapshot goes to the live pool slot it was seeded from
        # (every thread stores exactly the elements it loaded, and all loads precede the token
        # loop), so the post-verify commit only restores rejected rows.
        assert vec and src
        a = "long long snap_base = (long long)safe_slot * state_stride_p0 + head_rows_off;"
        assert t.count(a) == 1, t.count(a)
        t = t.replace(
            a,
            a
            + " float* st_w = state; if (t_1 == num_tokens - 1) { st_w = state_src;"
            + " snap_base = read_rows_base; snap_valid = 1; }",
        )
    return t


def _load(vec, src, inplace=False):
    key = (vec, src, inplace)
    if key in _MODS:
        return _MODS[key]
    src_path = _src_path()
    text = open(src_path).read()
    t = patch(text, vec, src, inplace)
    h = hashlib.md5(t.encode()).hexdigest()[:12]
    d = os.environ.get("SGLANG_NS_GDP_VERIFY_CACHE", "/tmp/sglang_gdp_verify_kernel")
    os.makedirs(d, exist_ok=True)
    cu = f"{d}/cake_verify_{h}.cu"
    cubin = f"{d}/cake_verify_{h}.cubin"
    with open(d + "/.lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(cubin):
            open(cu, "w").write(t)
            subprocess.check_call(
                [
                    "nvcc",
                    "-std=c++17",
                    "-O3",
                    "-DNDEBUG",
                    "--expt-relaxed-constexpr",
                    "-gencode=arch=compute_100a,code=sm_100a",
                    "-cubin",
                    cu,
                    "-o",
                    cubin + ".tmp",
                ]
            )
            os.replace(cubin + ".tmp", cubin)
    mod = ctypes.c_void_p()
    fn = ctypes.c_void_p()
    c = _drv()
    assert c.cuModuleLoad(ctypes.byref(mod), cubin.encode()) == 0
    assert (
        c.cuModuleGetFunction(ctypes.byref(fn), mod, _kernel_name(src_path).encode())
        == 0
    )
    assert (
        c.cuFuncSetAttribute(fn, 8, 45440) == 0
    )  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    _MODS[key] = (mod, fn)
    return _MODS[key]


class _Divmod(ctypes.Structure):
    _fields_ = [
        ("divisor", ctypes.c_int32),
        ("multiplier", ctypes.c_uint32),
        ("shift_right", ctypes.c_uint32),
    ]


def _fastdivmod(d):  # = MakeFastDivmod in cake's binding
    if d == 1:
        return _Divmod(1, 0, 0)
    lg = (d - 1).bit_length()
    return _Divmod(d, (((1 << (31 + lg)) + d - 1) // d) & 0xFFFFFFFF, lg - 1)


def cake_verify(
    q,
    k,
    v,
    state,
    A_log,
    a,
    dt_bias,
    b,
    out,
    read_idx,
    scatter_idx,
    scale,
    vec=True,
    state_src=None,
    inplace=False,
):
    """q [B,T,H,128] k [B,T,3,H,128] v [B,T,3,H,64] bf16 (dense last dim), state = scratch pool [P,H,64,128] fp32,
    read_idx [B] int32 (slots of state_src if given else of state), scatter_idx [B,T] int32, out [B,T,H,64] bf16 (zeroed)."""
    mod, fn = _load(vec, True, inplace)
    B, T, H = q.shape[0], q.shape[1], q.shape[2]
    k, v, b = (
        k.flatten(1, 2),
        v.flatten(1, 2),
        b.flatten(1, 2),
    )  # as the flashinfer wrapper does: strides are (batch, step, head)
    src = state if state_src is None else state_src
    pool = max(state.shape[0], src.shape[0])

    def ptr(x):
        return ctypes.c_void_p(x.data_ptr())

    args = [
        ptr(q),
        ptr(k),
        ptr(v),
        ptr(state),
        ptr(A_log),
        ptr(a),
        ptr(dt_bias),
        ptr(b),
        ptr(out),
        ptr(read_idx),
        ptr(read_idx),
        ptr(scatter_idx),
        _heads(H),
        ctypes.c_int32(T),
        ctypes.c_float(scale),
        ctypes.c_int32(0),
        ctypes.c_int32(1),
        ctypes.c_int64(pool),
        ctypes.c_int64(state.stride(1)),
        ctypes.c_int64(state.stride(2)),
        ctypes.c_int64(state.stride(0)),
        *[
            ctypes.c_int64(x)
            for x in (
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                b.stride(0),
                b.stride(1),
                b.stride(2),
                q.stride(0),
                q.stride(1),
                q.stride(2),
                a.stride(0),
                a.stride(1),
                a.stride(2),
                scatter_idx.stride(0),
                scatter_idx.stride(1),
                out.stride(0),
                out.stride(1),
                out.stride(2),
            )
        ],
        ptr(src),
    ]
    arr = (ctypes.c_void_p * len(args))(
        *[ctypes.cast(ctypes.pointer(x), ctypes.c_void_p) for x in args]
    )
    st = torch.cuda.current_stream().cuda_stream
    r = _drv().cuLaunchKernel(
        fn, B * H, 1, 1, 64, 1, 1, 45440, ctypes.c_void_p(st), arr, None
    )
    assert r == 0, r


_HEADS = {}


def _heads(H):
    if H not in _HEADS:
        _HEADS[H] = _fastdivmod(H)
    return _HEADS[H]
