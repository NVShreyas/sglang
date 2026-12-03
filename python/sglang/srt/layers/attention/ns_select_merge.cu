// Fused  wait-for-peers + merge top-K (NC candidates -> K) + candidate->KV slot map + compaction.
// One CTA per row. Replaces _wait_all_kernel + 2x cluster top-k launches + _final_map_kernel of the
// sharded decode select (sdsa_decode_select.ShardedIndexer.select).
//
// Selection is an exact radix select over the order-preserving u32 key of the fp32 candidate score:
// all keys > T are taken, then the first (K - #gt) keys == T in candidate-index order (deterministic,
// identical on every rank). Invalid candidates (pos < 0) are dropped AFTER selection and the valid ones
// compacted to the front in candidate order, -1 padded: same contract as _final_map_kernel.
#include <cstdint>
#include <cuda_runtime.h>

constexpr int NT = 512;        // threads per CTA
constexpr int NC = 8192;       // candidates per row (4 ranks x 2048)
constexpr int EPT = NC / NT;   // 16 per thread, contiguous
constexpr int K = 2048;

__device__ __forceinline__ uint32_t f2key(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }

__device__ __forceinline__ void wait_flag(int* p) {
  int t;
  do {
    asm volatile("atom.global.sys.acquire.cas.b32 %0, [%1], 1, 0;" : "=r"(t) : "l"(p) : "memory");
  } while (t != 1);
}

// Block-wide exclusive prefix sum of one int per thread; returns total in *total.
__device__ __forceinline__ int block_excl_scan(int v, int* wsum /*[NT/32]*/, int* total) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  int x = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[w] = x;
  __syncthreads();
  int base = 0, tot = 0;
#pragma unroll
  for (int i = 0; i < NT / 32; i++) {
    int s = wsum[i];
    if (i < w) base += s;
    tot += s;
  }
  *total = tot;
  __syncthreads();  // wsum reusable by the caller afterwards
  return base + x - v;
}

template <bool STORE, bool WAIT>
__global__ void __launch_bounds__(NT)
    merge_map_kernel(const uint32_t* __restrict__ cs, const int* __restrict__ cp, int* flags, int nr,
                     const int* __restrict__ table, const int* __restrict__ off, int* __restrict__ out) {
  __shared__ int hist[256];
  __shared__ int wsum[NT / 32];
  __shared__ int s_digit, s_need;

  const int row = blockIdx.x, tid = threadIdx.x;
  if (WAIT) {
    if (tid < nr) wait_flag(flags + row * nr + tid);
    __syncthreads();
  }
  uint32_t key[EPT];
  int pos[EPT];
  {
    const uint4* s4 = reinterpret_cast<const uint4*>(cs + (size_t)row * NC + tid * EPT);
    const int4* p4 = reinterpret_cast<const int4*>(cp + (size_t)row * NC + tid * EPT);
#pragma unroll
    for (int i = 0; i < EPT / 4; i++) {
      uint4 a = __ldcg(s4 + i);
      int4 b = __ldcg(p4 + i);
      key[4 * i + 0] = f2key(a.x); key[4 * i + 1] = f2key(a.y);
      key[4 * i + 2] = f2key(a.z); key[4 * i + 3] = f2key(a.w);
      pos[4 * i + 0] = b.x; pos[4 * i + 1] = b.y; pos[4 * i + 2] = b.z; pos[4 * i + 3] = b.w;
    }
  }

  // ---- radix select of the K-th largest key: 4 passes x 8 bits ----
  uint32_t prefix = 0, pmask = 0;
  int need = K;  // how many of the elements matching `prefix` are still to be taken
  for (int pass = 0; pass < 4; pass++) {
    const int shift = 24 - 8 * pass;
    if (tid < 256) hist[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < EPT; i++)
      if ((key[i] & pmask) == prefix) atomicAdd(&hist[(key[i] >> shift) & 255], 1);
    __syncthreads();
    // suffix (descending digit) scan over 256 bins by warp 0..7 (thread d holds bin d)
    int h = 0, sfx = 0;
    if (tid < 256) {
      h = hist[tid];
      // inclusive suffix sum within the CTA over bins >= tid: do a reversed warp scan + warp totals
      const int lane = tid & 31, w = tid >> 5;
      int x = h;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_down_sync(0xffffffffu, x, o);
        if (lane + o < 32) x += y;
      }
      if (lane == 0) wsum[w] = x;
      sfx = x;
    }
    __syncthreads();
    if (tid < 256) {
      const int w = tid >> 5;
      for (int i = w + 1; i < 8; i++) sfx += wsum[i];
      // bin d is the pivot digit iff S[d] >= need and S[d+1] < need; S[d+1] = sfx - h
      if (sfx >= need && sfx - h < need) {
        s_digit = tid;
        s_need = need - (sfx - h);
      }
    }
    __syncthreads();
    prefix |= (uint32_t)s_digit << shift;
    pmask |= 255u << shift;
    need = s_need;
    __syncthreads();  // s_* / hist / wsum reuse
  }
  // threshold T = prefix; `need` elements equal to T are taken, everything > T is taken.

  // ---- select ties in candidate order, then compact valid ones in candidate order ----
  int ceq = 0;
#pragma unroll
  for (int i = 0; i < EPT; i++) ceq += (key[i] == prefix);
  int tot_eq;
  int eq_base = block_excl_scan(ceq, wsum, &tot_eq);
  int sel[EPT];
  int cnt = 0;
  {
    int r = eq_base;
#pragma unroll
    for (int i = 0; i < EPT; i++) {
      bool is_eq = key[i] == prefix;
      bool s = (key[i] > prefix) || (is_eq && r < need);
      r += is_eq;
      s = s && (pos[i] >= 0);
      sel[i] = s;
      cnt += s;
    }
  }
  int total;
  int base = block_excl_scan(cnt, wsum, &total);
  int* orow = out + (size_t)row * K;
  int o = base;
  const int offrow = STORE ? 0 : off[row];
#pragma unroll
  for (int i = 0; i < EPT; i++) {
    if (sel[i]) {
      int v = STORE ? pos[i] : __ldg(table + offrow + pos[i]);
      orow[o++] = v;
    }
  }
  for (int j = total + tid; j < K; j += NT) orow[j] = -1;
}

extern "C" int ns_select_merge_map(const void* cs, const void* cp, void* flags, int nr, const void* table,
                               const void* off, void* out, int rows, int store, int wait, void* stream) {
  dim3 g(rows), b(NT);
  cudaStream_t s = (cudaStream_t)stream;
#define L(ST, WA)                                                                                         \
  merge_map_kernel<ST, WA><<<g, b, 0, s>>>((const uint32_t*)cs, (const int*)cp, (int*)flags, nr,          \
                                           (const int*)table, (const int*)off, (int*)out)
  if (store) { if (wait) L(true, true); else L(true, false); }
  else       { if (wait) L(false, true); else L(false, false); }
#undef L
  return (int)cudaGetLastError();
}
