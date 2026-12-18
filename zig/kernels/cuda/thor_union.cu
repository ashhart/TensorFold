// Thor (sm_110) exact 262K sparse block-union pre-pass for 10-row grouped attention tiles (44.7 KiB static SMEM).

#include <stdint.h>

namespace thor_union {

constexpr int GR = 10;
constexpr int T = 512;
constexpr int WPT = 4;
constexpr int MW = T * WPT;
constexpr int UMAX = 5136;
constexpr int BW = UMAX / 8;
constexpr unsigned FULL = 0xffffffffu;

__device__ __forceinline__ void group(const int* __restrict__ IDS, const int* __restrict__ NKR,
                                      const int* __restrict__ SPR, const int* __restrict__ POS0, int rows, int idw,
                                      int* __restrict__ PT, int* __restrict__ SEQK, int* __restrict__ CUQ,
                                      uint32_t* __restrict__ BITS) {
    __shared__ uint32_t bm[MW];
    __shared__ int pre[MW];
    __shared__ uint32_t rb[GR + 1][BW];
    __shared__ int wsum[T / 32];
    const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int r0 = g * GR, nr = min(GR, rows - r0), p0 = POS0[0];
#pragma unroll
    for (int u = 0; u < WPT; ++u) bm[tid + u * T] = 0u;
    for (int i = tid; i < (GR + 1) * BW; i += T) (&rb[0][0])[i] = 0u;
    __syncthreads();
    // 1. Collect every 4-key block used by any row in this group into the 65,536-block bitmap.
    for (int j = 0; j < nr; ++j) {
        const int r = r0 + j;
        if (SPR[r]) {
            const int n = NKR[r];
            const int* id = IDS + static_cast<long long>(r) * idw;
            for (int i = 4 * tid; i < n; i += 4 * T) {
                const int b = __ldg(id + i) >> 2;
                if (b >= 0 && b < MW * 32) atomicOr(&bm[b >> 5], 1u << (b & 31));
            }
        } else {
            const long long end_key = static_cast<long long>(p0) + r + 1;
            const int nb = end_key > 0 ? static_cast<int>(min(static_cast<long long>(MW * 32), (end_key + 3) >> 2)) : 0;
            for (int w = tid; w < MW; w += T) {
                if (32 * w < nb) atomicOr(&bm[w], nb - 32 * w >= 32 ? FULL : (1u << (nb - 32 * w)) - 1u);
            }
        }
    }
    __syncthreads();
    // 2. Compute exclusive prefix counts across the 2,048 bitmap words and emit the sorted page table.
    const int w0 = tid * WPT;
    uint32_t mws[WPT];
    int cs[WPT];
    int c = 0;
#pragma unroll
    for (int u = 0; u < WPT; ++u) {
        mws[u] = bm[w0 + u];
        cs[u] = __popc(mws[u]);
        c += cs[u];
    }
    int x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(FULL, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[wp] = x;
    __syncthreads();
    if (wp == 0) {
        int s = lane < T / 32 ? wsum[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(FULL, s, o);
            if (lane >= o) s += y;
        }
        if (lane < T / 32) wsum[lane] = s;
    }
    __syncthreads();
    const int excl = x - c + (wp ? wsum[wp - 1] : 0);
    const int total = wsum[T / 32 - 1];
    if (total > UMAX) {
        if (tid == 0) {
            SEQK[g] = -total;
            CUQ[g] = r0;
            if (r0 + nr == rows) CUQ[g + 1] = rows;
        }
        return;
    }
    const int U = total;
    int* const pt = PT + static_cast<long long>(g) * UMAX;
    int run = excl;
#pragma unroll
    for (int u = 0; u < WPT; ++u) {
        pre[w0 + u] = run;
        uint32_t m = mws[u];
        int k = run;
        while (m) {
            const int blk = 32 * (w0 + u) + __ffs(m) - 1;
            pt[k] = blk;
            ++k;
            m &= m - 1;
        }
        run += cs[u];
    }
    const int pad = min(UMAX, ((U + 31) & ~31) + 32);
    for (int k = U + tid; k < pad; k += T) pt[k] = 0;
    __syncthreads();
    // 3. Emit each row's per-key membership bitmap over the sorted union keys.
    for (int j = 0; j < nr; ++j) {
        const int r = r0 + j;
        if (SPR[r]) {
            const int n = NKR[r];
            const int* id = IDS + static_cast<long long>(r) * idw;
            for (int i = tid; i < n; i += T) {
                const int k = __ldg(id + i), b = k >> 2, w = b >> 5;
                if (b >= 0 && w < MW) {
                    const int rank = pre[w] + __popc(bm[w] & ((1u << (b & 31)) - 1u));
                    if (rank < U) {
                        const int u = 4 * rank + (k & 3);
                        atomicOr(&rb[j][u >> 5], 1u << (u & 31));
                    }
                }
            }
        } else {
            const int last = p0 + r;
            for (int s = tid; s < U; s += T) {
                const int kmax = last - 4 * pt[s];
                if (kmax >= 0) atomicOr(&rb[j][s >> 3], ((1u << min(4, kmax + 1)) - 1u) << (4 * (s & 7)));
            }
        }
    }
    __syncthreads();
    // 4. Write active bit words (including the zero sentinel row), union key count, and group row offsets.
    const int words = min(BW, ((4 * U + 127) >> 5) + 4);
    uint32_t* const out = BITS + static_cast<long long>(g) * (GR + 1) * BW;
    for (int i = tid; i < (GR + 1) * words; i += T) {
        const int j = i / words, w = i - j * words;
        out[j * BW + w] = rb[j][w];
    }
    if (tid == 0) {
        SEQK[g] = 4 * U;
        CUQ[g] = r0;
        if (r0 + nr == rows) CUQ[g + 1] = rows;
    }
}

}  // namespace thor_union

// Grid (ceil(rows / 10)), 512 threads, static SMEM only (44.7 KiB), up to 262,144 keys past POS0.
extern "C" __global__ void __launch_bounds__(512)
    tf_thor_union(const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                  const int* __restrict__ POS0, int rows, int idw, int* __restrict__ PT, int* __restrict__ SEQK,
                  int* __restrict__ CUQ, uint32_t* __restrict__ BITS) {
    thor_union::group(IDS, NKR, SPR, POS0, rows, idw, PT, SEQK, CUQ, BITS);
}
