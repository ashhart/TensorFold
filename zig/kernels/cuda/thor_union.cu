// Thor (sm_110) union pre-pass for the FA4 union forward (s34 design, THOR-FA4-UNION; extended to full 262,144-key
// context in Phase 3 via MW=2048 bitmap words / 4 words per thread, 44.7 KB static SMEM). From thor_select's per-row
// key lists (IDS / NKR / SPR, exactly what tf_thor_attn reads), each group of GR = 10 consecutive prompt rows gets:
// the sorted union of its rows' 4-key blocks (page_table; K/V viewed as [keys / 4][4][HK][256]), seqused_k = 4 x the
// union's blocks, cu_seqlens_q in GR-row steps, and per row one bit a union key.

#include <stdint.h>

namespace thor_union {

constexpr int GR = 10;         // rows a group (pack_gqa: 12 query heads x 10 rows = 120 of a 128-row tile)
constexpr int T = 512;         // threads a CTA
constexpr int WPT = 4;         // bitmap words per thread
constexpr int MW = T * WPT;    // 2,048 bitmap words = 65,536 blocks = 262,144 keys (full 262k context!)
constexpr int UMAX = 5136;     // union blocks a group at most: GR x (512 + 1), rounded up to 16
constexpr int BW = UMAX / 8;   // bit words a row (4 keys a block, 32 keys a word)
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
    // 1. the union's blocks: a sparse row's blocks start at every 4th list entry (whole blocks, then the tail at TOP x 4)
    for (int j = 0; j < nr; ++j) {
        const int r = r0 + j;
        if (SPR[r]) {
            const int n = NKR[r];
            const int* id = IDS + static_cast<long long>(r) * idw;
            for (int i = 4 * tid; i < n; i += 4 * T) {
                const int b = __ldg(id + i) >> 2;
                atomicOr(&bm[b >> 5], 1u << (b & 31));
            }
        } else {
            const int nb = (p0 + r + 1 + 3) >> 2;  // blocks holding keys 0 .. p0 + r
            for (int w = tid; w < MW; w += T) {
                if (32 * w < nb) atomicOr(&bm[w], nb - 32 * w >= 32 ? FULL : (1u << (nb - 32 * w)) - 1u);
            }
        }
    }
    __syncthreads();
    // 2. the union in block order: exclusive prefix of the words' counts (4 contiguous words per thread), then blocks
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
    const int excl = x - c + (wp ? wsum[wp - 1] : 0), U = wsum[T / 32 - 1];
    int* const pt = PT + static_cast<long long>(g) * UMAX;
    int run = excl;
#pragma unroll
    for (int u = 0; u < WPT; ++u) {
        pre[w0 + u] = run;
        uint32_t m = mws[u];
        int k = run;
        while (m) {
            pt[k++] = 32 * (w0 + u) + __ffs(m) - 1;
            m &= m - 1;
        }
        run += cs[u];
    }
    const int pad = min(UMAX, ((U + 31) & ~31) + 32);
    for (int k = U + tid; k < pad; k += T) pt[k] = 0;
    __syncthreads();
    // 3. each row's bits over the union's keys
    for (int j = 0; j < nr; ++j) {
        const int r = r0 + j;
        if (SPR[r]) {
            const int n = NKR[r];
            const int* id = IDS + static_cast<long long>(r) * idw;
            for (int i = tid; i < n; i += T) {
                const int k = __ldg(id + i), b = k >> 2, w = b >> 5;
                const int u = 4 * (pre[w] + __popc(bm[w] & ((1u << (b & 31)) - 1u))) + (k & 3);
                atomicOr(&rb[j][u >> 5], 1u << (u & 31));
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
    // 4. out: the words a 128-key tile past the union can read (the rest are never read), seqused_k, cu_seqlens_q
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

// tf_thor_union: grid (ceil(rows / 10)), 512 threads, static shared memory only (44.7 KB). PT [groups][5136],
// SEQK [groups], CUQ [groups + 1], BITS uint32 [groups][11][642]; rows <= 262,144 keys past POS0.
extern "C" __global__ void __launch_bounds__(512)
    tf_thor_union(const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                  const int* __restrict__ POS0, int rows, int idw, int* __restrict__ PT, int* __restrict__ SEQK,
                  int* __restrict__ CUQ, uint32_t* __restrict__ BITS) {
    thor_union::group(IDS, NKR, SPR, POS0, rows, idw, PT, SEQK, CUQ, BITS);
}
