// Flash Next's two-stage language head (cuda_head2.zig): an affine4 copy of lm_head ranks the vocabulary, then only the
// columns its error bound cannot rule out are scored on the BF16 head with the BF16 head's own bits.
//
// The BF16 head (qmmf_kernel<BF16, BM, 64, ...> at one K slice) gives column c of row r as one chain of
// mma.m16n8k16 over K in k16 order from +0, times `scale`, rounded to bf16. An output element of an mma depends only on
// its row of A and its column of B, so the same chain over a gathered column gives the same bits (fn_head2_exact).
//
// Bound: for every column, true <= ub = y4 + |y4| / 256 + c[col] * |h|, with c from the load (cuda_head2.zig). A row's
// seeds (its top-k by y4) are scored exactly; thr is the bf16 step below the smallest. A column with ub < thr has an exact
// bf16 value below every seed's, so the row's argmax and top-k (ties by lowest column) are among the columns kept.
// Kept columns get their exact values, every other one -inf; more than `cap` kept: the row's flag, then the full row.

#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>

namespace fn_head2 {

__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1));
}

// The BF16 head's value of `col` for the row `h` (all 16 A rows the same): lane (g, t) loads column cols[g]'s B pairs;
// lanes 0..3 return columns 2t and 2t + 1 in v0, v1. K % 64 == 0; w is the packed head (qmmf.zig packBf16).
__device__ __forceinline__ void exact8(const uint32_t* __restrict__ h, const uint2* __restrict__ w, int K, int col,
                                       int lane, float& v0, float& v1) {
    const int t = lane & 3, KG = K / 64;
    const uint2* wc = w + static_cast<size_t>(col / 64) * KG * 1024 + ((col % 64) / 8) * 128 + (col % 8) * 4 + t;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 8
    for (int s = 0; s < K / 16; ++s) {
        const int g = s >> 2, kt = s & 3;
        const uint2 b = wc[static_cast<size_t>(g) * 1024 + kt * 32];
        const uint32_t a0 = h[s * 8 + t], a2 = h[s * 8 + 4 + t];
        mma(d, a0, a2, b.x, b.y);
    }
    v0 = d[0];
    v1 = d[1];
}

__device__ __forceinline__ float bf(unsigned short u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

// The next bf16 value below v (v finite), as a float.
__device__ __forceinline__ float below(float v) {
    const uint32_t u = __float_as_uint(v) >> 16;
    uint32_t p;
    if ((u & 0x7fffu) == 0) p = 0x8001u;                 // +-0: the smallest negative subnormal
    else if (u & 0x8000u) p = u + 1;                     // negative: larger magnitude
    else p = u - 1;
    return __uint_as_float(p << 16);
}

}  // namespace fn_head2

// Program (row), 256 threads: |h| for row r (rounded up), its k seeds (fn_row_topk columns of y4) scored exactly,
// thr[r] = the bf16 step below the smallest seed (-inf if any seed is not finite); count[r] and flag[r] cleared.
extern "C" __global__ void __launch_bounds__(256) fn_head2_seed(const __nv_bfloat16* __restrict__ x, int ldx,
                                                                const unsigned char* __restrict__ w, int K, float scale,
                                                                const int* __restrict__ seeds, int k,
                                                                float* __restrict__ hn, float* __restrict__ thr,
                                                                int* __restrict__ count, int* __restrict__ flag) {
    using namespace fn_head2;
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * ldx;
    float ss = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        const float v = __bfloat162float(xr[i]);
        ss = fmaf(v, v, ss);
    }
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float part[8];
    __shared__ float low[8];
    if (lane == 0) part[warp] = ss;
    // warp j scores seeds 8j .. 8j + 7 (a short last group repeats its last seed)
    float mine = CUDART_INF_F;
    if (warp * 8 < k) {
        const int g = lane >> 2, t = lane & 3;
        const int col = seeds[r * k + min(warp * 8 + g, k - 1)];
        const bool bad_seed = __any_sync(0xffffffffu, col < 0);
        if (bad_seed) {
            mine = -CUDART_INF_F;
        } else {
            float v0, v1;
            exact8(reinterpret_cast<const uint32_t*>(xr), reinterpret_cast<const uint2*>(w), K, col, lane, v0, v1);
            if (lane < 4) {
                const float e0 = __bfloat162float(__float2bfloat16_rn(v0 * scale));
                const float e1 = __bfloat162float(__float2bfloat16_rn(v1 * scale));
                const bool ok0 = warp * 8 + 2 * t < k, ok1 = warp * 8 + 2 * t + 1 < k;
                if (ok0) mine = isfinite(e0) ? fminf(mine, e0) : -CUDART_INF_F;
                if (ok1) mine = isfinite(e1) ? fminf(mine, e1) : -CUDART_INF_F;
            }
        }
    }
    for (int o = 16; o; o >>= 1) mine = fminf(mine, __shfl_xor_sync(0xffffffffu, mine, o));
    if (lane == 0) low[warp] = mine;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f, m = CUDART_INF_F;
        for (int i = 0; i < 8; ++i) {
            s += part[i];
            m = fminf(m, low[i]);
        }
        hn[r] = sqrtf(s) * (1.0f + 1.0f / 1024.0f);
        thr[r] = isfinite(m) ? below(m) : -CUDART_INF_F;
        count[r] = 0;
        flag[r] = 0;
    }
}

// Grid (V / 2048 rounded up, rows), 256 threads of 8 columns: every column whose bound reaches thr[r] goes to the row's
// list (cap at most, more: flag[r]); every column of y (y4 on entry, the scores row after) becomes -inf.
extern "C" __global__ void __launch_bounds__(256) fn_head2_pick(__nv_bfloat16* __restrict__ y, int V,
                                                                const float* __restrict__ c, const float* __restrict__ hn,
                                                                const float* __restrict__ thr, int* __restrict__ cand,
                                                                int cap, int* __restrict__ count,
                                                                int* __restrict__ flag) {
    using namespace fn_head2;
    const int r = blockIdx.y;
    const int i0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const float n = hn[r], th = thr[r];
    __nv_bfloat16* yr = y + static_cast<size_t>(r) * V;
    if (i0 >= V) return;
    uint4 raw = *reinterpret_cast<const uint4*>(yr + i0);
    const unsigned short* q = reinterpret_cast<const unsigned short*>(&raw);
    const float4 c0 = *reinterpret_cast<const float4*>(c + i0), c1 = *reinterpret_cast<const float4*>(c + i0 + 4);
    const float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
    unsigned keep = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float v = bf(q[e]);
        const float slack = fmaf(cs[e], n, fabsf(v) * (1.0f / 256.0f));
        const float ub = v + slack * (1.0f + 1.0f / 65536.0f);
        // a non-finite approximation (or bound) is always kept
        if (!(ub < th)) keep |= 1u << e;
    }
    const int mine = __popc(keep);
    const unsigned lanes = __activemask();
    const int lane = threadIdx.x & 31;
    int pre = mine;
    for (int o = 1; o < 32; o <<= 1) {
        const int up = __shfl_up_sync(lanes, pre, o);
        if (lane >= o) pre += up;
    }
    const int total = __shfl_sync(lanes, pre, 31 - __clz(lanes));
    int base = 0;
    const int leader = __ffs(lanes) - 1;
    if (lane == leader && total > 0) base = atomicAdd(count + r, total);
    base = __shfl_sync(lanes, base, leader);
    int at = base + pre - mine;
    if (total > 0 && base + total > cap && lane == leader) flag[r] = 1;
#pragma unroll
    for (int e = 0; e < 8; ++e)
        if (keep & (1u << e)) {
            if (at < cap) cand[static_cast<size_t>(r) * cap + at] = i0 + e;
            ++at;
        }
    const uint4 ninf = make_uint4(0xff80ff80u, 0xff80ff80u, 0xff80ff80u, 0xff80ff80u);
    *reinterpret_cast<uint4*>(yr + i0) = ninf;
}

// Persistent warps over every row's listed columns (eight a warp, rows' chunks end to end): each scored exactly into y.
// A flagged row is left to fn_head2_full.
extern "C" __global__ void __launch_bounds__(256) fn_head2_exact(const __nv_bfloat16* __restrict__ x, int ldx,
                                                                 const unsigned char* __restrict__ w, int K, float scale,
                                                                 const int* __restrict__ cand, int cap,
                                                                 const int* __restrict__ count,
                                                                 const int* __restrict__ flag, int rows,
                                                                 __nv_bfloat16* __restrict__ y, int V) {
    using namespace fn_head2;
    const int lane = threadIdx.x & 31;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nw = (gridDim.x * blockDim.x) >> 5;
    const int g = lane >> 2, t = lane & 3;
    // rows <= 64: lane l holds rows l and l + 32's chunk counts, a warp scan gives each row's first chunk
    int c0 = 0, c1 = 0;
    if (lane < rows && !flag[lane]) c0 = (min(count[lane], cap) + 7) / 8;
    if (lane + 32 < rows && !flag[lane + 32]) c1 = (min(count[lane + 32], cap) + 7) / 8;
    int s0 = c0, s1 = c1;
    for (int o = 1; o < 32; o <<= 1) {
        const int u0 = __shfl_up_sync(0xffffffffu, s0, o), u1 = __shfl_up_sync(0xffffffffu, s1, o);
        if (lane >= o) {
            s0 += u0;
            s1 += u1;
        }
    }
    const int tot0 = __shfl_sync(0xffffffffu, s0, 31);
    s1 += tot0;
    const int total = __shfl_sync(0xffffffffu, s1, 31);
    // inclusive ends of each row's chunks: row r ends at end(r)
    for (int ch = gw; ch < total; ch += nw) {
        // the row: the first whose inclusive end passes ch
        const unsigned b0 = __ballot_sync(0xffffffffu, s0 > ch), b1 = __ballot_sync(0xffffffffu, s1 > ch);
        const int r = b0 ? __ffs(b0) - 1 : 32 + __ffs(b1) - 1;
        const int end = r < 32 ? __shfl_sync(0xffffffffu, s0, r) : __shfl_sync(0xffffffffu, s1, r - 32);
        const int cnt = r < 32 ? __shfl_sync(0xffffffffu, c0, r) : __shfl_sync(0xffffffffu, c1, r - 32);
        const int local = ch - (end - cnt);
        const int n = min(count[r], cap);
        const int* cr = cand + static_cast<size_t>(r) * cap;
        const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r) * ldx);
        const int col = cr[min(local * 8 + g, n - 1)];
        float v0, v1;
        exact8(xr, reinterpret_cast<const uint2*>(w), K, col, lane, v0, v1);
        if (lane < 4) {
            const int j0 = local * 8 + 2 * t, j1 = j0 + 1;
            if (j0 < n) y[static_cast<size_t>(r) * V + cr[j0]] = __float2bfloat16_rn(v0 * scale);
            if (j1 < n) y[static_cast<size_t>(r) * V + cr[j1]] = __float2bfloat16_rn(v1 * scale);
        }
    }
}

// Grid (V / 2048 rounded up, rows), 256 threads of 8 columns: each row's best y4 column (ties: lowest) into key[r]
// as order << 32 | ~column by atomicMax (key cleared before); seeds[r] = its column after fn_head2_argmax_done.
extern "C" __global__ void __launch_bounds__(256) fn_head2_argmax(const __nv_bfloat16* __restrict__ y, int V,
                                                                  unsigned long long* __restrict__ key) {
    const int r = blockIdx.y, i0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    unsigned long long best = 0;
    if (i0 < V) {
        const uint4 raw = *reinterpret_cast<const uint4*>(y + static_cast<size_t>(r) * V + i0);
        const unsigned short* q = reinterpret_cast<const unsigned short*>(&raw);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            unsigned int u = q[e];
            if (u == 0x8000u) u = 0;
            // NaN sorts above +inf (kept as the seed: its exact value fails the seed's finite test, the row goes full)
            const unsigned int ord = (u & 0x8000u) ? (~u & 0xFFFFu) : (u | 0x8000u);
            const unsigned long long k = (static_cast<unsigned long long>(ord) << 32) | (0xFFFFFFFFu - (i0 + e));
            best = k > best ? k : best;
        }
    }
    for (int o = 16; o; o >>= 1) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffu, best, o);
        best = other > best ? other : best;
    }
    __shared__ unsigned long long wb[8];
    if ((threadIdx.x & 31) == 0) wb[threadIdx.x >> 5] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 8; ++i) best = wb[i] > best ? wb[i] : best;
        if (best) atomicMax(key + r, best);
    }
}

// One thread a row: the argmax keys as seed columns (k = 1).
extern "C" __global__ void fn_head2_argmax_done(const unsigned long long* __restrict__ key, int rows,
                                                int* __restrict__ seeds) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) seeds[r] = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned int>(key[r] & 0xFFFFFFFFu));
}

// Persistent warps: a flagged row's every column scored exactly (the fallback); no flag: nothing.
extern "C" __global__ void __launch_bounds__(256) fn_head2_full(const __nv_bfloat16* __restrict__ x, int ldx,
                                                                const unsigned char* __restrict__ w, int K, float scale,
                                                                const int* __restrict__ flag, int rows,
                                                                __nv_bfloat16* __restrict__ y, int V) {
    using namespace fn_head2;
    const int lane = threadIdx.x & 31;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, nw = (gridDim.x * blockDim.x) >> 5;
    const int g = lane >> 2, t = lane & 3;
    for (int r = 0; r < rows; ++r) {
        if (!flag[r]) continue;
        const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(r) * ldx);
        for (int ch = gw; ch * 8 < V; ch += nw) {
            const int col = min(ch * 8 + g, V - 1);
            float v0, v1;
            exact8(xr, reinterpret_cast<const uint2*>(w), K, col, lane, v0, v1);
            if (lane < 4) {
                const int j0 = ch * 8 + 2 * t, j1 = j0 + 1;
                if (j0 < V) y[static_cast<size_t>(r) * V + j0] = __float2bfloat16_rn(v0 * scale);
                if (j1 < V) y[static_cast<size_t>(r) * V + j1] = __float2bfloat16_rn(v1 * scale);
            }
        }
    }
}

// One block: the pass's counters (TF_FLASHNEXT_HEAD2_STATS): rows, kept columns, flagged rows, passes, rows whose
// fn_row_best (ba, from the fast row) and the full head's (bb) differ, the largest kept count.
extern "C" __global__ void fn_head2_stats(const int* __restrict__ count, const int* __restrict__ flag, int rows,
                                          const float* __restrict__ ba, const float* __restrict__ bb,
                                          unsigned long long* __restrict__ stats) {
    if (threadIdx.x != 0) return;
    unsigned long long kept = 0, flagged = 0, differ = 0, top = stats[5];
    for (int r = 0; r < rows; ++r) {
        kept += count[r];
        flagged += flag[r] != 0;
        if (static_cast<unsigned long long>(count[r]) > top) top = count[r];
        if (ba && (__float_as_uint(ba[r * 4]) != __float_as_uint(bb[r * 4]) ||
                   __float_as_uint(ba[r * 4 + 2]) != __float_as_uint(bb[r * 4 + 2])))
            ++differ;
    }
    stats[0] += rows;
    stats[1] += kept;
    stats[2] += flagged;
    stats[3] += 1;
    stats[4] += differ;
    stats[5] = top;
}

// Group-64 row sums of x [rows, K] bf16 -> xs64 [rows, K / 64] fp32 in ascending 0..63 order (for affine8.cu Stage-1).
extern "C" __global__ void __launch_bounds__(64) fn_head2_xs64(const __nv_bfloat16* __restrict__ x, int ldx,
                                                               float* __restrict__ xs64, int rows, int K) {
    const int r = blockIdx.x, g = threadIdx.x, kg = K >> 6;
    if (r >= rows || g >= kg) return;
    const __nv_bfloat16* p = x + static_cast<size_t>(r) * ldx + g * 64;
    float s = 0.0f;
#pragma unroll 8
    for (int i = 0; i < 64; ++i) s += __bfloat162float(p[i]);
    xs64[static_cast<size_t>(r) * kg + g] = s;
}
