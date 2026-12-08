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
#include <cuda_fp8.h>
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

// Grid (gx, rows), 256 threads of 8 columns (grid-stride): each row's best y4 column (ties: lowest) into key[r]
// as order << 32 | ~column by atomicMax (key cleared before); seeds[r] = its column after fn_head2_argmax_done.
extern "C" __global__ void __launch_bounds__(256) fn_head2_argmax(const __nv_bfloat16* __restrict__ y, int V,
                                                                  unsigned long long* __restrict__ key) {
    const int r = blockIdx.y;
    const int step = static_cast<int>(gridDim.x * blockDim.x) * 8;
    const __nv_bfloat16* yr = y + static_cast<size_t>(r) * V;
    unsigned long long best = 0;
    for (int i0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) * 8; i0 < V; i0 += step) {
        const uint4 raw = *reinterpret_cast<const uint4*>(yr + i0);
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

namespace fn_head2 {

__device__ __forceinline__ size_t mx8_sf_off(long long row, int col, int cp) {
    return ((((size_t)(row >> 7) * (size_t)(cp >> 2) + (size_t)(col >> 2)) << 9) +
            ((size_t)(row & 31) << 4) + ((size_t)((row >> 5) & 3) << 2) + (size_t)(col & 3));
}

__device__ __forceinline__ float mx8_decode_byte(uint32_t code, float sc) {
    const uint32_t ex = (code >> 3) & 0xFu, man = code & 7u;
    float v;
    if (ex == 0u) {
        v = static_cast<float>(man) * (1.0f / 512.0f);
    } else {
        v = __uint_as_float(((ex + 120u) << 23) | (man << 20));
    }
    const float sv = (code & 0x80u) ? -v : v;
    return sv * sc;
}

}  // namespace fn_head2

// Quantize BF16 X [m, k] -> E4M3 out_q [m, k] + swizzled 128x4 UE8M0 out_sf (with padding rows [m, rp) set to 127),
// while computing sound per-row norms hn[r] = |x|_2*(1+2^-10) and en[r] = |x - x_hat|_2*(1+2^-10) and resetting count/flag.
extern "C" __global__ void __launch_bounds__(256) fn_head2_quant_mx8(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
    float* __restrict__ hn, float* __restrict__ en, int* __restrict__ count, int* __restrict__ flag,
    int m, int k, int ldx) {
    using namespace fn_head2;
    const long long row = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int k32 = k >> 5;
    const int cp = (k32 + 3) & ~3;
    if (row >= m) {
        for (int col = tid; col < k32; col += blockDim.x) {
            out_sf[mx8_sf_off(row, col, cp)] = static_cast<uint8_t>(127u);
        }
        return;
    }
    const int q = tid & 3;
    const int g0 = tid >> 2;
    const int ng_step = blockDim.x >> 2;
    float ss_x = 0.0f, ss_ex = 0.0f;
    for (int col = g0; col < k32; col += ng_step) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x + row * ldx + col * 32 + q * 8);
        float f[8];
        f[0] = __uint_as_float(raw.x << 16);        f[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        f[2] = __uint_as_float(raw.y << 16);        f[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        f[4] = __uint_as_float(raw.z << 16);        f[5] = __uint_as_float(raw.z & 0xFFFF0000u);
        f[6] = __uint_as_float(raw.w << 16);        f[7] = __uint_as_float(raw.w & 0xFFFF0000u);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                           fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        uint32_t e = 127u;
        float inv_scale = 1.0f;
        float sc_val = 1.0f;
        if (amax > 0.0f) {
            const float ratio = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
            if (e < 1u) e = 1u;
            if (e > 254u) e = 254u;
            inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
            sc_val = __uint_as_float(e << 23);
        }
        const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[0] * inv_scale, f[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[2] * inv_scale, f[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        const uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[4] * inv_scale, f[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        const uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[6] * inv_scale, f[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        const uint32_t w0 = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
        const uint32_t w1 = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
        *reinterpret_cast<uint2*>(out_q + row * k + col * 32 + q * 8) = make_uint2(w0, w1);
        if (q == 0) out_sf[mx8_sf_off(row, col, cp)] = static_cast<uint8_t>(e);
        const uint32_t bytes[8] = {
            w0 & 0xffu, (w0 >> 8) & 0xffu, (w0 >> 16) & 0xffu, w0 >> 24,
            w1 & 0xffu, (w1 >> 8) & 0xffu, (w1 >> 16) & 0xffu, w1 >> 24
        };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float xj = f[j];
            const float d = xj - mx8_decode_byte(bytes[j], sc_val);
            ss_x = fmaf(xj, xj, ss_x);
            ss_ex = fmaf(d, d, ss_ex);
        }
    }
    for (int o = 16; o; o >>= 1) {
        ss_x += __shfl_xor_sync(0xffffffffu, ss_x, o);
        ss_ex += __shfl_xor_sync(0xffffffffu, ss_ex, o);
    }
    __shared__ float px[8], pe[8];
    if (lane == 0) {
        px[warp] = ss_x;
        pe[warp] = ss_ex;
    }
    __syncthreads();
    if (tid == 0) {
        float sx = 0.0f, se = 0.0f;
        for (int i = 0; i < 8; ++i) {
            sx += px[i];
            se += pe[i];
        }
        hn[row] = sqrtf(sx) * (1.0f + 1.0f / 1024.0f);
        en[row] = sqrtf(se) * (1.0f + 1.0f / 1024.0f);
        if (count) count[row] = 0;
        if (flag) flag[row] = 0;
    }
}

// Greedy k=1 fused seed kernel: reads argmax keys[r] directly, resets keys[r]=0 for graph replay,
// optionally computes |h| when hn != nullptr, and computes exact BF16 seed score -> thr[r]; resets count[r]/flag[r].
extern "C" __global__ void __launch_bounds__(256) fn_head2_seed_k1(
    const __nv_bfloat16* __restrict__ x, int ldx, const unsigned char* __restrict__ w, int K, float scale,
    unsigned long long* __restrict__ keys, int* __restrict__ seeds_c, float* __restrict__ hn,
    float* __restrict__ thr, int* __restrict__ count, int* __restrict__ flag) {
    using namespace fn_head2;
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const unsigned long long kv = keys[r];
    __syncthreads();
    if (tid == 0) keys[r] = 0ull;
    const __nv_bfloat16* xr = x + static_cast<size_t>(r) * ldx;
    __shared__ float part[8];
    if (hn != nullptr) {
        float ss = 0.0f;
        for (int i = tid; i < K; i += blockDim.x) {
            const float v = __bfloat162float(xr[i]);
            ss = fmaf(v, v, ss);
        }
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) part[warp] = ss;
    }
    __shared__ float s_mine;
    if (warp == 0) {
        const int col = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned int>(kv & 0xFFFFFFFFu));
        float mine = -CUDART_INF_F;
        if (col >= 0) {
            float v0, v1;
            exact8(reinterpret_cast<const uint32_t*>(xr), reinterpret_cast<const uint2*>(w), K, col, lane, v0, v1);
            if (lane == 0) {
                const float e0 = __bfloat162float(__float2bfloat16_rn(v0 * scale));
                mine = isfinite(e0) ? e0 : -CUDART_INF_F;
            }
        }
        if (lane == 0) {
            s_mine = mine;
            if (seeds_c) seeds_c[r] = col;
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (hn != nullptr) {
            float s = 0.0f;
            for (int i = 0; i < 8; ++i) s += part[i];
            hn[r] = sqrtf(s) * (1.0f + 1.0f / 1024.0f);
        }
        const float m = s_mine;
        thr[r] = isfinite(m) ? below(m) : -CUDART_INF_F;
        count[r] = 0;
        flag[r] = 0;
    }
}

// Unified pick kernel supporting two-term MXFP8 bound (when c_w/en != nullptr) and optional clear_y=0 (when fn_head2_best follows).
extern "C" __global__ void __launch_bounds__(256) fn_head2_pick_ex(
    __nv_bfloat16* __restrict__ y, int V, const float* __restrict__ c, const float* __restrict__ c_w,
    const float* __restrict__ hn, const float* __restrict__ en, const float* __restrict__ thr,
    int* __restrict__ cand, int cap, int* __restrict__ count, int* __restrict__ flag, int clear_y) {
    using namespace fn_head2;
    const int r = blockIdx.y;
    const float n = hn[r], ne = en ? en[r] : 0.0f, th = thr[r];
    __nv_bfloat16* yr = y + static_cast<size_t>(r) * V;
    const int lane = threadIdx.x & 31;
    const int step = static_cast<int>(gridDim.x * blockDim.x) * 8;
    for (int i0 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x) * 8; i0 < V; i0 += step) {
        const uint4 raw = *reinterpret_cast<const uint4*>(yr + i0);
        const unsigned short* q = reinterpret_cast<const unsigned short*>(&raw);
        const float4 c0 = *reinterpret_cast<const float4*>(c + i0), c1 = *reinterpret_cast<const float4*>(c + i0 + 4);
        const float cs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        float cw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (c_w) {
            const float4 w0 = *reinterpret_cast<const float4*>(c_w + i0), w1 = *reinterpret_cast<const float4*>(c_w + i0 + 4);
            cw[0] = w0.x; cw[1] = w0.y; cw[2] = w0.z; cw[3] = w0.w;
            cw[4] = w1.x; cw[5] = w1.y; cw[6] = w1.z; cw[7] = w1.w;
        }
        unsigned keep = 0;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = bf(q[e]);
            const float base_err = c_w ? fmaf(cw[e], ne, cs[e] * n) : (cs[e] * n);
            const float slack = fmaf(fabsf(v), (1.0f / 256.0f), base_err) + 1e-36f;
            const float ub = v + slack * (1.0f + 1.0f / 65536.0f);
            if (!(ub < th)) keep |= 1u << e;
        }
        const int mine = __popc(keep);
        const unsigned lanes = __activemask();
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
        if (clear_y) {
            const uint4 ninf = make_uint4(0xff80ff80u, 0xff80ff80u, 0xff80ff80u, 0xff80ff80u);
            *reinterpret_cast<uint4*>(yr + i0) = ninf;
        }
    }
}

// Persistent warps for up to 256 rows per launch (eliminates 3x stage2 loop at C64).
extern "C" __global__ void __launch_bounds__(256) fn_head2_exact_ex(
    const __nv_bfloat16* __restrict__ x, int ldx, const unsigned char* __restrict__ w, int K, float scale,
    const int* __restrict__ cand, int cap, const int* __restrict__ count, const int* __restrict__ flag,
    int rows, __nv_bfloat16* __restrict__ y, int V) {
    using namespace fn_head2;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int gw = (blockIdx.x * blockDim.x + tid) >> 5, nw = (gridDim.x * blockDim.x) >> 5;
    const int g = lane >> 2, t = lane & 3;
    __shared__ int s_end[256];
    __shared__ int s_cnt[256];
    __shared__ int s_wtot[8];
    const int ci = (tid < rows && !flag[tid]) ? (min(count[tid], cap) + 7) / 8 : 0;
    if (tid < 256) s_cnt[tid] = ci;
    int pre = ci;
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, pre, o);
        if (lane >= o) pre += u;
    }
    if (lane == 31) s_wtot[warp] = pre;
    __syncthreads();
    if (warp == 0) {
        int wt = lane < 8 ? s_wtot[lane] : 0;
        int ws = wt;
        for (int o = 1; o < 8; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += u;
        }
        if (lane < 8) s_wtot[lane] = ws - wt;
    }
    __syncthreads();
    s_end[tid] = pre + s_wtot[warp];
    __syncthreads();
    const int total = rows > 0 ? s_end[rows - 1] : 0;
    for (int ch = gw; ch < total; ch += nw) {
        int lo = 0, hi = rows - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_end[mid] > ch) hi = mid;
            else lo = mid + 1;
        }
        const int r = lo;
        const int local = ch - (s_end[r] - s_cnt[r]);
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

// Fast-skipping fallback full scoring: returns immediately if no row in [0, rows) is flagged.
extern "C" __global__ void __launch_bounds__(256) fn_head2_full_ex(
    const __nv_bfloat16* __restrict__ x, int ldx, const unsigned char* __restrict__ w, int K, float scale,
    const int* __restrict__ flag, int rows, __nv_bfloat16* __restrict__ y, int V) {
    using namespace fn_head2;
    const int tid = threadIdx.x;
    __shared__ int any_flagged;
    if (tid == 0) any_flagged = 0;
    __syncthreads();
    if (tid < rows && flag[tid]) atomicExch(&any_flagged, 1);
    __syncthreads();
    if (!any_flagged) return;
    const int lane = tid & 31;
    const int gw = (blockIdx.x * blockDim.x + tid) >> 5, nw = (gridDim.x * blockDim.x) >> 5;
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

// Grid (rows, 1), Block (256, 1): reduces each row's exact scored candidates into best_out [rows, 4] fp32
// (identical format to fn_row_best: [top_val, lse, col_bits, 0]). Flagged rows scan full V.
extern "C" __global__ void __launch_bounds__(256) fn_head2_best(
    const __nv_bfloat16* __restrict__ y, int V, const int* __restrict__ cand, int cap,
    const int* __restrict__ count, const int* __restrict__ flag, float* __restrict__ best_out) {
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const __nv_bfloat16* yr = y + static_cast<size_t>(r) * V;
    const int flg = flag[r];
    const int n = flg ? V : min(count[r], cap);
    const int* cr = cand + static_cast<size_t>(r) * cap;
    float mv = -CUDART_INF_F;
    int mi = 0x7fffffff;
    for (int i = tid; i < n; i += blockDim.x) {
        const int col = flg ? i : cr[i];
        const float v = __bfloat162float(yr[col]);
        if (v > mv || (v == mv && col < mi)) {
            mv = v;
            mi = col;
        }
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) {
            mv = ov;
            mi = oi;
        }
    }
    __shared__ float sv[8], top_s;
    __shared__ int si[8], top_i;
    if (lane == 0) {
        sv[warp] = mv;
        si[warp] = mi;
    }
    __syncthreads();
    if (warp == 0) {
        float tv = lane < 8 ? sv[lane] : -CUDART_INF_F;
        int ti = lane < 8 ? si[lane] : 0x7fffffff;
        for (int o = 4; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, tv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, ti, o);
            if (ov > tv || (ov == tv && oi < ti)) {
                tv = ov;
                ti = oi;
            }
        }
        if (lane == 0) {
            top_s = tv;
            top_i = ti;
        }
    }
    __syncthreads();
    const float top = top_s;
    float sum = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const int col = flg ? i : cr[i];
        sum += expf(__bfloat162float(yr[col]) - top);
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) sv[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float s = lane < 8 ? sv[lane] : 0.0f;
        for (int o = 4; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) {
            best_out[r * 4 + 0] = top;
            best_out[r * 4 + 1] = top + logf(s);
            best_out[r * 4 + 2] = __int_as_float(top_i);
            best_out[r * 4 + 3] = 0.0f;
        }
    }
}
