// Flash Next's hyper-connection and n-gram glue: each row's own fixed-order fp32 sums, IEEE division and square root.

// glue.py and qmm.py's arithmetic and bf16 rounding points, the 4-bit dots on mma tiles with K in ascending order.

#include <cuda_bf16.h>
#include <stdint.h>

#include "common/fold.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

using namespace tf_glue;

namespace fn_hc {

constexpr int TILE_N = 64; // columns a stored weight tile holds ([N/64][K/32][64][4] words)

__device__ __forceinline__ float bsig(float x) { return rbf(tf_sigmoid(x)); }
__device__ __forceinline__ float bsilu(float x) { return rbf(tf_silu(x)); }

// bf16x2 of nibbles i (low half) and i + 1 (high half) of an MLX word: the integers 0..15, exact.
__device__ __forceinline__ uint32_t nibbles(uint32_t w, int i) {
    const float lo = static_cast<float>((w >> (4 * i)) & 0xFu), hi = static_cast<float>((w >> (4 * i + 4)) & 0xFu);
    return (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
}

// A [16, 32] bf16 tile at `x` (row stride `ld` elements) as the two k16 steps' A fragments.
__device__ __forceinline__ void a_frags(const __nv_bfloat16* x, int ld, uint32_t (&a)[2][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const __nv_bfloat16* p = x + 16 * s + 2 * t;
        a[s][0] = *reinterpret_cast<const uint32_t*>(p + g * ld);
        a[s][1] = *reinterpret_cast<const uint32_t*>(p + (g + 8) * ld);
        a[s][2] = *reinterpret_cast<const uint32_t*>(p + g * ld + 8);
        a[s][3] = *reinterpret_cast<const uint32_t*>(p + (g + 8) * ld + 8);
    }
}

// p = x[16, 32] . q[32, 8]: one column's four words (32 nibbles), two chained k16 steps from zero.
__device__ __forceinline__ void group_dot(float (&p)[4], const uint32_t (&a)[2][4], uint4 words) {
    const int t = (threadIdx.x & 31) & 3;
    qmm_frag::mma0(p, a[0], nibbles(words.x, 2 * t), nibbles(words.y, 2 * t));
    qmm_frag::mma(p, a[1], nibbles(words.z, 2 * t), nibbles(words.w, 2 * t));
}

// A block's fixed-order sum: each warp's butterfly, then the warps' sums in warp order.
using tf_common::block_sum_serial;

}  // namespace fn_hc

using namespace fn_hc;

// glue._hc_writeback, program (row, 256 columns): MODE 0 sums only, 2 MoE slots (fp32 y and weights), 4 K slices.
template <int MODE>
__device__ __forceinline__ void hc_writeback(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                             const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                             const float* __restrict__ Y, const float* __restrict__ WTS, long long RS, int D,
                                             int S, int TOPK, int SLOTS, int WORLD) {
    constexpr int MAXS = 8;
    __shared__ float red[8][MAXS];
    const int r = blockIdx.x, c = blockIdx.y, nc = D / 256;
    const int d = c * 256 + threadIdx.x;
    float branch = 0.0f;
    if constexpr (MODE == 4) {
        float acc = BR[static_cast<long long>(r) * D + d];
        for (int k = 1; k < WORLD; ++k) acc = __fadd_rn(acc, BR[k * RS + static_cast<long long>(r) * D + d]);
        branch = rbf(acc);
    } else if constexpr (MODE == 2) {
        float acc = 0.0f;
        for (int k = 0; k <= TOPK; ++k) {
            const long long at = static_cast<long long>(r) * SLOTS + k;
            acc = __fmaf_rn(Y[at * D + d], WTS[at], acc);
        }
        branch = rbf(acc);
    }
    const int warp = threadIdx.x >> 5;
    for (int s = 0; s < S; ++s) {
        const long long at = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D + d;
        float hv = bf(H[at]);
        if constexpr (MODE != 0) {
            hv = rbf(__fmaf_rn(branch, bf(INJ[r * S + s]), hv));
            HOUT[at] = __float2bfloat16_rn(hv);
        }
        const float ss = warp_sum(__fmul_rn(hv, hv));
        if ((threadIdx.x & 31) == 0) red[warp][s] = ss;
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[w][threadIdx.x]);
        PSS[(static_cast<long long>(r) * nc + c) * S + threadIdx.x] = total;
    }
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback0(const __nv_bfloat16* H, float* PSS, int D, int S) {
    hc_writeback<0>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, 0, D, S, 0, 1, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_moe(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                                                      const __nv_bfloat16* INJ, const float* Y,
                                                                      const float* WTS, int D, int S, int TOPK, int SLOTS) {
    hc_writeback<2>(H, HOUT, PSS, nullptr, INJ, Y, WTS, 0, D, S, TOPK, SLOTS, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_slices(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                                                         const float* BR, const __nv_bfloat16* INJ,
                                                                         long long RS, int D, int S, int WORLD) {
    hc_writeback<4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, RS, D, S, 0, 1, WORLD);
}

// hc_writeback<MODE> then fn_hc_normalize in one block a row, slices summed and added in their order: the same bits.
template <int MODE, int NC, int S>
__device__ __forceinline__ void hc_writeback_norm(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                                  const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                                  const float* __restrict__ Y, const float* __restrict__ WTS,
                                                  const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
                                                  long long RS, float eps, int TOPK, int SLOTS, int WORLD) {
    constexpr int D = NC * 256;
    __shared__ float red[NC][8][S];
    __shared__ float rinv[S];
    const int r = blockIdx.x, warp = threadIdx.x >> 5;
    float hv[NC][S];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d = c * 256 + threadIdx.x;
        float branch = 0.0f;
        if constexpr (MODE == 4) {
            float acc = BR[static_cast<long long>(r) * D + d];
            for (int k = 1; k < WORLD; ++k) acc = __fadd_rn(acc, BR[k * RS + static_cast<long long>(r) * D + d]);
            branch = rbf(acc);
        } else if constexpr (MODE == 2) {
            float acc = 0.0f;
            for (int k = 0; k <= TOPK; ++k) {
                const long long at = static_cast<long long>(r) * SLOTS + k;
                acc = __fmaf_rn(Y[at * D + d], WTS[at], acc);
            }
            branch = rbf(acc);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const long long at = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D + d;
            float v = bf(H[at]);
            if constexpr (MODE != 0) {
                v = rbf(__fmaf_rn(branch, bf(INJ[r * S + s]), v));
                HOUT[at] = __float2bfloat16_rn(v);
            }
            hv[c][s] = v;
            const float ss = warp_sum(__fmul_rn(v, v));
            if ((threadIdx.x & 31) == 0) red[c][warp][s] = ss;
        }
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float all = 0.0f;
        for (int c = 0; c < NC; ++c) {
            float total = 0.0f;
            for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[c][w][threadIdx.x]);
            PSS[(static_cast<long long>(r) * NC + c) * S + threadIdx.x] = total;
            all = __fadd_rn(all, total);
        }
        rinv[threadIdx.x] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const int col = s * D + c * 256 + threadIdx.x;
            NORM[static_cast<long long>(r) * S * D + col] =
                __float2bfloat16_rn(__fmul_rn(__fmul_rn(hv[c][s], rinv[s]), SCALE[col]));
        }
}

#include "flashnext_tap.cuh"

// Flash Next's shape: 2560 columns (10 slices), 4 streams.
extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm0(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, float eps) {
    hc_writeback_norm<0, 10, 4>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_moe(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
    const float* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS) {
    hc_writeback_norm<2, 10, 4>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_slices(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
    const __nv_bfloat16* INJ, long long RS, const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD) {
    hc_writeback_norm<4, 10, 4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD);
}

// 2048-column Flash Next (Qwen4-35B-A3B): 8 slices, 4 streams.
extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm0_d8(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, float eps) { hc_writeback_norm<0, 8, 4>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, 0, eps, 0, 1, 1); }
extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_moe_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ, const float* Y, const float* WTS, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS) { hc_writeback_norm<2, 8, 4>(H, HOUT, PSS, nullptr, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1); }
extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_slices_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR, const __nv_bfloat16* INJ, long long RS, const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD) { hc_writeback_norm<4, 8, 4>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD); }

// qmm._qmm_hcdown, block (16 rows, 64 columns, K slice): the slice's normed rows times the down rows, fp32 to PART.
extern "C" __global__ void __launch_bounds__(128) fn_hc_down(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                             const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORMED,
                                                             const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ S,
                                                             const __nv_bfloat16* __restrict__ B, float* __restrict__ PART,
                                                             int M, float eps, int N, int K, int D, int NC, int SS, int SK) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ float rinv[16];
    const int kg = K / 32, per = kg / SK, width = per * 32, ld = width + 8;
    __nv_bfloat16* xt = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [16][width + 8] the slice's normed rows
    float* xsum = reinterpret_cast<float*>(smem_raw + 16 * ld * 2); // [16][per] their 32-group sums
    const int m0 = blockIdx.x * 16, n0 = blockIdx.y * TILE_N, slice = blockIdx.z, k0 = slice * width;
    const int st = k0 / D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    if (threadIdx.x < 16) {
        const int r = m0 + threadIdx.x;
        const float total = r < M ? tf_common::sum_rn(NC, [&](int c) { return PSS[(static_cast<long long>(r) * NC + c) * SS + st]; }) : 0.0f;
        rinv[threadIdx.x] = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    const int vecs = width / 8;
    for (int e = threadIdx.x; e < 16 * vecs; e += blockDim.x) {
        const int rr = e / vecs, v = e % vecs, r = m0 + rr;
        uint4 out = make_uint4(0, 0, 0, 0);
        if (r < M) {
            const long long at = static_cast<long long>(r) * K + k0 + 8 * v;
            const uint4 raw = *reinterpret_cast<const uint4*>(H + at);
            const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = rbf(__fmul_rn(__fmul_rn(bf(hv[i]), rinv[rr]), SCALE[k0 + 8 * v + i]));
            out = make_uint4(pack(x[0], x[1]), pack(x[2], x[3]), pack(x[4], x[5]), pack(x[6], x[7]));
            if (blockIdx.y == 0) *reinterpret_cast<uint4*>(NORMED + at) = out;
        }
        *reinterpret_cast<uint4*>(xt + rr * ld + 8 * v) = out;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 16 * per; e += blockDim.x) {
        const int rr = e / per, i = e % per;
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, bf(xt[rr * ld + 32 * i + k]));
        xsum[rr * per + i] = sum;
    }
    __syncthreads();
    float acc[2][4] = {};
    const uint4* tile = W + static_cast<long long>(n0 / TILE_N) * kg * TILE_N;
#pragma unroll 2
    for (int i = 0; i < per; ++i) {
        const int grp = slice * per + i;
        uint32_t a[2][4];
        a_frags(xt + 32 * i, ld, a);
        const float xs0 = xsum[g * per + i], xs1 = xsum[(g + 8) * per + i];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int local = warp * 16 + j * 8 + g;
            float p[4];
            group_dot(p, a, tile[static_cast<long long>(grp) * TILE_N + local]);
            const int n = n0 + warp * 16 + j * 8 + 2 * t;
            const float s0 = n < N ? bf(S[static_cast<long long>(grp) * N + n]) : 0.0f;
            const float s1 = n + 1 < N ? bf(S[static_cast<long long>(grp) * N + n + 1]) : 0.0f;
            const float b0 = n < N ? bf(B[static_cast<long long>(grp) * N + n]) : 0.0f;
            const float b1 = n + 1 < N ? bf(B[static_cast<long long>(grp) * N + n + 1]) : 0.0f;
            acc[j][0] = __fmaf_rn(xs0, b0, __fmaf_rn(p[0], s0, acc[j][0]));
            acc[j][1] = __fmaf_rn(xs0, b1, __fmaf_rn(p[1], s1, acc[j][1]));
            acc[j][2] = __fmaf_rn(xs1, b0, __fmaf_rn(p[2], s0, acc[j][2]));
            acc[j][3] = __fmaf_rn(xs1, b1, __fmaf_rn(p[3], s1, acc[j][3]));
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + warp * 16 + j * 8 + 2 * t;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = m0 + g + 8 * h;
            if (r >= M) continue;
            float* out = PART + (static_cast<long long>(slice) * M + r) * N;
            if (n < N) out[n] = acc[j][2 * h];
            if (n + 1 < N) out[n + 1] = acc[j][2 * h + 1];
        }
    }
}

// glue._hc_reduce_act, a thread a column: SK (<= 32) slices in order, bf16 SiLU and its sums, the inject gates.
extern "C" __global__ void __launch_bounds__(1024) fn_hc_reduce_act(const float* __restrict__ PART, __nv_bfloat16* __restrict__ ACT,
                                                                    float* __restrict__ XS, __nv_bfloat16* __restrict__ INJ,
                                                                    int SK, int M, int S, int LOW, int HAS_INJ, int NDN) {
    __shared__ float a_s[1024];
    const int r = blockIdx.x, i = threadIdx.x;
    if (i < LOW + (HAS_INJ ? S : 0)) {
        float v = PART[static_cast<long long>(r) * NDN + i];
        if (SK > 1) {
            for (int s = 1; s < SK; ++s) v = __fadd_rn(v, PART[(static_cast<long long>(s) * M + r) * NDN + i]);
        }
        v = rbf(S == 4 ? __fmul_rn(rbf(v), 0.25f) : __fdiv_rn(rbf(v), static_cast<float>(S)));
        if (i < LOW) {
            const float a = bsilu(v);
            ACT[static_cast<long long>(r) * LOW + i] = __float2bfloat16_rn(a);
            a_s[i] = a;
        } else {
            INJ[static_cast<long long>(r) * S + (i - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(v)));
        }
    }
    __syncthreads();
    if (i < LOW / 32) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, a_s[i * 32 + k]);
        XS[static_cast<long long>(r) * (LOW / 32) + i] = sum;
    }
}

// fn_hc_norm's 1 / rms of each row's streams [M, SS], a thread each: the column blocks' sums in order.
extern "C" __global__ void fn_hc_rinv(const float* __restrict__ PSS, float* __restrict__ RINV, int M, float eps, int D,
                                      int NC, int SS) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = i / SS, st = i % SS;
    if (r >= M) return;
    const float total = tf_common::sum_rn(NC, [&](int c) { return PSS[(static_cast<long long>(r) * NC + c) * SS + st]; });
    RINV[i] = tf_common::rms_scale(total, D, eps);
}

// fn_hc_mix with each normed value recomputed from the streams as fn_hc_norm rounds it (no normed rows read).
extern "C" __global__ void __launch_bounds__(256) fn_hc_mix_h(const __nv_bfloat16* __restrict__ UP, const __nv_bfloat16* __restrict__ H,
                                                              const float* __restrict__ RINV, const float* __restrict__ SCALE,
                                                              __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                                              int D, int SS) {
    __shared__ float ms[256];
    const int r = blockIdx.x, d = blockIdx.y * 256 + threadIdx.x;
    const long long row = static_cast<long long>(r) * SS * D;
    float m = 0.0f;
    if (d < D) {
        float total = 0.0f;
        for (int s = 0; s < SS; ++s) {
            const long long at = row + static_cast<long long>(s) * D + d;
            const float nv = rbf(__fmul_rn(__fmul_rn(bf(H[at]), RINV[r * SS + s]), SCALE[s * D + d]));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(UP[at])), nv)));
        }
        m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(m);
    }
    ms[threadIdx.x] = m;
    __syncthreads();
    const int g = threadIdx.x;
    if (g < 8 && blockIdx.y * 256 + g * 32 < D) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, ms[g * 32 + k]);
        XSM[static_cast<long long>(r) * (D / 32) + blockIdx.y * 8 + g] = sum;
    }
}

// qmm._qmm_upmix, block (16 rows, 32 dims), two warps a stream (SS 4): the up rows, then the streams mixed in order.
extern "C" __global__ void __launch_bounds__(256) fn_hc_upmix(const __nv_bfloat16* __restrict__ X, const float* __restrict__ XS,
                                                              const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ S,
                                                              const __nv_bfloat16* __restrict__ B, const __nv_bfloat16* __restrict__ NORMED,
                                                              __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                                              int M, int N, int K, int D, int SS) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int kg = K / 32;
    const int ld = K + 8;
    __nv_bfloat16* xt = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [16][K + 8]
    float* part = reinterpret_cast<float*>(smem_raw + 16 * ld * 2); // [SS][16][32] each stream's terms
    const int m0 = blockIdx.x * 16, j = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int e = threadIdx.x; e < 16 * (K / 8); e += blockDim.x) {
        const int rr = e / (K / 8), v = e % (K / 8), r = m0 + rr;
        *reinterpret_cast<uint4*>(xt + rr * ld + 8 * v) = r < M ? *reinterpret_cast<const uint4*>(X + static_cast<long long>(r) * K + 8 * v) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const int st = warp >> 1;
    const int row0 = st * D + j * 32;
    const int q0 = 2 * (warp & 1);  // this warp's two of the stream's four 8-column tiles
    float acc[4][4] = {};
#pragma unroll 5
    for (int grp = 0; grp < kg; ++grp) {
        uint32_t a[2][4];
        a_frags(xt + grp * 32, ld, a);
        const float xs0 = m0 + g < M ? XS[static_cast<long long>(m0 + g) * kg + grp] : 0.0f;
        const float xs1 = m0 + g + 8 < M ? XS[static_cast<long long>(m0 + g + 8) * kg + grp] : 0.0f;
#pragma unroll
        for (int q = q0; q < q0 + 2; ++q) {
            const int col = row0 + q * 8 + g;
            float p[4];
            group_dot(p, a, W[(static_cast<long long>(col / TILE_N) * kg + grp) * TILE_N + col % TILE_N]);
            const int n = row0 + q * 8 + 2 * t;
            const float s0 = bf(S[static_cast<long long>(grp) * N + n]), s1 = bf(S[static_cast<long long>(grp) * N + n + 1]);
            const float b0 = bf(B[static_cast<long long>(grp) * N + n]), b1 = bf(B[static_cast<long long>(grp) * N + n + 1]);
            acc[q][0] = __fmaf_rn(xs0, b0, __fmaf_rn(p[0], s0, acc[q][0]));
            acc[q][1] = __fmaf_rn(xs0, b1, __fmaf_rn(p[1], s1, acc[q][1]));
            acc[q][2] = __fmaf_rn(xs1, b0, __fmaf_rn(p[2], s0, acc[q][2]));
            acc[q][3] = __fmaf_rn(xs1, b1, __fmaf_rn(p[3], s1, acc[q][3]));
        }
    }
#pragma unroll
    for (int q = q0; q < q0 + 2; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int rr = g + 8 * (e >> 1), dd = q * 8 + 2 * t + (e & 1), r = m0 + rr;
            const float nv = r < M ? bf(NORMED[static_cast<long long>(r) * N + row0 + q * 8 + 2 * t + (e & 1)]) : 0.0f;
            part[(st * 16 + rr) * 32 + dd] = rbf(__fmul_rn(bsig(rbf(acc[q][e])), nv));
        }
    __syncthreads();
    __shared__ float mixed_s[16][32];
    for (int e = threadIdx.x; e < 16 * 32; e += blockDim.x) {
        const int rr = e >> 5, dd = e & 31;
        float total = 0.0f;
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * 16 + rr) * 32 + dd]);
        const float m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        mixed_s[rr][dd] = m;
        if (m0 + rr < M) MIXED[static_cast<long long>(m0 + rr) * D + j * 32 + dd] = __float2bfloat16_rn(m);
    }
    __syncthreads();
    if (threadIdx.x < 16 && m0 + threadIdx.x < M) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, mixed_s[threadIdx.x][k]);
        XSM[static_cast<long long>(m0 + threadIdx.x) * (D / 32) + j] = sum;
    }
}

// glue._ple_gate, a block a row: per stream normed keys and queries, their dot's signed root gating the values.
extern "C" __global__ void __launch_bounds__(512) fn_ple_gate(const __nv_bfloat16* __restrict__ KEYS, const __nv_bfloat16* __restrict__ VALS,
                                                              const __nv_bfloat16* __restrict__ H, const float* __restrict__ NK,
                                                              const float* __restrict__ NQ, __nv_bfloat16* __restrict__ GATED,
                                                              float* __restrict__ PSS, float eps, int D, int S) {
    __shared__ float scratch[32];
    const int r = blockIdx.x;
    const float fd = static_cast<float>(D);
    for (int s = 0; s < S; ++s) {
        const long long row = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D;
        float kss = 0.0f, qss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float kv = bf(KEYS[row + d]), hv = bf(H[row + d]);
            kss = __fmaf_rn(kv, kv, kss);
            qss = __fmaf_rn(hv, hv, qss);
        }
        kss = block_sum_serial(kss, scratch);
        qss = block_sum_serial(qss, scratch);
        const float krinv = tf_common::rms_scale(kss, D, eps);
        const float qrinv = tf_common::rms_scale(qss, D, eps);
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float kn = rbf(__fmul_rn(__fmul_rn(bf(KEYS[row + d]), krinv), NK[s * D + d]));
            const float qn = rbf(__fmul_rn(__fmul_rn(bf(H[row + d]), qrinv), NQ[s * D + d]));
            dot = __fadd_rn(dot, rbf(__fmul_rn(kn, qn)));
        }
        dot = block_sum_serial(dot, scratch);
        float gate = rbf(__fdiv_rn(dot, __fsqrt_rn(fd)));
        const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
        gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
        const float sg = bsig(gate);
        float gss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float gv = rbf(__fmul_rn(sg, bf(VALS[static_cast<long long>(r) * D + d])));
            GATED[row + d] = __float2bfloat16_rn(gv);
            gss = __fmaf_rn(gv, gv, gss);
        }
        gss = block_sum_serial(gss, scratch);
        if (threadIdx.x == 0) PSS[static_cast<long long>(r) * S + s] = gss;
    }
}

// glue._ple_conv, program (row, 512 columns): the dilated conv over [TAIL; rows], bf16 SiLU, the adds, NROW kept.
extern "C" __global__ void __launch_bounds__(512) fn_ple_conv(const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS,
                                                              const float* __restrict__ NC, const __nv_bfloat16* __restrict__ TAIL,
                                                              const __nv_bfloat16* __restrict__ CW, const __nv_bfloat16* H,
                                                              __nv_bfloat16* HOUT, __nv_bfloat16* __restrict__ NROW, float eps,
                                                              int D, int S, int TAPS, int DIL) {
    const int r = blockIdx.x;
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= w) return;
    const int s = e / D;
    const float fd = static_cast<float>(D);
    float acc = 0.0f;
    for (int t = 0; t < TAPS; ++t) {
        const int at = r + t * DIL;
        float xv;
        if (at < nt) {
            xv = bf(TAIL[static_cast<long long>(at) * w + e]);
        } else {
            const int rr = at - nt;
            const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + s], fd), eps)));
            xv = rbf(__fmul_rn(__fmul_rn(bf(GATED[static_cast<long long>(rr) * w + e]), rinv), NC[e]));
        }
        acc = __fmaf_rn(bf(CW[static_cast<long long>(e) * TAPS + t]), xv, acc);
    }
    const float act = bsilu(rbf(acc));
    const float g = bf(GATED[static_cast<long long>(r) * w + e]);
    const float ple = rbf(__fadd_rn(g, act));
    const long long at = static_cast<long long>(r) * w + e;
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(bf(H[at]), ple));
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[r * S + s], fd), eps)));
    NROW[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
}

namespace fn_hc {
struct alignas(16) PleLaneJob {
    __nv_bfloat16* tail;
    int row0;
    int rows;
};
}  // namespace fn_hc

// Device-table multi-lane ple_conv: grid (widest, (w+511)/512, n_lanes), block (512). Exact bit-match to fn_ple_conv.
extern "C" __global__ void __launch_bounds__(512) fn_ple_conv_lanes(
    const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS, const float* __restrict__ NC,
    const __nv_bfloat16* __restrict__ CW, __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ NROW,
    const fn_hc::PleLaneJob* __restrict__ jobs, float eps, int D, int S, int TAPS, int DIL) {
    const fn_hc::PleLaneJob jb = jobs[blockIdx.z];
    const int r = blockIdx.x;
    if (r >= jb.rows) return;
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= w) return;
    const int s = e / D;
    const float fd = static_cast<float>(D);
    const size_t base = static_cast<size_t>(jb.row0) * w;
    const __nv_bfloat16* Gl = GATED + base;
    const float* Pl = PSS + static_cast<size_t>(jb.row0) * S;
    __nv_bfloat16* Hl = H + base;
    __nv_bfloat16* Nl = NROW + base;
    float acc = 0.0f;
    for (int t = 0; t < TAPS; ++t) {
        const int at = r + t * DIL;
        float xv;
        if (at < nt) {
            xv = bf(jb.tail[static_cast<long long>(at) * w + e]);
        } else {
            const int rr = at - nt;
            const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(Pl[rr * S + s], fd), eps)));
            xv = rbf(__fmul_rn(__fmul_rn(bf(Gl[static_cast<long long>(rr) * w + e]), rinv), NC[e]));
        }
        acc = __fmaf_rn(bf(CW[static_cast<long long>(e) * TAPS + t]), xv, acc);
    }
    const float act = bsilu(rbf(acc));
    const float g = bf(Gl[static_cast<long long>(r) * w + e]);
    const float ple = rbf(__fadd_rn(g, act));
    const long long at = static_cast<long long>(r) * w + e;
    Hl[at] = __float2bfloat16_rn(__fadd_rn(bf(Hl[at]), ple));
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(Pl[r * S + s], fd), eps)));
    Nl[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
}

// Device-table multi-lane n-gram tail shift: grid ((w+255)/256, n_lanes), block (256).
extern "C" __global__ void __launch_bounds__(256) fn_ple_shift_lanes(
    const __nv_bfloat16* __restrict__ NROW, const fn_hc::PleLaneJob* __restrict__ jobs, int taps, int w) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= w) return;
    const fn_hc::PleLaneJob jb = jobs[blockIdx.y];
    const __nv_bfloat16* rows = NROW + static_cast<size_t>(jb.row0) * w;
    if (taps == 9) {
        __nv_bfloat16 tmp[9];
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int src = j + jb.rows;
            tmp[j] = src < 9 ? jb.tail[static_cast<long long>(src) * w + ch]
                             : rows[static_cast<long long>(src - 9) * w + ch];
        }
#pragma unroll
        for (int j = 0; j < 9; ++j) jb.tail[static_cast<long long>(j) * w + ch] = tmp[j];
        return;
    }
    __shared__ __nv_bfloat16 s_tmp[256][16];
    const int tid = threadIdx.x;
    for (int j = 0; j < taps; ++j) {
        const int src = j + jb.rows;
        s_tmp[tid][j] = src < taps ? jb.tail[static_cast<long long>(src) * w + ch]
                                   : rows[static_cast<long long>(src - taps) * w + ch];
    }
    for (int j = 0; j < taps; ++j) jb.tail[static_cast<long long>(j) * w + ch] = s_tmp[tid][j];
}

// glue._add_streams: out[r, s] = bf16(e[r] + hs[r, s]), the MTP head's input streams.
extern "C" __global__ void fn_add_streams(const __nv_bfloat16* __restrict__ E, const __nv_bfloat16* __restrict__ HS,
                                          __nv_bfloat16* __restrict__ OUT, int D, int S) {
    const int r = blockIdx.x, d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const float e = bf(E[static_cast<long long>(r) * D + d]);
    for (int s = 0; s < S; ++s) {
        const long long at = (static_cast<long long>(r) * S + s) * D + d;
        OUT[at] = __float2bfloat16_rn(__fadd_rn(e, bf(HS[at])));
    }
}

#include "flashnext_hc_dense.cuh"

// Shared expert uses its own BF16 projection outputs and rounding boundaries.
extern "C" __global__ void fn_shared_swiglu(const __nv_bfloat16* GATE, const __nv_bfloat16* UP,
                                             __nv_bfloat16* ACT, int W) {
    const int r = blockIdx.x, j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= W) return;
    const long long at = static_cast<long long>(r) * W + j;
    ACT[at] = __float2bfloat16_rn(__fmul_rn(bsilu(bf(GATE[at])), bf(UP[at])));
}

namespace fn_hc {

__device__ __forceinline__ uint4 ld_cs_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_v2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ __nv_bfloat16 ld_cs_bf16(const __nv_bfloat16* p) {
    unsigned short v;
    asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
    return __ushort_as_bfloat16(v);
}

__device__ __forceinline__ void st_cs_bf16(__nv_bfloat16* p, __nv_bfloat16 v) {
    asm volatile("st.global.cs.u16 [%0], %1;\n" ::"l"(p), "h"(__bfloat16_as_ushort(v)) : "memory");
}

__device__ __forceinline__ float rbf_silu_fast(float x) {
    const float e = __expf(-x);
    const float s = __fdividef(x, __fadd_rn(1.0f, e));
    const int low = static_cast<int>(__float_as_uint(s) & 0xFFFFu);
    if (!(fabsf(x) <= 16.0f) || abs(low - 0x8000) <= 64 || (x != x)) return bsilu(x);
    return rbf(s);
}

__device__ __forceinline__ float ple_warp_sub32(const float (&a)[8]) {
    constexpr unsigned FULL = 0xffffffffu;
    float u[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float t = __fadd_rn(a[e], __shfl_xor_sync(FULL, a[e], 2));
        u[e] = __fadd_rn(t, __shfl_xor_sync(FULL, t, 1));
    }
    const float v0 = __fadd_rn(u[0], u[4]);
    const float v1 = __fadd_rn(u[1], u[5]);
    const float v2 = __fadd_rn(u[2], u[6]);
    const float v3 = __fadd_rn(u[3], u[7]);
    return __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
}

__device__ __forceinline__ float ple_reduce_d2048(const float (&lo)[8], const float (&hi)[8]) {
    constexpr unsigned FULL = 0xffffffffu;
    const float wlo = ple_warp_sub32(lo);
    const float whi = ple_warp_sub32(hi);
    float total = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) total = __fadd_rn(total, __shfl_sync(FULL, wlo, 4 * g));
#pragma unroll
    for (int g = 0; g < 8; ++g) total = __fadd_rn(total, __shfl_sync(FULL, whi, 4 * g));
    return total;
}

// Exact bit-for-bit reproduction of fn_ple_gate's 512-thread block_sum_serial over D=2048 when each warp lane holds
// 4 contiguous elements per 128-element chunk (`q = 0..3`, stride-512 across `p = 0..3`): 8 lanes x 4 elems = 1 orig warp.
__device__ __forceinline__ float ple_warp_sub32_v4(const float (&a)[4]) {
    constexpr unsigned FULL = 0xffffffffu;
    float u[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        float t = __fadd_rn(a[e], __shfl_xor_sync(FULL, a[e], 4));
        t = __fadd_rn(t, __shfl_xor_sync(FULL, t, 2));
        u[e] = __fadd_rn(t, __shfl_xor_sync(FULL, t, 1));
    }
    const float v0 = __fadd_rn(u[0], u[2]);
    const float v1 = __fadd_rn(u[1], u[3]);
    return __fadd_rn(v0, v1);
}

__device__ __forceinline__ float ple_reduce_d2048_v4(const float (&q)[4][4]) {
    constexpr unsigned FULL = 0xffffffffu;
    float total = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float wk = ple_warp_sub32_v4(q[k]);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) total = __fadd_rn(total, __shfl_sync(FULL, wk, 8 * sub));
    }
    return total;
}

}  // namespace fn_hc

// Vectorized uint4 (8 bf16/thread) bit-exact shared SwiGLU: streaming .cs reads, L2-warm ACT write.
extern "C" __global__ void __launch_bounds__(256)
    fn_shared_swiglu_vec(const __nv_bfloat16* __restrict__ GATE, const __nv_bfloat16* __restrict__ UP,
                         __nv_bfloat16* __restrict__ ACT, long long n_vec8) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_vec8) return;
    const uint4 gv = fn_hc::ld_cs_v4(reinterpret_cast<const uint4*>(GATE) + idx);
    const uint4 uv = fn_hc::ld_cs_v4(reinterpret_cast<const uint4*>(UP) + idx);
    const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
    const uint32_t uw[4] = {uv.x, uv.y, uv.z, uv.w};
    uint32_t out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g0 = __uint_as_float(gw[j] << 16);
        const float g1 = __uint_as_float(gw[j] & 0xFFFF0000u);
        const float u0 = __uint_as_float(uw[j] << 16);
        const float u1 = __uint_as_float(uw[j] & 0xFFFF0000u);
        out[j] = pack(__fmul_rn(fn_hc::rbf_silu_fast(g0), u0), __fmul_rn(fn_hc::rbf_silu_fast(g1), u1));
    }
    reinterpret_cast<uint4*>(ACT)[idx] = make_uint4(out[0], out[1], out[2], out[3]);
}

// Vectorized rank-1 PLE gate (4 warps/row = 1 warp/stream, uint4 loads, writes ONLY sg[r,S] + rinv[r,S]):
// Eliminates 467 MB GATED write + 467 MB GATED read + 2nd KEYS/H read; 100% bit-exact to fn_ple_gate for D=2048, S=4.
extern "C" __global__ void __launch_bounds__(128, 4)
    tf_thor_ple_gate_vec(const __nv_bfloat16* __restrict__ KEYS, const __nv_bfloat16* __restrict__ VALS,
                         const __nv_bfloat16* __restrict__ H, const float* __restrict__ NK,
                         const float* __restrict__ NQ, float* __restrict__ SG, float* __restrict__ RINV,
                         float eps, int D, int S) {
    static_assert(sizeof(uint4) == 16 && sizeof(uint2) == 8 && sizeof(float4) == 16,
                  "tf_thor_ple_gate_vec requires 16B/8B vector alignment");
    __shared__ __align__(16) uint4 s_vals[256];     // 4 KiB for D == 2048
    __shared__ __align__(16) uint4 s_k[4][256];     // 16 KiB: single-pass KEYS cache
    __shared__ __align__(16) uint4 s_h[4][256];     // 16 KiB: single-pass H cache (36 KiB total -> 6 CTAs/SM)
    static_assert(sizeof(s_vals) + sizeof(s_k) + sizeof(s_h) == 36 * 1024,
                  "tf_thor_ple_gate_vec static SMEM must remain exactly 36 KiB");
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int s = tid >> 5;
    const int lane = tid & 31;
    const float fd = static_cast<float>(D);

    if (D == 2048 && S == 4) {
        // Stage VALS[r, 0..2047] once into 4 KiB SMEM for all 4 stream warps.
        const uint4* vp = reinterpret_cast<const uint4*>(VALS + static_cast<long long>(r) * 2048);
        s_vals[tid] = vp[tid];
        s_vals[tid + 128] = vp[tid + 128];

        const long long row = (static_cast<long long>(r) * 4 + s) * 2048;
        const uint4* kp = reinterpret_cast<const uint4*>(KEYS + row);
        const uint4* hp = reinterpret_cast<const uint4*>(H + row);
        const float* nkp = NK + s * 2048;
        const float* nqp = NQ + s * 2048;

        // Pass 1: read KEYS and H ONCE from DRAM into SMEM, accumulate kss/qss in fn_ple_gate exact order.
        float kss_lo[8] = {}, kss_hi[8] = {}, qss_lo[8] = {}, qss_hi[8] = {};
        for (int c = 0; c < 8; ++c) {
            const int idx = c * 32 + lane;
            const uint4 kv = fn_hc::ld_cs_v4(kp + idx);
            const uint4 hv = fn_hc::ld_cs_v4(hp + idx);
            s_k[s][idx] = kv;
            s_h[s][idx] = hv;
            const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
            const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
            if (c & 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float k0 = __uint_as_float(kw[j] << 16);
                    const float k1 = __uint_as_float(kw[j] & 0xFFFF0000u);
                    const float h0 = __uint_as_float(hw[j] << 16);
                    const float h1 = __uint_as_float(hw[j] & 0xFFFF0000u);
                    kss_hi[2 * j] = __fmaf_rn(k0, k0, kss_hi[2 * j]);
                    kss_hi[2 * j + 1] = __fmaf_rn(k1, k1, kss_hi[2 * j + 1]);
                    qss_hi[2 * j] = __fmaf_rn(h0, h0, qss_hi[2 * j]);
                    qss_hi[2 * j + 1] = __fmaf_rn(h1, h1, qss_hi[2 * j + 1]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float k0 = __uint_as_float(kw[j] << 16);
                    const float k1 = __uint_as_float(kw[j] & 0xFFFF0000u);
                    const float h0 = __uint_as_float(hw[j] << 16);
                    const float h1 = __uint_as_float(hw[j] & 0xFFFF0000u);
                    kss_lo[2 * j] = __fmaf_rn(k0, k0, kss_lo[2 * j]);
                    kss_lo[2 * j + 1] = __fmaf_rn(k1, k1, kss_lo[2 * j + 1]);
                    qss_lo[2 * j] = __fmaf_rn(h0, h0, qss_lo[2 * j]);
                    qss_lo[2 * j + 1] = __fmaf_rn(h1, h1, qss_lo[2 * j + 1]);
                }
            }
        }
        const float krinv = tf_common::rms_scale(fn_hc::ple_reduce_d2048(kss_lo, kss_hi), 2048, eps);
        const float qrinv = tf_common::rms_scale(fn_hc::ple_reduce_d2048(qss_lo, qss_hi), 2048, eps);

        // Pass 2: read KEYS/H from SMEM as uint2 (0 bank conflicts) + 100%-coalesced 128-bit float4 NK/NQ loads
        // (16 sectors/warp, eliminating 67.1M excessive strided-float4 sectors @ 32K) -> bit-exact fn_ple_gate dot!
        const uint2* const sk2 = reinterpret_cast<const uint2*>(s_k[s]);
        const uint2* const sh2 = reinterpret_cast<const uint2*>(s_h[s]);
        float dot[4][4] = {};
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int chunk = p * 4 + q;
                const int d0 = chunk * 128 + lane * 4;
                const uint2 kv = sk2[chunk * 32 + lane];
                const uint2 hv = sh2[chunk * 32 + lane];
                const float4 nk = __ldg(reinterpret_cast<const float4*>(nkp + d0));
                const float4 nq = __ldg(reinterpret_cast<const float4*>(nqp + d0));
                const float kn0 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.x << 16), krinv), nk.x));
                const float kn1 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.x & 0xFFFF0000u), krinv), nk.y));
                const float kn2 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.y << 16), krinv), nk.z));
                const float kn3 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.y & 0xFFFF0000u), krinv), nk.w));
                const float qn0 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.x << 16), qrinv), nq.x));
                const float qn1 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.x & 0xFFFF0000u), qrinv), nq.y));
                const float qn2 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.y << 16), qrinv), nq.z));
                const float qn3 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.y & 0xFFFF0000u), qrinv), nq.w));
                dot[q][0] = __fadd_rn(dot[q][0], rbf(__fmul_rn(kn0, qn0)));
                dot[q][1] = __fadd_rn(dot[q][1], rbf(__fmul_rn(kn1, qn1)));
                dot[q][2] = __fadd_rn(dot[q][2], rbf(__fmul_rn(kn2, qn2)));
                dot[q][3] = __fadd_rn(dot[q][3], rbf(__fmul_rn(kn3, qn3)));
            }
        }
        const float dot_sum = fn_hc::ple_reduce_d2048_v4(dot);
        float gate = rbf(__fdiv_rn(dot_sum, __fsqrt_rn(fd)));
        const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
        gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
        const float sg = bsig(gate);

        __syncthreads();
        float gss_lo[8] = {}, gss_hi[8] = {};
        for (int c = 0; c < 8; ++c) {
            const uint4 vv = s_vals[c * 32 + lane];
            const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
            if (c & 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gv0 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] << 16)));
                    const float gv1 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] & 0xFFFF0000u)));
                    gss_hi[2 * j] = __fmaf_rn(gv0, gv0, gss_hi[2 * j]);
                    gss_hi[2 * j + 1] = __fmaf_rn(gv1, gv1, gss_hi[2 * j + 1]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gv0 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] << 16)));
                    const float gv1 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] & 0xFFFF0000u)));
                    gss_lo[2 * j] = __fmaf_rn(gv0, gv0, gss_lo[2 * j]);
                    gss_lo[2 * j + 1] = __fmaf_rn(gv1, gv1, gss_lo[2 * j + 1]);
                }
            }
        }
        const float gss = fn_hc::ple_reduce_d2048(gss_lo, gss_hi);
        const float rinv = tf_common::rms_scale(gss, 2048, eps);
        // Stage 4-stream (sg, rinv) into dead s_vals[0..1] and emit two coalesced 128-bit float4 stores (4x fewer STGs).
        __syncthreads();
        float* const s_out = reinterpret_cast<float*>(s_vals);
        if (lane == 0) {
            s_out[s] = sg;
            s_out[4 + s] = rinv;
        }
        __syncthreads();
        if (tid == 0) {
            *reinterpret_cast<float4*>(SG + static_cast<long long>(r) * 4) =
                make_float4(s_out[0], s_out[1], s_out[2], s_out[3]);
            *reinterpret_cast<float4*>(RINV + static_cast<long long>(r) * 4) =
                make_float4(s_out[4], s_out[5], s_out[6], s_out[7]);
        }
        return;
    }

    // General D % 256 == 0, S <= 4 fallback.
    if (s >= S) return;
    const long long row = (static_cast<long long>(r) * S + s) * D;
    const uint4* kp = reinterpret_cast<const uint4*>(KEYS + row);
    const uint4* hp = reinterpret_cast<const uint4*>(H + row);
    const uint4* vp = reinterpret_cast<const uint4*>(VALS + static_cast<long long>(r) * D);
    const int nvec = D >> 3;
    float kss = 0.0f, qss = 0.0f;
    for (int idx = lane; idx < nvec; idx += 32) {
        const uint4 kv = fn_hc::ld_cs_v4(kp + idx);
        const uint4 hv = fn_hc::ld_cs_v4(hp + idx);
        const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
        const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float k0 = __uint_as_float(kw[j] << 16), k1 = __uint_as_float(kw[j] & 0xFFFF0000u);
            const float h0 = __uint_as_float(hw[j] << 16), h1 = __uint_as_float(hw[j] & 0xFFFF0000u);
            kss = __fmaf_rn(k0, k0, __fmaf_rn(k1, k1, kss));
            qss = __fmaf_rn(h0, h0, __fmaf_rn(h1, h1, qss));
        }
    }
    const float krinv = tf_common::rms_scale(warp_sum(kss), D, eps);
    const float qrinv = tf_common::rms_scale(warp_sum(qss), D, eps);
    const uint2* const kp2 = reinterpret_cast<const uint2*>(KEYS + row);
    const uint2* const hp2 = reinterpret_cast<const uint2*>(H + row);
    const int nvec4 = D >> 2;
    float dot = 0.0f;
    for (int idx = lane; idx < nvec4; idx += 32) {
        const int d0 = idx * 4;
        const uint2 kv = fn_hc::ld_cs_v2(kp2 + idx);
        const uint2 hv = fn_hc::ld_cs_v2(hp2 + idx);
        const float4 nk = __ldg(reinterpret_cast<const float4*>(NK + s * D + d0));
        const float4 nq = __ldg(reinterpret_cast<const float4*>(NQ + s * D + d0));
        const float kn0 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.x << 16), krinv), nk.x));
        const float kn1 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.x & 0xFFFF0000u), krinv), nk.y));
        const float kn2 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.y << 16), krinv), nk.z));
        const float kn3 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.y & 0xFFFF0000u), krinv), nk.w));
        const float qn0 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.x << 16), qrinv), nq.x));
        const float qn1 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.x & 0xFFFF0000u), qrinv), nq.y));
        const float qn2 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.y << 16), qrinv), nq.z));
        const float qn3 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.y & 0xFFFF0000u), qrinv), nq.w));
        dot = __fadd_rn(dot, rbf(__fmul_rn(kn0, qn0)));
        dot = __fadd_rn(dot, rbf(__fmul_rn(kn1, qn1)));
        dot = __fadd_rn(dot, rbf(__fmul_rn(kn2, qn2)));
        dot = __fadd_rn(dot, rbf(__fmul_rn(kn3, qn3)));
    }
    float gate = rbf(__fdiv_rn(warp_sum(dot), __fsqrt_rn(fd)));
    const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
    gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
    const float sg = bsig(gate);
    float gss = 0.0f;
    for (int idx = lane; idx < nvec; idx += 32) {
        const uint4 vv = vp[idx];
        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float gv0 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] << 16)));
            const float gv1 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] & 0xFFFF0000u)));
            gss = __fmaf_rn(gv0, gv0, __fmaf_rn(gv1, gv1, gss));
        }
    }
    const float rinv = tf_common::rms_scale(warp_sum(gss), D, eps);
    if (lane == 0) {
        SG[static_cast<long long>(r) * S + s] = sg;
        RINV[static_cast<long long>(r) * S + s] = rinv;
    }
}

// Row-tiled rank-1 PLE dilated conv (64 rows x 128 dims x 4 streams = 512 threads, stages 73x128 VALS in 20.5 KiB SMEM):
// ZERO IEEE divides/sqrts (consumes precomputed SG + RINV), 4x fewer xv evaluations via 9-register sliding shift,
// writes NROW ONLY for final 9 tail rows + up to 2 prompt-cache mark windows (cut0, cut1). 100% bit-exact for TAPS=4, DIL=3, S=4.
extern "C" __global__ void __launch_bounds__(512)
    tf_thor_ple_conv_vec(const __nv_bfloat16* __restrict__ VALS, const float* __restrict__ SG,
                         const float* __restrict__ RINV, const float* __restrict__ NC,
                         const __nv_bfloat16* __restrict__ TAIL, const __nv_bfloat16* __restrict__ CW,
                         const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
                         __nv_bfloat16* __restrict__ NROW, int R, int D, int cut0, int cut1) {
    constexpr int S = 4;
    constexpr int NT = 9;
    constexpr int TR = 64;
    constexpr int TD = 128;
    __shared__ __align__(16) __nv_bfloat16 s_vals[TR + NT][TD];
    __shared__ float s_sg[TR + NT][S];
    __shared__ float s_rinv[TR + NT][S];

    const int r0 = static_cast<int>(blockIdx.x) * TR;
    const int d0 = static_cast<int>(blockIdx.y) * TD;
    const int tid = threadIdx.x;
    const int s = tid >> 7;
    const int d_local = tid & 127;
    const int w = S * D;
    const int e = s * D + d0 + d_local;

    // Cooperatively load 73 x 128 VALS via uint4 (1,168 loads / 512 threads = 2-3 per thread).
    for (int idx = tid; idx < (TR + NT) * (TD / 8); idx += 512) {
        const int k = idx >> 4;
        const int v = idx & 15;
        const int rr = r0 + k - NT;
        uint4 loaded = make_uint4(0u, 0u, 0u, 0u);
        if (rr >= 0 && rr < R) {
            loaded = *reinterpret_cast<const uint4*>(VALS + static_cast<long long>(rr) * D + d0 + 8 * v);
        }
        *reinterpret_cast<uint4*>(&s_vals[k][8 * v]) = loaded;
    }
    if (tid < (TR + NT) * S) {
        const int k = tid >> 2;
        const int st = tid & 3;
        const int rr = r0 + k - NT;
        if (rr >= 0 && rr < R) {
            s_sg[k][st] = SG[static_cast<long long>(rr) * S + st];
            s_rinv[k][st] = RINV[static_cast<long long>(rr) * S + st];
        } else {
            s_sg[k][st] = 0.0f;
            s_rinv[k][st] = 0.0f;
        }
    }
    const float nc = __ldg(NC + e);
    const uint2 cw_raw = __ldg(reinterpret_cast<const uint2*>(CW + static_cast<long long>(e) * 4));
    const float cw0 = __uint_as_float(cw_raw.x << 16);
    const float cw1 = __uint_as_float(cw_raw.x & 0xFFFF0000u);
    const float cw2 = __uint_as_float(cw_raw.y << 16);
    const float cw3 = __uint_as_float(cw_raw.y & 0xFFFF0000u);
    __syncthreads();

    auto eval_hist = [&](int k) -> float {
        const int at = r0 + k;
        if (at < NT) return bf(TAIL[static_cast<long long>(at) * w + e]);
        const int rr = at - NT;
        if (rr >= R) return 0.0f;
        const float gv = rbf(__fmul_rn(s_sg[k][s], bf(s_vals[k][d_local])));
        return rbf(__fmul_rn(__fmul_rn(gv, s_rinv[k][s]), nc));
    };

    float v0 = eval_hist(0), v1 = eval_hist(1), v2 = eval_hist(2);
    float v3 = eval_hist(3), v4 = eval_hist(4), v5 = eval_hist(5);
    float v6 = eval_hist(6), v7 = eval_hist(7), v8 = eval_hist(8);

    const int n_rows = min(TR, R - r0);
    for (int dr = 0; dr < n_rows; ++dr) {
        const int r = r0 + dr;
        const int k = dr + NT;
        const float g = rbf(__fmul_rn(s_sg[k][s], bf(s_vals[k][d_local])));
        const float xv_new = rbf(__fmul_rn(__fmul_rn(g, s_rinv[k][s]), nc));
        float acc = __fmaf_rn(cw0, v0, 0.0f);
        acc = __fmaf_rn(cw1, v3, acc);
        acc = __fmaf_rn(cw2, v6, acc);
        acc = __fmaf_rn(cw3, xv_new, acc);
        const float act = fn_hc::rbf_silu_fast(rbf(acc));
        const float ple = rbf(__fadd_rn(g, act));
        const long long at_idx = static_cast<long long>(r) * w + e;
        fn_hc::st_cs_bf16(HOUT + at_idx, __float2bfloat16_rn(__fadd_rn(bf(fn_hc::ld_cs_bf16(H + at_idx)), ple)));
        const bool need_nrow = (r >= R - NT) ||
                               (cut0 > 0 && r < cut0 && r >= cut0 - NT) ||
                               (cut1 > 0 && r < cut1 && r >= cut1 - NT);
        if (need_nrow) fn_hc::st_cs_bf16(NROW + at_idx, __float2bfloat16_rn(xv_new));
        v0 = v1; v1 = v2; v2 = v3; v3 = v4; v4 = v5; v5 = v6; v6 = v7; v7 = v8; v8 = xv_new;
    }
}

// Write only the final reserved slot; routed slots retain their FP32 partial sums.
extern "C" __global__ void fn_shared_scatter(const float* SHARED, float* Y, int D, int SLOTS) {
    const int r = blockIdx.x, j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j < D) Y[(static_cast<long long>(r) * SLOTS + SLOTS - 1) * D + j] = SHARED[static_cast<long long>(r) * D + j];
}

// Training alone keeps the up rows; the existing serving functions above stay byte-identical.
extern "C" __global__ void __launch_bounds__(256) fn_hc_upmix_up(const __nv_bfloat16* __restrict__ X, const float* __restrict__ XS,
                                                                 const uint4* __restrict__ W, const __nv_bfloat16* __restrict__ S,
                                                                 const __nv_bfloat16* __restrict__ B, const __nv_bfloat16* __restrict__ NORMED,
                                                                 __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                                                 __nv_bfloat16* __restrict__ UP, int M, int N, int K, int D, int SS) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int kg = K / 32;
    const int ld = K + 8;
    __nv_bfloat16* xt = reinterpret_cast<__nv_bfloat16*>(smem_raw);  // [16][K + 8]
    float* part = reinterpret_cast<float*>(smem_raw + 16 * ld * 2); // [SS][16][32] each stream's terms
    const int m0 = blockIdx.x * 16, j = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int e = threadIdx.x; e < 16 * (K / 8); e += blockDim.x) {
        const int rr = e / (K / 8), v = e % (K / 8), r = m0 + rr;
        *reinterpret_cast<uint4*>(xt + rr * ld + 8 * v) = r < M ? *reinterpret_cast<const uint4*>(X + static_cast<long long>(r) * K + 8 * v) : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();
    const int st = warp >> 1;
    const int row0 = st * D + j * 32;
    const int q0 = 2 * (warp & 1);  // this warp's two of the stream's four 8-column tiles
    float acc[4][4] = {};
#pragma unroll 5
    for (int grp = 0; grp < kg; ++grp) {
        uint32_t a[2][4];
        a_frags(xt + grp * 32, ld, a);
        const float xs0 = m0 + g < M ? XS[static_cast<long long>(m0 + g) * kg + grp] : 0.0f;
        const float xs1 = m0 + g + 8 < M ? XS[static_cast<long long>(m0 + g + 8) * kg + grp] : 0.0f;
#pragma unroll
        for (int q = q0; q < q0 + 2; ++q) {
            const int col = row0 + q * 8 + g;
            float p[4];
            group_dot(p, a, W[(static_cast<long long>(col / TILE_N) * kg + grp) * TILE_N + col % TILE_N]);
            const int n = row0 + q * 8 + 2 * t;
            const float s0 = bf(S[static_cast<long long>(grp) * N + n]), s1 = bf(S[static_cast<long long>(grp) * N + n + 1]);
            const float b0 = bf(B[static_cast<long long>(grp) * N + n]), b1 = bf(B[static_cast<long long>(grp) * N + n + 1]);
            acc[q][0] = __fmaf_rn(xs0, b0, __fmaf_rn(p[0], s0, acc[q][0]));
            acc[q][1] = __fmaf_rn(xs0, b1, __fmaf_rn(p[1], s1, acc[q][1]));
            acc[q][2] = __fmaf_rn(xs1, b0, __fmaf_rn(p[2], s0, acc[q][2]));
            acc[q][3] = __fmaf_rn(xs1, b1, __fmaf_rn(p[3], s1, acc[q][3]));
        }
    }
#pragma unroll
    for (int q = q0; q < q0 + 2; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int rr = g + 8 * (e >> 1), dd = q * 8 + 2 * t + (e & 1), r = m0 + rr;
            const float nv = r < M ? bf(NORMED[static_cast<long long>(r) * N + row0 + q * 8 + 2 * t + (e & 1)]) : 0.0f;
            const float u = rbf(acc[q][e]);
            if constexpr (true) {
                if (r < M) UP[static_cast<long long>(r) * N + row0 + q * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(u);
            }
            part[(st * 16 + rr) * 32 + dd] = rbf(__fmul_rn(bsig(u), nv));
        }
    __syncthreads();
    __shared__ float mixed_s[16][32];
    for (int e = threadIdx.x; e < 16 * 32; e += blockDim.x) {
        const int rr = e >> 5, dd = e & 31;
        float total = 0.0f;
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * 16 + rr) * 32 + dd]);
        const float m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        mixed_s[rr][dd] = m;
        if (m0 + rr < M) MIXED[static_cast<long long>(m0 + rr) * D + j * 32 + dd] = __float2bfloat16_rn(m);
    }
    __syncthreads();
    if (threadIdx.x < 16 && m0 + threadIdx.x < M) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, mixed_s[threadIdx.x][k]);
        XSM[static_cast<long long>(m0 + threadIdx.x) * (D / 32) + j] = sum;
    }
}


// ---- V17-B3b: L2-Strip-Tiled + uint4-Vectorized Layer-1 PLE (`TF_THOR_V17_PLE_FUSE=1`, default OFF, 0 bit diffs!) ----
namespace v17_ple {

__device__ __forceinline__ uint64_t evict_first() {
#if __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t evict_last() {
#if __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ld_evict_v4(const void* p, uint64_t hint) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(hint));
    return v;
#else
    (void)hint;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint4 ld_keep_v4(const void* p, uint64_t hint) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(hint));
    return v;
#else
    (void)hint;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ void st_cs_v4(void* p, uint4 v) {
#if __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

__device__ __forceinline__ void l2_discard_128(const void* p) {
#if __CUDA_ARCH__ >= 900
    asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(p) : "memory");
#else
    (void)p;
#endif
}

}  // namespace v17_ple

// V17 strip-aware PLE gate: pins H_strip + VALS_strip in L2 (`evict_last`) for immediately following ple_conv_vec_v17,
// streams KEYS with `evict_first`, and immediately issues hardware `discard.global.L2` on every consumed 128B KEYS line!
// Grid: dim3(m_strip, 1, 1), Block: dim3(128, 1, 1). 100% bit-exact to tf_thor_ple_gate_vec for D == 2048, S == 4.
extern "C" __global__ void __launch_bounds__(128, 4)
    tf_thor_ple_gate_vec_v17(const __nv_bfloat16* __restrict__ KEYS, const __nv_bfloat16* __restrict__ VALS,
                             const __nv_bfloat16* __restrict__ H, const float* __restrict__ NK,
                             const float* __restrict__ NQ, float* __restrict__ SG, float* __restrict__ RINV,
                             float eps, int r0_off) {
    __shared__ __align__(16) uint4 s_vals[256];
    __shared__ __align__(16) uint4 s_k[4][256];
    __shared__ __align__(16) uint4 s_h[4][256];
    const int r = r0_off + static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int s = tid >> 5;
    const int lane = tid & 31;
    const uint64_t pol_keep = v17_ple::evict_last();
    const uint64_t pol_evict = v17_ple::evict_first();

    const uint4* vp = reinterpret_cast<const uint4*>(VALS + static_cast<long long>(r) * 2048);
    s_vals[tid] = v17_ple::ld_keep_v4(vp + tid, pol_keep);
    s_vals[tid + 128] = v17_ple::ld_keep_v4(vp + tid + 128, pol_keep);

    const long long row = (static_cast<long long>(r) * 4 + s) * 2048;
    const uint4* kp = reinterpret_cast<const uint4*>(KEYS + row);
    const uint4* hp = reinterpret_cast<const uint4*>(H + row);
    const float* nkp = NK + s * 2048;
    const float* nqp = NQ + s * 2048;

    float kss_lo[8] = {}, kss_hi[8] = {}, qss_lo[8] = {}, qss_hi[8] = {};
    for (int c = 0; c < 8; ++c) {
        const int idx = c * 32 + lane;
        const uint4 kv = v17_ple::ld_evict_v4(kp + idx, pol_evict);
        const uint4 hv = v17_ple::ld_keep_v4(hp + idx, pol_keep);
        s_k[s][idx] = kv;
        s_h[s][idx] = hv;
        const uint32_t kw[4] = {kv.x, kv.y, kv.z, kv.w};
        const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
        if (c & 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float k0 = __uint_as_float(kw[j] << 16);
                const float k1 = __uint_as_float(kw[j] & 0xFFFF0000u);
                const float h0 = __uint_as_float(hw[j] << 16);
                const float h1 = __uint_as_float(hw[j] & 0xFFFF0000u);
                kss_hi[2 * j] = __fmaf_rn(k0, k0, kss_hi[2 * j]);
                kss_hi[2 * j + 1] = __fmaf_rn(k1, k1, kss_hi[2 * j + 1]);
                qss_hi[2 * j] = __fmaf_rn(h0, h0, qss_hi[2 * j]);
                qss_hi[2 * j + 1] = __fmaf_rn(h1, h1, qss_hi[2 * j + 1]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float k0 = __uint_as_float(kw[j] << 16);
                const float k1 = __uint_as_float(kw[j] & 0xFFFF0000u);
                const float h0 = __uint_as_float(hw[j] << 16);
                const float h1 = __uint_as_float(hw[j] & 0xFFFF0000u);
                kss_lo[2 * j] = __fmaf_rn(k0, k0, kss_lo[2 * j]);
                kss_lo[2 * j + 1] = __fmaf_rn(k1, k1, kss_lo[2 * j + 1]);
                qss_lo[2 * j] = __fmaf_rn(h0, h0, qss_lo[2 * j]);
                qss_lo[2 * j + 1] = __fmaf_rn(h1, h1, qss_lo[2 * j + 1]);
            }
        }
    }
    const float krinv = tf_common::rms_scale(fn_hc::ple_reduce_d2048(kss_lo, kss_hi), 2048, eps);
    const float qrinv = tf_common::rms_scale(fn_hc::ple_reduce_d2048(qss_lo, qss_hi), 2048, eps);

    const uint2* const sk2 = reinterpret_cast<const uint2*>(s_k[s]);
    const uint2* const sh2 = reinterpret_cast<const uint2*>(s_h[s]);
    float dot[4][4] = {};
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int chunk = p * 4 + q;
            const int d0 = chunk * 128 + lane * 4;
            const uint2 kv = sk2[chunk * 32 + lane];
            const uint2 hv = sh2[chunk * 32 + lane];
            const float4 nk = __ldg(reinterpret_cast<const float4*>(nkp + d0));
            const float4 nq = __ldg(reinterpret_cast<const float4*>(nqp + d0));
            const float kn0 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.x << 16), krinv), nk.x));
            const float kn1 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.x & 0xFFFF0000u), krinv), nk.y));
            const float kn2 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.y << 16), krinv), nk.z));
            const float kn3 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(kv.y & 0xFFFF0000u), krinv), nk.w));
            const float qn0 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.x << 16), qrinv), nq.x));
            const float qn1 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.x & 0xFFFF0000u), qrinv), nq.y));
            const float qn2 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.y << 16), qrinv), nq.z));
            const float qn3 = rbf(__fmul_rn(__fmul_rn(__uint_as_float(hv.y & 0xFFFF0000u), qrinv), nq.w));
            dot[q][0] = __fadd_rn(dot[q][0], rbf(__fmul_rn(kn0, qn0)));
            dot[q][1] = __fadd_rn(dot[q][1], rbf(__fmul_rn(kn1, qn1)));
            dot[q][2] = __fadd_rn(dot[q][2], rbf(__fmul_rn(kn2, qn2)));
            dot[q][3] = __fadd_rn(dot[q][3], rbf(__fmul_rn(kn3, qn3)));
        }
    }
    const float dot_sum = fn_hc::ple_reduce_d2048_v4(dot);
    float gate = rbf(__fdiv_rn(dot_sum, __fsqrt_rn(2048.0f)));
    const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
    gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
    const float sg = bsig(gate);

    __syncthreads();
    float gss_lo[8] = {}, gss_hi[8] = {};
    for (int c = 0; c < 8; ++c) {
        const uint4 vv = s_vals[c * 32 + lane];
        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
        if (c & 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv0 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] << 16)));
                const float gv1 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] & 0xFFFF0000u)));
                gss_hi[2 * j] = __fmaf_rn(gv0, gv0, gss_hi[2 * j]);
                gss_hi[2 * j + 1] = __fmaf_rn(gv1, gv1, gss_hi[2 * j + 1]);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv0 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] << 16)));
                const float gv1 = rbf(__fmul_rn(sg, __uint_as_float(vw[j] & 0xFFFF0000u)));
                gss_lo[2 * j] = __fmaf_rn(gv0, gv0, gss_lo[2 * j]);
                gss_lo[2 * j + 1] = __fmaf_rn(gv1, gv1, gss_lo[2 * j + 1]);
            }
        }
    }
    const float gss = fn_hc::ple_reduce_d2048(gss_lo, gss_hi);
    const float rinv = tf_common::rms_scale(gss, 2048, eps);
    __syncthreads();
    float* const s_out = reinterpret_cast<float*>(s_vals);
    if (lane == 0) {
        s_out[s] = sg;
        s_out[4 + s] = rinv;
    }
    __syncthreads();
    if (tid == 0) {
        *reinterpret_cast<float4*>(SG + static_cast<long long>(r) * 4) =
            make_float4(s_out[0], s_out[1], s_out[2], s_out[3]);
        *reinterpret_cast<float4*>(RINV + static_cast<long long>(r) * 4) =
            make_float4(s_out[4], s_out[5], s_out[6], s_out[7]);
    }
}

// V17 64-bit uint2-vectorized high-occupancy PLE dilated conv (4 BF16s/thread, 256 threads/CTA, 38.8 KiB SMEM,
// 9x uint2 REGISTER ring -> ZERO SMEM ring traffic, 4x fewer H/HOUT LDG/STGs than scalar ple_conv_vec, 0 spills!).
// Consumes L2-hot H_strip & VALS_strip cached by tf_thor_ple_gate_vec_v17; 100% bit-exact to tf_thor_ple_conv_vec.
// Grid: dim3(cdiv(m_strip, 64), D / 256, 1), Block: dim3(256, 1, 1).
extern "C" __global__ void __launch_bounds__(256, 3)
    tf_thor_ple_conv_vec_v17(const __nv_bfloat16* __restrict__ VALS, const float* __restrict__ SG,
                             const float* __restrict__ RINV, const float* __restrict__ NC,
                             const __nv_bfloat16* __restrict__ TAIL, const __nv_bfloat16* __restrict__ CW,
                             const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT,
                             __nv_bfloat16* __restrict__ NROW, int r0_strip, int m_strip, int total_R, int D,
                             int cut0, int cut1) {
    constexpr int S = 4;
    constexpr int NT = 9;
    constexpr int TR = 64;
    constexpr int TD = 256;
    __shared__ __align__(16) uint2 s_vals[TR + NT][TD / 4];  // 73 x 64 x 8B = 37,376 B
    __shared__ float s_sg[TR + NT][S];                       // 1,168 B
    __shared__ float s_rinv[TR + NT][S];                     // 1,168 B

    const int r0 = r0_strip + static_cast<int>(blockIdx.x) * TR;
    const int strip_end = r0_strip + m_strip;
    const int n_rows = min(TR, strip_end - r0);
    if (n_rows <= 0) return;
    const int d0 = static_cast<int>(blockIdx.y) * TD;
    const int tid = threadIdx.x;
    const int s = tid >> 6;         // 0..3 (64 threads / 2 warps per stream)
    const int t64 = tid & 63;       // 0..63 -> 4 BF16s per thread = 256 dims
    const int w = S * D;
    const int e4 = s * D + d0 + t64 * 4;
    const uint64_t pol_evict = v17_ple::evict_first();

    // Cooperatively load (TR + NT) x 32 uint4s of VALS (2,336 loads / 256 threads = 9-10 per thread).
    for (int idx = tid; idx < (TR + NT) * (TD / 8); idx += 256) {
        const int k = idx >> 5;
        const int v = idx & 31;
        const int rr = r0 + k - NT;
        uint4 loaded = make_uint4(0u, 0u, 0u, 0u);
        if (rr >= 0 && rr < total_R) {
            loaded = v17_ple::ld_evict_v4(VALS + static_cast<long long>(rr) * D + d0 + 8 * v, pol_evict);
        }
        *reinterpret_cast<uint4*>(&s_vals[k][2 * v]) = loaded;
    }
    for (int idx = tid; idx < (TR + NT) * S; idx += 256) {
        const int k = idx >> 2;
        const int st = idx & 3;
        const int rr = r0 + k - NT;
        if (rr >= 0 && rr < total_R) {
            s_sg[k][st] = __ldg(SG + static_cast<long long>(rr) * S + st);
            s_rinv[k][st] = __ldg(RINV + static_cast<long long>(rr) * S + st);
        } else {
            s_sg[k][st] = 0.0f;
            s_rinv[k][st] = 0.0f;
        }
    }
    const float4 nc4 = __ldg(reinterpret_cast<const float4*>(NC + e4));
    const uint2* cw_p = reinterpret_cast<const uint2*>(CW + static_cast<long long>(e4) * 4);
    const uint2 cw0 = __ldg(cw_p + 0);
    const uint2 cw1 = __ldg(cw_p + 1);
    const uint2 cw2 = __ldg(cw_p + 2);
    const uint2 cw3 = __ldg(cw_p + 3);
    __syncthreads();

    auto eval_hist = [&](int k) -> uint2 {
        const int at = r0 + k;
        if (at < NT) return *reinterpret_cast<const uint2*>(TAIL + static_cast<long long>(at) * w + e4);
        const int rr = at - NT;
        if (rr >= total_R) return make_uint2(0u, 0u);
        const uint2 vv = s_vals[k][t64];
        const float sg_k = s_sg[k][s];
        const float ri_k = s_rinv[k][s];
        const float g0 = rbf(__fmul_rn(sg_k, __uint_as_float(vv.x << 16)));
        const float g1 = rbf(__fmul_rn(sg_k, __uint_as_float(vv.x & 0xFFFF0000u)));
        const float g2 = rbf(__fmul_rn(sg_k, __uint_as_float(vv.y << 16)));
        const float g3 = rbf(__fmul_rn(sg_k, __uint_as_float(vv.y & 0xFFFF0000u)));
        const float x0 = rbf(__fmul_rn(__fmul_rn(g0, ri_k), nc4.x));
        const float x1 = rbf(__fmul_rn(__fmul_rn(g1, ri_k), nc4.y));
        const float x2 = rbf(__fmul_rn(__fmul_rn(g2, ri_k), nc4.z));
        const float x3 = rbf(__fmul_rn(__fmul_rn(g3, ri_k), nc4.w));
        return make_uint2(pack(x0, x1), pack(x2, x3));
    };

    uint2 v0 = eval_hist(0), v1 = eval_hist(1), v2 = eval_hist(2);
    uint2 v3 = eval_hist(3), v4 = eval_hist(4), v5 = eval_hist(5);
    uint2 v6 = eval_hist(6), v7 = eval_hist(7), v8 = eval_hist(8);

    auto ld_evict_u2 = [&](const void* p) -> uint2 {
#if __CUDA_ARCH__ >= 800
        uint2 r;
        asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                     : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol_evict));
        return r;
#else
        return *reinterpret_cast<const uint2*>(p);
#endif
    };
    auto st_cs_u2 = [](void* p, uint2 v) {
#if __CUDA_ARCH__ >= 800
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
#else
        *reinterpret_cast<uint2*>(p) = v;
#endif
    };

    for (int dr = 0; dr < n_rows; ++dr) {
        const int r = r0 + dr;
        const int k = dr + NT;
        const long long at_idx = static_cast<long long>(r) * w + e4;
        const uint2 hv = ld_evict_u2(H + at_idx);
        const uint2 vv = s_vals[k][t64];
        const float sg_k = s_sg[k][s];
        const float ri_k = s_rinv[k][s];

        const float g0 = rbf(__fmul_rn(sg_k, __uint_as_float(vv.x << 16)));
        const float g1 = rbf(__fmul_rn(sg_k, __uint_as_float(vv.x & 0xFFFF0000u)));
        const float g2 = rbf(__fmul_rn(sg_k, __uint_as_float(vv.y << 16)));
        const float g3 = rbf(__fmul_rn(sg_k, __uint_as_float(vv.y & 0xFFFF0000u)));
        const float x0 = rbf(__fmul_rn(__fmul_rn(g0, ri_k), nc4.x));
        const float x1 = rbf(__fmul_rn(__fmul_rn(g1, ri_k), nc4.y));
        const float x2 = rbf(__fmul_rn(__fmul_rn(g2, ri_k), nc4.z));
        const float x3 = rbf(__fmul_rn(__fmul_rn(g3, ri_k), nc4.w));

        float a0 = __fmaf_rn(__uint_as_float(cw0.x << 16), __uint_as_float(v0.x << 16), 0.0f);
        a0 = __fmaf_rn(__uint_as_float(cw0.x & 0xFFFF0000u), __uint_as_float(v3.x << 16), a0);
        a0 = __fmaf_rn(__uint_as_float(cw0.y << 16), __uint_as_float(v6.x << 16), a0);
        a0 = __fmaf_rn(__uint_as_float(cw0.y & 0xFFFF0000u), x0, a0);
        const float o0 = __fadd_rn(__uint_as_float(hv.x << 16), rbf(__fadd_rn(g0, fn_hc::rbf_silu_fast(rbf(a0)))));

        float a1 = __fmaf_rn(__uint_as_float(cw1.x << 16), __uint_as_float(v0.x & 0xFFFF0000u), 0.0f);
        a1 = __fmaf_rn(__uint_as_float(cw1.x & 0xFFFF0000u), __uint_as_float(v3.x & 0xFFFF0000u), a1);
        a1 = __fmaf_rn(__uint_as_float(cw1.y << 16), __uint_as_float(v6.x & 0xFFFF0000u), a1);
        a1 = __fmaf_rn(__uint_as_float(cw1.y & 0xFFFF0000u), x1, a1);
        const float o1 = __fadd_rn(__uint_as_float(hv.x & 0xFFFF0000u), rbf(__fadd_rn(g1, fn_hc::rbf_silu_fast(rbf(a1)))));

        float a2 = __fmaf_rn(__uint_as_float(cw2.x << 16), __uint_as_float(v0.y << 16), 0.0f);
        a2 = __fmaf_rn(__uint_as_float(cw2.x & 0xFFFF0000u), __uint_as_float(v3.y << 16), a2);
        a2 = __fmaf_rn(__uint_as_float(cw2.y << 16), __uint_as_float(v6.y << 16), a2);
        a2 = __fmaf_rn(__uint_as_float(cw2.y & 0xFFFF0000u), x2, a2);
        const float o2 = __fadd_rn(__uint_as_float(hv.y << 16), rbf(__fadd_rn(g2, fn_hc::rbf_silu_fast(rbf(a2)))));

        float a3 = __fmaf_rn(__uint_as_float(cw3.x << 16), __uint_as_float(v0.y & 0xFFFF0000u), 0.0f);
        a3 = __fmaf_rn(__uint_as_float(cw3.x & 0xFFFF0000u), __uint_as_float(v3.y & 0xFFFF0000u), a3);
        a3 = __fmaf_rn(__uint_as_float(cw3.y << 16), __uint_as_float(v6.y & 0xFFFF0000u), a3);
        a3 = __fmaf_rn(__uint_as_float(cw3.y & 0xFFFF0000u), x3, a3);
        const float o3 = __fadd_rn(__uint_as_float(hv.y & 0xFFFF0000u), rbf(__fadd_rn(g3, fn_hc::rbf_silu_fast(rbf(a3)))));

        const uint2 xnew = make_uint2(pack(x0, x1), pack(x2, x3));
        st_cs_u2(HOUT + at_idx, make_uint2(pack(o0, o1), pack(o2, o3)));
        const bool need_nrow = (r >= total_R - NT) ||
                               (cut0 > 0 && r < cut0 && r >= cut0 - NT) ||
                               (cut1 > 0 && r < cut1 && r >= cut1 - NT);
        if (need_nrow) st_cs_u2(NROW + at_idx, xnew);
        v0 = v1; v1 = v2; v2 = v3; v3 = v4; v4 = v5; v5 = v6; v6 = v7; v7 = v8; v8 = xnew;
    }
}
