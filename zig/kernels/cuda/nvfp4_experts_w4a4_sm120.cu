// NVFP4 x NVFP4 routed-expert prompt tiles on Blackwell block-scaled FP4 mma (m16n8k64, kind::mxf4nvf4).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "experts.cuh"
#include "mma4.cuh"
#include "nvfp4q.cuh"

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define TF_W4A4_NATIVE 1
#else
#define TF_W4A4_NATIVE 0
#endif

namespace tf_w4a4 {

constexpr int WM = 4;                  // M warps: 32 rows each
constexpr int WN = 2;                  // N warps: one 32-column block each
constexpr int BM = 32 * WM;            // 128 rows a pass
constexpr int THREADS = WM * WN * 32;  // 256
constexpr int STAGES = 4;
constexpr int BLK4 = 36;  // uint4 of one (column block, k32 group, matrix): 32 words, then 4 scale quads
[[maybe_unused]] constexpr int RT = 2;  // m16 tiles a warp

// A k64 step's staging: the rows' codes (32 bytes a row, two swizzled 16-byte chunks), their 4 scales, the weights.
template <int M>
struct Stage {
    uint4 a[BM * 2];
    uint32_t sa[BM];
    uint4 w[WN][2][M][BLK4];
};

__device__ __forceinline__ float max_nan(float a, float b) { return (a > b || a != a) ? a : b; }

// The codes of nibble i of a block's two words: positions {0,2,1,3,8,10,9,11} and {4,6,5,7,12,14,13,15}.
__device__ __forceinline__ uint32_t pack_block(const uint32_t (&c)[16], int tl) {
    constexpr int P[8] = {0, 2, 1, 3, 8, 10, 9, 11};
    uint32_t w = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) w |= c[P[i] + 4 * tl] << (4 * i);
    return w;
}

__device__ __forceinline__ void unpack8(const uint4& v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
    }
}

// A packed e4m3 scale quad with its sign bits cleared and the NaN byte (0x7F) read as the largest finite (0x7E).
__device__ __forceinline__ uint32_t clean_scales(uint32_t v) {
    v &= 0x7F7F7F7Fu;
    return v ^ (__vcmpeq4(v, 0x7F7F7F7Fu) & 0x01010101u);
}

template <int M, int EPI>
__device__ __forceinline__ void w4a4_body(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs,
                                          const float* __restrict__ xg, int slots, const uint4* __restrict__ W,
                                          const float* __restrict__ scale, int KG, int NB,
                                          const int* __restrict__ items, const int* __restrict__ counts,
                                          const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                                          int skip) {
#if TF_W4A4_NATIVE
    __shared__ __align__(16) Stage<M> st[STAGES];
    const int tid = threadIdx.x, lane = tid & 31, gq = lane >> 2, t = lane & 3, warp = tid >> 5;
    const int wm = warp & (WM - 1), wn = warp / WM;
    const int groups = (NB + WN - 1) / WN;
    const int it = blockIdx.x / groups, cg = blockIdx.x - it * groups;
    if (it >= __ldg(counts)) return;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) return;
    const int cb = cg * WN + wn;
    const bool col_ok = cb < NB;
    const int steps = KG >> 1;
    const size_t row_code_bytes = static_cast<size_t>(KG) * 16;
    const size_t row_scale_bytes = static_cast<size_t>(KG) * 2;
    const uint32_t sel = (t & 2) ? 0x3175u : 0x6420u;
    const uint4* wsrc[WN];
#pragma unroll
    for (int w = 0; w < WN; ++w)
        wsrc[w] = W + (static_cast<size_t>(e) * NB + min(cg * WN + w, NB - 1)) * static_cast<size_t>(KG) * (M * BLK4);
    const int arow = tid >> 1, half = tid & 1;

    for (int r0 = 0; r0 < cnt; r0 += BM) {
        const int left = cnt - r0;
        // loader roles: thread tid copies half of row arow's codes, and (tid < BM) row tid's four scales
        const uint8_t* a_src = nullptr;
        const uint8_t* s_src = nullptr;
        if (arow < left) {
            const int pr = __ldg(members + first + r0 + arow);
            a_src = xc + static_cast<size_t>(slots ? pr / slots : pr) * row_code_bytes + half * 16;
        }
        if (tid < BM && tid < left) {
            const int pr = __ldg(members + first + r0 + tid);
            s_src = xs + static_cast<size_t>(slots ? pr / slots : pr) * row_scale_bytes;
        }
        auto load = [&](int stage, int ks) {
            Stage<M>& s = st[stage];
            if (a_src) tf_common::cp16(&s.a[arow * 2 + (half ^ ((arow >> 2) & 1))], a_src + ks * 32);
            if (s_src) tf_common::cp4(&s.sa[tid], s_src + ks * 4);
            uint4* wd = &s.w[0][0][0][0];
#pragma unroll
            for (int c = tid; c < WN * 2 * M * BLK4; c += THREADS) {
                const int w = c / (2 * M * BLK4);
                tf_common::cp16(wd + c, wsrc[w] + static_cast<size_t>(ks) * (2 * M * BLK4) + (c - w * 2 * M * BLK4));
            }
        };

        float acc[M][RT][NTW][4];
#pragma unroll
        for (int m = 0; m < M; ++m)
#pragma unroll
            for (int i = 0; i < RT; ++i)
#pragma unroll
                for (int j = 0; j < NTW; ++j) acc[m][i][j][0] = acc[m][i][j][1] = acc[m][i][j][2] = acc[m][i][j][3] = 0.f;

#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < steps) load(s, s);
            tf_common::cp_commit();
        }
        const bool live = col_ok && wm * 32 < left;
        for (int step = 0; step < steps; ++step) {
            tf_common::cp_wait<STAGES - 2>();
            __syncthreads();
            if (step + STAGES - 1 < steps) load((step + STAGES - 1) % STAGES, step + STAGES - 1);
            tf_common::cp_commit();
            if (!live) continue;
            const Stage<M>& s = st[step % STAGES];
            uint32_t a[RT][4], sa[RT];
#pragma unroll
            for (int i = 0; i < RT; ++i) {
                const int row0 = wm * 32 + i * 16 + gq, row1 = row0 + 8;
                const bool v0 = row0 < left, v1 = row1 < left;
                const int swz = (gq >> 2) & 1;
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&s.a[row0 * 2 + swz]);
                const uint32_t* p0b = reinterpret_cast<const uint32_t*>(&s.a[row0 * 2 + (1 ^ swz)]);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&s.a[row1 * 2 + swz]);
                const uint32_t* p1b = reinterpret_cast<const uint32_t*>(&s.a[row1 * 2 + (1 ^ swz)]);
                a[i][0] = v0 ? p0[t] : 0u;
                a[i][1] = v1 ? p1[t] : 0u;
                a[i][2] = v0 ? p0b[t] : 0u;
                a[i][3] = v1 ? p1b[t] : 0u;
                const int srow = wm * 32 + i * 16 + gq + 8 * (t & 1);
                sa[i] = srow < left ? s.sa[srow] : 0u;
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                uint32_t b[NTW][2], sb[NTW];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint4 wv = s.w[wn][r][m][lane];
#pragma unroll
                    for (int j = 0; j < NTW; ++j) {
                        const uint32_t w = comp(wv, j);
                        b[j][r] = __byte_perm(w, __shfl_xor_sync(0xffffffffu, w, 2), sel);
                    }
                }
                const uint4 s0 = s.w[wn][0][m][32 + (gq >> 1)], s1 = s.w[wn][1][m][32 + (gq >> 1)];
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    const int bp = (j & 1) * 2 + (gq & 1);
                    const uint32_t sl = bp | ((4 + bp) << 4);
                    const uint32_t p0 = __byte_perm(comp(s0, j >> 1), comp(s0, 2 + (j >> 1)), sl) & 0xFFFFu;
                    const uint32_t p1 = __byte_perm(comp(s1, j >> 1), comp(s1, 2 + (j >> 1)), sl) & 0xFFFFu;
                    sb[j] = clean_scales(p0 | (p1 << 16));
                }
#pragma unroll
                for (int j = 0; j < NTW; ++j)
#pragma unroll
                    for (int i = 0; i < RT; ++i) mma4::mma_fp4(acc[m][i][j], a[i], b[j][0], b[j][1], sa[i], sb[j]);
            }
        }
        tf_common::cp_wait<0>();
        __syncthreads();
        if (live) {
#pragma unroll
            for (int i = 0; i < RT; ++i) {
                const int row0 = wm * 32 + i * 16 + gq, row1 = row0 + 8;
                const bool v0 = row0 < left, v1 = row1 < left;
                const int pr0 = v0 ? __ldg(members + first + r0 + row0) : 0;
                const int pr1 = v1 ? __ldg(members + first + r0 + row1) : 0;
                const float g0 = v0 ? __ldg(xg + (slots ? pr0 / slots : pr0)) : 0.f;
                const float g1 = v1 ? __ldg(xg + (slots ? pr1 / slots : pr1)) : 0.f;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float gs = __ldg(scale + e * M + m);
#pragma unroll
                    for (int j = 0; j < NTW; ++j) {
                        acc[m][i][j][0] *= gs * g0;
                        acc[m][i][j][1] *= gs * g0;
                        acc[m][i][j][2] *= gs * g1;
                        acc[m][i][j][3] *= gs * g1;
                    }
                }
                epilogue<EPI, M, RT>(acc, i, out, N, cb * COLS + 2 * t, pr0, pr1, v0, v1, limit);
            }
        }
    }
#else
    __trap();
#endif
}

}  // namespace tf_w4a4

// Quantize BF16 rows to NVFP4 (one warp per row): global scale 2688/amax, e4m3 block scales, inv_g[row] = 1/g.
extern "C" __global__ void __launch_bounds__(256)
    tf_nvfp4_quant_act_b16(const __nv_bfloat16* __restrict__ x, int ldx, int rows, int K, uint8_t* __restrict__ codes,
                           uint8_t* __restrict__ scales, float* __restrict__ inv_g) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int nblk = K >> 4;
    const uint4* src = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx);
    float amax = 0.0f;
    for (int b = lane; b < nblk; b += 32) {
        float f[16];
        tf_w4a4::unpack8(__ldg(src + 2 * b), f);
        tf_w4a4::unpack8(__ldg(src + 2 * b + 1), f + 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = tf_w4a4::max_nan(amax, fabsf(f[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = tf_w4a4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float g = 1.0f;
    if (amax > 0.0f && amax <= 3.0e38f) {
        const float c = 2688.0f / amax;
        if (c <= 3.0e38f) g = c;
    }
    if (lane == 0) inv_g[row] = 1.0f / g;
    for (int b = lane; b < nblk; b += 32) {
        float f[16];
        tf_w4a4::unpack8(__ldg(src + 2 * b), f);
        tf_w4a4::unpack8(__ldg(src + 2 * b + 1), f + 8);
        float bm = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) bm = tf_w4a4::max_nan(bm, fabsf(f[i]));
        const nvfp4q::Scale sc = nvfp4q::block_scale(bm, g);
        uint32_t c[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) c[i] = nvfp4q::e2m1(f[i] * sc.mul);
        *reinterpret_cast<uint2*>(codes + static_cast<size_t>(row) * (K >> 1) + b * 8) =
            make_uint2(tf_w4a4::pack_block(c, 0), tf_w4a4::pack_block(c, 1));
        scales[static_cast<size_t>(row) * nblk + b] = static_cast<uint8_t>(sc.sf8);
    }
}

// SwiGLU gate-up (bf16 out) and fp32 down keeping the FACT128 ABI.
extern "C" __global__ void __launch_bounds__(tf_w4a4::THREADS, 2)
    tf_nvfp4_w4a4_swiglu_sm120(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs,
                               const float* __restrict__ xg, int slots, const uint4* __restrict__ W,
                               const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                               const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                               int N, float limit, int skip) {
    tf_w4a4::w4a4_body<2, 2>(xc, xs, xg, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);
}

extern "C" __global__ void __launch_bounds__(tf_w4a4::THREADS, 2)
    tf_nvfp4_w4a4_down_f32_sm120(const uint8_t* __restrict__ xc, const uint8_t* __restrict__ xs,
                                 const float* __restrict__ xg, int slots, const uint4* __restrict__ W,
                                 const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
                                 const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                                 int N, float limit, int skip) {
    tf_w4a4::w4a4_body<1, 0>(xc, xs, xg, slots, W, scale, KG, NB, items, counts, members, out, N, limit, skip);
}
