// Volta (sm_70) affine 4-bit projections on mma.m8n8k4 with exact BF16->FP16 row scaling and FP32 group factors.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "common/volta_mma.cuh"

namespace tf_qmm_volta {

using namespace tf_volta;

constexpr int THREADS = 128;
constexpr int COLS = 128;
constexpr int PREP_THREADS = 256;

// Repack MLX (n, k/8) words -> Volta [npad/32][kg][32 cols][8 u32]; cols >= n zeroed.
extern "C" __global__ void tf_volta_pack4_words(const uint32_t* __restrict__ src, int n, int k8, int kg, int npad,
                                                uint32_t* __restrict__ dst) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(npad) * k8;
    if (idx >= total) return;
    const int wi = static_cast<int>(idx & 7);
    const int col32 = static_cast<int>((idx >> 3) & 31);
    const long long tg = idx >> 8;
    const int g = static_cast<int>(tg % kg);
    const int tile = static_cast<int>(tg / kg);
    const int col = tile * 32 + col32;
    dst[idx] = col < n ? src[static_cast<long long>(col) * k8 + static_cast<long long>(g) * 8 + wi] : 0u;
}

// Repack MLX (n, kg) bf16 scales or biases -> Volta [npad/32][kg][32 cols]; cols >= n zeroed.
extern "C" __global__ void tf_volta_pack4_scales(const uint16_t* __restrict__ src, int n, int kg, int npad,
                                                 uint16_t* __restrict__ dst) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(npad) * kg;
    if (idx >= total) return;
    const int col32 = static_cast<int>(idx & 31);
    const long long tg = idx >> 5;
    const int g = static_cast<int>(tg % kg);
    const int tile = static_cast<int>(tg / kg);
    const int col = tile * 32 + col32;
    dst[idx] = col < n ? src[static_cast<long long>(col) * kg + g] : 0u;
}

// Per-row BF16 -> scaled FP16 (row-major or fragment order) plus rs[m] = 2^e and optional FP32 group sums xs[m, kg].
template <bool FRAG>
__device__ __forceinline__ void prep_body(const uint16_t* __restrict__ x, int M, int K, int ldx,
                                          __half* __restrict__ out, float* __restrict__ rs, float* __restrict__ xs) {
    const int row = blockIdx.x;
    const int C = K / 8;
    const long long base = FRAG ? static_cast<long long>(row >> 3) * C * 64 + (row & 7) * 8
                                : static_cast<long long>(row) * K;
    if (row >= M) {
        for (int c = threadIdx.x; c < C; c += PREP_THREADS) {
            const long long dst = base + static_cast<long long>(c) * (FRAG ? 64 : 8);
            *reinterpret_cast<uint4*>(out + dst) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }
    const uint16_t* xr = x + static_cast<long long>(row) * ldx;
    float amax = 0.0f;
    for (int c = threadIdx.x; c < C; c += PREP_THREADS) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + static_cast<long long>(c) * 8);
        const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            amax = fmaxf(amax, fabsf(bf2f(static_cast<uint16_t>(w4[h] & 0xFFFFu))));
            amax = fmaxf(amax, fabsf(bf2f(static_cast<uint16_t>(w4[h] >> 16))));
        }
    }
    __shared__ float red[PREP_THREADS / 32];
    const int e = row_exponent(block_max(amax, red));
    const int neg_e = -e;
    for (int c = threadIdx.x; c < C; c += PREP_THREADS) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + static_cast<long long>(c) * 8);
        const uint4 o = make_uint4(
            bf2_to_h2_scaled(v.x, neg_e), bf2_to_h2_scaled(v.y, neg_e),
            bf2_to_h2_scaled(v.z, neg_e), bf2_to_h2_scaled(v.w, neg_e));
        const long long dst = base + static_cast<long long>(c) * (FRAG ? 64 : 8);
        *reinterpret_cast<uint4*>(out + dst) = o;
    }
    if (threadIdx.x == 0) rs[row] = ldexpf(1.0f, e);
    if (xs != nullptr) {
        const int KG = K / 64;
        for (int g = threadIdx.x; g < KG; g += PREP_THREADS) {
            const uint4* gp = reinterpret_cast<const uint4*>(xr + static_cast<long long>(g) * 64);
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint4 v = gp[c];
                const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    s += bf2f(static_cast<uint16_t>(w4[h] & 0xFFFFu));
                    s += bf2f(static_cast<uint16_t>(w4[h] >> 16));
                }
            }
            xs[static_cast<long long>(row) * KG + g] = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(PREP_THREADS) tf_volta_prep(
        const uint16_t* __restrict__ x, int M, int K, int ldx, __half* __restrict__ out, float* __restrict__ rs,
        float* __restrict__ xs) {
    prep_body<false>(x, M, K, ldx, out, rs, xs);
}

extern "C" __global__ void __launch_bounds__(PREP_THREADS) tf_volta_prep_frag(
        const uint16_t* __restrict__ x, int M, int K, int ldx, __half* __restrict__ out, float* __restrict__ rs,
        float* __restrict__ xs) {
    prep_body<true>(x, M, K, ldx, out, rs, xs);
}

// Fetch the 4 FP32 scales and 4 FP32 biases needed by this lane's mma884 D fragment from its quadpair.
__device__ __forceinline__ void quadpair_sb(float my_s, float my_b, int lane, float (&sv)[4], float (&bv)[4]) {
    const int q = (lane >> 2) & 3;
    const int pair = (lane >> 1) & 1;
    const int src[4] = {4 * q + 2 * pair, 4 * q + 2 * pair + 1, 16 + 4 * q + 2 * pair, 16 + 4 * q + 2 * pair + 1};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sv[j] = __shfl_sync(0xffffffffu, my_s, src[j]);
        bv[j] = __shfl_sync(0xffffffffu, my_b, src[j]);
    }
}

// Decode/verify mma.m8n8k4 kernel: MT 8-row tiles, 128 output cols/block, deterministic K-split by (N, K).
template <int MT, bool FRAG>
__device__ __forceinline__ void decode_body(
        const __half* __restrict__ X, const float* __restrict__ RS, const float* __restrict__ XS,
        const uint32_t* __restrict__ W, const uint16_t* __restrict__ S, const uint16_t* __restrict__ B,
        void* __restrict__ OUT, float* __restrict__ PART, int M, int N, int K, int gper, int sk, int f32) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int q = (lane >> 2) & 3;
    const int idx = (lane & 3) + 4 * (lane >= 16);
    const int s = blockIdx.y;
    const int m0 = blockIdx.z * 8 * MT;
    const int g0 = s * gper;
    const int g1 = g0 + gper;
    const int KG = K / 64;
    const int K8 = K / 8;
    const int cbase = blockIdx.x * COLS + warp * 32 + q * 8;
    const int col = cbase + idx;
    const bool nok = col < N;
    const int c32 = nok ? col : 0;
    const uint4* wp = reinterpret_cast<const uint4*>(W + ((static_cast<long long>(c32 >> 5) * KG * 32) + (c32 & 31)) * 8);
    const uint16_t* sp = S + static_cast<long long>(c32 >> 5) * KG * 32 + (c32 & 31);
    const uint16_t* bp = B + static_cast<long long>(c32 >> 5) * KG * 32 + (c32 & 31);

    const __half* xr[MT];
    bool rok[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if constexpr (FRAG) {
            rok[t] = m0 + t * 8 < M;
            xr[t] = X + static_cast<long long>(rok[t] ? (m0 >> 3) + t : 0) * K8 * 64 + idx * 8;
        } else {
            const int r = m0 + t * 8 + idx;
            rok[t] = r < M;
            xr[t] = X + static_cast<long long>(rok[t] ? r : 0) * K;
        }
    }
    const int row0_in_tile = (lane & 1) + 4 * (lane >= 16);
    float rsv[MT][2];
    int mrow[MT][2];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        mrow[t][0] = m0 + t * 8 + row0_in_tile;
        mrow[t][1] = mrow[t][0] + 2;
        rsv[t][0] = mrow[t][0] < M ? RS[mrow[t][0]] : 0.0f;
        rsv[t][1] = mrow[t][1] < M ? RS[mrow[t][1]] : 0.0f;
    }

    float acc[MT][8];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;

    uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = c0;
    uint16_t cs = 0, cb = 0;
    if (nok && g0 < g1) {
        c0 = __ldcs(wp + static_cast<long long>(g0) * 64);
        c1 = __ldcs(wp + static_cast<long long>(g0) * 64 + 1);
        cs = __ldg(sp + static_cast<long long>(g0) * 32);
        cb = __ldg(bp + static_cast<long long>(g0) * 32);
    }
    for (int g = g0; g < g1; ++g) {
        uint4 n0 = make_uint4(0u, 0u, 0u, 0u), n1 = n0;
        uint16_t ns = 0, nb = 0;
        if (nok && g + 1 < g1) {
            n0 = __ldcs(wp + static_cast<long long>(g + 1) * 64);
            n1 = __ldcs(wp + static_cast<long long>(g + 1) * 64 + 1);
            ns = __ldg(sp + static_cast<long long>(g + 1) * 32);
            nb = __ldg(bp + static_cast<long long>(g + 1) * 32);
        }
        float d[MT][8];
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) d[t][i] = 0.0f;
        const uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const uint4 qh = unpack8_q(words[wi]);
            const int k = g * 64 + wi * 8;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const uint4 a = rok[t] ? __ldg(reinterpret_cast<const uint4*>(
                                             xr[t] + (FRAG ? static_cast<long long>(k >> 3) * 64 : static_cast<long long>(k))))
                                       : make_uint4(0u, 0u, 0u, 0u);
                mma884(d[t], a.x, a.y, qh.x, qh.y);
                mma884(d[t], a.z, a.w, qh.z, qh.w);
            }
        }
        float sv[4], bv[4];
        quadpair_sb(bf2f(cs), bf2f(cb), lane, sv, bv);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float xs0 = mrow[t][0] < M ? __ldg(XS + static_cast<long long>(mrow[t][0]) * KG + g) : 0.0f;
            const float xs1 = mrow[t][1] < M ? __ldg(XS + static_cast<long long>(mrow[t][1]) * KG + g) : 0.0f;
            const float xsv[2] = {xs0, xs1};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = (i >> 1) & 1;
                const int c = (i & 1) | ((i >> 1) & 2);
                acc[t][i] = fmaf(xsv[r], bv[c], fmaf(d[t][i] * rsv[t][r], sv[c], acc[t][i]));
            }
        }
        c0 = n0;
        c1 = n1;
        cs = ns;
        cb = nb;
    }

#pragma unroll
    for (int t = 0; t < MT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + t * 8 + (lane & 1) + 2 * ((i >> 1) & 1) + 4 * (lane >= 16);
            const int n = cbase + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
            if (m >= M || n >= N) continue;
            const float v = acc[t][i];
            if (sk > 1) PART[(static_cast<long long>(s) * M + m) * N + n] = v;
            else if (f32) static_cast<float*>(OUT)[static_cast<long long>(m) * N + n] = v;
            else static_cast<__nv_bfloat16*>(OUT)[static_cast<long long>(m) * N + n] = __float2bfloat16_rn(v);
        }
    }
}

extern "C" __global__ void __launch_bounds__(THREADS) tf_volta_qmm4_mt1(
        const __half* __restrict__ X, const float* __restrict__ RS, const float* __restrict__ XS,
        const uint32_t* __restrict__ W, const uint16_t* __restrict__ S, const uint16_t* __restrict__ B,
        void* __restrict__ OUT, float* __restrict__ PART, int M, int N, int K, int gper, int sk, int f32) {
    decode_body<1, false>(X, RS, XS, W, S, B, OUT, PART, M, N, K, gper, sk, f32);
}

extern "C" __global__ void __launch_bounds__(THREADS) tf_volta_qmm4_mt1_frag(
        const __half* __restrict__ X, const float* __restrict__ RS, const float* __restrict__ XS,
        const uint32_t* __restrict__ W, const uint16_t* __restrict__ S, const uint16_t* __restrict__ B,
        void* __restrict__ OUT, float* __restrict__ PART, int M, int N, int K, int gper, int sk, int f32) {
    decode_body<1, true>(X, RS, XS, W, S, B, OUT, PART, M, N, K, gper, sk, f32);
}

extern "C" __global__ void __launch_bounds__(THREADS) tf_volta_qmm4_mt2_frag(
        const __half* __restrict__ X, const float* __restrict__ RS, const float* __restrict__ XS,
        const uint32_t* __restrict__ W, const uint16_t* __restrict__ S, const uint16_t* __restrict__ B,
        void* __restrict__ OUT, float* __restrict__ PART, int M, int N, int K, int gper, int sk, int f32) {
    decode_body<2, true>(X, RS, XS, W, S, B, OUT, PART, M, N, K, gper, sk, f32);
}

extern "C" __global__ void __launch_bounds__(THREADS) tf_volta_qmm4_mt4_frag(
        const __half* __restrict__ X, const float* __restrict__ RS, const float* __restrict__ XS,
        const uint32_t* __restrict__ W, const uint16_t* __restrict__ S, const uint16_t* __restrict__ B,
        void* __restrict__ OUT, float* __restrict__ PART, int M, int N, int K, int gper, int sk, int f32) {
    decode_body<4, true>(X, RS, XS, W, S, B, OUT, PART, M, N, K, gper, sk, f32);
}

// Sum split-K slices strictly in ascending order 0..sk-1 in FP32, then round once to BF16 (or store FP32).
extern "C" __global__ void __launch_bounds__(256) tf_volta_reduce(
        const float* __restrict__ part, void* __restrict__ out, long long total, int sk, int f32) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float a = part[i];
    for (int s = 1; s < sk; ++s) a += part[static_cast<long long>(s) * total + i];
    if (f32) static_cast<float*>(out)[i] = a;
    else static_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(a);
}

// Prompt tiled GEMM: BM=64, BN=128, 2x4 warps (256 threads), shared X stage, factored FP32 group scale/bias.
extern "C" __global__ void __launch_bounds__(256) tf_volta_qmm4_prefill(
        const __half* __restrict__ X, const float* __restrict__ RS, const float* __restrict__ XS,
        const uint32_t* __restrict__ W, const uint16_t* __restrict__ S, const uint16_t* __restrict__ B,
        void* __restrict__ OUT, int M, int N, int K, int f32) {
    constexpr int BM = 64, BN = 128, WN = 4, MT = 4, XSTRIDE = 72;
    __shared__ __align__(16) __half xs_buf[2][BM * XSTRIDE];
    __shared__ __align__(16) uint32_t ws_buf[2][BN * 8];
    __shared__ __align__(16) uint16_t ss_buf[2][BN];
    __shared__ __align__(16) uint16_t bs_buf[2][BN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WN;
    const int wn = warp % WN;
    const int q = (lane >> 2) & 3;
    const int idx = (lane & 3) + 4 * (lane >= 16);
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int KG = K / 64;

    auto load_stage = [&](int st, int g) {
        // 64 rows * 8 chunks of 8 halfs = 512 uint4 loads -> 2 per thread.
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c = tid + p * 256;
            const int r = c >> 3;
            const int ch = c & 7;
            const uint4 val = (m0 + r < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<long long>(m0 + r) * K + g * 64 + ch * 8))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(xs_buf[st] + r * XSTRIDE + ch * 8) = val;
        }
        // 128 cols * 8 words = 256 uint4 loads -> 1 per thread from Volta [tile32][KG][32][8].
        const int col = tid >> 1;
        const int half_w = tid & 1;
        const int gcol = n0 + col;
        const uint4 wv = (gcol < N)
            ? __ldcs(reinterpret_cast<const uint4*>(W + ((static_cast<long long>(gcol >> 5) * KG * 32) + (gcol & 31)) * 8 +
                                                    static_cast<long long>(g) * 256) + half_w)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(ws_buf[st] + col * 8 + half_w * 4) = wv;
        if (tid < BN) {
            const int sc = n0 + tid;
            ss_buf[st][tid] = sc < N ? __ldg(S + static_cast<long long>(sc >> 5) * KG * 32 + static_cast<long long>(g) * 32 + (sc & 31)) : 0u;
            bs_buf[st][tid] = sc < N ? __ldg(B + static_cast<long long>(sc >> 5) * KG * 32 + static_cast<long long>(g) * 32 + (sc & 31)) : 0u;
        }
    };

    const int row0_in_tile = (lane & 1) + 4 * (lane >= 16);
    float rsv[MT][2];
    int mrow[MT][2];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        mrow[t][0] = m0 + wm * 32 + t * 8 + row0_in_tile;
        mrow[t][1] = mrow[t][0] + 2;
        rsv[t][0] = mrow[t][0] < M ? RS[mrow[t][0]] : 0.0f;
        rsv[t][1] = mrow[t][1] < M ? RS[mrow[t][1]] : 0.0f;
    }

    float acc[MT][8];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;

    if (KG > 0) load_stage(0, 0);
    __syncthreads();

    const int lcol = wn * 32 + q * 8 + idx;
    for (int g = 0; g < KG; ++g) {
        const int cur = g & 1;
        const int nxt = cur ^ 1;
        if (g + 1 < KG) load_stage(nxt, g + 1);
        const uint4 c0 = *reinterpret_cast<const uint4*>(ws_buf[cur] + lcol * 8);
        const uint4 c1 = *reinterpret_cast<const uint4*>(ws_buf[cur] + lcol * 8 + 4);
        const float my_s = bf2f(ss_buf[cur][lcol]);
        const float my_b = bf2f(bs_buf[cur][lcol]);
        float d[MT][8];
#pragma unroll
        for (int t = 0; t < MT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) d[t][i] = 0.0f;
        const uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const uint4 qh = unpack8_q(words[wi]);
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                const int r = wm * 32 + t * 8 + idx;
                const uint4 a = *reinterpret_cast<const uint4*>(xs_buf[cur] + r * XSTRIDE + wi * 8);
                mma884(d[t], a.x, a.y, qh.x, qh.y);
                mma884(d[t], a.z, a.w, qh.z, qh.w);
            }
        }
        float sv[4], bv[4];
        quadpair_sb(my_s, my_b, lane, sv, bv);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            const float xs0 = mrow[t][0] < M ? __ldg(XS + static_cast<long long>(mrow[t][0]) * KG + g) : 0.0f;
            const float xs1 = mrow[t][1] < M ? __ldg(XS + static_cast<long long>(mrow[t][1]) * KG + g) : 0.0f;
            const float xsv[2] = {xs0, xs1};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = (i >> 1) & 1;
                const int c = (i & 1) | ((i >> 1) & 2);
                acc[t][i] = fmaf(xsv[r], bv[c], fmaf(d[t][i] * rsv[t][r], sv[c], acc[t][i]));
            }
        }
        __syncthreads();
    }

    const int cbase = n0 + wn * 32 + q * 8;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = m0 + wm * 32 + t * 8 + (lane & 1) + 2 * ((i >> 1) & 1) + 4 * (lane >= 16);
            const int n = cbase + (i & 1) + 2 * ((lane >> 1) & 1) + 4 * (i >> 2);
            if (m >= M || n >= N) continue;
            const float v = acc[t][i];
            if (f32) static_cast<float*>(OUT)[static_cast<long long>(m) * N + n] = v;
            else static_cast<__nv_bfloat16*>(OUT)[static_cast<long long>(m) * N + n] = __float2bfloat16_rn(v);
        }
    }
}

}  // namespace tf_qmm_volta
