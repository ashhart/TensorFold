// Small-M (M <= 16) MXFP8 HC decode kernels: 2-warp SK=8 down+act and 128/64-CTA up+mix, exact qmmf+hc bits.
#pragma once

#include "common/fp_pairs.cuh"
#include "flashnext_hcn.cuh"

namespace hcn {

__device__ __forceinline__ float bsig(float x) { return rbf(tf_glue::tf_sigmoid(x)); }

__device__ __forceinline__ float e8m0f(uint8_t b) {
    return __uint_as_float(b == 0 ? 0x00400000u : b == 255 ? 0x7FC00000u : uint32_t(b) << 23);
}

__device__ __forceinline__ uint32_t comp4(const uint4& v, int c) {
    return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w;
}

__device__ __forceinline__ uint64_t hcn_evict_first_pol() { return tf_common::ld_nc_evict_pol(); }

__device__ __forceinline__ uint4 hcn_ldg_u4_evict(const uint4* p, uint64_t pol) {
    return tf_common::ld_nc_evict(p, pol);
}

// 2-warp (64t, 16 cols/CTA) SK=8 MXFP8 HC down + fused last-CTA reduce_act (RZ rounds ACT toward zero for control).
template <bool RZ = false>
__device__ __forceinline__ void down_act_2w_sk8_mxfp8_dec16_body(
    const __nv_bfloat16* __restrict__ X, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    float* __restrict__ PART, int* __restrict__ CNT, __nv_bfloat16* __restrict__ ACT,
    __nv_bfloat16* __restrict__ INJ, int M, int N, int K, int LOW, int HAS_INJ) {
    constexpr int KG_CHUNK = 4, BM = 16, K_CHUNK = KG_CHUNK * 64;
    qmm_frag::grid_launch();
    __shared__ __align__(128) unsigned char xsh[2][BM * K_CHUNK * 2];
    __shared__ int done;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g8 = lane >> 2, t4 = lane & 3;
    const int nt16 = (N + 15) >> 4;
    const int slice = static_cast<int>(blockIdx.x) / nt16;
    const int n16 = static_cast<int>(blockIdx.x) % nt16;
    const int n8 = n16 * 2 + warp;
    const bool n_ok = n8 * 8 < N;
    const int KG = K >> 6, SK = 8, per = KG >> 3, g0 = slice * per;

    const int tb = n8 >> 3, j8 = n8 & 7;
    const uint4* wp = W + static_cast<size_t>(tb) * KG * 256 + j8 * 32 + lane;
    const uint8_t* sp_d = BS + static_cast<size_t>(tb) * KG * 128 + (j8 * 8 + 2 * t4) * 2;
    const uint64_t wpol = hcn_evict_first_pol();

    uint4 bw[4];
    uint32_t bs[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        bw[g] = n_ok ? hcn_ldg_u4_evict(wp + static_cast<size_t>(g0 + g) * 256, wpol) : make_uint4(0u, 0u, 0u, 0u);
        bs[g] = n_ok ? __ldg(reinterpret_cast<const uint32_t*>(sp_d + static_cast<size_t>(g0 + g) * 128)) : 0u;
    }
    const int r_lim = M <= 8 ? 8 : 16;
    if (M < r_lim) {
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint4* z = reinterpret_cast<uint4*>(xsh[b]);
            for (int c = M * (K_CHUNK / 8) + tid; c < r_lim * (K_CHUNK / 8); c += 64) z[c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    qmm_frag::grid_wait();

    auto load_x = [&](int buf, int gbase) {
        for (int c = tid; c < M * (K_CHUNK / 8); c += 64) {
            const int r = c / (K_CHUNK / 8), cc = c % (K_CHUNK / 8), g = cc >> 3, ch = cc & 7;
            cp16(xsh[buf] + r * (K_CHUNK * 2) + g * 128 + swz<8>(r, ch) * 16,
                 X + static_cast<size_t>(r) * K + gbase * 64 + cc * 8);
        }
        commit();
    };
    load_x(0, g0);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_l4 = lane >> 4;
    const int bursts = per >> 2;
    for (int bi = 0; bi < bursts; ++bi) {
        const int cur = bi & 1, nxt = cur ^ 1;
        uint4 bwn[4];
        uint32_t bsn[4];
        if (bi + 1 < bursts) {
            const int gn = g0 + (bi + 1) * 4;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                bwn[g] = n_ok ? hcn_ldg_u4_evict(wp + static_cast<size_t>(gn + g) * 256, wpol) : make_uint4(0u, 0u, 0u, 0u);
                bsn[g] = n_ok ? __ldg(reinterpret_cast<const uint32_t*>(sp_d + static_cast<size_t>(gn + g) * 128)) : 0u;
            }
            load_x(nxt, gn);
            wait<1>();
        } else {
            wait<0>();
        }
        __syncthreads();
        if (n_ok) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
#pragma unroll
                for (int blk = 0; blk < 2; ++blk) {
                    uint32_t a0[4], a1[4];
                    ldmatrix4(a0, xsh[cur] + a_r * (K_CHUNK * 2) + g * 128 + swz<8>(a_r, (2 * blk) * 2 + a_l4) * 16);
                    ldmatrix4(a1, xsh[cur] + a_r * (K_CHUNK * 2) + g * 128 + swz<8>(a_r, (2 * blk + 1) * 2 + a_l4) * 16);
                    const uint32_t ww0 = comp4(bw[g], 2 * blk), ww1 = comp4(bw[g], 2 * blk + 1);
                    const float sc0 = e8m0f(static_cast<uint8_t>((bs[g] >> (8 * blk)) & 0xFFu));
                    const float sc1 = e8m0f(static_cast<uint8_t>((bs[g] >> (16 + 8 * blk)) & 0xFFu));
                    float dd[4];
                    mma0(dd, a0, tf_common::fp8pair(ww0 & 0xFFFFu), tf_common::fp8pair(ww0 >> 16));
                    mma(dd, a1, tf_common::fp8pair(ww1 & 0xFFFFu), tf_common::fp8pair(ww1 >> 16));
                    acc[0] = __fmaf_rn(dd[0], sc0, acc[0]);
                    acc[1] = __fmaf_rn(dd[1], sc1, acc[1]);
                    acc[2] = __fmaf_rn(dd[2], sc0, acc[2]);
                    acc[3] = __fmaf_rn(dd[3], sc1, acc[3]);
                }
            }
        }
        if (bi + 1 < bursts) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                bw[g] = bwn[g];
                bs[g] = bsn[g];
            }
        }
        __syncthreads();
    }
    if (n_ok) {
        const int col = n8 * 8 + 2 * t4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = g8 + h * 8;
            if (row >= M) continue;
            float* dst = PART + (static_cast<size_t>(slice) * M + row) * N + col;
            if (col + 1 < N) {
                if ((N & 1) == 0) *reinterpret_cast<float2*>(dst) = make_float2(acc[2 * h], acc[2 * h + 1]);
                else {
                    dst[0] = acc[2 * h];
                    dst[1] = acc[2 * h + 1];
                }
            } else if (col < N) {
                dst[0] = acc[2 * h];
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) done = (atomicAdd(CNT + n16, 1) == SK - 1) ? 1 : 0;
    __syncthreads();
    if (!done) return;
    __threadfence();

    auto to_bf = [](float v) {
        if constexpr (RZ) return __float2bfloat16_rz(v);
        else return __float2bfloat16_rn(rbf(v));
    };
    if (n_ok) {
        const int col = n8 * 8 + 2 * t4;
        const size_t mn = static_cast<size_t>(M) * N;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = g8 + h * 8;
            if (row >= M) continue;
            const size_t rbase = static_cast<size_t>(row) * N + col;
            if (col + 1 < N) {
                float v0 = __ldcg(PART + rbase);
                float v1 = __ldcg(PART + rbase + 1);
                for (int s = 1; s < SK; ++s) {
                    v0 = __fadd_rn(v0, __ldcg(PART + static_cast<size_t>(s) * mn + rbase));
                    v1 = __fadd_rn(v1, __ldcg(PART + static_cast<size_t>(s) * mn + rbase + 1));
                }
                v0 = rbf(__fdiv_rn(rbf(v0), 4.0f));
                v1 = rbf(__fdiv_rn(rbf(v1), 4.0f));
                if (col + 1 < LOW) {
                    __nv_bfloat16* ad = ACT + static_cast<size_t>(row) * LOW + col;
                    ad[0] = to_bf(tf_glue::tf_silu(v0));
                    ad[1] = to_bf(tf_glue::tf_silu(v1));
                } else {
                    if (col < LOW) ACT[static_cast<size_t>(row) * LOW + col] = to_bf(tf_glue::tf_silu(v0));
                    else if (HAS_INJ && (col - LOW) < 4)
                        INJ[static_cast<size_t>(row) * 4 + (col - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(v0)));
                    if (col + 1 < LOW) ACT[static_cast<size_t>(row) * LOW + col + 1] = to_bf(tf_glue::tf_silu(v1));
                    else if (HAS_INJ && (col + 1 - LOW) < 4)
                        INJ[static_cast<size_t>(row) * 4 + (col + 1 - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(v1)));
                }
            } else if (col < N) {
                float v0 = __ldcg(PART + rbase);
                for (int s = 1; s < SK; ++s) v0 = __fadd_rn(v0, __ldcg(PART + static_cast<size_t>(s) * mn + rbase));
                v0 = rbf(__fdiv_rn(rbf(v0), 4.0f));
                if (col < LOW) ACT[static_cast<size_t>(row) * LOW + col] = to_bf(tf_glue::tf_silu(v0));
                else if (HAS_INJ && (col - LOW) < 4)
                    INJ[static_cast<size_t>(row) * 4 + (col - LOW)] = __float2bfloat16_rn(__fmul_rn(2.0f, bsig(v0)));
            }
        }
    }
    __syncthreads();
    if (tid == 0) CNT[n16] = 0;
}

// 16-col/CTA 128t MXFP8 HC up+mix reading L2-resident NORMED without XSM (RAW gates unrounded up for control).
template <int KG, bool RAW = false>
__device__ __forceinline__ void up_mix_norm_mxfp8_dec16_n16_body(
    const __nv_bfloat16* __restrict__ ACT, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, int M, int D) {
    constexpr int BM = 16, K = KG * 64, SS = 4;
    qmm_frag::grid_launch();
    __shared__ __align__(128) unsigned char a_sh[BM * K * 2];

    const int tid = threadIdx.x, lane = tid & 31, sw = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int d0 = static_cast<int>(blockIdx.x) * 16;

    uint4 bw[KG][2];
    uint32_t bs[KG][2];
    const uint64_t wpol = hcn_evict_first_pol();
#pragma unroll
    for (int g = 0; g < KG; ++g)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int c8 = sw * D + d0 + j * 8;
            const int tb = c8 >> 6, j8 = (c8 >> 3) & 7;
            bw[g][j] = hcn_ldg_u4_evict(W + static_cast<size_t>(tb) * KG * 256 + j8 * 32 + lane + g * 256, wpol);
            bs[g][j] = __ldg(reinterpret_cast<const uint32_t*>(BS + static_cast<size_t>(tb) * KG * 128 + (j8 * 8 + 2 * t4) * 2 + g * 128));
        }
    const int r_lim = M <= 8 ? 8 : 16;
    if (M < r_lim) {
        uint4* z = reinterpret_cast<uint4*>(a_sh);
        for (int c = M * (K / 8) + tid; c < r_lim * (K / 8); c += 128) z[c] = make_uint4(0u, 0u, 0u, 0u);
    }

    qmm_frag::grid_wait();

    for (int c = tid; c < M * (K / 8); c += 128) {
        const int r = c / (K / 8), cc = c % (K / 8), g = cc >> 3, ch = cc & 7;
        cp16(a_sh + r * (K * 2) + g * 128 + swz<8>(r, ch) * 16, ACT + static_cast<size_t>(r) * K + cc * 8);
    }
    commit();
    wait<0>();
    __syncthreads();

    float acc[2][4] = {};
    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_l4 = lane >> 4;
#pragma unroll
    for (int g = 0; g < KG; ++g)
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            uint32_t a0[4], a1[4];
            ldmatrix4(a0, a_sh + a_r * (K * 2) + g * 128 + swz<8>(a_r, (2 * blk) * 2 + a_l4) * 16);
            ldmatrix4(a1, a_sh + a_r * (K * 2) + g * 128 + swz<8>(a_r, (2 * blk + 1) * 2 + a_l4) * 16);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t w0 = comp4(bw[g][j], 2 * blk), w1 = comp4(bw[g][j], 2 * blk + 1);
                const float sc0 = e8m0f(static_cast<uint8_t>((bs[g][j] >> (8 * blk)) & 0xFFu));
                const float sc1 = e8m0f(static_cast<uint8_t>((bs[g][j] >> (16 + 8 * blk)) & 0xFFu));
                float dd[4];
                mma0(dd, a0, tf_common::fp8pair(w0 & 0xFFFFu), tf_common::fp8pair(w0 >> 16));
                mma(dd, a1, tf_common::fp8pair(w1 & 0xFFFFu), tf_common::fp8pair(w1 >> 16));
                acc[j][0] = __fmaf_rn(dd[0], sc0, acc[j][0]);
                acc[j][1] = __fmaf_rn(dd[1], sc1, acc[j][1]);
                acc[j][2] = __fmaf_rn(dd[2], sc0, acc[j][2]);
                acc[j][3] = __fmaf_rn(dd[3], sc1, acc[j][3]);
            }
        }
    __syncthreads();

    float* part = reinterpret_cast<float*>(a_sh);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int rr = g8 + 8 * h;
        if (rr >= M) continue;
        const __nv_bfloat16* np = NORMED + (static_cast<size_t>(rr) * SS + sw) * D + d0;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int dd = j * 8 + 2 * t4;
            const uint32_t n2 = __ldg(reinterpret_cast<const uint32_t*>(np + dd));
            const __nv_bfloat16* nb = reinterpret_cast<const __nv_bfloat16*>(&n2);
            const float g0 = RAW ? bsig(acc[j][2 * h]) : bsig(rbf(acc[j][2 * h]));
            const float g1 = RAW ? bsig(acc[j][2 * h + 1]) : bsig(rbf(acc[j][2 * h + 1]));
            part[(sw * M + rr) * 16 + dd] = rbf(__fmul_rn(g0, bf(nb[0])));
            part[(sw * M + rr) * 16 + dd + 1] = rbf(__fmul_rn(g1, bf(nb[1])));
        }
    }
    __syncthreads();
    for (int e = tid; e < M * 16; e += 128) {
        const int rr = e >> 4, dd = e & 15;
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * M + rr) * 16 + dd]);
        const float m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        MIXED[static_cast<size_t>(rr) * D + d0 + dd] = __float2bfloat16_rn(m);
    }
}

// 32-col/CTA 128t MXFP8 HC up+mix reading L2-resident NORMED and emitting XSM (RAW gates unrounded up for control).
template <int KG, bool RAW = false>
__device__ __forceinline__ void up_mix_norm_mxfp8_dec16_body(
    const __nv_bfloat16* __restrict__ ACT, const uint4* __restrict__ W, const uint8_t* __restrict__ BS,
    const __nv_bfloat16* __restrict__ NORMED, __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
    int M, int D) {
    constexpr int BM = 16, K = KG * 64, SS = 4;
    qmm_frag::grid_launch();
    __shared__ __align__(128) unsigned char a_sh[BM * K * 2];
    __shared__ float mixed_s[BM * 32];

    const int tid = threadIdx.x, lane = tid & 31, sw = tid >> 5, g8 = lane >> 2, t4 = lane & 3;
    const int dt = D / 32;
    const int d0 = static_cast<int>(blockIdx.x) * 32;

    uint4 bw[KG][4];
    const uint4* wp[4];
    const uint8_t* sp_d[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c8 = sw * D + d0 + j * 8;
        const int tb = c8 >> 6, j8 = (c8 >> 3) & 7;
        wp[j] = W + static_cast<size_t>(tb) * KG * 256 + j8 * 32 + lane;
        sp_d[j] = BS + static_cast<size_t>(tb) * KG * 128 + (j8 * 8 + 2 * t4) * 2;
    }
    const uint64_t wpol = hcn_evict_first_pol();
#pragma unroll
    for (int g = 0; g < KG; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j) bw[g][j] = hcn_ldg_u4_evict(wp[j] + g * 256, wpol);
    const int r_lim = M <= 8 ? 8 : 16;
    if (M < r_lim) {
        uint4* z = reinterpret_cast<uint4*>(a_sh);
        for (int c = M * (K / 8) + tid; c < r_lim * (K / 8); c += 128) z[c] = make_uint4(0u, 0u, 0u, 0u);
    }

    qmm_frag::grid_wait();

    for (int c = tid; c < M * (K / 8); c += 128) {
        const int r = c / (K / 8), cc = c % (K / 8), g = cc >> 3, ch = cc & 7;
        cp16(a_sh + r * (K * 2) + g * 128 + swz<8>(r, ch) * 16, ACT + static_cast<size_t>(r) * K + cc * 8);
    }
    commit();
    wait<0>();
    __syncthreads();

    float acc[4][4] = {};
    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_l4 = lane >> 4;
#pragma unroll
    for (int g = 0; g < KG; ++g)
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            uint32_t a0[4], a1[4];
            ldmatrix4(a0, a_sh + a_r * (K * 2) + g * 128 + swz<8>(a_r, (2 * blk) * 2 + a_l4) * 16);
            ldmatrix4(a1, a_sh + a_r * (K * 2) + g * 128 + swz<8>(a_r, (2 * blk + 1) * 2 + a_l4) * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t w0 = comp4(bw[g][j], 2 * blk), w1 = comp4(bw[g][j], 2 * blk + 1);
                const uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(sp_d[j] + g * 128));
                const float sc0 = e8m0f(static_cast<uint8_t>((sv >> (8 * blk)) & 0xFFu));
                const float sc1 = e8m0f(static_cast<uint8_t>((sv >> (16 + 8 * blk)) & 0xFFu));
                float dd[4];
                mma0(dd, a0, tf_common::fp8pair(w0 & 0xFFFFu), tf_common::fp8pair(w0 >> 16));
                mma(dd, a1, tf_common::fp8pair(w1 & 0xFFFFu), tf_common::fp8pair(w1 >> 16));
                acc[j][0] = __fmaf_rn(dd[0], sc0, acc[j][0]);
                acc[j][1] = __fmaf_rn(dd[1], sc1, acc[j][1]);
                acc[j][2] = __fmaf_rn(dd[2], sc0, acc[j][2]);
                acc[j][3] = __fmaf_rn(dd[3], sc1, acc[j][3]);
            }
        }
    __syncthreads();

    float* part = reinterpret_cast<float*>(a_sh);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int rr = g8 + 8 * h;
        if (rr >= M) continue;
        const __nv_bfloat16* np = NORMED + (static_cast<size_t>(rr) * SS + sw) * D + d0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int dd = j * 8 + 2 * t4;
            const uint32_t n2 = __ldg(reinterpret_cast<const uint32_t*>(np + dd));
            const __nv_bfloat16* nb = reinterpret_cast<const __nv_bfloat16*>(&n2);
            const float g0 = RAW ? bsig(acc[j][2 * h]) : bsig(rbf(acc[j][2 * h]));
            const float g1 = RAW ? bsig(acc[j][2 * h + 1]) : bsig(rbf(acc[j][2 * h + 1]));
            part[(sw * M + rr) * 32 + dd] = rbf(__fmul_rn(g0, bf(nb[0])));
            part[(sw * M + rr) * 32 + dd + 1] = rbf(__fmul_rn(g1, bf(nb[1])));
        }
    }
    __syncthreads();
    for (int e = tid; e < M * 32; e += 128) {
        const int rr = e >> 5, dd = e & 31;
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * M + rr) * 32 + dd]);
        const float m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        mixed_s[e] = m;
        MIXED[static_cast<size_t>(rr) * D + d0 + dd] = __float2bfloat16_rn(m);
    }
    __syncthreads();
    if (tid < M) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, mixed_s[tid * 32 + k]);
        XSM[static_cast<size_t>(tid) * dt + d0 / 32] = sum;
    }
}

}  // namespace hcn
