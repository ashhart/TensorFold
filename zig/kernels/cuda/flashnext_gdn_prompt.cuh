// High-occupancy prompt GDN chains (128-block exact rows + C=32 8-warp chunkwise WY TF32 tensor-core GDN).
#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

namespace fn_gdn_prompt {
using namespace fn_gdn;

__device__ __forceinline__ uint32_t to_tf32(float v) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(v));
    return r;
}

__device__ __forceinline__ void mma_tf32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

constexpr int C = 32;
constexpr int KD_S = DK + 4;
constexpr int C_S = C + 4;

}  // namespace fn_gdn_prompt

// High-occupancy prompt GDN chain: 32x4 = 128 blocks x 512 threads (2 state rows/warp), smem-staged k/q/v, exact bits.
extern "C" __global__ void __launch_bounds__(512, 1) fn_gdn_rows_prompt(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, const float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    using namespace fn_gdn;
    constexpr int STEPS = 16;
    __shared__ float sk[STEPS][DK];
    __shared__ float sq[STEPS][DK];
    __shared__ float sv[STEPS][32];
    __shared__ float sgb[STEPS][2];
    const int hv = blockIdx.x, vb = blockIdx.y, hk = hv / (NV / NK);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = vb * 32 + warp * 2;
    const size_t sbase = (size_t)hv * DV * DK;
    float s[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + (size_t)(row0 + j) * DK + lane * 4 + i];
    for (int r0 = 0; r0 < rows; r0 += STEPS) {
        const int n = min(STEPS, rows - r0);
        if (tid < n * 32) {
            const int rr = tid >> 5, c = tid & 31;
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) = *reinterpret_cast<const float4*>(kn + ((size_t)(r0 + rr) * NK + hk) * DK + c * 4);
            *reinterpret_cast<float4*>(&sq[rr][c * 4]) = *reinterpret_cast<const float4*>(qn + ((size_t)(r0 + rr) * NK + hk) * DK + c * 4);
            sv[rr][c] = v[(size_t)(r0 + rr) * NV * DV + hv * DV + vb * 32 + c];
        }
        if (tid < n) {
            *reinterpret_cast<float2*>(&sgb[tid][0]) = *reinterpret_cast<const float2*>(gb + ((size_t)(r0 + tid) * NV + hv) * 2);
        }
        __syncthreads();
        for (int rr = 0; rr < n; ++rr) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[rr][lane * 4]);
            const float4 q4 = *reinterpret_cast<const float4*>(&sq[rr][lane * 4]);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
            const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
            const float g = sgb[rr][0], beta = sgb[rr][1];
            const float vv[2] = {sv[rr][warp * 2], sv[rr][warp * 2 + 1]};
            float o2[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[j][i] = s[j][i] * g;
                    kv = kv + s[j][i] * kk[i];
                }
                kv = warp_sum(kv);
                const float delta = (vv[j] - kv) * beta;
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[j][i] = s[j][i] + kk[i] * delta;
                    o = o + s[j][i] * qq[i];
                }
                o2[j] = bf(warp_sum(o));
            }
            if (lane == 0) *reinterpret_cast<float2*>(ys_out + ((size_t)(r0 + rr) * NV + hv) * DV + row0) = make_float2(o2[0], o2[1]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) state_out[sbase + (size_t)(row0 + j) * DK + lane * 4 + i] = s[j][i];
}

// Stage 1 of C=32 chunkwise WY GDN (8 warps): computes A=(I+M)^-1, W=A(beta*exp(gamma)*K), U=A(beta*V), gamma.
extern "C" __global__ void __launch_bounds__(256) fn_gdn_wy_prep(
        const float* __restrict__ kn, const float* __restrict__ v, const float* __restrict__ gb,
        int rows, float* __restrict__ W_out, float* __restrict__ U_out, float* __restrict__ G_out) {
    using namespace fn_gdn_prompt;
    __shared__ float sk[C][KD_S];
    __shared__ float sv[C][KD_S];
    __shared__ float sm[C][C_S];
    __shared__ float sg[C];
    __shared__ float sbeta[C];

    const int ch = blockIdx.x, hv = blockIdx.y, hk = hv / (NV / NK);
    const int r0 = ch * C, n = min(C, rows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    for (int idx = tid; idx < C * (DK / 4); idx += 256) {
        const int rr = idx >> 5, c = idx & 31;
        if (rr < n) {
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) = *reinterpret_cast<const float4*>(kn + ((size_t)(r0 + rr) * NK + hk) * DK + c * 4);
            *reinterpret_cast<float4*>(&sv[rr][c * 4]) = *reinterpret_cast<const float4*>(v + ((size_t)(r0 + rr) * NV + hv) * DV + c * 4);
        } else {
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
            *reinterpret_cast<float4*>(&sv[rr][c * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    if (tid < C) {
        if (tid < n) {
            const float2 gbv = *reinterpret_cast<const float2*>(gb + ((size_t)(r0 + tid) * NV + hv) * 2);
            sg[tid] = logf(fmaxf(gbv.x, 1e-30f));
            sbeta[tid] = gbv.y;
        } else {
            sg[tid] = 0.f;
            sbeta[tid] = 0.f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.f;
        for (int i = 0; i < C; ++i) {
            acc += sg[i];
            sg[i] = acc;
            if (i < n) G_out[(size_t)(r0 + i) * NV + hv] = acc;
        }
    }
    __syncthreads();

    // 8 warps compute strict lower M[32, 32] (1 warp per 16x8 tile).
    const int m0 = (warp >> 2) * 16;
    const int n0 = (warp & 3) * 8;
    float accM[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k0 = 0; k0 < DK; k0 += 8) {
        uint32_t a[4] = {to_tf32(sk[m0 + g][k0 + t]), to_tf32(sk[m0 + g + 8][k0 + t]),
                         to_tf32(sk[m0 + g][k0 + t + 4]), to_tf32(sk[m0 + g + 8][k0 + t + 4])};
        uint32_t b[2] = {to_tf32(sk[n0 + g][k0 + t]), to_tf32(sk[n0 + g][k0 + t + 4])};
        mma_tf32(accM, a, b);
    }
    const int rA = m0 + g, rB = m0 + g + 8, c0 = n0 + 2 * t, c1 = c0 + 1;
    sm[rA][c0] = (rA > c0 && rA < n) ? sbeta[rA] * expf(sg[rA] - sg[c0]) * accM[0] : 0.f;
    sm[rA][c1] = (rA > c1 && rA < n) ? sbeta[rA] * expf(sg[rA] - sg[c1]) * accM[1] : 0.f;
    sm[rB][c0] = (rB > c0 && rB < n) ? sbeta[rB] * expf(sg[rB] - sg[c0]) * accM[2] : 0.f;
    sm[rB][c1] = (rB > c1 && rB < n) ? sbeta[rB] * expf(sg[rB] - sg[c1]) * accM[3] : 0.f;
    __syncthreads();

    // Warp 0 inverts (I + M) -> A in sm; warps 1..7 scale sk and sv concurrently!
    if (warp == 0) {
        if (lane == 0) sm[0][0] = 1.f;
        __syncwarp();
        for (int i = 1; i < C; ++i) {
            float val = (lane == i) ? 1.f : 0.f;
            if (lane < i) {
                float s = 0.f;
                for (int m = lane; m < i; ++m) s = fmaf(sm[i][m], sm[m][lane], s);
                val = -s;
            }
            __syncwarp();
            sm[i][lane] = val;
            __syncwarp();
        }
    } else {
        for (int idx = tid - 32; idx < C * (DK / 4); idx += 224) {
            const int rr = idx >> 5, c = idx & 31;
            const float bk = rr < n ? sbeta[rr] * expf(sg[rr]) : 0.f;
            const float bv = rr < n ? sbeta[rr] : 0.f;
            float4 k4 = *reinterpret_cast<float4*>(&sk[rr][c * 4]);
            float4 v4 = *reinterpret_cast<float4*>(&sv[rr][c * 4]);
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) = make_float4(k4.x * bk, k4.y * bk, k4.z * bk, k4.w * bk);
            *reinterpret_cast<float4*>(&sv[rr][c * 4]) = make_float4(v4.x * bv, v4.y * bv, v4.z * bv, v4.w * bv);
        }
    }
    __syncthreads();

    // Warps 0..3 compute W = A @ sk; warps 4..7 compute U = A @ sv simultaneously.
    const bool do_u = warp >= 4;
    const float (*src)[KD_S] = do_u ? sv : sk;
    float* dst = do_u ? U_out : W_out;
    const int col_base = (warp & 3) * 32;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int rm = mt * 16;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cn = col_base + nt * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < C; k0 += 8) {
                uint32_t a[4] = {to_tf32(sm[rm + g][k0 + t]), to_tf32(sm[rm + g + 8][k0 + t]),
                                 to_tf32(sm[rm + g][k0 + t + 4]), to_tf32(sm[rm + g + 8][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(src[k0 + t][cn + g]), to_tf32(src[k0 + t + 4][cn + g])};
                mma_tf32(acc, a, b);
            }
            const int oA = rm + g, oB = rm + g + 8, oc = cn + 2 * t;
            if (oA < n) *reinterpret_cast<float2*>(dst + ((size_t)(r0 + oA) * NV + hv) * DK + oc) = make_float2(acc[0], acc[1]);
            if (oB < n) *reinterpret_cast<float2*>(dst + ((size_t)(r0 + oB) * NV + hv) * DK + oc) = make_float2(acc[2], acc[3]);
        }
    }
}

// Stage 2 of C=32 chunkwise WY GDN (8 warps): 32x4 = 128 blocks, 1 warp per 16x8 tile, __expf, zero register spill.
extern "C" __global__ void __launch_bounds__(256) fn_gdn_wy_recur(
        const float* __restrict__ qn, const float* __restrict__ kn,
        const float* __restrict__ W_in, const float* __restrict__ U_in, const float* __restrict__ G_in,
        const float* state_in, float* state_out, int rows, float* __restrict__ ys_out) {
    using namespace fn_gdn_prompt;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float (*ss)[KD_S] = reinterpret_cast<float (*)[KD_S]>(smem_raw);
    float (*sk)[KD_S] = reinterpret_cast<float (*)[KD_S]>(smem_raw + C * KD_S * 4);
    float (*sq)[KD_S] = reinterpret_cast<float (*)[KD_S]>(smem_raw + 2 * C * KD_S * 4);
    float (*su)[C_S] = reinterpret_cast<float (*)[C_S]>(smem_raw + 3 * C * KD_S * 4);
    float (*sl)[C_S] = reinterpret_cast<float (*)[C_S]>(smem_raw + 3 * C * KD_S * 4 + C * C_S * 4);
    float* sg = reinterpret_cast<float*>(smem_raw + 3 * C * KD_S * 4 + 2 * C * C_S * 4);

    const int hv = blockIdx.x, vb = blockIdx.y, hk = hv / (NV / NK), v0 = vb * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const size_t sbase = (size_t)hv * DV * DK + (size_t)v0 * DK;

    for (int idx = tid; idx < 32 * (DK / 4); idx += 256) {
        const int rr = idx >> 5, c = idx & 31;
        *reinterpret_cast<float4*>(&ss[rr][c * 4]) = *reinterpret_cast<const float4*>(state_in + sbase + (size_t)rr * DK + c * 4);
    }
    __syncthreads();

    const int wm = (warp >> 2) * 16;
    const int wn = (warp & 3) * 8;
    const int rA = wm + g, rB = wm + g + 8, c0 = wn + 2 * t;

    for (int r0 = 0; r0 < rows; r0 += C) {
        const int n = min(C, rows - r0);
        for (int idx = tid; idx < C * (DK / 4); idx += 256) {
            const int rr = idx >> 5, c = idx & 31;
            *reinterpret_cast<float4*>(&sk[rr][c * 4]) = rr < n
                ? *reinterpret_cast<const float4*>(W_in + ((size_t)(r0 + rr) * NV + hv) * DK + c * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tid < C * (32 / 4)) {
            const int rr = tid >> 3, c = tid & 7;
            *reinterpret_cast<float4*>(&su[rr][c * 4]) = rr < n
                ? *reinterpret_cast<const float4*>(U_in + ((size_t)(r0 + rr) * NV + hv) * DV + v0 + c * 4)
                : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tid < C) sg[tid] = tid < n ? G_in[(size_t)(r0 + tid) * NV + hv] : 0.f;
        __syncthreads();

        // 1) U_tilde = U_c - W_c @ S^T (8 warps, 1 tile each).
        {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < DK; k0 += 8) {
                uint32_t a[4] = {to_tf32(sk[rA][k0 + t]), to_tf32(sk[rB][k0 + t]),
                                 to_tf32(sk[rA][k0 + t + 4]), to_tf32(sk[rB][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(ss[wn + g][k0 + t]), to_tf32(ss[wn + g][k0 + t + 4])};
                mma_tf32(acc, a, b);
            }
            su[rA][c0] = rA < n ? su[rA][c0] - acc[0] : 0.f;
            su[rA][c0 + 1] = rA < n ? su[rA][c0 + 1] - acc[1] : 0.f;
            su[rB][c0] = rB < n ? su[rB][c0] - acc[2] : 0.f;
            su[rB][c0 + 1] = rB < n ? su[rB][c0 + 1] - acc[3] : 0.f;
        }
        __syncthreads();

        // Load Q_c -> sk, K_c -> sq.
        for (int idx = tid; idx < C * (DK / 4); idx += 256) {
            const int rr = idx >> 5, c = idx & 31;
            if (rr < n) {
                *reinterpret_cast<float4*>(&sk[rr][c * 4]) = *reinterpret_cast<const float4*>(qn + ((size_t)(r0 + rr) * NK + hk) * DK + c * 4);
                *reinterpret_cast<float4*>(&sq[rr][c * 4]) = *reinterpret_cast<const float4*>(kn + ((size_t)(r0 + rr) * NK + hk) * DK + c * 4);
            } else {
                *reinterpret_cast<float4*>(&sk[rr][c * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4*>(&sq[rr][c * 4]) = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        __syncthreads();

        // 2) L = lower((Q_c @ K_c^T) * exp(gamma_i - gamma_j)) into sl.
        {
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < DK; k0 += 8) {
                uint32_t a[4] = {to_tf32(sk[rA][k0 + t]), to_tf32(sk[rB][k0 + t]),
                                 to_tf32(sk[rA][k0 + t + 4]), to_tf32(sk[rB][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(sq[wn + g][k0 + t]), to_tf32(sq[wn + g][k0 + t + 4])};
                mma_tf32(acc, a, b);
            }
            const int c1 = c0 + 1;
            sl[rA][c0] = (rA >= c0 && rA < n) ? expf(sg[rA] - sg[c0]) * acc[0] : 0.f;
            sl[rA][c1] = (rA >= c1 && rA < n) ? expf(sg[rA] - sg[c1]) * acc[1] : 0.f;
            sl[rB][c0] = (rB >= c0 && rB < n) ? expf(sg[rB] - sg[c0]) * acc[2] : 0.f;
            sl[rB][c1] = (rB >= c1 && rB < n) ? expf(sg[rB] - sg[c1]) * acc[3] : 0.f;
        }
        __syncthreads();

        // 3) O = diag(exp(gamma)) * (Q_c @ S^T) + L @ U_tilde -> bf() -> ys_out.
        {
            const float egA = expf(sg[rA]), egB = expf(sg[rB]);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < DK; k0 += 8) {
                uint32_t a[4] = {to_tf32(sk[rA][k0 + t]), to_tf32(sk[rB][k0 + t]),
                                 to_tf32(sk[rA][k0 + t + 4]), to_tf32(sk[rB][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(ss[wn + g][k0 + t]), to_tf32(ss[wn + g][k0 + t + 4])};
                mma_tf32(acc, a, b);
            }
            acc[0] *= egA; acc[1] *= egA; acc[2] *= egB; acc[3] *= egB;
            for (int k0 = 0; k0 < C; k0 += 8) {
                uint32_t a[4] = {to_tf32(sl[rA][k0 + t]), to_tf32(sl[rB][k0 + t]),
                                 to_tf32(sl[rA][k0 + t + 4]), to_tf32(sl[rB][k0 + t + 4])};
                uint32_t b[2] = {to_tf32(su[k0 + t][wn + g]), to_tf32(su[k0 + t + 4][wn + g])};
                mma_tf32(acc, a, b);
            }
            if (rA < n) *reinterpret_cast<float2*>(ys_out + ((size_t)(r0 + rA) * NV + hv) * DV + v0 + c0) = make_float2(bf(acc[0]), bf(acc[1]));
            if (rB < n) *reinterpret_cast<float2*>(ys_out + ((size_t)(r0 + rB) * NV + hv) * DV + v0 + c0) = make_float2(bf(acc[2]), bf(acc[3]));
        }

        // 4) S = exp(gamma[n-1]) * S + U_tilde^T @ (diag(exp(gamma[n-1] - gamma)) K_c).
        const float g_end = sg[n - 1], decay_end = expf(g_end);
        __syncthreads();
        for (int idx = tid; idx < C * (DK / 4); idx += 256) {
            const int rr = idx >> 5, c = idx & 31;
            const float sc = rr < n ? expf(g_end - sg[rr]) : 0.f;
            float4 k4 = *reinterpret_cast<float4*>(&sq[rr][c * 4]);
            *reinterpret_cast<float4*>(&sq[rr][c * 4]) = make_float4(k4.x * sc, k4.y * sc, k4.z * sc, k4.w * sc);
        }
        __syncthreads();
        const int col_base = (warp & 3) * 32;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cn = col_base + nt * 8;
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            for (int k0 = 0; k0 < C; k0 += 8) {
                uint32_t a[4] = {to_tf32(su[k0 + t][rA]), to_tf32(su[k0 + t][rB]),
                                 to_tf32(su[k0 + t + 4][rA]), to_tf32(su[k0 + t + 4][rB])};
                uint32_t b[2] = {to_tf32(sq[k0 + t][cn + g]), to_tf32(sq[k0 + t + 4][cn + g])};
                mma_tf32(acc, a, b);
            }
            const int oc = cn + 2 * t;
            ss[rA][oc] = fmaf(ss[rA][oc], decay_end, acc[0]);
            ss[rA][oc + 1] = fmaf(ss[rA][oc + 1], decay_end, acc[1]);
            ss[rB][oc] = fmaf(ss[rB][oc], decay_end, acc[2]);
            ss[rB][oc + 1] = fmaf(ss[rB][oc + 1], decay_end, acc[3]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * (DK / 4); idx += 256) {
        const int rr = idx >> 5, c = idx & 31;
        *reinterpret_cast<float4*>(state_out + sbase + (size_t)rr * DK + c * 4) = *reinterpret_cast<const float4*>(&ss[rr][c * 4]);
    }
}
