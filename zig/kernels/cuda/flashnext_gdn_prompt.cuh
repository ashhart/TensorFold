// High-occupancy exact prompt GDN chain (128-block rows, bit-equal to fn_gdn_rows_to).
#pragma once

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

// 32x4 = 128 blocks x 512 threads (2 state rows/warp), smem-staged k/q/v, bit-equal to fn_gdn_rows_to.
extern "C" __global__ void __launch_bounds__(512, 1) fn_gdn_rows_prompt(
        const float* qn, const float* kn, const float* v,
        const float* gb, const float* state_in, float* state_out, int rows, float* ys_out) { flashnext_pdl::enter();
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
