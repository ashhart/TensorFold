#pragma once

// NemoChonk's K-split EXL3 linear for narrow decode projections, on exl3_core.hpp's strips and rotation.

#include "exl3/exl3_core.hpp"

namespace {

// linear_body's sums over the blockIdx.y-th of gridDim.y K slices, stored raw to part [slices, M, N]: no rotation.
template <int K2, int WK>
__device__ __forceinline__ void linear_split_body(const __half* xh_, const uint32_t* T, long long stride_k,
                                                  long long stride_nb, float* part, int M, int K, int N) {
    constexpr int TW = 4 * K2;
    extern __shared__ __attribute__((aligned(16))) float red[];  // WK * min(M, 8) * 128 floats
    __shared__ __attribute__((aligned(16))) uint32_t stage[WK][8 * TW];
    const _Float16* xh = reinterpret_cast<const _Float16*>(xh_);
    const int RH = M < 8 ? M : 8;
    const int nb = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slice_tiles = (K >> 4) / (int)gridDim.y, per_wave = slice_tiles / WK;
    const int kt0 = blockIdx.y * slice_tiles + wave * per_wave;
    const uint32_t* tiles = T + nb * stride_nb;
    const int col = nb * 128 + 4 * lane;
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int R = min(16, M - m0);
        f32x8 acc[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[t] = (f32x8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        // a row's sums are the same bits whatever rows share its pass; the rows' inputs stage in the wave's red floats
        if (R == 1) {
            strip_1row<K2>(tiles, stride_k, kt0, per_wave, xh + (size_t)m0 * K, stage[wave], lane, acc);
        } else {
            const int ar = m0 + min(lane >> 1, R - 1);
            strip_rows<K2>(tiles, stride_k, kt0, per_wave, xh + (size_t)ar * K, R, stage[wave],
                           reinterpret_cast<uint4*>(red + wave * 128), lane, acc);
        }
#pragma unroll
        for (int hp = 0; hp < 2; ++hp) {
            const int rlo = 8 * hp;
            if (rlo >= R) break;
            const int rn = min(R - rlo, 8);
            __syncthreads();
#pragma unroll
            for (int t = 0; t < 8; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int rr = 2 * i + (lane >> 4);
                    if (rr < RH) red[(wave * RH + rr) * 128 + t * 16 + (lane & 15)] = acc[t][4 * hp + i];
                }
            __syncthreads();
            // the waves' sums in wave order
            for (int r = wave; r < rn; r += WK) {
                const float4 u = *reinterpret_cast<const float4*>(red + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int w = 1; w < WK; ++w) {
                    const float4 q = *reinterpret_cast<const float4*>(red + (w * RH + r) * 128 + 4 * lane);
                    v[0] += q.x;
                    v[1] += q.y;
                    v[2] += q.z;
                    v[3] += q.w;
                }
                const long long at = ((long long)blockIdx.y * M + m0 + rlo + r) * N + col;
                *reinterpret_cast<float4*>(part + at) = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
        __syncthreads();
    }
}

}  // namespace

// The K-split linear at 4 waves: grid (N / 128, slices), raw sums to part [slices, M, N]; tf_nc_finish_split ends it.
#define TF_NC_LINEAR_SPLIT(K2_)                                                                                        \
    extern "C" __global__ void __launch_bounds__(128)                                                                  \
    tf_nc_linear_split_k##K2_(const __half* xh, const uint32_t* T, long long stride_k, long long stride_nb,            \
                              float* part, int M, int K, int N) {                                                      \
        linear_split_body<K2_, 4>(xh, T, stride_k, stride_nb, part, M, K, N);                                          \
    }
TF_NC_LINEAR_SPLIT(10)
TF_NC_LINEAR_SPLIT(14)
#undef TF_NC_LINEAR_SPLIT

// y [M, N] from part [slices, M, N]: the slices summed in order, then the output rotation and svh; a wave a block.
extern "C" __global__ void __launch_bounds__(128)
tf_nc_finish_split(const float* part, int slices, const __half* svh, void* y, int y_kind, int M, int N) {
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk * 128 >= N) return;
    const int col = blk * 128 + 4 * lane;
    const long long row = (long long)blockIdx.y * N + col, step = (long long)M * N;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < slices; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(part + s * step + row);
        v[0] += q.x;
        v[1] += q.y;
        v[2] += q.z;
        v[3] += q.w;
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) store(y, y_kind, row + j, v[j] * kHadScale * __half2float(svh[col + j]));
}
