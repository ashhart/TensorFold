// SPDX-License-Identifier: Apache-2.0 | Mistral 5 EXL3 MUL24 (Kusuriya INT8) HIP kernels: dense dot2/WMMA, MoE W1/W2.
#include "exl3_common.hpp"

namespace {

constexpr float kMul24Scale = 4.0f * 887.0f / 131072.0f;
constexpr float kMul24Bias = -128.0f * kMul24Scale;

__device__ __forceinline__ int linear_block() {
    return static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x) *
           (static_cast<int>(blockIdx.y) + static_cast<int>(gridDim.y) * static_cast<int>(blockIdx.z));
}

__device__ __forceinline__ int grid_blocks() {
    return static_cast<int>(gridDim.x) * static_cast<int>(gridDim.y) * static_cast<int>(gridDim.z);
}

// MUL24 (0x00DCD12D) places t = 8*lane+j at row=8*(lane>>4)+j, col=lane&15 (direct gfx12 WMMA B-fragment order).
template <int K2>
struct Mul24Win {
    static constexpr int TW = 4 * K2;
    static constexpr int RING = 128 * K2;
    static constexpr int D = (K2 + 1) / 2;
    int hi[4], lo[4], sh[4];
    __device__ __forceinline__ explicit Mul24Win(int lane) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p = 8 * lane + 2 * q;
            int s = (((p + 1) * K2) >> 1) - 16;
            if (s < 0) s += RING;
            const int h = s >> 5;
            const int o = s & 31;
            hi[q] = h;
            lo[q] = o ? (h + 1 == TW ? 0 : h + 1) : h;
            sh[q] = (32 - o) & 31;
        }
    }
};

template <int D>
__device__ __forceinline__ uint32_t mul24_pair_h2(uint32_t u) {
    const uint32_t s0 = u >> 16;
    const uint32_t s1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const int q0 = (static_cast<int>(__builtin_amdgcn_sad_u8(__umul24(s0, 0x00DCD12Du), 0u, 0u)) - 509) >> 2;
    const int q1 = (static_cast<int>(__builtin_amdgcn_sad_u8(__umul24(s1, 0x00DCD12Du), 0u, 0u)) - 509) >> 2;
    const __half2 h = __float22half2_rn(make_float2(static_cast<float>(q0), static_cast<float>(q1)));
    return __builtin_bit_cast(uint32_t, h);
}

template <int D>
__device__ __forceinline__ uint32_t mul24_pair_u8(uint32_t u) {
    const uint32_t s0 = u >> 16;
    const uint32_t s1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t q0 = __builtin_amdgcn_sad_u8(__umul24(s0, 0x00DCD12Du), 0u, 3u) >> 2;
    const uint32_t q1 = __builtin_amdgcn_sad_u8(__umul24(s1, 0x00DCD12Du), 0u, 3u) >> 2;
    return q0 | (q1 << 8);
}

template <int K2>
__device__ __forceinline__ void mul24_dot2_8tiles(const uint32_t* st, const Mul24Win<K2>& win,
                                                  const uint32_t (&xarr)[4], float (&s)[8]) {
    constexpr int TW = 4 * K2;
    constexpr int D = Mul24Win<K2>::D;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t* tw = st + t * TW;
        float a = s[t];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t u = __builtin_amdgcn_alignbit(tw[win.hi[q]], tw[win.lo[q]], win.sh[q]);
            a = dot2(mul24_pair_h2<D>(u), xarr[q], a);
        }
        s[t] = a;
    }
}

template <int K2>
__device__ __forceinline__ void dense_dot2_mul24_k2(const __half* xh, const uint32_t* T, long long stride_k,
                                                    long long stride_nb, const __half* svh, void* y, int y_dtype,
                                                    int rows, int N, int K, int gwave, int total_waves, int lane,
                                                    uint32_t* st, float* red) {
    const int nb_count = N >> 7;
    const int nkt = K >> 4;
    const int total = rows * nb_count;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    for (int item = gwave; item < total; item += total_waves) {
        const int row = item / nb_count;
        const int nb = item - row * nb_count;
        const uint32_t* Tb = T + static_cast<long long>(nb) * stride_nb;
        const __half* xrow = xh + static_cast<size_t>(row) * K;
        float s[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) s[t] = 0.0f;
        for (int kt = 0; kt < nkt; ++kt) {
            stage8<K2>(st, Tb, stride_k, kt, lane);
            lds_fence();
            const uint4 xv = *reinterpret_cast<const uint4*>(xrow + kt * 16 + 8 * h);
            const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
            mul24_dot2_8tiles<K2>(st, win, xarr, s);
            __builtin_amdgcn_wave_barrier();
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float tot = s[t] + partner(s[t]);
            if (lane < 16) red[t * 16 + lane] = tot;
        }
        lds_fence();
        const int c4 = 4 * lane;
        float v[4] = {red[c4], red[c4 + 1], red[c4 + 2], red[c4 + 3]};
        fwht128(v, lane);
        const int col = nb * 128 + c4;
        const float sc = kMul24Scale * kHadScale;
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * sc * (svh != nullptr ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, y_dtype, static_cast<long long>(row) * N + col, v);
        __builtin_amdgcn_wave_barrier();
    }
}

template <int K2>
__device__ __forceinline__ void dense_dot2_mul24_split_k2(const __half* xh, const uint32_t* T, long long stride_k,
                                                         long long stride_nb, const __half* svh, float* partial,
                                                         int rows, int N, int K, int split_k, int item, int lane, uint32_t* st, float* red) {
    const int nb_count = N >> 7;
    const int ks = item % split_k;
    const int tmp = item / split_k;
    const int nb = tmp % nb_count;
    const int row = tmp / nb_count;
    const int nkt = K >> 4;
    const int kt_begin = (nkt * ks) / split_k, kt_end = (nkt * (ks + 1)) / split_k;
    const uint32_t* Tb = T + static_cast<long long>(nb) * stride_nb;
    const __half* xrow = xh + static_cast<size_t>(row) * K;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        stage8<K2>(st, Tb, stride_k, kt, lane);
        lds_fence();
        const uint4 xv = *reinterpret_cast<const uint4*>(xrow + kt * 16 + 8 * h);
        const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
        mul24_dot2_8tiles<K2>(st, win, xarr, s);
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float tot = s[t] + partner(s[t]);
        if (lane < 16) red[t * 16 + lane] = tot;
    }
    lds_fence();
    const int c4 = 4 * lane;
    float v[4] = {red[c4], red[c4 + 1], red[c4 + 2], red[c4 + 3]};
    fwht128(v, lane);
    const int col = nb * 128 + c4;
    const float sc = kMul24Scale * kHadScale;
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * sc * (svh != nullptr ? __half2float(svh[col + j]) : 1.0f);
    const long long off = (static_cast<long long>(row) * split_k + ks) * N + col;
    *reinterpret_cast<f32x4*>(partial + off) = f32x4{v[0], v[1], v[2], v[3]};
    __builtin_amdgcn_wave_barrier();
}

template <int K2>
__device__ __forceinline__ void w1_mul24_k2(const __half* x_rot, const uint32_t* T, const __half* svh,
                                            int32_t e, int32_t p, int32_t nb, int32_t N_inter, int32_t K_latent,
                                            float clamp_scale, float inv_clamp_scale, uint16_t* inter,
                                            int lane, uint32_t* st, float* red) {
    constexpr int TW = 4 * K2;
    const int NTILES = N_inter >> 4;
    const int nkt = K_latent >> 4;
    const long long stride_k = static_cast<long long>(NTILES) * TW;
    const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
    const __half* xrow = x_rot + static_cast<size_t>(p) * K_latent;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    for (int kt = 0; kt < nkt; ++kt) {
        stage8<K2>(st, Tb, stride_k, kt, lane);
        lds_fence();
        const uint4 xv = *reinterpret_cast<const uint4*>(xrow + kt * 16 + 8 * h);
        const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
        mul24_dot2_8tiles<K2>(st, win, xarr, s);
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float tot = s[t] + partner(s[t]);
        if (lane < 16) red[t * 16 + lane] = tot;
    }
    lds_fence();
    const int c4 = 4 * lane;
    float v[4] = {red[c4], red[c4 + 1], red[c4 + 2], red[c4 + 3]};
    fwht128(v, lane);
    const int col = nb * 128 + c4;
    const long long oidx = static_cast<long long>(p) * N_inter + col;
    const long long ecol = static_cast<long long>(e) * N_inter + col;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sv = (svh != nullptr) ? __half2float(svh[ecol + j]) : 1.0f;
        const float xv = v[j] * kMul24Scale * kHadScale * sv;
        inter[oidx + j] = f32_to_bf16_rn(clamped_relu2(xv, clamp_scale, inv_clamp_scale));
    }
    __builtin_amdgcn_wave_barrier();
}

template <int K2>
__device__ __attribute__((noinline)) void w2_mul24_slot_k2(const uint16_t* inter_p, const __half* suh_row,
                                                            const __half* svh_row, const uint32_t* T, int32_t nb,
                                                            int32_t K_latent, int32_t N_inter, float wt, int32_t kb_begin,
                                                            int32_t kb_end, int lane, uint32_t* st, float* red, __half* xrot, float (&acc4)[4]) {
    constexpr int TW = 4 * K2;
    const int NTILES = K_latent >> 4;
    const long long stride_k = static_cast<long long>(NTILES) * TW;
    const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
    const Mul24Win<K2> win(lane);
    const int h = lane >> 4;
    float s[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = 0.0f;
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        const int col = kb * 128 + 4 * lane;
        float rv[4];
        load_bf16_4(inter_p + col, rv);
        if (suh_row != nullptr) {
            float sv[4];
            load_f16_4(suh_row + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) rv[j] *= sv[j];
        }
        fwht128(rv, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) xrot[4 * lane + j] = __float2half_rn(opaque(rv[j] * kHadScale));
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int kt = kb * 8 + t;
            stage8<K2>(st, Tb, stride_k, kt, lane);
            lds_fence();
            const uint4 xv = *reinterpret_cast<const uint4*>(xrot + t * 16 + 8 * h);
            const uint32_t xarr[4] = {xv.x, xv.y, xv.z, xv.w};
            mul24_dot2_8tiles<K2>(st, win, xarr, s);
            __builtin_amdgcn_wave_barrier();
        }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float tot = s[t] + partner(s[t]);
        if (lane < 16) red[t * 16 + lane] = tot;
    }
    lds_fence();
    const int c4 = 4 * lane;
    float v[4] = {red[c4], red[c4 + 1], red[c4 + 2], red[c4 + 3]};
    fwht128(v, lane);
    const int col = nb * 128 + c4;
    const float sc = kMul24Scale * kHadScale;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sv = (svh_row != nullptr) ? __half2float(svh_row[col + j]) : 1.0f;
        acc4[j] = fmaf(wt, v[j] * sc * sv, acc4[j]);
    }
    __builtin_amdgcn_wave_barrier();
}

template <int K2>
__device__ __forceinline__ i32x2 mul24_tile_b_u8(const uint32_t* tw, const Mul24Win<K2>& win) {
    constexpr int D = Mul24Win<K2>::D;
    uint32_t p[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t u = __builtin_amdgcn_alignbit(tw[win.hi[q]], tw[win.lo[q]], win.sh[q]);
        p[q] = mul24_pair_u8<D>(u);
    }
    return i32x2{static_cast<int>(p[0] | (p[1] << 16)), static_cast<int>(p[2] | (p[3] << 16))};
}

template <int K2>
__device__ __forceinline__ void dense_i8_mul24_k2(const int8_t* xq, const float* x_scale, const float* x_sum,
                                                  const uint32_t* T, long long stride_k, long long stride_nb,
                                                  const __half* svh, void* y, int y_dtype, int rows, int N, int K,
                                                  int nb, int wave, int nwaves, int lane, uint32_t* twst, float* epi) {
    constexpr int TW = 4 * K2;
    const int nkt = K >> 4;
    const Mul24Win<K2> win(lane);
    const uint32_t* Tb = T + static_cast<long long>(nb) * stride_nb;
    for (int m0 = 0; m0 < rows; m0 += 16) {
        for (int nt = wave; nt < 8; nt += nwaves) {
            i32x8 acc;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0;
            for (int kt = 0; kt < nkt; ++kt) {
                const uint32_t* tp = Tb + static_cast<long long>(kt) * stride_k + static_cast<long long>(nt) * TW;
                for (int i = lane; i < TW; i += 32) twst[i] = tp[i];
                lds_fence();
                const i32x2 b = mul24_tile_b_u8<K2>(twst, win);
                const int row = m0 + (lane & 15);
                const int kh = lane >> 4;
                i32x2 a = i32x2{0, 0};
                if (row < rows) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(xq + static_cast<size_t>(row) * K + kt * 16 + 8 * kh);
                    a = i32x2{static_cast<int>(raw.x), static_cast<int>(raw.y)};
                }
                acc = wmma_i8(a, b, acc);
                __builtin_amdgcn_wave_barrier();
            }
            const int h = lane >> 4;
            const int col = nt * 16 + (lane & 15);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = m0 + 8 * h + r;
                float val = 0.0f;
                if (row < rows) val = fmaf(kMul24Scale * x_scale[row], static_cast<float>(acc[r]), kMul24Bias * x_sum[row]);
                epi[(8 * h + r) * 128 + col] = val;
            }
        }
        __syncthreads();
        for (int r = wave; r < 16; r += nwaves) {
            const int row = m0 + r;
            if (row >= rows) continue;
            const int colb = nb * 128 + 4 * lane;
            float v[4];
            v[0] = epi[r * 128 + 4 * lane + 0];
            v[1] = epi[r * 128 + 4 * lane + 1];
            v[2] = epi[r * 128 + 4 * lane + 2];
            v[3] = epi[r * 128 + 4 * lane + 3];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sv = (svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f;
                v[j] = v[j] * kHadScale * sv;
            }
            store_out4(y, y_dtype, static_cast<long long>(row) * N + colb, v);
        }
        __syncthreads();
    }
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dense_dot2(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, void* y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t k2) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 8) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = linear_block() * wpb + wave;
    const int total_waves = grid_blocks() * wpb;
    __shared__ __align__(16) uint32_t sh_stage[8][512];
    __shared__ float sh_red[8][128];
#define ML5_M24_DD_CASE(K2_) case K2_: dense_dot2_mul24_k2<K2_>(xh, T, stride_k, stride_nb, svh, y, y_dtype, rows, N, K, gwave, total_waves, lane, sh_stage[wave], sh_red[wave]); break;
    switch (k2) {
        ML5_M24_DD_CASE(2)
        ML5_M24_DD_CASE(3)
        ML5_M24_DD_CASE(4)
        ML5_M24_DD_CASE(5)
        ML5_M24_DD_CASE(6)
        ML5_M24_DD_CASE(7)
        ML5_M24_DD_CASE(8)
        ML5_M24_DD_CASE(9)
        ML5_M24_DD_CASE(10)
        ML5_M24_DD_CASE(12)
        ML5_M24_DD_CASE(14)
        ML5_M24_DD_CASE(16)
        default: break;
    }
#undef ML5_M24_DD_CASE
}

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dense_i8_wmma(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb, const __half* __restrict__ svh,
    void* y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t k2) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int nwaves = static_cast<int>(blockDim.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    __shared__ float sh_epi[16 * 128];
    const int nb_count = N >> 7;
    const int linb = linear_block();
    const int total_blocks = grid_blocks();
    for (int nb = linb; nb < nb_count; nb += total_blocks) {
#define ML5_M24_I8_CASE(K2_) case K2_: dense_i8_mul24_k2<K2_>(xq, x_scale, x_sum, T, stride_k, stride_nb, svh, y, y_dtype, rows, N, K, nb, wave, nwaves, lane, sh_tw[wave], sh_epi); break;
        switch (k2) {
            ML5_M24_I8_CASE(2)
            ML5_M24_I8_CASE(3)
            ML5_M24_I8_CASE(4)
            ML5_M24_I8_CASE(5)
            ML5_M24_I8_CASE(6)
            ML5_M24_I8_CASE(7)
            ML5_M24_I8_CASE(8)
            ML5_M24_I8_CASE(9)
            ML5_M24_I8_CASE(10)
            ML5_M24_I8_CASE(12)
            ML5_M24_I8_CASE(14)
            ML5_M24_I8_CASE(16)
            default: break;
        }
#undef ML5_M24_I8_CASE
    }
}

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w1_relu2(
    const __half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs,
    const int32_t* __restrict__ w1_k2, const __half* __restrict__ w1_svh, const int32_t* __restrict__ top_ids,
    uint16_t* __restrict__ inter, int32_t rows, int32_t topk, int32_t N_inter, int32_t K_latent,
    float clamp_scale, float inv_clamp_scale) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 8) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = linear_block() * wpb + wave;
    const int total_waves = grid_blocks() * wpb;
    const int nblk = N_inter >> 7;
    const int total = rows * topk * nblk;
    __shared__ __align__(16) uint32_t sh_stage[8][512];
    __shared__ float sh_red[8][128];
    for (int item = gwave; item < total; item += total_waves) {
        const int p = item / nblk;
        const int nb = item - p * nblk;
        const int e = top_ids[p];
        if (e < 0 || w1_k2[e] == 0 || w1_trellis_ptrs[e] == 0) {
            const long long zb = static_cast<long long>(p) * N_inter + nb * 128 + 4 * lane;
            inter[zb] = 0; inter[zb + 1] = 0; inter[zb + 2] = 0; inter[zb + 3] = 0;
            continue;
        }
        const int32_t k2 = w1_k2[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
#define ML5_M24_W1_CASE(K2_) case K2_: w1_mul24_k2<K2_>(x_rot, T, w1_svh, e, p, nb, N_inter, K_latent, clamp_scale, inv_clamp_scale, inter, lane, sh_stage[wave], sh_red[wave]); break;
        switch (k2) {
            ML5_M24_W1_CASE(2)
            ML5_M24_W1_CASE(3)
            ML5_M24_W1_CASE(4)
            ML5_M24_W1_CASE(5)
            ML5_M24_W1_CASE(6)
            ML5_M24_W1_CASE(7)
            ML5_M24_W1_CASE(8)
            ML5_M24_W1_CASE(9)
            ML5_M24_W1_CASE(10)
            ML5_M24_W1_CASE(12)
            ML5_M24_W1_CASE(14)
            ML5_M24_W1_CASE(16)
            default: break;
        }
#undef ML5_M24_W1_CASE
    }
}

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w2_accum(
    const uint16_t* __restrict__ inter, __half* __restrict__ inter_rot_scratch,
    const uint64_t* __restrict__ w2_trellis_ptrs, const int32_t* __restrict__ w2_k2, const __half* __restrict__ w2_suh,
    const __half* __restrict__ w2_svh, const int32_t* __restrict__ top_ids, const float* __restrict__ top_weights,
    uint16_t* __restrict__ out, int32_t rows, int32_t topk, int32_t K_latent, int32_t N_inter) {
    (void)inter_rot_scratch;
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 8) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = linear_block() * wpb + wave;
    const int total_waves = grid_blocks() * wpb;
    const int kblk = K_latent >> 7;
    const int total = rows * kblk;
    __shared__ __align__(16) uint32_t sh_stage[8][512];
    __shared__ float sh_red[8][128];
    __shared__ __align__(16) __half sh_xrot[8][128];
    for (int item = gwave; item < total; item += total_waves) {
        const int row = item / kblk;
        const int nb = item - row * kblk;
        float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int slot = 0; slot < topk; ++slot) {
            const int p = row * topk + slot;
            const int e = top_ids[p];
            if (e < 0 || w2_k2[e] == 0 || w2_trellis_ptrs[e] == 0) continue;
            const int32_t k2 = w2_k2[e];
            const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
            const uint16_t* inter_p = inter + static_cast<long long>(p) * N_inter;
            const __half* suh_row = (w2_suh != nullptr) ? (w2_suh + static_cast<long long>(e) * N_inter) : nullptr;
            const __half* svh_row = (w2_svh != nullptr) ? (w2_svh + static_cast<long long>(e) * K_latent) : nullptr;
            const float wt = top_weights[p];
#define ML5_M24_W2_CASE(K2_) case K2_: w2_mul24_slot_k2<K2_>(inter_p, suh_row, svh_row, T, nb, K_latent, N_inter, wt, 0, N_inter >> 7, lane, sh_stage[wave], sh_red[wave], sh_xrot[wave], acc4); break;
            switch (k2) {
                ML5_M24_W2_CASE(2)
                ML5_M24_W2_CASE(3)
                ML5_M24_W2_CASE(4)
                ML5_M24_W2_CASE(5)
                ML5_M24_W2_CASE(6)
                ML5_M24_W2_CASE(7)
                ML5_M24_W2_CASE(8)
                ML5_M24_W2_CASE(9)
                ML5_M24_W2_CASE(10)
                ML5_M24_W2_CASE(12)
                ML5_M24_W2_CASE(14)
                ML5_M24_W2_CASE(16)
                default: break;
            }
#undef ML5_M24_W2_CASE
        }
        const long long ob = static_cast<long long>(row) * K_latent + nb * 128 + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) out[ob + j] = f32_to_bf16_rn(acc4[j]);
    }
}

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dense_dot2_split(
    const __half* __restrict__ xh, const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    const __half* __restrict__ svh, float* __restrict__ partial_f32, int32_t rows, int32_t N, int32_t K, int32_t k2, int32_t split_k) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 8) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = linear_block() * wpb + wave;
    const int total_waves = grid_blocks() * wpb;
    const int total = rows * (N >> 7) * split_k;
    __shared__ __align__(16) uint32_t sh_stage[8][512];
    __shared__ float sh_red[8][128];
#define ML5_M24_DDS_CASE(K2_) case K2_: dense_dot2_mul24_split_k2<K2_>(xh, T, stride_k, stride_nb, svh, partial_f32, rows, N, K, split_k, item, lane, sh_stage[wave], sh_red[wave]); break;
    for (int item = gwave; item < total; item += total_waves) {
        switch (k2) {
            ML5_M24_DDS_CASE(2) ML5_M24_DDS_CASE(3) ML5_M24_DDS_CASE(4) ML5_M24_DDS_CASE(5)
            ML5_M24_DDS_CASE(6) ML5_M24_DDS_CASE(7) ML5_M24_DDS_CASE(8) ML5_M24_DDS_CASE(9)
            ML5_M24_DDS_CASE(10) ML5_M24_DDS_CASE(12) ML5_M24_DDS_CASE(14) ML5_M24_DDS_CASE(16)
            default: break;
        }
    }
#undef ML5_M24_DDS_CASE
}

__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w2_split(
    const uint16_t* __restrict__ inter, float* __restrict__ partial_f32, const uint64_t* __restrict__ w2_trellis_ptrs,
    const int32_t* __restrict__ w2_k2, const __half* __restrict__ w2_suh, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_weights, int32_t rows, int32_t topk, int32_t K_latent, int32_t N_inter, int32_t split_k) {
    const int wave = static_cast<int>(threadIdx.x >> 5);
    if (wave >= 8) return;
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = linear_block() * wpb + wave;
    const int total_waves = grid_blocks() * wpb;
    const int kblk = K_latent >> 7;
    const int total = rows * topk * kblk * split_k;
    __shared__ __align__(16) uint32_t sh_stage[8][512];
    __shared__ float sh_red[8][128];
    __shared__ __align__(16) __half sh_xrot[8][128];
    for (int item = gwave; item < total; item += total_waves) {
        const int ks = item % split_k;
        const int tmp = item / split_k;
        const int nb = tmp % kblk;
        const int p = tmp / kblk;
        const int e = top_ids[p];
        const long long out_off = static_cast<long long>(p * split_k + ks) * K_latent + nb * 128 + 4 * lane;
        if (e < 0 || w2_k2[e] == 0 || w2_trellis_ptrs[e] == 0) {
            *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{0.0f, 0.0f, 0.0f, 0.0f};
            continue;
        }
        const int32_t k2 = w2_k2[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        const uint16_t* inter_p = inter + static_cast<long long>(p) * N_inter;
        const __half* suh_row = (w2_suh != nullptr) ? (w2_suh + static_cast<long long>(e) * N_inter) : nullptr;
        const __half* svh_row = (w2_svh != nullptr) ? (w2_svh + static_cast<long long>(e) * K_latent) : nullptr;
        const float wt = top_weights[p];
        const int kblks = N_inter >> 7;
        const int kb_begin = (kblks * ks) / split_k;
        const int kb_end = (kblks * (ks + 1)) / split_k;
        float acc4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#define ML5_M24_W2S_CASE(K2_) case K2_: w2_mul24_slot_k2<K2_>(inter_p, suh_row, svh_row, T, nb, K_latent, N_inter, wt, kb_begin, kb_end, lane, sh_stage[wave], sh_red[wave], sh_xrot[wave], acc4); break;
        switch (k2) {
            ML5_M24_W2S_CASE(2) ML5_M24_W2S_CASE(3) ML5_M24_W2S_CASE(4) ML5_M24_W2S_CASE(5)
            ML5_M24_W2S_CASE(6) ML5_M24_W2S_CASE(7) ML5_M24_W2S_CASE(8) ML5_M24_W2S_CASE(9)
            ML5_M24_W2S_CASE(10) ML5_M24_W2S_CASE(12) ML5_M24_W2S_CASE(14) ML5_M24_W2S_CASE(16)
            default: break;
        }
#undef ML5_M24_W2S_CASE
        *reinterpret_cast<f32x4*>(partial_f32 + out_off) = f32x4{acc4[0], acc4[1], acc4[2], acc4[3]};
    }
}

}  // extern "C"
