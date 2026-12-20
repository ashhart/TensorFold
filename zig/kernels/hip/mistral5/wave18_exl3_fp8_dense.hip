// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 18A EXL3 -> native gfx1201 FP8 (768 TOPS) dense WMMA.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;
typedef uint32_t w18_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 w18_nt_u4(const void* p) {
    const w18_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w18_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ f32x8 w18_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }

__device__ __forceinline__ f32x8 w18_wmma_fp8(i32x2 a, i32x2 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ float w18_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ uint32_t w18_pack_fp8_clamped(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
}

template <int D, bool HI>
__device__ __forceinline__ uint32_t w18_mul24_pair_fp8(uint32_t u, uint32_t prev) {
    const uint32_t s0 = u >> 16;
    const uint32_t s1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const float q0 = static_cast<float>(
        static_cast<int>(__builtin_amdgcn_sad_u8(__umul24(s0, 0x00DCD12Du), 0u, 3u) >> 2) - 128);
    const float q1 = static_cast<float>(
        static_cast<int>(__builtin_amdgcn_sad_u8(__umul24(s1, 0x00DCD12Du), 0u, 3u) >> 2) - 128);
    return __builtin_amdgcn_cvt_pk_fp8_f32(q0, q1, prev, HI);
}

template <int K2>
__device__ __forceinline__ i32x2 w18_mul24_tile_b_fp8(const uint32_t* tw, const ml5_mul24::Mul24Win<K2>& win) {
    constexpr int D = ml5_mul24::Mul24Win<K2>::D;
    const uint32_t u0 = __builtin_amdgcn_alignbit(tw[win.hi[0]], tw[win.lo[0]], win.sh[0]);
    const uint32_t u1 = __builtin_amdgcn_alignbit(tw[win.hi[1]], tw[win.lo[1]], win.sh[1]);
    const uint32_t u2 = __builtin_amdgcn_alignbit(tw[win.hi[2]], tw[win.lo[2]], win.sh[2]);
    const uint32_t u3 = __builtin_amdgcn_alignbit(tw[win.hi[3]], tw[win.lo[3]], win.sh[3]);
    uint32_t w0 = w18_mul24_pair_fp8<D, false>(u0, 0u);
    w0 = w18_mul24_pair_fp8<D, true>(u1, w0);
    uint32_t w1 = w18_mul24_pair_fp8<D, false>(u2, 0u);
    w1 = w18_mul24_pair_fp8<D, true>(u3, w1);
    return i32x2{static_cast<int>(w0), static_cast<int>(w1)};
}

__device__ __forceinline__ int32_t w18_clamp_rows(const int32_t* d_actual_rows, int32_t rows) {
    if (d_actual_rows == nullptr) return rows;
    const int32_t ar = d_actual_rows[0];
    return (ar < 1) ? 1 : ((ar < rows) ? ar : rows);
}

union __align__(16) W18DenseR32Smem {
    struct {
        uint32_t tw[2][8][48];
        uint8_t sa[2][2][32][16];
    } main;
    float epi[16 * 128];
    uint32_t prev;
};

}  // namespace

extern "C" {

// Fused BF16 -> suh -> fwht128 -> per-row OCP FP8 E4M3 ([-448, 448] clamped) + f32 scale (d_actual_rows-aware).
__global__ void __launch_bounds__(256) tf_ml5_w18_exl3_rot_quant_fp8(
    const uint16_t* __restrict__ x, const __half* __restrict__ suh, uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scale, const int32_t* __restrict__ d_actual_rows, int32_t rows, int32_t K) {
    const int32_t eff_rows = w18_clamp_rows(d_actual_rows, rows);
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int wpb = static_cast<int>(blockDim.x >> 5);
    const int gwave = static_cast<int>(blockIdx.x) * wpb + wave;
    const int total_waves = static_cast<int>(gridDim.x) * wpb;
    const int nkb = K >> 7;
    for (int row = gwave; row < eff_rows; row += total_waves) {
        const int64_t roff = static_cast<int64_t>(row) * K;
        float amax = 0.0f;
        for (int kb = 0; kb < nkb; ++kb) {
            const int col = kb * 128 + 4 * lane;
            float v[4];
            load_bf16_4(x + roff + col, v);
            if (suh != nullptr) {
                float sv[4];
                load_f16_4(suh + col, sv);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sv[j];
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * kHadScale));
        }
        amax = w18_wave_max(amax);
        const float scale = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
        const float s_in = kHadScale * inv;
        if (lane == 0) x_scale[row] = scale;
        for (int kb = 0; kb < nkb; ++kb) {
            const int col = kb * 128 + 4 * lane;
            float v[4];
            load_bf16_4(x + roff + col, v);
            if (suh != nullptr) {
                float sv[4];
                load_f16_4(suh + col, sv);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sv[j];
            }
            fwht128(v, lane);
            *reinterpret_cast<uint32_t*>(x_fp8 + roff + col) =
                w18_pack_fp8_clamped(v[0] * s_in, v[1] * s_in, v[2] * s_in, v[3] * s_in);
        }
    }
}

// Pre-dequantizes EXL3 MUL24 K2=12 trellis into WMMA-register-packed OCP FP8 E4M3 (zero LDS needed for B).
__global__ void __launch_bounds__(256) tf_ml5_w18_exl3_mul24_dequant_k12_fp8(
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    uint8_t* __restrict__ W_fp8, int32_t N, int32_t K) {
    constexpr int K2 = 12, TW = 4 * K2;
    const int nb = static_cast<int>(blockIdx.x), kt = static_cast<int>(blockIdx.y);
    const int wave = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31u);
    const int nkt = K >> 4;
    if (nb >= (N >> 7) || kt >= nkt) return;
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    const ml5_mul24::Mul24Win<K2> win(lane);
    const uint32_t* tp = T + static_cast<int64_t>(nb) * stride_nb + static_cast<int64_t>(kt) * stride_k +
                         static_cast<int64_t>(wave) * TW;
    if (lane < 12) *reinterpret_cast<uint4*>(sh_tw[wave] + lane * 4) = w18_nt_u4(tp + lane * 4);
    lds_fence();
    const i32x2 b = w18_mul24_tile_b_fp8<K2>(sh_tw[wave], win);
    const int64_t off = ((((static_cast<int64_t>(nb) * nkt + kt) * 8 + wave) * 32 + lane) * 8);
    *reinterpret_cast<uint2*>(W_fp8 + off) = make_uint2(static_cast<uint32_t>(b[0]), static_cast<uint32_t>(b[1]));
}

// Pure 768 TOPS gfx1201 fp8_fp8 WMMA GEMM (BM=128, BN=128, BK=64) over packed EXL3 FP8 weights + fwht128 epilogue.
__global__ void __launch_bounds__(256, 2) tf_ml5_w18_fp8_wmma_gemm_k12_epi(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint8_t* __restrict__ W_fp8_packed, const __half* __restrict__ svh,
    void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int nM = static_cast<int>(gridDim.y), nN = static_cast<int>(gridDim.x);
    const int lid = static_cast<int>(blockIdx.x) + nN * static_cast<int>(blockIdx.y);
    const int nb = lid / nM, mt = lid - nb * nM, mbase = mt * 128;
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, sw = (mr >> 1) & 7;
    __shared__ __align__(16) union {
        uint8_t x[2][128][64];
        float epi[2][16 * 128];
    } smem;
    const int nkt = K >> 4, nks = (nkt + 3) >> 2;
    f32x8 acc[8] = {w18_zf(), w18_zf(), w18_zf(), w18_zf(), w18_zf(), w18_zf(), w18_zf(), w18_zf()};
    auto load_x = [&](int ks, int buf) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256, row = idx >> 2, kl = idx & 3, kt = ks * 4 + kl;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kt < nkt && mbase + row < rows)
                v = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(mbase + row) * K + kt * 16);
            const int sr = (row >> 1) & 7;
            const int p0 = (kl * 2) ^ sr, p1 = (kl * 2 + 1) ^ sr;
            *reinterpret_cast<uint2*>(smem.x[buf][row] + p0 * 8) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(smem.x[buf][row] + p1 * 8) = make_uint2(v.z, v.w);
        }
    };
    if (nks > 0) load_x(0, 0);
    __syncthreads();
    const int64_t wbase = ((static_cast<int64_t>(nb) * nkt * 8 + wave) * 32 + lane) * 8;
    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1, kt = ks * 4;
        if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
        uint2 q0 = make_uint2(0u, 0u), q1 = q0, q2 = q0, q3 = q0;
        if (kt + 0 < nkt) q0 = *reinterpret_cast<const uint2*>(W_fp8_packed + wbase + static_cast<int64_t>(kt + 0) * 2048);
        if (kt + 1 < nkt) q1 = *reinterpret_cast<const uint2*>(W_fp8_packed + wbase + static_cast<int64_t>(kt + 1) * 2048);
        if (kt + 2 < nkt) q2 = *reinterpret_cast<const uint2*>(W_fp8_packed + wbase + static_cast<int64_t>(kt + 2) * 2048);
        if (kt + 3 < nkt) q3 = *reinterpret_cast<const uint2*>(W_fp8_packed + wbase + static_cast<int64_t>(kt + 3) * 2048);
        const i32x2 b0 = i32x2{static_cast<int>(q0.x), static_cast<int>(q0.y)};
        const i32x2 b1 = i32x2{static_cast<int>(q1.x), static_cast<int>(q1.y)};
        const i32x2 b2 = i32x2{static_cast<int>(q2.x), static_cast<int>(q2.y)};
        const i32x2 b3 = i32x2{static_cast<int>(q3.x), static_cast<int>(q3.y)};
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint8_t* xr = smem.x[buf][m * 16 + mr];
            const uint2 a0r = *reinterpret_cast<const uint2*>(xr + (h ^ sw) * 8);
            const uint2 a1r = *reinterpret_cast<const uint2*>(xr + ((2 + h) ^ sw) * 8);
            const uint2 a2r = *reinterpret_cast<const uint2*>(xr + ((4 + h) ^ sw) * 8);
            const uint2 a3r = *reinterpret_cast<const uint2*>(xr + ((6 + h) ^ sw) * 8);
            acc[m] = w18_wmma_fp8(i32x2{static_cast<int>(a3r.x), static_cast<int>(a3r.y)}, b3,
                     w18_wmma_fp8(i32x2{static_cast<int>(a2r.x), static_cast<int>(a2r.y)}, b2,
                     w18_wmma_fp8(i32x2{static_cast<int>(a1r.x), static_cast<int>(a1r.y)}, b1,
                     w18_wmma_fp8(i32x2{static_cast<int>(a0r.x), static_cast<int>(a0r.y)}, b0, acc[m]))));
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int m0 = mbase + m * 16, eb = m & 1, col = wave * 16 + mr;
        if (m0 >= rows) break;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int row = m0 + 8 * h + rr;
            smem.epi[eb][(8 * h + rr) * 128 + col] = (row < rows) ? (kMul24Scale * x_scale[row] * acc[m][rr]) : 0.0f;
        }
        __syncthreads();
        for (int rr = wave; rr < 16; rr += 8) {
            const int row = m0 + rr;
            if (row >= rows) continue;
            const int colb = nb * 128 + 4 * lane;
            const float4 raw = *reinterpret_cast<const float4*>(&smem.epi[eb][rr * 128 + 4 * lane]);
            float v[4] = {raw.x, raw.y, raw.z, raw.w};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v[j] = v[j] * kHadScale * ((svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f);
            store_out4(y, y_dtype, static_cast<int64_t>(row) * N + colb, v);
        }
    }
}

// On-the-fly EXL3 MUL24 K2=12 -> FP8 WMMA (BM=128, BN=128, BK=64) with double-buffered 0-bank-conflict LDS.
__global__ void __launch_bounds__(256, 2) tf_ml5_w18_exl3_dense_fp8_wmma_k12(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb, const __half* __restrict__ svh,
    void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    constexpr int K2 = 12, TW = 48;
    const int nb = static_cast<int>(blockIdx.x), mbase = static_cast<int>(blockIdx.y) * 128;
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, sw = (mr >> 1) & 7;
    __shared__ __align__(16) union {
        struct {
            uint8_t x[2][128][64];
            uint32_t tw[8][2 * TW];
        } main;
        float epi[2][16 * 128];
    } smem;
    const uint32_t* Tb = T + static_cast<int64_t>(nb) * stride_nb;
    const int nkt = K >> 4, nks = (nkt + 3) >> 2;
    const ml5_mul24::Mul24Win<K2> win(lane);
    f32x8 acc[8] = {w18_zf(), w18_zf(), w18_zf(), w18_zf(), w18_zf(), w18_zf(), w18_zf(), w18_zf()};
    auto load_x = [&](int ks, int buf) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256, row = idx >> 2, kl = idx & 3, kt = ks * 4 + kl;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kt < nkt && mbase + row < rows)
                v = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(mbase + row) * K + kt * 16);
            const int sr = (row >> 1) & 7;
            const int p0 = (kl * 2) ^ sr, p1 = (kl * 2 + 1) ^ sr;
            *reinterpret_cast<uint2*>(smem.main.x[buf][row] + p0 * 8) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(smem.main.x[buf][row] + p1 * 8) = make_uint2(v.z, v.w);
        }
    };
    if (nks > 0) load_x(0, 0);
    __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1, kt0 = ks * 4;
        if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int ktp = kt0 + pair * 2;
            if (lane < 24) {
                const int sub = (lane >= 12) ? 1 : 0, kt = ktp + sub, u = lane - sub * 12;
                const uint32_t* tp = Tb + static_cast<int64_t>(kt) * stride_k + static_cast<int64_t>(wave) * TW;
                *reinterpret_cast<uint4*>(&smem.main.tw[wave][lane * 4]) =
                    (kt < nkt) ? w18_nt_u4(tp + u * 4) : make_uint4(0u, 0u, 0u, 0u);
            }
            lds_fence();
            const i32x2 b0 = w18_mul24_tile_b_fp8<K2>(smem.main.tw[wave], win);
            const i32x2 b1 = w18_mul24_tile_b_fp8<K2>(smem.main.tw[wave] + TW, win);
            const int cbase = pair * 4;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const uint8_t* xr = smem.main.x[buf][m * 16 + mr];
                const uint2 a0r = *reinterpret_cast<const uint2*>(xr + ((cbase + h) ^ sw) * 8);
                const uint2 a1r = *reinterpret_cast<const uint2*>(xr + ((cbase + 2 + h) ^ sw) * 8);
                acc[m] = w18_wmma_fp8(i32x2{static_cast<int>(a1r.x), static_cast<int>(a1r.y)}, b1,
                         w18_wmma_fp8(i32x2{static_cast<int>(a0r.x), static_cast<int>(a0r.y)}, b0, acc[m]));
            }
            __builtin_amdgcn_wave_barrier();
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int m0 = mbase + m * 16, eb = m & 1, col = wave * 16 + mr;
        if (m0 >= rows) break;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int row = m0 + 8 * h + rr;
            smem.epi[eb][(8 * h + rr) * 128 + col] = (row < rows) ? (kMul24Scale * x_scale[row] * acc[m][rr]) : 0.0f;
        }
        __syncthreads();
        for (int rr = wave; rr < 16; rr += 8) {
            const int row = m0 + rr;
            if (row >= rows) continue;
            const int colb = nb * 128 + 4 * lane;
            const float4 raw = *reinterpret_cast<const float4*>(&smem.epi[eb][rr * 128 + 4 * lane]);
            float v[4] = {raw.x, raw.y, raw.z, raw.w};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v[j] = v[j] * kHadScale * ((svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f);
            store_out4(y, y_dtype, static_cast<int64_t>(row) * N + colb, v);
        }
    }
}

// Small-M (M=2..32) split-K on-the-fly EXL3 K2=12 -> 768 TOPS fp8_fp8 WMMA with exact d_actual_rows support.
__global__ void __launch_bounds__(256, 2) tf_ml5_w18_exl3_dense_fp8_wmma_r32_k12_sk(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb, const __half* __restrict__ svh,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    constexpr int K2 = 12, TW = 48;
    const int32_t eff_rows = w18_clamp_rows(d_actual_rows, rows);
    const int nb = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, nkt = K >> 4;
    if (nb >= (N >> 7) || eff_rows <= 0 || eff_rows > 32) return;
    const int kt0 = (nkt * ks) / split_k, kt1 = (nkt * (ks + 1)) / split_k;
    const bool two_tiles = (eff_rows > 16);
    const uint32_t* tiles = T + static_cast<int64_t>(nb) * stride_nb;
    const ml5_mul24::Mul24Win<K2> win(lane);
    __shared__ W18DenseR32Smem smem;
    auto load_group = [&](int buf, int kg) {
        if (tid < 64) {
            const int lr = tid >> 1, lsub = tid & 1, kt = kg + lsub;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (lr < eff_rows && kt < kt1)
                v = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(lr) * K + kt * 16);
            *reinterpret_cast<uint4*>(smem.main.sa[buf][lsub][lr]) = v;
        }
    };
    f32x8 acc0 = w18_zf(), acc1 = w18_zf();
    if (kt0 < kt1) {
        load_group(0, kt0);
        __syncthreads();
        uint4 pw = make_uint4(0u, 0u, 0u, 0u);
        if (lane < 12) pw = w18_nt_u4(tiles + static_cast<int64_t>(kt0) * stride_k + wave * TW + lane * 4);
        int buf = 0;
        for (int kg = kt0; kg < kt1; kg += 2, buf ^= 1) {
            if (kg + 2 < kt1) load_group(buf ^ 1, kg + 2);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kt = kg + sub;
                if (kt >= kt1) break;
                const int wb = kt & 1;
                if (lane < 12) *reinterpret_cast<uint4*>(smem.main.tw[wb][wave] + lane * 4) = pw;
                if (kt + 1 < kt1 && lane < 12)
                    pw = w18_nt_u4(tiles + static_cast<int64_t>(kt + 1) * stride_k + wave * TW + lane * 4);
                lds_fence();
                const i32x2 b = w18_mul24_tile_b_fp8<K2>(smem.main.tw[wb][wave], win);
                const uint2 a0r = *reinterpret_cast<const uint2*>(smem.main.sa[buf][sub][mr] + 8 * h);
                acc0 = w18_wmma_fp8(i32x2{static_cast<int>(a0r.x), static_cast<int>(a0r.y)}, b, acc0);
                if (two_tiles) {
                    const uint2 a1r = *reinterpret_cast<const uint2*>(smem.main.sa[buf][sub][16 + mr] + 8 * h);
                    acc1 = w18_wmma_fp8(i32x2{static_cast<int>(a1r.x), static_cast<int>(a1r.y)}, b, acc1);
                }
            }
            __syncthreads();
        }
    }
    const int c_in = wave * 16 + mr, col = nb * 128 + 4 * lane;
    const int nmt = two_tiles ? 2 : 1;
    for (int mt = 0; mt < nmt; ++mt) {
        const int rbase = mt * 16, rlim = min(16, eff_rows - rbase);
        const f32x8& ac = (mt == 0) ? acc0 : acc1;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int rl = 8 * h + rr;
            if (rl < rlim) smem.epi[rl * 128 + c_in] = ac[rr];
        }
        __syncthreads();
        if (split_k == 1) {
            for (int r = wave; r < rlim; r += 8) {
                const int gr = rbase + r;
                const float4 u = *reinterpret_cast<const float4*>(smem.epi + r * 128 + 4 * lane);
                float v[4] = {u.x, u.y, u.z, u.w};
                fwht128(v, lane);
                const float rsc = kMul24Scale * kHadScale * x_scale[gr];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= rsc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
                store_out4(y, y_dtype, static_cast<int64_t>(gr) * N + col, v);
            }
        } else {
            for (int r = wave; r < rlim; r += 8) {
                const float4 u = *reinterpret_cast<const float4*>(smem.epi + r * 128 + 4 * lane);
                *reinterpret_cast<float4*>(partials +
                    ((static_cast<int64_t>(nb) * split_k + ks) * rows + (rbase + r)) * 128 + 4 * lane) = u;
            }
        }
        __syncthreads();
    }
    if (split_k == 1) return;
    __threadfence();
    __syncthreads();
    if (tid == 0)
        smem.prev = __hip_atomic_fetch_add(&done_cnt[nb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (smem.prev != static_cast<uint32_t>(split_k - 1)) return;
    if (tid == 0) __hip_atomic_store(&done_cnt[nb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    for (int r = wave; r < eff_rows; r += 8) {
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < split_k; ++s) {
            const float4 q = *reinterpret_cast<const float4*>(partials +
                ((static_cast<int64_t>(nb) * split_k + s) * rows + r) * 128 + 4 * lane);
            v[0] += q.x; v[1] += q.y; v[2] += q.z; v[3] += q.w;
        }
        fwht128(v, lane);
        const float rsc = kMul24Scale * kHadScale * x_scale[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= rsc * ((svh != nullptr) ? __half2float(svh[col + j]) : 1.0f);
        store_out4(y, y_dtype, static_cast<int64_t>(r) * N + col, v);
    }
}

}  // extern "C"
