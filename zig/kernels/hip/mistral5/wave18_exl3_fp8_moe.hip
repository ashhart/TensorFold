// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 18A EXL3 -> native gfx1201 FP8 (768 TOPS) routed MoE WMMA.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Scale;
typedef uint32_t w18m_u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 w18m_nt_u4(const void* p) {
    const w18m_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w18m_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ f32x8 w18m_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }

__device__ __forceinline__ f32x8 w18m_wmma_fp8(i32x2 a, i32x2 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ float w18m_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ uint32_t w18m_pack_fp8_clamped(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
}

__device__ __forceinline__ int w18m_opaque_i32(int x) { asm volatile("" : "+v"(x)); return x; }

template <int D, bool HI>
__device__ __forceinline__ uint32_t w18m_mul24_pair_fp8(uint32_t u, uint32_t prev) {
    const uint32_t s0 = u >> 16;
    const uint32_t s1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const float q0 = static_cast<float>(
        static_cast<int>(__builtin_amdgcn_sad_u8(__umul24(s0, 0x00DCD12Du), 0u, 3u) >> 2) - 128);
    const float q1 = static_cast<float>(
        static_cast<int>(__builtin_amdgcn_sad_u8(__umul24(s1, 0x00DCD12Du), 0u, 3u) >> 2) - 128);
    return __builtin_amdgcn_cvt_pk_fp8_f32(q0, q1, prev, HI);
}

template <int K2>
__device__ __forceinline__ i32x2 w18m_mul24_tile_b_fp8(const uint32_t* tw, const ml5_mul24::Mul24Win<K2>& win) {
    constexpr int D = ml5_mul24::Mul24Win<K2>::D;
    const uint32_t u0 = __builtin_amdgcn_alignbit(tw[win.hi[0]], tw[win.lo[0]], win.sh[0]);
    const uint32_t u1 = __builtin_amdgcn_alignbit(tw[win.hi[1]], tw[win.lo[1]], win.sh[1]);
    const uint32_t u2 = __builtin_amdgcn_alignbit(tw[win.hi[2]], tw[win.lo[2]], win.sh[2]);
    const uint32_t u3 = __builtin_amdgcn_alignbit(tw[win.hi[3]], tw[win.lo[3]], win.sh[3]);
    uint32_t w0 = w18m_mul24_pair_fp8<D, false>(u0, 0u);
    w0 = w18m_mul24_pair_fp8<D, true>(u1, w0);
    uint32_t w1 = w18m_mul24_pair_fp8<D, false>(u2, 0u);
    w1 = w18m_mul24_pair_fp8<D, true>(u3, w1);
    return i32x2{static_cast<int>(w0), static_cast<int>(w1)};
}

}  // namespace

extern "C" {

// Per-pair BF16 -> suh[e] -> fwht128 -> per-row OCP FP8 E4M3 ([-448, 448] clamped) + f32 scale.
__global__ void __launch_bounds__(256) tf_ml5_w18_moe_rot_quant_fp8(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ top_ids, const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ n_active, const __half* __restrict__ suh,
    uint8_t* __restrict__ x_fp8, float* __restrict__ x_scale, int32_t rows, int32_t topk, int32_t K) {
    const int sidx = static_cast<int>(blockIdx.x);
    const int total_act = n_active[1];
    if (sidx >= total_act || sidx >= rows * topk) return;
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const int pair = sorted_pairs[sidx], row = pair / topk, e = top_ids[pair];
    const int nkb = K >> 7;
    const uint16_t* xrow = x + static_cast<int64_t>(row) * K;
    const __half* srow = (suh != nullptr) ? (suh + static_cast<int64_t>(e) * K) : nullptr;
    __shared__ float s_rot[2048];
    __shared__ float s_max[8];
    float amax = 0.0f;
    for (int kb = wave; kb < nkb; kb += 8) {
        const int col = kb * 128 + 4 * lane;
        float v[4];
        load_bf16_4(xrow + col, v);
        if (srow != nullptr) {
            float sv[4];
            load_f16_4(srow + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] *= kHadScale;
            s_rot[col + j] = v[j];
            amax = fmaxf(amax, fabsf(v[j]));
        }
    }
    amax = w18m_wave_max(amax);
    if (lane == 0) s_max[wave] = amax;
    __syncthreads();
    float atot = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) atot = fmaxf(atot, s_max[w]);
    const float scale = (atot > 0.0f) ? (atot * (1.0f / 448.0f)) : 0.0f;
    const float inv = (atot > 0.0f) ? (448.0f / atot) : 0.0f;
    if (tid == 0) x_scale[sidx] = scale;
    uint8_t* dst = x_fp8 + static_cast<int64_t>(sidx) * K;
    for (int kb = wave; kb < nkb; kb += 8) {
        const int col = kb * 128 + 4 * lane;
        *reinterpret_cast<uint32_t*>(dst + col) = w18m_pack_fp8_clamped(
            s_rot[col] * inv, s_rot[col + 1] * inv, s_rot[col + 2] * inv, s_rot[col + 3] * inv);
    }
}

// Prefill EXL3 W1 (K2=6, BM=128, BN=128, BK=64) 768 TOPS fp8_fp8 WMMA + fused relu2->w2_suh->fwht128->blk-FP8.
__global__ void __launch_bounds__(256, 2) tf_ml5_w18_exl3_moe_w1_fp8_fused_k6(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const __half* __restrict__ w2_suh, const int32_t* __restrict__ tile_desc_128,
    const int32_t* __restrict__ n_active, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, uint8_t* __restrict__ out_w2_xfp8,
    float* __restrict__ out_w2_xsc, int32_t N_inter, int32_t K_latent, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2, BM = 128;
    const int nb = static_cast<int>(blockIdx.x), n_nb = N_inter >> 7;
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const int ntiles = n_active[3];
    const int h = lane >> 4, mr = lane & 15, sw = (mr >> 1) & 7;
    __shared__ __align__(16) union {
        struct {
            uint8_t a[2][BM][64];
            uint32_t tw[8][2 * TW];
        } main;
        float epi[16 * 128];
    } smem;
    const int nkt = K_latent >> 4, nks = (nkt + 3) >> 2;
    const int64_t stride_k = static_cast<int64_t>(N_inter >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ti = static_cast<int>(blockIdx.y); ti < ntiles; ti += static_cast<int>(gridDim.y)) {
        const uint32_t desc = static_cast<uint32_t>(tile_desc_128[ti]);
        const int e = static_cast<int>(desc >> 16), m0 = static_cast<int>(desc & 0xffffu) << 7;
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const int rem = min(BM, cnt - m0), nm = (rem + 15) >> 4, sbase = off + m0;
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<int64_t>(nb * 8) * TW;
        f32x8 acc[8] = {w18m_zf(), w18m_zf(), w18m_zf(), w18m_zf(), w18m_zf(), w18m_zf(), w18m_zf(), w18m_zf()};
        auto load_x = [&](int ks, int buf) {
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int idx = tid + it * 256, row = idx >> 2, kl = idx & 3, kt = ks * 4 + kl;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (row < rem && kt < nkt)
                    v = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(sbase + row) * K_latent + kt * 16);
                const int sr = (row >> 1) & 7;
                const int p0 = (kl * 2) ^ sr, p1 = (kl * 2 + 1) ^ sr;
                *reinterpret_cast<uint2*>(smem.main.a[buf][row] + p0 * 8) = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(smem.main.a[buf][row] + p1 * 8) = make_uint2(v.z, v.w);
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
                if (lane < 2 * K2) {
                    const int sub = (lane >= K2) ? 1 : 0, kt = ktp + sub, u = lane - sub * K2;
                    const uint32_t* tp = Tb + static_cast<int64_t>(kt) * stride_k + static_cast<int64_t>(wave) * TW;
                    *reinterpret_cast<uint4*>(&smem.main.tw[wave][lane * 4]) =
                        (kt < nkt) ? w18m_nt_u4(tp + u * 4) : make_uint4(0u, 0u, 0u, 0u);
                }
                lds_fence();
                const i32x2 b0 = w18m_mul24_tile_b_fp8<K2>(smem.main.tw[wave], win);
                const i32x2 b1 = w18m_mul24_tile_b_fp8<K2>(smem.main.tw[wave] + TW, win);
                const int cbase = pair * 4;
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    if (m < nm) {
                        const uint8_t* xr = smem.main.a[buf][m * 16 + mr];
                        const uint2 a0r = *reinterpret_cast<const uint2*>(xr + ((cbase + h) ^ sw) * 8);
                        const uint2 a1r = *reinterpret_cast<const uint2*>(xr + ((cbase + 2 + h) ^ sw) * 8);
                        acc[m] = w18m_wmma_fp8(i32x2{static_cast<int>(a1r.x), static_cast<int>(a1r.y)}, b1,
                                 w18m_wmma_fp8(i32x2{static_cast<int>(a0r.x), static_cast<int>(a0r.y)}, b0, acc[m]));
                    }
                }
                __builtin_amdgcn_wave_barrier();
            }
            __syncthreads();
        }
        const int el = w18m_opaque_i32(lane), eh = el >> 4, emr = el & 15;
        const int col = wave * 16 + emr, colb = nb * 128 + 4 * el;
        const int64_t ecol = static_cast<int64_t>(e) * N_inter + colb;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < nm) {
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * eh + rr;
                    smem.epi[(8 * eh + rr) * 128 + col] =
                        (ml < rem) ? (kMul24Scale * x_scale[sbase + ml] * acc[m][rr]) : 0.0f;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += 8) {
                    const int ml = m * 16 + rr;
                    if (ml >= rem) continue;
                    const int sidx = sbase + ml;
                    const float4 er = *reinterpret_cast<const float4*>(&smem.epi[rr * 128 + 4 * el]);
                    float v[4] = {er.x, er.y, er.z, er.w};
                    fwht128(v, lane);
                    float rv[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
                        const uint16_t b16 =
                            f32_to_bf16_rn(clamped_relu2(v[j] * kHadScale * sv, clamp_scale, inv_clamp_scale));
                        float xv = bf16_to_f32(b16);
                        if (w2_suh != nullptr) xv *= __half2float(w2_suh[ecol + j]);
                        rv[j] = xv;
                    }
                    fwht128(rv, lane);
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { rv[j] *= kHadScale; amax = fmaxf(amax, fabsf(rv[j])); }
                    amax = w18m_wave_max(amax);
                    const float qsc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                    const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                    *reinterpret_cast<uint32_t*>(out_w2_xfp8 + static_cast<int64_t>(sidx) * N_inter + colb) =
                        w18m_pack_fp8_clamped(rv[0] * inv, rv[1] * inv, rv[2] * inv, rv[3] * inv);
                    if (lane == 0) out_w2_xsc[static_cast<int64_t>(sidx) * n_nb + nb] = qsc;
                }
                __syncthreads();
            }
        }
    }
}

// Prefill EXL3 W2 (K2=7, BM=64, BN=128, BK=64) 768 TOPS fp8_fp8 WMMA consuming per-128-block FP8 W1 output.
__global__ void __launch_bounds__(256, 2) tf_ml5_w18_exl3_moe_w2_fp8_blk_k7(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale_blk,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ tile_desc_64, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    constexpr int K2 = 7, TW = 4 * K2, BM = 64;
    const int nb = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31, ntiles = n_active[2], n_kb = N_inter >> 7;
    const int h = lane >> 4, mr = lane & 15, sw = (mr >> 1) & 7;
    __shared__ __align__(16) union {
        struct {
            uint8_t a[2][BM][64];
            uint32_t tw[8][2 * TW];
            float sc[BM];
        } main;
        float epi[16 * 128];
    } smem;
    const int64_t stride_k = static_cast<int64_t>(K_latent >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ti = static_cast<int>(blockIdx.y); ti < ntiles; ti += static_cast<int>(gridDim.y)) {
        const uint32_t desc = static_cast<uint32_t>(tile_desc_64[ti]);
        const int e = static_cast<int>(desc >> 16), m0 = static_cast<int>(desc & 0xffffu) << 6;
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const int rem = min(BM, cnt - m0), nm = (rem + 15) >> 4, sbase = off + m0;
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<int64_t>(nb * 8) * TW;
        f32x8 facc[4] = {w18m_zf(), w18m_zf(), w18m_zf(), w18m_zf()};
        auto load_x = [&](int ks, int buf) {
            const int row = tid >> 2, kl = tid & 3, kt = ks * 4 + kl;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (row < rem)
                v = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(sbase + row) * N_inter + kt * 16);
            const int sr = (row >> 1) & 7;
            const int p0 = (kl * 2) ^ sr, p1 = (kl * 2 + 1) ^ sr;
            *reinterpret_cast<uint2*>(smem.main.a[buf][row] + p0 * 8) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(smem.main.a[buf][row] + p1 * 8) = make_uint2(v.z, v.w);
        };
        if (n_kb > 0) load_x(0, 0);
        __syncthreads();
#pragma unroll 1
        for (int kb = 0; kb < n_kb; ++kb) {
            if (tid < BM) {
                smem.main.sc[tid] = (tid < rem)
                    ? (kMul24Scale * x_scale_blk[static_cast<int64_t>(sbase + tid) * n_kb + kb]) : 0.0f;
            }
            f32x8 bacc[4] = {w18m_zf(), w18m_zf(), w18m_zf(), w18m_zf()};
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const int ks = kb * 2 + sub, buf = ks & 1, kt0 = ks * 4;
                if (ks + 1 < n_kb * 2) load_x(ks + 1, buf ^ 1);
#pragma unroll 1
                for (int pair = 0; pair < 2; ++pair) {
                    const int ktp = kt0 + pair * 2;
                    if (lane < 2 * K2) {
                        const int st = (lane >= K2) ? 1 : 0, kt = ktp + st, u = lane - st * K2;
                        const uint32_t* tp = Tb + static_cast<int64_t>(kt) * stride_k + static_cast<int64_t>(wave) * TW;
                        *reinterpret_cast<uint4*>(&smem.main.tw[wave][lane * 4]) = w18m_nt_u4(tp + u * 4);
                    }
                    lds_fence();
                    const i32x2 b0 = w18m_mul24_tile_b_fp8<K2>(smem.main.tw[wave], win);
                    const i32x2 b1 = w18m_mul24_tile_b_fp8<K2>(smem.main.tw[wave] + TW, win);
                    const int cbase = pair * 4;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < nm) {
                            const uint8_t* xr = smem.main.a[buf][m * 16 + mr];
                            const uint2 a0r = *reinterpret_cast<const uint2*>(xr + ((cbase + h) ^ sw) * 8);
                            const uint2 a1r = *reinterpret_cast<const uint2*>(xr + ((cbase + 2 + h) ^ sw) * 8);
                            bacc[m] = w18m_wmma_fp8(i32x2{static_cast<int>(a1r.x), static_cast<int>(a1r.y)}, b1,
                                      w18m_wmma_fp8(i32x2{static_cast<int>(a0r.x), static_cast<int>(a0r.y)}, b0, bacc[m]));
                        }
                    }
                    __builtin_amdgcn_wave_barrier();
                }
                __syncthreads();
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < nm) {
#pragma unroll
                    for (int rr = 0; rr < 8; ++rr) {
                        const int ml = m * 16 + 8 * h + rr;
                        facc[m][rr] = fmaf(smem.main.sc[ml], bacc[m][rr], facc[m][rr]);
                    }
                }
            }
        }
        const int el = w18m_opaque_i32(lane), eh = el >> 4, emr = el & 15, col = wave * 16 + emr;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < nm) {
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * eh + rr;
                    smem.epi[(8 * eh + rr) * 128 + col] = (ml < rem) ? facc[m][rr] : 0.0f;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += 8) {
                    const int ml = m * 16 + rr;
                    if (ml >= rem) continue;
                    const int sidx = sbase + ml, colb = nb * 128 + 4 * el;
                    const float4 er = *reinterpret_cast<const float4*>(&smem.epi[rr * 128 + 4 * el]);
                    float v[4] = {er.x, er.y, er.z, er.w};
                    fwht128(v, lane);
                    const int pair = sorted_pairs[sidx];
                    const float wt = top_weights[pair];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w2_svh != nullptr)
                            ? __half2float(w2_svh[static_cast<int64_t>(e) * K_latent + colb + j]) : 1.0f;
                        partial_f32[static_cast<int64_t>(pair) * K_latent + colb + j] = wt * v[j] * kHadScale * sv;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Small-M (M=2..32) bucketed EXL3 MoE W1 (K2=6) 768 TOPS fp8_fp8 WMMA + fused blk-FP8 output for W2.
__global__ void __launch_bounds__(256, 2) tf_ml5_w18_exl3_moe_w1_fp8_m32_k6(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
    const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const __half* __restrict__ w2_suh, const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ n_active, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, uint8_t* __restrict__ out_w2_xfp8,
    float* __restrict__ out_w2_xsc, int32_t N_inter, int32_t K_latent, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2;
    const int nb = static_cast<int>(blockIdx.x), n_nb = N_inter >> 7, na = n_active[0];
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, nkt = K_latent >> 4;
    const int64_t stride_k = static_cast<int64_t>(N_inter >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    __shared__ __align__(16) union {
        struct {
            uint8_t a[2][32][32];
            uint32_t tw[8][2 * TW];
        } main;
        float epi[16 * 128];
    } smem;
    for (int ai = static_cast<int>(blockIdx.y); ai < na; ai += static_cast<int>(gridDim.y)) {
    const int e = active_experts[ai], off = expert_offsets[e], cnt = expert_counts[e];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
    if (T == nullptr || cnt <= 0) continue;
    const uint32_t* Tb = T + static_cast<int64_t>(nb * 8) * TW;
    for (int m0 = 0; m0 < cnt; m0 += 32) {
        const int rem = min(32, cnt - m0), sbase = off + m0;
        const bool two_t = (rem > 16);
        f32x8 acc0 = w18m_zf(), acc1 = w18m_zf();
        auto load_x = [&](int ks, int buf) {
            if (tid < 64) {
                const int r = tid >> 1, c = tid & 1, kt = ks * 2 + c;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < rem && kt < nkt)
                    v = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(sbase + r) * K_latent + kt * 16);
                *reinterpret_cast<uint4*>(smem.main.a[buf][r] + c * 16) = v;
            }
        };
        const int nks = (nkt + 1) >> 1;
        if (nks > 0) load_x(0, 0);
        __syncthreads();
        for (int ks = 0; ks < nks; ++ks) {
            const int buf = ks & 1, kt0 = ks * 2;
            if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
            if (lane < 2 * K2) {
                const int st = (lane >= K2) ? 1 : 0, kt = kt0 + st, u = lane - st * K2;
                const uint32_t* tp = Tb + static_cast<int64_t>(kt) * stride_k + static_cast<int64_t>(wave) * TW;
                *reinterpret_cast<uint4*>(&smem.main.tw[wave][lane * 4]) =
                    (kt < nkt) ? w18m_nt_u4(tp + u * 4) : make_uint4(0u, 0u, 0u, 0u);
            }
            lds_fence();
            const i32x2 b0 = w18m_mul24_tile_b_fp8<K2>(smem.main.tw[wave], win);
            const i32x2 b1 = w18m_mul24_tile_b_fp8<K2>(smem.main.tw[wave] + TW, win);
            const uint2 a00 = *reinterpret_cast<const uint2*>(smem.main.a[buf][mr] + 8 * h);
            const uint2 a01 = *reinterpret_cast<const uint2*>(smem.main.a[buf][mr] + 16 + 8 * h);
            acc0 = w18m_wmma_fp8(i32x2{static_cast<int>(a01.x), static_cast<int>(a01.y)}, b1,
                   w18m_wmma_fp8(i32x2{static_cast<int>(a00.x), static_cast<int>(a00.y)}, b0, acc0));
            if (two_t) {
                const uint2 a10 = *reinterpret_cast<const uint2*>(smem.main.a[buf][16 + mr] + 8 * h);
                const uint2 a11 = *reinterpret_cast<const uint2*>(smem.main.a[buf][16 + mr] + 16 + 8 * h);
                acc1 = w18m_wmma_fp8(i32x2{static_cast<int>(a11.x), static_cast<int>(a11.y)}, b1,
                       w18m_wmma_fp8(i32x2{static_cast<int>(a10.x), static_cast<int>(a10.y)}, b0, acc1));
            }
            __syncthreads();
        }
        const int el = w18m_opaque_i32(lane), eh = el >> 4, emr = el & 15;
        const int col = wave * 16 + emr, colb = nb * 128 + 4 * el;
        const int64_t ecol = static_cast<int64_t>(e) * N_inter + colb;
        const int nmt = two_t ? 2 : 1;
        for (int mt = 0; mt < nmt; ++mt) {
            const f32x8& ac = (mt == 0) ? acc0 : acc1;
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int ml = mt * 16 + 8 * eh + rr;
                smem.epi[(8 * eh + rr) * 128 + col] =
                    (ml < rem) ? (kMul24Scale * x_scale[sbase + ml] * ac[rr]) : 0.0f;
            }
            __syncthreads();
            for (int rr = wave; rr < 16; rr += 8) {
                const int ml = mt * 16 + rr;
                if (ml >= rem) continue;
                const int sidx = sbase + ml;
                const float4 er = *reinterpret_cast<const float4*>(&smem.epi[rr * 128 + 4 * el]);
                float v[4] = {er.x, er.y, er.z, er.w};
                fwht128(v, lane);
                float rv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
                    const uint16_t b16 =
                        f32_to_bf16_rn(clamped_relu2(v[j] * kHadScale * sv, clamp_scale, inv_clamp_scale));
                    float xv = bf16_to_f32(b16);
                    if (w2_suh != nullptr) xv *= __half2float(w2_suh[ecol + j]);
                    rv[j] = xv;
                }
                fwht128(rv, lane);
                float amax = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) { rv[j] *= kHadScale; amax = fmaxf(amax, fabsf(rv[j])); }
                amax = w18m_wave_max(amax);
                const float qsc = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
                const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
                *reinterpret_cast<uint32_t*>(out_w2_xfp8 + static_cast<int64_t>(sidx) * N_inter + colb) =
                    w18m_pack_fp8_clamped(rv[0] * inv, rv[1] * inv, rv[2] * inv, rv[3] * inv);
                if (lane == 0) out_w2_xsc[static_cast<int64_t>(sidx) * n_nb + nb] = qsc;
            }
            __syncthreads();
        }
    }
    }
}

// Small-M (M=2..32) split-K bucketed EXL3 MoE W2 (K2=7) 768 TOPS fp8_fp8 WMMA over blk-FP8 W1 output.
__global__ void __launch_bounds__(256, 2) tf_ml5_w18_exl3_moe_w2_fp8_m32_k7(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale_blk,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const float* __restrict__ top_weights, const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ n_active, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ sorted_pairs,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter, int32_t split_k) {
    constexpr int K2 = 7, TW = 4 * K2;
    const int nb = static_cast<int>(blockIdx.x), ks_id = static_cast<int>(blockIdx.z), na = n_active[0];
    const int tid = static_cast<int>(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, n_kb = N_inter >> 7;
    const int kb0 = (n_kb * ks_id) / split_k, kb1 = (n_kb * (ks_id + 1)) / split_k;
    const int64_t stride_k = static_cast<int64_t>(K_latent >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    __shared__ __align__(16) union {
        struct {
            uint8_t a[2][32][64];
            uint32_t tw[8][2 * TW];
            float sc[32];
        } main;
        float epi[16 * 128];
    } smem;
    for (int ai = static_cast<int>(blockIdx.y); ai < na; ai += static_cast<int>(gridDim.y)) {
    const int e = active_experts[ai], off = expert_offsets[e], cnt = expert_counts[e];
    const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
    if (T == nullptr || cnt <= 0) continue;
    const uint32_t* Tb = T + static_cast<int64_t>(nb * 8) * TW;
    for (int m0 = 0; m0 < cnt; m0 += 32) {
        const int rem = min(32, cnt - m0), sbase = off + m0;
        const bool two_t = (rem > 16);
        f32x8 facc0 = w18m_zf(), facc1 = w18m_zf();
        auto load_x = [&](int ks, int buf) {
            if (tid < 128) {
                const int r = tid >> 2, kl = tid & 3, kt = ks * 4 + kl;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < rem)
                    v = *reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(sbase + r) * N_inter + kt * 16);
                *reinterpret_cast<uint4*>(smem.main.a[buf][r] + kl * 16) = v;
            }
        };
        if (kb0 < kb1) load_x(kb0 * 2, 0);
        __syncthreads();
        for (int kb = kb0; kb < kb1; ++kb) {
            if (tid < 32) {
                smem.main.sc[tid] = (tid < rem)
                    ? (kMul24Scale * x_scale_blk[static_cast<int64_t>(sbase + tid) * n_kb + kb]) : 0.0f;
            }
            f32x8 bacc0 = w18m_zf(), bacc1 = w18m_zf();
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ks = kb * 2 + sub, buf = ks & 1, kt0 = ks * 4;
                if (ks + 1 < kb1 * 2) load_x(ks + 1, buf ^ 1);
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int ktp = kt0 + pair * 2;
                    if (lane < 2 * K2) {
                        const int st = (lane >= K2) ? 1 : 0, kt = ktp + st, u = lane - st * K2;
                        const uint32_t* tp = Tb + static_cast<int64_t>(kt) * stride_k + static_cast<int64_t>(wave) * TW;
                        *reinterpret_cast<uint4*>(&smem.main.tw[wave][lane * 4]) = w18m_nt_u4(tp + u * 4);
                    }
                    lds_fence();
                    const i32x2 b0 = w18m_mul24_tile_b_fp8<K2>(smem.main.tw[wave], win);
                    const i32x2 b1 = w18m_mul24_tile_b_fp8<K2>(smem.main.tw[wave] + TW, win);
                    const int coff = pair * 32;
                    const uint2 a00 = *reinterpret_cast<const uint2*>(smem.main.a[buf][mr] + coff + 8 * h);
                    const uint2 a01 = *reinterpret_cast<const uint2*>(smem.main.a[buf][mr] + coff + 16 + 8 * h);
                    bacc0 = w18m_wmma_fp8(i32x2{static_cast<int>(a01.x), static_cast<int>(a01.y)}, b1,
                            w18m_wmma_fp8(i32x2{static_cast<int>(a00.x), static_cast<int>(a00.y)}, b0, bacc0));
                    if (two_t) {
                        const uint2 a10 = *reinterpret_cast<const uint2*>(smem.main.a[buf][16 + mr] + coff + 8 * h);
                        const uint2 a11 = *reinterpret_cast<const uint2*>(smem.main.a[buf][16 + mr] + coff + 16 + 8 * h);
                        bacc1 = w18m_wmma_fp8(i32x2{static_cast<int>(a11.x), static_cast<int>(a11.y)}, b1,
                                w18m_wmma_fp8(i32x2{static_cast<int>(a10.x), static_cast<int>(a10.y)}, b0, bacc1));
                    }
                    __builtin_amdgcn_wave_barrier();
                }
                __syncthreads();
            }
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                facc0[rr] = fmaf(smem.main.sc[8 * h + rr], bacc0[rr], facc0[rr]);
                if (two_t) facc1[rr] = fmaf(smem.main.sc[16 + 8 * h + rr], bacc1[rr], facc1[rr]);
            }
        }
        const int el = w18m_opaque_i32(lane), eh = el >> 4, emr = el & 15, col = wave * 16 + emr;
        const int nmt = two_t ? 2 : 1;
        for (int mt = 0; mt < nmt; ++mt) {
            const f32x8& ac = (mt == 0) ? facc0 : facc1;
#pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int ml = mt * 16 + 8 * eh + rr;
                smem.epi[(8 * eh + rr) * 128 + col] = (ml < rem) ? ac[rr] : 0.0f;
            }
            __syncthreads();
            for (int rr = wave; rr < 16; rr += 8) {
                const int ml = mt * 16 + rr;
                if (ml >= rem) continue;
                const int sidx = sbase + ml, colb = nb * 128 + 4 * el;
                const float4 er = *reinterpret_cast<const float4*>(&smem.epi[rr * 128 + 4 * el]);
                float v[4] = {er.x, er.y, er.z, er.w};
                fwht128(v, lane);
                const int pair = sorted_pairs[sidx];
                const float wt = top_weights[pair];
                const int64_t p_off = (static_cast<int64_t>(pair) * split_k + ks_id) * K_latent + colb;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sv = (w2_svh != nullptr)
                        ? __half2float(w2_svh[static_cast<int64_t>(e) * K_latent + colb + j]) : 1.0f;
                    partial_f32[p_off + j] = wt * v[j] * kHadScale * sv;
                }
            }
            __syncthreads();
        }
    }
    }
}

}  // extern "C"
