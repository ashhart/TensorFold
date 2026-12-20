// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 22E EXL3 MoE & 16-head BK64 FP8 WMMA MQA/DSA prefill.
#include "exl3_mul24_common.hpp"

namespace {
using ml5_mul24::kMul24Bias; using ml5_mul24::kMul24Scale;
typedef uint32_t w15_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 w15_nt_u4(const void* p) {
    const w15_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w15_u32x4*>(p)); return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ f32x8 w15_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w15_zi() { return i32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ f32x8 w15_wmma_fp8(i32x2 a, i32x2 b, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c); }
template <int OP> __device__ __forceinline__ float w22_dpp_f(float x) { return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(x), OP, 0xf, 0xf, true)); }
__device__ __forceinline__ float w15_wave_max(float v) {
    v = fmaxf(v, w22_dpp_f<0xb1>(v)); v = fmaxf(v, w22_dpp_f<0x4e>(v)); v = fmaxf(v, w22_dpp_f<0x164>(v)); v = fmaxf(v, w22_dpp_f<0x168>(v));
    const int iv = __float_as_int(v); return fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0u, 0u, false, false)));
}
__device__ __forceinline__ float w22_wave_sum(float v) {
    v += w22_dpp_f<0xb1>(v); v += w22_dpp_f<0x4e>(v); v += w22_dpp_f<0x164>(v); v += w22_dpp_f<0x168>(v);
    const int iv = __float_as_int(v); return v + __int_as_float(__builtin_amdgcn_permlanex16(iv, iv, 0u, 0u, false, false));
}
__device__ __forceinline__ void w22_lds_barrier() { asm volatile("s_wait_dscnt 0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory"); }
__device__ __forceinline__ i32x2 w22_u2i(uint2 v) { return i32x2{static_cast<int>(v.x), static_cast<int>(v.y)}; }
__device__ __forceinline__ uint32_t w15_pack_fp8_4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f); b = fminf(fmaxf(b, -448.0f), 448.0f); c = fminf(fmaxf(c, -448.0f), 448.0f); d = fminf(fmaxf(d, -448.0f), 448.0f);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false), true);
}
__device__ __forceinline__ int w15_opaque_i32(int x) { asm volatile("" : "+v"(x)); return x; }
__device__ __forceinline__ int w15_mqa_kp(const int32_t* tk_row, int idx, int limit, bool use_tk, int seq_len) {
    if (idx >= limit) return -1; const int kk = use_tk ? tk_row[idx] : idx; return (kk >= 0 && kk < seq_len) ? kk : -1;
}
union __align__(16) W15MqaFp8Buf { uint8_t K[64 * 256]; uint8_t VT[256 * 64]; };
}  // namespace
extern "C" {
__global__ void __launch_bounds__(256, 2) tf_ml5_w15_exl3_moe_w1_i8_fused_k6(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const __half* __restrict__ w2_suh, const int32_t* __restrict__ tile_desc_128,
    const int32_t* __restrict__ n_active, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, int8_t* __restrict__ out_w2_xq,
    float* __restrict__ out_w2_xsc, float* __restrict__ out_w2_xsum,
    int32_t N_inter, int32_t K_latent, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 4 * K2, BM = 128;
    const int nb = blockIdx.x, n_nb = N_inter >> 7, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int ntiles = n_active[3];
    const int h = lane >> 4, mr = lane & 15, sw = ((mr & 3) ^ (mr >> 2)) & 3;
    __shared__ __align__(16) union {
        struct { uint32_t tw[2][8][2 * TW]; int8_t a[2][BM * 32]; } main;
        float epi[16 * 128];
    } smem;
    const int nkt = K_latent >> 4, nks = (nkt + 1) >> 1;
    const long long stride_k = static_cast<long long>(N_inter >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ti = static_cast<int>(blockIdx.y); ti < ntiles; ti += static_cast<int>(gridDim.y)) {
        const uint32_t desc = static_cast<uint32_t>(tile_desc_128[ti]);
        const int e = static_cast<int>(desc >> 16), m0 = static_cast<int>(desc & 0xffffu) << 7;
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const int rem = min(BM, cnt - m0), nm = (rem + 15) >> 4, sbase = off + m0;
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        i32x8 acc[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = w15_zi();
        auto load_x_reg = [&](int ks) -> uint4 {
            const int row = tid >> 1, c = tid & 1, kt = ks * 2 + c;
            return (row < rem && kt < nkt)
                ? *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(sbase + row) * K_latent + ks * 32 + c * 16)
                : make_uint4(0u, 0u, 0u, 0u);
        };
        auto store_x_lds = [&](int buf, uint4 v) {
            const int row = tid >> 1, c = tid & 1;
            const int sr = ((row & 3) ^ ((row >> 2) & 3)) & 3;
            int8_t* dst = smem.main.a[buf] + row * 32;
            *reinterpret_cast<uint2*>(dst + ((2 * c) ^ sr) * 8) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(dst + ((2 * c + 1) ^ sr) * 8) = make_uint2(v.z, v.w);
        };
        auto load_tw_reg = [&](int ks) -> uint4 {
            if (lane >= 2 * K2) return make_uint4(0u, 0u, 0u, 0u);
            const int tile = (lane >= K2) ? 1 : 0, kt = ks * 2 + tile, u = lane - tile * K2;
            const uint32_t* tp = Tb + static_cast<long long>(kt) * stride_k + static_cast<long long>(wave) * TW;
            return (kt < nkt) ? w15_nt_u4(tp + u * 4) : make_uint4(0u, 0u, 0u, 0u);
        };
        if (nks > 0) {
            store_x_lds(0, load_x_reg(0));
            const uint4 tw0 = load_tw_reg(0);
            if (lane < 2 * K2) *reinterpret_cast<uint4*>(&smem.main.tw[0][wave][lane * 4]) = tw0;
        }
        __syncthreads();
        for (int ks = 0; ks < nks; ++ks) {
            const int buf = ks & 1;
            uint4 x_n = make_uint4(0u, 0u, 0u, 0u), tw_n = x_n;
            if (ks + 1 < nks) {
                x_n = load_x_reg(ks + 1);
                tw_n = load_tw_reg(ks + 1);
            }
            const i32x2 b0 = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[buf][wave], win);
            const i32x2 b1 = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[buf][wave] + TW, win);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m < nm) {
                    const int8_t* xr = smem.main.a[buf] + (m * 16 + mr) * 32;
                    const uint2 r0 = *reinterpret_cast<const uint2*>(xr + (h ^ sw) * 8);
                    const uint2 r1 = *reinterpret_cast<const uint2*>(xr + ((2 + h) ^ sw) * 8);
                    acc[m] = wmma_i8(i32x2{static_cast<int>(r1.x), static_cast<int>(r1.y)}, b1,
                                     wmma_i8(i32x2{static_cast<int>(r0.x), static_cast<int>(r0.y)}, b0, acc[m]));
                }
            }
            if (ks + 1 < nks) {
                store_x_lds(buf ^ 1, x_n);
                if (lane < 2 * K2) *reinterpret_cast<uint4*>(&smem.main.tw[buf ^ 1][wave][lane * 4]) = tw_n;
                __syncthreads();
            }
        }
        __syncthreads();
        const int el = w15_opaque_i32(lane), eh = el >> 4, emr = el & 15;
        const int col = wave * 16 + emr, colb = nb * 128 + 4 * el;
        const long long ecol = static_cast<long long>(e) * N_inter + colb;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < nm) {
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * eh + rr;
                    float val = 0.0f;
                    if (ml < rem) {
                        const int sidx = sbase + ml;
                        val = fmaf(kMul24Scale * x_scale[sidx], static_cast<float>(acc[m][rr]), kMul24Bias * x_sum[sidx]);
                    }
                    smem.epi[(8 * eh + rr) * 128 + col] = val;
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
                        const uint16_t b16 = f32_to_bf16_rn(clamped_relu2(v[j] * kHadScale * sv, clamp_scale, inv_clamp_scale));
                        float xv = bf16_to_f32(b16);
                        if (w2_suh != nullptr) xv *= __half2float(w2_suh[ecol + j]);
                        rv[j] = xv;
                    }
                    fwht128(rv, lane);
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { rv[j] *= kHadScale; amax = fmaxf(amax, fabsf(rv[j])); }
                    amax = w15_wave_max(amax);
                    const float qsc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    const int q0 = __float2int_rn(rv[0] * inv), q1 = __float2int_rn(rv[1] * inv);
                    const int q2 = __float2int_rn(rv[2] * inv), q3 = __float2int_rn(rv[3] * inv);
                    *reinterpret_cast<uint32_t*>(out_w2_xq + static_cast<int64_t>(sidx) * N_inter + colb) =
                        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
                    const int32_t qsum = wave_reduce_sum_i32((q0 + q1) + (q2 + q3));
                    if (lane == 0) {
                        const int64_t bidx = static_cast<int64_t>(sidx) * n_nb + nb;
                        out_w2_xsc[bidx] = qsc;
                        out_w2_xsum[bidx] = qsc * static_cast<float>(qsum);
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Prefill EXL3 W2 (K2=7, BM=64) INT8 WMMA consuming per-128-block (out_w2_xq, out_w2_xsc, out_w2_xsum) directly.
__global__ void __launch_bounds__(256, 2) tf_ml5_w15_exl3_moe_w2_i8_blk_k7(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale_blk, const float* __restrict__ x_sum_blk,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ tile_desc_64, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    constexpr int K2 = 7, TW = 4 * K2, BM = 64;
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int ntiles = n_active[2], n_kb = N_inter >> 7;
    const int h = lane >> 4, mr = lane & 15, sw = ((mr & 3) ^ (mr >> 2)) & 3;
    __shared__ __align__(16) union {
        struct { uint32_t tw[2][8][2 * TW]; int8_t a[2][BM * 32]; float sc[BM]; float bs[BM]; } main;
        float epi[16 * 128];
    } smem;
    const long long stride_k = static_cast<long long>(K_latent >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ti = static_cast<int>(blockIdx.y); ti < ntiles; ti += static_cast<int>(gridDim.y)) {
        const uint32_t desc = static_cast<uint32_t>(tile_desc_64[ti]);
        const int e = static_cast<int>(desc >> 16), m0 = static_cast<int>(desc & 0xffffu) << 6;
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const int rem = min(BM, cnt - m0), nm = (rem + 15) >> 4, sbase = off + m0;
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + static_cast<long long>(nb * 8) * TW;
        f32x8 facc[4] = {w15_zf(), w15_zf(), w15_zf(), w15_zf()};
        auto load_x_reg = [&](int ks) -> uint4 {
            if (tid >= 128) return make_uint4(0u, 0u, 0u, 0u);
            const int row = tid >> 1, c = tid & 1;
            return (row < rem)
                ? *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(sbase + row) * N_inter + ks * 32 + c * 16)
                : make_uint4(0u, 0u, 0u, 0u);
        };
        auto store_x_lds = [&](int buf, uint4 v) {
            if (tid < 128) {
                const int row = tid >> 1, c = tid & 1;
                const int sr = ((row & 3) ^ ((row >> 2) & 3)) & 3;
                int8_t* dst = smem.main.a[buf] + row * 32;
                *reinterpret_cast<uint2*>(dst + ((2 * c) ^ sr) * 8) = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(dst + ((2 * c + 1) ^ sr) * 8) = make_uint2(v.z, v.w);
            }
        };
        auto load_tw_reg = [&](int ks) -> uint4 {
            if (lane >= 2 * K2) return make_uint4(0u, 0u, 0u, 0u);
            const int tile = (lane >= K2) ? 1 : 0, kt = ks * 2 + tile, u = lane - tile * K2;
            const uint32_t* tp = Tb + static_cast<long long>(kt) * stride_k + static_cast<long long>(wave) * TW;
            return w15_nt_u4(tp + u * 4);
        };
        if (n_kb > 0) {
            store_x_lds(0, load_x_reg(0));
            const uint4 tw0 = load_tw_reg(0);
            if (lane < 2 * K2) *reinterpret_cast<uint4*>(&smem.main.tw[0][wave][lane * 4]) = tw0;
        }
        __syncthreads();
#pragma unroll 1
        for (int kb = 0; kb < n_kb; ++kb) {
            if (tid < BM) {
                if (tid < rem) {
                    const int64_t bidx = static_cast<int64_t>(sbase + tid) * n_kb + kb;
                    smem.main.sc[tid] = kMul24Scale * x_scale_blk[bidx];
                    smem.main.bs[tid] = kMul24Bias * x_sum_blk[bidx];
                } else {
                    smem.main.sc[tid] = 0.0f;
                    smem.main.bs[tid] = 0.0f;
                }
            }
            i32x8 bacc[4] = {w15_zi(), w15_zi(), w15_zi(), w15_zi()};
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                const int ks = kb * 4 + sub, buf = ks & 1;
                uint4 x_n = make_uint4(0u, 0u, 0u, 0u), tw_n = x_n;
                if (ks + 1 < n_kb * 4) {
                    x_n = load_x_reg(ks + 1);
                    tw_n = load_tw_reg(ks + 1);
                }
                const i32x2 b0 = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[buf][wave], win);
                const i32x2 b1 = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[buf][wave] + TW, win);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < nm) {
                        const int8_t* xr = smem.main.a[buf] + (m * 16 + mr) * 32;
                        const uint2 r0 = *reinterpret_cast<const uint2*>(xr + (h ^ sw) * 8);
                        const uint2 r1 = *reinterpret_cast<const uint2*>(xr + ((2 + h) ^ sw) * 8);
                        bacc[m] = wmma_i8(i32x2{static_cast<int>(r1.x), static_cast<int>(r1.y)}, b1,
                                          wmma_i8(i32x2{static_cast<int>(r0.x), static_cast<int>(r0.y)}, b0, bacc[m]));
                    }
                }
                if (ks + 1 < n_kb * 4) {
                    store_x_lds(buf ^ 1, x_n);
                    if (lane < 2 * K2) *reinterpret_cast<uint4*>(&smem.main.tw[buf ^ 1][wave][lane * 4]) = tw_n;
                }
                __syncthreads();
            }
#pragma unroll 1
            for (int m = 0; m < 4; ++m) {
                if (m < nm) {
#pragma unroll
                    for (int rr = 0; rr < 8; ++rr) {
                        const int ml = m * 16 + 8 * h + rr;
                        facc[m][rr] = fmaf(smem.main.sc[ml], static_cast<float>(bacc[m][rr]), facc[m][rr] + smem.main.bs[ml]);
                    }
                }
            }
            __syncthreads();
        }
        const int el = w15_opaque_i32(lane), eh = el >> 4, emr = el & 15;
        const int col = wave * 16 + emr;
#pragma unroll 1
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
                        const float sv = (w2_svh != nullptr) ? __half2float(w2_svh[static_cast<long long>(e) * K_latent + colb + j]) : 1.0f;
                        partial_f32[static_cast<long long>(pair) * K_latent + colb + j] = wt * v[j] * kHadScale * sv;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Wave 22E 16-head BK=64 overlapped FP8 WMMA Sparse MQA Prefill (0 global_inv, 0 bperm, 0-conflict v_perm VT).
__global__ void __launch_bounds__(256, 2) tf_ml5_w15_sparse_mqa_prefill_fp8_wmma(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    const int r = blockIdx.x, h0 = blockIdx.y * 16;
    if (r >= rows || h0 >= n_heads || head_dim != 256) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, h = lane >> 4, arow = lane & 15, nh_blk = min(16, n_heads - h0);
    __shared__ __align__(16) uint8_t sh_Q[16 * 256], sh_P[16 * 64];
    __shared__ __align__(16) W15MqaFp8Buf sh_kv;
    __shared__ __align__(16) float sh_red[2][16 * 64];
    __shared__ int32_t sh_kp[2][64];
    __shared__ float sh_ks[2][64], sh_vs[2][64], sh_qsc[16], sh_psc[16], sh_m[16], sh_l[16], sh_alpha[16];
    if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; sh_qsc[tid] = 0.0f; sh_psc[tid] = 0.0f; }
    const int32_t seq_len = start_pos + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + static_cast<int64_t>(r) * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len; const float sl = scale * 1.4426950408889634f;
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        const int hd = wave * 2 + hi;
        if (hd < nh_blk) {
            const uint16_t* qh = q + (static_cast<int64_t>(r) * n_heads + h0 + hd) * 256 + lane * 8;
            float qv[8]; load_bf16_4(qh, reinterpret_cast<float (&)[4]>(qv[0])); load_bf16_4(qh + 4, reinterpret_cast<float (&)[4]>(qv[4]));
            const float amax = w15_wave_max(fmaxf(fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))), fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7])))));
            const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            if (lane == 0) sh_qsc[hd] = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
            *reinterpret_cast<uint2*>(sh_Q + hd * 256 + (lane ^ hd) * 8) = make_uint2(w15_pack_fp8_4(qv[0] * inv, qv[1] * inv, qv[2] * inv, qv[3] * inv), w15_pack_fp8_4(qv[4] * inv, qv[5] * inv, qv[6] * inv, qv[7] * inv));
        } else { *reinterpret_cast<uint2*>(sh_Q + hd * 256 + (lane ^ hd) * 8) = make_uint2(0u, 0u); }
    }
    const int c16 = tid & 15, r16 = tid >> 4, d_half = wave >> 2, kt_blk = wave & 3;
    const uint32_t c16_b = static_cast<uint32_t>(c16 * 16), v_odd = static_cast<uint32_t>(c16 & 1);
    const uint32_t st_k0 = static_cast<uint32_t>(r16 * 256 + ((c16 * 2) ^ r16) * 8), st_k1 = st_k0 ^ 8u;
    const uint32_t v_off_q0 = static_cast<uint32_t>((((r16 >> 1) ^ (c16 >> 1)) & 7) * 8 + (r16 & 1) * 4);
    const uint32_t q_rb = static_cast<uint32_t>(arow * 256), k_rb = static_cast<uint32_t>((kt_blk * 16 + arow) * 256);
    const uint32_t pv_p_rb = static_cast<uint32_t>(arow * 64), pv_p_sw = static_cast<uint32_t>((arow >> 1) & 7);
    const uint32_t pv_v_rb = static_cast<uint32_t>((wave * 32 + arow) * 64), pv_v_sw = static_cast<uint32_t>(((arow >> 1) ^ wave) & 7);
    auto ld_k4 = [&](int buf, uint4 (&kv)[4], uint32_t& ok_m) {
        ok_m = 0u;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int kp = sh_kp[buf][it * 16 + r16]; if (kp >= 0) ok_m |= (1u << it);
            kv[it] = *reinterpret_cast<const uint4*>(k_cache + (static_cast<uint32_t>((kp >= 0) ? kp : 0) * 256u + c16_b));
        }
    };
    auto st_k4 = [&](uint4 (&kv)[4], uint32_t ok_m) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const uint32_t m = ((ok_m >> it) & 1u) ? 0xffffffffu : 0u; uint8_t* dst = sh_kv.K + it * 4096;
            *reinterpret_cast<uint2*>(dst + st_k0) = make_uint2(kv[it].x & m, kv[it].y & m);
            *reinterpret_cast<uint2*>(dst + st_k1) = make_uint2(kv[it].z & m, kv[it].w & m);
        }
    };
    if (wave < 2) {
        const int kp = w15_mqa_kp(tk_row, tid, limit, use_tk, seq_len);
        sh_kp[0][tid] = kp; sh_ks[0][tid] = (kp >= 0) ? k_scale[kp] : 0.0f; sh_vs[0][tid] = (kp >= 0) ? v_scale[kp] : 0.0f;
    }
    w22_lds_barrier();
    if (limit > 0) { uint4 k0[4]; uint32_t ok0 = 0u; ld_k4(0, k0, ok0); st_k4(k0, ok0); }
    w22_lds_barrier();
    f32x8 acc[2] = {w15_zf(), w15_zf()};
#pragma unroll 1
    for (int p0 = 0; p0 < limit; p0 += 64) {
        const int cur = (p0 >> 6) & 1, nxt = cur ^ 1; const bool has_nxt = (p0 + 64 < limit);
        uint4 vv[4]; uint32_t vok = 0u;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int kp = sh_kp[cur][r16 * 4 + it]; if (kp >= 0) vok |= (1u << it);
            vv[it] = *reinterpret_cast<const uint4*>(v_cache + (static_cast<uint32_t>((kp >= 0) ? kp : 0) * 256u + c16_b));
        }
        f32x8 s = w15_zf();
        auto ld_qk = [&](int k, i32x2& a, i32x2& b) {
            const uint32_t co = static_cast<uint32_t>(((d_half * 16 + k * 2 + h) ^ arow) * 8);
            a = w22_u2i(*reinterpret_cast<const uint2*>(sh_Q + q_rb + co)); b = w22_u2i(*reinterpret_cast<const uint2*>(sh_kv.K + k_rb + co));
        };
        i32x2 qc, kc, qn, kn; ld_qk(0, qc, kc);
#pragma unroll
        for (int k = 0; k < 8; ++k) { if (k + 1 < 8) ld_qk(k + 1, qn, kn); s = w15_wmma_fp8(qc, kc, s); if (k + 1 < 8) { qc = qn; kc = kn; } }
        const int col = kt_blk * 16 + arow, col_sw = col ^ (h << 4);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_red[d_half][(8 * h + e) * 64 + col_sw] = s[e];
        w22_lds_barrier();
        int kp_n = -1; if (has_nxt && wave < 2) kp_n = w15_mqa_kp(tk_row, p0 + 64 + tid, limit, use_tk, seq_len);
        const int kp0 = sh_kp[cur][lane], kp1 = sh_kp[cur][lane + 32], lc8 = lane >> 3, lsub = lane & 7;
        const float ks0 = sh_ks[cur][lane], ks1 = sh_ks[cur][lane + 32], vs0 = sh_vs[cur][lane], vs1 = sh_vs[cur][lane + 32];
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            const int hd = wave * 2 + hi, sw_p = (hd >> 1) & 7, r_sw = (hd & 8) << 1;
            if (hd < nh_blk) {
                const int j0s = lane ^ r_sw, j1s = (lane + 32) ^ r_sw; const float qsl = sh_qsc[hd] * sl;
                const float sv0 = (kp0 >= 0) ? ((sh_red[0][hd * 64 + j0s] + sh_red[1][hd * 64 + j0s]) * qsl * ks0) : -1e30f;
                const float sv1 = (kp1 >= 0) ? ((sh_red[0][hd * 64 + j1s] + sh_red[1][hd * 64 + j1s]) * qsl * ks1) : -1e30f;
                const float m_old = sh_m[hd], m_new = fmaxf(m_old, w15_wave_max(fmaxf(sv0, sv1))), alpha = exp2f(m_old - m_new);
                const float p_0 = (kp0 >= 0) ? exp2f(sv0 - m_new) : 0.0f, p_1 = (kp1 >= 0) ? exp2f(sv1 - m_new) : 0.0f;
                const float ps = w22_wave_sum(p_0 + p_1), pv0 = p_0 * vs0, pv1 = p_1 * vs1;
                const float pmax = w15_wave_max(fmaxf(fabsf(pv0), fabsf(pv1))), pinv = (pmax > 0.0f) ? (448.0f / pmax) : 0.0f;
                if (lane == 0) { sh_m[hd] = m_new; sh_alpha[hd] = alpha; sh_l[hd] = sh_l[hd] * alpha + ps; sh_psc[hd] = (pmax > 0.0f) ? (pmax * (1.0f / 448.0f)) : 0.0f; }
                const uint32_t pk2 = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(pv0 * pinv, -448.0f), 448.0f), fminf(fmaxf(pv1 * pinv, -448.0f), 448.0f), 0u, false);
                sh_P[hd * 64 + (lc8 ^ sw_p) * 8 + lsub] = static_cast<uint8_t>(pk2 & 0xffu);
                sh_P[hd * 64 + ((lc8 + 4) ^ sw_p) * 8 + lsub] = static_cast<uint8_t>((pk2 >> 8) & 0xffu);
            } else { sh_P[hd * 64 + (lc8 ^ sw_p) * 8 + lsub] = 0; sh_P[hd * 64 + ((lc8 + 4) ^ sw_p) * 8 + lsub] = 0; }
        }
        uint32_t vw[4][4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const uint32_t m = ((vok >> it) & 1u) ? 0xffffffffu : 0u;
            vw[it][0] = vv[it].x & m; vw[it][1] = vv[it].y & m; vw[it][2] = vv[it].z & m; vw[it][3] = vv[it].w & m;
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t a = vw[0][q], b = vw[1][q], c = vw[2][q], d = vw[3][q];
            const uint32_t t0 = __builtin_amdgcn_perm(b, a, 0x05010400u), t1 = __builtin_amdgcn_perm(d, c, 0x05010400u);
            const uint32_t t2 = __builtin_amdgcn_perm(b, a, 0x07030602u), t3 = __builtin_amdgcn_perm(d, c, 0x07030602u);
            const uint32_t r0 = __builtin_amdgcn_perm(t1, t0, 0x05040100u), r1 = __builtin_amdgcn_perm(t1, t0, 0x07060302u);
            const uint32_t r2 = __builtin_amdgcn_perm(t3, t2, 0x05040100u), r3 = __builtin_amdgcn_perm(t3, t2, 0x07060302u);
            const uint32_t off01 = v_off_q0 ^ static_cast<uint32_t>(q * 16), off23 = off01 ^ 8u;
            const int db = c16 * 16 + q * 4;
            uint8_t* p_0 = sh_kv.VT + (db + static_cast<int>(v_odd)) * 64, *p_1 = sh_kv.VT + (db + static_cast<int>(v_odd ^ 1u)) * 64;
            *reinterpret_cast<uint32_t*>(p_0 + off01) = v_odd ? r1 : r0; *reinterpret_cast<uint32_t*>(p_1 + off01) = v_odd ? r0 : r1;
            *reinterpret_cast<uint32_t*>(p_0 + 128 + off23) = v_odd ? r3 : r2; *reinterpret_cast<uint32_t*>(p_1 + 128 + off23) = v_odd ? r2 : r3;
        }
        if (has_nxt && wave < 2) sh_kp[nxt][tid] = kp_n;
        w22_lds_barrier();
        uint4 kn_v[4]; uint32_t kok = 0u; float ks_n = 0.0f, vs_n = 0.0f;
        if (has_nxt) { ld_k4(nxt, kn_v, kok); if (wave < 2 && kp_n >= 0) { ks_n = k_scale[kp_n]; vs_n = v_scale[kp_n]; } }
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float al = sh_alpha[8 * h + e]; acc[0][e] *= al; acc[1][e] *= al; }
        f32x8 pv0 = w15_zf(), pv1 = w15_zf();
        auto ld_pv = [&](int ks, i32x2& pa, i32x2& vb0, i32x2& vb1) {
            const uint32_t c8 = static_cast<uint32_t>(ks * 2 + h);
            pa = w22_u2i(*reinterpret_cast<const uint2*>(sh_P + pv_p_rb + (c8 ^ pv_p_sw) * 8));
            const uint8_t* vp = sh_kv.VT + pv_v_rb + (c8 ^ pv_v_sw) * 8;
            vb0 = w22_u2i(*reinterpret_cast<const uint2*>(vp)); vb1 = w22_u2i(*reinterpret_cast<const uint2*>(vp + 1024));
        };
        i32x2 pc, vc0, vc1, pn, vn0, vn1; ld_pv(0, pc, vc0, vc1);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks + 1 < 4) ld_pv(ks + 1, pn, vn0, vn1);
            pv0 = w15_wmma_fp8(pc, vc0, pv0); pv1 = w15_wmma_fp8(pc, vc1, pv1);
            if (ks + 1 < 4) { pc = pn; vc0 = vn0; vc1 = vn1; }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float ps = sh_psc[8 * h + e]; acc[0][e] = fmaf(pv0[e], ps, acc[0][e]); acc[1][e] = fmaf(pv1[e], ps, acc[1][e]); }
        if (has_nxt) { w22_lds_barrier(); st_k4(kn_v, kok); if (wave < 2) { sh_ks[nxt][tid] = ks_n; sh_vs[nxt][tid] = vs_n; } w22_lds_barrier(); }
    }
    const int el = w15_opaque_i32(lane), ew = w15_opaque_i32(wave), eh = el >> 4, edv = el & 15;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int dv = ew * 32 + nt * 16 + edv;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int hd = 8 * eh + e;
            if (hd < nh_blk) { const float lv = sh_l[hd]; out[(static_cast<int64_t>(r) * n_heads + h0 + hd) * 256 + dv] = f32_to_bf16_rn(lv > 0.0f ? acc[nt][e] / lv : 0.0f); }
        }
    }
}
// Wave 22E 768-TOPS FP8 WMMA DSA Lightning Indexer Scorer (0 global_inv, 0 bperm, ds_load_2addr pipelined).
__global__ void __launch_bounds__(256, 2) tf_ml5_w15_dsa_indexer_scores_fp8_wmma(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights, const uint8_t* __restrict__ k_idx_cache,
    const float* __restrict__ k_idx_scale, uint16_t* __restrict__ scores_bf16, int32_t start_pos, int32_t rows,
    int32_t score_stride, int32_t n_heads, int32_t idx_dim) {
    const int p0 = blockIdx.x * 64, r0 = blockIdx.y * 64;
    if (r0 >= rows || p0 > start_pos + min(r0 + 63, rows - 1) || idx_dim != 128) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, h = lane >> 4, mr = lane & 15;
    const int rg = wave >> 1, kg = wave & 1, max_k = start_pos + rows;
    const bool full_r = (r0 + 64 <= rows);
    __shared__ __align__(16) uint8_t sh_k[64 * 128], sh_q[64 * 128];
    __shared__ float sh_ks[64], sh_wt[64], sh_qsc[64];
    const float scale = rsqrtf(128.0f) / static_cast<float>(n_heads);
    if (tid < 64) { const int key = p0 + tid; sh_ks[tid] = (key < max_k) ? k_idx_scale[key] : 0.0f; }
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, kl = idx >> 3, c16 = idx & 7, key = p0 + kl, sr = kl & 15;
        const uint4 kv = (key < max_k) ? *reinterpret_cast<const uint4*>(k_idx_cache + static_cast<int64_t>(key) * 128 + c16 * 16) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint2*>(sh_k + kl * 128 + ((2 * c16) ^ sr) * 8) = make_uint2(kv.x, kv.y);
        *reinterpret_cast<uint2*>(sh_k + kl * 128 + ((2 * c16 + 1) ^ sr) * 8) = make_uint2(kv.z, kv.w);
    }
    w22_lds_barrier();
    const int kcol0 = kg * 32 + mr, kcol1 = kcol0 + 16;
    const float ksc0 = sh_ks[kcol0], ksc1 = sh_ks[kcol1];
    const uint32_t q_rb = static_cast<uint32_t>((rg * 16 + mr) * 128), k_rb = static_cast<uint32_t>((kg * 32 + mr) * 128);
    f32x8 tot0 = w15_zf(), tot1 = w15_zf();
    for (int hd = 0; hd < n_heads; ++hd) {
        for (int rl = wave; rl < 64; rl += 8) {
            const int r = r0 + rl; float qv[4] = {0, 0, 0, 0};
            if (full_r || r < rows) load_bf16_4(q_idx + (static_cast<int64_t>(r) * n_heads + hd) * 128 + lane * 4, qv);
            const float amax = w15_wave_max(fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))));
            const float inv = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
            if (lane == 0) { sh_qsc[rl] = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f; sh_wt[rl] = (full_r || r < rows) ? weights[static_cast<int64_t>(r) * n_heads + hd] : 0.0f; }
            *reinterpret_cast<uint32_t*>(sh_q + rl * 128 + ((lane >> 1) ^ (rl & 15)) * 8 + (lane & 1) * 4) = w15_pack_fp8_4(qv[0] * inv, qv[1] * inv, qv[2] * inv, qv[3] * inv);
        }
        w22_lds_barrier();
        f32x8 d0 = w15_zf(), d1 = w15_zf();
        auto ld_qk = [&](int k, i32x2& a, i32x2& b0, i32x2& b1) {
            const uint32_t co = static_cast<uint32_t>(((k * 2 + h) ^ mr) * 8);
            a = w22_u2i(*reinterpret_cast<const uint2*>(sh_q + q_rb + co));
            const uint8_t* pk = sh_k + k_rb + co; b0 = w22_u2i(*reinterpret_cast<const uint2*>(pk)); b1 = w22_u2i(*reinterpret_cast<const uint2*>(pk + 2048));
        };
        i32x2 ac, b0c, b1c, an, b0n, b1n; ld_qk(0, ac, b0c, b1c);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k + 1 < 8) ld_qk(k + 1, an, b0n, b1n);
            d0 = w15_wmma_fp8(ac, b0c, d0); d1 = w15_wmma_fp8(ac, b1c, d1);
            if (k + 1 < 8) { ac = an; b0c = b0n; b1c = b1n; }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rl = rg * 16 + h * 8 + e; const float wsc = sh_wt[rl] * scale, qsc = sh_qsc[rl];
            tot0[e] = fmaf(wsc, fmaxf(0.0f, d0[e] * qsc * ksc0), tot0[e]); tot1[e] = fmaf(wsc, fmaxf(0.0f, d1[e] * qsc * ksc1), tot1[e]);
        }
        w22_lds_barrier();
    }
    const int k0 = p0 + kcol0, k1 = p0 + kcol1;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = r0 + rg * 16 + h * 8 + e; if (r >= rows) continue;
        if (k0 <= start_pos + r) scores_bf16[static_cast<int64_t>(r) * score_stride + k0] = f32_to_bf16_rn(isnan(tot0[e]) ? -1e30f : tot0[e]);
        if (k1 <= start_pos + r) scores_bf16[static_cast<int64_t>(r) * score_stride + k1] = f32_to_bf16_rn(isnan(tot1[e]) ? -1e30f : tot1[e]);
    }
}

}  // extern "C"
