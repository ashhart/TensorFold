// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 10 prefill hardware-roof HIP kernels.
#include "exl3_mul24_common.hpp"
namespace {
using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;
typedef __bf16 w10_bf8 __attribute__((ext_vector_type(8)));
typedef uint32_t w10_u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t w10_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint2 w10_nt_u2(const void* p) {
    const w10_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const w10_u32x2*>(p));
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ uint4 w10_nt_u4(const void* p) {
    const w10_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w10_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ w10_bf8 w10_ld_bf8(const uint16_t* p) { return __builtin_bit_cast(w10_bf8, *reinterpret_cast<const uint4*>(p)); }
__device__ __forceinline__ f32x8 w10_z() { return f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ f32x8 w10_wmma(const uint16_t* A, int astride, const uint16_t* BT, int bstride, int arow0,
                                          int brow0, int K, int lane, f32x8 acc) {
    const int koff = 8 * (lane >> 4), ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
#pragma unroll 1
    for (int k = 0; k < K; k += 16)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(w10_ld_bf8(A + ma * astride + k + koff),
                                                                w10_ld_bf8(BT + nb * bstride + k + koff), acc);
    return acc;
}
__device__ __forceinline__ void w10_deq16_row(uint4 raw, const uint16_t* lut, uint16_t* dst) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x = w[q];
        const uint32_t lo = (uint32_t)lut[x & 0xffu] | ((uint32_t)lut[(x >> 8) & 0xffu] << 16);
        const uint32_t hi = (uint32_t)lut[(x >> 16) & 0xffu] | ((uint32_t)lut[x >> 24] << 16);
        reinterpret_cast<uint2*>(dst)[q] = make_uint2(lo, hi);
    }
}
__device__ __forceinline__ void w10_deq16_t(uint4 raw, const uint16_t* lut, uint16_t* vt) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x = w[q];
#pragma unroll
        for (int b = 0; b < 4; ++b) vt[(4 * q + b) * 32] = lut[(x >> (8 * b)) & 0xffu];
    }
}
__device__ __forceinline__ float w10_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
union W10ScanSh {
    struct { uint16_t st[16 * 136]; uint16_t w[48 * 136]; } p1;
    struct { uint16_t kend[128 * 56]; float ds[128 * 16]; } p2;
};
template <int K2, int TW, bool W1>
__device__ __forceinline__ void w10_moe_body(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ trellis_ptrs, const __half* __restrict__ svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    uint16_t* __restrict__ out_w1, float* __restrict__ partial_f32, int32_t N_inter, int32_t K_latent,
    float clamp_scale, float inv_clamp_scale) {
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, na = *n_active;
    const int z0 = (int)blockIdx.z * 64, nz = (int)gridDim.z;
    __shared__ int32_t sh_pairs[64];
    __shared__ __align__(16) union { struct { uint32_t tw[2][8][2 * TW]; int8_t a[2][64 * 32]; } main; float epi[16 * 128]; } smem;
    const int nkt = (W1 ? K_latent : N_inter) >> 4, nks = (nkt + 1) >> 1, xk = W1 ? K_latent : N_inter;
    const int h = lane >> 4, mr = lane & 15, sw = ((mr & 3) ^ (mr >> 2)) & 3;
    const long long stride_k = (long long)((W1 ? N_inter : K_latent) >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ai = (int)blockIdx.y; ai < na; ai += (int)gridDim.y) {
        const int e = active_experts[ai], cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(trellis_ptrs[e]);
        if (T == nullptr) {
            for (int m0 = 0; m0 < cnt; ++m0) {
                const int pair = sorted_pairs[off + m0];
                if (tid < 128) { if constexpr (W1) out_w1[(long long)pair * N_inter + nb * 128 + tid] = 0; else partial_f32[(long long)pair * K_latent + nb * 128 + tid] = 0.0f; }
            }
            continue;
        }
        const uint32_t* Tb = T + (long long)(nb * 8) * TW;
        for (int m0 = z0; m0 < cnt; m0 += nz * 64) {
            const int rem = min(64, cnt - m0), nm = (rem + 15) >> 4;
            if (tid < 64) sh_pairs[tid] = (tid < rem) ? sorted_pairs[off + m0 + tid] : -1;
            __syncthreads();
            i32x8 acc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[m][i] = 0;
            auto load_x = [&](int ks, int buf) {
                const int row = tid >> 2, c = tid & 3, kt = ks * 2 + (c >> 1), pair = sh_pairs[row];
                uint2 v = make_uint2(0u, 0u);
                if (pair >= 0 && kt < nkt) v = *reinterpret_cast<const uint2*>(xq + (size_t)pair * xk + ks * 32 + c * 8);
                const int p = c ^ (((row & 3) ^ ((row >> 2) & 3)) & 3);
                *reinterpret_cast<uint2*>(smem.main.a[buf] + row * 32 + p * 8) = v;
            };
            if (nks > 0) load_x(0, 0);
            __syncthreads();
            for (int ks = 0; ks < nks; ++ks) {
                const int buf = ks & 1, kt0 = ks * 2;
                if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
                if (lane < 2 * K2) {
                    const int tile = (lane >= K2) ? 1 : 0, kt = kt0 + tile, u = lane - tile * K2;
                    const uint32_t* tp = Tb + (long long)kt * stride_k + (long long)wave * TW;
                    const uint4 v = (kt < nkt) ? w10_nt_u4(tp + u * 4) : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&smem.main.tw[buf][wave][lane * 4]) = v;
                }
                lds_fence();
                const i32x2 b0 = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[buf][wave], win);
                const i32x2 b1 = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[buf][wave] + TW, win);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < nm) {
                        const int8_t* xr = smem.main.a[buf] + (m * 16 + mr) * 32;
                        const uint2 r0 = *reinterpret_cast<const uint2*>(xr + (h ^ sw) * 8);
                        const uint2 r1 = *reinterpret_cast<const uint2*>(xr + ((2 + h) ^ sw) * 8);
                        acc[m] = wmma_i8(i32x2{(int)r1.x, (int)r1.y}, b1, wmma_i8(i32x2{(int)r0.x, (int)r0.y}, b0, acc[m]));
                    }
                }
                __syncthreads();
            }
            const int col = wave * 16 + mr;
            for (int m = 0; m < nm; ++m) {
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * h + rr;
                    float val = 0.0f;
                    if (ml < rem) { const int pair = sh_pairs[ml]; val = fmaf(kMul24Scale * x_scale[pair], (float)acc[m][rr], kMul24Bias * x_sum[pair]); }
                    smem.epi[(8 * h + rr) * 128 + col] = val;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += 8) {
                    const int ml = m * 16 + rr;
                    if (ml >= rem) continue;
                    const int pair = sh_pairs[ml], colb = nb * 128 + 4 * lane;
                    float v[4] = {smem.epi[rr * 128 + 4 * lane], smem.epi[rr * 128 + 4 * lane + 1], smem.epi[rr * 128 + 4 * lane + 2], smem.epi[rr * 128 + 4 * lane + 3]};
                    fwht128(v, lane);
                    if constexpr (W1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sv = (svh != nullptr) ? __half2float(svh[(long long)e * N_inter + colb + j]) : 1.0f;
                            out_w1[(long long)pair * N_inter + colb + j] = f32_to_bf16_rn(clamped_relu2(v[j] * kHadScale * sv, clamp_scale, inv_clamp_scale));
                        }
                    } else {
                        const float wt = top_weights[pair];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sv = (svh != nullptr) ? __half2float(svh[(long long)e * K_latent + colb + j]) : 1.0f;
                            partial_f32[(long long)pair * K_latent + colb + j] = wt * v[j] * kHadScale * sv;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}
}  // namespace
extern "C" {
__global__ void __launch_bounds__(128, 2) tf_ml5_w10_sparse_mqa_prefill_fp8_wmma(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    const int r = blockIdx.x, h0 = blockIdx.y * 8;
    if (r >= rows || h0 >= n_heads) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4), nh_blk = min(8, n_heads - h0);
    const int kt_blk = wave >> 1, d_half = wave & 1;
    __shared__ uint16_t sh_lut[256];
    __shared__ __align__(16) uint16_t sh_Q[16 * 256], sh_P[16 * 32], sh_KV[32 * 256];
    __shared__ float sh_scores[2 * 16 * 32], sh_ks[32], sh_vs[32], sh_m[16], sh_l[16], sh_alpha[16];
    __shared__ int32_t sh_kp[32];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid)); sh_lut[tid + 128] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)(tid + 128)));
    if (tid < 16) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; } if (tid < 64) reinterpret_cast<uint4*>(sh_P)[tid] = make_uint4(0u, 0u, 0u, 0u);
    const int32_t seq_len = start_pos + r + 1; const int32_t* tk_row = topk_indices ? (topk_indices + (int64_t)r * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len;
    const float sl = scale * 1.4426950408889634f;
    const uint16_t* qbase = q + ((int64_t)r * n_heads + h0) * head_dim;
    for (int i = tid; i < 512; i += 128) {
        const int row = i >> 5, c = i & 31;
        const uint4 v = (row < nh_blk) ? *reinterpret_cast<const uint4*>(qbase + row * head_dim + c * 8) : make_uint4(0u, 0u, 0u, 0u); *reinterpret_cast<uint4*>(sh_Q + row * 256 + c * 8) = v;
    }
    f32x8 acc[4] = {w10_z(), w10_z(), w10_z(), w10_z()};
    __syncthreads();
#pragma unroll 1
    for (int p0 = 0; p0 < limit; p0 += 32) {
        if (tid < 32) {
            int32_t kp = (p0 + tid < limit) ? (use_tk ? tk_row[p0 + tid] : (p0 + tid)) : -1; if (kp < 0 || kp >= seq_len) kp = -1;
            sh_kp[tid] = kp; sh_ks[tid] = (kp >= 0) ? k_scale[kp] : 0.0f; sh_vs[tid] = (kp >= 0) ? v_scale[kp] : 0.0f;
        }
        __syncthreads();
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128, j = idx >> 4, c16 = idx & 15, kp = sh_kp[j];
            const uint4 raw = (kp >= 0) ? *reinterpret_cast<const uint4*>(k_cache + (int64_t)kp * head_dim + c16 * 16) : make_uint4(0u, 0u, 0u, 0u); w10_deq16_row(raw, sh_lut, sh_KV + j * 256 + c16 * 16);
        }
        __syncthreads();
        {
            const f32x8 s = w10_wmma(sh_Q + d_half * 128, 256, sh_KV + kt_blk * 16 * 256 + d_half * 128, 256, 0, 0, 128, lane, w10_z());
            const int col = kt_blk * 16 + (lane & 15);
#pragma unroll
            for (int e = 0; e < 8; ++e) sh_scores[d_half * 512 + (koff + e) * 32 + col] = s[e];
        }
        __syncthreads();
        const int kp_l = sh_kp[lane];
        const float ks_l = sh_ks[lane], vs_l = sh_vs[lane];
#pragma unroll 1
        for (int hi = 0; hi < 2; ++hi) {
            const int h = wave * 2 + hi;
            if (h >= nh_blk) continue;
            const float s = (kp_l >= 0) ? (sh_scores[h * 32 + lane] + sh_scores[512 + h * 32 + lane]) * ks_l * sl : -1e30f;
            const float bmax = w10_wave_max(s), m_old = sh_m[h], m_new = fmaxf(m_old, bmax);
            const float alpha = exp2f(m_old - m_new), p = (kp_l >= 0) ? exp2f(s - m_new) : 0.0f;
            const float bsum = wave_reduce_sum(p);
            if (lane == 0) { sh_m[h] = m_new; sh_alpha[h] = alpha; sh_l[h] = sh_l[h] * alpha + bsum; }
            sh_P[h * 32 + lane] = f32_to_bf16_rn(p * vs_l);
        }
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128, j = idx >> 4, c16 = idx & 15, kp = sh_kp[j];
            const uint4 raw = (kp >= 0) ? *reinterpret_cast<const uint4*>(v_cache + (int64_t)kp * head_dim + c16 * 16) : make_uint4(0u, 0u, 0u, 0u); w10_deq16_t(raw, sh_lut, sh_KV + (c16 * 16) * 32 + j);
        }
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float al = sh_alpha[koff + e];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[nt][e] *= al;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) acc[nt] = w10_wmma(sh_P, 32, sh_KV, 32, 0, wave * 64 + nt * 16, 32, lane, acc[nt]);
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dv = wave * 64 + nt * 16 + (lane & 15);
        if (lane < 16) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (e < nh_blk) {
                    const float lv = sh_l[e];
                    out[((int64_t)r * n_heads + h0 + e) * head_dim + dv] = f32_to_bf16_rn(lv > 0.0f ? acc[nt][e] / lv : 0.0f);
                }
            }
        }
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w10_i8_wmma_gemm_k12_epi(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const int8_t* __restrict__ W_i8_packed, const __half* __restrict__ svh,
    void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int nb = blockIdx.x, mbase = blockIdx.y * 128, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, nwaves = blockDim.x >> 5, sw = lane & 7;
    __shared__ __align__(16) union { int8_t x[2][128][64]; float epi[16 * 128]; } smem;
    const int nkt = K >> 4, nks = (nkt + 3) >> 2;
    i32x8 acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
    auto load_x = [&](int ks, int buf) {
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256, row = idx >> 2, kl = idx & 3, kt = ks * 4 + kl;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kt < nkt && mbase + row < rows)
                v = *reinterpret_cast<const uint4*>(xq + (size_t)(mbase + row) * K + kt * 16);
            const int p0 = (kl * 2) ^ (row & 7), p1 = (kl * 2 + 1) ^ (row & 7);
            *reinterpret_cast<uint2*>(smem.x[buf][row] + p0 * 8) = make_uint2(v.x, v.y); *reinterpret_cast<uint2*>(smem.x[buf][row] + p1 * 8) = make_uint2(v.z, v.w);
        }
    };
    if (nks > 0) load_x(0, 0);
    __syncthreads();
    const int64_t wbase = ((int64_t)nb * nkt * 8 + wave) * 256 + lane * 8;
    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1, kt = ks * 4;
        if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
        const uint2 q0 = (kt + 0 < nkt) ? w10_nt_u2(W_i8_packed + wbase + (int64_t)(kt + 0) * 2048) : make_uint2(0u, 0u);
        const uint2 q1 = (kt + 1 < nkt) ? w10_nt_u2(W_i8_packed + wbase + (int64_t)(kt + 1) * 2048) : make_uint2(0u, 0u);
        const uint2 q2 = (kt + 2 < nkt) ? w10_nt_u2(W_i8_packed + wbase + (int64_t)(kt + 2) * 2048) : make_uint2(0u, 0u);
        const uint2 q3 = (kt + 3 < nkt) ? w10_nt_u2(W_i8_packed + wbase + (int64_t)(kt + 3) * 2048) : make_uint2(0u, 0u);
        const i32x2 b0 = i32x2{(int)q0.x, (int)q0.y}, b1 = i32x2{(int)q1.x, (int)q1.y};
        const i32x2 b2 = i32x2{(int)q2.x, (int)q2.y}, b3 = i32x2{(int)q3.x, (int)q3.y};
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int8_t* xr = smem.x[buf][m * 16 + mr];
            const uint2 a0r = *reinterpret_cast<const uint2*>(xr + (h ^ sw) * 8);
            const uint2 a1r = *reinterpret_cast<const uint2*>(xr + ((2 + h) ^ sw) * 8);
            const uint2 a2r = *reinterpret_cast<const uint2*>(xr + ((4 + h) ^ sw) * 8);
            const uint2 a3r = *reinterpret_cast<const uint2*>(xr + ((6 + h) ^ sw) * 8);
            acc[m] = wmma_i8(i32x2{(int)a3r.x, (int)a3r.y}, b3,
                             wmma_i8(i32x2{(int)a2r.x, (int)a2r.y}, b2,
                                     wmma_i8(i32x2{(int)a1r.x, (int)a1r.y}, b1,
                                             wmma_i8(i32x2{(int)a0r.x, (int)a0r.y}, b0, acc[m]))));
        }
        __syncthreads();
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int m0 = mbase + m * 16, col = wave * 16 + (lane & 15);
        if (m0 >= rows) break;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int row = m0 + 8 * h + rr;
            float val = 0.0f;
            if (row < rows) val = fmaf(kMul24Scale * x_scale[row], (float)acc[m][rr], kMul24Bias * x_sum[row]);
            smem.epi[(8 * h + rr) * 128 + col] = val;
        }
        __syncthreads();
        for (int rr = wave; rr < 16; rr += nwaves) {
            const int row = m0 + rr; if (row >= rows) continue;
            const int colb = nb * 128 + 4 * lane;
            float v[4] = {smem.epi[rr * 128 + 4 * lane], smem.epi[rr * 128 + 4 * lane + 1], smem.epi[rr * 128 + 4 * lane + 2], smem.epi[rr * 128 + 4 * lane + 3]};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = v[j] * kHadScale * ((svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f);
            store_out4(y, y_dtype, (int64_t)row * N + colb, v);
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w10_moe_w1_i8_wmma_k6(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, uint16_t* __restrict__ out, int32_t N_inter, int32_t K_latent,
    float clamp_scale, float inv_clamp_scale) {
    w10_moe_body<6, 24, true>(xq, x_scale, x_sum, w1_trellis_ptrs, w1_svh, active_experts, n_active, expert_offsets, expert_counts, sorted_pairs, nullptr, out, nullptr, N_inter, K_latent, clamp_scale, inv_clamp_scale);
}
__global__ void __launch_bounds__(256) tf_ml5_w10_moe_w2_i8_wmma_k7(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    w10_moe_body<7, 28, false>(xq, x_scale, x_sum, w2_trellis_ptrs, w2_svh, active_experts, n_active, expert_offsets, expert_counts, sorted_pairs, top_weights, nullptr, partial_f32, N_inter, K_latent, 0.0f, 0.0f);
}
__global__ void __launch_bounds__(256, 2) tf_ml5_w10_dsa_indexer_scores_wmma_bf16out(
    const uint16_t* __restrict__ q_idx, const float* __restrict__ weights, const uint8_t* __restrict__ k_idx_cache,
    const float* __restrict__ k_idx_scale, uint16_t* __restrict__ scores_bf16, int32_t start_pos, int32_t rows, int32_t score_stride, int32_t n_heads, int32_t idx_dim) {
    const int p0 = blockIdx.x * 64, r0 = blockIdx.y * 64, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4);
    if (r0 >= rows || p0 > start_pos + min(r0 + 63, rows - 1)) return;
    const int rg = wave >> 1, kg = wave & 1, max_k = start_pos + rows;
    __shared__ uint16_t sh_lut[256];
    __shared__ __align__(16) uint16_t sh_k[64 * 136], sh_q[64 * 136];
    __shared__ float sh_ks[64], sh_wt[64];
    const float scale = rsqrtf((float)idx_dim) / (float)n_heads;
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid));
    if (tid < 64) { const int key = p0 + tid; sh_ks[tid] = (key < max_k) ? k_idx_scale[key] : 0.0f; }
    __syncthreads();
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256, kl = idx >> 3, c16 = idx & 7, key = p0 + kl;
        const uint4 raw = (key < max_k) ? w10_nt_u4(k_idx_cache + (int64_t)key * idx_dim + c16 * 16) : make_uint4(0u, 0u, 0u, 0u);
        w10_deq16_row(raw, sh_lut, sh_k + kl * 136 + c16 * 16);
    }
    const int kcol0 = kg * 32 + (lane & 15), kcol1 = kcol0 + 16; const float ksc0 = sh_ks[kcol0], ksc1 = sh_ks[kcol1];
    f32x8 tot0 = w10_z(), tot1 = w10_z();
    for (int hh = 0; hh < n_heads; ++hh) {
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256, rl = idx >> 4, c8 = idx & 15, r = r0 + rl;
            const uint4 qv = (r < rows) ? *reinterpret_cast<const uint4*>(q_idx + ((int64_t)r * n_heads + hh) * idx_dim + c8 * 8) : make_uint4(0u, 0u, 0u, 0u); *reinterpret_cast<uint4*>(sh_q + rl * 136 + c8 * 8) = qv;
        }
        if (tid < 64) { const int r = r0 + tid; sh_wt[tid] = (r < rows) ? weights[(int64_t)r * n_heads + hh] : 0.0f; }
        __syncthreads();
        const f32x8 d0 = w10_wmma(sh_q, 136, sh_k, 136, rg * 16, kg * 32, 128, lane, w10_z()); const f32x8 d1 = w10_wmma(sh_q, 136, sh_k, 136, rg * 16, kg * 32 + 16, 128, lane, w10_z());
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float wsc = sh_wt[rg * 16 + koff + e] * scale;
            tot0[e] = fmaf(wsc, fmaxf(0.0f, d0[e] * ksc0), tot0[e]);
            tot1[e] = fmaf(wsc, fmaxf(0.0f, d1[e] * ksc1), tot1[e]);
        }
        __syncthreads();
    }
    const int k0 = p0 + kcol0, k1 = p0 + kcol1;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int r = r0 + rg * 16 + koff + e;
        if (r >= rows) continue;
        if (k0 <= start_pos + r) scores_bf16[(int64_t)r * score_stride + k0] = f32_to_bf16_rn(isnan(tot0[e]) ? -1e30f : tot0[e]);
        if (k1 <= start_pos + r) scores_bf16[(int64_t)r * score_stride + k1] = f32_to_bf16_rn(isnan(tot1[e]) ? -1e30f : tot1[e]);
    }
}
__global__ void __launch_bounds__(128, 2) tf_ml5_w10_gdp_wy_prep(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ wy_q_norm,
    uint16_t* __restrict__ wy_k_norm, uint16_t* __restrict__ wy_w, uint16_t* __restrict__ wy_u,
    uint16_t* __restrict__ wy_k_end_t, float* __restrict__ wy_g_cum,
    int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, t0 = c * 16;
    if (t0 >= rows) return;
    const int bt = min(16, rows - t0), L = bt * 3;
    const int64_t ch = (int64_t)c * n_heads + hd;
    __shared__ __align__(16) uint8_t sh_pool[23040];
    __shared__ float s_G[16], s_beta[48], s_eb[48];
    uint16_t* sh_K = reinterpret_cast<uint16_t*>(sh_pool);
    float* sh_A = reinterpret_cast<float*>(sh_pool + 12288);
    float run = 0.0f;
    if (tid == 0) for (int t = 0; t < 16; ++t) {
        if (t < bt) run += g[(int64_t)(t0 + t) * n_heads + hd];
        s_G[t] = run; wy_g_cum[ch * 16 + t] = run;
    }
    __syncthreads();
    if (tid < 48) {
        const int i = tid, t = i / 3, u = i - t * 3;
        const float b = (i < L) ? sigmoid_f32(bf16_to_f32(beta_logit[(((int64_t)(t0 + t) * n_heads + hd) * n_h) + u])) : 0.0f;
        s_beta[i] = b; s_eb[i] = b * expf(s_G[t]);
    }
    for (int row = wave; row < 64; row += 4) {
        const bool is_q = (row < 16); const int idx = is_q ? row : (row - 16);
        const bool valid = is_q ? (idx < bt) : (idx < L);
        const int t = is_q ? idx : (idx / 3), u = is_q ? 0 : (idx - t * 3);
        const uint16_t* src = valid ? (is_q ? (q + ((int64_t)(t0 + t) * n_heads + hd) * qk_dim + lane * 4)
            : (k + ((((int64_t)(t0 + t) * n_heads + hd) * n_h + u) * qk_dim) + lane * 4)) : nullptr;
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (valid) {
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            x0 = bf16_to_f32(raw.x & 0xffffu); x1 = bf16_to_f32(raw.x >> 16); x2 = bf16_to_f32(raw.y & 0xffffu); x3 = bf16_to_f32(raw.y >> 16);
        }
        const float sq = wave_reduce_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));
        const float inv = valid ? rsqrtf(sq + 1e-6f) * (is_q ? kHadScale : 1.0f) : 0.0f;
        const uint2 pk = make_uint2((uint32_t)f32_to_bf16_rn(x0 * inv) | ((uint32_t)f32_to_bf16_rn(x1 * inv) << 16),
                                    (uint32_t)f32_to_bf16_rn(x2 * inv) | ((uint32_t)f32_to_bf16_rn(x3 * inv) << 16));
        if (is_q) *reinterpret_cast<uint2*>(wy_q_norm + ch * 16 * 128 + t * 128 + lane * 4) = pk;
        else { *reinterpret_cast<uint2*>(sh_K + idx * 128 + lane * 4) = pk; *reinterpret_cast<uint2*>(wy_k_norm + ch * 48 * 128 + idx * 128 + lane * 4) = pk; }
    }
    __syncthreads();
    const int koff = 8 * (lane >> 4);
    for (int ti = wave; ti < 9; ti += 4) {
        const int mi = ti / 3, mj = ti - mi * 3;
        const f32x8 kk = w10_wmma(sh_K, 128, sh_K, 128, mi * 16, mj * 16, 128, lane, w10_z());
        const int j = mj * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int i = mi * 16 + koff + e;
            sh_A[i * 48 + j] = (i < L && j < L && j < i) ? s_beta[i] * expf(s_G[i / 3] - s_G[j / 3]) * kk[e] : 0.0f;
        }
    }
    __syncthreads();
    float* X = reinterpret_cast<float*>(sh_pool);
    for (int idx = tid; idx < 2304; idx += 128) X[idx] = 0.0f;
    __syncthreads();
    if (tid < 48) {
        const int j = tid; X[j * 48 + j] = 1.0f;
        for (int i = j + 1; i < 48; ++i) {
            float acc = 0.0f;
            for (int m = j; m < i; ++m) acc += sh_A[i * 48 + m] * X[m * 48 + j];
            X[i * 48 + j] = -acc;
        }
    }
    __syncthreads();
    float tv[18];
#pragma unroll
    for (int i = 0; i < 18; ++i) tv[i] = X[tid + i * 128];
    __syncthreads();
    uint16_t* sh_Ainv = reinterpret_cast<uint16_t*>(sh_pool);
#pragma unroll
    for (int i = 0; i < 18; ++i) sh_Ainv[tid + i * 128] = f32_to_bf16_rn(tv[i]);
    uint16_t* sh_ebK_T = reinterpret_cast<uint16_t*>(sh_pool + 4608);
    const uint16_t* kn = wy_k_norm + ch * 48 * 128;
    for (int m = 0; m < 48; ++m) sh_ebK_T[tid * 48 + m] = f32_to_bf16_rn(s_eb[m] * bf16_to_f32(kn[m * 128 + tid]));
    uint16_t* sh_bV_T = reinterpret_cast<uint16_t*>(sh_pool + 16896);
    if (tid < 64) for (int m = 0; m < 48; ++m) {
        float vv = 0.0f;
        if (m < L) { const int t = m / 3, u = m - t * 3; vv = bf16_to_f32(v[(((int64_t)(t0 + t) * n_heads + hd) * n_h + u) * v_dim + tid]); }
        sh_bV_T[tid * 48 + m] = f32_to_bf16_rn(s_beta[m] * vv);
    }
    __syncthreads();
    for (int ti = wave; ti < 24; ti += 4) {
        const int mi = ti >> 3, d0 = (ti & 7) * 16, d = d0 + (lane & 15);
        const f32x8 acc = w10_wmma(sh_Ainv, 48, sh_ebK_T, 48, mi * 16, d0, 48, lane, w10_z());
#pragma unroll
        for (int e = 0; e < 8; ++e) wy_w[(ch * 48 + mi * 16 + koff + e) * 128 + d] = f32_to_bf16_rn(acc[e]);
    }
    for (int ti = wave; ti < 12; ti += 4) {
        const int mi = ti >> 2, d0 = (ti & 3) * 16, dv = d0 + (lane & 15);
        const f32x8 acc = w10_wmma(sh_Ainv, 48, sh_bV_T, 48, mi * 16, d0, 48, lane, w10_z());
#pragma unroll
        for (int e = 0; e < 8; ++e) wy_u[(ch * 48 + mi * 16 + koff + e) * v_dim + dv] = f32_to_bf16_rn(acc[e]);
    }
    __syncthreads();
    uint16_t* sh_end = reinterpret_cast<uint16_t*>(sh_pool);
    *reinterpret_cast<uint4*>(sh_end + tid * 56 + 48) = make_uint4(0u, 0u, 0u, 0u);
    const float g_end = s_G[bt - 1];
    for (int i = 0; i < 48; ++i) {
        const float kf = (i < L) ? (expf(g_end - s_G[i / 3]) * bf16_to_f32(kn[i * 128 + tid])) : 0.0f;
        sh_end[tid * 56 + i] = f32_to_bf16_rn(kf);
    }
    __syncthreads();
    uint16_t* kdst = wy_k_end_t + ch * 128 * 56;
    for (int i = tid; i < 896; i += 128) *reinterpret_cast<uint4*>(kdst + i * 8) = *reinterpret_cast<const uint4*>(sh_end + i * 8);
}
__global__ void __launch_bounds__(128, 2) tf_ml5_w10_gdp_wy_scan(
    float* __restrict__ s_mat, const uint16_t* __restrict__ wy_k_end_t, const uint16_t* __restrict__ wy_w,
    const uint16_t* __restrict__ wy_u, const float* __restrict__ wy_g_cum, uint16_t* __restrict__ wy_s_hist,
    uint16_t* __restrict__ wy_v_new, int32_t rows, int32_t n_heads) {
    const int hd = blockIdx.x, vt = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int koff = 8 * (lane >> 4), num_chunks = (rows + 15) >> 4, dv0 = vt * 16, dk = tid;
    __shared__ __align__(16) W10ScanSh sh;
    __shared__ __align__(16) uint16_t sh_VnT[16 * 56];
    float* S = s_mat + (int64_t)hd * (128 * 64);
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = S[(int64_t)dk * 64 + dv0 + j];
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * 16, bt = min(16, rows - t0), L = bt * 3;
        const int64_t ch = (int64_t)c * n_heads + hd;
        uint32_t hp[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint16_t b0 = f32_to_bf16_rn(s_reg[2 * j]), b1 = f32_to_bf16_rn(s_reg[2 * j + 1]);
            sh.p1.st[(2 * j) * 136 + dk] = b0; sh.p1.st[(2 * j + 1) * 136 + dk] = b1;
            hp[j] = (uint32_t)b0 | ((uint32_t)b1 << 16);
        }
        uint16_t* hist = wy_s_hist + (ch * 128 + dk) * 64 + dv0;
        *reinterpret_cast<uint4*>(hist) = make_uint4(hp[0], hp[1], hp[2], hp[3]);
        *reinterpret_cast<uint4*>(hist + 8) = make_uint4(hp[4], hp[5], hp[6], hp[7]);
        const uint16_t* wsrc = wy_w + ch * 48 * 128;
        for (int i = tid; i < 768; i += 128) {
            const int row = i >> 4, chunk = i & 15;
            *reinterpret_cast<uint4*>(sh.p1.w + row * 136 + chunk * 8) = *reinterpret_cast<const uint4*>(wsrc + row * 128 + chunk * 8);
        }
        __syncthreads();
        if (wave < 3) {
            const f32x8 ws = w10_wmma(sh.p1.w, 136, sh.p1.st, 136, wave * 16, 0, 128, lane, w10_z());
            const int dv_loc = lane & 15, dv = dv0 + dv_loc;
            const int64_t ubase = ch * 48 * 64;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = wave * 16 + koff + e;
                const uint16_t vb = f32_to_bf16_rn(bf16_to_f32(wy_u[ubase + i * 64 + dv]) - ws[e]);
                wy_v_new[ubase + i * 64 + dv] = vb;
                sh_VnT[dv_loc * 56 + i] = vb;
            }
        }
        __syncthreads();
        const uint16_t* end_src = wy_k_end_t + ch * 128 * 56;
        for (int i = tid; i < 896; i += 128) *reinterpret_cast<uint4*>(sh.p2.kend + i * 8) = *reinterpret_cast<const uint4*>(end_src + i * 8);
        __syncthreads();
        const int dv_loc = lane & 15;
#pragma unroll 1
        for (int mi = wave; mi < 8; mi += 4) {
            const f32x8 ds = w10_wmma(sh.p2.kend, 56, sh_VnT, 56, mi * 16, 0, 48, lane, w10_z());
#pragma unroll
            for (int e = 0; e < 8; ++e) sh.p2.ds[(mi * 16 + koff + e) * 16 + dv_loc] = ds[e];
        }
        __syncthreads();
        const float dec = expf(wy_g_cum[ch * 16 + (bt - 1)]);
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(dec, s_reg[j], sh.p2.ds[dk * 16 + j]);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) S[(int64_t)dk * 64 + dv0 + j] = s_reg[j];
}
}  // extern "C"
