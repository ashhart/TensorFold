// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 8 prefill HIP kernels.
#include "exl3_mul24_common.hpp"
namespace {
using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;
typedef __bf16 w8_bf8 __attribute__((ext_vector_type(8)));
union W8KvSh { uint16_t K[16 * 256]; uint16_t VT[256 * 16]; };
union W8ScanSh {
    struct { uint16_t st[16 * 136]; uint16_t w[48 * 136]; } p1;
    struct { uint16_t kend[128 * 56]; float ds[128 * 16]; } p2;
};
__device__ __forceinline__ f32x8 w8_wmma_bf16(const uint16_t* A, int astride, const uint16_t* B, int bstride,
                                              int arow0, int brow0, int k0, int nk, int lane, f32x8 acc) {
    const int koff = 8 * (lane >> 4), ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
#pragma unroll 1
    for (int k = k0; k < k0 + nk; k += 16) {
        const w8_bf8 av = __builtin_bit_cast(w8_bf8, *reinterpret_cast<const uint4*>(A + ma * astride + k + koff));
        const w8_bf8 bv = __builtin_bit_cast(w8_bf8, *reinterpret_cast<const uint4*>(B + nb * bstride + k + koff));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv, acc);
    }
    return acc;
}
__device__ __forceinline__ void w8_dequant16_row(uint4 raw, const uint16_t* lut, uint16_t* dst) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x = w[q];
        const uint32_t lo = (uint32_t)lut[x & 0xffu] | ((uint32_t)lut[(x >> 8) & 0xffu] << 16);
        const uint32_t hi = (uint32_t)lut[(x >> 16) & 0xffu] | ((uint32_t)lut[x >> 24] << 16);
        reinterpret_cast<uint2*>(dst)[q] = make_uint2(lo, hi);
    }
}
__device__ __forceinline__ void w8_dequant16_t(uint4 raw, const uint16_t* lut, uint16_t* vt) {
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t x = w[q];
#pragma unroll
        for (int b = 0; b < 4; ++b) vt[(4 * q + b) * 16] = lut[(x >> (8 * b)) & 0xffu];
    }
}
}  // namespace
extern "C" {
__global__ void __launch_bounds__(128) tf_ml5_sparse_mqa_prefill_fp8_wmma(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    const int r = blockIdx.x, h0 = blockIdx.y * 8;
    if (r >= rows || h0 >= n_heads) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, nh_blk = min(8, n_heads - h0);
    const int koff = 8 * (lane >> 4);
    __shared__ uint16_t sh_Q[16 * 256], sh_P[16 * 16], sh_lut[256];
    __shared__ __align__(16) W8KvSh sh_kv;
    __shared__ float sh_red[4 * 256], sh_ks[16], sh_vs[16], sh_m[8], sh_l[8], sh_alpha[8];
    __shared__ int32_t sh_kp[16];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid));
    sh_lut[tid + 128] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)(tid + 128)));
    if (tid < 8) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
    if (tid < 128) sh_P[128 + tid] = 0;
    const int32_t seq_len = start_pos + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + (int64_t)r * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len;
    const float sl = scale * 1.4426950408889634f;
    const uint16_t* qbase = q + ((int64_t)r * n_heads + h0) * head_dim;
    for (int i = tid; i < 512; i += 128) {
        const int row = i >> 5, c = i & 31;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (row < nh_blk) v = *reinterpret_cast<const uint4*>(qbase + row * head_dim + c * 8);
        *reinterpret_cast<uint4*>(sh_Q + row * 256 + c * 8) = v;
    }
    f32x8 acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    __syncthreads();
    auto get_kp = [&](int idx) -> int {
        if (idx >= limit) return -1;
        const int32_t kk = use_tk ? tk_row[idx] : idx;
        return (kk >= 0 && kk < seq_len) ? kk : -1;
    };
    for (int p0 = 0; p0 < limit; p0 += 16) {
        if (tid < 16) {
            const int kp = get_kp(p0 + tid);
            sh_kp[tid] = kp;
            sh_ks[tid] = (kp >= 0) ? k_scale[kp] : 0.0f;
            sh_vs[tid] = (kp >= 0) ? v_scale[kp] : 0.0f;
        }
        {
            const int c16 = tid & 15, tok0 = tid >> 4;
            for (int u = 0; u < 2; ++u) {
                const int tok = tok0 + 8 * u, kp = get_kp(p0 + tok);
                const uint4 raw = (kp >= 0)
                    ? *reinterpret_cast<const uint4*>(k_cache + (int64_t)kp * head_dim + c16 * 16)
                    : make_uint4(0u, 0u, 0u, 0u);
                w8_dequant16_row(raw, sh_lut, sh_kv.K + tok * 256 + c16 * 16);
            }
        }
        __syncthreads();
        {
            const f32x8 z = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const f32x8 s = w8_wmma_bf16(sh_Q, 256, sh_kv.K, 256, 0, 0, wave * 64, 64, lane, z);
#pragma unroll
            for (int e = 0; e < 8; ++e) sh_red[wave * 256 + (koff + e) * 16 + (lane & 15)] = s[e];
        }
        __syncthreads();
        const int j = tid & 15, h = tid >> 4;
        float sv = (sh_red[tid] + sh_red[256 + tid]) + (sh_red[512 + tid] + sh_red[768 + tid]);
        {
            const int tok = tid & 15, seg = tid >> 4, kp = get_kp(p0 + tok);
            uint16_t* vt = sh_kv.VT + seg * 32 * 16 + tok;
            for (int u = 0; u < 2; ++u) {
                const uint4 raw = (kp >= 0)
                    ? *reinterpret_cast<const uint4*>(v_cache + (int64_t)kp * head_dim + seg * 32 + u * 16)
                    : make_uint4(0u, 0u, 0u, 0u);
                w8_dequant16_t(raw, sh_lut, vt + u * 256);
            }
        }
        __syncthreads();
        const bool valid = (h < nh_blk && sh_kp[j] >= 0);
        sv = valid ? (sv * sh_ks[j] * sl) : -1e30f;
        float mt = sv;
#pragma unroll
        for (int off = 1; off <= 8; off <<= 1) mt = fmaxf(mt, __shfl_xor(mt, off, 32));
        const float m_old = sh_m[h], m_new = fmaxf(m_old, mt);
        const float alpha = exp2f(m_old - m_new), p = valid ? exp2f(sv - m_new) : 0.0f;
        float ps = p;
#pragma unroll
        for (int off = 1; off <= 8; off <<= 1) ps += __shfl_xor(ps, off, 32);
        if (j == 0) { sh_m[h] = m_new; sh_alpha[h] = alpha; sh_l[h] = sh_l[h] * alpha + ps; }
        sh_P[h * 16 + j] = f32_to_bf16_rn(p * sh_vs[j]);
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float al = sh_alpha[e];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[nt][e] *= al;
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[nt] = w8_wmma_bf16(sh_P, 16, sh_kv.VT, 16, 0, wave * 64 + nt * 16, 0, 16, lane, acc[nt]);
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
                    out[((int64_t)r * n_heads + h0 + e) * head_dim + dv] =
                        f32_to_bf16_rn(lv > 0.0f ? acc[nt][e] / lv : 0.0f);
                }
            }
        }
    }
}
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_dequant_k12_i8(
    const uint32_t* __restrict__ T, int64_t stride_k, int64_t stride_nb,
    int8_t* __restrict__ W_i8, int32_t N, int32_t K) {
    constexpr int K2 = 12, TW = 4 * K2;
    const int nb = blockIdx.x, kt = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nkt = K >> 4;
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    const ml5_mul24::Mul24Win<K2> win(lane);
    const uint32_t* tp = T + (int64_t)nb * stride_nb + (int64_t)kt * stride_k + (int64_t)wave * TW;
    for (int i = lane; i < TW; i += 32) sh_tw[wave][i] = tp[i];
    lds_fence();
    const i32x2 b = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave], win);
    const int64_t off = ((((int64_t)nb * nkt + kt) * 8 + wave) * 32 + lane) * 8;
    *reinterpret_cast<uint2*>(W_i8 + off) = make_uint2((uint32_t)b[0], (uint32_t)b[1]);
}
__global__ void __launch_bounds__(256) tf_ml5_i8_wmma_gemm_k12_epi(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const int8_t* __restrict__ W_i8_packed, const __half* __restrict__ svh,
    void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int nb = blockIdx.x, mbase = blockIdx.y * 128;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nwaves = blockDim.x >> 5;
    const int h = lane >> 4, mr = lane & 15;
    __shared__ __align__(16) int8_t sh_x[2][128][32];
    __shared__ float sh_epi[16 * 128];
    const int nkt = K >> 4, nks = (nkt + 1) >> 1;
    i32x8 acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = 0;
    auto load_x = [&](int ks, int buf) {
        const int row = threadIdx.x >> 1, half = threadIdx.x & 1, kt = ks * 2 + half;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (kt < nkt && mbase + row < rows)
            v = *reinterpret_cast<const uint4*>(xq + (size_t)(mbase + row) * K + kt * 16);
        *reinterpret_cast<uint4*>(&sh_x[buf][row][half * 16]) = v;
    };
    if (nks > 0) load_x(0, 0);
    __syncthreads();
    const int64_t wbase = ((int64_t)nb * nkt * 8 + wave) * 256 + lane * 8;
    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1, kt = ks * 2;
        if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
        const uint2 r0 = *reinterpret_cast<const uint2*>(W_i8_packed + wbase + (int64_t)kt * 8 * 256);
        uint2 r1 = make_uint2(0u, 0u);
        if (kt + 1 < nkt) r1 = *reinterpret_cast<const uint2*>(W_i8_packed + wbase + (int64_t)(kt + 1) * 8 * 256);
        const i32x2 b0 = i32x2{(int)r0.x, (int)r0.y}, b1 = i32x2{(int)r1.x, (int)r1.y};
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int8_t* xr = &sh_x[buf][m * 16 + mr][8 * h];
            const uint2 a0r = *reinterpret_cast<const uint2*>(xr);
            const uint2 a1r = *reinterpret_cast<const uint2*>(xr + 16);
            const i32x2 a0 = i32x2{(int)a0r.x, (int)a0r.y}, a1 = i32x2{(int)a1r.x, (int)a1r.y};
            acc[m] = wmma_i8(a1, b1, wmma_i8(a0, b0, acc[m]));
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
            if (row < rows)
                val = fmaf(kMul24Scale * x_scale[row], (float)acc[m][rr], kMul24Bias * x_sum[row]);
            sh_epi[(8 * h + rr) * 128 + col] = val;
        }
        __syncthreads();
        for (int rr = wave; rr < 16; rr += nwaves) {
            const int row = m0 + rr;
            if (row >= rows) continue;
            const int colb = nb * 128 + 4 * lane;
            float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                          sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sv = (svh != nullptr) ? __half2float(svh[colb + j]) : 1.0f;
                v[j] = v[j] * kHadScale * sv;
            }
            store_out4(y, y_dtype, (int64_t)row * N + colb, v);
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(256) tf_ml5_exl3_mul24_moe_w2_i8_wmma_k7_v4(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    constexpr int K2 = 7, TW = 4 * K2;
    const int nb = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nwaves = blockDim.x >> 5;
    const int na = *n_active, nz = gridDim.z, z0 = blockIdx.z * 64;
    __shared__ __align__(16) uint32_t sh_tw[8][64];
    __shared__ __align__(16) int8_t sh_x[2][64][32];
    __shared__ int32_t sh_pairs[64];
    __shared__ float sh_epi[16 * 128];
    const int nkt = N_inter >> 4, nks = (nkt + 1) >> 1;
    const int64_t stride_k = (int64_t)(K_latent >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    const int h = lane >> 4, mr = lane & 15;
    for (int ai = blockIdx.y; ai < na; ai += gridDim.y) {
        const int e = active_experts[ai], cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + (int64_t)(nb * 8) * TW;
        for (int m0 = z0; m0 < cnt; m0 += nz * 64) {
            if (threadIdx.x < 64) {
                const int m = m0 + (int)threadIdx.x;
                sh_pairs[threadIdx.x] = (m < cnt) ? sorted_pairs[off + m] : -1;
            }
            __syncthreads();
            const int nm = min(4, (cnt - m0 + 15) >> 4);
            i32x8 acc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[m][i] = 0;
            auto load_x = [&](int ks, int buf) {
                const int kt = ks * 2, row = (int)threadIdx.x >> 2, q = (int)threadIdx.x & 3;
                uint2 v = make_uint2(0u, 0u);
                const int pair = sh_pairs[row];
                if (pair >= 0 && kt + (q >> 1) < nkt)
                    v = *reinterpret_cast<const uint2*>(xq + (size_t)pair * N_inter + kt * 16 + q * 8);
                *reinterpret_cast<uint2*>(&sh_x[buf][row][q * 8]) = v;
            };
            if (nks > 0) load_x(0, 0);
            __syncthreads();
            for (int ks = 0; ks < nks; ++ks) {
                const int buf = ks & 1, kt = ks * 2;
                if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
                const uint32_t* tp0 = Tb + (int64_t)kt * stride_k + (int64_t)wave * TW;
                const bool has1 = (kt + 1 < nkt);
                for (int i = lane; i < TW; i += 32) {
                    sh_tw[wave][i] = tp0[i];
                    sh_tw[wave][TW + i] = has1 ? tp0[stride_k + i] : 0u;
                }
                lds_fence();
                const i32x2 b0 = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave], win);
                const i32x2 b1 = ml5_mul24::mul24_tile_b_u8<K2>(sh_tw[wave] + TW, win);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < nm) {
                        const int8_t* xr = &sh_x[buf][m * 16 + mr][8 * h];
                        const uint2 r0 = *reinterpret_cast<const uint2*>(xr);
                        const uint2 r1 = *reinterpret_cast<const uint2*>(xr + 16);
                        const i32x2 a0 = i32x2{(int)r0.x, (int)r0.y}, a1 = i32x2{(int)r1.x, (int)r1.y};
                        acc[m] = wmma_i8(a1, b1, wmma_i8(a0, b0, acc[m]));
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int ml = m * 16, col = wave * 16 + (lane & 15);
                if (m0 + ml >= cnt) break;
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int pair = sh_pairs[ml + 8 * h + rr];
                    float val = 0.0f;
                    if (pair >= 0)
                        val = fmaf(kMul24Scale * x_scale[pair], (float)acc[m][rr], kMul24Bias * x_sum[pair]);
                    sh_epi[(8 * h + rr) * 128 + col] = val;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += nwaves) {
                    const int mlr = ml + rr;
                    if (m0 + mlr >= cnt) continue;
                    const int pair = sh_pairs[mlr], colb = nb * 128 + 4 * lane;
                    float v[4] = {sh_epi[rr * 128 + 4 * lane], sh_epi[rr * 128 + 4 * lane + 1],
                                  sh_epi[rr * 128 + 4 * lane + 2], sh_epi[rr * 128 + 4 * lane + 3]};
                    fwht128(v, lane);
                    const float wt = top_weights[pair];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w2_svh != nullptr)
                            ? __half2float(w2_svh[(long long)e * K_latent + colb + j]) : 1.0f;
                        partial_f32[(long long)pair * K_latent + colb + j] = wt * v[j] * kHadScale * sv;
                    }
                }
                __syncthreads();
            }
        }
    }
}
__global__ void __launch_bounds__(128) tf_ml5_gdp_wy_prep_v3(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ wy_q_norm,
    uint16_t* __restrict__ wy_k_norm, uint16_t* __restrict__ wy_w, uint16_t* __restrict__ wy_u,
    uint16_t* __restrict__ wy_k_end_t, float* __restrict__ wy_g_cum,
    int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int t0 = c * 16;
    if (t0 >= rows) return; const int bt = min(16, rows - t0), L = bt * 3;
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
        const float b = (i < L)
            ? sigmoid_f32(bf16_to_f32(beta_logit[(((int64_t)(t0 + t) * n_heads + hd) * n_h) + u])) : 0.0f;
        s_beta[i] = b; s_eb[i] = b * expf(s_G[t]);
    }
    for (int row = wave; row < 64; row += 4) {
        const bool is_q = (row < 16); const int idx = is_q ? row : (row - 16);
        const bool valid = is_q ? (idx < bt) : (idx < L);
        const int t = is_q ? idx : (idx / 3), u = is_q ? 0 : (idx - t * 3);
        const uint16_t* src = valid ? (is_q
            ? (q + ((int64_t)(t0 + t) * n_heads + hd) * qk_dim + lane * 4)
            : (k + ((((int64_t)(t0 + t) * n_heads + hd) * n_h + u) * qk_dim) + lane * 4)) : nullptr;
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (valid) {
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            x0 = bf16_to_f32(raw.x & 0xffffu); x1 = bf16_to_f32(raw.x >> 16);
            x2 = bf16_to_f32(raw.y & 0xffffu); x3 = bf16_to_f32(raw.y >> 16);
        }
        const float sq = wave_reduce_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));
        const float inv = valid ? rsqrtf(sq + 1e-6f) * (is_q ? kHadScale : 1.0f) : 0.0f;
        const uint2 pk = make_uint2(
            (uint32_t)f32_to_bf16_rn(x0 * inv) | ((uint32_t)f32_to_bf16_rn(x1 * inv) << 16),
            (uint32_t)f32_to_bf16_rn(x2 * inv) | ((uint32_t)f32_to_bf16_rn(x3 * inv) << 16));
        if (is_q) *reinterpret_cast<uint2*>(wy_q_norm + ch * 16 * 128 + t * 128 + lane * 4) = pk;
        else {
            *reinterpret_cast<uint2*>(sh_K + idx * 128 + lane * 4) = pk;
            *reinterpret_cast<uint2*>(wy_k_norm + ch * 48 * 128 + idx * 128 + lane * 4) = pk;
        }
    }
    __syncthreads();
    const int koff = 8 * (lane >> 4);
    for (int ti = wave; ti < 9; ti += 4) {
        const int mi = ti / 3, mj = ti - mi * 3;
        const f32x8 kk = w8_wmma_bf16(sh_K, 128, sh_K, 128, mi * 16, mj * 16, 0, 128, lane,
                                      f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
        const int j = mj * 16 + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int i = mi * 16 + koff + e;
            sh_A[i * 48 + j] = (i < L && j < L && j < i)
                ? s_beta[i] * expf(s_G[i / 3] - s_G[j / 3]) * kk[e] : 0.0f;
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
    for (int m = 0; m < 48; ++m)
        sh_ebK_T[tid * 48 + m] = f32_to_bf16_rn(s_eb[m] * bf16_to_f32(kn[m * 128 + tid]));
    uint16_t* sh_bV_T = reinterpret_cast<uint16_t*>(sh_pool + 16896);
    if (tid < 64) for (int m = 0; m < 48; ++m) {
        float vv = 0.0f;
        if (m < L) { const int t = m / 3, u = m - t * 3;
            vv = bf16_to_f32(v[(((int64_t)(t0 + t) * n_heads + hd) * n_h + u) * v_dim + tid]); }
        sh_bV_T[tid * 48 + m] = f32_to_bf16_rn(s_beta[m] * vv);
    }
    __syncthreads();
    for (int ti = wave; ti < 24; ti += 4) {
        const int mi = ti >> 3, d0 = (ti & 7) * 16, d = d0 + (lane & 15);
        const f32x8 acc = w8_wmma_bf16(sh_Ainv, 48, sh_ebK_T, 48, mi * 16, d0, 0, 48, lane,
                                       f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
#pragma unroll
        for (int e = 0; e < 8; ++e)
            wy_w[(ch * 48 + mi * 16 + koff + e) * 128 + d] = f32_to_bf16_rn(acc[e]);
    }
    for (int ti = wave; ti < 12; ti += 4) {
        const int mi = ti >> 2, d0 = (ti & 3) * 16, dv = d0 + (lane & 15);
        const f32x8 acc = w8_wmma_bf16(sh_Ainv, 48, sh_bV_T, 48, mi * 16, d0, 0, 48, lane,
                                       f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
#pragma unroll
        for (int e = 0; e < 8; ++e)
            wy_u[(ch * 48 + mi * 16 + koff + e) * v_dim + dv] = f32_to_bf16_rn(acc[e]);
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
    for (int i = tid; i < 896; i += 128)
        *reinterpret_cast<uint4*>(kdst + i * 8) = *reinterpret_cast<const uint4*>(sh_end + i * 8);
}
__global__ void __launch_bounds__(128) tf_ml5_gdp_wy_scan_v3(
    float* __restrict__ s_mat, const uint16_t* __restrict__ wy_k_end_t, const uint16_t* __restrict__ wy_w,
    const uint16_t* __restrict__ wy_u, const float* __restrict__ wy_g_cum, uint16_t* __restrict__ wy_s_hist,
    uint16_t* __restrict__ wy_v_new, int32_t rows, int32_t n_heads) {
    const int hd = blockIdx.x, vt = blockIdx.y, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int koff = 8 * (lane >> 4), num_chunks = (rows + 15) >> 4, dv0 = vt * 16, dk = tid;
    __shared__ __align__(16) W8ScanSh sh;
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
            *reinterpret_cast<uint4*>(sh.p1.w + row * 136 + chunk * 8) =
                *reinterpret_cast<const uint4*>(wsrc + row * 128 + chunk * 8);
        }
        __syncthreads();
        if (wave < 3) {
            const f32x8 ws = w8_wmma_bf16(sh.p1.w, 136, sh.p1.st, 136, wave * 16, 0, 0, 128, lane,
                                          f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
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
        for (int i = tid; i < 896; i += 128)
            *reinterpret_cast<uint4*>(sh.p2.kend + i * 8) = *reinterpret_cast<const uint4*>(end_src + i * 8);
        __syncthreads();
        const int dv_loc = lane & 15;
#pragma unroll 1
        for (int mi = wave; mi < 8; mi += 4) {
            const f32x8 ds = w8_wmma_bf16(sh.p2.kend, 56, sh_VnT, 56, mi * 16, 0, 0, 48, lane,
                                          f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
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
