// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 14 prefill GEMM, MoE, and BF16 roof HIP kernels.
#include "exl3_mul24_common.hpp"
namespace {
using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;
typedef __bf16 w14_bf8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ f32x8 w14_z() { return f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ float w14_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ uint4 w14_ld_u4(const void* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ int w14_opaque_i32(int x) { asm volatile("" : "+v"(x)); return x; }
template <int PW>
__device__ __forceinline__ void w14_rotq_body(const uint16_t* x, const __half* suh_row, int8_t* dst,
                                              float* x_scale, float* x_sum, float* s_max, int32_t* s_qsum,
                                              int p, int nkb, int lane, int wave) {
    float r[PW][4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < PW; ++i) {
        const int kb = wave + i * 8;
        if (kb < nkb) {
            const int col = kb * 128 + 4 * lane;
            float v[4];
            load_bf16_4(x + col, v);
            if (suh_row != nullptr) {
                float sv[4];
                load_f16_4(suh_row + col, sv);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] *= sv[j];
            }
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q = v[j] * kHadScale;
                r[i][j] = q;
                amax = fmaxf(amax, fabsf(q));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) r[i][j] = 0.0f;
        }
    }
    amax = w14_wave_max(amax);
    if (lane == 0) s_max[wave] = amax;
    __syncthreads();
    float atot = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) atot = fmaxf(atot, s_max[w]);
    const float scale = (atot > 0.0f) ? (atot * (1.0f / 127.0f)) : 0.0f;
    const float inv = (atot > 0.0f) ? (127.0f / atot) : 0.0f;
    int32_t qsum = 0;
#pragma unroll
    for (int i = 0; i < PW; ++i) {
        const int kb = wave + i * 8;
        if (kb < nkb) {
            const int col = kb * 128 + 4 * lane;
            const int q0 = __float2int_rn(r[i][0] * inv), q1 = __float2int_rn(r[i][1] * inv);
            const int q2 = __float2int_rn(r[i][2] * inv), q3 = __float2int_rn(r[i][3] * inv);
            qsum += (q0 + q1) + (q2 + q3);
            *reinterpret_cast<uint32_t*>(dst + col) =
                (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
                ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
        }
    }
    qsum = wave_reduce_sum_i32(qsum);
    if (lane == 0) s_qsum[wave] = qsum;
    __syncthreads();
    if (wave == 0 && lane == 0) {
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_qsum[w];
        x_scale[p] = scale;
        x_sum[p] = scale * (float)tot;
    }
}
__device__ __forceinline__ void w14_rotq_big(const uint16_t* x, const __half* suh_row, int8_t* dst,
                                             float* x_scale, float* x_sum, float* s_max, int32_t* s_qsum,
                                             int p, int nkb, int lane, int wave) {
    float amax = 0.0f;
    for (int kb = wave; kb < nkb; kb += 8) {
        const int col = kb * 128 + 4 * lane;
        float v[4];
        load_bf16_4(x + col, v);
        if (suh_row != nullptr) {
            float sv[4];
            load_f16_4(suh_row + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(v[j] * kHadScale));
    }
    amax = w14_wave_max(amax);
    if (lane == 0) s_max[wave] = amax;
    __syncthreads();
    float atot = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) atot = fmaxf(atot, s_max[w]);
    const float scale = (atot > 0.0f) ? (atot * (1.0f / 127.0f)) : 0.0f;
    const float inv = (atot > 0.0f) ? (127.0f / atot) : 0.0f;
    int32_t qsum = 0;
    for (int kb = wave; kb < nkb; kb += 8) {
        const int col = kb * 128 + 4 * lane;
        float v[4];
        load_bf16_4(x + col, v);
        if (suh_row != nullptr) {
            float sv[4];
            load_f16_4(suh_row + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= sv[j];
        }
        fwht128(v, lane);
        const int q0 = __float2int_rn(v[0] * kHadScale * inv), q1 = __float2int_rn(v[1] * kHadScale * inv);
        const int q2 = __float2int_rn(v[2] * kHadScale * inv), q3 = __float2int_rn(v[3] * kHadScale * inv);
        qsum += (q0 + q1) + (q2 + q3);
        *reinterpret_cast<uint32_t*>(dst + col) =
            (uint32_t)(uint8_t)(int8_t)q0 | ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
            ((uint32_t)(uint8_t)(int8_t)q2 << 16) | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    }
    qsum = wave_reduce_sum_i32(qsum);
    if (lane == 0) s_qsum[wave] = qsum;
    __syncthreads();
    if (wave == 0 && lane == 0) {
        int32_t tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_qsum[w];
        x_scale[p] = scale;
        x_sum[p] = scale * (float)tot;
    }
}
template <int K2, bool W1, int MT>
__device__ __forceinline__ void w14_moe_body(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ trellis_ptrs, const __half* __restrict__ svh,
    const int32_t* __restrict__ tile_desc, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    uint16_t* __restrict__ out_w1, float* __restrict__ partial_f32, int32_t N_inter, int32_t K_latent,
    float clamp_scale, float inv_clamp_scale) {
    constexpr int TW = 4 * K2, BM = MT * 16, SHFT = (MT == 8) ? 7 : 6;
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int ntiles = n_active[(MT == 8) ? 3 : 2];
    const int h = lane >> 4, mr = lane & 15, sw = ((mr & 3) ^ (mr >> 2)) & 3;
    __shared__ __align__(16) union {
        struct { uint32_t tw[2][8][2 * TW]; int8_t a[2][BM * 32]; } main;
        float epi[16 * 128];
    } smem;
    const int nkt = (W1 ? K_latent : N_inter) >> 4, nks = (nkt + 1) >> 1;
    const int xk = W1 ? K_latent : N_inter;
    const long long stride_k = (long long)((W1 ? N_inter : K_latent) >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ti = (int)blockIdx.y; ti < ntiles; ti += (int)gridDim.y) {
        const uint32_t desc = static_cast<uint32_t>(tile_desc[ti]);
        const int e = static_cast<int>(desc >> 16), m0 = static_cast<int>(desc & 0xffffu) << SHFT;
        const int cnt = expert_counts[e], off = expert_offsets[e];
        const int rem = min(BM, cnt - m0), nm = (rem + 15) >> 4, sbase = off + m0;
        const uint32_t* T = reinterpret_cast<const uint32_t*>(trellis_ptrs[e]);
        if (T == nullptr) continue;
        const uint32_t* Tb = T + (long long)(nb * 8) * TW;
        i32x8 acc[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
        auto load_x = [&](int ks, int buf) {
            if (MT == 8 || tid < 128) {
                const int row = tid >> 1, c = tid & 1, kt = ks * 2 + c;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (row < rem && kt < nkt)
                    v = *reinterpret_cast<const uint4*>(xq + (size_t)(sbase + row) * xk + ks * 32 + c * 16);
                const int sr = ((row & 3) ^ ((row >> 2) & 3)) & 3;
                int8_t* dst = smem.main.a[buf] + row * 32;
                const int p0 = (2 * c) ^ sr, p1 = (2 * c + 1) ^ sr;
                *reinterpret_cast<uint2*>(dst + p0 * 8) = make_uint2(v.x, v.y);
                *reinterpret_cast<uint2*>(dst + p1 * 8) = make_uint2(v.z, v.w);
            }
        };
        if (nks > 0) load_x(0, 0);
        __syncthreads();
        for (int ks = 0; ks < nks; ++ks) {
            const int buf = ks & 1, kt0 = ks * 2;
            if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
            if (lane < 2 * K2) {
                const int tile = (lane >= K2) ? 1 : 0, kt = kt0 + tile, u = lane - tile * K2;
                const uint32_t* tp = Tb + (long long)kt * stride_k + (long long)wave * TW;
                const uint4 v = (kt < nkt) ? w14_ld_u4(tp + u * 4) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.main.tw[buf][wave][lane * 4]) = v;
            }
            lds_fence();
            const i32x2 b0 = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[buf][wave], win);
            const i32x2 b1 = ml5_mul24::mul24_tile_b_u8<K2>(smem.main.tw[buf][wave] + TW, win);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < nm) {
                    const int8_t* xr = smem.main.a[buf] + (m * 16 + mr) * 32;
                    const uint2 r0 = *reinterpret_cast<const uint2*>(xr + (h ^ sw) * 8);
                    const uint2 r1 = *reinterpret_cast<const uint2*>(xr + ((2 + h) ^ sw) * 8);
                    acc[m] = wmma_i8(i32x2{(int)r1.x, (int)r1.y}, b1,
                                     wmma_i8(i32x2{(int)r0.x, (int)r0.y}, b0, acc[m]));
                }
            }
            __syncthreads();
        }
        const int el = w14_opaque_i32(lane), eh = el >> 4, emr = el & 15;
        const int col = wave * 16 + emr;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < nm) {
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * eh + rr;
                    float val = 0.0f;
                    if (ml < rem) {
                        const int sidx = sbase + ml;
                        val = fmaf(kMul24Scale * x_scale[sidx], (float)acc[m][rr], kMul24Bias * x_sum[sidx]);
                    }
                    smem.epi[(8 * eh + rr) * 128 + col] = val;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += 8) {
                    const int ml = m * 16 + rr;
                    if (ml >= rem) continue;
                    const int sidx = sbase + ml, colb = nb * 128 + 4 * el;
                    const float4 er = *reinterpret_cast<const float4*>(&smem.epi[rr * 128 + 4 * el]);
                    float v[4] = {er.x, er.y, er.z, er.w};
                    fwht128(v, lane);
                    if constexpr (W1) {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sv = (svh != nullptr) ?
                                __half2float(svh[(long long)e * N_inter + colb + j]) : 1.0f;
                            out_w1[(long long)sidx * N_inter + colb + j] =
                                f32_to_bf16_rn(clamped_relu2(v[j] * kHadScale * sv, clamp_scale, inv_clamp_scale));
                        }
                    } else {
                        const int pair = sorted_pairs[sidx];
                        const float wt = top_weights[pair];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float sv = (svh != nullptr) ?
                                __half2float(svh[(long long)e * K_latent + colb + j]) : 1.0f;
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
__global__ void __launch_bounds__(256, 2) tf_ml5_w14_i8_wmma_gemm_k12_epi(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const int8_t* __restrict__ W_i8_packed, const __half* __restrict__ svh,
    void* __restrict__ y, int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int nM = gridDim.y, nN = gridDim.x;
    const int lid = blockIdx.x + nN * blockIdx.y;
    const int nb = lid / nM, mt = lid - nb * nM, mbase = mt * 128;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15, sw = lane & 7;
    __shared__ __align__(16) union { int8_t x[2][128][64]; float epi[2][16 * 128]; } smem;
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
            *reinterpret_cast<uint2*>(smem.x[buf][row] + p0 * 8) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(smem.x[buf][row] + p1 * 8) = make_uint2(v.z, v.w);
        }
    };
    if (nks > 0) load_x(0, 0);
    __syncthreads();
    const int64_t wbase = ((int64_t)nb * nkt * 8 + wave) * 256 + lane * 8;
    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1, kt = ks * 4;
        if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
        uint2 q0 = make_uint2(0u, 0u), q1 = q0, q2 = q0, q3 = q0;
        if (kt + 0 < nkt) q0 = *reinterpret_cast<const uint2*>(W_i8_packed + wbase + (int64_t)(kt + 0) * 2048);
        if (kt + 1 < nkt) q1 = *reinterpret_cast<const uint2*>(W_i8_packed + wbase + (int64_t)(kt + 1) * 2048);
        if (kt + 2 < nkt) q2 = *reinterpret_cast<const uint2*>(W_i8_packed + wbase + (int64_t)(kt + 2) * 2048);
        if (kt + 3 < nkt) q3 = *reinterpret_cast<const uint2*>(W_i8_packed + wbase + (int64_t)(kt + 3) * 2048);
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
        const int m0 = mbase + m * 16, eb = m & 1, col = wave * 16 + (lane & 15);
        if (m0 >= rows) break;
#pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int row = m0 + 8 * h + rr;
            float val = 0.0f;
            if (row < rows) val = fmaf(kMul24Scale * x_scale[row], (float)acc[m][rr], kMul24Bias * x_sum[row]);
            smem.epi[eb][(8 * h + rr) * 128 + col] = val;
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
            store_out4(y, y_dtype, (int64_t)row * N + colb, v);
        }
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w14_moe_build_tiles_64(
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ n_active, int32_t* __restrict__ tile_desc, int32_t max_tiles) {
    if (threadIdx.x != 0) return;
    const int na = n_active[0];
    int32_t* tile128 = tile_desc + 2048;
    int n_loc = 0, nt64 = 0, nt128 = 0;
    for (int ai = 0; ai < na; ++ai) {
        const int e = active_experts[ai], c = expert_counts[e];
        n_loc += c;
        const int tc64 = (c + 63) >> 6, tc128 = (c + 127) >> 7;
        for (int t = 0; t < tc64 && nt64 < max_tiles; ++t) tile_desc[nt64++] = (e << 16) | t;
        for (int t = 0; t < tc128 && nt128 < 1536; ++t) tile128[nt128++] = (e << 16) | t;
    }
    n_active[1] = n_loc;
    n_active[2] = nt64;
    n_active[3] = nt128;
}
__global__ void __launch_bounds__(256) tf_ml5_w14_moe_rot_quant_i8(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ sorted_pairs, const int32_t* __restrict__ n_active,
    const __half* __restrict__ suh, int8_t* __restrict__ xq, float* __restrict__ x_scale,
    float* __restrict__ x_sum, int32_t rows, int32_t topk, int32_t K, int32_t x_is_pair_indexed) {
    const int sidx = blockIdx.x;
    if (sidx >= n_active[1]) return;
    const int pair = sorted_pairs[sidx], e = top_ids[pair];
    if (e < 0) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, nkb = K >> 7;
    int8_t* dst = xq + (int64_t)sidx * K;
    const uint16_t* src = x + (int64_t)(x_is_pair_indexed ? sidx : (pair / topk)) * K;
    __shared__ float s_max[8];
    __shared__ int32_t s_qsum[8];
    const __half* sh = (suh != nullptr) ? (suh + (int64_t)e * K) : nullptr;
    if (nkb <= 8) w14_rotq_body<1>(src, sh, dst, x_scale, x_sum, s_max, s_qsum, sidx, nkb, lane, wave);
    else if (nkb <= 32) w14_rotq_body<4>(src, sh, dst, x_scale, x_sum, s_max, s_qsum, sidx, nkb, lane, wave);
    else if (nkb <= 64) w14_rotq_body<8>(src, sh, dst, x_scale, x_sum, s_max, s_qsum, sidx, nkb, lane, wave);
    else w14_rotq_big(src, sh, dst, x_scale, x_sum, s_max, s_qsum, sidx, nkb, lane, wave);
}
__global__ void __launch_bounds__(256, 2) tf_ml5_w14_moe_w1_i8_wmma_k6(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh,
    const int32_t* __restrict__ tile_desc, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, uint16_t* __restrict__ out, int32_t N_inter, int32_t K_latent,
    float clamp_scale, float inv_clamp_scale) {
    w14_moe_body<6, true, 8>(xq, x_scale, x_sum, w1_trellis_ptrs, w1_svh, tile_desc, n_active,
                             expert_offsets, expert_counts, sorted_pairs, nullptr, out, nullptr, N_inter, K_latent,
                             clamp_scale, inv_clamp_scale);
}
__global__ void __launch_bounds__(256, 2) tf_ml5_w14_moe_w2_i8_wmma_k7(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ tile_desc, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    w14_moe_body<7, false, 4>(xq, x_scale, x_sum, w2_trellis_ptrs, w2_svh, tile_desc, n_active,
                              expert_offsets, expert_counts, sorted_pairs, top_weights, nullptr, partial_f32,
                              N_inter, K_latent, 0.0f, 0.0f);
}
__global__ void __launch_bounds__(256, 2) tf_ml5_w14_bf16_gemm_wmma_anyn(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 128;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, koff = 8 * (lane >> 4), mr = lane & 15;
    __shared__ __align__(16) uint16_t sh_x[2][128 * 40], sh_w[2][64 * 40];
    const int nks = (K + 31) >> 5;
    f32x8 acc[4] = {w14_z(), w14_z(), w14_z(), w14_z()};
    auto load_buf = [&](int ks, int buf) {
        const int kbase = ks * 32;
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256, row = idx >> 2, ch = idx & 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + row < rows && kbase + ch * 8 < K)
                v = *reinterpret_cast<const uint4*>(X + (int64_t)(m0 + row) * K + kbase + ch * 8);
            *reinterpret_cast<uint4*>(sh_x[buf] + row * 40 + ch * 8) = v;
        }
        const int row = tid >> 2, ch = tid & 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (n0 + row < N && kbase + ch * 8 < K)
            v = *reinterpret_cast<const uint4*>(W + (int64_t)(n0 + row) * K + kbase + ch * 8);
        *reinterpret_cast<uint4*>(sh_w[buf] + row * 40 + ch * 8) = v;
    };
    if (nks > 0) load_buf(0, 0);
    __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        const int buf = ks & 1;
        if (ks + 1 < nks) load_buf(ks + 1, buf ^ 1);
        const int arow = wave * 16 + mr;
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const int ko = k16 * 16 + koff;
            const w14_bf8 a8 = __builtin_bit_cast(w14_bf8, *reinterpret_cast<const uint4*>(sh_x[buf] + arow * 40 + ko));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const w14_bf8 b8 = __builtin_bit_cast(
                    w14_bf8, *reinterpret_cast<const uint4*>(sh_w[buf] + (nt * 16 + mr) * 40 + ko));
                acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a8, b8, acc[nt]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = n0 + nt * 16 + mr;
        if (col >= N) continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = m0 + wave * 16 + koff + e;
            if (row >= rows) continue;
            const int64_t idx = (int64_t)row * N + col;
            if (y_dtype == 1) reinterpret_cast<uint16_t*>(Y)[idx] = f32_to_bf16_rn(acc[nt][e]);
            else reinterpret_cast<float*>(Y)[idx] = acc[nt][e];
        }
    }
}
}  // extern "C"
