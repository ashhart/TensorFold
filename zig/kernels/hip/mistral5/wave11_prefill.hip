// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 11 prefill hardware-roof HIP kernels.
#include "exl3_mul24_common.hpp"
namespace {
using ml5_mul24::kMul24Bias;
using ml5_mul24::kMul24Scale;
typedef __bf16 w11_bf8 __attribute__((ext_vector_type(8)));
typedef uint32_t w11_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t w11_u32x2 __attribute__((ext_vector_type(2)));
typedef float w11_f2 __attribute__((ext_vector_type(2)));
typedef float w11_f4v __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void w11_lds_barrier() {
    asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ uint4 w11_nt_u4(const void* p) {
    const w11_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w11_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint2 w11_nt_u2(const void* p) {
    const w11_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const w11_u32x2*>(p));
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ uint32_t w11_nt_u32(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
}
__device__ __forceinline__ float4 w11_nt_ld_f4(const void* p) {
    const w11_f4v v = __builtin_nontemporal_load(reinterpret_cast<const w11_f4v*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void w11_nt_st_f4(void* p, float4 v) {
    __builtin_nontemporal_store(w11_f4v{v.x, v.y, v.z, v.w}, reinterpret_cast<w11_f4v*>(p));
}
__device__ __forceinline__ f32x8 w11_z() { return f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; }
__device__ __forceinline__ float w11_wave_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}
__device__ __forceinline__ f32x8 w11_wmma8(const uint16_t* A, int astride, const uint16_t* BT, int bstride,
                                           int brow0, int k0, int nk, int lane, f32x8 acc) {
    const int koff = 8 * (lane >> 4), row = lane & 15;
    const bool av = row < 8;
#pragma unroll 1
    for (int k = k0; k < k0 + nk; k += 16) {
        const uint4 a = av ? *reinterpret_cast<const uint4*>(A + row * astride + k + koff) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 b = *reinterpret_cast<const uint4*>(BT + (brow0 + row) * bstride + k + koff);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(w11_bf8, a), __builtin_bit_cast(w11_bf8, b), acc);
    }
    return acc;
}
__device__ __forceinline__ void w11_deq4_row(uint32_t x, const uint16_t* lut, uint16_t* dst) {
    const uint32_t lo = (uint32_t)lut[x & 0xffu] | ((uint32_t)lut[(x >> 8) & 0xffu] << 16);
    const uint32_t hi = (uint32_t)lut[(x >> 16) & 0xffu] | ((uint32_t)lut[x >> 24] << 16);
    *reinterpret_cast<uint2*>(dst) = make_uint2(lo, hi);
}
__device__ __forceinline__ void w11_deq16_row(uint4 raw, const uint16_t* lut, uint16_t* dst) {
    w11_deq4_row(raw.x, lut, dst); w11_deq4_row(raw.y, lut, dst + 4);
    w11_deq4_row(raw.z, lut, dst + 8); w11_deq4_row(raw.w, lut, dst + 12);
}
__device__ __forceinline__ void w11_deq4_t(uint32_t x, const uint16_t* lut, uint16_t* vt) {
    vt[0] = lut[x & 0xffu]; vt[24] = lut[(x >> 8) & 0xffu];
    vt[48] = lut[(x >> 16) & 0xffu]; vt[72] = lut[x >> 24];
}
__device__ __forceinline__ void w11_deq16_t(uint4 raw, const uint16_t* lut, uint16_t* vt) {
    w11_deq4_t(raw.x, lut, vt); w11_deq4_t(raw.y, lut, vt + 96);
    w11_deq4_t(raw.z, lut, vt + 192); w11_deq4_t(raw.w, lut, vt + 288);
}
union W11MqaKv { uint16_t K[16 * 264]; uint16_t VT[256 * 24]; };
}  // namespace
extern "C" {
__global__ void __launch_bounds__(256, 2) tf_ml5_w11_fp8_peer_add_wres_read_norm(
    const uint16_t* __restrict__ local_buf, const uint8_t* __restrict__ peer_fp8_pack,
    float* __restrict__ streams, const uint16_t* __restrict__ write_logit, const uint16_t* __restrict__ ret_logit,
    const uint16_t* __restrict__ read_logit, const uint16_t* __restrict__ norm_w, uint16_t* __restrict__ norm_out,
    int32_t rows, int32_t nres, int32_t dim, float max_forget, float eps) {
    const int r = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (r >= rows || nres <= 0 || nres > 8) return;
    __shared__ float wred[8];
    const bool do_read = (read_logit != nullptr && norm_w != nullptr && norm_out != nullptr);
    float ww[8], ret[8], rf[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        if (s < nres) {
            ww[s] = 2.0f * sigmoid_f32(bf16_to_f32(write_logit[s]));
            ret[s] = 1.0f - max_forget * sigmoid_f32(-bf16_to_f32(ret_logit[s]));
            rf[s] = do_read ? sigmoid_f32(bf16_to_f32(read_logit[s])) : 0.0f;
        } else { ww[s] = 0.0f; ret[s] = 1.0f; rf[s] = 0.0f; }
    }
    const int64_t scale_off = ((int64_t)rows * dim + 15) & ~15LL;
    const float ps = reinterpret_cast<const float*>(peer_fp8_pack + scale_off)[r];
    const uint16_t* loc = local_buf + (int64_t)r * dim;
    const uint8_t* peer = peer_fp8_pack + (int64_t)r * dim;
    float* sbase = streams + (int64_t)r * nres * dim;
    uint16_t* dst = norm_out ? (norm_out + (int64_t)r * dim) : nullptr;
    if ((dim & 3) == 0 && dim <= 4096) {
        float4 mix[4];
        float sum_sq = 0.0f;
        auto do_grp = [&](int base) -> float4 {
            const uint32_t pq = w11_nt_u32(peer + base);
            const uint2 lb = w11_nt_u2(loc + base);
            const w11_f2 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pq, false);
            const w11_f2 f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pq, true);
            const float u0 = bf16r(fmaf(f0.x, ps, bf16_to_f32((uint16_t)lb.x)));
            const float u1 = bf16r(fmaf(f0.y, ps, bf16_to_f32((uint16_t)(lb.x >> 16))));
            const float u2 = bf16r(fmaf(f1.x, ps, bf16_to_f32((uint16_t)lb.y)));
            const float u3 = bf16r(fmaf(f1.y, ps, bf16_to_f32((uint16_t)(lb.y >> 16))));
            float ax = 0.0f, ay = 0.0f, az = 0.0f, aw = 0.0f;
            auto step = [&](int s) {
                float* sp = sbase + (int64_t)s * dim + base;
                float4 sv = w11_nt_ld_f4(sp);
                const float rws = ret[s], wws = ww[s];
                sv.x = fmaf(sv.x, rws, u0 * wws); sv.y = fmaf(sv.y, rws, u1 * wws);
                sv.z = fmaf(sv.z, rws, u2 * wws); sv.w = fmaf(sv.w, rws, u3 * wws);
                w11_nt_st_f4(sp, sv);
                if (do_read) { const float rfs = rf[s]; ax = fmaf(rfs, sv.x, ax); ay = fmaf(rfs, sv.y, ay); az = fmaf(rfs, sv.z, az); aw = fmaf(rfs, sv.w, aw); }
            };
            if (nres == 4) { step(0); step(1); step(2); step(3); }
            else if (nres == 3) { step(0); step(1); step(2); }
            else { for (int s = 0; s < nres; ++s) step(s); }
            if (!do_read) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float r0 = bf16r(ax), r1 = bf16r(ay), r2 = bf16r(az), r3 = bf16r(aw);
            sum_sq += (r0 * r0 + r1 * r1) + (r2 * r2 + r3 * r3);
            return make_float4(r0, r1, r2, r3);
        };
        if (dim == 3072) {
            mix[0] = do_grp(tid * 4);
            mix[1] = do_grp((256 + tid) * 4);
            mix[2] = do_grp((512 + tid) * 4);
            mix[3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int base = (g * 256 + tid) * 4;
                mix[g] = (base < dim) ? do_grp(base) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (!do_read) return;
        sum_sq = wave_reduce_sum(sum_sq);
        if (lane == 0) wred[warp] = sum_sq;
        w11_lds_barrier();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += wred[w];
        const float inv = rsqrtf(tot / (float)dim + eps);
        const int ng = (dim == 3072) ? 3 : 4;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g >= ng) break;
            const int base = (g * 256 + tid) * 4;
            if (dim == 3072 || base < dim) {
                const uint2 nw = *reinterpret_cast<const uint2*>(norm_w + base);
                const uint32_t o0 = f32_to_bf16_rn(mix[g].x * inv * bf16_to_f32((uint16_t)nw.x)) |
                                    ((uint32_t)f32_to_bf16_rn(mix[g].y * inv * bf16_to_f32((uint16_t)(nw.x >> 16))) << 16);
                const uint32_t o1 = f32_to_bf16_rn(mix[g].z * inv * bf16_to_f32((uint16_t)nw.y)) |
                                    ((uint32_t)f32_to_bf16_rn(mix[g].w * inv * bf16_to_f32((uint16_t)(nw.y >> 16))) << 16);
                *reinterpret_cast<uint2*>(dst + base) = make_uint2(o0, o1);
            }
        }
        return;
    }
    float sum_sq = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        const float u = bf16r(fmaf(fp8_e4m3_to_f32(peer[c]), ps, bf16_to_f32(loc[c])));
        float acc = 0.0f;
        for (int s = 0; s < nres; ++s) {
            float* sp = sbase + (int64_t)s * dim + c;
            const float val = fmaf(*sp, ret[s], u * ww[s]);
            *sp = val;
            if (do_read) acc = fmaf(rf[s], val, acc);
        }
        if (do_read) { const float rd = bf16r(acc); sum_sq += rd * rd; }
    }
    if (!do_read) return;
    sum_sq = wave_reduce_sum(sum_sq);
    if (lane == 0) wred[warp] = sum_sq;
    w11_lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += wred[w];
    const float inv = rsqrtf(tot / (float)dim + eps);
    for (int c = tid; c < dim; c += 256) {
        float acc = 0.0f;
        for (int s = 0; s < nres; ++s) acc = fmaf(rf[s], sbase[(int64_t)s * dim + c], acc);
        dst[c] = f32_to_bf16_rn(bf16r(acc) * inv * bf16_to_f32(norm_w[c]));
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w11_moe_w1_i8_wmma_k6_rotq(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w1_trellis_ptrs, const __half* __restrict__ w1_svh, const __half* __restrict__ w2_suh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, int8_t* __restrict__ xq2_out,
    float* __restrict__ xsc2_blk_out, float* __restrict__ xsum2_blk_out,
    int32_t N, int32_t K, float clamp_scale, float inv_clamp_scale) {
    constexpr int K2 = 6, TW = 24;
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, na = *n_active;
    const int z0 = (int)blockIdx.z * 64, nz = (int)gridDim.z, nblk = N >> 7;
    const int h = lane >> 4, mr = lane & 15, sw = ((mr & 3) ^ (mr >> 2)) & 3, colb = nb * 128 + 4 * lane;
    __shared__ int32_t sh_pairs[64];
    __shared__ __align__(16) union { struct { uint32_t tw[2][8][2 * TW]; int8_t a[2][64 * 32]; } main; float epi[16 * 128]; } smem;
    const int nkt = K >> 4, nks = (nkt + 1) >> 1;
    const long long stride_k = (long long)(N >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ai = (int)blockIdx.y; ai < na; ai += (int)gridDim.y) {
        const int e = active_experts[ai], cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
        if (T == nullptr) {
            for (int m0 = z0; m0 < cnt; m0 += nz * 64) {
                const int rem = min(64, cnt - m0);
                for (int m = 0; m < rem; ++m) {
                    const int pair = sorted_pairs[off + m0 + m];
                    if (tid < 128) xq2_out[(long long)pair * N + nb * 128 + tid] = 0;
                    if (tid == 0) { xsc2_blk_out[(long long)pair * nblk + nb] = 1.0f; xsum2_blk_out[(long long)pair * nblk + nb] = 0.0f; }
                }
            }
            continue;
        }
        float suh[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) suh[j] = (w2_suh != nullptr) ? __half2float(w2_suh[(long long)e * N + colb + j]) : 1.0f;
        const uint32_t* Tb = T + (long long)(nb * 8) * TW;
        for (int m0 = z0; m0 < cnt; m0 += nz * 64) {
            const int rem = min(64, cnt - m0), nm = (rem + 15) >> 4;
            if (tid < 64) sh_pairs[tid] = (tid < rem) ? sorted_pairs[off + m0 + tid] : -1;
            __syncthreads();
            i32x8 acc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) acc[m] = i32x8{0, 0, 0, 0, 0, 0, 0, 0};
            auto load_x = [&](int ks, int buf) {
                const int row = tid >> 2, c = tid & 3, kt = ks * 2 + (c >> 1), pair = sh_pairs[row];
                uint2 v = make_uint2(0u, 0u);
                if (pair >= 0 && kt < nkt) v = *reinterpret_cast<const uint2*>(xq + (size_t)pair * K + ks * 32 + c * 8);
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
                    const uint4 v = (kt < nkt) ? w11_nt_u4(tp + u * 4) : make_uint4(0u, 0u, 0u, 0u);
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
                    const int pair = sh_pairs[ml];
                    float v[4] = {smem.epi[rr * 128 + 4 * lane], smem.epi[rr * 128 + 4 * lane + 1], smem.epi[rr * 128 + 4 * lane + 2], smem.epi[rr * 128 + 4 * lane + 3]};
                    fwht128(v, lane);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[(long long)e * N + colb + j]) : 1.0f;
                        v[j] = clamped_relu2(v[j] * kHadScale * sv, clamp_scale, inv_clamp_scale) * suh[j];
                    }
                    fwht128(v, lane);
                    float amax = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { v[j] *= kHadScale; amax = fmaxf(amax, fabsf(v[j])); }
                    amax = w11_wave_max(amax);
                    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 1.0f, inv = 1.0f / sc;
                    int qsum = 0; uint32_t packed = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int q = __float2int_rn(v[j] * inv);
                        qsum += q; packed |= (uint32_t)(uint8_t)(int8_t)q << (8 * j);
                    }
                    qsum = wave_reduce_sum_i32(qsum);
                    *reinterpret_cast<uint32_t*>(xq2_out + (long long)pair * N + colb) = packed;
                    if (lane == 0) { xsc2_blk_out[(long long)pair * nblk + nb] = sc; xsum2_blk_out[(long long)pair * nblk + nb] = (float)qsum; }
                }
                __syncthreads();
            }
        }
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w11_moe_w2_i8_wmma_k7_blk128(
    const int8_t* __restrict__ xq, const float* __restrict__ x_scale, const float* __restrict__ x_sum,
    const uint64_t* __restrict__ w2_trellis_ptrs, const __half* __restrict__ w2_svh,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ n_active,
    const int32_t* __restrict__ expert_offsets, const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ sorted_pairs, const float* __restrict__ top_weights,
    float* __restrict__ partial_f32, int32_t K_latent, int32_t N_inter) {
    constexpr int K2 = 7, TW = 28;
    const int nb = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, na = *n_active;
    const int z0 = (int)blockIdx.z * 64, nz = (int)gridDim.z;
    const int h = lane >> 4, mr = lane & 15, sw = ((mr & 3) ^ (mr >> 2)) & 3, colb = nb * 128 + 4 * lane;
    __shared__ int32_t sh_pairs[64];
    __shared__ float sh_sc[64], sh_qs[64];
    __shared__ __align__(16) union { struct { uint32_t tw[2][8][2 * TW]; int8_t a[2][64 * 32]; } main; float epi[16 * 128]; } smem;
    const int nkt = N_inter >> 4, nks = nkt >> 1, nkb = N_inter >> 7;
    const long long stride_k = (long long)(K_latent >> 4) * TW;
    const ml5_mul24::Mul24Win<K2> win(lane);
    for (int ai = (int)blockIdx.y; ai < na; ai += (int)gridDim.y) {
        const int e = active_experts[ai], cnt = expert_counts[e], off = expert_offsets[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (T == nullptr) {
            for (int m0 = 0; m0 < cnt; ++m0) {
                const int pair = sorted_pairs[off + m0];
                if (tid < 128) partial_f32[(long long)pair * K_latent + nb * 128 + tid] = 0.0f;
            }
            continue;
        }
        const uint32_t* Tb = T + (long long)(nb * 8) * TW;
        for (int m0 = z0; m0 < cnt; m0 += nz * 64) {
            const int rem = min(64, cnt - m0), nm = (rem + 15) >> 4;
            if (tid < 64) sh_pairs[tid] = (tid < rem) ? sorted_pairs[off + m0 + tid] : -1;
            __syncthreads();
            f32x8 acc_f[4]; i32x8 blk_acc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) { acc_f[m] = w11_z(); blk_acc[m] = i32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
            auto load_x = [&](int ks, int buf) {
                const int row = tid >> 2, c = tid & 3, kt = ks * 2 + (c >> 1), pair = sh_pairs[row];
                uint2 v = make_uint2(0u, 0u);
                if (pair >= 0 && kt < nkt) v = *reinterpret_cast<const uint2*>(xq + (size_t)pair * N_inter + ks * 32 + c * 8);
                const int p = c ^ (((row & 3) ^ ((row >> 2) & 3)) & 3);
                *reinterpret_cast<uint2*>(smem.main.a[buf] + row * 32 + p * 8) = v;
            };
            if (nks > 0) load_x(0, 0);
            __syncthreads();
            for (int ks = 0; ks < nks; ++ks) {
                const int buf = ks & 1, kt0 = ks * 2;
                if (ks + 1 < nks) load_x(ks + 1, buf ^ 1);
                if ((ks & 3) == 0) {
                    const int kb = ks >> 2;
                    if (tid < 64) {
                        const int pair = sh_pairs[tid];
                        sh_sc[tid] = (pair >= 0) ? x_scale[(long long)pair * nkb + kb] : 0.0f;
                        sh_qs[tid] = (pair >= 0) ? x_sum[(long long)pair * nkb + kb] : 0.0f;
                    }
                }
                if (lane < 2 * K2) {
                    const int tile = (lane >= K2) ? 1 : 0, kt = kt0 + tile, u = lane - tile * K2;
                    const uint32_t* tp = Tb + (long long)kt * stride_k + (long long)wave * TW;
                    const uint4 v = (kt < nkt) ? w11_nt_u4(tp + u * 4) : make_uint4(0u, 0u, 0u, 0u);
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
                        blk_acc[m] = wmma_i8(i32x2{(int)r1.x, (int)r1.y}, b1, wmma_i8(i32x2{(int)r0.x, (int)r0.y}, b0, blk_acc[m]));
                    }
                }
                if ((ks & 3) == 3) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        if (m < nm) {
                            const int base_ml = m * 16 + 8 * h;
#pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const int ml = base_ml + e;
                                const float sc = sh_sc[ml], qs = sh_qs[ml];
                                acc_f[m][e] += fmaf(kMul24Scale * sc, (float)blk_acc[m][e], kMul24Bias * (sc * qs));
                                blk_acc[m][e] = 0;
                            }
                        }
                    }
                }
                __syncthreads();
            }
            const int col = wave * 16 + mr;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m >= nm) break;
#pragma unroll
                for (int rr = 0; rr < 8; ++rr) {
                    const int ml = m * 16 + 8 * h + rr;
                    smem.epi[(8 * h + rr) * 128 + col] = (ml < rem) ? acc_f[m][rr] : 0.0f;
                }
                __syncthreads();
                for (int rr = wave; rr < 16; rr += 8) {
                    const int ml = m * 16 + rr;
                    if (ml >= rem) continue;
                    const int pair = sh_pairs[ml];
                    float v[4] = {smem.epi[rr * 128 + 4 * lane], smem.epi[rr * 128 + 4 * lane + 1], smem.epi[rr * 128 + 4 * lane + 2], smem.epi[rr * 128 + 4 * lane + 3]};
                    fwht128(v, lane);
                    const float wt = top_weights[pair];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float sv = (w2_svh != nullptr) ? __half2float(w2_svh[(long long)e * K_latent + colb + j]) : 1.0f;
                        partial_f32[(long long)pair * K_latent + colb + j] = wt * v[j] * kHadScale * sv;
                    }
                }
                __syncthreads();
            }
        }
    }
}
__global__ void __launch_bounds__(256) tf_ml5_w11_bf16_gemm_wmma(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ X, void* __restrict__ Y,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 128;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, koff = 8 * (lane >> 4), mr = lane & 15;
    __shared__ __align__(16) uint16_t sh_x[2][128 * 40], sh_w[2][64 * 40];
    const int nks = (K + 31) >> 5;
    f32x8 acc[4] = {w11_z(), w11_z(), w11_z(), w11_z()};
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
            v = w11_nt_u4(W + (int64_t)(n0 + row) * K + kbase + ch * 8);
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
            const w11_bf8 a8 = __builtin_bit_cast(w11_bf8, *reinterpret_cast<const uint4*>(sh_x[buf] + arow * 40 + ko));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const w11_bf8 b8 = __builtin_bit_cast(w11_bf8, *reinterpret_cast<const uint4*>(sh_w[buf] + (nt * 16 + mr) * 40 + ko));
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
__global__ void __launch_bounds__(128, 3) tf_ml5_w11_sparse_mqa_prefill_fp8_wmma(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale, const int32_t* __restrict__ topk_indices,
    uint16_t* __restrict__ out, int32_t start_pos, int32_t rows, int32_t n_heads, int32_t head_dim, int32_t topk,
    float scale) {
    const int r = blockIdx.x, h0 = blockIdx.y * 8;
    if (r >= rows || h0 >= n_heads) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4), nh_blk = min(8, n_heads - h0);
    __shared__ uint16_t sh_lut[256];
    __shared__ __align__(16) uint16_t sh_Q[8 * 264], sh_P[8 * 16];
    __shared__ __align__(16) W11MqaKv sh_kv;
    __shared__ float sh_red[4 * 128], sh_ks[16], sh_vs[16], sh_m[8], sh_l[8], sh_alpha[8];
    __shared__ int32_t sh_kp[16];
    sh_lut[tid] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)tid)); sh_lut[tid + 128] = f32_to_bf16_rn(fp8_e4m3_to_f32((uint8_t)(tid + 128)));
    if (tid < 8) { sh_m[tid] = -1e30f; sh_l[tid] = 0.0f; sh_alpha[tid] = 1.0f; }
    const int32_t seq_len = start_pos + r + 1;
    const int32_t* tk_row = topk_indices ? (topk_indices + (int64_t)r * topk) : nullptr;
    const bool use_tk = (seq_len > topk && tk_row != nullptr);
    const int32_t limit = use_tk ? topk : seq_len;
    const uint16_t* qbase = q + ((int64_t)r * n_heads + h0) * head_dim;
    for (int i = tid; i < 256; i += 128) {
        const int row = i >> 5, c = i & 31;
        const uint4 v = (row < nh_blk) ? *reinterpret_cast<const uint4*>(qbase + row * head_dim + c * 8) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sh_Q + row * 264 + c * 8) = v;
    }
    f32x8 acc[4] = {w11_z(), w11_z(), w11_z(), w11_z()};
    __syncthreads();
#pragma unroll 1
    for (int p0 = 0; p0 < limit; p0 += 16) {
        if (tid < 16) {
            const int idx = p0 + tid;
            int32_t kp = (idx < limit) ? (use_tk ? tk_row[idx] : idx) : -1;
            if (kp < 0 || kp >= seq_len) kp = -1;
            sh_kp[tid] = kp; sh_ks[tid] = (kp >= 0) ? k_scale[kp] : 0.0f; sh_vs[tid] = (kp >= 0) ? v_scale[kp] : 0.0f;
        }
        __syncthreads();
#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128, j = idx >> 4, c16 = idx & 15, kp = sh_kp[j];
            const uint4 raw = (kp >= 0) ? *reinterpret_cast<const uint4*>(k_cache + (int64_t)kp * head_dim + c16 * 16) : make_uint4(0u, 0u, 0u, 0u);
            w11_deq16_row(raw, sh_lut, sh_kv.K + j * 264 + c16 * 16);
        }
        __syncthreads();
        {
            const f32x8 s = w11_wmma8(sh_Q, 264, sh_kv.K, 264, 0, wave * 64, 64, lane, w11_z());
            if (koff == 0) {
                const int col = lane & 15;
#pragma unroll
                for (int e = 0; e < 8; ++e) sh_red[wave * 128 + e * 16 + col] = s[e];
            }
        }
        __syncthreads();
        float sv = (sh_red[tid] + sh_red[128 + tid]) + (sh_red[256 + tid] + sh_red[384 + tid]);
#pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128, tok = idx >> 4, c16 = idx & 15, kp = sh_kp[tok];
            const uint4 raw = (kp >= 0) ? *reinterpret_cast<const uint4*>(v_cache + (int64_t)kp * head_dim + c16 * 16) : make_uint4(0u, 0u, 0u, 0u);
            w11_deq16_t(raw, sh_lut, sh_kv.VT + (c16 * 16) * 24 + tok);
        }
        const int h = tid >> 4, j = tid & 15;
        const bool valid = (sh_kp[j] >= 0);
        sv = valid ? (sv * sh_ks[j] * (scale * 1.4426950408889634f)) : -1e30f;
        float mt = sv;
#pragma unroll 1
        for (int off = 1; off <= 8; off <<= 1) mt = fmaxf(mt, __shfl_xor(mt, off, 32));
        const float m_old = sh_m[h], m_new = fmaxf(m_old, mt);
        const float alpha = exp2f(m_old - m_new), p = valid ? exp2f(sv - m_new) : 0.0f;
        float ps = p;
#pragma unroll 1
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
        for (int nt = 0; nt < 4; ++nt) acc[nt] = w11_wmma8(sh_P, 16, sh_kv.VT, 24, wave * 64 + nt * 16, 0, 16, lane, acc[nt]);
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
}  // extern "C"
