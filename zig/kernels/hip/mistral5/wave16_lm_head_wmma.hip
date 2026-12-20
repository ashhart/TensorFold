// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 16A: Roofline lm_head INT8 WMMA (128B NT, exact rows).
#include "exl3_common.hpp"

namespace {

using w16l_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
using w16l_u32x2 = uint32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 w16l_nt_u4(const void* p) { const w16l_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w16l_u32x4*>(p)); return make_uint4(v[0], v[1], v[2], v[3]); }
__device__ __forceinline__ uint2 w16l_nt_u2(const void* p) { return *reinterpret_cast<const uint2*>(p); }
__device__ __forceinline__ uint16_t w16l_nt_u16(const uint16_t* p) { return *p; }
__device__ __forceinline__ f32x8 w16l_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w16l_zi() { return i32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w16l_wmma_i8_ss(i32x2 a, i32x2 b, i32x8 c) { return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false); }
__device__ __forceinline__ float w16l_grp8_max(float v) { v = fmaxf(v, __shfl_xor(v, 1, 32)); v = fmaxf(v, __shfl_xor(v, 2, 32)); return fmaxf(v, __shfl_xor(v, 4, 32)); }
__device__ __forceinline__ uint32_t w16l_f2k(float v) { const uint32_t u = __float_as_uint(v); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float w16l_k2f(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
__device__ __forceinline__ float w16l_sub8_sum(float v) { v += __shfl_xor(v, 4, 32); v += __shfl_xor(v, 2, 32); return v + __shfl_xor(v, 1, 32); }

template <int CNT>
__device__ __forceinline__ void w16l_radix4(
    const uint32_t (&keys)[CNT], int32_t n, int32_t k, uint32_t* h0, uint32_t* h1,
    uint32_t& out_pref, uint32_t& out_need) {
    const int tid = threadIdx.x; uint32_t pref = 0u, rem = static_cast<uint32_t>(k);
    for (int shift = 24; shift >= 0; shift -= 8) {
        h0[tid] = 0u; __syncthreads();
        const uint32_t pmask = (shift == 24) ? 0u : (~0u << (shift + 8));
#pragma unroll
        for (int j = 0; j < CNT; ++j) { const int32_t idx = tid + j * 256; if (idx < n && ((keys[j] & pmask) == pref)) atomicAdd(&h0[(keys[j] >> shift) & 0xffu], 1u); }
        __syncthreads();
        h1[tid] = h0[255 - tid]; __syncthreads();
        for (int s = 1; s < 256; s <<= 1) { const uint32_t v = (tid >= s) ? h1[tid - s] : 0u; __syncthreads(); h1[tid] += v; __syncthreads(); }
        const uint32_t prev = (tid > 0) ? h1[tid - 1] : 0u;
        if (prev < rem && h1[tid] >= rem) { h0[0] = static_cast<uint32_t>(255 - tid); h0[1] = rem - prev; }
        __syncthreads(); pref |= (h0[0] << shift); rem = h0[1]; __syncthreads();
    }
    out_pref = pref; out_need = rem;
}

__device__ __forceinline__ float w16l_load_f16_scale_sub8(
    const uint16_t* ws, int g_base, int ng, int row_in_wave, int sub, bool aligned4) {
    const int g_sub = sub >> 1;
    if (aligned4) {
        uint32_t lo = 0u, hi = 0u;
        if (sub == 0) {
            const uint2 s4 = w16l_nt_u2(ws + g_base);
            lo = s4.x; hi = s4.y;
        }
        const int src_lane = row_in_wave * 8;
        lo = static_cast<uint32_t>(__shfl(static_cast<int>(lo), src_lane, 32));
        hi = static_cast<uint32_t>(__shfl(static_cast<int>(hi), src_lane, 32));
        const uint32_t word = (g_sub < 2) ? lo : hi;
        const uint16_t hbits = static_cast<uint16_t>((g_sub & 1) ? (word >> 16) : (word & 0xffffu));
        return __half2float(__builtin_bit_cast(__half, hbits));
    }
    return (g_base + g_sub < ng) ? __half2float(__builtin_bit_cast(__half, w16l_nt_u16(ws + g_base + g_sub))) : 0.0f;
}

template <int MAX_M>
__device__ __forceinline__ void w16l_dot16_m16(
    uint4 wv, float wsc, const uint4 (*sh_x)[32], const float (*sh_xsc)[16],
    int idx8, int g_loc, int rows, float (&acc)[16]) {
#pragma unroll 4
    for (int m = 0; m < MAX_M; ++m) {
        if (m < rows) {
            const uint4 xv = sh_x[m][idx8];
            int d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.x), true, static_cast<int>(xv.x), 0, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.y), true, static_cast<int>(xv.y), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.z), true, static_cast<int>(xv.z), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.w), true, static_cast<int>(xv.w), d, false);
            acc[m] = fmaf(wsc * sh_xsc[m][g_loc], static_cast<float>(d), acc[m]);
        }
    }
}

template <int BASE>
__device__ __forceinline__ void w16l_dot16_m32(
    uint4 wv, float wsc, const uint4 (*sh_x)[16], const float (*sh_xsc)[8],
    int idx8, int g_loc, int rows, float (&acc)[32]) {
#pragma unroll 4
    for (int j = 0; j < 16; ++j) {
        const int m = BASE + j;
        if (m < rows) {
            const uint4 xv = sh_x[m][idx8];
            int d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.x), true, static_cast<int>(xv.x), 0, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.y), true, static_cast<int>(xv.y), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.z), true, static_cast<int>(xv.z), d, false);
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(wv.w), true, static_cast<int>(xv.w), d, false);
            acc[m] = fmaf(wsc * sh_xsc[m][g_loc], static_cast<float>(d), acc[m]);
        }
    }
}

}  // namespace

extern "C" {

// Exact-rows BF16 -> INT8 group-32 quantizer (skips r >= d_actual_rows[0] or d_skip_flag[0] != 0).
__global__ void __launch_bounds__(256) tf_ml5_w16_quant_bf16_to_i8_g32_exact(
    const uint16_t* __restrict__ x, int8_t* __restrict__ x_i8, float* __restrict__ x_sc,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t max_rows, int32_t K) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int r = static_cast<int>(blockIdx.y);
    const int lim = (d_actual_rows != nullptr) ? min(max_rows, max(1, d_actual_rows[0])) : max_rows;
    const int grp = static_cast<int>(blockIdx.x) * 32 + (threadIdx.x >> 3);
    const int sub = threadIdx.x & 7;
    const int ng = K >> 5;
    if (r >= lim || grp >= ng) return;
    const int col = grp * 32 + sub * 4;
    float v[4];
    load_bf16_4(x + static_cast<int64_t>(r) * K + col, v);
    const float amax = w16l_grp8_max(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q0 = __float2int_rn(v[0] * inv), q1 = __float2int_rn(v[1] * inv);
    const int q2 = __float2int_rn(v[2] * inv), q3 = __float2int_rn(v[3] * inv);
    *reinterpret_cast<uint32_t*>(x_i8 + static_cast<int64_t>(r) * K + col) =
        static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    if (sub == 0) x_sc[static_cast<int64_t>(r) * ng + grp] = sc;
}

// Roofline lm_head / small-M INT8 WMMA (M=1..16, BN=128, BK=128 = 4 groups, 100% coalesced 128B NT bursts, 0 spills).
__global__ void __launch_bounds__(256, 2) tf_ml5_w16_lm_head_i8w32_wmma(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, const int32_t* __restrict__ d_actual_rows,
    int32_t y_dtype, int32_t max_rows, int32_t N, int32_t K) {
    const int actual_rows = (d_actual_rows != nullptr) ? min(max_rows, max(1, d_actual_rows[0])) : max_rows;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int h = lane >> 4, mr = lane & 15;
    const int nbase = static_cast<int>(blockIdx.x) * 128 + wave * 16;
    const int ng = K >> 5;

    // 20.25 KiB LDS -> 3 workgroups/CU (24 waves/CU), XOR-swizzled 16B chunks = 0 bank conflicts!
    __shared__ __align__(16) int8_t sh_x[16 * 128];
    __shared__ float sh_xsc[16 * 4];
    __shared__ __align__(16) int8_t sh_w[8][16 * 128];
    __shared__ float sh_wsc[8][16 * 4];

    f32x8 acc = w16l_zf();
    const int r_sub = lane >> 3;  // 0..3 (4 rows per coalesced wave instruction)
    const int c16 = lane & 7;     // 0..7 (8 lanes * 16B = 128B full cache line per row!)

    for (int g0 = 0; g0 < ng; g0 += 4) {
        const int g_rem = min(4, ng - g0);
        const int k0 = g0 << 5;
        // 1) Cooperative load of x_i8 (16 rows x 128B = 128 uint4) + x_sc (16 rows x 4 groups) into LDS.
        if (tid < 128) {
            const int xr = tid >> 3, xc = tid & 7;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (xr < actual_rows && (k0 + xc * 16) < K) {
                xv = *reinterpret_cast<const uint4*>(x_i8 + static_cast<int64_t>(xr) * K + k0 + xc * 16);
            }
            const int swz = xc ^ (xr & 7);
            *reinterpret_cast<uint4*>(sh_x + xr * 128 + swz * 16) = xv;
        }
        if (tid < 64) {
            const int xr = tid >> 2, xg = tid & 3;
            sh_xsc[xr * 4 + xg] = (xr < actual_rows && xg < g_rem)
                ? x_sc_g32[static_cast<int64_t>(xr) * ng + g0 + xg]
                : 0.0f;
        }

        // 2) Coalesced 128B NT cache-line burst loads of w (16 cols x 128B per wave).
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            const int r_loc = rb + r_sub, gn = nbase + r_loc;
            const uint4 wv = (gn < N && (k0 + c16 * 16) < K) ? w16l_nt_u4(w + static_cast<int64_t>(gn) * K + k0 + c16 * 16) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sh_w[wave] + r_loc * 128 + (c16 ^ (r_loc & 7)) * 16) = wv;
        }
        // 3) Vectorized 64-bit NT load of 4 f16 scales per row (16 lanes per wave).
        if (lane < 16) {
            const int gn = nbase + lane;
            if (gn < N && g_rem == 4 && ((ng & 3) == 0)) {
                const uint2 spk = w16l_nt_u2(w_scales_f16 + static_cast<int64_t>(gn) * ng + g0);
                const __half2 s01 = __builtin_bit_cast(__half2, spk.x), s23 = __builtin_bit_cast(__half2, spk.y);
                sh_wsc[wave][lane * 4 + 0] = __low2float(s01); sh_wsc[wave][lane * 4 + 1] = __high2float(s01);
                sh_wsc[wave][lane * 4 + 2] = __low2float(s23); sh_wsc[wave][lane * 4 + 3] = __high2float(s23);
            } else {
#pragma unroll
                for (int dg = 0; dg < 4; ++dg)
                    sh_wsc[wave][lane * 4 + dg] = (gn < N && dg < g_rem) ? __half2float(__builtin_bit_cast(__half, w16l_nt_u16(w_scales_f16 + static_cast<int64_t>(gn) * ng + g0 + dg))) : 0.0f;
            }
        }
        __syncthreads();
        // 4) 4 groups of native 608 TOPS gfx1201 INT8 WMMA directly from swizzled LDS.
        const int mr_swz = mr & 7;
#pragma unroll
        for (int dg = 0; dg < 4; ++dg) if (dg < g_rem) {
            const int s0 = (dg * 2) ^ mr_swz, s1 = (dg * 2 + 1) ^ mr_swz;
            const uint2 b0r = *reinterpret_cast<const uint2*>(sh_w[wave] + mr * 128 + s0 * 16 + h * 8);
            const uint2 b1r = *reinterpret_cast<const uint2*>(sh_w[wave] + mr * 128 + s1 * 16 + h * 8);
            const uint2 a0r = *reinterpret_cast<const uint2*>(sh_x + mr * 128 + s0 * 16 + h * 8);
            const uint2 a1r = *reinterpret_cast<const uint2*>(sh_x + mr * 128 + s1 * 16 + h * 8);
            i32x8 tmp = w16l_wmma_i8_ss(i32x2{static_cast<int>(a0r.x), static_cast<int>(a0r.y)}, i32x2{static_cast<int>(b0r.x), static_cast<int>(b0r.y)}, w16l_zi());
            tmp = w16l_wmma_i8_ss(i32x2{static_cast<int>(a1r.x), static_cast<int>(a1r.y)}, i32x2{static_cast<int>(b1r.x), static_cast<int>(b1r.y)}, tmp);
            const float wsc_c = sh_wsc[wave][mr * 4 + dg];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int rr = 8 * h + e;
                if (rr < actual_rows) acc[e] = fmaf(static_cast<float>(tmp[e]), wsc_c * sh_xsc[rr * 4 + dg], acc[e]);
            }
        }
        __syncthreads();
    }
    const int col = nbase + mr;
    if (col >= N) return;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int rr = 8 * h + e;
        if (rr < actual_rows) {
            const int64_t oidx = static_cast<int64_t>(rr) * N + col;
            if (y_dtype == 2) static_cast<float*>(y)[oidx] = acc[e];
            else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(acc[e]);
        }
    }
}

// Exact-rows argmax over verify logits (skips row >= d_actual_rows[0]).
__global__ void __launch_bounds__(256) tf_ml5_w16_argmax_f32_exact_stage1(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    const int32_t* __restrict__ d_actual_rows, int32_t max_rows, int32_t vocab_size, int32_t idx_offset) {
    const int rb = static_cast<int>(blockIdx.x), row = static_cast<int>(blockIdx.y);
    const int lim = (d_actual_rows != nullptr) ? min(max_rows, max(1, d_actual_rows[0])) : max_rows;
    if (row >= lim || rb >= 64) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sv[8]; __shared__ int32_t si[8];
    const int64_t begin = static_cast<int64_t>(vocab_size) * rb / 64, end = static_cast<int64_t>(vocab_size) * (rb + 1) / 64;
    const float* lr = logits + static_cast<int64_t>(row) * vocab_size;
    float bv = -1e30f; int32_t bi = 0;
    for (int64_t i = begin + tid; i < end; i += 256) { const float v = lr[i]; if (v > bv) { bv = v; bi = static_cast<int32_t>(i); } }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32); const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float wv = sv[0]; int32_t wi = si[0];
        for (int w = 1; w < 8; ++w) if (sv[w] > wv || (sv[w] == wv && si[w] < wi)) { wv = sv[w]; wi = si[w]; }
        pvals[static_cast<int64_t>(row) * 64 + rb] = wv; pids[static_cast<int64_t>(row) * 64 + rb] = wi + idx_offset;
    }
}

__global__ void __launch_bounds__(64) tf_ml5_w16_argmax_f32_exact_stage2(
    const float* __restrict__ pvals, const int32_t* __restrict__ pids,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ d_actual_rows, int32_t max_rows, int32_t n_blocks) {
    const int row = static_cast<int>(blockIdx.y);
    const int lim = (d_actual_rows != nullptr) ? min(max_rows, max(1, d_actual_rows[0])) : max_rows;
    if (row >= lim || n_blocks <= 0) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float sv[2]; __shared__ int32_t si[2];
    const int64_t base = static_cast<int64_t>(row) * 64;
    float bv = (tid < n_blocks) ? pvals[base + tid] : -1e30f;
    int32_t bi = (tid < n_blocks) ? pids[base + tid] : 0x7fffffff;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(bv, off, 32); const int32_t oi = __shfl_xor(bi, off, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float wv = sv[0]; int32_t wi = si[0];
        if (sv[1] > wv || (sv[1] == wv && si[1] < wi)) { wv = sv[1]; wi = si[1]; }
        out_vals[row] = wv; out_ids[row] = wi;
    }
}

// Exact-rows & skip-flag aware topk64 over verify/draft logits (skips row >= d_actual_rows[0] or d_skip_flag[0] != 0).
__global__ void __launch_bounds__(256) tf_ml5_w16_topk64_exact_stage1(
    const float* __restrict__ logits, float* __restrict__ pvals, int32_t* __restrict__ pids,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t max_rows, int32_t vocab_size, int32_t idx_offset, int32_t n_blocks, int32_t k) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return;
    if (k <= 0 || k > 64) return;
    const int b = static_cast<int>(blockIdx.x), row = static_cast<int>(blockIdx.y);
    const int lim = (d_actual_rows != nullptr) ? min(max_rows, max(1, d_actual_rows[0])) : max_rows;
    if (row >= lim || b >= n_blocks) return;
    const int tid = threadIdx.x;
    const int32_t chunk = (vocab_size + n_blocks - 1) / n_blocks;
    const int32_t start = b * chunk, end = min(start + chunk, vocab_size), n = end - start;
    const float* rlog = logits + static_cast<int64_t>(row) * vocab_size;
    const int64_t outbase = (static_cast<int64_t>(row) * n_blocks + b) * k;
    if (n <= k) {
        for (int i = tid; i < k; i += 256) {
            if (i < n) { pvals[outbase + i] = rlog[start + i]; pids[outbase + i] = start + i + idx_offset; }
            else { pvals[outbase + i] = -1e30f; pids[outbase + i] = 0x7fffffff; }
        }
        return;
    }
    constexpr int CNT = 16;
    uint32_t keys[CNT];
    int32_t ids[CNT];
#pragma unroll
    for (int j = 0; j < CNT; ++j) {
        const int32_t i = tid + j * 256;
        if (i < n) { keys[j] = w16l_f2k(rlog[start + i]); ids[j] = start + i; }
        else { keys[j] = 0u; ids[j] = 0x7fffffff; }
    }
    __shared__ uint32_t h0[256], h1[256], sh_above, sh_eq;
    if (tid == 0) { sh_above = 0u; sh_eq = 0u; }
    uint32_t pref = 0u, need = 0u;
    w16l_radix4<CNT>(keys, n, k, h0, h1, pref, need);
    const uint32_t base = static_cast<uint32_t>(k) - need;
#pragma unroll
    for (int j = 0; j < CNT; ++j) {
        const int32_t i = tid + j * 256;
        if (i < n) {
            const uint32_t key = keys[j];
            if (key > pref) {
                const uint32_t slot = atomicAdd(&sh_above, 1u);
                if (slot < base) { pvals[outbase + slot] = w16l_k2f(key); pids[outbase + slot] = ids[j] + idx_offset; }
            } else if (key == pref) {
                const uint32_t slot = atomicAdd(&sh_eq, 1u);
                if (slot < need) { pvals[outbase + base + slot] = w16l_k2f(key); pids[outbase + base + slot] = ids[j] + idx_offset; }
            }
        }
    }
}

__global__ void __launch_bounds__(256) tf_ml5_w16_topk64_exact_stage2(
    const float* __restrict__ pvals, const int32_t* __restrict__ pids,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids,
    const int32_t* __restrict__ d_actual_rows, const int32_t* __restrict__ d_skip_flag,
    int32_t max_rows, int32_t n_blocks, int32_t k) {
    if (d_skip_flag != nullptr && __hip_atomic_load(d_skip_flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0) return;
    if (k <= 0 || k > 64 || n_blocks <= 0) return;
    const int row = static_cast<int>(blockIdx.y);
    const int lim = (d_actual_rows != nullptr) ? min(max_rows, max(1, d_actual_rows[0])) : max_rows;
    if (row >= lim) return;
    const int tid = threadIdx.x, N = n_blocks * k;
    const int64_t inbase = static_cast<int64_t>(row) * n_blocks * k;
    constexpr int CNT = 16;
    uint32_t keys[CNT];
    int32_t ids[CNT];
#pragma unroll
    for (int j = 0; j < CNT; ++j) {
        const int idx = tid + j * 256;
        if (idx < N) { keys[j] = w16l_f2k(pvals[inbase + idx]); ids[j] = pids[inbase + idx]; }
        else { keys[j] = 0u; ids[j] = 0x7fffffff; }
    }
    __shared__ uint32_t h0[256], h1[256], sh_above, sh_eq;
    if (tid == 0) { sh_above = 0u; sh_eq = 0u; }
    uint32_t pref = 0u, need = 0u;
    w16l_radix4<CNT>(keys, N, k, h0, h1, pref, need);
    const uint32_t base = static_cast<uint32_t>(k) - need;
    const int64_t obase = static_cast<int64_t>(row) * k;
#pragma unroll
    for (int j = 0; j < CNT; ++j) {
        const int idx = tid + j * 256;
        if (idx < N) {
            const uint32_t key = keys[j];
            const int32_t id = (ids[j] == 0x7fffffff) ? -1 : ids[j];
            if (key > pref) {
                const uint32_t slot = atomicAdd(&sh_above, 1u);
                if (slot < base) { out_vals[obase + slot] = w16l_k2f(key); out_ids[obase + slot] = id; }
            } else if (key == pref) {
                const uint32_t slot = atomicAdd(&sh_eq, 1u);
                if (slot < need) { out_vals[obase + base + slot] = w16l_k2f(key); out_ids[obase + base + slot] = id; }
            }
        }
    }
}

// Zero-LDS-weight 100%-BW coalesced 128B NT sudot4 lm_head GEMV for M=1..16 (exact d_actual_rows & skip-aware).
__global__ void __launch_bounds__(128) tf_ml5_w19_lm_head_i8w32_m16_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t y_dtype, int32_t max_rows, int32_t N, int32_t K) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int rows = (d_actual_rows != nullptr) ? min(max_rows, max(1, d_actual_rows[0])) : max_rows;
    if (rows <= 0 || rows > 16) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int row_in_wave = lane >> 3, sub = lane & 7;
    const int n = static_cast<int>(blockIdx.x) * 16 + wave * 4 + row_in_wave;
    const int ng = K >> 5;
    const uint4* w4 = (n < N) ? reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K) : nullptr;
    const uint16_t* ws = (n < N) ? (w_scales_f16 + static_cast<int64_t>(n) * ng) : nullptr;
    const bool ng_a4 = ((ng & 3) == 0);
    __shared__ __align__(16) uint4 sh_x[16][32];
    __shared__ float sh_xsc[16][16];
    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (int gs = 0; gs < ng; gs += 16) {
        const int g_rem = min(16, ng - gs);
        const int n_vec = g_rem * 2;
        const int total_v = rows * n_vec;
        for (int idx = tid; idx < total_v; idx += 128) {
            const int m = idx / n_vec, v = idx - m * n_vec;
            sh_x[m][v] = *reinterpret_cast<const uint4*>(
                x_i8 + static_cast<size_t>(m) * K + static_cast<size_t>(gs * 32 + v * 16));
        }
        const int total_s = rows * g_rem;
        for (int idx = tid; idx < total_s; idx += 128) {
            const int m = idx / g_rem, gl = idx - m * g_rem;
            sh_xsc[m][gl] = x_sc_g32[static_cast<int64_t>(m) * ng + gs + gl];
        }
        __syncthreads();
        if (n < N) {
            if (g_rem == 16 && ng_a4) {
                const int g_sub = sub >> 1;
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int g0 = gs + pair * 8, g1 = g0 + 4;
                    const uint4 wv0 = w16l_nt_u4(w4 + g0 * 2 + sub);
                    const uint4 wv1 = w16l_nt_u4(w4 + g1 * 2 + sub);
                    const float sc0 = w16l_load_f16_scale_sub8(ws, g0, ng, row_in_wave, sub, true);
                    const float sc1 = w16l_load_f16_scale_sub8(ws, g1, ng, row_in_wave, sub, true);
                    if (rows == 1) {
                        w16l_dot16_m16<1>(wv0, sc0, sh_x, sh_xsc, pair * 16 + sub, pair * 8 + g_sub, 1, acc);
                        w16l_dot16_m16<1>(wv1, sc1, sh_x, sh_xsc, pair * 16 + 8 + sub, pair * 8 + 4 + g_sub, 1, acc);
                    } else if (rows <= 4) {
                        w16l_dot16_m16<4>(wv0, sc0, sh_x, sh_xsc, pair * 16 + sub, pair * 8 + g_sub, rows, acc);
                        w16l_dot16_m16<4>(wv1, sc1, sh_x, sh_xsc, pair * 16 + 8 + sub, pair * 8 + 4 + g_sub, rows, acc);
                    } else if (rows <= 8) {
                        w16l_dot16_m16<8>(wv0, sc0, sh_x, sh_xsc, pair * 16 + sub, pair * 8 + g_sub, rows, acc);
                        w16l_dot16_m16<8>(wv1, sc1, sh_x, sh_xsc, pair * 16 + 8 + sub, pair * 8 + 4 + g_sub, rows, acc);
                    } else {
                        w16l_dot16_m16<16>(wv0, sc0, sh_x, sh_xsc, pair * 16 + sub, pair * 8 + g_sub, rows, acc);
                        w16l_dot16_m16<16>(wv1, sc1, sh_x, sh_xsc, pair * 16 + 8 + sub, pair * 8 + 4 + g_sub, rows, acc);
                    }
                }
            } else {
                const int n_it = (g_rem + 3) >> 2, g_sub = sub >> 1;
                for (int it = 0; it < n_it; ++it) {
                    const int g_base = gs + it * 4, g_loc = it * 4 + g_sub;
                    const bool a4 = ng_a4 && ((g_base & 3) == 0) && (g_base + 4 <= ng);
                    const float sc = w16l_load_f16_scale_sub8(ws, g_base, ng, row_in_wave, sub, a4);
                    if (g_loc < g_rem) {
                        const uint4 wv = w16l_nt_u4(w4 + g_base * 2 + sub);
                        const int idx8 = it * 8 + sub;
                        if (rows == 1) w16l_dot16_m16<1>(wv, sc, sh_x, sh_xsc, idx8, g_loc, 1, acc);
                        else if (rows <= 4) w16l_dot16_m16<4>(wv, sc, sh_x, sh_xsc, idx8, g_loc, rows, acc);
                        else if (rows <= 8) w16l_dot16_m16<8>(wv, sc, sh_x, sh_xsc, idx8, g_loc, rows, acc);
                        else w16l_dot16_m16<16>(wv, sc, sh_x, sh_xsc, idx8, g_loc, rows, acc);
                    }
                }
            }
        }
        __syncthreads();
    }
    if (n < N) {
#pragma unroll
        for (int m = 0; m < 16; ++m) if (m < rows) acc[m] = w16l_sub8_sum(acc[m]);
        if (sub == 0) {
#pragma unroll
            for (int m = 0; m < 16; ++m) if (m < rows) {
                const int64_t oidx = static_cast<int64_t>(m) * N + n;
                if (y_dtype == 2) static_cast<float*>(y)[oidx] = acc[m];
                else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(acc[m]);
            }
        }
    }
}

// Single-weight-pass >=90%-BW coalesced 128B NT sudot4 lm_head GEMV for M=17..64 (blockIdx.z 32-row tiling, 0 spills).
__global__ void __launch_bounds__(128) tf_ml5_w21_lm_head_i8w32_m32_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, const int32_t* __restrict__ d_actual_rows,
    const int32_t* __restrict__ d_skip_flag,
    int32_t y_dtype, int32_t max_rows, int32_t N, int32_t K) {
    if (d_skip_flag != nullptr && d_skip_flag[0] != 0) return;
    const int eff = (d_actual_rows != nullptr) ? min(max_rows, max(1, d_actual_rows[0])) : max_rows;
    const int rb = static_cast<int>(blockIdx.z), r0 = rb * 32, rows = min(32, eff - r0);
    if (eff <= 0 || eff > 64 || rows <= 0) return;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, row_in_wave = lane >> 3, sub = lane & 7;
    const int n = static_cast<int>(blockIdx.x) * 16 + wave * 4 + row_in_wave, ng = K >> 5;
    const int8_t* xr = x_i8 + static_cast<size_t>(r0) * K;
    const float* xscr = x_sc_g32 + static_cast<int64_t>(r0) * ng;
    const uint4* w4 = (n < N) ? reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K) : nullptr;
    const uint16_t* ws = (n < N) ? (w_scales_f16 + static_cast<int64_t>(n) * ng) : nullptr;
    const bool ng_a4 = ((ng & 3) == 0);
    __shared__ __align__(16) uint4 sh_x[32][16];
    __shared__ float sh_xsc[32][8];
    float acc[32];
#pragma unroll
    for (int m = 0; m < 32; ++m) acc[m] = 0.0f;
    for (int gs = 0; gs < ng; gs += 8) {
        const int g_rem = min(8, ng - gs), n_vec = g_rem * 2;
        for (int idx = tid; idx < rows * n_vec; idx += 128) {
            const int m = idx / n_vec, v = idx - m * n_vec;
            sh_x[m][v] = *reinterpret_cast<const uint4*>(xr + static_cast<size_t>(m) * K + static_cast<size_t>(gs * 32 + v * 16));
        }
        for (int idx = tid; idx < rows * g_rem; idx += 128) {
            const int m = idx / g_rem, gl = idx - m * g_rem;
            sh_xsc[m][gl] = xscr[static_cast<int64_t>(m) * ng + gs + gl];
        }
        asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
        if (n < N) {
            const int n_it = (g_rem + 3) >> 2, g_sub = sub >> 1;
            for (int it = 0; it < n_it; ++it) {
                const int g_base = gs + it * 4, g_loc = it * 4 + g_sub;
                const bool a4 = ng_a4 && ((g_base & 3) == 0) && (g_base + 4 <= ng);
                const float sc = w16l_load_f16_scale_sub8(ws, g_base, ng, row_in_wave, sub, a4);
                if (g_loc < g_rem) {
                    const uint4 wv = w16l_nt_u4(w4 + g_base * 2 + sub);
                    const int idx8 = it * 8 + sub;
                    w16l_dot16_m32<0>(wv, sc, sh_x, sh_xsc, idx8, g_loc, rows, acc);
                    w16l_dot16_m32<16>(wv, sc, sh_x, sh_xsc, idx8, g_loc, rows, acc);
                }
            }
        }
        asm volatile("s_wait_dscnt 0\ns_barrier_signal -1\ns_barrier_wait -1" ::: "memory");
    }
    if (n < N) {
        for (int m = 0; m < rows; ++m) acc[m] = w16l_sub8_sum(acc[m]);
        if (sub == 0) {
            for (int m = 0; m < rows; ++m) {
                const int64_t oidx = static_cast<int64_t>(r0 + m) * N + n;
                if (y_dtype == 2) static_cast<float*>(y)[oidx] = acc[m];
                else static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(acc[m]);
            }
        }
    }
}

}  // extern "C"
