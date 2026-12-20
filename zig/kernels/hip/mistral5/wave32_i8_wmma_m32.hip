// SPDX-License-Identifier: Apache-2.0 | Wave 32B M=9..32 i8w32 INT8 WMMA (12.5KB/8.5KB LDS, pure ds_load_b128).
#include "exl3_common.hpp"

namespace {

typedef uint32_t w32_u4v __attribute__((ext_vector_type(4)));
typedef uint32_t w32_u2v __attribute__((ext_vector_type(2)));
typedef const uint8_t __attribute__((address_space(1)))* w32_gptr;

__device__ __forceinline__ w32_gptr w32_sgpr_ptr(const void* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32));
    return reinterpret_cast<w32_gptr>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}
__device__ __forceinline__ void w32_lds_barrier() {
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
}
__device__ __forceinline__ uint4 w32_nt_u4_g(w32_gptr p) {
    const w32_u4v v = __builtin_nontemporal_load(reinterpret_cast<const w32_u4v __attribute__((address_space(1)))*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint4 w32_ld_u4_g(w32_gptr p) {
    const w32_u4v v = *reinterpret_cast<const w32_u4v __attribute__((address_space(1)))*>(p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint2 w32_ld_u2_g(w32_gptr p) {
    const w32_u2v v = *reinterpret_cast<const w32_u2v __attribute__((address_space(1)))*>(p);
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ float w32_ld_f32_g(w32_gptr p) {
    return *reinterpret_cast<const float __attribute__((address_space(1)))*>(p);
}
__device__ __forceinline__ uint16_t w32_ld_u16_g(w32_gptr p) {
    return *reinterpret_cast<const uint16_t __attribute__((address_space(1)))*>(p);
}
__device__ __forceinline__ uint4 w32_pack_bf16_8(const float* p) {
    const uint32_t w0 = f32_to_bf16_rn(p[0]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[1])) << 16);
    const uint32_t w1 = f32_to_bf16_rn(p[2]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[3])) << 16);
    const uint32_t w2 = f32_to_bf16_rn(p[4]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[5])) << 16);
    const uint32_t w3 = f32_to_bf16_rn(p[6]) | (static_cast<uint32_t>(f32_to_bf16_rn(p[7])) << 16);
    return make_uint4(w0, w1, w2, w3);
}
__device__ __forceinline__ f32x8 w32_zf() { return f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w32_zi() { return i32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ i32x8 w32_wmma(i32x2 a, i32x2 b, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
// Bank-conflict-free 128B row XOR swizzle (0 swap8, 0 ds_load_b64; commutative g32 split uses pure ds_load_b128!).
__device__ __forceinline__ void w32_st128(int8_t* base, int row, int kl, uint4 v) {
    *reinterpret_cast<uint4*>(base + row * 128 + (kl ^ (row & 7)) * 16) = v;
}
__device__ __forceinline__ uint4 w32_ld128(const int8_t* base, int row, int kl) {
    return *reinterpret_cast<const uint4*>(base + row * 128 + (kl ^ (row & 7)) * 16);
}
__device__ __forceinline__ uint2 w32_ld_ws4_tail(w32_gptr ws_base, uint32_t row_off, int g, int ng) {
    uint16_t t[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) t[i] = (g + i < ng) ? w32_ld_u16_g(ws_base + (row_off + static_cast<uint32_t>(g + i)) * 2u) : 0u;
    return make_uint2(static_cast<uint32_t>(t[0]) | (static_cast<uint32_t>(t[1]) << 16),
                      static_cast<uint32_t>(t[2]) | (static_cast<uint32_t>(t[3]) << 16));
}
__device__ __forceinline__ void w32_acc_g32(f32x8& acc, i32x8 t, const float* xsc_p, float wsc) {
    const float4 sa = *reinterpret_cast<const float4*>(xsc_p), sb = *reinterpret_cast<const float4*>(xsc_p + 4);
    acc[0] = fmaf(static_cast<float>(t[0]), sa.x * wsc, acc[0]); acc[1] = fmaf(static_cast<float>(t[1]), sa.y * wsc, acc[1]);
    acc[2] = fmaf(static_cast<float>(t[2]), sa.z * wsc, acc[2]); acc[3] = fmaf(static_cast<float>(t[3]), sa.w * wsc, acc[3]);
    acc[4] = fmaf(static_cast<float>(t[4]), sb.x * wsc, acc[4]); acc[5] = fmaf(static_cast<float>(t[5]), sb.y * wsc, acc[5]);
    acc[6] = fmaf(static_cast<float>(t[6]), sb.z * wsc, acc[6]); acc[7] = fmaf(static_cast<float>(t[7]), sb.w * wsc, acc[7]);
}
__device__ __forceinline__ void w32_st_part(float* p, int64_t idx, float v) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(p + idx), __float_as_uint(v), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ float w32_ld_part(const float* p, int64_t idx) {
    return __uint_as_float(__hip_atomic_load(reinterpret_cast<const uint32_t*>(p + idx), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
}
// y_dtype: 1=BF16 overwrite, 2=FP32 overwrite, 3=BF16 add_dst (stride N), >=4=BF16 add_dst (stride y_dtype).
__device__ __forceinline__ void w32_store_y(void* y, int32_t y_dtype, int m, int N, int n, float v) {
    if (y_dtype == 2) static_cast<float*>(y)[static_cast<int64_t>(m) * N + n] = v;
    else if (y_dtype == 1) static_cast<uint16_t*>(y)[static_cast<int64_t>(m) * N + n] = f32_to_bf16_rn(v);
    else {
        const int st = (y_dtype == 3) ? N : y_dtype;
        uint16_t* dst = static_cast<uint16_t*>(y) + static_cast<int64_t>(m) * st + n;
        *dst = f32_to_bf16_rn(bf16_to_f32(*dst) + bf16r(v));
    }
}
__device__ __forceinline__ int w32_eff_rows(const int32_t* d_actual_rows, int rows) {
    if (d_actual_rows == nullptr) return rows;
    const int ar = static_cast<int>(__hip_atomic_load(d_actual_rows, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT));
    return (ar < rows) ? ar : rows;
}

template <int BN, int BM>
union __align__(16) W32TileSmem {
    struct {
        int8_t w[BN * 128];     // 8KB (BN=64) or 4KB (BN=32)
        int8_t x[BM * 128];     // 4KB (BM=32) or 2KB (BM=16)
        uint16_t ws[BN][16];    // 2KB (BN=64) or 1KB (BN=32): 16x coalesced 16-group scales
        float xsc[4][BM];       // 512B (BM=32) or 256B (BM=16)
    } st;
    float part[(BN / 16) * (BM / 16) * 256]; // 8KB (BN=64,BM=32) or 4KB (BN=32,BM=32)
    float q[BM][BN];                         // 8KB (BN=64,BM=32) or 4KB (BN=32,BM=32): b128 epilogue
    uint32_t prev;
};

// Wave 38D: 12 w/SIMD INT8 WMMA (coalesced 16-group scales, pure ds_load_b128, b128 epilogue, M=9..64).
template <int BN, bool IS_M16, bool HAS_SPLITK>
__device__ __forceinline__ void w32_i8_wmma_body(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    int y_dtype, int nb_local, int bi_done, int eff, int N, int K, int split_k, int ks) {
    constexpr int BM = IS_M16 ? 16 : 32;
    constexpr int NT = (BN == 64) ? 256 : 128;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, h = lane >> 4, mr = lane & 15;
    const int wn = wave >> 1, wk = wave & 1;
    const int lr = tid >> 3, lk = tid & 7; // 8 threads x 16B = 128B exact cache line
    const int n0 = nb_local * BN, ng = K >> 5, nsteps = (ng + 3) >> 2;
    const int s_beg = HAS_SPLITK ? ((nsteps * ks) / split_k) : 0;
    const int s_end = HAS_SPLITK ? ((nsteps * (ks + 1)) / split_k) : nsteps;
    const int s_full = min(s_end, K >> 7);
    const bool ng_a4 = ((ng & 3) == 0);

    // Uniform SGPR tile bases + 32-bit byte offsets (saves 6 VGPRs across K-loop -> 12 w/SIMD 0B scratch!).
    const w32_gptr w_base = w32_sgpr_ptr(w + static_cast<int64_t>(n0) * K);
    const w32_gptr x_base = w32_sgpr_ptr(x_i8);
    const w32_gptr ws_base = w32_sgpr_ptr(w_scales_f16 + static_cast<int64_t>(n0) * ng);
    const w32_gptr xsc_base = w32_sgpr_ptr(x_sc_g32);
    const int n_rem = N - 1 - n0;
    const uint32_t w_off0 = static_cast<uint32_t>(min(lr, n_rem)) * static_cast<uint32_t>(K) + static_cast<uint32_t>(lk * 16);
    const uint32_t w_off1 = static_cast<uint32_t>(min((BN >> 1) + lr, n_rem)) * static_cast<uint32_t>(K) + static_cast<uint32_t>(lk * 16);
    const uint32_t x_off0 = static_cast<uint32_t>(min(lr, eff - 1)) * static_cast<uint32_t>(K) + static_cast<uint32_t>(lk * 16);
    const uint32_t x_off1 = (BN == 32 && !IS_M16) ? (static_cast<uint32_t>(min(lr + 16, eff - 1)) * static_cast<uint32_t>(K) + static_cast<uint32_t>(lk * 16)) : x_off0;
    const int ws_r = tid >> 2, ws_g = (tid & 3) * 4;
    const uint32_t ws_off = static_cast<uint32_t>(min(ws_r, n_rem)) * static_cast<uint32_t>(ng);
    const int xr_sc = tid >> 2, xg_sc = tid & 3;
    const uint32_t xsc_off = static_cast<uint32_t>(min(xr_sc, eff - 1)) * static_cast<uint32_t>(ng) + static_cast<uint32_t>(xg_sc);

    __shared__ W32TileSmem<BN, BM> smem;
    f32x8 acc0 = w32_zf();
    f32x8 acc1 = w32_zf();

    auto ld_ws = [&](int g_chunk) -> uint2 {
        return (ng_a4 && g_chunk + 16 <= ng)
            ? w32_ld_u2_g(ws_base + (ws_off + static_cast<uint32_t>(g_chunk + ws_g)) * 2u)
            : w32_ld_ws4_tail(ws_base, ws_off, g_chunk + ws_g, ng);
    };
    auto ld_step = [&](int step, bool full, uint4& w0, uint4& w1, uint4& x0, uint4& x1, float& xsv) {
        const uint32_t ko_b = static_cast<uint32_t>(step * 128), g0_u = static_cast<uint32_t>(step * 4);
        if (full) {
            w0 = w32_nt_u4_g(w_base + w_off0 + ko_b); w1 = w32_nt_u4_g(w_base + w_off1 + ko_b);
            x0 = w32_ld_u4_g(x_base + x_off0 + ko_b);
            if constexpr (BN == 32 && !IS_M16) x1 = w32_ld_u4_g(x_base + x_off1 + ko_b);
            xsv = w32_ld_f32_g(xsc_base + (xsc_off + g0_u) * 4u);
        } else {
            const bool k_ok = (step * 128 + lk * 16 < K);
            w0 = k_ok ? w32_nt_u4_g(w_base + w_off0 + ko_b) : make_uint4(0u, 0u, 0u, 0u);
            w1 = k_ok ? w32_nt_u4_g(w_base + w_off1 + ko_b) : make_uint4(0u, 0u, 0u, 0u);
            x0 = k_ok ? w32_ld_u4_g(x_base + x_off0 + ko_b) : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BN == 32 && !IS_M16) x1 = k_ok ? w32_ld_u4_g(x_base + x_off1 + ko_b) : make_uint4(0u, 0u, 0u, 0u);
            xsv = (step * 4 + xg_sc < ng) ? w32_ld_f32_g(xsc_base + (xsc_off + g0_u) * 4u) : 0.0f;
        }
    };
    auto st_step = [&](uint4 w0, uint4 w1, uint4 x0, uint4 x1, float xsv) {
        w32_st128(smem.st.w, lr, lk, w0);
        w32_st128(smem.st.w, lr + (BN >> 1), lk, w1);
        if constexpr (BN == 64 && IS_M16) { if (lr < 16) w32_st128(smem.st.x, lr, lk, x0); }
        else { w32_st128(smem.st.x, lr, lk, x0); if constexpr (BN == 32 && !IS_M16) w32_st128(smem.st.x, lr + 16, lk, x1); }
        if (xr_sc < BM) smem.st.xsc[xg_sc][xr_sc] = xsv;
    };
    auto compute_step = [&](int sub_step) {
        const int w_row_n = wn * 16 + mr, g_base = sub_step * 4 + wk * 2;
#pragma unroll 1
        for (int gi = 0; gi < 2; ++gi) {
            const int g_loc = wk * 2 + gi, kl = g_loc * 2 + h;
            const float wsc = __half2float(__builtin_bit_cast(__half, smem.st.ws[w_row_n][g_base + gi]));
            const uint4 wb = w32_ld128(smem.st.w, w_row_n, kl);
            const i32x2 b0 = {static_cast<int>(wb.x), static_cast<int>(wb.y)};
            const i32x2 b1 = {static_cast<int>(wb.z), static_cast<int>(wb.w)};
            {
                const uint4 xa0 = w32_ld128(smem.st.x, mr, kl);
                i32x8 t0 = w32_wmma(i32x2{static_cast<int>(xa0.z), static_cast<int>(xa0.w)}, b1,
                                    w32_wmma(i32x2{static_cast<int>(xa0.x), static_cast<int>(xa0.y)}, b0, w32_zi()));
                w32_acc_g32(acc0, t0, &smem.st.xsc[g_loc][8 * h], wsc);
            }
            if constexpr (!IS_M16) {
                const uint4 xa1 = w32_ld128(smem.st.x, 16 + mr, kl);
                i32x8 t1 = w32_wmma(i32x2{static_cast<int>(xa1.z), static_cast<int>(xa1.w)}, b1,
                                    w32_wmma(i32x2{static_cast<int>(xa1.x), static_cast<int>(xa1.y)}, b0, w32_zi()));
                w32_acc_g32(acc1, t1, &smem.st.xsc[g_loc][16 + 8 * h], wsc);
            }
        }
    };

    if (s_beg < s_end) {
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u), w1 = w0, x0 = w0, x1 = w0;
        float xsv = 0.0f;
        ld_step(s_beg, s_beg < s_full, w0, w1, x0, x1, xsv);
        const uint2 ws0 = ld_ws(s_beg * 4);
        st_step(w0, w1, x0, x1, xsv);
        *reinterpret_cast<uint2*>(&smem.st.ws[ws_r][ws_g]) = ws0;
    }
    w32_lds_barrier();

    int s = s_beg;
#pragma nounroll
    for (; s + 1 < s_full; ++s) {
        const int rel = s - s_beg, sub = rel & 3;
        uint4 nw0, nw1, nx0, nx1; float nxsv = 0.0f;
        ld_step(s + 1, true, nw0, nw1, nx0, nx1, nxsv);
        compute_step(sub);
        w32_lds_barrier();
        st_step(nw0, nw1, nx0, nx1, nxsv);
        if (sub == 3) *reinterpret_cast<uint2*>(&smem.st.ws[ws_r][ws_g]) = ld_ws((s + 1) * 4);
        w32_lds_barrier();
    }
    for (; s < s_end; ++s) {
        const int rel = s - s_beg, sub = rel & 3;
        const bool next_ws = (sub == 3 && s + 1 < s_end);
        uint4 nw0, nw1, nx0, nx1; float nxsv = 0.0f;
        if (s + 1 < s_end) ld_step(s + 1, s + 1 < s_full, nw0, nw1, nx0, nx1, nxsv);
        compute_step(sub);
        if (s + 1 < s_end) {
            w32_lds_barrier();
            st_step(nw0, nw1, nx0, nx1, nxsv);
            if (next_ws) *reinterpret_cast<uint2*>(&smem.st.ws[ws_r][ws_g]) = ld_ws((s + 1) * 4);
            w32_lds_barrier();
        }
    }

    // Reduce 2 K-waves (wk=1 -> smem.part -> wk=0), ONCE per CTA!
    w32_lds_barrier();
    constexpr int W_STRIDE = IS_M16 ? 256 : 512;
    if (wk == 1) {
        float* dst = smem.part + wn * W_STRIDE + lane * (IS_M16 ? 8 : 16);
#pragma unroll
        for (int e = 0; e < 8; ++e) dst[e] = acc0[e];
        if constexpr (!IS_M16) {
#pragma unroll
            for (int e = 0; e < 8; ++e) dst[8 + e] = acc1[e];
        }
    }
    w32_lds_barrier();
    if (wk == 0) {
        const float* src = smem.part + wn * W_STRIDE + lane * (IS_M16 ? 8 : 16);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc0[e] += src[e];
        if constexpr (!IS_M16) {
#pragma unroll
            for (int e = 0; e < 8; ++e) acc1[e] += src[8 + e];
        }
    }

    if constexpr (HAS_SPLITK) {
        if (split_k > 1) {
            constexpr int BM_PART = IS_M16 ? 16 : 32;
            const int c = wn * 16 + mr, col = n0 + c;
            if (wk == 0 && col < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r0 = 8 * h + e;
                    if (r0 < eff) w32_st_part(partials, ((static_cast<int64_t>(bi_done) * split_k + ks) * BM_PART + r0) * BN + c, acc0[e]);
                    if constexpr (!IS_M16) {
                        const int r1 = 16 + 8 * h + e;
                        if (r1 < eff) w32_st_part(partials, ((static_cast<int64_t>(bi_done) * split_k + ks) * BM_PART + r1) * BN + c, acc1[e]);
                    }
                }
            }
            __syncthreads();
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (tid == 0) smem.prev = __hip_atomic_fetch_add(&done_cnt[bi_done], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            if (smem.prev != static_cast<uint32_t>(split_k - 1)) return;
            if (tid == 0) __hip_atomic_store(&done_cnt[bi_done], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            for (int idx = tid; idx < eff * BN; idx += NT) {
                const int r = idx / BN, c_o = idx - r * BN, col_o = n0 + c_o;
                if (col_o < N) {
                    float sum = 0.0f;
                    for (int k = 0; k < split_k; ++k) sum += w32_ld_part(partials, ((static_cast<int64_t>(bi_done) * split_k + k) * BM_PART + r) * BN + c_o);
                    w32_store_y(y, y_dtype, r, N, col_o, sum);
                }
            }
            return;
        }
    }

    // Vectorized 128B-coalesced b128 epilogue via smem.q (0 extra LDS, all threads write BF16 uint4 / FP32 float4).
    w32_lds_barrier();
    if (wk == 0) {
        const int c = wn * 16 + mr;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r0 = 8 * h + e;
            if (r0 < eff) smem.q[r0][c] = acc0[e];
            if constexpr (!IS_M16) {
                const int r1 = 16 + 8 * h + e;
                if (r1 < eff) smem.q[r1][c] = acc1[e];
            }
        }
    }
    w32_lds_barrier();
    const bool vec_ok = (n0 + BN <= N) && ((N & 7) == 0);
    if (vec_ok && y_dtype == 1) {
        constexpr int T_ROW = BN >> 3;
        const int c8 = (tid & (T_ROW - 1)) * 8, rr = tid / T_ROW;
        if (rr < eff) *reinterpret_cast<uint4*>(static_cast<uint16_t*>(y) + static_cast<int64_t>(rr) * N + n0 + c8) = w32_pack_bf16_8(&smem.q[rr][c8]);
    } else if (vec_ok && y_dtype == 2) {
        constexpr int T_ROW = BN >> 2, R_STR = NT / T_ROW;
        const int c4 = (tid & (T_ROW - 1)) * 4, r0 = tid / T_ROW;
        for (int rr = r0; rr < eff; rr += R_STR)
            *reinterpret_cast<float4*>(static_cast<float*>(y) + static_cast<int64_t>(rr) * N + n0 + c4) = *reinterpret_cast<const float4*>(&smem.q[rr][c4]);
    } else {
        const int c_loc = tid & (BN - 1), r_stride = NT / BN, r_init = tid / BN, col = n0 + c_loc;
        if (col < N) {
            for (int rr = r_init; rr < eff; rr += r_stride) w32_store_y(y, y_dtype, rr, N, col, smem.q[rr][c_loc]);
        }
    }
}

__device__ __forceinline__ void* w32_offset_y(void* y, int32_t y_dtype, int r0, int N) {
    if (r0 == 0) return y;
    if (y_dtype == 2) return static_cast<float*>(y) + static_cast<int64_t>(r0) * N;
    const int st = (y_dtype >= 4) ? y_dtype : N;
    return static_cast<uint16_t*>(y) + static_cast<int64_t>(r0) * st;
}

template <bool IS_M16>
__device__ __forceinline__ void w32_i8_multi4_dispatch(
    const int8_t* x_i8, const float* x_sc_g32,
    const int8_t* w0, const uint16_t* s0, void* y0, const int8_t* w1, const uint16_t* s1, void* y1,
    const int8_t* w2, const uint16_t* s2, void* y2, const int8_t* w3, const uint16_t* s3, void* y3,
    float* partials, uint32_t* done_cnt, const int32_t* d_actual_rows,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    const int bi = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y), rb = IS_M16 ? 0 : static_cast<int>(blockIdx.z);
    const int eff = w32_eff_rows(d_actual_rows, rows);
    constexpr int MAX_R = IS_M16 ? 16 : 64;
    if (bi >= nb0 + nb1 + nb2 + nb3 || eff <= 0 || eff > MAX_R) return;
    const int r0 = rb * 32, rem = min(32, eff - r0);
    if (rem <= 0) return;
    const int8_t* w; const uint16_t* ws; void* y; int nb, nbp;
    if (bi < nb0) { w = w0; ws = s0; y = y0; nb = bi; nbp = nb0; }
    else if (bi - nb0 < nb1) { nb = bi - nb0; w = w1; ws = s1; y = y1; nbp = nb1; }
    else if (bi - nb0 - nb1 < nb2) { nb = bi - nb0 - nb1; w = w2; ws = s2; y = y2; nbp = nb2; }
    else { nb = bi - nb0 - nb1 - nb2; w = w3; ws = s3; y = y3; nbp = nb3; }
    const int n_out = nbp * 32, bi_done = rb * static_cast<int>(gridDim.x) + bi;
    w32_i8_wmma_body<32, IS_M16, true>(
        w, ws, x_i8 + static_cast<int64_t>(r0) * K, x_sc_g32 + static_cast<int64_t>(r0) * (K >> 5),
        w32_offset_y(y, 1, r0, n_out), partials, done_cnt, 1, nb, bi_done, rem, n_out, K, split_k, ks);
}

}  // namespace

extern "C" {

__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(12, 12))) tf_ml5_w32_lm_head_i8w32_wmma_m32_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, const int32_t* __restrict__ d_actual_rows,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int eff = w32_eff_rows(d_actual_rows, rows);
    const int rb = static_cast<int>(blockIdx.z), r0 = rb * 32, rem = min(32, eff - r0);
    if (eff <= 0 || eff > 64 || rem <= 0) return;
    w32_i8_wmma_body<64, false, false>(
        w, w_scales_f16, x_i8 + static_cast<int64_t>(r0) * K, x_sc_g32 + static_cast<int64_t>(r0) * (K >> 5),
        w32_offset_y(y, y_dtype, r0, N), nullptr, nullptr, y_dtype, static_cast<int>(blockIdx.x), 0, rem, N, K, 1, 0);
}

__global__ void __launch_bounds__(256, 4) tf_ml5_w32_lm_head_i8w32_wmma_m16_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, const int32_t* __restrict__ d_actual_rows,
    int32_t y_dtype, int32_t rows, int32_t N, int32_t K) {
    const int eff = w32_eff_rows(d_actual_rows, rows);
    if (eff <= 0 || eff > 16) return;
    w32_i8_wmma_body<64, true, false>(w, w_scales_f16, x_i8, x_sc_g32, y, nullptr, nullptr, y_dtype, static_cast<int>(blockIdx.x), 0, eff, N, K, 1, 0);
}

__global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(12, 12))) tf_ml5_w32_i8w32_gemm_wmma_m32_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w32_eff_rows(d_actual_rows, rows);
    const int rb = static_cast<int>(blockIdx.z), r0 = rb * 32, rem = min(32, eff - r0);
    if (eff <= 0 || eff > 64 || rem <= 0) return;
    const int nb = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y);
    const int bi_done = rb * static_cast<int>(gridDim.x) + nb;
    w32_i8_wmma_body<32, false, true>(
        w, w_scales_f16, x_i8 + static_cast<int64_t>(r0) * K, x_sc_g32 + static_cast<int64_t>(r0) * (K >> 5),
        w32_offset_y(y, y_dtype, r0, N), partials, done_cnt, y_dtype, nb, bi_done, rem, N, K, split_k, ks);
}

__global__ void __launch_bounds__(128, 4) tf_ml5_w32_i8w32_gemm_wmma_m16_nt(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ w_scales_f16,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    void* __restrict__ y, float* __restrict__ partials, uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ d_actual_rows, int32_t y_dtype, int32_t rows, int32_t N, int32_t K, int32_t split_k) {
    const int eff = w32_eff_rows(d_actual_rows, rows);
    if (eff <= 0 || eff > 16) return;
    const int nb = static_cast<int>(blockIdx.x), ks = static_cast<int>(blockIdx.y);
    w32_i8_wmma_body<32, true, true>(w, w_scales_f16, x_i8, x_sc_g32, y, partials, done_cnt, y_dtype, nb, nb, eff, N, K, split_k, ks);
}

__global__ void __launch_bounds__(128) __attribute__((amdgpu_waves_per_eu(12, 12))) tf_ml5_w32_i8w32_multi4_wmma_m32_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt, const int32_t* __restrict__ d_actual_rows,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    w32_i8_multi4_dispatch<false>(x_i8, x_sc_g32, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3,
                                  partials, done_cnt, d_actual_rows, nb0, nb1, nb2, nb3, rows, K, split_k);
}

__global__ void __launch_bounds__(128, 4) tf_ml5_w32_i8w32_multi4_wmma_m16_nt(
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_sc_g32,
    const int8_t* __restrict__ w0, const uint16_t* __restrict__ s0, void* __restrict__ y0,
    const int8_t* __restrict__ w1, const uint16_t* __restrict__ s1, void* __restrict__ y1,
    const int8_t* __restrict__ w2, const uint16_t* __restrict__ s2, void* __restrict__ y2,
    const int8_t* __restrict__ w3, const uint16_t* __restrict__ s3, void* __restrict__ y3,
    float* __restrict__ partials, uint32_t* __restrict__ done_cnt, const int32_t* __restrict__ d_actual_rows,
    int32_t nb0, int32_t nb1, int32_t nb2, int32_t nb3, int32_t rows, int32_t K, int32_t split_k) {
    w32_i8_multi4_dispatch<true>(x_i8, x_sc_g32, w0, s0, y0, w1, s1, y1, w2, s2, y2, w3, s3, y3,
                                 partials, done_cnt, d_actual_rows, nb0, nb1, nb2, nb3, rows, K, split_k);
}

}  // extern "C"
