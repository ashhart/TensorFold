#pragma once
// Opt-in TFQ3 dense prefill bodies: PDL and L2-policy copies of the shipped tiles, and the fused gate+up SwiGLU.
#include "tfq3_mma.cuh"

// Split-K=8 BM=16 MMA (4 warps = 64 output rows/CTA, grid=(N/64, 8, ceil(rows/16)), block=128); bit-exact across rows.
template <uint32_t BITS>
__device__ void tfq3_opt_wmma_sk8_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales,
    const Tfq3Tables* __restrict__ T, const __half* X_rot,
    float* __restrict__ YR, uint32_t rows, uint32_t n, uint32_t k
) {
    tfq3_pdl_wait();
    uint32_t blk = blockIdx.x, kp = blockIdx.y, m0 = blockIdx.z * 16u, n_bc = k >> 7;
    if (m0 >= rows) return;
    uint32_t nb = min(16u, rows - m0);
    uint32_t chunk = n_bc >> 3, bc0 = kp * chunk, bc1 = bc0 + chunk;
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, strip = blk * 4u + sg;
    const uint32_t* w_s = W + static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
    const __half* sc0 = scales + static_cast<uint64_t>(strip >> 3) * n_bc;
    uint32_t st = tfq3_init_st<BITS>(w_s, bc0, lane);
    int2 home = tfq3_frag_home(lane);
    uint64_t w_pol = (rows <= 16u) ? tfq3_l2_evict_first() : tfq3_l2_evict_normal();
    uint64_t x_pol = tfq3_l2_evict_last();
    __shared__ __half sm_a[16 * 136];
    __shared__ __half sm_b[4][16 * 24];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t bc = bc0; bc < bc1; ++bc) {
        for (uint32_t idx = tid; idx < 256u; idx += 128u) {
            uint32_t rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (rl < nb) {
                const uint4* xp = reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(m0 + rl) * k + (bc << 7) + cl);
                v = tfq3_ld_u4_l2(xp, x_pol);
            }
            *reinterpret_cast<uint4*>(sm_a + rl * 136u + cl) = v;
        }
        __syncthreads();
        tfq3_wmma_bc<BITS>(w_s, sc0, bc, T, st, lane, home, sm_a, sm_b[sg], acc, w_pol);
        __syncthreads();
    }
    tfq3_pdl_trigger();
    uint32_t g = lane >> 2, t = (lane & 3u) << 1;
    uint64_t pbase = static_cast<uint64_t>(kp) * rows * n + blk * 64u + sg * 16u + t;
    if (g < nb) {
        float* d0 = YR + pbase + static_cast<uint64_t>(m0 + g) * n;
        *reinterpret_cast<float2*>(d0) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(d0 + 8u) = make_float2(acc[4], acc[5]);
    }
    if (g + 8u < nb) {
        float* d1 = YR + pbase + static_cast<uint64_t>(m0 + g + 8u) * n;
        *reinterpret_cast<float2*>(d1) = make_float2(acc[2], acc[3]);
        *reinterpret_cast<float2*>(d1 + 8u) = make_float2(acc[6], acc[7]);
    }
}

// Fused BM=16 MMA + inv-FWHT-128 (8 warps = 128 rows/CTA, grid=(N/128, ceil(rows/16)), block=256) for lm_head/prefill.
template <uint32_t BITS>
__device__ void tfq3_opt_wmma_fused_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales,
    const Tfq3Tables* __restrict__ T, const __half* X_rot,
    void* __restrict__ OUT, uint32_t rows, uint32_t k, uint32_t ldo,
    uint32_t sr_split, uint32_t row_off, uint32_t out_f32
) {
    tfq3_pdl_wait();
    uint32_t rb = blockIdx.x, r0 = rb * 128u, m0 = blockIdx.y * 16u;
    if (m0 >= rows) return;
    uint32_t nb = min(16u, rows - m0), n_bc = k >> 7;
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, strip = rb * 8u + sg;
    const uint32_t* w_s = W + static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
    const __half* sc0 = scales + static_cast<uint64_t>(rb) * n_bc;
    uint32_t st = tfq3_init_st<BITS>(w_s, 0u, lane);
    int2 home = tfq3_frag_home(lane);
    uint64_t w_pol = (rows <= 16u) ? tfq3_l2_evict_first() : tfq3_l2_evict_normal();
    uint64_t x_pol = tfq3_l2_evict_last();
    __shared__ union {
        struct { __half a[16 * 136]; __half b[8][16 * 24]; } ab;
        float f[16 * 128];
    } sm;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        uint32_t rl = tid >> 4, cl = (tid & 15u) << 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (rl < nb) {
            const uint4* xp = reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(m0 + rl) * k + (bc << 7) + cl);
            v = tfq3_ld_u4_l2(xp, x_pol);
        }
        *reinterpret_cast<uint4*>(sm.ab.a + rl * 136u + cl) = v;
        __syncthreads();
        tfq3_wmma_bc<BITS>(w_s, sc0, bc, T, st, lane, home, sm.ab.a, sm.ab.b[sg], acc, w_pol);
        __syncthreads();
    }
    tfq3_pdl_trigger();
    uint32_t g = lane >> 2, t = (lane & 3u) << 1, col = sg * 16u + t;
    *reinterpret_cast<float2*>(sm.f + g * 128u + col) = make_float2(acc[0], acc[1]);
    *reinterpret_cast<float2*>(sm.f + g * 128u + col + 8u) = make_float2(acc[4], acc[5]);
    *reinterpret_cast<float2*>(sm.f + (g + 8u) * 128u + col) = make_float2(acc[2], acc[3]);
    *reinterpret_cast<float2*>(sm.f + (g + 8u) * 128u + col + 8u) = make_float2(acc[6], acc[7]);
    __syncthreads();
    uint32_t sr0 = tfq3_sr0(r0 + row_off, sr_split);
    for (uint32_t m = sg; m < nb; m += 8u) {
        const float* ys = sm.f + m * 128u;
        float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        uint64_t base = static_cast<uint64_t>(m0 + m) * ldo + r0;
        tfq3_store(OUT, base + lane +  0u, v.x * tfq3_sgn(0x9E3779B9u, sr0 + lane +  0u), out_f32);
        tfq3_store(OUT, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, sr0 + lane + 32u), out_f32);
        tfq3_store(OUT, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, sr0 + lane + 64u), out_f32);
        tfq3_store(OUT, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, sr0 + lane + 96u), out_f32);
    }
}

// BM=64, BN=128 Tensor Core prefill + fused inv-FWHT-128 (4x weight reuse, block=256).
template <uint32_t BITS>
__device__ void tfq3_opt_wmma_prefill64_impl(
    const uint32_t* __restrict__ W, const __half* __restrict__ scales,
    const Tfq3Tables* __restrict__ T, const __half* X_rot,
    void* __restrict__ OUT, uint32_t rows, uint32_t k, uint32_t ldo,
    uint32_t sr_split, uint32_t row_off, uint32_t out_f32
) {
    tfq3_pdl_wait();
    uint32_t rb = blockIdx.x, r0 = rb * 128u, m0 = blockIdx.y * 64u;
    if (m0 >= rows) return;
    uint32_t nb = min(64u, rows - m0), n_bc = k >> 7;
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, strip = rb * 8u + sg;
    const uint32_t* w_s = W + static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
    const __half* sc0 = scales + static_cast<uint64_t>(rb) * n_bc;
    uint32_t st = tfq3_init_st<BITS>(w_s, 0u, lane);
    int2 home = tfq3_frag_home(lane);
    uint64_t w_pol = (rows <= 64u) ? tfq3_l2_evict_first() : tfq3_l2_evict_normal();
    uint64_t x_pol = tfq3_l2_evict_last();
    __shared__ union {
        struct { __half a[64 * 136]; __half b[8][16 * 24]; } ab;
        float f[64 * 128];
    } sm;
    float acc[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[ms][i] = 0.0f;
    }
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = tid + u * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (rl < nb) {
                const uint4* xp = reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(m0 + rl) * k + (bc << 7) + cl);
                v = tfq3_ld_u4_l2(xp, x_pol);
            }
            *reinterpret_cast<uint4*>(sm.ab.a + rl * 136u + cl) = v;
        }
        __syncthreads();
        tfq3_wmma_bc64<BITS>(w_s, sc0, bc, T, st, lane, home, nb, sm.ab.a, sm.ab.b[sg], acc, w_pol);
        __syncthreads();
    }
    tfq3_pdl_trigger();
    uint32_t g = lane >> 2, t = (lane & 3u) << 1, col = sg * 16u + t;
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        uint32_t rm = static_cast<uint32_t>(ms) * 16u;
        *reinterpret_cast<float2*>(sm.f + (rm + g) * 128u + col) = make_float2(acc[ms][0], acc[ms][1]);
        *reinterpret_cast<float2*>(sm.f + (rm + g) * 128u + col + 8u) = make_float2(acc[ms][4], acc[ms][5]);
        *reinterpret_cast<float2*>(sm.f + (rm + g + 8u) * 128u + col) = make_float2(acc[ms][2], acc[ms][3]);
        *reinterpret_cast<float2*>(sm.f + (rm + g + 8u) * 128u + col + 8u) = make_float2(acc[ms][6], acc[ms][7]);
    }
    __syncthreads();
    uint32_t sr0 = tfq3_sr0(r0 + row_off, sr_split);
    for (uint32_t m = sg; m < nb; m += 8u) {
        const float* ys = sm.f + m * 128u;
        float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        uint64_t base = static_cast<uint64_t>(m0 + m) * ldo + r0;
        tfq3_store(OUT, base + lane +  0u, v.x * tfq3_sgn(0x9E3779B9u, sr0 + lane +  0u), out_f32);
        tfq3_store(OUT, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, sr0 + lane + 32u), out_f32);
        tfq3_store(OUT, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, sr0 + lane + 64u), out_f32);
        tfq3_store(OUT, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, sr0 + lane + 96u), out_f32);
    }
}

__device__ __forceinline__ void tfq3_ep32_dense_swiglu(
    float* sm_g, float* sm_u,
    const float (&ag0)[8], const float (&ag1)[8], const float (&au0)[8], const float (&au1)[8],
    void* __restrict__ OUT, uint32_t m0, uint32_t m_base, uint32_t chunk_nb, uint32_t r0, uint32_t ldo,
    uint32_t srg, uint32_t sru, uint32_t sg, uint32_t lane, uint32_t g, uint32_t col,
    float lim, uint32_t act_mode, uint32_t out_f32
) {
    *reinterpret_cast<float2*>(sm_g + g * 128u + col) = make_float2(ag0[0], ag0[1]);
    *reinterpret_cast<float2*>(sm_g + g * 128u + col + 8u) = make_float2(ag0[4], ag0[5]);
    *reinterpret_cast<float2*>(sm_g + (g + 8u) * 128u + col) = make_float2(ag0[2], ag0[3]);
    *reinterpret_cast<float2*>(sm_g + (g + 8u) * 128u + col + 8u) = make_float2(ag0[6], ag0[7]);
    *reinterpret_cast<float2*>(sm_g + (16u + g) * 128u + col) = make_float2(ag1[0], ag1[1]);
    *reinterpret_cast<float2*>(sm_g + (16u + g) * 128u + col + 8u) = make_float2(ag1[4], ag1[5]);
    *reinterpret_cast<float2*>(sm_g + (24u + g) * 128u + col) = make_float2(ag1[2], ag1[3]);
    *reinterpret_cast<float2*>(sm_g + (24u + g) * 128u + col + 8u) = make_float2(ag1[6], ag1[7]);
    *reinterpret_cast<float2*>(sm_u + g * 128u + col) = make_float2(au0[0], au0[1]);
    *reinterpret_cast<float2*>(sm_u + g * 128u + col + 8u) = make_float2(au0[4], au0[5]);
    *reinterpret_cast<float2*>(sm_u + (g + 8u) * 128u + col) = make_float2(au0[2], au0[3]);
    *reinterpret_cast<float2*>(sm_u + (g + 8u) * 128u + col + 8u) = make_float2(au0[6], au0[7]);
    *reinterpret_cast<float2*>(sm_u + (16u + g) * 128u + col) = make_float2(au1[0], au1[1]);
    *reinterpret_cast<float2*>(sm_u + (16u + g) * 128u + col + 8u) = make_float2(au1[4], au1[5]);
    *reinterpret_cast<float2*>(sm_u + (24u + g) * 128u + col) = make_float2(au1[2], au1[3]);
    *reinterpret_cast<float2*>(sm_u + (24u + g) * 128u + col + 8u) = make_float2(au1[6], au1[7]);
    __syncthreads();
    for (uint32_t m = sg; m < chunk_nb; m += 8u) {
        const float* gs = sm_g + m * 128u;
        const float* us = sm_u + m * 128u;
        float4 gv = make_float4(gs[lane], gs[lane + 32u], gs[lane + 64u], gs[lane + 96u]);
        float4 uv = make_float4(us[lane], us[lane + 32u], us[lane + 64u], us[lane + 96u]);
        tfq3_fwht128_simd4(gv, lane);
        tfq3_fwht128_simd4(uv, lane);
        uint64_t base = static_cast<uint64_t>(m0 + m_base + m) * ldo + r0;
        tfq3_store(OUT, base + lane +  0u, tfq3_opt_glu(gv.x * tfq3_sgn(0x9E3779B9u, srg + lane +  0u), uv.x * tfq3_sgn(0x9E3779B9u, sru + lane +  0u), lim, act_mode), out_f32);
        tfq3_store(OUT, base + lane + 32u, tfq3_opt_glu(gv.y * tfq3_sgn(0x9E3779B9u, srg + lane + 32u), uv.y * tfq3_sgn(0x9E3779B9u, sru + lane + 32u), lim, act_mode), out_f32);
        tfq3_store(OUT, base + lane + 64u, tfq3_opt_glu(gv.z * tfq3_sgn(0x9E3779B9u, srg + lane + 64u), uv.z * tfq3_sgn(0x9E3779B9u, sru + lane + 64u), lim, act_mode), out_f32);
        tfq3_store(OUT, base + lane + 96u, tfq3_opt_glu(gv.w * tfq3_sgn(0x9E3779B9u, srg + lane + 96u), uv.w * tfq3_sgn(0x9E3779B9u, sru + lane + 96u), lim, act_mode), out_f32);
    }
}

// Fused BM=64 BN=128 gate+up+inv-FWHT-128+SwiGLU prompt kernel (eliminates intermediate gate/up DRAM traffic).
template <uint32_t BITS>
__device__ void tfq3_wmma_prefill64_swiglu_impl(
    const uint32_t* __restrict__ Wg, const __half* __restrict__ Sg,
    const uint32_t* __restrict__ Wu, const __half* __restrict__ Su,
    const Tfq3Tables* __restrict__ T, const __half* X_rot,
    void* __restrict__ OUT, uint32_t rows, uint32_t k, uint32_t ldo,
    uint32_t sr_split_g, uint32_t row_off_g, uint32_t sr_split_u, uint32_t row_off_u,
    float lim, uint32_t act_mode, uint32_t out_f32
) {
    tfq3_pdl_wait();
    uint32_t rb = blockIdx.x, r0 = rb * 128u, m0 = blockIdx.y * 64u;
    if (m0 >= rows) return;
    uint32_t nb = min(64u, rows - m0), n_bc = k >> 7;
    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u, strip = rb * 8u + sg;
    uint64_t strip_off = static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
    const uint32_t* wg = Wg + strip_off;
    const uint32_t* wu = Wu + strip_off;
    const __half* sc_g = Sg + static_cast<uint64_t>(rb) * n_bc;
    const __half* sc_u = Su + static_cast<uint64_t>(rb) * n_bc;
    uint32_t st_g = tfq3_init_st<BITS>(wg, 0u, lane);
    uint32_t st_u = tfq3_init_st<BITS>(wu, 0u, lane);
    int2 home = tfq3_frag_home(lane);
    uint64_t w_pol = (rows <= 64u) ? tfq3_l2_evict_first() : tfq3_l2_evict_normal();
    uint64_t x_pol = tfq3_l2_evict_last();
    __shared__ union {
        struct { __half a[64 * 136]; __half b[8][16 * 24]; } ab;
        struct { float g[32 * 128]; float u[32 * 128]; } ep;
    } sm;
    float acc_g[4][8], acc_u[4][8];
    #pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { acc_g[ms][i] = 0.0f; acc_u[ms][i] = 0.0f; }
    }
    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        #pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            uint32_t idx = tid + u * 256u, rl = idx >> 4, cl = (idx & 15u) << 3;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (rl < nb) {
                const uint4* xp = reinterpret_cast<const uint4*>(X_rot + static_cast<uint64_t>(m0 + rl) * k + (bc << 7) + cl);
                v = tfq3_ld_u4_l2(xp, x_pol);
            }
            *reinterpret_cast<uint4*>(sm.ab.a + rl * 136u + cl) = v;
        }
        __syncthreads();
        tfq3_wmma_bc64<BITS>(wg, sc_g, bc, T, st_g, lane, home, nb, sm.ab.a, sm.ab.b[sg], acc_g, w_pol);
        tfq3_wmma_bc64<BITS>(wu, sc_u, bc, T, st_u, lane, home, nb, sm.ab.a, sm.ab.b[sg], acc_u, w_pol);
        __syncthreads();
    }
    tfq3_pdl_trigger();
    uint32_t g = lane >> 2, t = (lane & 3u) << 1, col = sg * 16u + t;
    uint32_t srg = tfq3_sr0(r0 + row_off_g, sr_split_g);
    uint32_t sru = tfq3_sr0(r0 + row_off_u, sr_split_u);
    tfq3_ep32_dense_swiglu(sm.ep.g, sm.ep.u, acc_g[0], acc_g[1], acc_u[0], acc_u[1], OUT, m0, 0u, min(32u, nb), r0, ldo, srg, sru, sg, lane, g, col, lim, act_mode, out_f32);
    if (nb > 32u) {
        __syncthreads();
        tfq3_ep32_dense_swiglu(sm.ep.g, sm.ep.u, acc_g[2], acc_g[3], acc_u[2], acc_u[3], OUT, m0, 32u, nb - 32u, r0, ldo, srg, sru, sg, lane, g, col, lim, act_mode, out_f32);
    }
}
