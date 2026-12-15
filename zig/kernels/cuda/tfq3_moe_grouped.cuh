#pragma once
// Grouped 64-row BM=64 BN=128 Tensor Core TFQ3 MoE prefill kernels consuming cuda/grouped.zig's plan.
#include "tfq3_mma.cuh"

__device__ __forceinline__ void tfq3_moe_ep32_gateup(
    float* sm_g, float* sm_u,
    const float (&ag0)[8], const float (&ag1)[8], const float (&au0)[8], const float (&au1)[8],
    __half* __restrict__ act_rot, uint32_t first, uint32_t m_base, uint32_t chunk_nb,
    uint32_t r0, uint32_t inter, uint32_t sg, uint32_t lane, uint32_t g, uint32_t col,
    float lim, uint32_t act_mode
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
        float4 z;
        z.x = tfq3_opt_glu(gv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), uv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane +  0u);
        z.y = tfq3_opt_glu(gv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
        z.z = tfq3_opt_glu(gv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
        z.w = tfq3_opt_glu(gv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
        tfq3_fwht128_simd4(z, lane);
        __half* dst = act_rot + static_cast<uint64_t>(first + m_base + m) * inter + r0;
        dst[lane +  0u] = __float2half(z.x);
        dst[lane + 32u] = __float2half(z.y);
        dst[lane + 64u] = __float2half(z.z);
        dst[lane + 96u] = __float2half(z.w);
    }
}

// Grouped 64-row MoE gate+up -> inv-FWHT-128 -> SwiGLU -> fwd-FWHT-128 -> act_rot[first + m, inter].
template <uint32_t BITS>
__device__ void tfq3_moe_grouped_gateup_impl(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T,
    const __half* X_rot,
    const int32_t* items,
    const int32_t* counts,
    const int32_t* members,
    __half* __restrict__ act_rot,
    uint32_t dims,
    uint32_t inter,
    uint32_t experts,
    uint32_t pick_stride,
    float lim,
    uint32_t act_mode
) {
    tfq3_pdl_wait();
    uint32_t rb = blockIdx.x, it = blockIdx.y;
    uint32_t n_items = static_cast<uint32_t>(counts[0]);
    if (it >= n_items) return;
    int32_t eid = items[3u * it];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    Tfq3ExpertMeta em = metas[eid];
    if (em.b_bits != BITS) return;
    uint32_t first = static_cast<uint32_t>(items[3u * it + 1u]);
    uint32_t nb = static_cast<uint32_t>(items[3u * it + 2u]);
    if (nb == 0u) return;
    if (nb > 64u) nb = 64u;

    bool has_prev = (it > 0u) && (items[3u * (it - 1u)] == eid);
    bool has_next = (it + 1u < n_items) && (items[3u * (it + 1u)] == eid);
    uint64_t w_pol = (!has_prev && !has_next) ? tfq3_l2_evict_first() : tfq3_l2_evict_normal();
    uint64_t x_pol = tfq3_l2_evict_last();

    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    uint32_t n_bc = dims >> 7, strip = rb * 8u + sg, r0 = rb * 128u;
    uint64_t strip_off = static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
    const uint32_t* wg = W + em.gate_word_off + strip_off;
    const uint32_t* wu = W + em.up_word_off + strip_off;
    const __half* sg_p = scales + em.gate_sc_off + static_cast<uint64_t>(rb) * n_bc;
    const __half* su_p = scales + em.up_sc_off + static_cast<uint64_t>(rb) * n_bc;
    uint32_t st_g = tfq3_init_st<BITS>(wg, 0u, lane);
    uint32_t st_u = tfq3_init_st<BITS>(wu, 0u, lane);
    int2 home = tfq3_frag_home(lane);

    __shared__ uint32_t sm_rows[64];
    __shared__ union {
        struct { __half a[64 * 136]; __half b[8][16 * 24]; } ab;
        struct { float g[32 * 128]; float u[32 * 128]; } ep;
    } sm;
    if (tid < nb) sm_rows[tid] = static_cast<uint32_t>(members[first + tid]) / pick_stride;
    __syncthreads();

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
                const uint4* xp = reinterpret_cast<const uint4*>(
                    X_rot + static_cast<uint64_t>(sm_rows[rl]) * dims + (bc << 7) + cl
                );
                v = tfq3_ld_u4_l2(xp, x_pol);
            }
            *reinterpret_cast<uint4*>(sm.ab.a + rl * 136u + cl) = v;
        }
        __syncthreads();
        tfq3_wmma_bc64<BITS>(wg, sg_p, bc, T, st_g, lane, home, nb, sm.ab.a, sm.ab.b[sg], acc_g, w_pol);
        tfq3_wmma_bc64<BITS>(wu, su_p, bc, T, st_u, lane, home, nb, sm.ab.a, sm.ab.b[sg], acc_u, w_pol);
        __syncthreads();
    }
    tfq3_pdl_trigger();
    uint32_t g = lane >> 2, t = (lane & 3u) << 1, col = sg * 16u + t;
    tfq3_moe_ep32_gateup(sm.ep.g, sm.ep.u, acc_g[0], acc_g[1], acc_u[0], acc_u[1], act_rot, first, 0u, min(32u, nb), r0, inter, sg, lane, g, col, lim, act_mode);
    if (nb > 32u) {
        __syncthreads();
        tfq3_moe_ep32_gateup(sm.ep.g, sm.ep.u, acc_g[2], acc_g[3], acc_u[2], acc_u[3], act_rot, first, 32u, nb - 32u, r0, inter, sg, lane, g, col, lim, act_mode);
    }
}

// Grouped 64-row MoE down -> inv-FWHT-128 -> optional routing weight scale -> ey[row, slot, dims].
template <uint32_t BITS>
__device__ void tfq3_moe_grouped_down_impl(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T,
    const __half* act_rot,
    const int32_t* items,
    const int32_t* counts,
    const int32_t* members,
    const float* wts,
    void* __restrict__ ey,
    uint32_t dims,
    uint32_t inter,
    uint32_t experts,
    uint32_t pick_stride,
    uint32_t out_slot_stride,
    uint32_t out_f32
) {
    tfq3_pdl_wait();
    uint32_t rb = blockIdx.x, it = blockIdx.y;
    uint32_t n_items = static_cast<uint32_t>(counts[0]);
    if (it >= n_items) return;
    int32_t eid = items[3u * it];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    Tfq3ExpertMeta em = metas[eid];
    if (em.b_bits != BITS) return;
    uint32_t first = static_cast<uint32_t>(items[3u * it + 1u]);
    uint32_t nb = static_cast<uint32_t>(items[3u * it + 2u]);
    if (nb == 0u) return;
    if (nb > 64u) nb = 64u;

    bool has_prev = (it > 0u) && (items[3u * (it - 1u)] == eid);
    bool has_next = (it + 1u < n_items) && (items[3u * (it + 1u)] == eid);
    uint64_t w_pol = (!has_prev && !has_next) ? tfq3_l2_evict_first() : tfq3_l2_evict_normal();
    uint64_t x_pol = tfq3_l2_evict_last();

    uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
    uint32_t n_bc = inter >> 7, strip = rb * 8u + sg, r0 = rb * 128u;
    const uint32_t* wd = W + em.down_word_off + static_cast<uint64_t>(strip) * n_bc * (BITS * 2u) * 32ull;
    const __half* sd_p = scales + em.down_sc_off + static_cast<uint64_t>(rb) * n_bc;
    uint32_t st = tfq3_init_st<BITS>(wd, 0u, lane);
    int2 home = tfq3_frag_home(lane);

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
                const uint4* ap = reinterpret_cast<const uint4*>(
                    act_rot + static_cast<uint64_t>(first + rl) * inter + (bc << 7) + cl
                );
                v = tfq3_ld_u4_l2(ap, x_pol);
            }
            *reinterpret_cast<uint4*>(sm.ab.a + rl * 136u + cl) = v;
        }
        __syncthreads();
        tfq3_wmma_bc64<BITS>(wd, sd_p, bc, T, st, lane, home, nb, sm.ab.a, sm.ab.b[sg], acc, w_pol);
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
    for (uint32_t m = sg; m < nb; m += 8u) {
        const float* ys = sm.f + m * 128u;
        float4 v = make_float4(ys[lane], ys[lane + 32u], ys[lane + 64u], ys[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        uint32_t pair = static_cast<uint32_t>(members[first + m]);
        uint32_t row = pair / pick_stride;
        uint32_t s = pair - row * pick_stride;
        float o0 = v.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u);
        float o1 = v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u);
        float o2 = v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u);
        float o3 = v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u);
        if (wts != nullptr) {
            float rw = wts[pair];
            o0 *= rw; o1 *= rw; o2 *= rw; o3 *= rw;
        }
        uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + r0;
        tfq3_store(ey, base + lane +  0u, o0, out_f32);
        tfq3_store(ey, base + lane + 32u, o1, out_f32);
        tfq3_store(ey, base + lane + 64u, o2, out_f32);
        tfq3_store(ey, base + lane + 96u, o3, out_f32);
    }
}
