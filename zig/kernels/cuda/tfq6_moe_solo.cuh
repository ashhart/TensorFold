// TensorFold TFQ solo M=1 MoE kernels (A16/A8 dp4a and Ergo).
#pragma once
#include "tfq6_moe.cuh"
// Fast zero-fine-bit (r2 <= 4: 0.5/1.0/1.5/2.0 bpw) decode: 0 fine shuffles, 0 multiplies.
__device__ __forceinline__ void tfq6_decode_steps_i8_f0(
    const uint32_t* __restrict__ tw, const Tfq6LaneDesc& d, uint32_t lane, uint32_t& pk_lo, uint32_t& pk_hi
) {
    uint32_t tw_n = d.p0 >> 24, widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
    uint32_t w0 = (lane < tw_n) ? __ldg(tw + lane) : 0u;
    uint32_t t0_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo - 1u);
    if (widx_lo == 0u) t0_lo = TFQ6_SEED;
    uint32_t t1_lo = __shfl_sync(0xFFFFFFFFu, w0, widx_lo);
    uint32_t t0_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi - 1u);
    uint32_t t1_hi = __shfl_sync(0xFFFFFFFFu, w0, widx_hi);
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;

    uint32_t ph = lane & 3u, m0 = tfq6_m0_ph(ph), m1 = tfq6_m1_ph(ph);
    uint32_t a_lo = x_lo * m0, b_lo_w = tfq6_ror18_7(x_lo) * m1;
    uint32_t s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu)
                   + (b_lo_w & 0x0F0F0F0Fu) + ((b_lo_w >> 4) & 0x0F0F0F0Fu);
    uint32_t a_hi = x_hi * m0, b_hi_w = tfq6_ror18_7(x_hi) * m1;
    uint32_t s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu)
                   + (b_hi_w & 0x0F0F0F0Fu) + ((b_hi_w >> 4) & 0x0F0F0F0Fu);
    pk_lo = (s4_lo + 0x62626262u) ^ 0x80808080u;
    pk_hi = (s4_hi + 0x62626262u) ^ 0x80808080u;
}

template <int MODE>
__device__ __forceinline__ void tfq6m_dp4a_chunk(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    uint32_t bc_base, uint32_t clen, const Tfq6LaneDesc& d,
    const uint32_t (*s_x8)[32], const float* s_xsc, uint32_t warp, uint32_t lane,
    float& acc_lo, float& acc_hi
) {
    uint32_t t = lane & 3u;
    for (uint32_t k = 0u; k < clen; ++k) {
        uint32_t bc = bc_base + k;
        const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (d.tw() << 6);
        float wsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
        float fsc = wsc * s_xsc[k];
        int32_t ilo = 0, ihi = 0;
        #pragma unroll 4
        for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
            uint32_t pk_lo, pk_hi;
            if constexpr (MODE == 0) tfq6_decode_steps_i8_f0(blk_w + (8u * tc8 + warp) * d.tw(), d, lane, pk_lo, pk_hi);
            else if constexpr (MODE == 1) tfq6_decode_steps_i8_dyn<false>(blk_w + (8u * tc8 + warp) * d.tw(), d, lane, pk_lo, pk_hi);
            else tfq6_decode_steps_i8_dyn<true>(blk_w + (8u * tc8 + warp) * d.tw(), d, lane, pk_lo, pk_hi);
            uint32_t vx = s_x8[k][tc8 * 4u + t];
            ilo = __dp4a(static_cast<int32_t>(pk_lo), static_cast<int32_t>(vx), ilo);
            ihi = __dp4a(static_cast<int32_t>(pk_hi), static_cast<int32_t>(vx), ihi);
        }
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 1);
        ilo += __shfl_xor_sync(0xFFFFFFFFu, ilo, 2);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 1);
        ihi += __shfl_xor_sync(0xFFFFFFFFu, ihi, 2);
        acc_lo = fmaf(static_cast<float>(ilo), fsc, acc_lo);
        acc_hi = fmaf(static_cast<float>(ihi), fsc, acc_hi);
    }
}

// Solo M=1 fused gate+up+SwiGLU (2 KiB SMEM, 0 LUT, ping-pong 8-block parallel rotation, 0 bit diffs vs batched).
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_moe_gu_swiglu(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const int32_t* __restrict__ picks, void* __restrict__ act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t x_stride, uint32_t act_mode, float param0, float param1, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ alignas(16) union {
        float x[8][128];
        struct { uint32_t x8[8][32]; float xsc[8]; } q;
        struct { float yg[128]; float yu[128]; } y;
    } sm;
    __shared__ Tfq6ExpertMeta s_em;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();

    uint32_t nbc = dims >> 7, in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool g_su = (s_em.flags & 1u) != 0u, u_su = (s_em.flags & 4u) != 0u;
    bool same_su = (!g_su && !u_su) || (g_su && u_su && s_em.gate_su_off == s_em.up_su_off);
    uint64_t x_base = static_cast<uint64_t>(row) * x_stride;
    float glo[1] = { 0.0f }, ghi[1] = { 0.0f }, ulo[1] = { 0.0f }, uhi[1] = { 0.0f };
    if ((flags & 16u) != 0u) {
        Tfq6LaneDesc dg = tfq6_make_lane_desc(s_em.gate_rate_x2, lane);
        Tfq6LaneDesc du = tfq6_make_lane_desc(s_em.up_rate_x2, lane);
        const uint32_t* grw = words + s_em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.gate_rate_x2);
        const uint16_t* grsc = scales + s_em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
        const uint32_t* urw = words + s_em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.up_rate_x2);
        const uint16_t* ursc = scales + s_em.up_sc_off + static_cast<uint64_t>(br) * nbc;
        for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
            uint32_t bc_w = bc_base + warp;
            if (bc_w < nbc) {
                uint32_t col = bc_w * 128u + lane * 4u;
                float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
                vx = tfq6_mul_su(vx, su_sv, s_em.gate_su_off, col, g_su);
                tfq6_fwht128_simd4(vx, lane);
                uint32_t pk; float sc; tfq6_quant_a8_warp(vx, pk, sc);
                sm.q.x8[warp][lane] = pk; if (lane == 0u) sm.q.xsc[warp] = sc;
            }
            __syncthreads();
            uint32_t clen = min(8u, nbc - bc_base);
            if (s_em.gate_rate_x2 <= 4u) tfq6m_dp4a_chunk<0>(grw, grsc, bc_base, clen, dg, sm.q.x8, sm.q.xsc, warp, lane, glo[0], ghi[0]);
            else if (s_em.gate_rate_x2 <= 8u) tfq6m_dp4a_chunk<1>(grw, grsc, bc_base, clen, dg, sm.q.x8, sm.q.xsc, warp, lane, glo[0], ghi[0]);
            else tfq6m_dp4a_chunk<2>(grw, grsc, bc_base, clen, dg, sm.q.x8, sm.q.xsc, warp, lane, glo[0], ghi[0]);
            if (!same_su) {
                __syncthreads();
                if (bc_w < nbc) {
                    uint32_t col = bc_w * 128u + lane * 4u;
                    float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
                    vx = tfq6_mul_su(vx, su_sv, s_em.up_su_off, col, u_su);
                    tfq6_fwht128_simd4(vx, lane);
                    uint32_t pk; float sc; tfq6_quant_a8_warp(vx, pk, sc);
                    sm.q.x8[warp][lane] = pk; if (lane == 0u) sm.q.xsc[warp] = sc;
                }
                __syncthreads();
            }
            if (s_em.up_rate_x2 <= 4u) tfq6m_dp4a_chunk<0>(urw, ursc, bc_base, clen, du, sm.q.x8, sm.q.xsc, warp, lane, ulo[0], uhi[0]);
            else if (s_em.up_rate_x2 <= 8u) tfq6m_dp4a_chunk<1>(urw, ursc, bc_base, clen, du, sm.q.x8, sm.q.xsc, warp, lane, ulo[0], uhi[0]);
            else tfq6m_dp4a_chunk<2>(urw, ursc, bc_base, clen, du, sm.q.x8, sm.q.xsc, warp, lane, ulo[0], uhi[0]);
            if (bc_base + 8u < nbc) __syncthreads();
        }
    } else if (same_su) {
        for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
            uint32_t bc_w = bc_base + warp;
            if (bc_w < nbc) {
                uint32_t col = bc_w * 128u + lane * 4u;
                float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
                vx = tfq6_mul_su(vx, su_sv, s_em.gate_su_off, col, g_su);
                tfq6_fwht128_simd4(vx, lane);
                *reinterpret_cast<float4*>(sm.x[warp] + lane * 4u) = vx;
            }
            __syncthreads();
            uint32_t clen = min(8u, nbc - bc_base);
            #pragma unroll 1
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                uint32_t r2 = (pass == 0u) ? s_em.gate_rate_x2 : s_em.up_rate_x2;
                uint64_t woff = (pass == 0u) ? s_em.gate_word_off : s_em.up_word_off;
                uint64_t scoff = (pass == 0u) ? s_em.gate_sc_off : s_em.up_sc_off;
                Tfq6LaneDesc d = tfq6_make_lane_desc(r2, lane);
                const uint32_t* rw = words + woff + static_cast<uint64_t>(br) * nbc * (256ull * r2);
                const uint16_t* rsc = scales + scoff + static_cast<uint64_t>(br) * nbc;
                float lo[1] = { (pass == 0u) ? glo[0] : ulo[0] }, hi[1] = { (pass == 0u) ? ghi[0] : uhi[0] };
                if (r2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(rw, rsc, bc_base, clen, d, sm.x, warp, lane, lo, hi, nbc);
                else tfq6m_small_chunk_step<1u, true>(rw, rsc, bc_base, clen, d, sm.x, warp, lane, lo, hi, nbc);
                if (pass == 0u) { glo[0] = lo[0]; ghi[0] = hi[0]; } else { ulo[0] = lo[0]; uhi[0] = hi[0]; }
            }
            if (bc_base + 8u < nbc) __syncthreads();
        }
    } else {
        #pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            bool hsu = (pass == 0u) ? g_su : u_su;
            uint32_t soff = (pass == 0u) ? s_em.gate_su_off : s_em.up_su_off;
            uint32_t r2 = (pass == 0u) ? s_em.gate_rate_x2 : s_em.up_rate_x2;
            uint64_t woff = (pass == 0u) ? s_em.gate_word_off : s_em.up_word_off;
            uint64_t scoff = (pass == 0u) ? s_em.gate_sc_off : s_em.up_sc_off;
            Tfq6LaneDesc d = tfq6_make_lane_desc(r2, lane);
            const uint32_t* rw = words + woff + static_cast<uint64_t>(br) * nbc * (256ull * r2);
            const uint16_t* rsc = scales + scoff + static_cast<uint64_t>(br) * nbc;
            float lo[1] = { 0.0f }, hi[1] = { 0.0f };
            for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
                uint32_t bc_w = bc_base + warp;
                if (bc_w < nbc) {
                    uint32_t col = bc_w * 128u + lane * 4u;
                    float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
                    vx = tfq6_mul_su(vx, su_sv, soff, col, hsu);
                    tfq6_fwht128_simd4(vx, lane);
                    *reinterpret_cast<float4*>(sm.x[warp] + lane * 4u) = vx;
                }
                __syncthreads();
                uint32_t clen = min(8u, nbc - bc_base);
                if (r2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(rw, rsc, bc_base, clen, d, sm.x, warp, lane, lo, hi, nbc);
                else tfq6m_small_chunk_step<1u, true>(rw, rsc, bc_base, clen, d, sm.x, warp, lane, lo, hi, nbc);
                __syncthreads();
            }
            if (pass == 0u) { glo[0] = lo[0]; ghi[0] = hi[0]; } else { ulo[0] = lo[0]; uhi[0] = hi[0]; }
        }
    }
    if ((flags & 16u) == 0u) {
        glo[0] += __shfl_xor_sync(0xFFFFFFFFu, glo[0], 1); glo[0] += __shfl_xor_sync(0xFFFFFFFFu, glo[0], 2);
        ghi[0] += __shfl_xor_sync(0xFFFFFFFFu, ghi[0], 1); ghi[0] += __shfl_xor_sync(0xFFFFFFFFu, ghi[0], 2);
        ulo[0] += __shfl_xor_sync(0xFFFFFFFFu, ulo[0], 1); ulo[0] += __shfl_xor_sync(0xFFFFFFFFu, ulo[0], 2);
        uhi[0] += __shfl_xor_sync(0xFFFFFFFFu, uhi[0], 1); uhi[0] += __shfl_xor_sync(0xFFFFFFFFu, uhi[0], 2);
    }
    __syncthreads();
    if (t == 0u) {
        sm.y.yg[warp * 16u + g] = glo[0]; sm.y.yg[warp * 16u + g + 8u] = ghi[0];
        sm.y.yu[warp * 16u + g] = ulo[0]; sm.y.yu[warp * 16u + g + 8u] = uhi[0];
    }
    __syncthreads();
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vg = *reinterpret_cast<const float4*>(sm.y.yg + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(sm.y.yu + lane * 4u);
        tfq6_fwht128_simd4(vg, lane); tfq6_fwht128_simd4(vu, lane);
        vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, (s_em.flags & 2u) != 0u);
        vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, (s_em.flags & 8u) != 0u);
        float4 va = make_float4(
            tfq6_activate(vg.x, vu.x, act_mode, param0, param1), tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
            tfq6_activate(vg.z, vu.z, act_mode, param0, param1), tfq6_activate(vg.w, vu.w, act_mode, param0, param1)
        );
        tfq6_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter, col, inter, va, act_f32);
    }
}

// Solo M=1 MoE down_proj (4 KiB SMEM, 0 LUT, writes zero on EP-in-TP eid=-1 sentinel, 0 bit diffs vs batched).
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_moe_down(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ act_in, const int32_t* __restrict__ picks, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t out_slot_stride, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    uint32_t out_f32 = (flags >> 1) & 1u, act_f32 = (flags >> 2) & 1u;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        if (warp == 0u) {
            uint32_t col = br * 128u + lane * 4u;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, make_float4(0.0f, 0.0f, 0.0f, 0.0f), out_f32);
        }
        return;
    }
    __shared__ alignas(16) union {
        float x[8][128];
        struct { uint32_t x8[8][32]; float xsc[8]; } q;
        float y[128];
    } sm;
    Tfq6ExpertMeta em = metas[eid];
    uint32_t nbc = inter >> 7;
    bool d_su = (em.flags & 16u) != 0u, d_sv = (em.flags & 32u) != 0u;
    const uint32_t* d_rw = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    Tfq6LaneDesc dd = tfq6_make_lane_desc(em.down_rate_x2, lane);
    uint64_t act_base = static_cast<uint64_t>(slot_flat) * inter;

    float lo[1] = { 0.0f }, hi[1] = { 0.0f };
    if ((flags & 16u) != 0u) {
        for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
            uint32_t bc_w = bc_base + warp;
            if (bc_w < nbc) {
                uint32_t col = bc_w * 128u + lane * 4u;
                float4 vx = tfq6_load4_x(act_in, act_base, col, inter, act_f32);
                vx = tfq6_mul_su(vx, su_sv, em.down_su_off, col, d_su);
                tfq6_fwht128_simd4(vx, lane);
                uint32_t pk; float sc; tfq6_quant_a8_warp(vx, pk, sc);
                sm.q.x8[warp][lane] = pk; if (lane == 0u) sm.q.xsc[warp] = sc;
            }
            __syncthreads();
            uint32_t clen = min(8u, nbc - bc_base);
            if (em.down_rate_x2 <= 4u) tfq6m_dp4a_chunk<0>(d_rw, d_sc, bc_base, clen, dd, sm.q.x8, sm.q.xsc, warp, lane, lo[0], hi[0]);
            else if (em.down_rate_x2 <= 8u) tfq6m_dp4a_chunk<1>(d_rw, d_sc, bc_base, clen, dd, sm.q.x8, sm.q.xsc, warp, lane, lo[0], hi[0]);
            else tfq6m_dp4a_chunk<2>(d_rw, d_sc, bc_base, clen, dd, sm.q.x8, sm.q.xsc, warp, lane, lo[0], hi[0]);
            if (bc_base + 8u < nbc) __syncthreads();
        }
    } else for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
        uint32_t bc_w = bc_base + warp;
        if (bc_w < nbc) {
            uint32_t col = bc_w * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(act_in, act_base, col, inter, act_f32);
            vx = tfq6_mul_su(vx, su_sv, em.down_su_off, col, d_su);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.x[warp] + lane * 4u) = vx;
        }
        __syncthreads();
        uint32_t clen = min(8u, nbc - bc_base);
        if (em.down_rate_x2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(d_rw, d_sc, bc_base, clen, dd, sm.x, warp, lane, lo, hi, nbc);
        else tfq6m_small_chunk_step<1u, true>(d_rw, d_sc, bc_base, clen, dd, sm.x, warp, lane, lo, hi, nbc);
        if (bc_base + 8u < nbc) __syncthreads();
    }
    if ((flags & 16u) == 0u) {
        lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 1); lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 2);
        hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 1); hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 2);
    }
    __syncthreads();
    if (t == 0u) { sm.y[warp * 16u + g] = lo[0]; sm.y[warp * 16u + g + 8u] = hi[0]; }
    __syncthreads();
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vy = *reinterpret_cast<const float4*>(sm.y + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, em.down_sv_off, col, d_sv);
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}

// Solo M=1 2-projection Ergo up_proj + bf16(relu(f32(u))^2) (4 KiB SMEM, 0 LUT, 0 bit diffs vs batched).
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_moe_ergo_up_relu2(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const int32_t* __restrict__ picks, void* __restrict__ act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t x_stride, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ alignas(16) union { float x[8][128]; float y[128]; } sm;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    Tfq6ExpertMeta em = metas[eid];
    uint32_t nbc = dims >> 7, in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool u_su = (em.flags & 4u) != 0u, u_sv = (em.flags & 8u) != 0u;
    const uint32_t* u_rw = words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    const uint16_t* u_sc = scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc;
    Tfq6LaneDesc du = tfq6_make_lane_desc(em.up_rate_x2, lane);
    uint64_t x_base = static_cast<uint64_t>(row) * x_stride;

    float lo[1] = { 0.0f }, hi[1] = { 0.0f };
    for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
        uint32_t bc_w = bc_base + warp;
        if (bc_w < nbc) {
            uint32_t col = bc_w * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
            vx = tfq6_mul_su(vx, su_sv, em.up_su_off, col, u_su);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.x[warp] + lane * 4u) = vx;
        }
        __syncthreads();
        uint32_t clen = min(8u, nbc - bc_base);
        if (em.up_rate_x2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(u_rw, u_sc, bc_base, clen, du, sm.x, warp, lane, lo, hi, nbc);
        else tfq6m_small_chunk_step<1u, true>(u_rw, u_sc, bc_base, clen, du, sm.x, warp, lane, lo, hi, nbc);
        if (bc_base + 8u < nbc) __syncthreads();
    }
    lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 1); lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 2);
    hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 1); hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 2);
    __syncthreads();
    if (t == 0u) { sm.y[warp * 16u + g] = lo[0]; sm.y[warp * 16u + g + 8u] = hi[0]; }
    __syncthreads();
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vu = *reinterpret_cast<const float4*>(sm.y + lane * 4u);
        tfq6_fwht128_simd4(vu, lane);
        vu = tfq6_mul_su(vu, su_sv, em.up_sv_off, col, u_sv);
        float4 va = make_float4(
            tfq6_relu2_bf16_f32(vu.x), tfq6_relu2_bf16_f32(vu.y),
            tfq6_relu2_bf16_f32(vu.z), tfq6_relu2_bf16_f32(vu.w)
        );
        tfq6_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter, col, inter, va, act_f32);
    }
}

// Bit-exact Ergo per-expert output RMSNorm + FP32 weighted top-k sum over parallel down_proj ey_f32.
extern "C" __global__ __launch_bounds__(256) void tf_tfq6_moe_ergo_finalize(
    const float* __restrict__ ey_f32, const void* __restrict__ expert_norm_w,
    const int32_t* __restrict__ picks, const float* __restrict__ weights, void* __restrict__ out,
    uint32_t dims, uint32_t experts, uint32_t top_k, uint32_t pick_stride,
    uint32_t weight_stride, uint32_t out_stride, float eps, uint32_t flags
) {
    if (dims == 0u || (dims & 127u) != 0u || dims > 8192u) return;
    const uint32_t row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t half = tid >> 7, local_col = tid & 127u, nbr = dims >> 7;
    const uint32_t n_owned = (half == 0u) ? ((nbr + 1u) >> 1) : (nbr >> 1);
    const bool out_f32 = ((flags >> 1) & 1u) != 0u, norm_bf16 = ((flags >> 3) & 1u) != 0u;
    __shared__ float s_red[8];
    float reg_acc[32];
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; ++k) reg_acc[k] = 0.0f;
    for (uint32_t s = 0u; s < top_k; ++s) {
        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
        if (eid < 0 || static_cast<uint32_t>(eid) >= experts) continue;
        float w_s = weights[static_cast<uint64_t>(row) * weight_stride + s];
        const float* src = ey_f32 + (static_cast<uint64_t>(row) * top_k + s) * dims;
        float sum_sq = 0.0f;
        for (uint32_t k = 0u; k < n_owned; ++k) {
            float val = src[((k << 1) | half) * 128u + local_col];
            sum_sq = fmaf(val, val, sum_sq);
        }
        float tot_sq = tfq6_block_sum_256(sum_sq, s_red, warp, lane);
        float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(tot_sq, static_cast<float>(dims)) + eps));
        #pragma unroll
        for (uint32_t k = 0u; k < 32u; ++k) {
            if (k < n_owned) {
                uint32_t col = ((k << 1) | half) * 128u + local_col;
                float nw = tfq6_load_norm_w(expert_norm_w, static_cast<uint64_t>(eid) * dims + col, norm_bf16);
                float yn = __bfloat162float(__float2bfloat16_rn(src[col] * inv_rms * nw));
                reg_acc[k] = fmaf(w_s, yn, reg_acc[k]);
            }
        }
    }
    const uint64_t out_base = static_cast<uint64_t>(row) * out_stride;
    #pragma unroll
    for (uint32_t k = 0u; k < 32u; ++k) {
        if (k < n_owned) {
            uint32_t col = ((k << 1) | half) * 128u + local_col;
            if (out_f32) reinterpret_cast<float*>(out)[out_base + col] = reg_acc[k];
            else {
                __nv_bfloat16 b = __float2bfloat16_rn(reg_acc[k]);
                reinterpret_cast<uint16_t*>(out)[out_base + col] = *reinterpret_cast<const uint16_t*>(&b);
            }
        }
    }
}
