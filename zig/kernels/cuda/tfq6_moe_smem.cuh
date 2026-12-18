// TensorFold TFQ coalesced SMEM zero-bias F0 MoE decode helpers and solo kernels.
#pragma once
#include "tfq6_common.cuh"
// Coalesced SMEM ping-pong zero-shfl F0 (r2 in 1..4) decode helpers and solo kernels.
__device__ __forceinline__ void tfq6_decode_f0_smem(
    const uint32_t* __restrict__ tw, uint32_t tw_n, uint32_t widx_lo, uint32_t widx_hi, uint32_t off,
    uint32_t m0, uint32_t m1, uint32_t& pk_lo, uint32_t& pk_hi
) {
    uint32_t t0_lo = (widx_lo == 0u) ? TFQ6_SEED : tw[widx_lo - 1u];
    uint32_t t1_lo = tw[widx_lo];
    uint32_t t0_hi = tw[widx_hi - 1u];
    uint32_t t1_hi = (widx_hi < tw_n) ? tw[widx_hi] : 0u;
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;
    uint32_t a_lo = x_lo * m0, b_lo_w = tfq6_ror18_7(x_lo) * m1;
    uint32_t s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu)
                   + (b_lo_w & 0x0F0F0F0Fu) + ((b_lo_w >> 4) & 0x0F0F0F0Fu);
    uint32_t a_hi = x_hi * m0, b_hi_w = tfq6_ror18_7(x_hi) * m1;
    uint32_t s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu)
                   + (b_hi_w & 0x0F0F0F0Fu) + ((b_hi_w >> 4) & 0x0F0F0F0Fu);
    pk_lo = (s4_lo + 0x62626262u) ^ 0x80808080u;
    pk_hi = (s4_hi + 0x62626262u) ^ 0x80808080u;
}

// Zero-bias LDS.128 F0 decoders (unsigned s4 in [0..60]; caller subtracts 30*sum(x) per bc).
__device__ __forceinline__ void tfq6_decode_r1_lds128_nb(
    const uint32_t* __restrict__ tw, uint32_t lane, uint32_t off, uint32_t m0, uint32_t m1,
    uint32_t& s4_lo, uint32_t& s4_hi
) {
    uint4 w = *reinterpret_cast<const uint4*>(tw);
    uint32_t t0_lo, t1_lo, t0_hi, t1_hi;
    if (lane < 8u)       { t0_lo = TFQ6_SEED; t1_lo = w.x; t0_hi = w.y; t1_hi = w.z; }
    else if (lane < 24u) { t0_lo = w.x;       t1_lo = w.y; t0_hi = w.z; t1_hi = w.w; }
    else                 { t0_lo = w.y;       t1_lo = w.z; t0_hi = w.w; t1_hi = 0u;  }
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;
    uint32_t a_lo = x_lo * m0, b_lo = tfq6_ror18_7(x_lo) * m1;
    uint32_t a_hi = x_hi * m0, b_hi = tfq6_ror18_7(x_hi) * m1;
    s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu) + (b_lo & 0x0F0F0F0Fu) + ((b_lo >> 4) & 0x0F0F0F0Fu);
    s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu) + (b_hi & 0x0F0F0F0Fu) + ((b_hi >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ void tfq6_decode_r2_lds128_nb(
    const uint32_t* __restrict__ tw, uint32_t lane, uint32_t off, uint32_t m0, uint32_t m1,
    uint32_t& s4_lo, uint32_t& s4_hi
) {
    uint4 w0 = *reinterpret_cast<const uint4*>(tw);
    uint4 w1 = *reinterpret_cast<const uint4*>(tw + 4u);
    uint32_t t0_lo, t1_lo, t0_hi, t1_hi;
    if (lane < 4u)       { t0_lo = TFQ6_SEED; t1_lo = w0.x; t0_hi = w0.w; t1_hi = w1.x; }
    else if (lane < 12u) { t0_lo = w0.x;      t1_lo = w0.y; t0_hi = w1.x; t1_hi = w1.y; }
    else if (lane < 20u) { t0_lo = w0.y;      t1_lo = w0.z; t0_hi = w1.y; t1_hi = w1.z; }
    else if (lane < 28u) { t0_lo = w0.z;      t1_lo = w0.w; t0_hi = w1.z; t1_hi = w1.w; }
    else                 { t0_lo = w0.w;      t1_lo = w1.x; t0_hi = w1.w; t1_hi = 0u;   }
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;
    uint32_t a_lo = x_lo * m0, b_lo = tfq6_ror18_7(x_lo) * m1;
    uint32_t a_hi = x_hi * m0, b_hi = tfq6_ror18_7(x_hi) * m1;
    s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu) + (b_lo & 0x0F0F0F0Fu) + ((b_lo >> 4) & 0x0F0F0F0Fu);
    s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu) + (b_hi & 0x0F0F0F0Fu) + ((b_hi >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ void tfq6_decode_f0_smem_nb(
    const uint32_t* __restrict__ tw, uint32_t tw_n, uint32_t widx_lo, uint32_t widx_hi, uint32_t off,
    uint32_t m0, uint32_t m1, uint32_t& s4_lo, uint32_t& s4_hi
) {
    uint32_t t0_lo = (widx_lo == 0u) ? TFQ6_SEED : tw[widx_lo - 1u];
    uint32_t t1_lo = tw[widx_lo];
    uint32_t t0_hi = tw[widx_hi - 1u];
    uint32_t t1_hi = (widx_hi < tw_n) ? tw[widx_hi] : 0u;
    uint32_t x_lo = __funnelshift_l(t1_lo, t0_lo, off) >> 14u;
    uint32_t x_hi = __funnelshift_l(t1_hi, t0_hi, off) >> 14u;
    uint32_t a_lo = x_lo * m0, b_lo = tfq6_ror18_7(x_lo) * m1;
    uint32_t a_hi = x_hi * m0, b_hi = tfq6_ror18_7(x_hi) * m1;
    s4_lo = (a_lo & 0x0F0F0F0Fu) + ((a_lo >> 4) & 0x0F0F0F0Fu) + (b_lo & 0x0F0F0F0Fu) + ((b_lo >> 4) & 0x0F0F0F0Fu);
    s4_hi = (a_hi & 0x0F0F0F0Fu) + ((a_hi >> 4) & 0x0F0F0F0Fu) + (b_hi & 0x0F0F0F0Fu) + ((b_hi >> 4) & 0x0F0F0F0Fu);
}

// Cold out-of-line fallback for r2 > 4 so hot F0 SMEM kernels stay <= 64 regs (4 CTAs/SM, 0 spills).
__device__ __noinline__ void tfq6m_dot_hi_rate(
    const uint32_t* __restrict__ rw, const uint16_t* __restrict__ rsc,
    const uint32_t* __restrict__ xp, const float* __restrict__ xsp,
    uint32_t nbc, uint32_t rate_x2, uint32_t warp, uint32_t lane,
    float& acc_lo, float& acc_hi
) {
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    uint32_t t = lane & 3u, tw = d.tw();
    acc_lo = 0.0f; acc_hi = 0.0f;
    if (rate_x2 <= 8u) {
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            const uint32_t* xb = xp + bc * 32u;
            const uint32_t* blk = rw + static_cast<uint64_t>(bc) * (tw << 6);
            float wsc = __half2float(*reinterpret_cast<const __half*>(&rsc[bc])) * d.unit;
            float fsc = wsc * __ldg(xsp + bc);
            int32_t ilo = 0, ihi = 0;
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t pk_lo, pk_hi;
                tfq6_decode_steps_i8_dyn<false>(blk + (8u * tc8 + warp) * tw, d, lane, pk_lo, pk_hi);
                uint32_t vx = __ldg(xb + tc8 * 4u + t);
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
    } else {
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            const uint32_t* xb = xp + bc * 32u;
            const uint32_t* blk = rw + static_cast<uint64_t>(bc) * (tw << 6);
            float wsc = __half2float(*reinterpret_cast<const __half*>(&rsc[bc])) * d.unit;
            float fsc = wsc * __ldg(xsp + bc);
            int32_t ilo = 0, ihi = 0;
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t pk_lo, pk_hi;
                tfq6_decode_steps_i8_dyn<true>(blk + (8u * tc8 + warp) * tw, d, lane, pk_lo, pk_hi);
                uint32_t vx = __ldg(xb + tc8 * 4u + t);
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
}

__device__ __forceinline__ void tfq6m_cp_stage(
    uint32_t* dst_s, const uint32_t* rw, uint32_t bc0, uint32_t nbc,
    uint32_t bpc, uint32_t tw, uint32_t step_w, uint32_t tid
) {
    uint32_t cnt = min(bpc, nbc - bc0);
    uint32_t n4 = cnt * (tw << 4);
    if (tid < n4) {
        tf_common::cp16(reinterpret_cast<uint4*>(dst_s) + tid,
                        reinterpret_cast<const uint4*>(rw + static_cast<uint64_t>(bc0) * step_w) + tid);
    }
}

__device__ __forceinline__ void tfq6m_dot_smem_f0(
    const uint32_t* __restrict__ rw, const uint16_t* __restrict__ rsc,
    const uint32_t* __restrict__ xp, const float* __restrict__ xsp,
    uint32_t nbc, uint32_t rate_x2, uint32_t (*s_w)[1024],
    uint32_t tid, uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi
) {
    if (rate_x2 <= 4u) {
        Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
        uint32_t t = lane & 3u, tw = d.tw(), step_w = tw << 6;
        uint32_t widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
        uint32_t m0 = tfq6_m0_ph(t), m1 = tfq6_m1_ph(t);
        uint32_t bpc = (rate_x2 == 1u) ? 4u : ((rate_x2 == 2u) ? 2u : 1u);
        uint32_t n_stages = (nbc + bpc - 1u) / bpc;
        tfq6m_cp_stage(s_w[0], rw, 0u, nbc, bpc, tw, step_w, tid);
        tf_common::cp_commit();
        acc_lo = 0.0f; acc_hi = 0.0f;
        for (uint32_t st = 0u; st < n_stages; ++st) {
            uint32_t cur = st & 1u, nxt = cur ^ 1u;
            uint32_t bc0 = st * bpc, cnt = min(bpc, nbc - bc0);
            if (st + 1u < n_stages) {
                tfq6m_cp_stage(s_w[nxt], rw, bc0 + bpc, nbc, bpc, tw, step_w, tid);
                tf_common::cp_commit();
                tf_common::cp_wait<1>();
            } else {
                tf_common::cp_wait<0>();
            }
            __syncthreads();
            for (uint32_t bi = 0u; bi < cnt; ++bi) {
                uint32_t bc = bc0 + bi;
                const uint32_t* sw_bc = s_w[cur] + bi * step_w;
                const uint32_t* xb = xp + bc * 32u + t;
                float wsc = __half2float(*reinterpret_cast<const __half*>(&rsc[bc])) * d.unit;
                float fsc = wsc * __ldg(xsp + bc);
                int32_t ilo = 0, ihi = 0, sx = 0;
                #pragma unroll 4
                for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                    uint32_t s4l, s4h;
                    tfq6_decode_f0_smem_nb(sw_bc + (8u * tc8 + warp) * tw, tw, widx_lo, widx_hi, off, m0, m1, s4l, s4h);
                    uint32_t vx = __ldg(xb + (tc8 << 2));
                    ilo = __dp4a(static_cast<int32_t>(s4l), static_cast<int32_t>(vx), ilo);
                    ihi = __dp4a(static_cast<int32_t>(s4h), static_cast<int32_t>(vx), ihi);
                    sx  = __dp4a(0x01010101, static_cast<int32_t>(vx), sx);
                }
                int32_t bcorr = 30 * sx;
                int32_t dlo = ilo - bcorr, dhi = ihi - bcorr;
                dlo += __shfl_xor_sync(0xFFFFFFFFu, dlo, 1);
                dlo += __shfl_xor_sync(0xFFFFFFFFu, dlo, 2);
                dhi += __shfl_xor_sync(0xFFFFFFFFu, dhi, 1);
                dhi += __shfl_xor_sync(0xFFFFFFFFu, dhi, 2);
                acc_lo = fmaf(static_cast<float>(dlo), fsc, acc_lo);
                acc_hi = fmaf(static_cast<float>(dhi), fsc, acc_hi);
            }
            if (st + 1u < n_stages) __syncthreads();
        }
    } else {
        tfq6m_dot_hi_rate(rw, rsc, xp, xsp, nbc, rate_x2, warp, lane, acc_lo, acc_hi);
    }
}

extern "C" __global__ __launch_bounds__(64) void tf_tfq6_moe_prep_x_a8(
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const int32_t* __restrict__ picks,
    uint32_t* __restrict__ gx_i8, float* __restrict__ gx_sc,
    uint32_t* __restrict__ ux_i8, float* __restrict__ ux_sc,
    uint32_t dims, uint32_t experts, uint32_t top_k, uint32_t pick_stride, uint32_t x_stride, uint32_t in_f32
) {
    uint32_t bc = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    Tfq6ExpertMeta em = metas[eid];
    uint32_t col = bc * 128u + lane * 4u, nbc = dims >> 7;
    float4 vx = tfq6_load4_x(x, static_cast<uint64_t>(row) * x_stride, col, dims, in_f32);
    if (warp == 0u) {
        vx = tfq6_mul_su(vx, su_sv, em.gate_su_off, col, (em.flags & 1u) != 0u);
        tfq6_fwht128_simd4(vx, lane);
        uint32_t pk; float sc; tfq6_quant_a8_warp(vx, pk, sc);
        gx_i8[static_cast<uint64_t>(slot_flat) * (dims >> 2) + bc * 32u + lane] = pk;
        if (lane == 0u) gx_sc[static_cast<uint64_t>(slot_flat) * nbc + bc] = sc;
    } else {
        vx = tfq6_mul_su(vx, su_sv, em.up_su_off, col, (em.flags & 4u) != 0u);
        tfq6_fwht128_simd4(vx, lane);
        uint32_t pk; float sc; tfq6_quant_a8_warp(vx, pk, sc);
        ux_i8[static_cast<uint64_t>(slot_flat) * (dims >> 2) + bc * 32u + lane] = pk;
        if (lane == 0u) ux_sc[static_cast<uint64_t>(slot_flat) * nbc + bc] = sc;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void tf_tfq6_moe_gu_smem_a8(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ gx_i8, const float* __restrict__ gx_sc,
    const uint32_t* __restrict__ ux_i8, const float* __restrict__ ux_sc,
    const int32_t* __restrict__ picks,
    uint32_t* __restrict__ act_i8, float* __restrict__ act_sc,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride,
    uint32_t act_mode, float param0, float param1
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    __shared__ uint32_t s_w[2][1024];
    __shared__ float s_yg[128], s_yu[128];
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    Tfq6ExpertMeta em = metas[eid];
    uint32_t nbc = dims >> 7;
    float glo, ghi, ulo, uhi;
    tfq6m_dot_smem_f0(
        words + em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.gate_rate_x2),
        scales + em.gate_sc_off + static_cast<uint64_t>(br) * nbc,
        gx_i8 + static_cast<uint64_t>(slot_flat) * (dims >> 2), gx_sc + static_cast<uint64_t>(slot_flat) * nbc,
        nbc, em.gate_rate_x2, s_w, tid, warp, lane, glo, ghi);
    __syncthreads();
    tfq6m_dot_smem_f0(
        words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2),
        scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc,
        ux_i8 + static_cast<uint64_t>(slot_flat) * (dims >> 2), ux_sc + static_cast<uint64_t>(slot_flat) * nbc,
        nbc, em.up_rate_x2, s_w, tid, warp, lane, ulo, uhi);
    if (t == 0u) {
        s_yg[warp * 16u + g] = glo; s_yg[warp * 16u + g + 8u] = ghi;
        s_yu[warp * 16u + g] = ulo; s_yu[warp * 16u + g + 8u] = uhi;
    }
    __syncthreads();
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vg = *reinterpret_cast<const float4*>(s_yg + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(s_yu + lane * 4u);
        tfq6_fwht128_simd4(vg, lane); tfq6_fwht128_simd4(vu, lane);
        vg = tfq6_mul_su(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
        vu = tfq6_mul_su(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
        float4 va = make_float4(
            tfq6_activate(vg.x, vu.x, act_mode, param0, param1), tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
            tfq6_activate(vg.z, vu.z, act_mode, param0, param1), tfq6_activate(vg.w, vu.w, act_mode, param0, param1)
        );
        va = tfq6_mul_su(va, su_sv, em.down_su_off, col, (em.flags & 16u) != 0u);
        tfq6_fwht128_simd4(va, lane);
        uint32_t pk; float sc; tfq6_quant_a8_warp(va, pk, sc);
        act_i8[static_cast<uint64_t>(slot_flat) * (inter >> 2) + br * 32u + lane] = pk;
        if (lane == 0u) act_sc[static_cast<uint64_t>(slot_flat) * (inter >> 7) + br] = sc;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void tf_tfq6_moe_down_smem_a8(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ act_i8, const float* __restrict__ act_sc,
    const int32_t* __restrict__ picks, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t out_slot_stride, uint32_t out_f32
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        if (warp == 0u) {
            uint32_t col = br * 128u + lane * 4u;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, make_float4(0,0,0,0), out_f32);
        }
        return;
    }
    __shared__ uint32_t s_w[2][1024];
    __shared__ float s_y[128];
    Tfq6ExpertMeta em = metas[eid];
    uint32_t nbc = inter >> 7;
    float acc_lo, acc_hi;
    tfq6m_dot_smem_f0(
        words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2),
        scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc,
        act_i8 + static_cast<uint64_t>(slot_flat) * (inter >> 2), act_sc + static_cast<uint64_t>(slot_flat) * nbc,
        nbc, em.down_rate_x2, s_w, tid, warp, lane, acc_lo, acc_hi);
    if (t == 0u) { s_y[warp * 16u + g] = acc_lo; s_y[warp * 16u + g + 8u] = acc_hi; }
    __syncthreads();
    if (warp == 0u) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vy = *reinterpret_cast<const float4*>(s_y + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}
