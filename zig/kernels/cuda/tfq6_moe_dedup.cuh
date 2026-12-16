// TensorFold TFQ coalesced SMEM/dedup 4-CTA/SM MoE decode kernels (10,256 B SMEM aliasing).
#pragma once
#include "tfq6_moe_smem.cuh"
// Prefill Prep-X: 4 bc blocks/CTA, loads x[row] once across all top_k slots.
extern "C" __global__ __launch_bounds__(256, 4) void tf_tfq6_moe_prep_x_a8_pf(
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const int32_t* __restrict__ picks,
    uint32_t* __restrict__ gx_i8, float* __restrict__ gx_sc,
    uint32_t* __restrict__ ux_i8, float* __restrict__ ux_sc,
    uint32_t dims, uint32_t experts, uint32_t top_k, uint32_t pick_stride, uint32_t x_stride, uint32_t in_f32
) {
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t bc = (blockIdx.x << 2) + (warp >> 1);
    uint32_t is_up = warp & 1u;
    uint32_t nbc = dims >> 7;
    if (bc >= nbc) return;
    uint32_t row = blockIdx.y;
    uint32_t col = bc * 128u + lane * 4u;
    float4 vx0 = tfq6_load4_x(x, static_cast<uint64_t>(row) * x_stride, col, dims, in_f32);
    const int32_t* row_picks = picks + static_cast<uint64_t>(row) * pick_stride;
    uint32_t dims_u32 = dims >> 2;
    for (uint32_t s = 0u; s < top_k; ++s) {
        int32_t eid = row_picks[s];
        if (eid < 0 || static_cast<uint32_t>(eid) >= experts) continue;
        uint64_t slot_flat = static_cast<uint64_t>(row) * top_k + s;
        Tfq6ExpertMeta em = metas[eid];
        float4 vx = vx0;
        if (!is_up) {
            vx = tfq6_mul_su(vx, su_sv, em.gate_su_off, col, (em.flags & 1u) != 0u);
            tfq6_fwht128_simd4(vx, lane);
            uint32_t pk; float sc; tfq6_quant_a8_warp(vx, pk, sc);
            gx_i8[slot_flat * dims_u32 + bc * 32u + lane] = pk;
            if (lane == 0u) gx_sc[slot_flat * nbc + bc] = sc;
        } else {
            vx = tfq6_mul_su(vx, su_sv, em.up_su_off, col, (em.flags & 4u) != 0u);
            tfq6_fwht128_simd4(vx, lane);
            uint32_t pk; float sc; tfq6_quant_a8_warp(vx, pk, sc);
            ux_i8[slot_flat * dims_u32 + bc * 32u + lane] = pk;
            if (lane == 0u) ux_sc[slot_flat * nbc + bc] = sc;
        }
    }
}

// Out-of-line multi-token (nb=2..4) SMEM F0 dot so nb=1 keeps <=64 regs (4 CTAs/SM).
__device__ __noinline__ void tfq6m_dot_smem_f0_nb24(
    const uint32_t* __restrict__ rw, const uint16_t* __restrict__ rsc,
    const uint32_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const uint32_t* __restrict__ s_slots, uint32_t nb,
    uint32_t nbc, uint32_t rate_x2, uint32_t* s_mem, uint32_t out_u32_off,
    uint32_t tid, uint32_t warp, uint32_t lane
) {
    uint32_t (*s_w)[1024] = reinterpret_cast<uint32_t (*)[1024]>(s_mem);
    float (*s_out)[128] = reinterpret_cast<float (*)[128]>(s_mem + out_u32_off);
    uint32_t g = lane >> 2, t = lane & 3u, dims_u32 = nbc << 5;
    uint32_t sl0 = s_slots[0], sl1 = s_slots[1];
    uint32_t sl2 = (nb > 2u) ? s_slots[2] : sl0;
    uint32_t sl3 = (nb > 3u) ? s_slots[3] : sl0;
    float a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f, a3 = 0.0f, b3 = 0.0f;
    auto red_i32 = [&](int32_t& v) { v += __shfl_xor_sync(0xFFFFFFFFu, v, 1); v += __shfl_xor_sync(0xFFFFFFFFu, v, 2); };
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    uint32_t tw = d.tw(), step_words = tw << 6;
    if (rate_x2 <= 4u) {
        uint32_t widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
        uint32_t m0 = tfq6_m0_ph(t), m1 = tfq6_m1_ph(t);
        uint32_t bpc = (rate_x2 == 1u) ? 4u : ((rate_x2 == 2u) ? 2u : 1u);
        uint32_t n_stages = (nbc + bpc - 1u) / bpc;
        auto load_st = [&](uint32_t st, uint4& reg, bool& active) {
            uint32_t bc0 = st * bpc, cnt = min(bpc, nbc - bc0);
            uint32_t n4 = cnt * (tw << 4);
            active = (tid < n4);
            if (active) reg = __ldg(reinterpret_cast<const uint4*>(rw + static_cast<uint64_t>(bc0) * step_words) + tid);
        };
        uint4 pref; bool act0;
        load_st(0u, pref, act0);
        if (act0) reinterpret_cast<uint4*>(s_w[0])[tid] = pref;
        __syncthreads();
        for (uint32_t st = 0u; st < n_stages; ++st) {
            uint32_t cur = st & 1u, nxt = cur ^ 1u;
            bool act_nxt = false;
            if (st + 1u < n_stages) load_st(st + 1u, pref, act_nxt);
            uint32_t bc0 = st * bpc, cnt = min(bpc, nbc - bc0);
            for (uint32_t bi = 0u; bi < cnt; ++bi) {
                uint32_t bc = bc0 + bi;
                const uint32_t* sw_bc = s_w[cur] + bi * step_words;
                float wsc = __half2float(*reinterpret_cast<const __half*>(&rsc[bc])) * d.unit;
                int32_t l0 = 0, h0 = 0, l1 = 0, h1 = 0, l2 = 0, h2 = 0, l3 = 0, h3 = 0;
                const uint32_t* xp0 = x_i8 + static_cast<uint64_t>(sl0) * dims_u32 + bc * 32u + t;
                const uint32_t* xp1 = x_i8 + static_cast<uint64_t>(sl1) * dims_u32 + bc * 32u + t;
                const uint32_t* xp2 = x_i8 + static_cast<uint64_t>(sl2) * dims_u32 + bc * 32u + t;
                const uint32_t* xp3 = x_i8 + static_cast<uint64_t>(sl3) * dims_u32 + bc * 32u + t;
                #pragma unroll 1
                for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                    uint32_t pkl, pkh;
                    tfq6_decode_f0_smem(sw_bc + (8u * tc8 + warp) * tw, tw, widx_lo, widx_hi, off, m0, m1, pkl, pkh);
                    uint32_t v0 = __ldg(xp0 + (tc8 << 2)), v1 = __ldg(xp1 + (tc8 << 2));
                    l0 = __dp4a(static_cast<int32_t>(pkl), static_cast<int32_t>(v0), l0);
                    h0 = __dp4a(static_cast<int32_t>(pkh), static_cast<int32_t>(v0), h0);
                    l1 = __dp4a(static_cast<int32_t>(pkl), static_cast<int32_t>(v1), l1);
                    h1 = __dp4a(static_cast<int32_t>(pkh), static_cast<int32_t>(v1), h1);
                    if (nb > 2u) {
                        uint32_t v2 = __ldg(xp2 + (tc8 << 2));
                        l2 = __dp4a(static_cast<int32_t>(pkl), static_cast<int32_t>(v2), l2);
                        h2 = __dp4a(static_cast<int32_t>(pkh), static_cast<int32_t>(v2), h2);
                    }
                    if (nb > 3u) {
                        uint32_t v3 = __ldg(xp3 + (tc8 << 2));
                        l3 = __dp4a(static_cast<int32_t>(pkl), static_cast<int32_t>(v3), l3);
                        h3 = __dp4a(static_cast<int32_t>(pkh), static_cast<int32_t>(v3), h3);
                    }
                }
                red_i32(l0); red_i32(h0); red_i32(l1); red_i32(h1);
                float f0 = wsc * __ldg(x_sc + static_cast<uint64_t>(sl0) * nbc + bc);
                float f1 = wsc * __ldg(x_sc + static_cast<uint64_t>(sl1) * nbc + bc);
                a0 = fmaf(static_cast<float>(l0), f0, a0); b0 = fmaf(static_cast<float>(h0), f0, b0);
                a1 = fmaf(static_cast<float>(l1), f1, a1); b1 = fmaf(static_cast<float>(h1), f1, b1);
                if (nb > 2u) {
                    red_i32(l2); red_i32(h2);
                    float f2 = wsc * __ldg(x_sc + static_cast<uint64_t>(sl2) * nbc + bc);
                    a2 = fmaf(static_cast<float>(l2), f2, a2); b2 = fmaf(static_cast<float>(h2), f2, b2);
                }
                if (nb > 3u) {
                    red_i32(l3); red_i32(h3);
                    float f3 = wsc * __ldg(x_sc + static_cast<uint64_t>(sl3) * nbc + bc);
                    a3 = fmaf(static_cast<float>(l3), f3, a3); b3 = fmaf(static_cast<float>(h3), f3, b3);
                }
            }
            if (st + 1u < n_stages) {
                if (act_nxt) reinterpret_cast<uint4*>(s_w[nxt])[tid] = pref;
                __syncthreads();
            }
        }
    } else {
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            const uint32_t* blk = rw + static_cast<uint64_t>(bc) * step_words;
            float wsc = __half2float(*reinterpret_cast<const __half*>(&rsc[bc])) * d.unit;
            int32_t l0 = 0, h0 = 0, l1 = 0, h1 = 0, l2 = 0, h2 = 0, l3 = 0, h3 = 0;
            for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                uint32_t pk_lo, pk_hi;
                if (rate_x2 <= 8u) tfq6_decode_steps_i8_dyn<false>(blk + (8u * tc8 + warp) * tw, d, lane, pk_lo, pk_hi);
                else               tfq6_decode_steps_i8_dyn<true>(blk + (8u * tc8 + warp) * tw, d, lane, pk_lo, pk_hi);
                uint32_t xoff = bc * 32u + tc8 * 4u + t;
                uint32_t v0 = __ldg(x_i8 + static_cast<uint64_t>(sl0) * dims_u32 + xoff);
                uint32_t v1 = __ldg(x_i8 + static_cast<uint64_t>(sl1) * dims_u32 + xoff);
                l0 = __dp4a(static_cast<int32_t>(pk_lo), static_cast<int32_t>(v0), l0);
                h0 = __dp4a(static_cast<int32_t>(pk_hi), static_cast<int32_t>(v0), h0);
                l1 = __dp4a(static_cast<int32_t>(pk_lo), static_cast<int32_t>(v1), l1);
                h1 = __dp4a(static_cast<int32_t>(pk_hi), static_cast<int32_t>(v1), h1);
                if (nb > 2u) {
                    uint32_t v2 = __ldg(x_i8 + static_cast<uint64_t>(sl2) * dims_u32 + xoff);
                    l2 = __dp4a(static_cast<int32_t>(pk_lo), static_cast<int32_t>(v2), l2);
                    h2 = __dp4a(static_cast<int32_t>(pk_hi), static_cast<int32_t>(v2), h2);
                }
                if (nb > 3u) {
                    uint32_t v3 = __ldg(x_i8 + static_cast<uint64_t>(sl3) * dims_u32 + xoff);
                    l3 = __dp4a(static_cast<int32_t>(pk_lo), static_cast<int32_t>(v3), l3);
                    h3 = __dp4a(static_cast<int32_t>(pk_hi), static_cast<int32_t>(v3), h3);
                }
            }
            red_i32(l0); red_i32(h0); red_i32(l1); red_i32(h1);
            float f0 = wsc * __ldg(x_sc + static_cast<uint64_t>(sl0) * nbc + bc);
            float f1 = wsc * __ldg(x_sc + static_cast<uint64_t>(sl1) * nbc + bc);
            a0 = fmaf(static_cast<float>(l0), f0, a0); b0 = fmaf(static_cast<float>(h0), f0, b0);
            a1 = fmaf(static_cast<float>(l1), f1, a1); b1 = fmaf(static_cast<float>(h1), f1, b1);
            if (nb > 2u) {
                red_i32(l2); red_i32(h2);
                float f2 = wsc * __ldg(x_sc + static_cast<uint64_t>(sl2) * nbc + bc);
                a2 = fmaf(static_cast<float>(l2), f2, a2); b2 = fmaf(static_cast<float>(h2), f2, b2);
            }
            if (nb > 3u) {
                red_i32(l3); red_i32(h3);
                float f3 = wsc * __ldg(x_sc + static_cast<uint64_t>(sl3) * nbc + bc);
                a3 = fmaf(static_cast<float>(l3), f3, a3); b3 = fmaf(static_cast<float>(h3), f3, b3);
            }
        }
    }
    __syncthreads();
    if (t == 0u) {
        s_out[0][warp * 16u + g] = a0; s_out[0][warp * 16u + g + 8u] = b0;
        s_out[1][warp * 16u + g] = a1; s_out[1][warp * 16u + g + 8u] = b1;
    }
    if (nb > 2u && t == 0u) { s_out[2][warp * 16u + g] = a2; s_out[2][warp * 16u + g + 8u] = b2; }
    if (nb > 3u && t == 0u) { s_out[3][warp * 16u + g] = a3; s_out[3][warp * 16u + g + 8u] = b3; }
}

// Decode dedup (TILE_BM=4, M=2..16): reads each shared expert once across verify rows.
extern "C" __global__ __launch_bounds__(256, 4) void tf_tfq6_moe_gu_smem_a8_dedup(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ gx_i8, const float* __restrict__ gx_sc,
    const uint32_t* __restrict__ ux_i8, const float* __restrict__ ux_sc,
    const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    uint32_t* __restrict__ act_i8, float* __restrict__ act_sc,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t act_mode, float param0, float param1
) {
    Tfq6MoeTile tl = tiles[blockIdx.y];
    if (tl.nb == 0u || tl.expert >= experts) return;
    uint32_t br = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    __shared__ alignas(16) uint32_t s_mem[2560];
    __shared__ uint32_t s_slots[4];
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    __syncthreads();
    uint32_t (*s_w)[1024] = reinterpret_cast<uint32_t (*)[1024]>(s_mem);
    float (*s_yg)[128] = reinterpret_cast<float (*)[128]>(s_mem + 2048u);
    float (*s_yu)[128] = reinterpret_cast<float (*)[128]>(s_mem);
    // Pass 0 gate -> s_yg (off 2048); Pass 1 up -> s_yu (off 0); single call site keeps regs low.
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t ex = tiles[blockIdx.y].expert;
        uint32_t nb_l = tiles[blockIdx.y].nb;
        uint32_t nbc = dims >> 7;
        uint32_t r2 = (pass == 0u) ? metas[ex].gate_rate_x2 : metas[ex].up_rate_x2;
        uint64_t woff = (pass == 0u) ? metas[ex].gate_word_off : metas[ex].up_word_off;
        uint64_t soff = (pass == 0u) ? metas[ex].gate_sc_off   : metas[ex].up_sc_off;
        const uint32_t* rw = words  + woff + static_cast<uint64_t>(br) * nbc * (256ull * r2);
        const uint16_t* sc = scales + soff + static_cast<uint64_t>(br) * nbc;
        const uint32_t* xi = (pass == 0u) ? gx_i8 : ux_i8;
        const float*    xs = (pass == 0u) ? gx_sc : ux_sc;
        if (nb_l == 1u) {
            uint32_t sl = s_slots[0];
            float lo, hi;
            tfq6m_dot_smem_f0(rw, sc, xi + static_cast<uint64_t>(sl) * (dims >> 2), xs + static_cast<uint64_t>(sl) * nbc,
                              nbc, r2, s_w, tid, warp, lane, lo, hi);
            if (pass == 1u) __syncthreads();
            if (t == 0u) {
                float (*so)[128] = (pass == 0u) ? s_yg : s_yu;
                so[0][warp * 16u + g] = lo; so[0][warp * 16u + g + 8u] = hi;
            }
        } else {
            tfq6m_dot_smem_f0_nb24(rw, sc, xi, xs, s_slots, nb_l, nbc, r2, s_mem, (pass == 0u) ? 2048u : 0u, tid, warp, lane);
        }
        __syncthreads();
    }
    if (warp < tiles[blockIdx.y].nb) {
        Tfq6ExpertMeta em = metas[tiles[blockIdx.y].expert];
        uint32_t col = br * 128u + lane * 4u;
        float4 vg = *reinterpret_cast<const float4*>(s_yg[warp] + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(s_yu[warp] + lane * 4u);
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
        uint32_t sl = s_slots[warp];
        act_i8[static_cast<uint64_t>(sl) * (inter >> 2) + br * 32u + lane] = pk;
        if (lane == 0u) act_sc[static_cast<uint64_t>(sl) * (inter >> 7) + br] = sc;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void tf_tfq6_moe_down_smem_a8_dedup(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ act_i8, const float* __restrict__ act_sc,
    const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32
) {
    Tfq6MoeTile tl = tiles[blockIdx.y];
    if (tl.nb == 0u) return;
    uint32_t br = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    if (tl.expert >= experts) {
        if (warp < tl.nb) {
            uint32_t col = br * 128u + lane * 4u;
            uint32_t sl = bucket_slots[tl.off + warp], row = sl / top_k, s = sl - row * top_k;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, make_float4(0,0,0,0), out_f32);
        }
        return;
    }
    __shared__ alignas(16) uint32_t s_mem[2048];
    __shared__ uint32_t s_slots[4];
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    __syncthreads();
    uint32_t (*s_w)[1024] = reinterpret_cast<uint32_t (*)[1024]>(s_mem);
    float (*s_y)[128] = reinterpret_cast<float (*)[128]>(s_mem);
    Tfq6ExpertMeta em = metas[tl.expert];
    uint32_t nbc = inter >> 7;
    const uint32_t* d_rw = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_sc = scales + em.down_sc_off  + static_cast<uint64_t>(br) * nbc;
    if (tl.nb == 1u) {
        uint32_t sl = s_slots[0];
        float dlo, dhi;
        tfq6m_dot_smem_f0(d_rw, d_sc, act_i8 + static_cast<uint64_t>(sl) * (inter >> 2), act_sc + static_cast<uint64_t>(sl) * nbc,
                          nbc, em.down_rate_x2, s_w, tid, warp, lane, dlo, dhi);
        __syncthreads();
        if (t == 0u) { s_y[0][warp * 16u + g] = dlo; s_y[0][warp * 16u + g + 8u] = dhi; }
    } else {
        tfq6m_dot_smem_f0_nb24(d_rw, d_sc, act_i8, act_sc, s_slots, tl.nb, nbc, em.down_rate_x2, s_mem, 0u, tid, warp, lane);
    }
    __syncthreads();
    if (warp < tl.nb) {
        uint32_t col = br * 128u + lane * 4u;
        float4 vy = *reinterpret_cast<const float4*>(s_y[warp] + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
        uint32_t sl = s_slots[warp], row = sl / top_k, s = sl - row * top_k;
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}
