// TensorFold TFQ prefill TILE_BM=32 A8 MMA MoE kernels with multi-bc cp.async staging.
#pragma once
#include "tfq6_moe_dedup.cuh"
// Coalesced SMEM ping-pong zero-shfl F0 TILE_BM=32 A8 MMA prefill MoE (bit-exact).
struct __align__(16) Tfq6SmemA8Pref32 {
    alignas(16) uint32_t w[2][1024];
    alignas(16) uint8_t a8[32 * 144];
    alignas(16) float xsc[32];
};

__device__ __forceinline__ void tfq6m_proj_a8_32_smem(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su,
    const void* __restrict__ x_in, uint32_t x_stride, uint32_t dims_c, uint32_t in_f32,
    const uint32_t* __restrict__ s_slots, uint32_t top_k, uint32_t nbc, uint32_t rate_x2, uint32_t nb,
    Tfq6SmemA8Pref32& sm, float (&acc0)[8], float (&acc1)[8], uint32_t tid, uint32_t warp, uint32_t lane
) {
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    uint32_t g = lane >> 2, t = lane & 3u, tw = d.tw(), n4 = tw << 4;
    uint32_t widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
    uint32_t m0 = tfq6_m0_ph(t), m1 = tfq6_m1_ph(t);
    bool is_f0 = (rate_x2 <= 4u);
    if (is_f0 && tid < n4) reinterpret_cast<uint4*>(sm.w[0])[tid] = __ldg(reinterpret_cast<const uint4*>(row_w) + tid);
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        for (uint32_t rl = warp; rl < 32u; rl += 8u) {
            uint32_t pk = 0u; float sc = 0.0f;
            if (rl < nb) {
                uint32_t src_row = s_slots[rl] / top_k;
                uint32_t col = bc * 128u + lane * 4u;
                float4 vx = tfq6_load4_x(x_in, static_cast<uint64_t>(src_row) * x_stride, col, dims_c, in_f32);
                vx = tfq6_mul_su(vx, su_sv, su_off, col, has_su);
                tfq6_fwht128_simd4(vx, lane);
                tfq6_quant_a8_warp(vx, pk, sc);
            }
            *reinterpret_cast<uint32_t*>(sm.a8 + rl * 144u + lane * 4u) = pk;
            if (lane == 0u) sm.xsc[rl] = sc;
        }
        __syncthreads();
        uint32_t cur = bc & 1u, nxt = cur ^ 1u;
        uint4 pref;
        if (is_f0 && bc + 1u < nbc && tid < n4)
            pref = __ldg(reinterpret_cast<const uint4*>(row_w + static_cast<uint64_t>(bc + 1u) * (tw << 6)) + tid);
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
        int32_t d00[4]={0,0,0,0}, d01[4]={0,0,0,0}, d10[4]={0,0,0,0}, d11[4]={0,0,0,0};
        const uint32_t* blk = row_w + static_cast<uint64_t>(bc) * (tw << 6);
        #pragma unroll 1
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            uint32_t bl[2], bh[2];
            if (is_f0) {
                tfq6_decode_f0_smem(sm.w[cur] + (8u * (2u * tk) + warp) * tw, tw, widx_lo, widx_hi, off, m0, m1, bl[0], bh[0]);
                tfq6_decode_f0_smem(sm.w[cur] + (8u * (2u * tk + 1u) + warp) * tw, tw, widx_lo, widx_hi, off, m0, m1, bl[1], bh[1]);
            } else if (rate_x2 <= 8u) {
                tfq6_decode_steps_i8_dyn<false>(blk + (8u * (2u * tk) + warp) * tw, d, lane, bl[0], bh[0]);
                tfq6_decode_steps_i8_dyn<false>(blk + (8u * (2u * tk + 1u) + warp) * tw, d, lane, bl[1], bh[1]);
            } else {
                tfq6_decode_steps_i8_dyn<true>(blk + (8u * (2u * tk) + warp) * tw, d, lane, bl[0], bh[0]);
                tfq6_decode_steps_i8_dyn<true>(blk + (8u * (2u * tk + 1u) + warp) * tw, d, lane, bl[1], bh[1]);
            }
            const uint8_t* a0p = sm.a8 + g * 144u + tk * 32u + t * 4u;
            uint32_t a0[4] = { *reinterpret_cast<const uint32_t*>(a0p), *reinterpret_cast<const uint32_t*>(a0p + 8u*144u),
                               *reinterpret_cast<const uint32_t*>(a0p + 16u), *reinterpret_cast<const uint32_t*>(a0p + 8u*144u + 16u) };
            tfq6_mma_s8(d00, a0, bl); tfq6_mma_s8(d01, a0, bh);
            if (nb > 16u) {
                const uint8_t* a1p = a0p + 16u * 144u;
                uint32_t a1[4] = { *reinterpret_cast<const uint32_t*>(a1p), *reinterpret_cast<const uint32_t*>(a1p + 8u*144u),
                                   *reinterpret_cast<const uint32_t*>(a1p + 16u), *reinterpret_cast<const uint32_t*>(a1p + 8u*144u + 16u) };
                tfq6_mma_s8(d10, a1, bl); tfq6_mma_s8(d11, a1, bh);
            }
        }
        float s0 = fsc * sm.xsc[g], s1 = fsc * sm.xsc[g + 8u];
        acc0[0]=fmaf((float)d00[0],s0,acc0[0]); acc0[1]=fmaf((float)d00[1],s0,acc0[1]);
        acc0[2]=fmaf((float)d00[2],s1,acc0[2]); acc0[3]=fmaf((float)d00[3],s1,acc0[3]);
        acc0[4]=fmaf((float)d01[0],s0,acc0[4]); acc0[5]=fmaf((float)d01[1],s0,acc0[5]);
        acc0[6]=fmaf((float)d01[2],s1,acc0[6]); acc0[7]=fmaf((float)d01[3],s1,acc0[7]);
        if (nb > 16u) {
            float s2 = fsc * sm.xsc[g + 16u], s3 = fsc * sm.xsc[g + 24u];
            acc1[0]=fmaf((float)d10[0],s2,acc1[0]); acc1[1]=fmaf((float)d10[1],s2,acc1[1]);
            acc1[2]=fmaf((float)d10[2],s3,acc1[2]); acc1[3]=fmaf((float)d10[3],s3,acc1[3]);
            acc1[4]=fmaf((float)d11[0],s2,acc1[4]); acc1[5]=fmaf((float)d11[1],s2,acc1[5]);
            acc1[6]=fmaf((float)d11[2],s3,acc1[6]); acc1[7]=fmaf((float)d11[3],s3,acc1[7]);
        }
        if (bc + 1u < nbc) {
            if (is_f0 && tid < n4) reinterpret_cast<uint4*>(sm.w[nxt])[tid] = pref;
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_a8_32(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    uint32_t* __restrict__ act_i8, float* __restrict__ act_sc,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t x_stride,
    uint32_t act_mode, float param0, float param1, uint32_t in_f32
) {
    Tfq6MoeTile tl = tiles[blockIdx.x];
    if (tl.nb == 0u || tl.expert >= experts) return;
    uint32_t br = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ uint32_t s_slots[32];
    __shared__ Tfq6SmemA8Pref32 sm;
    __shared__ alignas(16) float s_yg[32][128];
    __shared__ alignas(16) float s_yu[32][128];
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    __syncthreads();
    Tfq6ExpertMeta em = metas[tl.expert];
    uint32_t nbc = dims >> 7;
    const uint32_t* g_rw = words + em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.gate_rate_x2);
    const uint32_t* u_rw = words + em.up_word_off   + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    const uint16_t* g_sc = scales + em.gate_sc_off  + static_cast<uint64_t>(br) * nbc;
    const uint16_t* u_sc = scales + em.up_sc_off    + static_cast<uint64_t>(br) * nbc;
    float ag0[8]={0}, ag1[8]={0}, au0[8]={0}, au1[8]={0};
    tfq6m_proj_a8_32_smem(g_rw, g_sc, su_sv, em.gate_su_off, (em.flags&1u)!=0u, x, x_stride, dims, in_f32, s_slots, top_k, nbc, em.gate_rate_x2, tl.nb, sm, ag0, ag1, tid, warp, lane);
    __syncthreads();
    tfq6m_proj_a8_32_smem(u_rw, u_sc, su_sv, em.up_su_off, (em.flags&4u)!=0u, x, x_stride, dims, in_f32, s_slots, top_k, nbc, em.up_rate_x2, tl.nb, sm, au0, au1, tid, warp, lane);
    __syncthreads();
    uint32_t g = lane >> 2, t2 = (lane & 3u) << 1, c0 = warp * 16u + t2;
    if (g < tl.nb) {
        s_yg[g][c0]=ag0[0]; s_yg[g][c0+1]=ag0[1]; s_yg[g][c0+8]=ag0[4]; s_yg[g][c0+9]=ag0[5];
        s_yu[g][c0]=au0[0]; s_yu[g][c0+1]=au0[1]; s_yu[g][c0+8]=au0[4]; s_yu[g][c0+9]=au0[5];
    }
    if (g + 8u < tl.nb) {
        s_yg[g+8u][c0]=ag0[2]; s_yg[g+8u][c0+1]=ag0[3]; s_yg[g+8u][c0+8]=ag0[6]; s_yg[g+8u][c0+9]=ag0[7];
        s_yu[g+8u][c0]=au0[2]; s_yu[g+8u][c0+1]=au0[3]; s_yu[g+8u][c0+8]=au0[6]; s_yu[g+8u][c0+9]=au0[7];
    }
    if (g + 16u < tl.nb) {
        s_yg[g+16u][c0]=ag1[0]; s_yg[g+16u][c0+1]=ag1[1]; s_yg[g+16u][c0+8]=ag1[4]; s_yg[g+16u][c0+9]=ag1[5];
        s_yu[g+16u][c0]=au1[0]; s_yu[g+16u][c0+1]=au1[1]; s_yu[g+16u][c0+8]=au1[4]; s_yu[g+16u][c0+9]=au1[5];
    }
    if (g + 24u < tl.nb) {
        s_yg[g+24u][c0]=ag1[2]; s_yg[g+24u][c0+1]=ag1[3]; s_yg[g+24u][c0+8]=ag1[6]; s_yg[g+24u][c0+9]=ag1[7];
        s_yu[g+24u][c0]=au1[2]; s_yu[g+24u][c0+1]=au1[3]; s_yu[g+24u][c0+8]=au1[6]; s_yu[g+24u][c0+9]=au1[7];
    }
    __syncthreads();
    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vg = *reinterpret_cast<const float4*>(s_yg[rl] + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(s_yu[rl] + lane * 4u);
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
        uint32_t sl = s_slots[rl];
        act_i8[static_cast<uint64_t>(sl) * (inter >> 2) + br * 32u + lane] = pk;
        if (lane == 0u) act_sc[static_cast<uint64_t>(sl) * (inter >> 7) + br] = sc;
    }
}

// Multi-bc cp.async prefill staging (4 bc for r2=1, 2 bc for r2=2) with double-buffered a8 and unioned SMEM.

struct Tfq6W4Pref32Stage {
    alignas(16) uint32_t w[2][1024];
    alignas(16) uint8_t  a8[2][32 * 144];
    alignas(16) float    xsc[2][32];
};
union Tfq6W4Pref32GuSmem {
    Tfq6W4Pref32Stage st;
    struct { alignas(16) float yg[32][128]; alignas(16) float yu[32][128]; } ep;
};
union Tfq6W4Pref32DnSmem {
    Tfq6W4Pref32Stage st;
    alignas(16) float y[32][128];
};

__device__ __forceinline__ void tfq6m_proj_a8_32_pre(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint32_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const uint32_t* __restrict__ s_slots, uint32_t nbc, uint32_t rate_x2, uint32_t nb,
    Tfq6W4Pref32Stage& sm, float (&acc0)[8], float (&acc1)[8], uint32_t tid, uint32_t warp, uint32_t lane
) {
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    uint32_t g = lane >> 2, t = lane & 3u, tw = d.tw();
    uint32_t widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
    uint32_t m0 = tfq6_m0_ph(t), m1 = tfq6_m1_ph(t);
    bool is_f0 = (rate_x2 <= 4u);
    uint32_t step = (rate_x2 == 1u) ? 4u : ((rate_x2 == 2u) ? 2u : 1u);
    uint32_t bc_words = tw << 6;
    uint32_t dims_u32 = nbc << 5;
    uint32_t a_row = tid >> 3, a_vec = tid & 7u;
    uint32_t sl_a = (a_row < nb) ? s_slots[a_row] : 0u;
    uint32_t sl_sc = (tid < nb) ? s_slots[tid] : 0u;

    auto issue_a = [&](uint32_t bc, uint32_t st_a) {
        uint4* dst = reinterpret_cast<uint4*>(sm.a8[st_a] + a_row * 144u) + a_vec;
        if (a_row < nb) {
            const uint4* src = reinterpret_cast<const uint4*>(x_i8 + static_cast<uint64_t>(sl_a) * dims_u32 + bc * 32u) + a_vec;
            tf_common::cp16_ca(dst, src);
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 32u) sm.xsc[st_a][tid] = (tid < nb) ? __ldg(x_sc + static_cast<uint64_t>(sl_sc) * nbc + bc) : 0.0f;
    };
    auto issue_w = [&](uint32_t ch, uint32_t st_w) {
        if (!is_f0) return;
        uint32_t bc0 = ch * step;
        uint32_t clen = min(step, nbc - bc0);
        uint32_t n4 = clen * (tw << 4);
        if (tid < n4) {
            const uint4* src = reinterpret_cast<const uint4*>(row_w + static_cast<uint64_t>(bc0) * bc_words) + tid;
            uint4* dst = reinterpret_cast<uint4*>(sm.w[st_w]) + tid;
            tf_common::cp16_cg_l2_128b(dst, src);
        }
    };

    issue_a(0u, 0u); issue_w(0u, 0u); tf_common::cp_commit(); tf_common::cp_wait<0>(); __syncthreads();
    uint32_t nchunks = (nbc + step - 1u) / step;
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        uint32_t st_a = bc & 1u, nxt_a = st_a ^ 1u;
        uint32_t ch = (step == 4u) ? (bc >> 2) : ((step == 2u) ? (bc >> 1) : bc);
        uint32_t bi = bc - ch * step;
        uint32_t st_w = ch & 1u;
        if (bc + 1u < nbc) {
            issue_a(bc + 1u, nxt_a);
            if (bi + 1u == step && ch + 1u < nchunks) issue_w(ch + 1u, st_w ^ 1u);
            tf_common::cp_commit();
        }
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
        int32_t d00[4]={0,0,0,0}, d01[4]={0,0,0,0}, d10[4]={0,0,0,0}, d11[4]={0,0,0,0};
        const uint32_t* sw_bc = sm.w[st_w] + bi * bc_words;
        const uint32_t* blk = row_w + static_cast<uint64_t>(bc) * bc_words;
        #pragma unroll
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            uint32_t bl[2], bh[2];
            if (is_f0) {
                tfq6_decode_f0_smem(sw_bc + (8u * (2u * tk) + warp) * tw, tw, widx_lo, widx_hi, off, m0, m1, bl[0], bh[0]);
                tfq6_decode_f0_smem(sw_bc + (8u * (2u * tk + 1u) + warp) * tw, tw, widx_lo, widx_hi, off, m0, m1, bl[1], bh[1]);
            } else if (rate_x2 <= 8u) {
                tfq6_decode_steps_i8_dyn<false>(blk + (8u * (2u * tk) + warp) * tw, d, lane, bl[0], bh[0]);
                tfq6_decode_steps_i8_dyn<false>(blk + (8u * (2u * tk + 1u) + warp) * tw, d, lane, bl[1], bh[1]);
            } else {
                tfq6_decode_steps_i8_dyn<true>(blk + (8u * (2u * tk) + warp) * tw, d, lane, bl[0], bh[0]);
                tfq6_decode_steps_i8_dyn<true>(blk + (8u * (2u * tk + 1u) + warp) * tw, d, lane, bl[1], bh[1]);
            }
            const uint8_t* a0p = sm.a8[st_a] + g * 144u + tk * 32u + t * 4u;
            uint32_t a0[4] = { *reinterpret_cast<const uint32_t*>(a0p), *reinterpret_cast<const uint32_t*>(a0p + 8u * 144u),
                               *reinterpret_cast<const uint32_t*>(a0p + 16u), *reinterpret_cast<const uint32_t*>(a0p + 8u * 144u + 16u) };
            tfq6_mma_s8(d00, a0, bl); tfq6_mma_s8(d01, a0, bh);
            if (nb > 16u) {
                const uint8_t* a1p = a0p + 16u * 144u;
                uint32_t a1[4] = { *reinterpret_cast<const uint32_t*>(a1p), *reinterpret_cast<const uint32_t*>(a1p + 8u * 144u),
                                   *reinterpret_cast<const uint32_t*>(a1p + 16u), *reinterpret_cast<const uint32_t*>(a1p + 8u * 144u + 16u) };
                tfq6_mma_s8(d10, a1, bl); tfq6_mma_s8(d11, a1, bh);
            }
        }
        {
            float s0 = fsc * sm.xsc[st_a][g], s1 = fsc * sm.xsc[st_a][g + 8u];
            acc0[0]=fmaf((float)d00[0],s0,acc0[0]); acc0[1]=fmaf((float)d00[1],s0,acc0[1]);
            acc0[2]=fmaf((float)d00[2],s1,acc0[2]); acc0[3]=fmaf((float)d00[3],s1,acc0[3]);
            acc0[4]=fmaf((float)d01[0],s0,acc0[4]); acc0[5]=fmaf((float)d01[1],s0,acc0[5]);
            acc0[6]=fmaf((float)d01[2],s1,acc0[6]); acc0[7]=fmaf((float)d01[3],s1,acc0[7]);
            if (nb > 16u) {
                float s2 = fsc * sm.xsc[st_a][g + 16u], s3 = fsc * sm.xsc[st_a][g + 24u];
                acc1[0]=fmaf((float)d10[0],s2,acc1[0]); acc1[1]=fmaf((float)d10[1],s2,acc1[1]);
                acc1[2]=fmaf((float)d10[2],s3,acc1[2]); acc1[3]=fmaf((float)d10[3],s3,acc1[3]);
                acc1[4]=fmaf((float)d11[0],s2,acc1[4]); acc1[5]=fmaf((float)d11[1],s2,acc1[5]);
                acc1[6]=fmaf((float)d11[2],s3,acc1[6]); acc1[7]=fmaf((float)d11[3],s3,acc1[7]);
            }
        }
        if (bc + 1u < nbc) { tf_common::cp_wait<0>(); __syncthreads(); }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_a8_32(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ act_i8, const float* __restrict__ act_sc,
    const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32
) {
    // Swapped L2-hot grid: blockIdx.x = br (0..dims/128-1), blockIdx.y = tile
    Tfq6MoeTile tl = tiles[blockIdx.y];
    if (tl.nb == 0u) return;
    uint32_t br = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (tl.expert >= experts) {
        uint32_t col = br * 128u + lane * 4u;
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
            uint32_t sl = bucket_slots[tl.off + rl], row = sl / top_k, s = sl - row * top_k;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, z, out_f32);
        }
        return;
    }
    __shared__ uint32_t s_slots[32];
    __shared__ Tfq6W4Pref32DnSmem smem;
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    __syncthreads();
    Tfq6ExpertMeta em = metas[tl.expert];
    uint32_t nbc = inter >> 7;
    const uint32_t* d_rw = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_sc = scales + em.down_sc_off  + static_cast<uint64_t>(br) * nbc;
    float acc0[8]={0}, acc1[8]={0};
    tfq6m_proj_a8_32_pre(d_rw, d_sc, act_i8, act_sc, s_slots, nbc, em.down_rate_x2, tl.nb, smem.st, acc0, acc1, tid, warp, lane);
    __syncthreads();
    uint32_t g = lane >> 2, t2 = (lane & 3u) << 1, c0 = warp * 16u + t2;
    if (g < tl.nb) { smem.y[g][c0]=acc0[0]; smem.y[g][c0+1]=acc0[1]; smem.y[g][c0+8]=acc0[4]; smem.y[g][c0+9]=acc0[5]; }
    if (g + 8u < tl.nb) { smem.y[g+8u][c0]=acc0[2]; smem.y[g+8u][c0+1]=acc0[3]; smem.y[g+8u][c0+8]=acc0[6]; smem.y[g+8u][c0+9]=acc0[7]; }
    if (g + 16u < tl.nb) { smem.y[g+16u][c0]=acc1[0]; smem.y[g+16u][c0+1]=acc1[1]; smem.y[g+16u][c0+8]=acc1[4]; smem.y[g+16u][c0+9]=acc1[5]; }
    if (g + 24u < tl.nb) { smem.y[g+24u][c0]=acc1[2]; smem.y[g+24u][c0+1]=acc1[3]; smem.y[g+24u][c0+8]=acc1[6]; smem.y[g+24u][c0+9]=acc1[7]; }
    __syncthreads();
    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vy = *reinterpret_cast<const float4*>(smem.y[rl] + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
        uint32_t sl = s_slots[rl], row = sl / top_k, s = sl - row * top_k;
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_a8_32_pre(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ gx_i8, const float* __restrict__ gx_sc,
    const uint32_t* __restrict__ ux_i8, const float* __restrict__ ux_sc,
    const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    uint32_t* __restrict__ act_i8, float* __restrict__ act_sc,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t act_mode, float param0, float param1
) {
    // Swapped L2-hot grid: blockIdx.x = br (0..inter/128-1), blockIdx.y = tile
    Tfq6MoeTile tl = tiles[blockIdx.y];
    if (tl.nb == 0u || tl.expert >= experts) return;
    uint32_t br = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ uint32_t s_slots[32];
    __shared__ Tfq6W4Pref32GuSmem smem;
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    __syncthreads();
    Tfq6ExpertMeta em = metas[tl.expert];
    uint32_t nbc = dims >> 7;
    const uint32_t* g_rw = words + em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.gate_rate_x2);
    const uint32_t* u_rw = words + em.up_word_off   + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    const uint16_t* g_sc = scales + em.gate_sc_off  + static_cast<uint64_t>(br) * nbc;
    const uint16_t* u_sc = scales + em.up_sc_off    + static_cast<uint64_t>(br) * nbc;
    float ag0[8]={0}, ag1[8]={0}, au0[8]={0}, au1[8]={0};
    tfq6m_proj_a8_32_pre(g_rw, g_sc, gx_i8, gx_sc, s_slots, nbc, em.gate_rate_x2, tl.nb, smem.st, ag0, ag1, tid, warp, lane);
    __syncthreads();
    tfq6m_proj_a8_32_pre(u_rw, u_sc, ux_i8, ux_sc, s_slots, nbc, em.up_rate_x2, tl.nb, smem.st, au0, au1, tid, warp, lane);
    __syncthreads();
    uint32_t g = lane >> 2, t2 = (lane & 3u) << 1, c0 = warp * 16u + t2;
    if (g < tl.nb) { smem.ep.yg[g][c0]=ag0[0]; smem.ep.yg[g][c0+1]=ag0[1]; smem.ep.yg[g][c0+8]=ag0[4]; smem.ep.yg[g][c0+9]=ag0[5]; smem.ep.yu[g][c0]=au0[0]; smem.ep.yu[g][c0+1]=au0[1]; smem.ep.yu[g][c0+8]=au0[4]; smem.ep.yu[g][c0+9]=au0[5]; }
    if (g + 8u < tl.nb) { smem.ep.yg[g+8u][c0]=ag0[2]; smem.ep.yg[g+8u][c0+1]=ag0[3]; smem.ep.yg[g+8u][c0+8]=ag0[6]; smem.ep.yg[g+8u][c0+9]=ag0[7]; smem.ep.yu[g+8u][c0]=au0[2]; smem.ep.yu[g+8u][c0+1]=au0[3]; smem.ep.yu[g+8u][c0+8]=au0[6]; smem.ep.yu[g+8u][c0+9]=au0[7]; }
    if (g + 16u < tl.nb) { smem.ep.yg[g+16u][c0]=ag1[0]; smem.ep.yg[g+16u][c0+1]=ag1[1]; smem.ep.yg[g+16u][c0+8]=ag1[4]; smem.ep.yg[g+16u][c0+9]=ag1[5]; smem.ep.yu[g+16u][c0]=au1[0]; smem.ep.yu[g+16u][c0+1]=au1[1]; smem.ep.yu[g+16u][c0+8]=au1[4]; smem.ep.yu[g+16u][c0+9]=au1[5]; }
    if (g + 24u < tl.nb) { smem.ep.yg[g+24u][c0]=ag1[2]; smem.ep.yg[g+24u][c0+1]=ag1[3]; smem.ep.yg[g+24u][c0+8]=ag1[6]; smem.ep.yg[g+24u][c0+9]=ag1[7]; smem.ep.yu[g+24u][c0]=au1[2]; smem.ep.yu[g+24u][c0+1]=au1[3]; smem.ep.yu[g+24u][c0+8]=au1[6]; smem.ep.yu[g+24u][c0+9]=au1[7]; }
    __syncthreads();
    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vg = *reinterpret_cast<const float4*>(smem.ep.yg[rl] + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(smem.ep.yu[rl] + lane * 4u);
        tfq6_fwht128_simd4(vg, lane); tfq6_fwht128_simd4(vu, lane);
        vg = tfq6_mul_su(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
        vu = tfq6_mul_su(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
        float4 va = make_float4(tfq6_activate(vg.x,vu.x,act_mode,param0,param1), tfq6_activate(vg.y,vu.y,act_mode,param0,param1),
                                tfq6_activate(vg.z,vu.z,act_mode,param0,param1), tfq6_activate(vg.w,vu.w,act_mode,param0,param1));
        va = tfq6_mul_su(va, su_sv, em.down_su_off, col, (em.flags & 16u) != 0u);
        tfq6_fwht128_simd4(va, lane);
        uint32_t pk; float sc; tfq6_quant_a8_warp(va, pk, sc);
        uint32_t sl = s_slots[rl];
        act_i8[static_cast<uint64_t>(sl) * (inter >> 2) + br * 32u + lane] = pk;
        if (lane == 0u) act_sc[static_cast<uint64_t>(sl) * (inter >> 7) + br] = sc;
    }
}

// TILE_BM=64 prefill down kernel (0 spills, halves TFQ weight reads and decodes on 4K-chunk experts).
struct Tfq6Pre64Smem {
    alignas(16) uint8_t  a8[2][64 * 144];
    alignas(16) uint32_t w[2][1024];
    alignas(16) float    xsc[2][64];
};

__device__ __forceinline__ void tfq6m_proj_a8_64_pre(
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc,
    const uint32_t* __restrict__ x_i8, const float* __restrict__ x_sc,
    const uint32_t* __restrict__ s_slots, uint32_t nb,
    uint32_t nbc, uint32_t rate_x2, Tfq6Pre64Smem& sm,
    uint32_t tid, uint32_t warp, uint32_t lane,
    float (&acc)[4][8]
) {
    Tfq6LaneDesc d = tfq6_make_lane_desc(rate_x2, lane);
    uint32_t g = lane >> 2, t = lane & 3u, tw = d.tw();
    uint32_t widx_lo = d.p0 & 0xFFu, widx_hi = (d.p0 >> 8) & 0xFFu, off = (d.p0 >> 16) & 0xFFu;
    uint32_t m0 = tfq6_m0_ph(t), m1 = tfq6_m1_ph(t);
    bool is_f0 = (rate_x2 <= 4u);
    uint32_t step = (rate_x2 == 1u) ? 4u : ((rate_x2 == 2u) ? 2u : 1u);
    uint32_t bc_words = tw << 6;
    uint32_t dims_u32 = nbc << 5;
    uint32_t a_row = tid >> 3, a_vec = tid & 7u;
    uint32_t sl_a0 = (a_row < nb) ? s_slots[a_row] : 0u;
    uint32_t sl_a1 = (a_row + 32u < nb) ? s_slots[a_row + 32u] : 0u;
    uint32_t sl_sc = (tid < nb) ? s_slots[tid] : 0u;

    auto issue_a = [&](uint32_t bc, uint32_t st_a) {
        uint4* dst0 = reinterpret_cast<uint4*>(sm.a8[st_a] + a_row * 144u) + a_vec;
        if (a_row < nb) {
            const uint4* src0 = reinterpret_cast<const uint4*>(x_i8 + static_cast<uint64_t>(sl_a0) * dims_u32 + bc * 32u) + a_vec;
            tf_common::cp16_ca(dst0, src0);
        } else { *dst0 = make_uint4(0u, 0u, 0u, 0u); }
        if (nb > 32u) {
            uint4* dst1 = reinterpret_cast<uint4*>(sm.a8[st_a] + (a_row + 32u) * 144u) + a_vec;
            if (a_row + 32u < nb) {
                const uint4* src1 = reinterpret_cast<const uint4*>(x_i8 + static_cast<uint64_t>(sl_a1) * dims_u32 + bc * 32u) + a_vec;
                tf_common::cp16_ca(dst1, src1);
            } else { *dst1 = make_uint4(0u, 0u, 0u, 0u); }
        }
        if (tid < 64u) sm.xsc[st_a][tid] = (tid < nb) ? __ldg(x_sc + static_cast<uint64_t>(sl_sc) * nbc + bc) : 0.0f;
    };
    auto issue_w = [&](uint32_t ch, uint32_t st_w) {
        if (!is_f0) return;
        uint32_t bc0 = ch * step, clen = min(step, nbc - bc0), n4 = clen * (tw << 4);
        if (tid < n4) {
            const uint4* src = reinterpret_cast<const uint4*>(row_w + static_cast<uint64_t>(bc0) * bc_words) + tid;
            tf_common::cp16_ca(reinterpret_cast<uint4*>(sm.w[st_w]) + tid, src);
        }
    };

    issue_a(0u, 0u); issue_w(0u, 0u); tf_common::cp_commit(); tf_common::cp_wait<0>(); __syncthreads();
    uint32_t nchunks = (nbc + step - 1u) / step;
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        uint32_t st_a = bc & 1u, nxt_a = st_a ^ 1u;
        uint32_t ch = (step == 4u) ? (bc >> 2) : ((step == 2u) ? (bc >> 1) : bc);
        uint32_t bi = bc - ch * step, st_w = ch & 1u;
        if (bc + 1u < nbc) {
            issue_a(bc + 1u, nxt_a);
            if (bi + 1u == step && ch + 1u < nchunks) issue_w(ch + 1u, st_w ^ 1u);
            tf_common::cp_commit();
        }
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc])) * d.unit;
        int32_t d0[4]={0,0,0,0}, d1[4]={0,0,0,0}, d2[4]={0,0,0,0}, d3[4]={0,0,0,0};
        int32_t e0[4]={0,0,0,0}, e1[4]={0,0,0,0}, e2[4]={0,0,0,0}, e3[4]={0,0,0,0};
        const uint32_t* sw_bc = sm.w[st_w] + bi * bc_words;
        const uint32_t* blk = row_w + static_cast<uint64_t>(bc) * bc_words;
        #pragma unroll 1
        for (uint32_t tk = 0u; tk < 4u; ++tk) {
            uint32_t bl[2], bh[2];
            if (is_f0) {
                tfq6_decode_f0_smem(sw_bc + (8u * (2u * tk) + warp) * tw, tw, widx_lo, widx_hi, off, m0, m1, bl[0], bh[0]);
                tfq6_decode_f0_smem(sw_bc + (8u * (2u * tk + 1u) + warp) * tw, tw, widx_lo, widx_hi, off, m0, m1, bl[1], bh[1]);
            } else if (rate_x2 <= 8u) {
                tfq6_decode_steps_i8_dyn<false>(blk + (8u * (2u * tk) + warp) * tw, d, lane, bl[0], bh[0]);
                tfq6_decode_steps_i8_dyn<false>(blk + (8u * (2u * tk + 1u) + warp) * tw, d, lane, bl[1], bh[1]);
            } else {
                tfq6_decode_steps_i8_dyn<true>(blk + (8u * (2u * tk) + warp) * tw, d, lane, bl[0], bh[0]);
                tfq6_decode_steps_i8_dyn<true>(blk + (8u * (2u * tk + 1u) + warp) * tw, d, lane, bl[1], bh[1]);
            }
            const uint8_t* ap = sm.a8[st_a] + g * 144u + tk * 32u + t * 4u;
            uint32_t a[4] = { *reinterpret_cast<const uint32_t*>(ap), *reinterpret_cast<const uint32_t*>(ap + 8u * 144u),
                              *reinterpret_cast<const uint32_t*>(ap + 16u), *reinterpret_cast<const uint32_t*>(ap + 8u * 144u + 16u) };
            tfq6_mma_s8(d0, a, bl); tfq6_mma_s8(e0, a, bh);
            if (nb > 16u) {
                const uint8_t* ap1 = ap + 16u * 144u;
                uint32_t a1[4] = { *reinterpret_cast<const uint32_t*>(ap1), *reinterpret_cast<const uint32_t*>(ap1 + 8u * 144u),
                                   *reinterpret_cast<const uint32_t*>(ap1 + 16u), *reinterpret_cast<const uint32_t*>(ap1 + 8u * 144u + 16u) };
                tfq6_mma_s8(d1, a1, bl); tfq6_mma_s8(e1, a1, bh);
            }
            if (nb > 32u) {
                const uint8_t* ap2 = ap + 32u * 144u;
                uint32_t a2[4] = { *reinterpret_cast<const uint32_t*>(ap2), *reinterpret_cast<const uint32_t*>(ap2 + 8u * 144u),
                                   *reinterpret_cast<const uint32_t*>(ap2 + 16u), *reinterpret_cast<const uint32_t*>(ap2 + 8u * 144u + 16u) };
                tfq6_mma_s8(d2, a2, bl); tfq6_mma_s8(e2, a2, bh);
            }
            if (nb > 48u) {
                const uint8_t* ap3 = ap + 48u * 144u;
                uint32_t a3[4] = { *reinterpret_cast<const uint32_t*>(ap3), *reinterpret_cast<const uint32_t*>(ap3 + 8u * 144u),
                                   *reinterpret_cast<const uint32_t*>(ap3 + 16u), *reinterpret_cast<const uint32_t*>(ap3 + 8u * 144u + 16u) };
                tfq6_mma_s8(d3, a3, bl); tfq6_mma_s8(e3, a3, bh);
            }
        }
        auto accum = [&](float (&ac)[8], const int32_t (&dl)[4], const int32_t (&dh)[4], uint32_t rbase) {
            float s0 = fsc * sm.xsc[st_a][rbase + g], s1 = fsc * sm.xsc[st_a][rbase + g + 8u];
            ac[0]=fmaf((float)dl[0],s0,ac[0]); ac[1]=fmaf((float)dl[1],s0,ac[1]);
            ac[2]=fmaf((float)dl[2],s1,ac[2]); ac[3]=fmaf((float)dl[3],s1,ac[3]);
            ac[4]=fmaf((float)dh[0],s0,ac[4]); ac[5]=fmaf((float)dh[1],s0,ac[5]);
            ac[6]=fmaf((float)dh[2],s1,ac[6]); ac[7]=fmaf((float)dh[3],s1,ac[7]);
        };
        accum(acc[0], d0, e0, 0u);
        if (nb > 16u) accum(acc[1], d1, e1, 16u);
        if (nb > 32u) accum(acc[2], d2, e2, 32u);
        if (nb > 48u) accum(acc[3], d3, e3, 48u);
        if (bc + 1u < nbc) { tf_common::cp_wait<0>(); __syncthreads(); }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_a8_64(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ act_i8, const float* __restrict__ act_sc,
    const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32
) {
    Tfq6MoeTile tl = tiles[blockIdx.y];
    if (tl.nb == 0u) return;
    uint32_t br = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    if (tl.expert >= experts) {
        uint32_t col = br * 128u + lane * 4u;
        for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
            uint32_t sl = bucket_slots[tl.off + rl], row = sl / top_k, s = sl - row * top_k;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, make_float4(0,0,0,0), out_f32);
        }
        return;
    }
    __shared__ alignas(16) union {
        Tfq6Pre64Smem p;
        float y[64][128];
    } sm;
    __shared__ uint32_t s_slots[64];
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    __syncthreads();
    Tfq6ExpertMeta em = metas[tl.expert];
    uint32_t nbc = inter >> 7;
    const uint32_t* d_rw = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    float acc[4][8] = {};
    tfq6m_proj_a8_64_pre(d_rw, d_sc, act_i8, act_sc, s_slots, tl.nb, nbc, em.down_rate_x2, sm.p, tid, warp, lane, acc);
    __syncthreads();
    tfq6m_put_a8(acc[0], sm.y, min(16u, tl.nb), warp, lane);
    if (tl.nb > 16u) tfq6m_put_a8(acc[1], sm.y + 16, min(16u, tl.nb - 16u), warp, lane);
    if (tl.nb > 32u) tfq6m_put_a8(acc[2], sm.y + 32, min(16u, tl.nb - 32u), warp, lane);
    if (tl.nb > 48u) tfq6m_put_a8(acc[3], sm.y + 48, tl.nb - 48u, warp, lane);
    __syncthreads();
    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vy = *reinterpret_cast<const float4*>(sm.y[rl] + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
        uint32_t sl = s_slots[rl], row = sl / top_k, s = sl - row * top_k;
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}

#include "tfq6_moe_tile.cuh"
