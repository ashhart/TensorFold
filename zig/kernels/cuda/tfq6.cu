// TensorFold TFQ v6 (TFQ, 1.5..6.0 bpw zero-LUT pure-ALU IH-4 SWAR) CUDA kernel entry points.
#include "tfq6_dense.cuh"
#include "tfq6_moe_staged.cuh"
#include "tfq6_moe_prefill.cuh"
#include "tfq6_moe_group.cuh"
#include "tfq6_moe_plan.cuh"

#define DEFINE_TFQ6_RATE_KERNELS(R) \
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_decode_a16_r##R( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* su, const uint16_t* sv, \
    const void* x, void* out, float* partials, uint32_t N, uint32_t C, uint32_t orig_N, uint32_t orig_C, \
    uint32_t ldx, uint32_t ldo, uint32_t split_k, uint32_t in_f32, uint32_t out_f32 \
) { \
    __shared__ Tfq6DecA16Smem sm; \
    uint64_t base = static_cast<uint64_t>(blockIdx.x) * (C >> 7) * (256ull * R); \
    tfq6_decode_a16_impl<R>(sm, words, scales, su, sv, x, out, partials, N, C, orig_N, orig_C, ldx, ldo, split_k, in_f32, out_f32, base); \
} \
extern "C" __global__ __launch_bounds__(256, 4) void tf_tfq6_decode_a8_r##R( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* sv, const int8_t* x_i8, const float* x_sc, \
    void* out, float* partials, uint32_t N, uint32_t C, uint32_t orig_N, uint32_t ldo, uint32_t split_k, uint32_t out_f32 \
) { \
    __shared__ Tfq6DecA8Smem sm; \
    uint64_t base = static_cast<uint64_t>(blockIdx.x) * (C >> 7) * (256ull * R); \
    tfq6_decode_a8_impl<R>(sm, words, scales, sv, x_i8, x_sc, out, partials, N, C, orig_N, ldo, split_k, out_f32, base); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_prefill_a8_r##R( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* sv, const int8_t* x_i8, const float* x_sc, \
    void* out, uint32_t M, uint32_t N, uint32_t C, uint32_t orig_N, uint32_t ldo, uint32_t out_f32 \
) { \
    __shared__ Tfq6PfA8Smem sm; \
    uint64_t base = static_cast<uint64_t>(blockIdx.x) * (C >> 7) * (256ull * R); \
    tfq6_prefill_a8_impl<R>(sm, words, scales, sv, x_i8, x_sc, out, M, N, C, orig_N, ldo, out_f32, base); \
}

DEFINE_TFQ6_RATE_KERNELS(1)
DEFINE_TFQ6_RATE_KERNELS(2)
DEFINE_TFQ6_RATE_KERNELS(3)
DEFINE_TFQ6_RATE_KERNELS(4)
DEFINE_TFQ6_RATE_KERNELS(5)
DEFINE_TFQ6_RATE_KERNELS(6)
DEFINE_TFQ6_RATE_KERNELS(7)
DEFINE_TFQ6_RATE_KERNELS(8)
DEFINE_TFQ6_RATE_KERNELS(9)
DEFINE_TFQ6_RATE_KERNELS(10)
DEFINE_TFQ6_RATE_KERNELS(11)
DEFINE_TFQ6_RATE_KERNELS(12)
#undef DEFINE_TFQ6_RATE_KERNELS

#define TFQ6_MIXED_SWITCH(RATE, CALL) \
    switch (RATE) { \
        case 1u:  CALL(1u);  break; case 2u:  CALL(2u);  break; \
        case 3u:  CALL(3u);  break; case 4u:  CALL(4u);  break; \
        case 5u:  CALL(5u);  break; case 6u:  CALL(6u);  break; \
        case 7u:  CALL(7u);  break; case 8u:  CALL(8u);  break; \
        case 9u:  CALL(9u);  break; case 10u: CALL(10u); break; \
        case 11u: CALL(11u); break; case 12u: CALL(12u); break; \
        default: break; \
    }

// Per-128-row-block mixed-rate A16 Split-K decode (all 10 rates 3..12).
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_decode_a16_mixed(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su, const uint16_t* sv,
    const void* x, void* out, float* partials, const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    uint32_t N, uint32_t C, uint32_t orig_N, uint32_t orig_C, uint32_t ldx, uint32_t ldo,
    uint32_t split_k, uint32_t in_f32, uint32_t out_f32
) {
    __shared__ Tfq6DecA16Smem sm;
    uint32_t br = blockIdx.x;
    uint64_t base = rowblk_word_offs[br];
    #define DO_DA16(R) tfq6_decode_a16_impl<R>(sm, words, scales, su, sv, x, out, partials, N, C, orig_N, orig_C, ldx, ldo, split_k, in_f32, out_f32, base)
    TFQ6_MIXED_SWITCH(rowblk_rates[br], DO_DA16)
    #undef DO_DA16
}

// Per-128-row-block mixed-rate A8 Split-K decode (all 10 rates 3..12).
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_decode_a8_mixed(
    const uint32_t* words, const uint16_t* scales, const uint16_t* sv, const int8_t* x_i8, const float* x_sc,
    void* out, float* partials, const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    uint32_t N, uint32_t C, uint32_t orig_N, uint32_t ldo, uint32_t split_k, uint32_t out_f32
) {
    __shared__ Tfq6DecA8Smem sm;
    uint32_t br = blockIdx.x;
    uint64_t base = rowblk_word_offs[br];
    #define DO_DA8(R) tfq6_decode_a8_impl<R>(sm, words, scales, sv, x_i8, x_sc, out, partials, N, C, orig_N, ldo, split_k, out_f32, base)
    TFQ6_MIXED_SWITCH(rowblk_rates[br], DO_DA8)
    #undef DO_DA8
}

// Per-128-row-block mixed-rate A8 mma.sync.s8 prefill (all 10 rates 3..12, 18.5 KiB SMEM).
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_prefill_a8_mixed(
    const uint32_t* words, const uint16_t* scales, const uint16_t* sv, const int8_t* x_i8, const float* x_sc,
    void* out, const uint8_t* rowblk_rates, const uint64_t* rowblk_word_offs,
    uint32_t M, uint32_t N, uint32_t C, uint32_t orig_N, uint32_t ldo, uint32_t out_f32
) {
    __shared__ Tfq6PfA8Smem sm;
    uint32_t br = blockIdx.x;
    uint64_t base = rowblk_word_offs[br];
    #define DO_PFA8(R) tfq6_prefill_a8_impl<R>(sm, words, scales, sv, x_i8, x_sc, out, M, N, C, orig_N, ldo, out_f32, base)
    TFQ6_MIXED_SWITCH(rowblk_rates[br], DO_PFA8)
    #undef DO_PFA8
}
#include "tfq6_rows.cuh"
#undef TFQ6_MIXED_SWITCH

// Remaps global routed expert ids into [0, count) for EP-in-TP ranks, setting non-owned ids to -1.
extern "C" __global__ __launch_bounds__(256) void tf_tfq6_moe_own_picks(
    const int32_t* __restrict__ picks_in, int32_t* __restrict__ picks_out,
    uint32_t total, uint32_t first, uint32_t count
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int32_t g = picks_in[i];
    int32_t loc = g - static_cast<int32_t>(first);
    picks_out[i] = (loc >= 0 && static_cast<uint32_t>(loc) < count) ? loc : -1;
}

// GPU-resident parallel expert bucketing + work-tile emission (experts <= 1024; EP-in-TP skipped bucket).
extern "C" __global__ __launch_bounds__(256) void tf_tfq6_moe_bucket_tokens(
    const int32_t* __restrict__ picks, Tfq6MoeTile* __restrict__ tiles, uint32_t* __restrict__ bucket_slots,
    uint32_t rows, uint32_t top_k, uint32_t pick_stride, uint32_t experts, uint32_t tile_bm, uint32_t max_tiles
) {
    if (experts > TFQ6_MOE_MAX_EXPERTS || tile_bm == 0u || top_k == 0u) return;
    __shared__ uint32_t s_cnt[TFQ6_MOE_MAX_EXPERTS + 1u];
    __shared__ uint32_t s_off[TFQ6_MOE_MAX_EXPERTS + 1u];
    __shared__ uint32_t s_tile_off[TFQ6_MOE_MAX_EXPERTS + 1u];
    __shared__ uint32_t s_total_tiles;

    uint32_t tid = threadIdx.x, nbuckets = experts + 1u, total = rows * top_k;
    for (uint32_t e = tid; e < nbuckets; e += 256u) s_cnt[e] = 0u;
    __syncthreads();
    for (uint32_t s = tid; s < total; s += 256u) {
        uint32_t row = s / top_k, slot = s - row * top_k;
        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + slot];
        uint32_t b = (eid >= 0 && static_cast<uint32_t>(eid) < experts) ? static_cast<uint32_t>(eid) : experts;
        atomicAdd(&s_cnt[b], 1u);
    }
    __syncthreads();
    if (tid < 32u) {
        uint32_t slot_carry = 0u, tile_carry = 0u;
        for (uint32_t base = 0u; base < nbuckets; base += 32u) {
            uint32_t idx = base + tid;
            uint32_t c = (idx < nbuckets) ? s_cnt[idx] : 0u;
            uint32_t nt = (c + tile_bm - 1u) / tile_bm;
            uint32_t ps = c, pt = nt;
            #pragma unroll
            for (uint32_t d = 1u; d < 32u; d <<= 1) {
                uint32_t os = __shfl_up_sync(0xFFFFFFFFu, ps, d), ot = __shfl_up_sync(0xFFFFFFFFu, pt, d);
                if (tid >= d) { ps += os; pt += ot; }
            }
            if (idx < nbuckets) { s_off[idx] = slot_carry + (ps - c); s_tile_off[idx] = tile_carry + (pt - nt); }
            slot_carry += __shfl_sync(0xFFFFFFFFu, ps, 31);
            tile_carry += __shfl_sync(0xFFFFFFFFu, pt, 31);
        }
        if (tid == 0u) s_total_tiles = tile_carry;
    }
    __syncthreads();
    for (uint32_t e = tid; e < nbuckets; e += 256u) {
        uint32_t c = s_cnt[e];
        if (c == 0u) continue;
        uint32_t base_slot = s_off[e], t_idx = s_tile_off[e];
        uint32_t exp_id = (e < experts) ? e : TFQ6_MOE_SKIP_EXPERT;
        for (uint32_t m = 0u; m < c; m += tile_bm) {
            uint32_t nb = min(tile_bm, c - m);
            if (t_idx < max_tiles) tiles[t_idx] = { exp_id, base_slot + m, nb, 0u };
            ++t_idx;
        }
    }
    for (uint32_t t = s_total_tiles + tid; t < max_tiles; t += 256u) tiles[t] = { 0u, 0u, 0u, 0u };
    __syncthreads();
    for (uint32_t s = tid; s < total; s += 256u) {
        uint32_t row = s / top_k, slot = s - row * top_k;
        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + slot];
        uint32_t b = (eid >= 0 && static_cast<uint32_t>(eid) < experts) ? static_cast<uint32_t>(eid) : experts;
        bucket_slots[atomicAdd(&s_off[b], 1u)] = s;
    }
}

template <uint32_t M_FIXED, uint32_t BC_CHUNK, uint32_t TILE_BM, uint32_t COL_STRIDE>
__device__ __forceinline__ void tfq6m_gu_small_fused(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta& s_em, uint32_t br,
    const void* __restrict__ x, uint32_t x_stride, uint32_t dims, uint32_t in_f32,
    const uint32_t* __restrict__ s_src, uint32_t nbc,
    Tfq6MoeBatchSm<TILE_BM, COL_STRIDE>& sm, float (*s_yg)[128], uint32_t warp, uint32_t lane
) {
    uint32_t g = lane >> 2, t = lane & 3u;
    bool g_su = (s_em.flags & 1u) != 0u;
    float glo[M_FIXED], ghi[M_FIXED], ulo[M_FIXED], uhi[M_FIXED];
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) { glo[m] = 0.0f; ghi[m] = 0.0f; ulo[m] = 0.0f; uhi[m] = 0.0f; }
    for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += BC_CHUNK) {
        uint32_t bc_w = bc_base + ((M_FIXED == 1u) ? warp : (warp >> 1));
        uint32_t m_w = (M_FIXED == 1u) ? 0u : (warp & 1u);
        if (bc_w < nbc) {
            uint32_t src_row = s_src[m_w];
            uint32_t col = bc_w * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(x, static_cast<uint64_t>(src_row) * x_stride, col, dims, in_f32);
            vx = tfq6_mul_su(vx, su_sv, s_em.gate_su_off, col, g_su);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sm.row_x[warp] + lane * 4u) = vx;
        }
        __syncthreads();
        uint32_t clen = min(BC_CHUNK, nbc - bc_base);
        #pragma unroll 1
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            uint32_t r2 = (pass == 0u) ? s_em.gate_rate_x2 : s_em.up_rate_x2;
            uint64_t woff = (pass == 0u) ? s_em.gate_word_off : s_em.up_word_off;
            uint64_t scoff = (pass == 0u) ? s_em.gate_sc_off : s_em.up_sc_off;
            Tfq6LaneDesc d = tfq6_make_lane_desc(r2, lane);
            const uint32_t* rw = words + woff + static_cast<uint64_t>(br) * nbc * (256ull * r2);
            const uint16_t* rsc = scales + scoff + static_cast<uint64_t>(br) * nbc;
            float lo[M_FIXED], hi[M_FIXED];
            #pragma unroll
            for (uint32_t m = 0u; m < M_FIXED; ++m) { lo[m] = (pass == 0u) ? glo[m] : ulo[m]; hi[m] = (pass == 0u) ? ghi[m] : uhi[m]; }
            if (r2 <= 8u) tfq6m_small_chunk_step<M_FIXED, false>(rw, rsc, bc_base, clen, d, sm.row_x, warp, lane, lo, hi);
            else tfq6m_small_chunk_step<M_FIXED, true>(rw, rsc, bc_base, clen, d, sm.row_x, warp, lane, lo, hi);
            #pragma unroll
            for (uint32_t m = 0u; m < M_FIXED; ++m) { if (pass == 0u) { glo[m] = lo[m]; ghi[m] = hi[m]; } else { ulo[m] = lo[m]; uhi[m] = hi[m]; } }
        }
        if (bc_base + BC_CHUNK < nbc) __syncthreads();
    }
    #pragma unroll
    for (uint32_t m = 0u; m < M_FIXED; ++m) {
        glo[m] += __shfl_xor_sync(0xFFFFFFFFu, glo[m], 1); glo[m] += __shfl_xor_sync(0xFFFFFFFFu, glo[m], 2);
        ghi[m] += __shfl_xor_sync(0xFFFFFFFFu, ghi[m], 1); ghi[m] += __shfl_xor_sync(0xFFFFFFFFu, ghi[m], 2);
        ulo[m] += __shfl_xor_sync(0xFFFFFFFFu, ulo[m], 1); ulo[m] += __shfl_xor_sync(0xFFFFFFFFu, ulo[m], 2);
        uhi[m] += __shfl_xor_sync(0xFFFFFFFFu, uhi[m], 1); uhi[m] += __shfl_xor_sync(0xFFFFFFFFu, uhi[m], 2);
    }
    __syncthreads();
    if (t == 0u) {
        #pragma unroll
        for (uint32_t m = 0u; m < M_FIXED; ++m) {
            s_yg[m][warp * 16u + g] = glo[m]; s_yg[m][warp * 16u + g + 8u] = ghi[m];
            sm.y[m][warp * 16u + g] = ulo[m]; sm.y[m][warp * 16u + g + 8u] = uhi[m];
        }
    }
}

template <uint32_t MAX_VEC_M, uint32_t TILE_BM, uint32_t COL_STRIDE>
__device__ void tfq6m_gu_swiglu_batched_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    void* __restrict__ act_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t x_stride, uint32_t act_mode, float param0, float param1, uint32_t flags
) {
    Tfq6MoeTile tl = tiles[blockIdx.x];
    if (tl.nb == 0u || tl.expert >= experts) return;
    uint32_t br = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ uint32_t s_slots[TILE_BM];
    __shared__ uint32_t s_src[TILE_BM];
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ alignas(16) Tfq6MoeBatchSm<TILE_BM, COL_STRIDE> sm;
    __shared__ alignas(16) float s_yg[TILE_BM][128];
    if (tid < tl.nb) { uint32_t sl = bucket_slots[tl.off + tid]; s_slots[tid] = sl; s_src[tid] = sl / top_k; }
    if (tid == 0u) s_em = metas[tl.expert];
    __syncthreads();

    uint32_t nbc = dims >> 7, in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool g_su = (s_em.flags & 1u) != 0u, u_su = (s_em.flags & 4u) != 0u;
    bool same_su = (!g_su && !u_su) || (g_su && u_su && s_em.gate_su_off == s_em.up_su_off);
    if (same_su && tl.nb == 1u) {
        tfq6m_gu_small_fused<1u, 8u, TILE_BM, COL_STRIDE>(words, scales, su_sv, s_em, br, x, x_stride, dims, in_f32, s_src, nbc, sm, s_yg, warp, lane);
    } else if (same_su && tl.nb == 2u) {
        tfq6m_gu_small_fused<2u, 4u, TILE_BM, COL_STRIDE>(words, scales, su_sv, s_em, br, x, x_stride, dims, in_f32, s_src, nbc, sm, s_yg, warp, lane);
    } else {
        const uint32_t* g_rw = words + s_em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.gate_rate_x2);
        const uint16_t* g_sc = scales + s_em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
        tfq6m_exact_proj<MAX_VEC_M, TILE_BM, COL_STRIDE>(
            g_rw, g_sc, su_sv, s_em.gate_su_off, g_su, x, x_stride, dims, in_f32, s_src, nbc, s_em.gate_rate_x2, tl.nb, sm, s_yg, warp, lane);
        __syncthreads();
        const uint32_t* u_rw = words + s_em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.up_rate_x2);
        const uint16_t* u_sc = scales + s_em.up_sc_off + static_cast<uint64_t>(br) * nbc;
        tfq6m_exact_proj<MAX_VEC_M, TILE_BM, COL_STRIDE>(
            u_rw, u_sc, su_sv, s_em.up_su_off, u_su, x, x_stride, dims, in_f32, s_src, nbc, s_em.up_rate_x2, tl.nb, sm, sm.y, warp, lane);
    }
    __syncthreads();

    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vg = *reinterpret_cast<const float4*>(s_yg[rl] + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(sm.y[rl] + lane * 4u);
        tfq6_fwht128_simd4(vg, lane); tfq6_fwht128_simd4(vu, lane);
        vg = tfq6_mul_su(vg, su_sv, s_em.gate_sv_off, col, (s_em.flags & 2u) != 0u);
        vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, (s_em.flags & 8u) != 0u);
        float4 va = make_float4(
            tfq6_activate(vg.x, vu.x, act_mode, param0, param1), tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
            tfq6_activate(vg.z, vu.z, act_mode, param0, param1), tfq6_activate(vg.w, vu.w, act_mode, param0, param1)
        );
        tfq6_store4_y(act_out, static_cast<uint64_t>(s_slots[rl]) * inter, col, inter, va, act_f32);
    }
}

template <uint32_t MAX_VEC_M, uint32_t TILE_BM, uint32_t COL_STRIDE>
__device__ void tfq6m_down_batched_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ act_in, const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t out_slot_stride, uint32_t flags
) {
    Tfq6MoeTile tl = tiles[blockIdx.x];
    if (tl.nb == 0u) return;
    uint32_t br = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t out_f32 = (flags >> 1) & 1u, act_f32 = (flags >> 2) & 1u;
    if (tl.expert >= experts) {
        uint32_t col = br * 128u + lane * 4u;
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
            uint32_t sl = bucket_slots[tl.off + rl], row = sl / top_k, s = sl - row * top_k;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, z, out_f32);
        }
        return;
    }
    __shared__ uint32_t s_slots[TILE_BM];
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ alignas(16) Tfq6MoeBatchSm<TILE_BM, COL_STRIDE> sm;
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    if (tid == 0u) s_em = metas[tl.expert];
    __syncthreads();

    uint32_t nbc = inter >> 7;
    bool d_su = (s_em.flags & 16u) != 0u;
    const uint32_t* d_rw = words + s_em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.down_rate_x2);
    const uint16_t* d_sc = scales + s_em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    tfq6m_exact_proj<MAX_VEC_M, TILE_BM, COL_STRIDE>(
        d_rw, d_sc, su_sv, s_em.down_su_off, d_su, act_in, inter, inter, act_f32, s_slots, nbc, s_em.down_rate_x2, tl.nb, sm, sm.y, warp, lane);
    __syncthreads();

    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vy = *reinterpret_cast<const float4*>(sm.y[rl] + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, s_em.down_sv_off, col, (s_em.flags & 32u) != 0u);
        uint32_t sl = s_slots[rl], row = sl / top_k, s = sl - row * top_k;
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}

template <uint32_t MAX_VEC_M, uint32_t TILE_BM, uint32_t COL_STRIDE>
__device__ void tfq6m_ergo_up_batched_impl(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    void* __restrict__ act_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t x_stride, uint32_t flags
) {
    Tfq6MoeTile tl = tiles[blockIdx.x];
    if (tl.nb == 0u || tl.expert >= experts) return;
    uint32_t br = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ uint32_t s_slots[TILE_BM];
    __shared__ uint32_t s_src[TILE_BM];
    __shared__ Tfq6ExpertMeta s_em;
    __shared__ alignas(16) Tfq6MoeBatchSm<TILE_BM, COL_STRIDE> sm;
    if (tid < tl.nb) { uint32_t sl = bucket_slots[tl.off + tid]; s_slots[tid] = sl; s_src[tid] = sl / top_k; }
    if (tid == 0u) s_em = metas[tl.expert];
    __syncthreads();

    uint32_t nbc = dims >> 7, in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool u_su = (s_em.flags & 4u) != 0u;
    const uint32_t* u_rw = words + s_em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * s_em.up_rate_x2);
    const uint16_t* u_sc = scales + s_em.up_sc_off + static_cast<uint64_t>(br) * nbc;
    tfq6m_exact_proj<MAX_VEC_M, TILE_BM, COL_STRIDE>(
        u_rw, u_sc, su_sv, s_em.up_su_off, u_su, x, x_stride, dims, in_f32, s_src, nbc, s_em.up_rate_x2, tl.nb, sm, sm.y, warp, lane);
    __syncthreads();

    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vu = *reinterpret_cast<const float4*>(sm.y[rl] + lane * 4u);
        tfq6_fwht128_simd4(vu, lane);
        vu = tfq6_mul_su(vu, su_sv, s_em.up_sv_off, col, (s_em.flags & 8u) != 0u);
        float4 va = make_float4(
            tfq6_relu2_bf16_f32(vu.x), tfq6_relu2_bf16_f32(vu.y),
            tfq6_relu2_bf16_f32(vu.z), tfq6_relu2_bf16_f32(vu.w)
        );
        tfq6_store4_y(act_out, static_cast<uint64_t>(s_slots[rl]) * inter, col, inter, va, act_f32);
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_swiglu_mid_m(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    const void* x, const Tfq6MoeTile* tiles, const uint32_t* bucket_slots, void* act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t x_stride,
    uint32_t act_mode, float param0, float param1, uint32_t flags
) {
    tfq6m_gu_swiglu_batched_impl<2u, TFQ6_MOE_MID_BM, 12u>(words, scales, su_sv, metas, x, tiles, bucket_slots, act_out, dims, inter, experts, top_k, x_stride, act_mode, param0, param1, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_swiglu_batched(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    const void* x, const Tfq6MoeTile* tiles, const uint32_t* bucket_slots, void* act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t x_stride,
    uint32_t act_mode, float param0, float param1, uint32_t flags
) {
    tfq6m_gu_swiglu_batched_impl<4u, TFQ6_MOE_PREFILL_BM, 20u>(words, scales, su_sv, metas, x, tiles, bucket_slots, act_out, dims, inter, experts, top_k, x_stride, act_mode, param0, param1, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_mid_m(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    const void* act_in, const Tfq6MoeTile* tiles, const uint32_t* bucket_slots, void* ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t out_slot_stride, uint32_t flags
) {
    tfq6m_down_batched_impl<2u, TFQ6_MOE_MID_BM, 12u>(words, scales, su_sv, metas, act_in, tiles, bucket_slots, ey, dims, inter, experts, top_k, out_slot_stride, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_batched(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    const void* act_in, const Tfq6MoeTile* tiles, const uint32_t* bucket_slots, void* ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t out_slot_stride, uint32_t flags
) {
    tfq6m_down_batched_impl<4u, TFQ6_MOE_PREFILL_BM, 20u>(words, scales, su_sv, metas, act_in, tiles, bucket_slots, ey, dims, inter, experts, top_k, out_slot_stride, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_ergo_up_relu2_mid_m(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    const void* x, const Tfq6MoeTile* tiles, const uint32_t* bucket_slots, void* act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t x_stride, uint32_t flags
) {
    tfq6m_ergo_up_batched_impl<2u, TFQ6_MOE_MID_BM, 12u>(words, scales, su_sv, metas, x, tiles, bucket_slots, act_out, dims, inter, experts, top_k, x_stride, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_ergo_up_relu2_batched(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    const void* x, const Tfq6MoeTile* tiles, const uint32_t* bucket_slots, void* act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t x_stride, uint32_t flags
) {
    tfq6m_ergo_up_batched_impl<4u, TFQ6_MOE_PREFILL_BM, 20u>(words, scales, su_sv, metas, x, tiles, bucket_slots, act_out, dims, inter, experts, top_k, x_stride, flags);
}

// Normative A8 INT8 Tensor Core (mma.sync.m16n8k32.s8) batched SwiGLU gate+up MoE (TILE_BM=16, 41.3 KiB SMEM).
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_swiglu_a8_batched(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    void* __restrict__ act_out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t x_stride, uint32_t act_mode, float param0, float param1, uint32_t flags,
    const uint8_t* __restrict__ xq_g, const float* __restrict__ xs_g, const uint8_t* __restrict__ xq_u, const float* __restrict__ xs_u
) {
    Tfq6MoeTile tl = tiles[blockIdx.x];
    if (tl.nb == 0u || tl.expert >= experts) return;
    uint32_t br = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    __shared__ uint32_t s_slots[TFQ6_MOE_PREFILL_BM];
    __shared__ union { Tfq6MoeA8Sm a; Tfq6MoeA8StageSm st; } sh;
    Tfq6MoeA8Sm& sm = sh.a;
    __shared__ alignas(16) float s_yg[TFQ6_MOE_PREFILL_BM][128];
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    __syncthreads();

    Tfq6ExpertMeta em = metas[tl.expert];
    uint32_t nbc = dims >> 7, in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool g_su = (em.flags & 1u) != 0u, g_sv = (em.flags & 2u) != 0u;
    bool u_su = (em.flags & 4u) != 0u, u_sv = (em.flags & 8u) != 0u;
    const uint32_t* g_rw = words + em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.gate_rate_x2);
    const uint32_t* u_rw = words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    const uint16_t* g_sc = scales + em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint16_t* u_sc = scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc;
    bool same_su = (!g_su && !u_su) || (g_su && u_su && em.gate_su_off == em.up_su_off);
    if (same_su) {
        Tfq6LaneDesc dg = tfq6_make_lane_desc(em.gate_rate_x2, lane), du = tfq6_make_lane_desc(em.up_rate_x2, lane);
        uint32_t g = lane >> 2, t = lane & 3u, t2 = t << 1;
        float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
        for (uint32_t bc = 0u; bc < nbc; ++bc) {
            for (uint32_t rl = warp; rl < 16u; rl += 8u) {
                uint32_t pk = 0u; float sc = 0.0f;
                if (rl < tl.nb) {
                    uint32_t src_row = s_slots[rl] / top_k, col = bc * 128u + lane * 4u;
                    float4 vx = tfq6_load4_x(x, static_cast<uint64_t>(src_row) * x_stride, col, dims, in_f32);
                    vx = tfq6_mul_su(vx, su_sv, em.gate_su_off, col, g_su);
                    tfq6_fwht128_simd4(vx, lane); tfq6_quant_a8_warp(vx, pk, sc);
                }
                *reinterpret_cast<uint32_t*>(sm.a8 + rl * 144u + lane * 4u) = pk;
                if (lane == 0u) sm.xsc[rl] = sc;
            }
            __syncthreads();
            const uint32_t* gb = g_rw + static_cast<uint64_t>(bc) * (dg.tw() << 6);
            const uint32_t* ub = u_rw + static_cast<uint64_t>(bc) * (du.tw() << 6);
            float fg = __half2float(*reinterpret_cast<const __half*>(&g_sc[bc])) * dg.unit;
            float fu = __half2float(*reinterpret_cast<const __half*>(&u_sc[bc])) * du.unit;
            int32_t dg0[4] = {0,0,0,0}, dg1[4] = {0,0,0,0}, du0[4] = {0,0,0,0}, du1[4] = {0,0,0,0};
            #pragma unroll
            for (uint32_t tk = 0u; tk < 4u; ++tk) {
                const uint8_t* a0p = sm.a8 + g * 144u + tk * 32u + t * 4u;
                const uint8_t* a1p = a0p + 8u * 144u;
                uint32_t a[4] = { *reinterpret_cast<const uint32_t*>(a0p), *reinterpret_cast<const uint32_t*>(a1p),
                                  *reinterpret_cast<const uint32_t*>(a0p + 16u), *reinterpret_cast<const uint32_t*>(a1p + 16u) };
                uint32_t bl[2], bh[2];
                if (em.gate_rate_x2 <= 8u) {
                    tfq6_decode_steps_i8_dyn<false>(gb + (8u * (2u * tk) + warp) * dg.tw(), dg, lane, bl[0], bh[0]);
                    tfq6_decode_steps_i8_dyn<false>(gb + (8u * (2u * tk + 1u) + warp) * dg.tw(), dg, lane, bl[1], bh[1]);
                } else {
                    tfq6_decode_steps_i8_dyn<true>(gb + (8u * (2u * tk) + warp) * dg.tw(), dg, lane, bl[0], bh[0]);
                    tfq6_decode_steps_i8_dyn<true>(gb + (8u * (2u * tk + 1u) + warp) * dg.tw(), dg, lane, bl[1], bh[1]);
                }
                tfq6_mma_s8(dg0, a, bl); tfq6_mma_s8(dg1, a, bh);
                if (em.up_rate_x2 <= 8u) {
                    tfq6_decode_steps_i8_dyn<false>(ub + (8u * (2u * tk) + warp) * du.tw(), du, lane, bl[0], bh[0]);
                    tfq6_decode_steps_i8_dyn<false>(ub + (8u * (2u * tk + 1u) + warp) * du.tw(), du, lane, bl[1], bh[1]);
                } else {
                    tfq6_decode_steps_i8_dyn<true>(ub + (8u * (2u * tk) + warp) * du.tw(), du, lane, bl[0], bh[0]);
                    tfq6_decode_steps_i8_dyn<true>(ub + (8u * (2u * tk + 1u) + warp) * du.tw(), du, lane, bl[1], bh[1]);
                }
                tfq6_mma_s8(du0, a, bl); tfq6_mma_s8(du1, a, bh);
            }
            float x0 = sm.xsc[g], x1 = sm.xsc[g + 8u];
            float g0 = fg * x0, g1 = fg * x1, u0 = fu * x0, u1 = fu * x1;
            ag[0]=fmaf((float)dg0[0],g0,ag[0]); ag[1]=fmaf((float)dg0[1],g0,ag[1]); ag[2]=fmaf((float)dg0[2],g1,ag[2]); ag[3]=fmaf((float)dg0[3],g1,ag[3]);
            ag[4]=fmaf((float)dg1[0],g0,ag[4]); ag[5]=fmaf((float)dg1[1],g0,ag[5]); ag[6]=fmaf((float)dg1[2],g1,ag[6]); ag[7]=fmaf((float)dg1[3],g1,ag[7]);
            au[0]=fmaf((float)du0[0],u0,au[0]); au[1]=fmaf((float)du0[1],u0,au[1]); au[2]=fmaf((float)du0[2],u1,au[2]); au[3]=fmaf((float)du0[3],u1,au[3]);
            au[4]=fmaf((float)du1[0],u0,au[4]); au[5]=fmaf((float)du1[1],u0,au[5]); au[6]=fmaf((float)du1[2],u1,au[6]); au[7]=fmaf((float)du1[3],u1,au[7]);
            if (bc + 1u < nbc) __syncthreads();
        }
        uint32_t c0 = warp * 16u + t2;
        if (g < tl.nb) {
            s_yg[g][c0]=ag[0]; s_yg[g][c0+1]=ag[1]; s_yg[g][c0+8]=ag[4]; s_yg[g][c0+9]=ag[5];
            sm.y[g][c0]=au[0]; sm.y[g][c0+1]=au[1]; sm.y[g][c0+8]=au[4]; sm.y[g][c0+9]=au[5];
        }
        if (g + 8u < tl.nb) {
            s_yg[g+8u][c0]=ag[2]; s_yg[g+8u][c0+1]=ag[3]; s_yg[g+8u][c0+8]=ag[6]; s_yg[g+8u][c0+9]=ag[7];
            sm.y[g+8u][c0]=au[2]; sm.y[g+8u][c0+1]=au[3]; sm.y[g+8u][c0+8]=au[6]; sm.y[g+8u][c0+9]=au[7];
        }
    } else if (nbc <= TFQ6_MOE_A8_STAGE_NBC && (flags & 8u) == 0u) {
        // each projection staged, X from xq_* when given (flags bit 3 keeps the former reference loop below)
        float ag[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f }, au[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        tfq6m_proj_a8_staged<true>(g_rw, g_sc, su_sv, em.gate_su_off, g_su, x, x_stride, dims, in_f32, s_slots, top_k, nbc, em.gate_rate_x2, tl.nb, sh.st, ag, warp, lane, xq_g, xs_g);
        __syncthreads();
        tfq6m_proj_a8_staged<true>(u_rw, u_sc, su_sv, em.up_su_off, u_su, x, x_stride, dims, in_f32, s_slots, top_k, nbc, em.up_rate_x2, tl.nb, sh.st, au, warp, lane, xq_u, xs_u);
        __syncthreads();
        tfq6m_put_a8(ag, s_yg, tl.nb, warp, lane);
        tfq6m_put_a8(au, sm.y, tl.nb, warp, lane);
    } else {
        tfq6m_proj_a8_mma<true>(g_rw, g_sc, su_sv, em.gate_su_off, g_su, x, x_stride, dims, in_f32, s_slots, top_k, nbc, em.gate_rate_x2, tl.nb, sm, s_yg, warp, lane);
        __syncthreads();
        tfq6m_proj_a8_mma<true>(u_rw, u_sc, su_sv, em.up_su_off, u_su, x, x_stride, dims, in_f32, s_slots, top_k, nbc, em.up_rate_x2, tl.nb, sm, sm.y, warp, lane);
    }
    __syncthreads();

    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vg = *reinterpret_cast<const float4*>(s_yg[rl] + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(sm.y[rl] + lane * 4u);
        tfq6_fwht128_simd4(vg, lane); tfq6_fwht128_simd4(vu, lane);
        vg = tfq6_mul_su(vg, su_sv, em.gate_sv_off, col, g_sv);
        vu = tfq6_mul_su(vu, su_sv, em.up_sv_off, col, u_sv);
        float4 va = make_float4(
            tfq6_activate(vg.x, vu.x, act_mode, param0, param1), tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
            tfq6_activate(vg.z, vu.z, act_mode, param0, param1), tfq6_activate(vg.w, vu.w, act_mode, param0, param1)
        );
        tfq6_store4_y(act_out, static_cast<uint64_t>(s_slots[rl]) * inter, col, inter, va, act_f32);
    }
}

// Normative A8 INT8 Tensor Core (mma.sync.m16n8k32.s8) batched down_proj MoE (TILE_BM=16, 33.3 KiB SMEM).
extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_a8_batched(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ act_in, const Tfq6MoeTile* __restrict__ tiles, const uint32_t* __restrict__ bucket_slots,
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t out_slot_stride, uint32_t flags, const uint8_t* __restrict__ xq_d, const float* __restrict__ xs_d
) {
    Tfq6MoeTile tl = tiles[blockIdx.x];
    if (tl.nb == 0u) return;
    uint32_t br = blockIdx.y, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t out_f32 = (flags >> 1) & 1u, act_f32 = (flags >> 2) & 1u;
    if (tl.expert >= experts) {
        uint32_t col = br * 128u + lane * 4u;
        float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
            uint32_t sl = bucket_slots[tl.off + rl], row = sl / top_k, s = sl - row * top_k;
            tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, z, out_f32);
        }
        return;
    }
    __shared__ uint32_t s_slots[TFQ6_MOE_PREFILL_BM];
    __shared__ union { Tfq6MoeA8Sm a; Tfq6MoeA8StageSm st; } sh;
    Tfq6MoeA8Sm& sm = sh.a;
    if (tid < tl.nb) s_slots[tid] = bucket_slots[tl.off + tid];
    __syncthreads();

    Tfq6ExpertMeta em = metas[tl.expert];
    uint32_t nbc = inter >> 7;
    bool d_su = (em.flags & 16u) != 0u, d_sv = (em.flags & 32u) != 0u;
    const uint32_t* d_rw = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    if (nbc <= TFQ6_MOE_A8_STAGE_NBC && (flags & 8u) == 0u) {
        float ad[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        tfq6m_proj_a8_staged<false>(d_rw, d_sc, su_sv, em.down_su_off, d_su, act_in, inter, inter, act_f32, s_slots, top_k, nbc, em.down_rate_x2, tl.nb, sh.st, ad, warp, lane, xq_d, xs_d);
        __syncthreads();
        tfq6m_put_a8(ad, sm.y, tl.nb, warp, lane);
    } else {
        tfq6m_proj_a8_mma<false>(d_rw, d_sc, su_sv, em.down_su_off, d_su, act_in, inter, inter, act_f32, s_slots, top_k, nbc, em.down_rate_x2, tl.nb, sm, sm.y, warp, lane);
    }
    __syncthreads();

    uint32_t col = br * 128u + lane * 4u;
    for (uint32_t rl = warp; rl < tl.nb; rl += 8u) {
        float4 vy = *reinterpret_cast<const float4*>(sm.y[rl] + lane * 4u);
        tfq6_fwht128_simd4(vy, lane);
        vy = tfq6_mul_su(vy, su_sv, em.down_sv_off, col, d_sv);
        uint32_t sl = s_slots[rl], row = sl / top_k, s = sl - row * top_k;
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, vy, out_f32);
    }
}
