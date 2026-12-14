// Opt-in TFQ5 routed MoE on FP16 tensor cores (TF_FLASHNEXT_TFQ5_MMA): BM 16, 32 or 64, same row bytes at each.
#pragma once
#include "tfq5_moe_grouped.cuh"

// An item's pairs (up to BM, slots past top_k dropped) into s_row / s_slot / s_out; nb = 0: nothing to do.
template <uint32_t BM>
__device__ __forceinline__ uint32_t tfq5m_item(
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    uint32_t experts, uint32_t pick_stride, uint32_t top_k, uint32_t out_slot_stride,
    uint32_t* s_row, uint32_t* s_slot, uint32_t* s_out, uint32_t* s_nb, int32_t& eid
) {
    uint32_t it = blockIdx.y;
    eid = -1;
    if (static_cast<int32_t>(it) >= __ldg(counts)) return 0u;
    eid = __ldg(items + 3u * it);
    uint32_t first = static_cast<uint32_t>(__ldg(items + 3u * it + 1u));
    uint32_t raw = min(static_cast<uint32_t>(__ldg(items + 3u * it + 2u)), BM);
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts || raw == 0u) return 0u;
    uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        uint32_t at = 0u;
        for (uint32_t h = 0u; h < (BM + 31u) / 32u; ++h) {
            uint32_t i = h * 32u + tid;
            uint32_t pair = i < raw ? static_cast<uint32_t>(__ldg(members + first + i)) : 0u;
            uint32_t row = pair / pick_stride, s = pair - row * pick_stride;
            bool ok = i < raw && s < top_k;
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, ok), pos = at + __popc(mask & ((1u << tid) - 1u));
            if (ok) {
                s_row[pos] = row;
                s_slot[pos] = row * top_k + s;
                s_out[pos] = row * out_slot_stride + s;
            }
            at += __popc(mask);
        }
        if (tid == 0u) *s_nb = at;
    }
    __syncthreads();
    return *s_nb;
}

// su * x -> FWHT-128 for an input block of the item's rows, rounded to fp16 into s_a[r][136]; rows past nb zero.
template <uint32_t BM>
__device__ __forceinline__ void tfq5m_rotate(
    const void* __restrict__ x, uint64_t ldx, const uint32_t* s_row, uint32_t nb, uint32_t col0,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su, uint32_t in_f32, __half* s_a,
    uint32_t warp, uint32_t lane
) {
    uint32_t col = col0 + lane * 4u;
    for (uint32_t r = warp; r < BM; r += 8u) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < nb) {
            v = tfq5_load4_x(x, static_cast<uint64_t>(s_row[r]) * ldx + col, in_f32);
            v = tfq5m_mul_su(v, su_sv, su_off, col, has_su);
            tfq5_fwht128_simd4(v, lane);
        }
        __half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
        __half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
        *reinterpret_cast<uint2*>(s_a + r * 136u + lane * 4u) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    }
}

// One 128x128 block decoded once into fp16 B fragments, BM rows x 16 outputs a warp on m16n8k16, then the scale.
template <uint32_t RATE_X2, uint32_t MS>
__device__ __forceinline__ void tfq5m_block(
    const uint32_t* __restrict__ blk_w, float fsc, const uint16_t* __restrict__ s_lut, const __half* s_a,
    uint32_t warp, uint32_t lane, float (&acc)[MS][8]
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    uint32_t g = lane >> 2, t2 = (lane & 3u) << 1;
    float blk[MS][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS; ++ms) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) blk[ms][i] = 0.0f;
    }
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint16_t w[8];
        tfq5_decode_f16<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, s_lut, w);
        uint32_t b_lo[2] = {static_cast<uint32_t>(w[0]) | (static_cast<uint32_t>(w[1]) << 16),
                            static_cast<uint32_t>(w[2]) | (static_cast<uint32_t>(w[3]) << 16)};
        uint32_t b_hi[2] = {static_cast<uint32_t>(w[4]) | (static_cast<uint32_t>(w[5]) << 16),
                            static_cast<uint32_t>(w[6]) | (static_cast<uint32_t>(w[7]) << 16)};
        #pragma unroll
        for (uint32_t ms = 0u; ms < MS; ++ms) {
            const __half* a0p = s_a + (ms * 16u + g) * 136u + tc8 * 16u + t2;
            const __half* a1p = a0p + 8u * 136u;
            uint32_t a[4] = {*reinterpret_cast<const uint32_t*>(a0p), *reinterpret_cast<const uint32_t*>(a1p),
                             *reinterpret_cast<const uint32_t*>(a0p + 8u),
                             *reinterpret_cast<const uint32_t*>(a1p + 8u)};
            float d0[4] = {blk[ms][0], blk[ms][1], blk[ms][2], blk[ms][3]};
            float d1[4] = {blk[ms][4], blk[ms][5], blk[ms][6], blk[ms][7]};
            qmm_frag::mma_f16_v(d0, a, b_lo);
            qmm_frag::mma_f16_v(d1, a, b_hi);
            blk[ms][0] = d0[0]; blk[ms][1] = d0[1]; blk[ms][2] = d0[2]; blk[ms][3] = d0[3];
            blk[ms][4] = d1[0]; blk[ms][5] = d1[1]; blk[ms][6] = d1[2]; blk[ms][7] = d1[3];
        }
    }
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS; ++ms) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[ms][i] = fmaf(blk[ms][i], fsc, acc[ms][i]);
    }
}

template <uint32_t MS>
__device__ __forceinline__ void tfq5m_block_dispatch(
    uint32_t rate_x2, const uint32_t* __restrict__ row_w, uint32_t bc, float fsc, const uint16_t* __restrict__ s_lut,
    const __half* s_a, uint32_t warp, uint32_t lane, float (&acc)[MS][8]
) {
    const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (256ull * rate_x2);
    switch (rate_x2) {
        case 3u:  tfq5m_block<3, MS>(blk_w, fsc, s_lut, s_a, warp, lane, acc); break;
        case 4u:  tfq5m_block<4, MS>(blk_w, fsc, s_lut, s_a, warp, lane, acc); break;
        case 5u:  tfq5m_block<5, MS>(blk_w, fsc, s_lut, s_a, warp, lane, acc); break;
        case 6u:  tfq5m_block<6, MS>(blk_w, fsc, s_lut, s_a, warp, lane, acc); break;
        case 7u:  tfq5m_block<7, MS>(blk_w, fsc, s_lut, s_a, warp, lane, acc); break;
        case 8u:  tfq5m_block<8, MS>(blk_w, fsc, s_lut, s_a, warp, lane, acc); break;
        case 9u:  tfq5m_block<9, MS>(blk_w, fsc, s_lut, s_a, warp, lane, acc); break;
        case 10u: tfq5m_block<10, MS>(blk_w, fsc, s_lut, s_a, warp, lane, acc); break;
        default: break;
    }
}

template <uint32_t BM>
struct Tfq5mSmem {
    alignas(16) uint16_t lut[2048];
    alignas(16) union {
        __half a[2][BM * 136];
        float out[BM * 128];
    } u;
    uint32_t row[BM], slot[BM], out_row[BM], nb;
};

// The item's sums over every input block, the next block rotated into the other A buffer meanwhile, into sm.u.out.
template <uint32_t BM>
__device__ __forceinline__ void tfq5m_span(
    Tfq5mSmem<BM>& sm, const void* __restrict__ x, uint64_t ldx, uint32_t nb, uint32_t nbc,
    const uint16_t* __restrict__ su_sv, uint32_t su_off, bool has_su, uint32_t in_f32, uint32_t rate_x2,
    const uint32_t* __restrict__ row_w, const uint16_t* __restrict__ row_sc, uint32_t warp, uint32_t lane
) {
    constexpr uint32_t MS = BM / 16u;
    float acc[MS][8];
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS; ++ms) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[ms][i] = 0.0f;
    }
    tfq5m_rotate<BM>(x, ldx, sm.row, nb, 0u, su_sv, su_off, has_su, in_f32, sm.u.a[0], warp, lane);
    __syncthreads();
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        if (bc + 1u < nbc) {
            tfq5m_rotate<BM>(x, ldx, sm.row, nb, (bc + 1u) * 128u, su_sv, su_off, has_su, in_f32,
                             sm.u.a[(bc + 1u) & 1u], warp, lane);
        }
        float fsc = __half2float(*reinterpret_cast<const __half*>(&row_sc[bc]));
        tfq5m_block_dispatch<MS>(rate_x2, row_w, bc, fsc, sm.lut, sm.u.a[bc & 1u], warp, lane, acc);
        __syncthreads();
    }
    uint32_t g = lane >> 2, t2 = (lane & 3u) << 1, c0 = warp * 16u + t2;
    #pragma unroll
    for (uint32_t ms = 0u; ms < MS; ++ms) {
        uint32_t r0 = ms * 16u + g;
        *reinterpret_cast<float2*>(sm.u.out + r0 * 128u + c0) = make_float2(acc[ms][0], acc[ms][1]);
        *reinterpret_cast<float2*>(sm.u.out + (r0 + 8u) * 128u + c0) = make_float2(acc[ms][2], acc[ms][3]);
        *reinterpret_cast<float2*>(sm.u.out + r0 * 128u + c0 + 8u) = make_float2(acc[ms][4], acc[ms][5]);
        *reinterpret_cast<float2*>(sm.u.out + (r0 + 8u) * 128u + c0 + 8u) = make_float2(acc[ms][6], acc[ms][7]);
    }
    __syncthreads();
}

// Tensor-core gate or up (x = 2 * out block + projection) into sums[slot][projection][inter] for the grouped finish.
template <uint32_t BM>
__device__ __forceinline__ void tfq5m_gu(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_f16, const void* __restrict__ x,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    float* __restrict__ sums, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t x_stride, uint32_t flags
) {
    __shared__ Tfq5mSmem<BM> sm;
    int32_t eid;
    uint32_t nb = tfq5m_item<BM>(items, counts, members, experts, pick_stride, top_k, 0u, sm.row, sm.slot, sm.out_row,
                                 &sm.nb, eid);
    if (nb == 0u) return;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    uint32_t br = blockIdx.x >> 1, up = blockIdx.x & 1u;
    reinterpret_cast<uint4*>(sm.lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    Tfq5ExpertMeta em = metas[eid];
    uint32_t nbc = dims >> 7, rate = up ? em.up_rate_x2 : em.gate_rate_x2;
    const uint32_t* row_w =
        words + (up ? em.up_word_off : em.gate_word_off) + static_cast<uint64_t>(br) * nbc * (256ull * rate);
    const uint16_t* row_sc = scales + (up ? em.up_sc_off : em.gate_sc_off) + static_cast<uint64_t>(br) * nbc;
    tfq5m_span<BM>(sm, x, x_stride, nb, nbc, su_sv, up ? em.up_su_off : em.gate_su_off,
                   (em.flags & (up ? 4u : 1u)) != 0u, flags & 1u, rate, row_w, row_sc, warp, lane);
    for (uint32_t i = tid; i < nb * 32u; i += 256u) {
        uint32_t r = i >> 5, c = (i & 31u) * 4u;
        float* dst = sums + (static_cast<uint64_t>(sm.slot[r]) * 2u + up) * inter + br * 128u + c;
        *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(sm.u.out + r * 128u + c);
    }
}

// Tensor-core down: each pair's activations act[slot][inter] -> sums -> inv-FWHT -> sv -> ey[row, slot, dims].
template <uint32_t BM>
__device__ __forceinline__ void tfq5m_down(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_f16, const float* __restrict__ act,
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t out_slot_stride, uint32_t flags
) {
    __shared__ Tfq5mSmem<BM> sm;
    int32_t eid;
    uint32_t nb = tfq5m_item<BM>(items, counts, members, experts, pick_stride, top_k, out_slot_stride, sm.row,
                                 sm.slot, sm.out_row, &sm.nb, eid);
    if (nb == 0u) return;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, br = blockIdx.x;
    reinterpret_cast<uint4*>(sm.lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    Tfq5ExpertMeta em = metas[eid];
    uint32_t nbc = inter >> 7;
    const uint32_t* row_w = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* row_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    for (uint32_t r = tid; r < nb; r += 256u) sm.row[r] = sm.slot[r];
    __syncthreads();
    tfq5m_span<BM>(sm, act, inter, nb, nbc, su_sv, em.down_su_off, (em.flags & 16u) != 0u, 1u, em.down_rate_x2, row_w,
                   row_sc, warp, lane);
    uint32_t col = br * 128u + lane * 4u, out_f32 = (flags >> 1) & 1u;
    bool has_sv = (em.flags & 32u) != 0u;
    for (uint32_t r = warp; r < nb; r += 8u) {
        float4 vy = *reinterpret_cast<const float4*>(sm.u.out + r * 128u + lane * 4u);
        tfq5_fwht128_simd4(vy, lane);
        vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, has_sv);
        tfq5_store4_y(ey, static_cast<uint64_t>(sm.out_row[r]) * dims + col, vy, out_f32);
    }
}

// tf_tfq5_moe_gu_mma{16,32,64} and tf_tfq5_moe_down_mma{16,32,64}: the launcher picks BM by pass width.
#define TFQ5M_ENTRIES(BM, GU_NAME, DOWN_NAME) \
extern "C" __global__ __launch_bounds__(256) void GU_NAME( \
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv, \
    const Tfq5ExpertMeta* __restrict__ metas, const uint16_t* __restrict__ lut_f16, const void* __restrict__ x, \
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts, const int32_t* __restrict__ members, \
    float* __restrict__ sums, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, \
    uint32_t x_stride, uint32_t flags) { \
    tfq5m_gu<BM>(words, scales, su_sv, metas, lut_f16, x, items, counts, members, sums, dims, inter, experts, top_k, \
                 pick_stride, x_stride, flags); \
} \
extern "C" __global__ __launch_bounds__(256) void DOWN_NAME( \
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales, const uint16_t* __restrict__ su_sv, \
    const Tfq5ExpertMeta* __restrict__ metas, const uint16_t* __restrict__ lut_f16, const float* __restrict__ act, \
    const int32_t* __restrict__ items, const int32_t* __restrict__ counts, const int32_t* __restrict__ members, \
    void* __restrict__ ey, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, \
    uint32_t out_slot_stride, uint32_t flags) { \
    tfq5m_down<BM>(words, scales, su_sv, metas, lut_f16, act, items, counts, members, ey, dims, inter, experts, top_k, \
                   pick_stride, out_slot_stride, flags); \
}
TFQ5M_ENTRIES(16, tf_tfq5_moe_gu_mma16, tf_tfq5_moe_down_mma16)
TFQ5M_ENTRIES(32, tf_tfq5_moe_gu_mma32, tf_tfq5_moe_down_mma32)
TFQ5M_ENTRIES(64, tf_tfq5_moe_gu_mma64, tf_tfq5_moe_down_mma64)
#undef TFQ5M_ENTRIES
