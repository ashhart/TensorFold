// Routed TFQ v6 experts on FP16 inputs: an input turned by its projection's su and rounded once, tfq6_f16.cuh's dots.
#pragma once
#include "tfq6_f16.cuh"
#include "tfq6_moe.cuh"

// Rows of column blocks that a stage turns at once, one sync for all, and the rows whose outputs turn back at once.
constexpr uint32_t kTfq6F16Ahead = 64u, kTfq6F16Back = 32u;

// A tile's gate and up, side by side in two halves of a block (SIDES = 2) or one after the other.
template <uint32_t BM, uint32_t SIDES>
struct Tfq6MoeF16Smem {
    alignas(16) union {
        uint8_t x[SIDES][(kTfq6F16Ahead + 8u) * kTfq6F16Pitch];
        float y[2][(BM < kTfq6F16Back ? BM : kTfq6F16Back) * 128u];
    } u;
};

// A lane's words of a warp's 16 outputs by 128 inputs at any rate, asked for a column block ahead of their use.
struct Tfq6F16WordsDyn {
    uint32_t w0[8], w1[8];
    __device__ __forceinline__ void request(const uint32_t* __restrict__ w, const Tfq6LaneDesc& d, uint32_t lane) {
        const uint32_t tw = d.tw();
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t* step = w + i * 8u * tw;
            w0[i] = lane < tw ? __ldg(step + lane) : 0u;
            w1[i] = lane + 32u < tw ? __ldg(step + 32u + lane) : 0u;
        }
    }
    template <bool HIGH>
    __device__ __forceinline__ void unpack(const Tfq6LaneDesc& d, uint32_t lane, uint32_t (&b)[8][4]) const {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t lo, hi;
            tfq6_decode_words_i8_dyn<HIGH>(w0[i], w1[i], d, lane, lo, hi);
            tfq6_f16_weights(lo, hi, b[i]);
        }
    }
    // The one place where a warp's rate picks its path: a block's halves may differ in it, and meet at every sync.
    __device__ __forceinline__ void weights(const Tfq6LaneDesc& d, uint32_t lane, uint32_t (&b)[8][4]) const {
        if (d.tw() > 32u) unpack<true>(d, lane, b);
        else unpack<false>(d, lane, b);
    }
};

// x's rows `src`, zeros past `orig` columns, turned by su a stage at a time, and the 128 outputs' sums into acc.
template <uint32_t BM>
__device__ __forceinline__ void tfq6_f16_turned(
    const uint32_t* __restrict__ w, const __half* __restrict__ sc, const uint16_t* __restrict__ su, const Tfq6LaneDesc& d,
    const void* __restrict__ x, uint32_t stride, uint32_t dims, uint32_t orig, uint32_t in_f32, const uint32_t* src, uint32_t nb,
    uint8_t* stage, uint32_t warp, uint32_t lane, float (&acc)[BM / 16u][2][4]
) {
    // Up to 8 rows lie 8 to a block: the dots read on into the next block's, and nothing keeps those sums.
    const uint32_t nbc = dims >> 7, each = 64u * d.tw(), apart = BM == 16u && nb <= 8u ? 8u : BM, ahead = kTfq6F16Ahead / apart;
    w += warp * d.tw();
    Tfq6F16WordsDyn now;
    now.request(w, d, lane);
    #pragma unroll 1
    for (uint32_t base = 0u; base < nbc; base += ahead) {
        if (base) __syncthreads();
        const uint32_t n = min(ahead, nbc - base);
        for (uint32_t i = warp; i < n * nb; i += 8u) {
            const uint32_t k = i / nb, r = i - k * nb, col = (base + k) * 128u + lane * 4u;
            float4 v = tfq6_load4_x(x, static_cast<uint64_t>(src[r]) * stride, col, orig, in_f32);
            v = tfq6_mul_half4(v, su, col);
            tfq6_fwht128_simd4(v, lane);
            *reinterpret_cast<uint2*>(stage + (k * apart + r) * kTfq6F16Pitch + lane * 8u) = tfq6_f16_pack(v);
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t k = 0u; k < n; ++k) {
            const uint32_t bc = base + k;
            if (BM == 16u && bc + TFQ6M_AHEAD < nbc)
                tfq6m_prefetch_block(w + static_cast<uint64_t>(bc + TFQ6M_AHEAD) * each - warp * d.tw(), each, warp * 32u + lane);
            uint32_t b[8][4];
            now.weights(d, lane, b);
            if (bc + 1u < nbc) now.request(w + static_cast<uint64_t>(bc + 1u) * each, d, lane);
            tfq6_f16_dots<BM / 16u>(b, __half2float(sc[bc]) * d.unit, stage + k * apart * kTfq6F16Pitch, nb, lane, acc);
        }
    }
}

// A tile's gate and up (grid=(inter / 128, tiles)), SwiGLU, and the product turned by down's su into FP16.
template <uint32_t BM, uint32_t SIDES>
__device__ __forceinline__ void tfq6_moe_gu_f16(
    Tfq6MoeF16Smem<BM, SIDES>& sm, const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta& em, const void* __restrict__ x, const uint32_t* slots,
    const uint32_t* src, uint32_t nb, uint2* __restrict__ act, uint32_t dims, uint32_t inter, uint32_t stride,
    uint32_t mode, float p0, float p1, uint32_t in_f32
) {
    constexpr uint32_t MT = BM / 16u, back = BM < kTfq6F16Back ? BM : kTfq6F16Back;
    const uint32_t tid = threadIdx.x, warp = (tid >> 5) & 7u, lane = tid & 31u, mine = tid >> 8;
    const uint64_t at = static_cast<uint64_t>(blockIdx.x) * (dims >> 7);
    float acc[3u - SIDES][MT][2][4] = {};
    #pragma unroll
    for (uint32_t pass = 0u; pass < 3u - SIDES; ++pass) {
        const bool up = (SIDES == 2u ? mine : pass) != 0u;
        const uint32_t rate = up ? em.up_rate_x2 : em.gate_rate_x2;
        const uint16_t* su = (em.flags & (up ? 4u : 1u)) ? su_sv + (up ? em.up_su_off : em.gate_su_off) : nullptr;
        const uint32_t* w = words + (up ? em.up_word_off : em.gate_word_off) + at * (256u * rate);
        const __half* sc = reinterpret_cast<const __half*>(scales + (up ? em.up_sc_off : em.gate_sc_off) + at);
        const Tfq6LaneDesc d = tfq6_make_lane_desc(rate, lane);
        uint8_t* stage = sm.u.x[mine];
        if (pass) __syncthreads();
        tfq6_f16_turned<BM>(w, sc, su, d, x, stride, dims, dims, in_f32, src, nb, stage, warp, lane, acc[pass]);
    }
    const uint32_t col = blockIdx.x * 128u + lane * 4u;
    #pragma unroll
    for (uint32_t base = 0u; base < BM; base += back) {
        if (base >= nb) break;
        __syncthreads();
        #pragma unroll
        for (uint32_t m = 0u; m < back / 16u; ++m) {
            #pragma unroll
            for (uint32_t pass = 0u; pass < 3u - SIDES; ++pass)
                tfq6_f16_put(acc[pass][base / 16u + m], sm.u.y[SIDES == 2u ? mine : pass] + m * 16u * 128u, warp, lane);
        }
        __syncthreads();
        for (uint32_t r = tid >> 5; r < back && base + r < nb; r += SIDES * 8u) {
            float4 vg = *reinterpret_cast<const float4*>(sm.u.y[0] + r * 128u + lane * 4u);
            float4 vu = *reinterpret_cast<const float4*>(sm.u.y[1] + r * 128u + lane * 4u);
            tfq6_fwht128_simd4(vg, lane);
            tfq6_fwht128_simd4(vu, lane);
            vg = tfq6_mul_su(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
            vu = tfq6_mul_su(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
            float4 v = make_float4(
                tfq6_activate(vg.x, vu.x, mode, p0, p1), tfq6_activate(vg.y, vu.y, mode, p0, p1),
                tfq6_activate(vg.z, vu.z, mode, p0, p1), tfq6_activate(vg.w, vu.w, mode, p0, p1));
            v = tfq6_mul_su(v, su_sv, em.down_su_off, col, (em.flags & 16u) != 0u);
            tfq6_fwht128_simd4(v, lane);
            act[(static_cast<uint64_t>(slots[base + r]) * inter + col) >> 2] = tfq6_f16_pack(v);
        }
    }
}

// Down of a tile's turned products (grid=(dims / 128, tiles)) into ey[row, slot]; zeros where the pick is not here.
template <uint32_t BM>
__device__ __forceinline__ void tfq6_moe_down_f16(
    Tfq6F16Smem<BM>& sm, const uint32_t* __restrict__ w, const __half* __restrict__ sc, const Tfq6LaneDesc& d,
    const uint32_t* __restrict__ act, const uint32_t* slots, uint32_t nb, uint32_t nbc, float (&acc)[BM / 16u][2][4]
) {
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    auto stage = [&](uint32_t bc) {
        #pragma unroll
        for (uint32_t c = tid; c < BM * 16u; c += 256u) {
            const uint32_t r = c >> 4, at = (c & 15u) * 16u;
            const bool ok = r < nb;
            const uint32_t* from = ok ? act + (static_cast<uint64_t>(slots[r]) * nbc + bc) * 64u + at / 4u : act;
            tf_common::cp16z(sm.u.x[bc & 1u] + r * kTfq6F16Pitch + at, from, ok);
        }
        tf_common::cp_commit();
    };
    Tfq6F16WordsDyn now;
    w += warp * d.tw();
    now.request(w, d, lane);
    stage(0u);
    #pragma unroll 1
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        tf_common::cp_wait<0>();
        __syncthreads();
        if (bc + 1u < nbc) stage(bc + 1u);
        const uint32_t each = 64u * d.tw();
        if (BM == 16u && bc + TFQ6M_AHEAD < nbc) tfq6m_prefetch_block(w + static_cast<uint64_t>(bc + TFQ6M_AHEAD) * each - warp * d.tw(), each, tid);
        uint32_t b[8][4];
        now.weights(d, lane, b);
        if (bc + 1u < nbc) now.request(w + static_cast<uint64_t>(bc + 1u) * (64u * d.tw()), d, lane);
        tfq6_f16_dots<BM / 16u>(b, __half2float(sc[bc]) * d.unit, sm.u.x[bc & 1u], nb, lane, acc);
    }
}

#define TFQ6_MOE_F16(GU, DOWN, BM, SIDES, THREADS) \
extern "C" __global__ __launch_bounds__(THREADS, 3 - SIDES) void GU( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas, const void* x, \
    const Tfq6MoeTile* tiles, const uint32_t* bucket_slots, uint2* act, uint32_t dims, uint32_t inter, uint32_t experts, \
    uint32_t top_k, uint32_t stride, uint32_t mode, float p0, float p1, uint32_t in_f32 \
) { \
    const Tfq6MoeTile tl = tiles[blockIdx.y]; \
    if (tl.nb == 0u || tl.expert >= experts) return; \
    __shared__ uint32_t slots[BM], src[BM]; \
    __shared__ Tfq6ExpertMeta em; \
    __shared__ Tfq6MoeF16Smem<BM, SIDES> sm; \
    const uint32_t tid = threadIdx.x; \
    if (tid < tl.nb) { slots[tid] = bucket_slots[tl.off + tid]; src[tid] = slots[tid] / top_k; } \
    if (tid == 0u) em = metas[tl.expert]; \
    __syncthreads(); \
    tfq6_moe_gu_f16<BM, SIDES>(sm, words, scales, su_sv, em, x, slots, src, tl.nb, act, dims, inter, stride, mode, p0, p1, in_f32); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void DOWN( \
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas, const uint32_t* act, \
    const Tfq6MoeTile* tiles, const uint32_t* bucket_slots, void* ey, uint32_t dims, uint32_t inter, uint32_t experts, \
    uint32_t top_k, uint32_t out_slot_stride, uint32_t out_f32 \
) { \
    const Tfq6MoeTile tl = tiles[blockIdx.y]; \
    if (tl.nb == 0u) return; \
    __shared__ uint32_t slots[BM]; \
    __shared__ Tfq6ExpertMeta em; \
    __shared__ Tfq6F16Smem<BM> sm; \
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, col = blockIdx.x * 128u + lane * 4u; \
    const bool here = tl.expert < experts; \
    if (tid < tl.nb) slots[tid] = bucket_slots[tl.off + tid]; \
    if (tid == 0u && here) em = metas[tl.expert]; \
    __syncthreads(); \
    if (here) { \
        const uint64_t at = static_cast<uint64_t>(blockIdx.x) * (inter >> 7); \
        const uint32_t* w = words + em.down_word_off + at * (256u * em.down_rate_x2); \
        const __half* sc = reinterpret_cast<const __half*>(scales + em.down_sc_off + at); \
        const Tfq6LaneDesc d = tfq6_make_lane_desc(em.down_rate_x2, lane); \
        float acc[BM / 16u][2][4] = {}; \
        tfq6_moe_down_f16<BM>(sm, w, sc, d, act, slots, tl.nb, inter >> 7, acc); \
        __syncthreads(); \
        for (uint32_t m = 0u; m < BM / 16u; ++m) tfq6_f16_put(acc[m], sm.u.y + m * 16u * 128u, warp, lane); \
        __syncthreads(); \
    } \
    for (uint32_t r = warp; r < tl.nb; r += 8u) { \
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f); \
        if (here) { \
            v = *reinterpret_cast<const float4*>(sm.u.y + r * 128u + lane * 4u); \
            tfq6_fwht128_simd4(v, lane); \
            v = tfq6_mul_su(v, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u); \
        } \
        const uint32_t row = slots[r] / top_k, s = slots[r] - row * top_k; \
        tfq6_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims, col, dims, v, out_f32); \
    } \
}
TFQ6_MOE_F16(tf_tfq6_moe_gu_f16_16, tf_tfq6_moe_down_f16_16, 16, 2, 512)
TFQ6_MOE_F16(tf_tfq6_moe_gu_f16_64, tf_tfq6_moe_down_f16_64, 64, 1, 256)
#undef TFQ6_MOE_F16
