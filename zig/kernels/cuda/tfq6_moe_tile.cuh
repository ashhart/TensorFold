// Prompt projections consuming per-slot X codes and preserving the BF16 intermediate.
#pragma once
#include "tfq6_moe_staged.cuh"

namespace tfq6_rows32 {

struct Stripe {
    static constexpr uint32_t blocks = 8, pitch = blocks * 128 + 16;
    alignas(16) uint8_t x[32][pitch];
    alignas(16) float scale[32][blocks];
};

struct Outputs {
    alignas(16) float gate[32][128], up[32][128];
};

union Tile {
    Stripe stage;
    Outputs y;
};

struct Input {
    const uint32_t* codes;
    const float* scales;
};

struct Projection {
    const uint32_t* words;
    const uint16_t* scales;
    uint32_t rate;
};

__device__ __forceinline__ Projection block(const uint32_t* words, const uint16_t* scales, uint64_t off,
                                           uint32_t sc, uint32_t rate, uint32_t br, uint32_t nbc) {
    uint64_t base = static_cast<uint64_t>(br) * nbc;
    return {words + off + base * (256u * rate), scales + sc + base, rate};
}

// Keep eight input blocks in shared memory and use each decoded B fragment for both groups of rows.
template <bool HIGH>
__device__ __forceinline__ void strip(Projection p, Input x, const uint32_t* slots, uint32_t nbc,
                                     uint32_t nb, Stripe& sm, float (&acc)[2][8], uint32_t warp, uint32_t lane) {
    const auto desc = tfq6_make_lane_desc(p.rate, lane);
    const uint32_t g = lane >> 2, t = lane & 3u, tw = desc.tw();
    uint32_t w0[8], w1[8];
    tfq6m_a8_words<HIGH>(p.words, tw, warp, lane, w0, w1);
    for (uint32_t base = 0; base < nbc; base += Stripe::blocks) {
        if (base) __syncthreads();
        uint32_t used = min(Stripe::blocks, nbc - base);
        for (uint32_t r = warp; r < (nb > 16u ? 32u : 16u); r += 8u) {
            const uint64_t at = (r < nb ? static_cast<uint64_t>(slots[r]) * nbc : 0u) + base;
            const uint4* src = reinterpret_cast<const uint4*>(x.codes + at * 32u);
            uint4* dst = reinterpret_cast<uint4*>(sm.x[r]);
            for (uint32_t i = lane; i < used * 8u; i += 32u)
                dst[i] = r < nb ? __ldg(src + i) : make_uint4(0u, 0u, 0u, 0u);
            if (lane < used) sm.scale[r][lane] = r < nb ? __ldg(x.scales + at + lane) : 0.0f;
        }
        __syncthreads();
        for (uint32_t j = 0; j < used; ++j) {
            const uint32_t bc = base + j;
            uint32_t next0[8], next1[8];
            if (bc + 1 < nbc)
                tfq6m_a8_words<HIGH>(p.words + uint64_t(bc + 1) * (tw << 6), tw, warp, lane, next0, next1);
            float sc = __half2float(*reinterpret_cast<const __half*>(p.scales + bc)) * desc.unit;
            uint32_t lo[4][2], hi[4][2];
            #pragma unroll
            for (uint32_t k = 0; k < 8; ++k)
                tfq6_decode_words_i8<HIGH>(w0[k], w1[k], desc, lane, lo[k / 2][k % 2], hi[k / 2][k % 2]);
            #pragma unroll
            for (uint32_t half = 0; half < 2; ++half) {
                if (16u * half >= nb) continue;
                int32_t d0[4] = {}, d1[4] = {};
                const uint32_t r = 16u * half + g;
                #pragma unroll
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t col = j * 128u + k * 32u + t * 4u;
                    const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&sm.x[r][col]);
                    const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&sm.x[r + 8][col]);
                    uint32_t a[4] = {a0[0], a1[0], a0[4], a1[4]};
                    tfq6_mma_s8(d0, a, lo[k]);
                    tfq6_mma_s8(d1, a, hi[k]);
                }
                const float s0 = sc * sm.scale[r][j], s1 = sc * sm.scale[r + 8][j];
                #pragma unroll
                for (uint32_t k = 0; k < 4; ++k) {
                    acc[half][k] = fmaf(float(d0[k]), k < 2 ? s0 : s1, acc[half][k]);
                    acc[half][k + 4] = fmaf(float(d1[k]), k < 2 ? s0 : s1, acc[half][k + 4]);
                }
            }
            if (bc + 1 < nbc) {
                #pragma unroll
                for (uint32_t k = 0; k < 8; ++k) {
                    w0[k] = next0[k];
                    w1[k] = next1[k];
                }
            }
        }
    }
}

__device__ __forceinline__ void project(Projection p, Input x, const uint32_t* slots, uint32_t nbc, uint32_t nb,
                                       Tile& sm, float (&acc)[2][8], uint32_t warp, uint32_t lane) {
    if (p.rate <= 8u) strip<false>(p, x, slots, nbc, nb, sm.stage, acc, warp, lane);
    else strip<true>(p, x, slots, nbc, nb, sm.stage, acc, warp, lane);
    __syncthreads();
}

__device__ __forceinline__ void put(const float (&acc)[2][8], float (*y)[128], uint32_t nb,
                                    uint32_t warp, uint32_t lane) {
    tfq6m_put_a8(acc[0], y, min(16u, nb), warp, lane);
    if (nb > 16u) tfq6m_put_a8(acc[1], y + 16, nb - 16u, warp, lane);
}

__device__ __forceinline__ void gate_up(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    Input gate, Input up, const Tfq6MoeTile* tiles, const uint32_t* buckets, void* act,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t mode, float p0, float p1
) {
    const auto tl = tiles[blockIdx.y];
    if (!tl.nb || tl.expert >= experts) return;
    const uint32_t br = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, nbc = dims >> 7;
    __shared__ uint32_t slots[32];
    __shared__ Tile sm;
    if (tid < tl.nb) slots[tid] = buckets[tl.off + tid];
    __syncthreads();
    const auto em = metas[tl.expert];
    float ag[2][8] = {}, au[2][8] = {};
    project(block(words, scales, em.gate_word_off, em.gate_sc_off, em.gate_rate_x2, br, nbc),
            gate, slots, nbc, tl.nb, sm, ag, warp, lane);
    project(block(words, scales, em.up_word_off, em.up_sc_off, em.up_rate_x2, br, nbc),
            up, slots, nbc, tl.nb, sm, au, warp, lane);
    put(ag, sm.y.gate, tl.nb, warp, lane);
    put(au, sm.y.up, tl.nb, warp, lane);
    __syncthreads();
    const uint32_t col = br * 128u + lane * 4u;
    for (uint32_t r = warp; r < tl.nb; r += 8u) {
        float4 g = *reinterpret_cast<const float4*>(sm.y.gate[r] + lane * 4u);
        float4 u = *reinterpret_cast<const float4*>(sm.y.up[r] + lane * 4u);
        tfq6_fwht128_simd4(g, lane);
        tfq6_fwht128_simd4(u, lane);
        g = tfq6_mul_su(g, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
        u = tfq6_mul_su(u, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
        float4 a = make_float4(tfq6_activate(g.x, u.x, mode, p0, p1), tfq6_activate(g.y, u.y, mode, p0, p1),
                               tfq6_activate(g.z, u.z, mode, p0, p1), tfq6_activate(g.w, u.w, mode, p0, p1));
        tfq6_store4_y(act, uint64_t(slots[r]) * inter, col, inter, a, 0u);
    }
}
}  // namespace tfq6_rows32

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_gu_a8_strip_32(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    const uint32_t* gx, const float* gs, const uint32_t* ux, const float* us,
    const Tfq6MoeTile* tiles, const uint32_t* buckets, void* act,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t mode, float p0, float p1
) {
    tfq6_rows32::gate_up(words, scales, su_sv, metas, {gx, gs}, {ux, us}, tiles, buckets, act,
                         dims, inter, experts, mode, p0, p1);
}

extern "C" __global__ __launch_bounds__(256, 2) void tf_tfq6_moe_down_a8_strip_32(
    const uint32_t* words, const uint16_t* scales, const uint16_t* su_sv, const Tfq6ExpertMeta* metas,
    const uint32_t* x, const float* xs, const Tfq6MoeTile* tiles, const uint32_t* buckets,
    void* ey, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t stride, uint32_t out_f32
) {
    const auto tl = tiles[blockIdx.y];
    if (!tl.nb) return;
    const uint32_t br = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t col = br * 128u + lane * 4u;
    __shared__ uint32_t slots[32];
    __shared__ tfq6_rows32::Tile sm;
    if (tid < tl.nb) slots[tid] = buckets[tl.off + tid];
    __syncthreads();
    if (tl.expert < experts) {
        const auto em = metas[tl.expert];
        const uint32_t nbc = inter >> 7;
        float ad[2][8] = {};
        tfq6_rows32::project(tfq6_rows32::block(words, scales, em.down_word_off, em.down_sc_off,
                                                em.down_rate_x2, br, nbc), {x, xs}, slots, nbc, tl.nb, sm, ad, warp, lane);
        tfq6_rows32::put(ad, sm.y.gate, tl.nb, warp, lane);
        __syncthreads();
    }
    for (uint32_t r = warp; r < tl.nb; r += 8u) {
        float4 y = make_float4(0, 0, 0, 0);
        if (tl.expert < experts) {
            const auto em = metas[tl.expert];
            y = *reinterpret_cast<const float4*>(sm.y.gate[r] + lane * 4u);
            tfq6_fwht128_simd4(y, lane);
            y = tfq6_mul_su(y, su_sv, em.down_sv_off, col, (em.flags & 32u) != 0u);
        }
        const uint32_t slot = slots[r];
        tfq6_store4_y(ey, (uint64_t(slot / top_k) * stride + slot % top_k) * dims, col, dims, y, out_f32);
    }
}
