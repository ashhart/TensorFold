#pragma once
#include "tfq3_moe_rows.cuh"

// Same-expert members share decoding; epilogues keep the original per-token transforms and rounding.
template <uint32_t BITS>
__device__ __forceinline__ void tf_tfq3_moe_prompt_gu_body(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas, const Tfq3Tables* __restrict__ tables,
    const __half* __restrict__ xrot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    __half* __restrict__ act_rot, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t pick_stride, float limit, uint32_t act_mode
) {
    using namespace tfq3_prompt;
    Group g;
    if (!group(items, counts, members, experts, g)) return;
    Tfq3ExpertMeta em = metas[g.expert];
    uint32_t br = g.output_block, r0 = br * 128u, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t n_bc = dims >> 7, strip = br * 8u + sg, wpb = (BITS == 0u ? em.b_bits : BITS) * 2u;
    const uint32_t* wg = weights + em.gate_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const uint32_t* wu = weights + em.up_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* gs = scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc;
    const __half* us = scales + em.up_sc_off + static_cast<uint64_t>(br) * n_bc;
    const __half* xr[ROWS];
    #pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) {
        xr[r] = xrot + static_cast<uint64_t>(g.pairs[r] / pick_stride) * dims;
    }
    float g0[ROWS], g1[ROWS], u0[ROWS], u1[ROWS];
    int2 home = tfq3_frag_home(lane);
    dispatch<BITS>(em.b_bits, wg, gs, n_bc, tables, xr, g.count, lane, home, g0, g1);
    dispatch<BITS>(em.b_bits, wu, us, n_bc, tables, xr, g.count, lane, home, u0, u1);
    __shared__ float tg_g[ROWS][128], tg_u[ROWS][128];
    if ((lane & 9u) == 0u) {
        uint32_t idx = sg * 16u + home.y;
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            if (r < g.count) {
                tg_g[r][idx] = g0[r]; tg_g[r][idx + 8u] = g1[r];
                tg_u[r][idx] = u0[r]; tg_u[r][idx + 8u] = u1[r];
            }
        }
    }
    __syncthreads();
    if (sg == 0u) {
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            if (r < g.count) {
                float4 gv = make_float4(tg_g[r][lane], tg_g[r][lane + 32u], tg_g[r][lane + 64u], tg_g[r][lane + 96u]);
                float4 uv = make_float4(tg_u[r][lane], tg_u[r][lane + 32u], tg_u[r][lane + 64u], tg_u[r][lane + 96u]);
                tfq3_fwht128_simd4(gv, lane);
                tfq3_fwht128_simd4(uv, lane);
                float4 z;
                uint32_t coord = r0 + lane;
                z.x = tfq3_glu(gv.x * tfq3_sgn(0x9E3779B9u, coord),
                              uv.x * tfq3_sgn(0x9E3779B9u, coord), limit, act_mode) * tfq3_sgn(0x12345678u, coord);
                z.y = tfq3_glu(gv.y * tfq3_sgn(0x9E3779B9u, coord + 32u),
                              uv.y * tfq3_sgn(0x9E3779B9u, coord + 32u), limit, act_mode) * tfq3_sgn(0x12345678u, coord + 32u);
                z.z = tfq3_glu(gv.z * tfq3_sgn(0x9E3779B9u, coord + 64u),
                              uv.z * tfq3_sgn(0x9E3779B9u, coord + 64u), limit, act_mode) * tfq3_sgn(0x12345678u, coord + 64u);
                z.w = tfq3_glu(gv.w * tfq3_sgn(0x9E3779B9u, coord + 96u),
                              uv.w * tfq3_sgn(0x9E3779B9u, coord + 96u), limit, act_mode) * tfq3_sgn(0x12345678u, coord + 96u);
                tfq3_fwht128_simd4(z, lane);
                uint32_t pair = g.pairs[r], row = pair / pick_stride, slot = pair % pick_stride;
                __half* dst = act_rot + (static_cast<uint64_t>(row) * top_k + slot) * inter + r0;
                dst[lane] = __float2half(z.x); dst[lane + 32u] = __float2half(z.y);
                dst[lane + 64u] = __float2half(z.z); dst[lane + 96u] = __float2half(z.w);
            }
        }
    }
}

// Each prompt member keeps the per-pair down projection's accumulation order.
template <uint32_t BITS>
__device__ __forceinline__ void tf_tfq3_moe_prompt_down_body(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas, const Tfq3Tables* __restrict__ tables,
    const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    void* __restrict__ out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t pick_stride, uint32_t out_slot_stride, uint32_t out_f32
) {
    using namespace tfq3_prompt;
    Group g;
    if (!group(items, counts, members, experts, g)) return;
    Tfq3ExpertMeta em = metas[g.expert];
    uint32_t br = g.output_block, r0 = br * 128u, sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t n_bc = inter >> 7, strip = br * 8u + sg, wpb = (BITS == 0u ? em.b_bits : BITS) * 2u;
    const uint32_t* wd = weights + em.down_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* ds = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;
    const __half* ar[ROWS];
    #pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) {
        uint32_t pair = g.pairs[r], row = pair / pick_stride, slot = pair % pick_stride;
        ar[r] = act_rot + (static_cast<uint64_t>(row) * top_k + slot) * inter;
    }
    float a0[ROWS], a1[ROWS];
    int2 home = tfq3_frag_home(lane);
    dispatch<BITS>(em.b_bits, wd, ds, n_bc, tables, ar, g.count, lane, home, a0, a1);
    __shared__ float tg_y[ROWS][128];
    if ((lane & 9u) == 0u) {
        uint32_t idx = sg * 16u + home.y;
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            if (r < g.count) { tg_y[r][idx] = a0[r]; tg_y[r][idx + 8u] = a1[r]; }
        }
    }
    __syncthreads();
    if (sg == 0u) {
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            if (r < g.count) {
                float4 v = make_float4(tg_y[r][lane], tg_y[r][lane + 32u], tg_y[r][lane + 64u], tg_y[r][lane + 96u]);
                tfq3_fwht128_simd4(v, lane);
                uint32_t pair = g.pairs[r], row = pair / pick_stride, slot = pair % pick_stride;
                uint64_t at = (static_cast<uint64_t>(row) * out_slot_stride + slot) * dims + r0 + lane;
                tfq3_store(out, at, v.x * tfq3_sgn(0x9E3779B9u, r0 + lane), out_f32);
                tfq3_store(out, at + 32u, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), out_f32);
                tfq3_store(out, at + 64u, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), out_f32);
                tfq3_store(out, at + 96u, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), out_f32);
            }
        }
    }
}


extern "C" __global__ void tf_tfq3_moe_prompt_gu(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas, const Tfq3Tables* __restrict__ tables,
    const __half* __restrict__ xrot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    __half* __restrict__ act_rot, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t pick_stride, float limit, uint32_t act_mode
) {
    tf_tfq3_moe_prompt_gu_body<0u>(weights, scales, metas, tables, xrot, items, counts, members, act_rot, dims, inter, experts, top_k, pick_stride, limit, act_mode);
}

extern "C" __global__ void tf_tfq3_moe_prompt_gu_4b(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas, const Tfq3Tables* __restrict__ tables,
    const __half* __restrict__ xrot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    __half* __restrict__ act_rot, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t pick_stride, float limit, uint32_t act_mode
) {
    tf_tfq3_moe_prompt_gu_body<4u>(weights, scales, metas, tables, xrot, items, counts, members, act_rot, dims, inter, experts, top_k, pick_stride, limit, act_mode);
}

extern "C" __global__ void tf_tfq3_moe_prompt_down(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas, const Tfq3Tables* __restrict__ tables,
    const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    void* __restrict__ out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t pick_stride, uint32_t out_slot_stride, uint32_t out_f32
) {
    tf_tfq3_moe_prompt_down_body<0u>(weights, scales, metas, tables, act_rot, items, counts, members, out, dims, inter, experts, top_k, pick_stride, out_slot_stride, out_f32);
}

extern "C" __global__ void tf_tfq3_moe_prompt_down_4b(
    const uint32_t* __restrict__ weights, const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas, const Tfq3Tables* __restrict__ tables,
    const __half* __restrict__ act_rot, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    void* __restrict__ out, uint32_t dims, uint32_t inter, uint32_t experts,
    uint32_t top_k, uint32_t pick_stride, uint32_t out_slot_stride, uint32_t out_f32
) {
    tf_tfq3_moe_prompt_down_body<4u>(weights, scales, metas, tables, act_rot, items, counts, members, out, dims, inter, experts, top_k, pick_stride, out_slot_stride, out_f32);
}
