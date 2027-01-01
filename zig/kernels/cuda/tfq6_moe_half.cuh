// TFQ one-row experts with gate and up in their own blocks, to fill the GPU when experts are narrow.
#pragma once
#include "tfq6_moe.cuh"
#include "tfq6_moe_f16.cuh"

// One-row gate and up in their own blocks to pre; tf_tfq6_moe_gu_finish completes like tf_tfq6_moe_gu_swiglu.
extern "C" __global__ __launch_bounds__(256, 3) void tf_tfq6_moe_gu_half(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas,
    const void* __restrict__ x, const int32_t* __restrict__ picks, float* __restrict__ pre,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k, uint32_t pick_stride, uint32_t x_stride,
    uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y, pass = blockIdx.z;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ alignas(16) float sx[8][128];
    __shared__ float sy[128];
    __shared__ Tfq6ExpertMeta s_em;
    uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, g = lane >> 2, t = lane & 3u;
    if (tid == 0u) s_em = metas[eid];
    __syncthreads();

    uint32_t nbc = dims >> 7, in_f32 = flags & 1u;
    bool hsu = (s_em.flags & (pass == 0u ? 1u : 4u)) != 0u;
    uint32_t soff = (pass == 0u) ? s_em.gate_su_off : s_em.up_su_off;
    uint32_t r2 = (pass == 0u) ? s_em.gate_rate_x2 : s_em.up_rate_x2;
    uint64_t woff = (pass == 0u) ? s_em.gate_word_off : s_em.up_word_off;
    uint64_t scoff = (pass == 0u) ? s_em.gate_sc_off : s_em.up_sc_off;
    Tfq6LaneDesc d = tfq6_make_lane_desc(r2, lane);
    const uint32_t* rw = words + woff + static_cast<uint64_t>(br) * nbc * (256ull * r2);
    const uint16_t* rsc = scales + scoff + static_cast<uint64_t>(br) * nbc;
    uint64_t x_base = static_cast<uint64_t>(row) * x_stride;
    float lo[1] = { 0.0f }, hi[1] = { 0.0f };
    for (uint32_t bc_base = 0u; bc_base < nbc; bc_base += 8u) {
        uint32_t bc_w = bc_base + warp;
        if (bc_w < nbc) {
            uint32_t col = bc_w * 128u + lane * 4u;
            float4 vx = tfq6_load4_x(x, x_base, col, dims, in_f32);
            vx = tfq6_mul_su(vx, su_sv, soff, col, hsu);
            tfq6_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(sx[warp] + lane * 4u) = vx;
        }
        __syncthreads();
        uint32_t clen = min(8u, nbc - bc_base);
        if (r2 <= 8u) tfq6m_small_chunk_step<1u, false, 4u, true>(rw, rsc, bc_base, clen, d, sx, warp, lane, lo, hi, nbc);
        else tfq6m_small_chunk_step<1u, true>(rw, rsc, bc_base, clen, d, sx, warp, lane, lo, hi, nbc);
        __syncthreads();
    }
    lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 1); lo[0] += __shfl_xor_sync(0xFFFFFFFFu, lo[0], 2);
    hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 1); hi[0] += __shfl_xor_sync(0xFFFFFFFFu, hi[0], 2);
    if (t == 0u) { sy[warp * 16u + g] = lo[0]; sy[warp * 16u + g + 8u] = hi[0]; }
    __syncthreads();
    if (tid < 128u) pre[(static_cast<uint64_t>(slot_flat) * 2u + pass) * inter + br * 128u + tid] = sy[tid];
}

// tf_tfq6_moe_gu_half's sums: the output rotation, S_v and the activation, as tf_tfq6_moe_gu_swiglu's warp 0 does.
extern "C" __global__ __launch_bounds__(32) void tf_tfq6_moe_gu_finish(
    const uint16_t* __restrict__ su_sv, const Tfq6ExpertMeta* __restrict__ metas, const int32_t* __restrict__ picks,
    const float* __restrict__ pre, void* __restrict__ act_out, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t act_mode, float param0, float param1, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y, lane = threadIdx.x;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    const Tfq6ExpertMeta& em = metas[eid];
    uint32_t col = br * 128u + lane * 4u;
    const float* pg = pre + static_cast<uint64_t>(slot_flat) * 2u * inter;
    float4 vg = *reinterpret_cast<const float4*>(pg + col);
    float4 vu = *reinterpret_cast<const float4*>(pg + inter + col);
    tfq6_fwht128_simd4(vg, lane); tfq6_fwht128_simd4(vu, lane);
    vg = tfq6_mul_su(vg, su_sv, em.gate_sv_off, col, (em.flags & 2u) != 0u);
    vu = tfq6_mul_su(vu, su_sv, em.up_sv_off, col, (em.flags & 8u) != 0u);
    float4 va = make_float4(
        tfq6_activate(vg.x, vu.x, act_mode, param0, param1), tfq6_activate(vg.y, vu.y, act_mode, param0, param1),
        tfq6_activate(vg.z, vu.z, act_mode, param0, param1), tfq6_activate(vg.w, vu.w, act_mode, param0, param1)
    );
    tfq6_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter, col, inter, va, (flags >> 2) & 1u);
}
