// SPDX-License-Identifier: Apache-2.0

#include "utq_common.cuh"
#include "utq_decode.cuh"
#include "utq_decode_fast.cuh"
#include "utq_prefill.cuh"
#include "utq_moe_fast.cuh"
#include "utq_gemm_bf16.cuh"
#include "utq_embed_moe.cuh"
#include "utq_int8_gs64.cuh"

using namespace utq;

extern "C" __global__ void __launch_bounds__(128) utq_prep_bf16_su(
    const uint2* __restrict__ X_bf16,
    const uint32_t* __restrict__ signs_all,
    const uint32_t* __restrict__ expert_ids,
    __nv_bfloat16* __restrict__ X_rot_bf16,
    int K,
    int M_tot,
    int signs_shared,
    const uint32_t* __restrict__ src_tok,
    uint32_t topk) {
    const int blk = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + warp;
    if (row >= M_tot) return;
    const uint32_t e = (expert_ids && !signs_shared) ? expert_ids[row] : 0u;
    const uint32_t* signs_e = signs_all + static_cast<size_t>(e) * (K >> 5);
    const size_t idx4 = (static_cast<size_t>(row) * K + blk * 128) / 4 + lane;
    // Gather during rotation. Down projections already use contiguous expert slots.
    const uint32_t tok = src_tok ? src_tok[row] : (row / topk);
    const uint2 raw = X_bf16[(static_cast<size_t>(tok) * K + blk * 128) / 4 + lane];
    float4 v;
    v.x = __uint_as_float(raw.x << 16);
    v.y = __uint_as_float(raw.x & 0xFFFF0000u);
    v.z = __uint_as_float(raw.y << 16);
    v.w = __uint_as_float(raw.y & 0xFFFF0000u);
    utq_apply_su4(v, signs_e, blk, lane);
    utq_fwht128_warp(v, lane);
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(X_rot_bf16) + idx4 * 2;
    out2[0] = __floats2bfloat162_rn(v.x, v.y);
    out2[1] = __floats2bfloat162_rn(v.z, v.w);
}

extern "C" __global__ void __launch_bounds__(128) utq_prep_dense_bf16(
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ signs_bits,
    __nv_bfloat16* __restrict__ X_rot_bf16,
    uint32_t orig_k,
    uint32_t pad_k,
    uint32_t n_tokens) {
    const uint32_t n_b128 = pad_k >> 7;
    const uint32_t total_warps = n_tokens * n_b128;
    const uint32_t global_warp = static_cast<uint32_t>(blockIdx.x) * 4u + (static_cast<uint32_t>(threadIdx.x) >> 5);
    if (global_warp >= total_warps) return;

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t row = global_warp / n_b128;
    const uint32_t blk = global_warp - row * n_b128;
    const uint32_t col0 = (blk << 7) + (lane << 2);

    float4 v;
    const uint16_t* x_row = X_bf16 + static_cast<size_t>(row) * orig_k;
    if (orig_k == pad_k || col0 + 4u <= orig_k) {
        if ((reinterpret_cast<uintptr_t>(x_row) & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_row + col0));
            v.x = __uint_as_float(raw.x << 16);
            v.y = __uint_as_float(raw.x & 0xFFFF0000u);
            v.z = __uint_as_float(raw.y << 16);
            v.w = __uint_as_float(raw.y & 0xFFFF0000u);
        } else {
            v.x = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 0u)) << 16);
            v.y = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 1u)) << 16);
            v.z = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 2u)) << 16);
            v.w = __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 3u)) << 16);
        }
    } else {
        v.x = (col0 + 0u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 0u)) << 16) : 0.0f;
        v.y = (col0 + 1u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 1u)) << 16) : 0.0f;
        v.z = (col0 + 2u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 2u)) << 16) : 0.0f;
        v.w = (col0 + 3u < orig_k) ? __uint_as_float(static_cast<uint32_t>(__ldg(x_row + col0 + 3u)) << 16) : 0.0f;
    }

    utq_apply_su4(v, signs_bits, static_cast<int>(blk), static_cast<int>(lane));
    utq_fwht128_warp(v, static_cast<int>(lane));

    const size_t out_idx4 = (static_cast<size_t>(row) * pad_k + col0) >> 2;
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(X_rot_bf16) + out_idx4 * 2u;
    out2[0] = __floats2bfloat162_rn(v.x, v.y);
    out2[1] = __floats2bfloat162_rn(v.z, v.w);
}

extern "C" __global__ void __launch_bounds__(256, 2) utq_bf16_gemm_scaled(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t ldc,
    uint32_t col_off) {
    utq_bf16_gemm_swz_impl<128u, 128u>(A, B, scales, C, M, N, K, ldc, col_off);
}

extern "C" __global__ void __launch_bounds__(256, 2) utq_bf16_gemm_scaled_64(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ C,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t ldc,
    uint32_t col_off) {
    utq_bf16_gemm_swz_impl<64u, 128u>(A, B, scales, C, M, N, K, ldc, col_off);
}

extern "C" __global__ void __launch_bounds__(256) utq_dense_splitk_reduce_swiglu_bf16(
    const float* __restrict__ d_part,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    uint16_t* __restrict__ Y_bf16,
    uint32_t N_half,
    int split_k) {
    utq_dense_splitk_reduce_swiglu_impl(d_part, gate_scales, up_scales, Y_bf16, N_half, split_k);
}

extern "C" __global__ void __launch_bounds__(64) utq_bf16_pair_m1(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wa,
    const __nv_bfloat16* __restrict__ wb,
    __nv_bfloat16* __restrict__ ya,
    __nv_bfloat16* __restrict__ yb,
    uint32_t na,
    uint32_t nb,
    uint32_t K,
    uint32_t stride_a,
    uint32_t stride_b) {
    utq_bf16_pair_m1_impl(x, wa, wb, ya, yb, na, nb, K, stride_a, stride_b);
}

extern "C" __global__ void __launch_bounds__(64) utq_bf16_pair_m8(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wa,
    const __nv_bfloat16* __restrict__ wb,
    __nv_bfloat16* __restrict__ ya,
    __nv_bfloat16* __restrict__ yb,
    uint32_t na,
    uint32_t nb,
    uint32_t K,
    uint32_t rows,
    uint32_t stride_a,
    uint32_t stride_b) {
    utq_bf16_pair_m8_impl(x, wa, wb, ya, yb, na, nb, K, rows, stride_a, stride_b);
}

extern "C" __global__ void __launch_bounds__(256) utq_route_ranked(
    const __nv_bfloat16* __restrict__ logits,
    int* __restrict__ picks,
    __nv_bfloat16* __restrict__ weights) {
    utq_route_ranked_impl(logits, picks, weights);
}

extern "C" __global__ void __launch_bounds__(256) utq_splitk_reduce_f32(
    const float* __restrict__ partial,
    const float* __restrict__ scales_all,
    const uint32_t* __restrict__ expert_ids,
    float* __restrict__ Y_out,
    int N,
    int n_groups,
    int B_actual,
    int split_k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    const int g = blockIdx.z;
    if (row >= N || b >= B_actual || g >= n_groups) return;
    const uint32_t e = expert_ids ? expert_ids[g] : static_cast<uint32_t>(g);
    const size_t plane_stride = static_cast<size_t>(n_groups) * B_actual * N;
    const size_t base_idx = (static_cast<size_t>(g) * B_actual + b) * N + row;
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) sum += partial[static_cast<size_t>(sk) * plane_stride + base_idx];
    Y_out[base_idx] = sum * scales_all[static_cast<size_t>(e) * N + row];
}

extern "C" __global__ void __launch_bounds__(256) utq_dense_splitk_reduce_bf16(
    UtqFusedDenseDesc desc,
    const float* __restrict__ d_part,
    uint16_t* __restrict__ Y_bf16,
    int B_actual,
    int split_k,
    float lut_scale) {
    const uint32_t total_N = desc.total_n_rt * 32u;
    const uint32_t g_row = static_cast<uint32_t>(blockIdx.x) * static_cast<uint32_t>(blockDim.x) +
        static_cast<uint32_t>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (g_row >= total_N || b >= B_actual) return;

    const uint32_t g_rt = g_row >> 5;
    const uint32_t lane = g_row & 31u;
    const float* proj_srow = nullptr;
    uint32_t proj_col = 0u;
    uint32_t proj_orign = 0u;
    uint32_t local_rt = 0u;
    utq_resolve_fused_epilogue(desc, g_rt, proj_srow, proj_col, proj_orign, local_rt);

    const uint32_t local_row = local_rt * 32u + lane;
    if (local_row >= proj_orign) return;

    const size_t plane_stride = static_cast<size_t>(B_actual) * total_N;
    const size_t base_idx = static_cast<size_t>(b) * total_N + g_row;
    float sum = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) sum += d_part[static_cast<size_t>(sk) * plane_stride + base_idx];
    const float sc = __ldg(proj_srow + local_row);
    const __nv_bfloat16 bv = __float2bfloat16_rn((sum * lut_scale) * sc);
    const uint16_t raw_b = __bfloat16_as_ushort(bv);
    Y_bf16[static_cast<size_t>(b) * desc.out_stride + proj_col + local_row] = raw_b;
}

extern "C" __global__ void __launch_bounds__(256) utq_build_expert_tiles(
    const uint32_t* __restrict__ d_eids,
    uint32_t slots,
    uint32_t topk,
    uint32_t E,
    uint32_t max_tiles,
    uint32_t* __restrict__ d_counts,
    uint32_t* __restrict__ d_offsets,
    uint32_t* __restrict__ d_tile_offsets,
    uint32_t* __restrict__ d_write_pos,
    UtqExpertTile* __restrict__ d_tiles,
    uint32_t* __restrict__ d_src_tok,
    uint32_t* __restrict__ d_grp_eid,
    uint32_t* __restrict__ d_slot_map) {
    utq_build_expert_tiles_impl(
        d_eids, slots, topk, E, max_tiles, d_counts, d_offsets, d_tile_offsets, d_write_pos, d_tiles, d_src_tok, d_grp_eid, d_slot_map);
}

extern "C" __global__ void __launch_bounds__(256) utq_swiglu_bf16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    uint32_t n,
    uint32_t act_mode,
    float limit,
    float linear_beta) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    out[idx] = __float2bfloat16_rn(utq_swiglu_act(gate[idx], up[idx], act_mode, limit, linear_beta));
}

extern "C" __global__ void __launch_bounds__(256) utq_splitk_reduce_swiglu_bf16(
    const float* __restrict__ gate_part,
    const float* __restrict__ up_part,
    const float* __restrict__ gate_scales,
    const float* __restrict__ up_scales,
    const uint32_t* __restrict__ expert_ids,
    __nv_bfloat16* __restrict__ out,
    int N,
    int n_groups,
    int split_k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.z;
    if (row >= N || g >= n_groups) return;
    const uint32_t e = expert_ids ? expert_ids[g] : static_cast<uint32_t>(g);
    const size_t plane = static_cast<size_t>(n_groups) * N;
    const size_t base = static_cast<size_t>(g) * N + row;
    float sg = 0.0f;
    float su = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        sg += gate_part[static_cast<size_t>(sk) * plane + base];
        su += up_part[static_cast<size_t>(sk) * plane + base];
    }
    const float gv = sg * gate_scales[static_cast<size_t>(e) * N + row];
    const float uv = su * up_scales[static_cast<size_t>(e) * N + row];
    out[base] = __float2bfloat16_rn(utq_swiglu_act(gv, uv, 1u, 0.0f, 0.0f));
}

#define DEF_UTQ_CUDA_PAIR(CB, R) \
extern "C" __global__ void __launch_bounds__(128) utq_dec_sk_cb##CB##_r##R##_b1( \
    const uint32_t* w, const float* sr, const __nv_bfloat16* x, const uint32_t* eids, \
    float* y, const int8_t* lut, int N, int K, int ng, int ba, int sk, \
    const uint8_t* __restrict__ e_rate_cb, const uint64_t* __restrict__ e_word_off) { \
    utq_decode_sk_impl<CB##u, R##u, 1>(w, sr, x, eids, y, lut, N, K, ng, ba, sk, e_rate_cb, e_word_off); \
} \
extern "C" __global__ void __launch_bounds__(256) utq_dense_dec_cb##CB##_r##R##_b1( \
    UtqFusedDenseDesc desc, const __nv_bfloat16* x, float* part, uint16_t* y, const int8_t* lut, int ba, int sk) { \
    utq_dense_decode_bf16_impl<CB##u, R##u, 1>(desc, x, part, y, lut, ba, sk); \
} \
extern "C" __global__ void __launch_bounds__(256) utq_pre_bf16_cb##CB##_r##R( \
    const uint32_t* w, const float* sr, const __nv_bfloat16* x, const UtqExpertTile* tiles, \
    float* y, const int8_t* lut, int N, int K, __nv_bfloat16* dense, unsigned rows, \
    const uint8_t* __restrict__ e_rate_cb, const uint64_t* __restrict__ e_word_off) { \
    __shared__ PrefillStorage<CB> storage; \
    utq_prefill_bf16_tc_impl<CB##u, R##u>(w, sr, x, tiles, y, lut, N, K, dense, rows, e_rate_cb, e_word_off, storage); \
} \
extern "C" __global__ void __launch_bounds__(128) utq_deq_bf16_cb##CB##_r##R( \
    const uint32_t* w, const float* sr, const int8_t* lut, uint16_t* out, uint32_t rt0, uint32_t rc, uint32_t K) { \
    utq_dequant_dense_bf16_impl<CB##u, R##u>(w, sr, lut, out, rt0, rc, K); \
} \
extern "C" __global__ void __launch_bounds__(128) utq_dense_rot1_cb##CB##_r##R##_b1( \
    UtqFusedDenseDesc desc, const uint16_t* x, const uint32_t* signs, float* part, uint16_t* y, const int8_t* lut, int sk) { \
    utq_dense_dec_rot_b1_impl<CB##u, R##u, 1, 4>(desc, x, signs, part, y, lut, sk); \
} \
extern "C" __global__ void __launch_bounds__(256) utq_dense_rot2_cb##CB##_r##R##_b1( \
    UtqFusedDenseDesc desc, const uint16_t* x, const uint32_t* signs, float* part, uint16_t* y, const int8_t* lut, int sk) { \
    utq_dense_dec_rot_b1_impl<CB##u, R##u, 2, 8>(desc, x, signs, part, y, lut, sk); \
} \
extern "C" __global__ void __launch_bounds__(128) utq_moe_gu_cb##CB##_r##R##_b1( \
    const uint32_t* gw, const float* gs, const uint32_t* uw, const float* us, \
    const uint16_t* x, const uint32_t* signs, const uint32_t* eids, \
    float* gp, float* up, __nv_bfloat16* out, \
    const int8_t* lut, uint32_t N, uint32_t K, uint32_t topk, int sk, int signs_shared) { \
    utq_moe_gu_sk_b1_impl<CB##u, R##u>(gw, gs, uw, us, x, signs, eids, gp, up, out, lut, N, K, topk, sk, signs_shared); \
} \
extern "C" __global__ void __launch_bounds__(128) utq_moe_down_cb##CB##_r##R##_b1( \
    const uint32_t* w, const float* s, const uint16_t* x, const uint32_t* signs, const uint32_t* eids, \
    float* out, const int8_t* lut, uint32_t N, uint32_t K, uint32_t slots, int signs_shared) { \
    utq_moe_down_rot_b1_impl<CB##u, R##u>(w, s, x, signs, eids, out, lut, N, K, slots, signs_shared); \
}

#define UTQ_PAIRS(F) \
    F(0, 3) F(0, 4) F(0, 5) F(0, 6) F(0, 7) \
    F(1, 8) F(1, 9) F(1, 10) F(1, 11) F(1, 12) \
    F(2, 8) F(2, 9) F(2, 10) F(2, 11) F(2, 12)
UTQ_PAIRS(DEF_UTQ_CUDA_PAIR)
#undef DEF_UTQ_CUDA_PAIR

// The whole block selects one specialization before staging the codebook or entering the K loop.
extern "C" __global__ void __launch_bounds__(256) utq_prefill_mixed_bf16(
    const uint32_t* words, const float* scales, const __nv_bfloat16* x, const UtqExpertTile* tiles,
    float* dst, const int8_t* lut0, const int8_t* lut1, const int8_t* lut2, int n, int k,
    const uint8_t* pairs, const uint64_t* offsets) {
    __shared__ union {
        PrefillStorage<0> cb0;
        PrefillStorage<1> cb1;
        PrefillStorage<2> cb2;
    } storage;
    const auto tile = tiles[blockIdx.y];
    if (!tile.m_cnt) return;
#define UTQ_PREFILL_CASE(CB, R) case utq_rate_code<CB, R>(): \
    return utq_prefill_bf16_tc_impl<CB, R>(words, scales, x, tiles, dst, lut##CB, n, k, nullptr, 0, \
                                            pairs, offsets, storage.cb##CB);
    switch (pairs[tile.expert]) {
        UTQ_PAIRS(UTQ_PREFILL_CASE)
    }
#undef UTQ_PREFILL_CASE
}
#undef UTQ_PAIRS

// Matches q4_mix_exl3 rounding points (BF16 expert product, gate, shared, combine) with optional slot_map.
extern "C" __global__ void __launch_bounds__(128) utq_qwen4_mix(
    const float* experts, const __nv_bfloat16* weights, const __nv_bfloat16* shared,
    const __nv_bfloat16* gate, __nv_bfloat16* out, unsigned width, const uint32_t* slot_map) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    const unsigned row = blockIdx.y;
    float sum = 0.0f;
    constexpr unsigned top = 8;
    #pragma unroll
    for (unsigned j = 0; j < top; ++j) {
        const size_t slot = static_cast<size_t>(row) * top + j;
        const size_t source = slot_map ? slot_map[slot] : slot;
        if (source == 0xFFFFFFFFu) continue;
        const float product = experts[source * width + col] * __bfloat162float(weights[slot]);
        sum += __bfloat162float(__float2bfloat16(product));
    }
    const size_t index = static_cast<size_t>(row) * width + col;
    const __nv_bfloat16 g = __float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(gate[row]))));
    const __nv_bfloat16 gated = __float2bfloat16(__bfloat162float(shared[index]) * __bfloat162float(g));
    const float value = __bfloat162float(__float2bfloat16(sum)) + __bfloat162float(gated);
    out[index] = __float2bfloat16(value);
}

// Mixed-rate grid: two adjacent 32-row tiles share one staged codebook with independent four-warp sums.
#include "utq_mixed_lookup.cuh"
extern "C" __global__ void __launch_bounds__(256) utq_mixed_lookup_64(
    const uint32_t* words, const float* scales, const __nv_bfloat16* x,
    const uint32_t* ids, float* dst, const int8_t* small_lut, const int8_t* large_lut,
    int n, int k, int slots, int split, const uint8_t* pairs, const uint64_t* offsets) {
    utq::mixed_lookup(words, scales, x, ids, dst, small_lut, large_lut, n, k, slots, split, pairs, offsets);
}

extern "C" __global__ void __launch_bounds__(256) utq_mixed_grouped_64(
    const uint32_t* words, const float* scales, const __nv_bfloat16* x,
    const UtqExpertTile* tiles, const uint32_t* src_tok, float* dst,
    const int8_t* small_lut, const int8_t* large_lut,
    int n, int k, int slots, int split, const uint8_t* pairs, const uint64_t* offsets) {
    utq::mixed_grouped(words, scales, x, tiles, src_tok, dst, small_lut, large_lut, n, k, slots, split, pairs, offsets);
}

#include "utq_dense_batch.cuh"
#define UTQ_BATCH(B,W) \
extern "C" __global__ void __launch_bounds__(32*W) utq_batch_b##B##_w##W( \
    UtqFusedDenseDesc d, const uint16_t* x, const uint32_t* signs, float* part, \
    uint16_t* y, const int8_t* lut, int sk, int rows, int bpw_x2) { \
    utq::dense_batch_dispatch<B,W>(d, x, signs, part, y, lut, sk, rows, bpw_x2); \
}
UTQ_BATCH(2,4)
UTQ_BATCH(4,4)
UTQ_BATCH(4,8)
UTQ_BATCH(8,8)
#undef UTQ_BATCH
