// Fused low, injection and up-mix rows over the same 64-column groups as the separate projections.
#pragma once
#include "qwen4_hc_act.cuh"

// F16-weight row tiles: the BF16 tiles' thread layout and operation order, the weights widened once a load.
struct HcnF16Quad { float a[8], b[8]; };
__device__ __forceinline__ float hcn_f16_lo(unsigned u) { return TF_HALF((unsigned short)(u & 0xffffu)); }
__device__ __forceinline__ float hcn_f16_hi(unsigned u) { return TF_HALF((unsigned short)(u >> 16)); }
__device__ __forceinline__ HcnF16Quad hcn_f16_widen(uint4 w0, uint4 w1) {
    HcnF16Quad q;
    q.a[0] = hcn_f16_lo(w0.x); q.a[1] = hcn_f16_hi(w0.x); q.a[2] = hcn_f16_lo(w0.y); q.a[3] = hcn_f16_hi(w0.y);
    q.a[4] = hcn_f16_lo(w0.z); q.a[5] = hcn_f16_hi(w0.z); q.a[6] = hcn_f16_lo(w0.w); q.a[7] = hcn_f16_hi(w0.w);
    q.b[0] = hcn_f16_lo(w1.x); q.b[1] = hcn_f16_hi(w1.x); q.b[2] = hcn_f16_lo(w1.y); q.b[3] = hcn_f16_hi(w1.y);
    q.b[4] = hcn_f16_lo(w1.z); q.b[5] = hcn_f16_hi(w1.z); q.b[6] = hcn_f16_lo(w1.w); q.b[7] = hcn_f16_hi(w1.w);
    return q;
}
// tf_wo_c_bf16_group4t's tree over one quad lane's eight pairs.
__device__ __forceinline__ float hcn_f16_group4t(uint4 x0, uint4 x1, const HcnF16Quad& w) {
    float v[8];
    v[0] = tf_wo_c_pair_fma<0>(tf_wo_bf_lo(x0.x), w.a[0], tf_wo_bf_lo(x1.x), w.b[0]);
    v[1] = tf_wo_c_pair_fma<0>(tf_wo_bf_hi(x0.x), w.a[1], tf_wo_bf_hi(x1.x), w.b[1]);
    v[2] = tf_wo_c_pair_fma<0>(tf_wo_bf_lo(x0.y), w.a[2], tf_wo_bf_lo(x1.y), w.b[2]);
    v[3] = tf_wo_c_pair_fma<0>(tf_wo_bf_hi(x0.y), w.a[3], tf_wo_bf_hi(x1.y), w.b[3]);
    v[4] = tf_wo_c_pair_fma<0>(tf_wo_bf_lo(x0.z), w.a[4], tf_wo_bf_lo(x1.z), w.b[4]);
    v[5] = tf_wo_c_pair_fma<0>(tf_wo_bf_hi(x0.z), w.a[5], tf_wo_bf_hi(x1.z), w.b[5]);
    v[6] = tf_wo_c_pair_fma<0>(tf_wo_bf_lo(x0.w), w.a[6], tf_wo_bf_lo(x1.w), w.b[6]);
    v[7] = tf_wo_c_pair_fma<0>(tf_wo_bf_hi(x0.w), w.a[7], tf_wo_bf_hi(x1.w), w.b[7]);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 2);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], 1);
    const float c0 = v[0] + v[4], c1 = v[1] + v[5], c2 = v[2] + v[6], c3 = v[3] + v[7];
    const float d0 = c0 + c2, d1 = c1 + c3;
    return d0 + d1;
}

template<int RM, int F16>
__device__ __forceinline__ void qwen4_hcn_downinj_rows_run(
    const unsigned short* x, const unsigned char* w, unsigned short* low, const unsigned char* gate_w,
    unsigned short* gates, int rows) {
    const int lane = int(threadIdx.x & 31u);
    const bool gate = blockIdx.x >= 256u;
    const int col = gate ? int(blockIdx.x) - 256 : int(blockIdx.x);
    const int g = lane >> 2, t = lane & 3;
    const uint4* wv = reinterpret_cast<const uint4*>((gate ? gate_w : w) + (TF_INDEX)col * 16384ull);
    const uint4* xv_base = reinterpret_cast<const uint4*>(x);
    float total[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) total[r] = 0.0f;
    for (int first = 0; first < 8192; first += 512) {
        const int idx0 = (first >> 3) + g * 8 + t;
        const int idx1 = idx0 + 4;
        const uint4 w0 = wv[idx0];
        const uint4 w1 = wv[idx1];
        const HcnF16Quad wq = F16 ? hcn_f16_widen(w0, w1) : HcnF16Quad{};
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            const uint4* xv = xv_base + (TF_INDEX)(r < rows ? r : rows - 1) * 1024ull;
            const float group = F16 ? hcn_f16_group4t(xv[idx0], xv[idx1], wq) : tf_wo_c_bf16_group4t<0>(xv[idx0], xv[idx1], w0, w1);
            total[r] = tf_wo_c_gather8_add<0>(total[r], group, lane);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (r < rows) (gate ? gates : low)[r * (gate ? 4 : 256) + col] = tf_hc_activation(tf_wo_round(total[r]), 4, gate);
        }
    }
}

template<int RM, int F16>
__device__ __forceinline__ void qwen4_hcn_upmix_rows_run(
    const unsigned short* x, const unsigned char* w, const unsigned short* normed, unsigned short* mixed, int rows) {
    const int lane = int(threadIdx.x & 31u);
    const int half = int(threadIdx.x >> 4); // eight half warps a block: stream = half & 3 of channel half >> 2
    const int col = (half & 3) * 2048 + int(blockIdx.x) * 2 + (half >> 2);
    const int g = (lane >> 2) & 3, t = lane & 3;
    const uint4* wv = reinterpret_cast<const uint4*>(w + (TF_INDEX)col * 512ull);
    const uint4* xv_base = reinterpret_cast<const uint4*>(x);
    const int idx0 = g * 8 + t;
    const int idx1 = idx0 + 4;
    const uint4 w0 = wv[idx0];
    const uint4 w1 = wv[idx1];
    const HcnF16Quad wq = F16 ? hcn_f16_widen(w0, w1) : HcnF16Quad{};
    __shared__ float terms[RM][8];
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        const int row = r < rows ? r : rows - 1;
        const uint4* xv = xv_base + (TF_INDEX)row * 32ull;
        const float group = F16 ? hcn_f16_group4t(xv[idx0], xv[idx1], wq) : tf_wo_c_bf16_group4t<0>(xv[idx0], xv[idx1], w0, w1);
        const float total = tf_wo_c_gather4_add<0>(0.0f, group, lane);
        if ((lane & 15) == 0 && r < rows)
            terms[r][half] = tf_glue::hc_mix_term(tf_wo_bf(tf_wo_round(total)), tf_wo_bf(normed[(TF_INDEX)row * 8192ull + col]));
    }
    __syncthreads();
    if (int(threadIdx.x) < 2 * rows) {
        const int row = int(threadIdx.x) >> 1, i = int(threadIdx.x) & 1;
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) sum = __fadd_rn(sum, terms[row][i * 4 + s]);
        mixed[row * 2048 + int(blockIdx.x) * 2 + i] = __bfloat16_as_ushort(__float2bfloat16_rn(__fdiv_rn(sum, 4.0f)));
    }
}

#define TF_QWEN4_HCN_ROWS(SUFFIX, RM, F16) \
extern "C" __global__ void __launch_bounds__(128) tf_qwen4_hcn_downinj_##SUFFIX(const unsigned short* x, const unsigned char* w, \
unsigned short* low, const unsigned char* gate_w, unsigned short* gates, int rows) { \
    qwen4_hcn_downinj_rows_run<RM, F16>(x, w, low, gate_w, gates, rows); \
} \
extern "C" __global__ void __launch_bounds__(128) tf_qwen4_hcn_upmix_##SUFFIX(const unsigned short* x, const unsigned char* w, \
const unsigned short* normed, unsigned short* mixed, int rows) { \
    qwen4_hcn_upmix_rows_run<RM, F16>(x, w, normed, mixed, rows); \
}
TF_QWEN4_HCN_ROWS(bf16_m1, 1, 0)
TF_QWEN4_HCN_ROWS(bf16_m2, 2, 0)
TF_QWEN4_HCN_ROWS(bf16_m4, 4, 0)
TF_QWEN4_HCN_ROWS(bf16_m8, 8, 0)
TF_QWEN4_HCN_ROWS(bf16_m16, 16, 0)
TF_QWEN4_HCN_ROWS(f16_m1, 1, 1)
TF_QWEN4_HCN_ROWS(f16_m2, 2, 1)
TF_QWEN4_HCN_ROWS(f16_m4, 4, 1)
TF_QWEN4_HCN_ROWS(f16_m8, 8, 1)
TF_QWEN4_HCN_ROWS(f16_m16, 16, 1)

// Int8 group-size-64 (F16 scale) fused HC down+inject and up+mix rows (hoisted scale, 4-way FP32 accum).
__device__ __forceinline__ float hcn_gs64_lane16(uint4 x0, uint4 x1, uint4 codes, float scale) {
    const unsigned cw[4] = {codes.x, codes.y, codes.z, codes.w};
    const unsigned xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const unsigned ww = cw[g];
        const unsigned x01 = xw[g * 2];
        const unsigned x23 = xw[g * 2 + 1];
        a0 = __fmaf_rn(__uint_as_float(x01 << 16), float(static_cast<signed char>(ww & 255u)), a0);
        a1 = __fmaf_rn(__uint_as_float(x01 & 0xffff0000u), float(static_cast<signed char>((ww >> 8) & 255u)), a1);
        a2 = __fmaf_rn(__uint_as_float(x23 << 16), float(static_cast<signed char>((ww >> 16) & 255u)), a2);
        a3 = __fmaf_rn(__uint_as_float(x23 & 0xffff0000u), float(static_cast<signed char>(ww >> 24)), a3);
    }
    return ((a0 + a1) + (a2 + a3)) * scale;
}

// Row-invariant 8-warp HC down+inject gs64 (1 CTA per (col, row), grid.y = rows).
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hcn_downinj_gs64_m1(
    const unsigned short* x, const unsigned char* w, const unsigned short* s, unsigned short* low,
    const unsigned char* gate_w, const unsigned short* gate_s, unsigned short* gates, int rows) {
    const int r = int(blockIdx.y);
    if (r >= rows) return;
    const int warp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31u);
    const bool gate = blockIdx.x >= 256u;
    const int col = gate ? int(blockIdx.x) - 256 : int(blockIdx.x);
    const int g = lane >> 2, t = lane & 3;
    const uint4* wv = reinterpret_cast<const uint4*>((gate ? gate_w : w) + (TF_INDEX)col * 8192ull);
    const unsigned short* sv = (gate ? gate_s : s) + (TF_INDEX)col * 128ull;
    const uint4* xv_base = reinterpret_cast<const uint4*>(x + (TF_INDEX)r * 8192ull);
    const int g0 = warp * 16 + g, g1 = g0 + 8;
    const int x0a = g0 * 8 + t * 2, x0b = g1 * 8 + t * 2;
    const uint4 c0 = __ldg(wv + g0 * 4 + t);
    const float s0 = TF_HALF(__ldg(sv + g0));
    const uint4 xa0 = __ldg(xv_base + x0a), xa1 = __ldg(xv_base + x0a + 1);
    const uint4 c1 = __ldg(wv + g1 * 4 + t);
    const float s1 = TF_HALF(__ldg(sv + g1));
    const uint4 xb0 = __ldg(xv_base + x0b), xb1 = __ldg(xv_base + x0b + 1);
    float sum_w = __fadd_rn(hcn_gs64_lane16(xa0, xa1, c0, s0), hcn_gs64_lane16(xb0, xb1, c1, s1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_w = __fadd_rn(sum_w, __shfl_xor_sync(0xffffffffu, sum_w, off));
    __shared__ float wsum1[8];
    if (lane == 0) wsum1[warp] = sum_w;
    __syncthreads();
    if (threadIdx.x == 0) {
        const float sum = __fadd_rn(
            __fadd_rn(__fadd_rn(wsum1[0], wsum1[1]), __fadd_rn(wsum1[2], wsum1[3])),
            __fadd_rn(__fadd_rn(wsum1[4], wsum1[5]), __fadd_rn(wsum1[6], wsum1[7])));
        (gate ? gates + (TF_INDEX)r * 4ull : low + (TF_INDEX)r * 256ull)[col] = tf_hc_activation(tf_wo_round(sum), 4, gate);
    }
}
// Zero-barrier, zero-SMEM row-invariant HC up+mix gs64 (1 warp/channel, 4 channels/CTA, grid.y = rows).
extern "C" __global__ void __launch_bounds__(128) tf_qwen4_hcn_upmix_gs64_m1(
    const unsigned short* x, const unsigned char* w, const unsigned short* s,
    const unsigned short* normed, unsigned short* mixed, int rows) {
    const int r = int(blockIdx.y);
    if (r >= rows) return;
    const int warp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31u);
    const int ch = int(blockIdx.x) * 4 + warp;
    const int st = lane >> 3, t = lane & 7;
    const int grp = t >> 1, half = t & 1;
    const int col = st * 2048 + ch;
    const uint4* wv = reinterpret_cast<const uint4*>(w + (TF_INDEX)col * 256ull);
    const uint4* xv = reinterpret_cast<const uint4*>(x + (TF_INDEX)r * 256ull);
    const uint4 c0 = __ldg(wv + grp * 4 + half * 2);
    const uint4 c1 = __ldg(wv + grp * 4 + half * 2 + 1);
    const float sc = TF_HALF(__ldg(s + (TF_INDEX)col * 4ull + grp));
    const int x0 = grp * 8 + half * 4;
    const uint4 xa0 = __ldg(xv + x0), xa1 = __ldg(xv + x0 + 1);
    const uint4 xb0 = __ldg(xv + x0 + 2), xb1 = __ldg(xv + x0 + 3);
    float part = __fadd_rn(hcn_gs64_lane16(xa0, xa1, c0, sc), hcn_gs64_lane16(xb0, xb1, c1, sc));
    part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, 4));
    part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, 2));
    part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, 1));
    float term = (t == 0) ? tf_glue::hc_mix_term(tf_wo_bf(tf_wo_round(part)), tf_wo_bf(__ldg(normed + (TF_INDEX)r * 8192ull + col))) : 0.0f;
    term = __fadd_rn(term, __shfl_xor_sync(0xffffffffu, term, 16));
    term = __fadd_rn(term, __shfl_xor_sync(0xffffffffu, term, 8));
    if (lane == 0) mixed[(TF_INDEX)r * 2048ull + ch] = __bfloat16_as_ushort(__float2bfloat16_rn(__fdiv_rn(term, 4.0f)));
}
