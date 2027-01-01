// Lossless Ling Metal decode/verify kernels: fused add+RMSNorm and row-major BF16 GEMV/K-split.
#include <metal_stdlib>
using namespace metal;

struct LingAddNormArgs {
    uint D;
    uint x_stride;
    uint y_stride;
    float eps;
};

struct LingProjArgs {
    uint rows;
    uint n;
    uint k;
    uint ldx;
    uint ldy;
    uint col_off;
    float limit;
    uint pad;
};

// Fused x = bf16(x + delta); y = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))). Grid = (rows, 1, 1), TG = (256,...
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_add_rms_norm(
    device bfloat* X [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* w [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingAddNormArgs& a [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint N = 16u, SPAN = N * 256u; // values a thread reads at once, so that it waits for them once
    threadgroup float part[8];
    device bfloat* x = X + ulong(row) * a.x_stride;
    const device bfloat* d = delta + ulong(row) * a.x_stride;
    device bfloat* y = Y + ulong(row) * a.y_stride;
    bfloat v[N], u[N], g[N];
    float ss = 0.0f;
    for (uint at = t; at < a.D; at += SPAN) {
#pragma clang loop unroll(full)
        for (uint j = 0u; j < N; ++j) {
            const uint i = at + j * 256u < a.D ? at + j * 256u : at;
            v[j] = x[i];
            u[j] = d[i];
            g[j] = w[i];
        }
#pragma clang loop unroll(full)
        for (uint j = 0u; j < N; ++j) {
            if (at + j * 256u >= a.D) break;
            v[j] = bfloat(float(v[j]) + float(u[j]));
            ss = fma(float(v[j]), float(v[j]), ss);
        }
#pragma clang loop unroll(full)
        for (uint j = 0u; j < N; ++j)
            if (at + j * 256u < a.D) x[at + j * 256u] = v[j];
    }
    const float s = simd_sum(ss);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < 8u; ++i) total += part[i];
    const float r = precise::rsqrt(total / float(a.D) + a.eps);
    for (uint at = t; at < a.D; at += SPAN) {
        if (a.D > SPAN) {
#pragma clang loop unroll(full)
            for (uint j = 0u; j < N; ++j) {
                const uint i = at + j * 256u < a.D ? at + j * 256u : at;
                v[j] = x[i];
                g[j] = w[i];
            }
        }
#pragma clang loop unroll(full)
        for (uint j = 0u; j < N; ++j)
            if (at + j * 256u < a.D) y[at + j * 256u] = bfloat(float(g[j]) * float(bfloat(float(v[j]) * r)));
    }
}

// Fast Row-Major BF16 Decode/Verify GEMV & K-Split (BF16 and F32 output)

inline float ling_bf16_dot8(uint4 wv, float4 x0, float4 x1) {
    return dot(float4(as_type<bfloat4>(wv.xy)), x0) + dot(float4(as_type<bfloat4>(wv.zw)), x1);
}

template <typename OutT>
inline void ling_bf16_gemv_r1_impl(
    const device bfloat* X, const device bfloat* W, device OutT* Y, constant LingProjArgs& a,
    uint tg, uint sg, uint lane
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const device bfloat* w0 = W + ulong(j0) * a.k;
    const device bfloat* w1 = has1 ? (W + ulong(j1) * a.k) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 256u) {
        const uint ki = k0 + 8u * lane;
        const uint4 xv = *(const device uint4*)(X + ki);
        const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
        const uint4 w0v = *(const device uint4*)(w0 + ki);
        acc0 += dot(float4(as_type<bfloat4>(w0v.xy)), x0) + dot(float4(as_type<bfloat4>(w0v.zw)), x1);
        if (has1) {
            const uint4 w1v = *(const device uint4*)(w1 + ki);
            acc1 += dot(float4(as_type<bfloat4>(w1v.xy)), x0) + dot(float4(as_type<bfloat4>(w1v.zw)), x1);
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[a.col_off + j0] = OutT(s0);
        if (has1) Y[a.col_off + j1] = OutT(s1);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant LingProjArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { ling_bf16_gemv_r1_impl<bfloat>(X, W, Y, a, tg, sg, lane); }

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_gemv_f32_r1(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device float* Y [[buffer(2)]],
    constant LingProjArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { ling_bf16_gemv_r1_impl<float>(X, W, Y, a, tg, sg, lane); }

template <typename OutT, uint ROWS, bool FULL>
inline void ling_bf16_gemv_chunk(
    const device bfloat* X, const device bfloat* w, constant LingProjArgs& a, device OutT* Y,
    uint j, uint lane, uint base, uint active
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 256u) {
        const uint ki = k0 + 8u * lane;
        const uint4 wv = *(const device uint4*)(w + ki);
        const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.ldx + ki);
            acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && (FULL || r < active)) Y[ulong(base + r) * a.ldy + a.col_off + j] = OutT(v);
    }
}

#define LING_BF16_GEMV_KERNEL(NAME, OUT_T, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device OUT_T* Y [[buffer(2)]], \
    constant LingProjArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    const uint j = tg * sgs + sg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device bfloat* w = W + ulong(j) * a.k; \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_bf16_gemv_chunk<OUT_T, ROWS, true>(X, w, a, Y, j, lane, base, ROWS); \
        else ling_bf16_gemv_chunk<OUT_T, ROWS, false>(X, w, a, Y, j, lane, base, active); \
    } \
}
LING_BF16_GEMV_KERNEL(tf_ling_bf16_gemv_r2, bfloat, 2u)
LING_BF16_GEMV_KERNEL(tf_ling_bf16_gemv_r4, bfloat, 4u)
LING_BF16_GEMV_KERNEL(tf_ling_bf16_gemv_r8, bfloat, 8u)
LING_BF16_GEMV_KERNEL(tf_ling_bf16_gemv_r16, bfloat, 16u)
LING_BF16_GEMV_KERNEL(tf_ling_bf16_gemv_f32_r2, float, 2u)
LING_BF16_GEMV_KERNEL(tf_ling_bf16_gemv_f32_r4, float, 4u)
LING_BF16_GEMV_KERNEL(tf_ling_bf16_gemv_f32_r8, float, 8u)
LING_BF16_GEMV_KERNEL(tf_ling_bf16_gemv_f32_r16, float, 16u)

template <typename OutT, uint ROWS, bool FULL>
inline void ling_bf16_ksplit_chunk(
    const device bfloat* X, const device bfloat* w, LingProjArgs a, device OutT* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[4][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid;
        const uint4 wv = *(const device uint4*)(w + ki);
        const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.ldx + ki);
            acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u) part[sg][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < active) {
        const float total = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane];
        Y[ulong(base + lane) * a.ldy + a.col_off + j] = OutT(total);
    }
}

#define LING_BF16_KSPLIT_KERNEL(NAME, OUT_T, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device OUT_T* Y [[buffer(2)]], \
    constant LingProjArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device bfloat* w = W + ulong(j) * a.k; \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_bf16_ksplit_chunk<OUT_T, ROWS, true>(X, w, a, Y, j, sg, lane, tid, base, ROWS, part); \
        else ling_bf16_ksplit_chunk<OUT_T, ROWS, false>(X, w, a, Y, j, sg, lane, tid, base, active, part); \
    } \
}
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_r1, bfloat, 1u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_r2, bfloat, 2u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_r4, bfloat, 4u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_r8, bfloat, 8u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_r16, bfloat, 16u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_f32_r1, float, 1u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_f32_r2, float, 2u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_f32_r4, float, 4u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_f32_r8, float, 8u)
LING_BF16_KSPLIT_KERNEL(tf_ling_bf16_ksplit_f32_r16, float, 16u)
