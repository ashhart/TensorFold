// Ling-3.1/3.2 Metal decode/verify kernels: fused add+RMSNorm, Q8, Q4, BF16, and Q4_g64 GEMV/K-split/SwiGLU.
#include <metal_stdlib>
using namespace metal;

struct LingAddNormArgs {
    uint D;
    uint x_stride;
    uint y_stride;
    float eps;
};

struct LingQuantSetupArgs {
    uint n;
    uint k;
};

struct LingQuantArgs {
    uint rows;
    uint n;
    uint k;
    uint ldx;
    uint ldy;
    uint col_off;
    float limit;
    uint pad;
};

// Fused x = bf16(x + delta); y = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))). Grid=(rows,1,1), TG=(256,1,1).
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
    threadgroup float part[8];
    device bfloat* x = X + ulong(row) * a.x_stride;
    const device bfloat* d = delta + ulong(row) * a.x_stride;
    device bfloat* y = Y + ulong(row) * a.y_stride;
    float ss = 0.0f;
    for (uint i = t; i < a.D; i += 256u) {
        const bfloat v = bfloat(float(x[i]) + float(d[i]));
        x[i] = v;
        const float fv = float(v);
        ss = fma(fv, fv, ss);
    }
    const float s = simd_sum(ss);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < 8u; ++i) total += part[i];
    const float r = precise::rsqrt(total / float(a.D) + a.eps);
    for (uint i = t; i < a.D; i += 256u) {
        y[i] = bfloat(float(w[i]) * float(bfloat(float(x[i]) * r)));
    }
}

// Group-64 symmetric INT8 (Q8): quantize BF16 [N, K] to int8 + FP32 scale. Grid=(K/64,N,1), TG=(32,1,1).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ling_q8_quant(
    const device bfloat* W [[buffer(0)]],
    device char4* Wq [[buffer(1)]],
    device float* S [[buffer(2)]],
    constant LingQuantSetupArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, row = tg.y, groups = a.k >> 6;
    if (g >= groups || row >= a.n) return;
    const ulong base = ulong(row) * a.k + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const float am = simd_max(max(fabs(w0), fabs(w1)));
    const float sc = am > 0.0f ? (am / 127.0f) : 0.0f;
    const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
    const int q0 = int(clamp(rint(w0 * inv), -127.0f, 127.0f));
    const int q1 = int(clamp(rint(w1 * inv), -127.0f, 127.0f));
    const int q2 = simd_shuffle_down(q0, 1u);
    const int q3 = simd_shuffle_down(q1, 1u);
    if ((lane & 1u) == 0u) {
        Wq[ulong(row) * (a.k >> 2) + ulong(g) * 16u + (lane >> 1)] = char4(char(q0), char(q1), char(q2), char(q3));
    }
    if (lane == 0u) S[ulong(row) * groups + g] = sc;
}

inline float ling_q8_dot8(uint2 wv, float4 x0, float4 x1) {
    return dot(float4(as_type<char4>(wv.x)), x0) + dot(float4(as_type<char4>(wv.y)), x1);
}

// Single-row Q8 GEMV: 4 SGs x 2 cols/SG = 8 cols/TG, 2x K-unrolled (512) + 256 tail (K % 256 == 0).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q8_gemv_r1(
    const device bfloat* X [[buffer(0)]],
    const device uint2* Wq [[buffer(1)]],
    const device float* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const uint kw = a.k >> 3, kg = a.k >> 6;
    const device uint2* wq0 = Wq + ulong(j0) * kw;
    const device uint2* wq1 = has1 ? (Wq + ulong(j1) * kw) : wq0;
    const device float* sc0 = S + ulong(j0) * kg;
    const device float* sc1 = has1 ? (S + ulong(j1) * kg) : sc0;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        const uint4 xa = *(const device uint4*)(X + ki);
        const uint4 xb = *(const device uint4*)(X + ki + 256u);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
        const uint2 w0a = wq0[wi], w0b = wq0[wi + 32u];
        const float s0a = sc0[si], s0b = sc0[si + 4u];
        acc0 += dot(float4(as_type<char4>(w0a.x)) * s0a, xa0) + dot(float4(as_type<char4>(w0a.y)) * s0a, xa1);
        acc0 += dot(float4(as_type<char4>(w0b.x)) * s0b, xb0) + dot(float4(as_type<char4>(w0b.y)) * s0b, xb1);
        if (has1) {
            const uint2 w1a = wq1[wi], w1b = wq1[wi + 32u];
            const float s1a = sc1[si], s1b = sc1[si + 4u];
            acc1 += dot(float4(as_type<char4>(w1a.x)) * s1a, xa0) + dot(float4(as_type<char4>(w1a.y)) * s1a, xa1);
            acc1 += dot(float4(as_type<char4>(w1b.x)) * s1b, xb0) + dot(float4(as_type<char4>(w1b.y)) * s1b, xb1);
        }
    }
    if (k0 < a.k) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        const uint4 xa = *(const device uint4*)(X + ki);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        const uint2 w0a = wq0[wi];
        const float s0a = sc0[si];
        acc0 += dot(float4(as_type<char4>(w0a.x)) * s0a, xa0) + dot(float4(as_type<char4>(w0a.y)) * s0a, xa1);
        if (has1) {
            const uint2 w1a = wq1[wi];
            const float s1a = sc1[si];
            acc1 += dot(float4(as_type<char4>(w1a.x)) * s1a, xa0) + dot(float4(as_type<char4>(w1a.y)) * s1a, xa1);
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[a.col_off + j0] = bfloat(s0);
        if (has1) Y[a.col_off + j1] = bfloat(s1);
    }
}

template <uint ROWS, bool FULL>
inline void ling_q8_gemv_chunk(
    const device bfloat* X, const device uint2* wq, const device float* sc,
    constant LingQuantArgs& a, device bfloat* Y, uint j, uint lane, uint base, uint active
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        const uint2 wa = wq[wi], wb = wq[wi + 32u];
        const float sa = sc[si], sb = sc[si + 4u];
        const float4 wa0 = float4(as_type<char4>(wa.x)) * sa, wa1 = float4(as_type<char4>(wa.y)) * sa;
        const float4 wb0 = float4(as_type<char4>(wb.x)) * sb, wb1 = float4(as_type<char4>(wb.y)) * sb;
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.ldx + ki);
            acc[r] += dot(wa0, float4(as_type<bfloat4>(xv.xy))) + dot(wa1, float4(as_type<bfloat4>(xv.zw)));
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.ldx + ki + 256u);
            acc[r] += dot(wb0, float4(as_type<bfloat4>(xv.xy))) + dot(wb1, float4(as_type<bfloat4>(xv.zw)));
        }
    }
    if (k0 < a.k) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        const uint2 wa = wq[wi];
        const float sa = sc[si];
        const float4 wa0 = float4(as_type<char4>(wa.x)) * sa, wa1 = float4(as_type<char4>(wa.y)) * sa;
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.ldx + ki);
            acc[r] += dot(wa0, float4(as_type<bfloat4>(xv.xy))) + dot(wa1, float4(as_type<bfloat4>(xv.zw)));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && (FULL || r < active)) Y[ulong(base + r) * a.ldy + a.col_off + j] = bfloat(v);
    }
}

#define LING_Q8_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint2* Wq [[buffer(1)]], const device float* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant LingQuantArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    const uint j = tg * sgs + sg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint2* wq = Wq + ulong(j) * (a.k >> 3); \
    const device float* sc = S + ulong(j) * (a.k >> 6); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q8_gemv_chunk<ROWS, true>(X, wq, sc, a, Y, j, lane, base, ROWS); \
        else ling_q8_gemv_chunk<ROWS, false>(X, wq, sc, a, Y, j, lane, base, active); \
    } \
}
LING_Q8_GEMV_KERNEL(tf_ling_q8_gemv_r2, 2u)
LING_Q8_GEMV_KERNEL(tf_ling_q8_gemv_r4, 4u)
LING_Q8_GEMV_KERNEL(tf_ling_q8_gemv_r8, 8u)
LING_Q8_GEMV_KERNEL(tf_ling_q8_gemv_r16, 16u)

template <uint ROWS, bool FULL>
inline void ling_q8_ksplit_chunk(
    const device bfloat* X, const device uint2* wq, const device float* sc, LingQuantArgs a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[4][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid;
        const uint2 wv = wq[(k0 >> 3) + tid];
        const float s = sc[(k0 >> 6) + (tid >> 3)];
        const float4 w0 = float4(as_type<char4>(wv.x)) * s, w1 = float4(as_type<char4>(wv.y)) * s;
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
        Y[ulong(base + lane) * a.ldy + a.col_off + j] = bfloat(total);
    }
}

#define LING_Q8_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint2* Wq [[buffer(1)]], const device float* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant LingQuantArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint2* wq = Wq + ulong(j) * (a.k >> 3); \
    const device float* sc = S + ulong(j) * (a.k >> 6); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q8_ksplit_chunk<ROWS, true>(X, wq, sc, a, Y, j, sg, lane, tid, base, ROWS, part); \
        else ling_q8_ksplit_chunk<ROWS, false>(X, wq, sc, a, Y, j, sg, lane, tid, base, active, part); \
    } \
}
LING_Q8_KSPLIT_KERNEL(tf_ling_q8_ksplit_r1, 1u)
LING_Q8_KSPLIT_KERNEL(tf_ling_q8_ksplit_r2, 2u)
LING_Q8_KSPLIT_KERNEL(tf_ling_q8_ksplit_r4, 4u)
LING_Q8_KSPLIT_KERNEL(tf_ling_q8_ksplit_r8, 8u)
LING_Q8_KSPLIT_KERNEL(tf_ling_q8_ksplit_r16, 16u)

template <uint ROWS, bool FULL>
inline void ling_q8_gu_swiglu_chunk(
    const device bfloat* X, const device uint2* wg, const device float* sg_p,
    const device uint2* wu, const device float* su_p, device bfloat* ACT, constant LingQuantArgs& a,
    uint j, uint sg, uint lane, uint tid, uint base, uint active,
    threadgroup float (&pg)[4][ROWS], threadgroup float (&pu)[4][ROWS]
) {
    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid, wi = (k0 >> 3) + tid, si = (k0 >> 6) + (tid >> 3);
        const uint2 wgv = wg[wi], wuv = wu[wi];
        const float s_g = sg_p[si], s_u = su_p[si];
        const float4 g0 = float4(as_type<char4>(wgv.x)) * s_g, g1 = float4(as_type<char4>(wgv.y)) * s_g;
        const float4 u0 = float4(as_type<char4>(wuv.x)) * s_u, u1 = float4(as_type<char4>(wuv.y)) * s_u;
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.ldx + ki);
            const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
            ag[r] += dot(g0, x0) + dot(g1, x1);
            au[r] += dot(u0, x0) + dot(u1, x1);
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float vg = simd_sum(ag[r]), vu = simd_sum(au[r]);
        if (lane == 0u) { pg[sg][r] = vg; pu[sg][r] = vu; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < active) {
        const float g = float(bfloat(pg[0][lane] + pg[1][lane] + pg[2][lane] + pg[3][lane]));
        float u = float(bfloat(pu[0][lane] + pu[1][lane] + pu[2][lane] + pu[3][lane]));
        const float e = precise::exp(-abs(g));
        float silu = float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e)));
        if (a.limit > 0.0f) {
            silu = min(silu, a.limit);
            u = clamp(u, -a.limit, a.limit);
        }
        ACT[ulong(base + lane) * a.ldy + j] = bfloat(silu * u);
    }
}

#define LING_Q8_GU_SWIGLU_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint2* Wqg [[buffer(1)]], const device float* Sg [[buffer(2)]], \
    const device uint2* Wqu [[buffer(3)]], const device float* Su [[buffer(4)]], device bfloat* ACT [[buffer(5)]], \
    constant LingQuantArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float pg[4][ROWS], pu[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const uint kw = a.k >> 3, kg = a.k >> 6; \
    const device uint2* wg = Wqg + ulong(j) * kw, *wu = Wqu + ulong(j) * kw; \
    const device float* sg_p = Sg + ulong(j) * kg, *su_p = Su + ulong(j) * kg; \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q8_gu_swiglu_chunk<ROWS, true>(X, wg, sg_p, wu, su_p, ACT, a, j, sg, lane, tid, base, ROWS, pg, pu); \
        else ling_q8_gu_swiglu_chunk<ROWS, false>(X, wg, sg_p, wu, su_p, ACT, a, j, sg, lane, tid, base, active, pg, pu); \
    } \
}
LING_Q8_GU_SWIGLU_KERNEL(tf_ling_q8_gu_swiglu_r1, 1u)
LING_Q8_GU_SWIGLU_KERNEL(tf_ling_q8_gu_swiglu_r2, 2u)
LING_Q8_GU_SWIGLU_KERNEL(tf_ling_q8_gu_swiglu_r4, 4u)
LING_Q8_GU_SWIGLU_KERNEL(tf_ling_q8_gu_swiglu_r8, 8u)
LING_Q8_GU_SWIGLU_KERNEL(tf_ling_q8_gu_swiglu_r16, 16u)
