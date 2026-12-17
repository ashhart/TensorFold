// Fast Ling-3.1/3.2 Metal decode/verify kernels:
// - Fused residual add + RMSNorm (bit-exact with k3_add2 + k3_rms_norm)
// - Group-64 symmetric INT8 (Q8, 8.5 bpw) quantization, GEMV (r1..r16), K-split, and fused clamped SwiGLU
// - Group-32 affine INT4 (Q4, 5.0 bpw) quantization, GEMV (r1..r16), K-split, and fused clamped SwiGLU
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

// Fused x = bf16(x + delta); y = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))).
// Grid = (rows, 1, 1), TG = (256, 1, 1).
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

// ============================================================================
// Group-64 Symmetric INT8 (Q8: 8.5 bpw, char4 + float scale)
// ============================================================================

// Quantize row-major BF16 [N, K] into group-64 symmetric int8 + FP32 scale.
// Grid = (K/64, N, 1), TG = (32, 1, 1).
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

// Single-row Q8 GEMV: 4 SGs x 2 cols/SG = 8 cols/TG, 2x K-unrolled (512) + 256 tail.
// Supports any K % 256 == 0.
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

// ============================================================================
// Group-32 Affine INT4 (Q4: 5.0 bpw, uint=8 nibbles + half2(scale, min))
// ============================================================================

// Quantize row-major BF16 [N, K] into group-32 affine 4-bit + half2(scale, min).
// Grid = (K/32, N, 1), TG = (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ling_q4_quant(
    const device bfloat* W [[buffer(0)]],
    device uint* Wq [[buffer(1)]],
    device half2* S [[buffer(2)]],
    constant LingQuantSetupArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, row = tg.y, groups = a.k >> 5;
    if (g >= groups || row >= a.n) return;
    const float w = float(W[ulong(row) * a.k + ulong(g) * 32u + lane]);
    const float wmin = simd_min(w);
    const float wmax = simd_max(w);
    const half h_min_raw = half(wmin);
    const float h_min = float(h_min_raw);
    const float span = max(0.0f, wmax - h_min);
    const half h_sc_raw = half(span > 0.0f ? (span / 15.0f) : 0.0f);
    const float h_sc = float(h_sc_raw);
    const float inv = h_sc > 0.0f ? (1.0f / h_sc) : 0.0f;
    const uint q = uint(clamp(rint((w - h_min) * inv), 0.0f, 15.0f));
    const uint p2 = q | (simd_shuffle_down(q, 1u) << 4);
    const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 8);
    const uint p8 = p4 | (simd_shuffle_down(p4, 4u) << 16);
    if ((lane & 7u) == 0u) {
        Wq[ulong(row) * (a.k >> 3) + ulong(g) * 4u + (lane >> 3)] = p8;
    }
    if (lane == 0u) {
        S[ulong(row) * groups + g] = half2(h_sc_raw, h_min_raw);
    }
}

inline void ling_q4_dequant8(uint p, half2 sb, thread float4& w0, thread float4& w1) {
    const float sc = float(sb.x), mn = float(sb.y);
    w0 = fma(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)), sc, mn);
    w1 = fma(float4(float((p >> 16) & 15u), float((p >> 20) & 15u), float((p >> 24) & 15u), float(p >> 28)), sc, mn);
}

inline float ling_q4_dot8(uint p, float4 x0, float4 x1) {
    const float4 w0 = float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u));
    const float4 w1 = float4(float((p >> 16) & 15u), float((p >> 20) & 15u), float((p >> 24) & 15u), float(p >> 28));
    return dot(w0, x0) + dot(w1, x1);
}

inline float ling_sum8(float4 x0, float4 x1) {
    return ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
}

// Single-row Q4 GEMV: 4 SGs x 2 cols/SG = 8 cols/TG, 2x K-unrolled (512) + 256 tail.
// Supports any K % 256 == 0.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q4_gemv_r1(
    const device bfloat* X [[buffer(0)]],
    const device uint* Wq [[buffer(1)]],
    const device half2* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const uint kw = a.k >> 3, kg = a.k >> 5;
    const device uint* wq0 = Wq + ulong(j0) * kw;
    const device uint* wq1 = has1 ? (Wq + ulong(j1) * kw) : wq0;
    const device half2* sc0 = S + ulong(j0) * kg;
    const device half2* sc1 = has1 ? (S + ulong(j1) * kg) : sc0;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 5) + (lane >> 2);
        const uint4 xa = *(const device uint4*)(X + ki);
        const uint4 xb = *(const device uint4*)(X + ki + 256u);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
        float4 wa0, wa1, wb0, wb1;
        ling_q4_dequant8(wq0[wi], sc0[si], wa0, wa1);
        ling_q4_dequant8(wq0[wi + 32u], sc0[si + 8u], wb0, wb1);
        acc0 += dot(wa0, xa0) + dot(wa1, xa1);
        acc0 += dot(wb0, xb0) + dot(wb1, xb1);
        if (has1) {
            ling_q4_dequant8(wq1[wi], sc1[si], wa0, wa1);
            ling_q4_dequant8(wq1[wi + 32u], sc1[si + 8u], wb0, wb1);
            acc1 += dot(wa0, xa0) + dot(wa1, xa1);
            acc1 += dot(wb0, xb0) + dot(wb1, xb1);
        }
    }
    if (k0 < a.k) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 5) + (lane >> 2);
        const uint4 xa = *(const device uint4*)(X + ki);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        float4 wa0, wa1;
        ling_q4_dequant8(wq0[wi], sc0[si], wa0, wa1);
        acc0 += dot(wa0, xa0) + dot(wa1, xa1);
        if (has1) {
            ling_q4_dequant8(wq1[wi], sc1[si], wa0, wa1);
            acc1 += dot(wa0, xa0) + dot(wa1, xa1);
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[a.col_off + j0] = bfloat(s0);
        if (has1) Y[a.col_off + j1] = bfloat(s1);
    }
}

template <uint ROWS, bool FULL>
inline void ling_q4_gemv_chunk(
    const device bfloat* X, const device uint* wq, const device half2* sc,
    constant LingQuantArgs& a, device bfloat* Y, uint j, uint lane, uint base, uint active
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 5) + (lane >> 2);
        float4 wa0, wa1, wb0, wb1;
        ling_q4_dequant8(wq[wi], sc[si], wa0, wa1);
        ling_q4_dequant8(wq[wi + 32u], sc[si + 8u], wb0, wb1);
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
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 5) + (lane >> 2);
        float4 wa0, wa1;
        ling_q4_dequant8(wq[wi], sc[si], wa0, wa1);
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

#define LING_Q4_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant LingQuantArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    const uint j = tg * sgs + sg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint* wq = Wq + ulong(j) * (a.k >> 3); \
    const device half2* sc = S + ulong(j) * (a.k >> 5); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q4_gemv_chunk<ROWS, true>(X, wq, sc, a, Y, j, lane, base, ROWS); \
        else ling_q4_gemv_chunk<ROWS, false>(X, wq, sc, a, Y, j, lane, base, active); \
    } \
}
LING_Q4_GEMV_KERNEL(tf_ling_q4_gemv_r2, 2u)
LING_Q4_GEMV_KERNEL(tf_ling_q4_gemv_r4, 4u)
LING_Q4_GEMV_KERNEL(tf_ling_q4_gemv_r8, 8u)
LING_Q4_GEMV_KERNEL(tf_ling_q4_gemv_r16, 16u)

template <uint ROWS, bool FULL>
inline void ling_q4_ksplit_chunk(
    const device bfloat* X, const device uint* wq, const device half2* sc, LingQuantArgs a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[4][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid;
        float4 w0, w1;
        ling_q4_dequant8(wq[(k0 >> 3) + tid], sc[(k0 >> 5) + (tid >> 2)], w0, w1);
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

#define LING_Q4_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant LingQuantArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint* wq = Wq + ulong(j) * (a.k >> 3); \
    const device half2* sc = S + ulong(j) * (a.k >> 5); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q4_ksplit_chunk<ROWS, true>(X, wq, sc, a, Y, j, sg, lane, tid, base, ROWS, part); \
        else ling_q4_ksplit_chunk<ROWS, false>(X, wq, sc, a, Y, j, sg, lane, tid, base, active, part); \
    } \
}
LING_Q4_KSPLIT_KERNEL(tf_ling_q4_ksplit_r1, 1u)
LING_Q4_KSPLIT_KERNEL(tf_ling_q4_ksplit_r2, 2u)
LING_Q4_KSPLIT_KERNEL(tf_ling_q4_ksplit_r4, 4u)
LING_Q4_KSPLIT_KERNEL(tf_ling_q4_ksplit_r8, 8u)
LING_Q4_KSPLIT_KERNEL(tf_ling_q4_ksplit_r16, 16u)

template <uint ROWS, bool FULL>
inline void ling_q4_gu_swiglu_chunk(
    const device bfloat* X, const device uint* wg, const device half2* sg_p,
    const device uint* wu, const device half2* su_p, device bfloat* ACT, constant LingQuantArgs& a,
    uint j, uint sg, uint lane, uint tid, uint base, uint active,
    threadgroup float (&pg)[4][ROWS], threadgroup float (&pu)[4][ROWS]
) {
    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid, wi = (k0 >> 3) + tid, si = (k0 >> 5) + (tid >> 2);
        float4 g0, g1, u0, u1;
        ling_q4_dequant8(wg[wi], sg_p[si], g0, g1);
        ling_q4_dequant8(wu[wi], su_p[si], u0, u1);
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

#define LING_Q4_GU_SWIGLU_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wqg [[buffer(1)]], const device half2* Sg [[buffer(2)]], \
    const device uint* Wqu [[buffer(3)]], const device half2* Su [[buffer(4)]], device bfloat* ACT [[buffer(5)]], \
    constant LingQuantArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float pg[4][ROWS], pu[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const uint kw = a.k >> 3, kg = a.k >> 5; \
    const device uint* wg = Wqg + ulong(j) * kw, *wu = Wqu + ulong(j) * kw; \
    const device half2* sg_p = Sg + ulong(j) * kg, *su_p = Su + ulong(j) * kg; \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q4_gu_swiglu_chunk<ROWS, true>(X, wg, sg_p, wu, su_p, ACT, a, j, sg, lane, tid, base, ROWS, pg, pu); \
        else ling_q4_gu_swiglu_chunk<ROWS, false>(X, wg, sg_p, wu, su_p, ACT, a, j, sg, lane, tid, base, active, pg, pu); \
    } \
}
LING_Q4_GU_SWIGLU_KERNEL(tf_ling_q4_gu_swiglu_r1, 1u)
LING_Q4_GU_SWIGLU_KERNEL(tf_ling_q4_gu_swiglu_r2, 2u)
LING_Q4_GU_SWIGLU_KERNEL(tf_ling_q4_gu_swiglu_r4, 4u)
LING_Q4_GU_SWIGLU_KERNEL(tf_ling_q4_gu_swiglu_r8, 8u)
LING_Q4_GU_SWIGLU_KERNEL(tf_ling_q4_gu_swiglu_r16, 16u)

// ============================================================================
// Fast Row-Major BF16 Decode/Verify GEMV & K-Split (BF16 and F32 output)
// ============================================================================

inline float ling_bf16_dot8(uint4 wv, float4 x0, float4 x1) {
    return dot(float4(as_type<bfloat4>(wv.xy)), x0) + dot(float4(as_type<bfloat4>(wv.zw)), x1);
}

template <typename OutT>
inline void ling_bf16_gemv_r1_impl(
    const device bfloat* X, const device bfloat* W, device OutT* Y, constant LingQuantArgs& a,
    uint tg, uint sg, uint lane
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const device bfloat* w0 = W + ulong(j0) * a.k;
    const device bfloat* w1 = has1 ? (W + ulong(j1) * a.k) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane;
        const uint4 xa = *(const device uint4*)(X + ki);
        const uint4 xb = *(const device uint4*)(X + ki + 256u);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
        acc0 += ling_bf16_dot8(*(const device uint4*)(w0 + ki), xa0, xa1);
        acc0 += ling_bf16_dot8(*(const device uint4*)(w0 + ki + 256u), xb0, xb1);
        if (has1) {
            acc1 += ling_bf16_dot8(*(const device uint4*)(w1 + ki), xa0, xa1);
            acc1 += ling_bf16_dot8(*(const device uint4*)(w1 + ki + 256u), xb0, xb1);
        }
    }
    if (k0 < a.k) {
        const uint ki = k0 + 8u * lane;
        const uint4 xa = *(const device uint4*)(X + ki);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        acc0 += ling_bf16_dot8(*(const device uint4*)(w0 + ki), xa0, xa1);
        if (has1) acc1 += ling_bf16_dot8(*(const device uint4*)(w1 + ki), xa0, xa1);
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[a.col_off + j0] = OutT(s0);
        if (has1) Y[a.col_off + j1] = OutT(s1);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant LingQuantArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { ling_bf16_gemv_r1_impl<bfloat>(X, W, Y, a, tg, sg, lane); }

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_gemv_f32_r1(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device float* Y [[buffer(2)]],
    constant LingQuantArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) { ling_bf16_gemv_r1_impl<float>(X, W, Y, a, tg, sg, lane); }

template <typename OutT, uint ROWS, bool FULL>
inline void ling_bf16_gemv_chunk(
    const device bfloat* X, const device bfloat* w, constant LingQuantArgs& a, device OutT* Y,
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
    constant LingQuantArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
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
    const device bfloat* X, const device bfloat* w, LingQuantArgs a, device OutT* Y,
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
    constant LingQuantArgs& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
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

// ============================================================================
// Group-64 Affine INT4 (Q4_g64: 4.5 bpw, uint=8 nibbles + half2(scale, min))
// ============================================================================

// Quantize row-major BF16 [N, K] into group-64 affine 4-bit + half2(scale, min).
// Grid = (K/64, N, 1), TG = (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ling_q4g64_quant(
    const device bfloat* W [[buffer(0)]],
    device uint* Wq [[buffer(1)]],
    device half2* S [[buffer(2)]],
    constant LingQuantSetupArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, row = tg.y, groups = a.k >> 6;
    if (g >= groups || row >= a.n) return;
    const ulong base = ulong(row) * a.k + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const float wmin = simd_min(min(w0, w1));
    const float wmax = simd_max(max(w0, w1));
    const half h_min_raw = half(wmin);
    const float h_min = float(h_min_raw);
    const float span = max(0.0f, wmax - h_min);
    const half h_sc_raw = half(span > 0.0f ? (span / 15.0f) : 0.0f);
    const float h_sc = float(h_sc_raw);
    const float inv = h_sc > 0.0f ? (1.0f / h_sc) : 0.0f;
    const uint q0 = uint(clamp(rint((w0 - h_min) * inv), 0.0f, 15.0f));
    const uint q1 = uint(clamp(rint((w1 - h_min) * inv), 0.0f, 15.0f));
    const uint p2 = q0 | (q1 << 4);
    const uint p4 = p2 | (simd_shuffle_down(p2, 1u) << 8);
    const uint p8 = p4 | (simd_shuffle_down(p4, 2u) << 16);
    if ((lane & 3u) == 0u) {
        Wq[ulong(row) * (a.k >> 3) + ulong(g) * 8u + (lane >> 2)] = p8;
    }
    if (lane == 0u) {
        S[ulong(row) * groups + g] = half2(h_sc_raw, h_min_raw);
    }
}

// Tile-coalesced packed Q4_g64 quantization matching Metal 4 NAX BM=16, BN=16, K=32 ks4 fragment layout.
// Same exact byte size (N*K/2 + N*(K/64)*4) and 0-ULP bit-exact output vs tf_ling_q4g64_quant.
// Grid = (K/64, N/16, 1), TG = (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q4g64_quant_packed(
    const device bfloat* W [[buffer(0)]],
    device uint4* Wp [[buffer(1)]],
    device half2* Sp [[buffer(2)]],
    constant LingQuantSetupArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, n_tile = tg.y, groups = a.k >> 6;
    const uint n0 = n_tile * 16u;
    if (g >= groups || n0 >= a.n) return;
    threadgroup uint w_tmp[16][8];
    device half2* sp_dst = Sp + (ulong(n_tile) * groups + g) * 16u;
    for (uint rr = sg; rr < 16u; rr += 4u) {
        const uint row = n0 + rr;
        const ulong base = ulong(row) * a.k + ulong(g) * 64u + 2u * lane;
        const float w0 = float(W[base]), w1 = float(W[base + 1u]);
        const float wmin = simd_min(min(w0, w1));
        const float wmax = simd_max(max(w0, w1));
        const half h_min_raw = half(wmin);
        const float h_min = float(h_min_raw);
        const float span = max(0.0f, wmax - h_min);
        const half h_sc_raw = half(span > 0.0f ? (span / 15.0f) : 0.0f);
        const float h_sc = float(h_sc_raw);
        const float inv = h_sc > 0.0f ? (1.0f / h_sc) : 0.0f;
        const uint q0 = uint(clamp(rint((w0 - h_min) * inv), 0.0f, 15.0f));
        const uint q1 = uint(clamp(rint((w1 - h_min) * inv), 0.0f, 15.0f));
        const uint p2 = q0 | (q1 << 4);
        const uint p4 = p2 | (simd_shuffle_down(p2, 1u) << 8);
        const uint p8 = p4 | (simd_shuffle_down(p4, 2u) << 16);
        if ((lane & 3u) == 0u) w_tmp[rr][lane >> 2] = p8;
        if (lane == 0u) sp_dst[rr] = half2(h_sc_raw, h_min_raw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint hx = (lane & 8u) + ((lane & 1u) << 2);
        const uint hy = ((lane & 16u) >> 2) | ((lane >> 1) & 3u);
        const uint w_off = hx >> 3;
        const uint sub_w = (lane & 1u) << 2; // 0 for even lane (sub0), 4 for odd lane (sub1)
        Wp[(ulong(n_tile) * groups + g) * 32u + lane] = uint4(
            w_tmp[hy][sub_w + w_off],
            w_tmp[hy][sub_w + w_off + 2u],
            w_tmp[hy + 8u][sub_w + w_off],
            w_tmp[hy + 8u][sub_w + w_off + 2u]
        );
    }
}

// Single-row Q4_g64 GEMV: 4 SGs x 1 col/SG = 4 cols/TG (matches r2..r16 layout, 2x TGs, 0-ULP parity).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q4g64_gemv_r1(
    const device bfloat* X [[buffer(0)]],
    const device uint* Wq [[buffer(1)]],
    const device half2* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j = tg * 4u + sg;
    if (a.rows == 0u || j >= a.n) return;
    const device uint* wq = Wq + ulong(j) * (a.k >> 3);
    const device half2* sc = S + ulong(j) * (a.k >> 6);
    float acc = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        const uint4 xa = *(const device uint4*)(X + ki);
        const uint4 xb = *(const device uint4*)(X + ki + 256u);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
        float4 wa0, wa1, wb0, wb1;
        ling_q4_dequant8(wq[wi], sc[si], wa0, wa1);
        ling_q4_dequant8(wq[wi + 32u], sc[si + 4u], wb0, wb1);
        acc += dot(wa0, xa0) + dot(wa1, xa1);
        acc += dot(wb0, xb0) + dot(wb1, xb1);
    }
    if (k0 < a.k) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        const uint4 xa = *(const device uint4*)(X + ki);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        float4 wa0, wa1;
        ling_q4_dequant8(wq[wi], sc[si], wa0, wa1);
        acc += dot(wa0, xa0) + dot(wa1, xa1);
    }
    const float s0 = simd_sum(acc);
    if (lane == 0u) Y[a.col_off + j] = bfloat(s0);
}

template <uint ROWS, bool FULL>
inline void ling_q4g64_gemv_chunk(
    const device bfloat* X, const device uint* wq, const device half2* sc,
    constant LingQuantArgs& a, device bfloat* Y, uint j, uint lane, uint base, uint active
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        float4 wa0, wa1, wb0, wb1;
        ling_q4_dequant8(wq[wi], sc[si], wa0, wa1);
        ling_q4_dequant8(wq[wi + 32u], sc[si + 4u], wb0, wb1);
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
        float4 wa0, wa1;
        ling_q4_dequant8(wq[wi], sc[si], wa0, wa1);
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

#define LING_Q4G64_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant LingQuantArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    const uint j = tg * sgs + sg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint* wq = Wq + ulong(j) * (a.k >> 3); \
    const device half2* sc = S + ulong(j) * (a.k >> 6); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q4g64_gemv_chunk<ROWS, true>(X, wq, sc, a, Y, j, lane, base, ROWS); \
        else ling_q4g64_gemv_chunk<ROWS, false>(X, wq, sc, a, Y, j, lane, base, active); \
    } \
}
LING_Q4G64_GEMV_KERNEL(tf_ling_q4g64_gemv_r2, 2u)
LING_Q4G64_GEMV_KERNEL(tf_ling_q4g64_gemv_r4, 4u)
LING_Q4G64_GEMV_KERNEL(tf_ling_q4g64_gemv_r8, 8u)
LING_Q4G64_GEMV_KERNEL(tf_ling_q4g64_gemv_r16, 16u)

template <uint ROWS, bool FULL>
inline void ling_q4g64_ksplit_chunk(
    const device bfloat* X, const device uint* wq, const device half2* sc, LingQuantArgs a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[4][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid;
        float4 w0, w1;
        ling_q4_dequant8(wq[(k0 >> 3) + tid], sc[(k0 >> 6) + (tid >> 3)], w0, w1);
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

#define LING_Q4G64_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant LingQuantArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint* wq = Wq + ulong(j) * (a.k >> 3); \
    const device half2* sc = S + ulong(j) * (a.k >> 6); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q4g64_ksplit_chunk<ROWS, true>(X, wq, sc, a, Y, j, sg, lane, tid, base, ROWS, part); \
        else ling_q4g64_ksplit_chunk<ROWS, false>(X, wq, sc, a, Y, j, sg, lane, tid, base, active, part); \
    } \
}
LING_Q4G64_KSPLIT_KERNEL(tf_ling_q4g64_ksplit_r1, 1u)
LING_Q4G64_KSPLIT_KERNEL(tf_ling_q4g64_ksplit_r2, 2u)
LING_Q4G64_KSPLIT_KERNEL(tf_ling_q4g64_ksplit_r4, 4u)
LING_Q4G64_KSPLIT_KERNEL(tf_ling_q4g64_ksplit_r8, 8u)
LING_Q4G64_KSPLIT_KERNEL(tf_ling_q4g64_ksplit_r16, 16u)

template <uint ROWS, bool FULL>
inline void ling_q4g64_gu_swiglu_chunk(
    const device bfloat* X, const device uint* wg, const device half2* sg_p,
    const device uint* wu, const device half2* su_p, device bfloat* ACT, constant LingQuantArgs& a,
    uint j, uint sg, uint lane, uint tid, uint base, uint active,
    threadgroup float (&pg)[4][ROWS], threadgroup float (&pu)[4][ROWS]
) {
    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid, wi = (k0 >> 3) + tid, si = (k0 >> 6) + (tid >> 3);
        float4 g0, g1, u0, u1;
        ling_q4_dequant8(wg[wi], sg_p[si], g0, g1);
        ling_q4_dequant8(wu[wi], su_p[si], u0, u1);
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

#define LING_Q4G64_GU_SWIGLU_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wqg [[buffer(1)]], const device half2* Sg [[buffer(2)]], \
    const device uint* Wqu [[buffer(3)]], const device half2* Su [[buffer(4)]], device bfloat* ACT [[buffer(5)]], \
    constant LingQuantArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float pg[4][ROWS], pu[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const uint kw = a.k >> 3, kg = a.k >> 6; \
    const device uint* wg = Wqg + ulong(j) * kw, *wu = Wqu + ulong(j) * kw; \
    const device half2* sg_p = Sg + ulong(j) * kg, *su_p = Su + ulong(j) * kg; \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) ling_q4g64_gu_swiglu_chunk<ROWS, true>(X, wg, sg_p, wu, su_p, ACT, a, j, sg, lane, tid, base, ROWS, pg, pu); \
        else ling_q4g64_gu_swiglu_chunk<ROWS, false>(X, wg, sg_p, wu, su_p, ACT, a, j, sg, lane, tid, base, active, pg, pu); \
    } \
}
LING_Q4G64_GU_SWIGLU_KERNEL(tf_ling_q4g64_gu_swiglu_r1, 1u)
LING_Q4G64_GU_SWIGLU_KERNEL(tf_ling_q4g64_gu_swiglu_r2, 2u)
LING_Q4G64_GU_SWIGLU_KERNEL(tf_ling_q4g64_gu_swiglu_r4, 4u)
LING_Q4G64_GU_SWIGLU_KERNEL(tf_ling_q4g64_gu_swiglu_r8, 8u)
LING_Q4G64_GU_SWIGLU_KERNEL(tf_ling_q4g64_gu_swiglu_r16, 16u)
