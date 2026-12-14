// On-the-fly group-64 symmetric int8 (Q8) quantization and bit-exact r1..r16 Metal decode/verify projections for Qwen4.
#include <metal_stdlib>
using namespace metal;

struct Qwen4Q8QuantArgs { uint n, k; };
struct Qwen4Q8Args { uint rows, n, k, ldy, col_off, act_mode, streams, pad0; };
struct Qwen4Q8HcDownArgs { uint rows, n_down, n_inj, k, ldy_down, ldy_inj, streams, pad0; };
struct Qwen4Q8HcUpArgs { uint rows, hidden, k, streams; };

inline bfloat q4_q8_post(float x, uint act_mode, uint streams) {
    if (act_mode == 0u) return bfloat(x);
    const float divided = float(bfloat(float(bfloat(x)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (act_mode == 2u) {
        const float sig = float(bfloat((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
        return bfloat(2.0f * sig);
    }
    return bfloat((divided < 0.0f ? divided * e : divided) / (1.0f + e));
}

// Quantize BF16 [N, K] into group-64 symmetric int8 + FP32 scale; grid=(K/64, N, 1), tg=(32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_q8_quant(
    const device bfloat* W [[buffer(0)]], device char4* Wq [[buffer(1)]], device float* S [[buffer(2)]],
    constant Qwen4Q8QuantArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, row = tg.y, groups = a.k >> 6;
    if (g >= groups || row >= a.n) return;
    const ulong base = ulong(row) * a.k + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const bool has_nan = simd_any(isnan(w0) || isnan(w1));
    const bool has_inf = simd_any(isinf(w0) || isinf(w1));
    const float am = simd_max(max(fabs(w0), fabs(w1)));
    const float sc = has_nan ? NAN : (has_inf ? INFINITY : (am > 0.0f ? (am / 127.0f) : 0.0f));
    const float inv = (!has_nan && !has_inf && am > 0.0f) ? (127.0f / am) : 0.0f;
    const int q0 = has_nan ? 1 : (has_inf ? (isinf(w0) ? (w0 > 0.0f ? 127 : -127) : 0) : int(clamp(rint(w0 * inv), -127.0f, 127.0f)));
    const int q1 = has_nan ? 1 : (has_inf ? (isinf(w1) ? (w1 > 0.0f ? 127 : -127) : 0) : int(clamp(rint(w1 * inv), -127.0f, 127.0f)));
    const int q2 = simd_shuffle_down(q0, 1u);
    const int q3 = simd_shuffle_down(q1, 1u);
    if ((lane & 1u) == 0u) {
        Wq[ulong(row) * (a.k >> 2) + ulong(g) * 16u + (lane >> 1)] = char4(char(q0), char(q1), char(q2), char(q3));
    }
    if (lane == 0u) S[ulong(row) * groups + g] = sc;
}

inline float q4_q8_dot8_fast(float4 w0, float4 w1, float s, bool inf_zero, uint4 xv) {
    const float d = dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
    return (inf_zero && d == 0.0f) ? 0.0f : (d * s);
}

inline float q4_q8_scaled_dot8(float4 w0, float4 w1, float s, uint4 xv) {
    const float d = dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
    return (isinf(s) && d == 0.0f && !any(w0 != 0.0f) && !any(w1 != 0.0f)) ? 0.0f : (d * s);
}

// Single-row Q8 GEMV: 4 SGs x 2 cols/SG = 8 cols/TG, 8 weights/lane (uint2 + 1 scale per 8 lanes), 2x K-unrolled.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q8_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device uint2* Wq [[buffer(1)]], const device float* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], constant Qwen4Q8Args& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const uint kw = a.k >> 3, kg = a.k >> 6;
    const device uint2* wq0 = Wq + ulong(j0) * kw, *wq1 = has1 ? (Wq + ulong(j1) * kw) : wq0;
    const device float* sc0 = S + ulong(j0) * kg, *sc1 = has1 ? (S + ulong(j1) * kg) : sc0;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        const uint4 xa = *(const device uint4*)(X + ki);
        const uint4 xb = *(const device uint4*)(X + ki + 256u);
        const uint2 w0a = wq0[wi], w0b = wq0[wi + 32u];
        const float s0a = sc0[si], s0b = sc0[si + 4u];
        acc0 += q4_q8_scaled_dot8(float4(as_type<char4>(w0a.x)), float4(as_type<char4>(w0a.y)), s0a, xa);
        acc0 += q4_q8_scaled_dot8(float4(as_type<char4>(w0b.x)), float4(as_type<char4>(w0b.y)), s0b, xb);
        if (has1) {
            const uint2 w1a = wq1[wi], w1b = wq1[wi + 32u];
            const float s1a = sc1[si], s1b = sc1[si + 4u];
            acc1 += q4_q8_scaled_dot8(float4(as_type<char4>(w1a.x)), float4(as_type<char4>(w1a.y)), s1a, xa);
            acc1 += q4_q8_scaled_dot8(float4(as_type<char4>(w1b.x)), float4(as_type<char4>(w1b.y)), s1b, xb);
        }
    }
    for (; k0 < a.k; k0 += 256u) {
        const uint ki = k0 + 8u * lane;
        if (ki < a.k) {
            const uint wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
            const uint4 xa = *(const device uint4*)(X + ki);
            const uint2 w0a = wq0[wi];
            acc0 += q4_q8_scaled_dot8(float4(as_type<char4>(w0a.x)), float4(as_type<char4>(w0a.y)), sc0[si], xa);
            if (has1) {
                const uint2 w1a = wq1[wi];
                acc1 += q4_q8_scaled_dot8(float4(as_type<char4>(w1a.x)), float4(as_type<char4>(w1a.y)), sc1[si], xa);
            }
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[a.col_off + j0] = q4_q8_post(s0, a.act_mode, a.streams);
        if (has1) Y[a.col_off + j1] = q4_q8_post(s1, a.act_mode, a.streams);
    }
}

template <uint ROWS, bool FULL>
inline void q4_q8_gemv_chunk(
    const device bfloat* X, const device uint2* wq, const device float* sc,
    constant Qwen4Q8Args& a, device bfloat* Y, uint j, uint lane, uint base, uint active
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = (k0 >> 6) + (lane >> 3);
        const uint2 wa = wq[wi], wb = wq[wi + 32u];
        const float sa = sc[si], sb = sc[si + 4u];
        const bool iz_a = isinf(sa) && (wa.x == 0u) && (wa.y == 0u);
        const bool iz_b = isinf(sb) && (wb.x == 0u) && (wb.y == 0u);
        const float4 wa0 = float4(as_type<char4>(wa.x)), wa1 = float4(as_type<char4>(wa.y));
        const float4 wb0 = float4(as_type<char4>(wb.x)), wb1 = float4(as_type<char4>(wb.y));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki);
            acc[r] += q4_q8_dot8_fast(wa0, wa1, sa, iz_a, xv);
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki + 256u);
            acc[r] += q4_q8_dot8_fast(wb0, wb1, sb, iz_b, xv);
        }
    }
    for (; k0 < a.k; k0 += 256u) {
        const uint ki = k0 + 8u * lane;
        if (ki < a.k) {
            const uint2 wa = wq[(k0 >> 3) + lane];
            const float sa = sc[(k0 >> 6) + (lane >> 3)];
            const bool iz_a = isinf(sa) && (wa.x == 0u) && (wa.y == 0u);
            const float4 wa0 = float4(as_type<char4>(wa.x)), wa1 = float4(as_type<char4>(wa.y));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki);
                acc[r] += q4_q8_dot8_fast(wa0, wa1, sa, iz_a, xv);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && (FULL || r < active)) Y[ulong(base + r) * a.ldy + a.col_off + j] = q4_q8_post(v, a.act_mode, a.streams);
    }
}

#define Q4_Q8_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint2* Wq [[buffer(1)]], const device float* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant Qwen4Q8Args& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    const uint j = tg * sgs + sg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint2* wq = Wq + ulong(j) * (a.k >> 3); \
    const device float* sc = S + ulong(j) * (a.k >> 6); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) q4_q8_gemv_chunk<ROWS, true>(X, wq, sc, a, Y, j, lane, base, ROWS); \
        else q4_q8_gemv_chunk<ROWS, false>(X, wq, sc, a, Y, j, lane, base, active); \
    } \
}
Q4_Q8_GEMV_KERNEL(qwen4_q8_gemv_r2, 2u)
Q4_Q8_GEMV_KERNEL(qwen4_q8_gemv_r3, 3u)
Q4_Q8_GEMV_KERNEL(qwen4_q8_gemv_r4, 4u)
Q4_Q8_GEMV_KERNEL(qwen4_q8_gemv_r5, 5u)
Q4_Q8_GEMV_KERNEL(qwen4_q8_gemv_r6, 6u)
Q4_Q8_GEMV_KERNEL(qwen4_q8_gemv_r7, 7u)
Q4_Q8_GEMV_KERNEL(qwen4_q8_gemv_r8, 8u)
Q4_Q8_GEMV_KERNEL(qwen4_q8_gemv_r16, 16u)

// K-split Q8 GEMV (n <= 640, k >= 1024, k % 1024 == 0): 1 col/TG, 4 SGs split K, 8 weights/thread.
template <uint ROWS, bool FULL>
inline void q4_q8_ksplit_chunk(
    const device bfloat* X, const device uint2* wq, const device float* sc, Qwen4Q8Args a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[4][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid;
        if (ki < a.k) {
            const uint2 wv = wq[(k0 >> 3) + tid];
            const float s = sc[(k0 >> 6) + (tid >> 3)];
            const bool iz = isinf(s) && (wv.x == 0u) && (wv.y == 0u);
            const float4 w0 = float4(as_type<char4>(wv.x)), w1 = float4(as_type<char4>(wv.y));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki);
                acc[r] += q4_q8_dot8_fast(w0, w1, s, iz, xv);
            }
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
        Y[ulong(base + lane) * a.ldy + a.col_off + j] = q4_q8_post(total, a.act_mode, a.streams);
    }
}

#define Q4_Q8_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint2* Wq [[buffer(1)]], const device float* S [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant Qwen4Q8Args& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint2* wq = Wq + ulong(j) * (a.k >> 3); \
    const device float* sc = S + ulong(j) * (a.k >> 6); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) q4_q8_ksplit_chunk<ROWS, true>(X, wq, sc, a, Y, j, sg, lane, tid, base, ROWS, part); \
        else q4_q8_ksplit_chunk<ROWS, false>(X, wq, sc, a, Y, j, sg, lane, tid, base, active, part); \
    } \
}
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r1, 1u)
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r2, 2u)
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r3, 3u)
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r4, 4u)
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r5, 5u)
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r6, 6u)
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r7, 7u)
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r8, 8u)
Q4_Q8_KSPLIT_KERNEL(qwen4_q8_ksplit_r16, 16u)

// Fused HC down + inject Q8 k-split GEMV (rows <= 16).
#define Q4_Q8_HC_DOWN_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint2* Wq_d [[buffer(1)]], const device float* S_d [[buffer(2)]], \
    const device uint2* Wq_i [[buffer(3)]], const device float* S_i [[buffer(4)]], \
    device bfloat* Y_d [[buffer(5)]], device bfloat* Y_i [[buffer(6)]], constant Qwen4Q8HcDownArgs& a [[buffer(7)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    const bool is_inj = tg >= a.n_down; \
    const uint j = is_inj ? (tg - a.n_down) : tg, n = is_inj ? a.n_inj : a.n_down; \
    if (a.rows == 0u || j >= n) return; \
    const Qwen4Q8Args b = { a.rows, n, a.k, is_inj ? a.ldy_inj : a.ldy_down, 0u, is_inj ? 2u : 1u, a.streams, 0u }; \
    const device uint2* wq = (is_inj ? Wq_i : Wq_d) + ulong(j) * (a.k >> 3); \
    const device float* sc = (is_inj ? S_i : S_d) + ulong(j) * (a.k >> 6); \
    device bfloat* Y = is_inj ? Y_i : Y_d; \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) q4_q8_ksplit_chunk<ROWS, true>(X, wq, sc, b, Y, j, sg, lane, tid, base, ROWS, part); \
        else q4_q8_ksplit_chunk<ROWS, false>(X, wq, sc, b, Y, j, sg, lane, tid, base, active, part); \
    } \
}
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r1, 1u)
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r2, 2u)
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r3, 3u)
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r4, 4u)
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r5, 5u)
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r6, 6u)
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r7, 7u)
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r8, 8u)
Q4_Q8_HC_DOWN_KERNEL(qwen4_q8_hc_down_r16, 16u)

// Fused Q8 K-split shared gate + up + SwiGLU (rows <= 16, 8 weights/thread).
template <uint ROWS, bool FULL>
inline void q4_q8_gu_swiglu_chunk(
    const device bfloat* X, const device uint2* wg, const device float* sg_p,
    const device uint2* wu, const device float* su_p, device bfloat* ACT, constant Qwen4Q8Args& a,
    uint j, uint sg, uint lane, uint tid, uint base, uint active,
    threadgroup float (&pg)[4][ROWS], threadgroup float (&pu)[4][ROWS]
) {
    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid;
        if (ki < a.k) {
            const uint wi = (k0 >> 3) + tid, si = (k0 >> 6) + (tid >> 3);
            const uint2 wgv = wg[wi], wuv = wu[wi];
            const float s_g = sg_p[si], s_u = su_p[si];
            const bool iz_g = isinf(s_g) && (wgv.x == 0u) && (wgv.y == 0u);
            const bool iz_u = isinf(s_u) && (wuv.x == 0u) && (wuv.y == 0u);
            const float4 g0 = float4(as_type<char4>(wgv.x)), g1 = float4(as_type<char4>(wgv.y));
            const float4 u0 = float4(as_type<char4>(wuv.x)), u1 = float4(as_type<char4>(wuv.y));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki);
                ag[r] += q4_q8_dot8_fast(g0, g1, s_g, iz_g, xv);
                au[r] += q4_q8_dot8_fast(u0, u1, s_u, iz_u, xv);
            }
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
        const float u = float(bfloat(pu[0][lane] + pu[1][lane] + pu[2][lane] + pu[3][lane]));
        const float e = metal::exp(-metal::abs(g));
        ACT[ulong(base + lane) * a.ldy + j] = bfloat(float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e))) * u);
    }
}

#define Q4_Q8_GU_SWIGLU_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint2* Wqg [[buffer(1)]], const device float* Sg [[buffer(2)]], \
    const device uint2* Wqu [[buffer(3)]], const device float* Su [[buffer(4)]], device bfloat* ACT [[buffer(5)]], \
    constant Qwen4Q8Args& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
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
        if (active == ROWS) q4_q8_gu_swiglu_chunk<ROWS, true>(X, wg, sg_p, wu, su_p, ACT, a, j, sg, lane, tid, base, ROWS, pg, pu); \
        else q4_q8_gu_swiglu_chunk<ROWS, false>(X, wg, sg_p, wu, su_p, ACT, a, j, sg, lane, tid, base, active, pg, pu); \
    } \
}
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r1, 1u)
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r2, 2u)
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r3, 3u)
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r4, 4u)
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r5, 5u)
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r6, 6u)
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r7, 7u)
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r8, 8u)
Q4_Q8_GU_SWIGLU_KERNEL(qwen4_q8_gu_swiglu_r16, 16u)

// Fused Q8 HC up-mix (k in [256, 512], k % 64 == 0, streams=4, rows <= 16): register-cached weights across rows.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q8_hc_up_r1(
    const device bfloat* LOW [[buffer(0)]], const device uint2* Wq [[buffer(1)]], const device float* S [[buffer(2)]],
    const device bfloat* NORMED [[buffer(3)]], device bfloat* MIXED [[buffer(4)]], constant Qwen4Q8HcUpArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint d0 = tg * 8u + sg * 2u, d1 = d0 + 1u;
    if (a.rows == 0u || d0 >= a.hidden) return;
    const bool has1 = d1 < a.hidden;
    const ulong kw = a.k >> 3, kg = a.k >> 6;
    const uint4 xv = *(const device uint4*)(LOW + 8u * lane);
    const bool has_hi = (256u + 8u * lane) < a.k;
    const uint4 xv_hi = has_hi ? *(const device uint4*)(LOW + 256u + 8u * lane) : uint4(0u);
    const uint sg_idx = lane >> 3;
    float a0[4], a1[4];
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const ulong r0 = ulong(s * a.hidden + d0), r1 = ulong(s * a.hidden + d1);
        const uint2 w0 = Wq[r0 * kw + lane];
        const float sc0 = S[r0 * kg + sg_idx];
        a0[s] = q4_q8_scaled_dot8(float4(as_type<char4>(w0.x)), float4(as_type<char4>(w0.y)), sc0, xv);
        if (has_hi) {
            const uint2 w0h = Wq[r0 * kw + 32ul + lane];
            a0[s] += q4_q8_scaled_dot8(float4(as_type<char4>(w0h.x)), float4(as_type<char4>(w0h.y)), S[r0 * kg + 4ul + sg_idx], xv_hi);
        }
        if (has1) {
            const uint2 w1 = Wq[r1 * kw + lane];
            const float sc1 = S[r1 * kg + sg_idx];
            a1[s] = q4_q8_scaled_dot8(float4(as_type<char4>(w1.x)), float4(as_type<char4>(w1.y)), sc1, xv);
            if (has_hi) {
                const uint2 w1h = Wq[r1 * kw + 32ul + lane];
                a1[s] += q4_q8_scaled_dot8(float4(as_type<char4>(w1h.x)), float4(as_type<char4>(w1h.y)), S[r1 * kg + 4ul + sg_idx], xv_hi);
            }
        } else a1[s] = 0.0f;
    }
    float t0 = 0.0f, t1 = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const float u0 = simd_sum(a0[s]), u1 = simd_sum(a1[s]);
        if (lane == 0u) {
            t0 += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u0)))))) * float(NORMED[ulong(s) * a.hidden + d0])));
            if (has1) t1 += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(u1)))))) * float(NORMED[ulong(s) * a.hidden + d1])));
        }
    }
    if (lane == 0u) { MIXED[d0] = bfloat(t0 * 0.25f); if (has1) MIXED[d1] = bfloat(t1 * 0.25f); }
}

template <uint ROWS>
inline void q4_q8_hc_up_multi(
    const device bfloat* LOW, const device uint2* Wq, const device float* S, const device bfloat* NORMED,
    device bfloat* MIXED, constant Qwen4Q8HcUpArgs& a, uint tg, uint sgs, uint sg, uint lane
) {
    const uint d = tg * sgs + sg;
    if (a.rows == 0u || d >= a.hidden) return;
    const ulong wide = 4ul * a.hidden, kw = a.k >> 3, kg = a.k >> 6;
    const uint sg_idx = lane >> 3;
    const bool has_hi = (256u + 8u * lane) < a.k;
    float4 wa[4], wb[4], wa_hi[4], wb_hi[4];
    float sc_v[4], sc_hi[4];
    bool iz_v[4], iz_hi[4];
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const ulong r0 = ulong(s * a.hidden + d);
        const uint2 wv = Wq[r0 * kw + lane];
        sc_v[s] = S[r0 * kg + sg_idx];
        iz_v[s] = isinf(sc_v[s]) && (wv.x == 0u) && (wv.y == 0u);
        wa[s] = float4(as_type<char4>(wv.x));
        wb[s] = float4(as_type<char4>(wv.y));
        if (has_hi) {
            const uint2 wh = Wq[r0 * kw + 32ul + lane];
            sc_hi[s] = S[r0 * kg + 4ul + sg_idx];
            iz_hi[s] = isinf(sc_hi[s]) && (wh.x == 0u) && (wh.y == 0u);
            wa_hi[s] = float4(as_type<char4>(wh.x));
            wb_hi[s] = float4(as_type<char4>(wh.y));
        } else {
            sc_hi[s] = 0.0f;
            iz_hi[s] = false;
            wa_hi[s] = float4(0.0f);
            wb_hi[s] = float4(0.0f);
        }
    }
    for (uint base = 0u; base < a.rows; base += ROWS) {
        const uint active = min(ROWS, a.rows - base);
        float4 my_u = float4(0.0f);
        for (uint r = 0u; r < active; ++r) {
            const ulong row_base = ulong(base + r) * a.k;
            const uint4 xv = *(const device uint4*)(LOW + row_base + 8u * lane);
            const uint4 xh = has_hi ? *(const device uint4*)(LOW + row_base + 256u + 8u * lane) : uint4(0u);
            float4 u4;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                float acc = q4_q8_dot8_fast(wa[s], wb[s], sc_v[s], iz_v[s], xv);
                if (has_hi) acc += q4_q8_dot8_fast(wa_hi[s], wb_hi[s], sc_hi[s], iz_hi[s], xh);
                u4[s] = simd_sum(acc);
            }
            if (lane == r) my_u = u4;
        }
        if (lane < active) {
            float tot = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) tot += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(my_u[s])))))) * float(NORMED[ulong(base + lane) * wide + ulong(s) * a.hidden + d])));
            MIXED[ulong(base + lane) * a.hidden + d] = bfloat(tot * 0.25f);
        }
    }
}

#define Q4_Q8_HC_UP_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* LOW [[buffer(0)]], const device uint2* Wq [[buffer(1)]], const device float* S [[buffer(2)]], \
    const device bfloat* NORMED [[buffer(3)]], device bfloat* MIXED [[buffer(4)]], constant Qwen4Q8HcUpArgs& a [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    q4_q8_hc_up_multi<ROWS>(LOW, Wq, S, NORMED, MIXED, a, tg, sgs, sg, lane); \
}
Q4_Q8_HC_UP_KERNEL(qwen4_q8_hc_up_r4, 4u)
Q4_Q8_HC_UP_KERNEL(qwen4_q8_hc_up_r8, 8u)
Q4_Q8_HC_UP_KERNEL(qwen4_q8_hc_up_r16, 16u)
