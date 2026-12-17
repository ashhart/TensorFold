// On-the-fly group-64/32 affine int4 (Q4_1, half2 scale+bias) quantization and r1..r16 Metal decode/verify projections for Qwen4.
#include <metal_stdlib>
using namespace metal;

struct Qwen4Q4QuantArgs { uint n, k, gshift, pad0; };
struct Qwen4Q4Args { uint rows, n, k, ldy, col_off, act_mode, streams, gshift; };
struct Qwen4Q4HcDownArgs { uint rows, n_down, n_inj, k, ldy_down, ldy_inj, streams, gshift; };
struct Qwen4Q4HcUpArgs { uint rows, hidden, k, streams, gshift, pad0; };

inline bfloat q4_q4_post(float x, uint act_mode, uint streams) {
    if (act_mode == 0u) return bfloat(x);
    const float divided = float(bfloat(float(bfloat(x)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (act_mode == 2u) {
        const float sig = float(bfloat((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
        return bfloat(2.0f * sig);
    }
    return bfloat((divided < 0.0f ? divided * e : divided) / (1.0f + e));
}

// Quantize BF16 [N, K] into group-64 affine u4 + half2(scale, min); grid=(K/64, N, 1), tg=(32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_q4_quant_g64(
    const device bfloat* W [[buffer(0)]], device uint* Wq [[buffer(1)]], device half2* SB [[buffer(2)]],
    constant Qwen4Q4QuantArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, row = tg.y, groups = a.k >> 6;
    if (g >= groups || row >= a.n) return;
    const ulong base = ulong(row) * a.k + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const float mn = simd_min(min(w0, w1));
    const float mx = simd_max(max(w0, w1));
    const half h_sc = (isfinite(mn) && isfinite(mx) && mx > mn) ? half((mx - mn) / 15.0f) : half(0.0h);
    const half h_bi = isfinite(mn) ? half(mn) : half(0.0h);
    const float sc = float(h_sc), bi = float(h_bi);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint q0 = (sc > 0.0f) ? uint(clamp(rint((w0 - bi) * inv), 0.0f, 15.0f)) : 0u;
    const uint q1 = (sc > 0.0f) ? uint(clamp(rint((w1 - bi) * inv), 0.0f, 15.0f)) : 0u;
    const uint p0 = q0 | (q1 << 4);
    const uint p1 = simd_shuffle_down(p0, 1u);
    const uint p2 = simd_shuffle_down(p0, 2u);
    const uint p3 = simd_shuffle_down(p0, 3u);
    if ((lane & 3u) == 0u) {
        Wq[ulong(row) * (a.k >> 3) + ulong(g) * 8u + (lane >> 2)] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    }
    if (lane == 0u) SB[ulong(row) * groups + g] = half2(h_sc, h_bi);
}

// Quantize BF16 [N, K] into group-32 affine u4 + half2(scale, min); grid=(K/32, N, 1), tg=(32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_q4_quant_g32(
    const device bfloat* W [[buffer(0)]], device uint* Wq [[buffer(1)]], device half2* SB [[buffer(2)]],
    constant Qwen4Q4QuantArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, row = tg.y, groups = a.k >> 5;
    if (g >= groups || row >= a.n) return;
    const float w = float(W[ulong(row) * a.k + ulong(g) * 32u + lane]);
    const float mn = simd_min(w);
    const float mx = simd_max(w);
    const half h_sc = (isfinite(mn) && isfinite(mx) && mx > mn) ? half((mx - mn) / 15.0f) : half(0.0h);
    const half h_bi = isfinite(mn) ? half(mn) : half(0.0h);
    const float sc = float(h_sc), bi = float(h_bi);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const uint q = (sc > 0.0f) ? uint(clamp(rint((w - bi) * inv), 0.0f, 15.0f)) : 0u;
    const uint p2 = q | (simd_shuffle_down(q, 1u) << 4);
    const uint p4 = p2 | (simd_shuffle_down(p2, 2u) << 8);
    const uint p8 = p4 | (simd_shuffle_down(p4, 4u) << 16);
    if ((lane & 7u) == 0u) {
        Wq[ulong(row) * (a.k >> 3) + ulong(g) * 4u + (lane >> 3)] = p8;
    }
    if (lane == 0u) SB[ulong(row) * groups + g] = half2(h_sc, h_bi);
}

inline void q4_load_x8_eo(const device bfloat* xp, thread float4& xe, thread float4& xo, thread float& sx) {
    const uint4 xv = *(const device uint4*)xp;
    const float4 x0 = float4(as_type<bfloat4>(xv.xy));
    const float4 x1 = float4(as_type<bfloat4>(xv.zw));
    xe = float4(x0.x, x0.z, x1.x, x1.z);
    xo = float4(x0.y, x0.w, x1.y, x1.w);
    const float4 sm = x0 + x1;
    sx = (sm.x + sm.y) + (sm.z + sm.w);
}

inline float q4_u4_dot8_raw(uint w, float4 xe, float4 xo) {
    const float4 lo = float4(as_type<uchar4>(w & 0x0F0F0F0Fu));
    const float4 hi = float4(as_type<uchar4>((w >> 4) & 0x0F0F0F0Fu));
    return dot(lo, xe) + dot(hi, xo);
}

// Single-row Q4 GEMV: 4 SGs x 2 cols/SG = 8 cols/TG, 16 weights/lane (uint2, single group for g64/g32), 256-weight tail.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q4_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* SB [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], constant Qwen4Q4Args& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const uint kw = a.k >> 3, kg = a.k >> a.gshift;
    const device uint* wq0 = Wq + ulong(j0) * kw;
    const device uint* wq1 = has1 ? (Wq + ulong(j1) * kw) : wq0;
    const device half2* sb0 = SB + ulong(j0) * kg;
    const device half2* sb1 = has1 ? (SB + ulong(j1) * kg) : sb0;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint k0 = 0u;
    const uint gsh = a.gshift;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 16u * lane;
        const uint wi = (k0 >> 3) + 2u * lane;
        const uint si = ki >> gsh;
        float4 xae, xao, xbe, xbo;
        float sxa, sxb;
        q4_load_x8_eo(X + ki, xae, xao, sxa);
        q4_load_x8_eo(X + ki + 8u, xbe, xbo, sxb);
        const float sxt = sxa + sxb;
        const uint2 w0 = *(const device uint2*)(wq0 + wi);
        const float2 p0 = float2(sb0[si]);
        acc0 = fma(q4_u4_dot8_raw(w0.x, xae, xao) + q4_u4_dot8_raw(w0.y, xbe, xbo), p0.x, fma(sxt, p0.y, acc0));
        if (has1) {
            const uint2 w1 = *(const device uint2*)(wq1 + wi);
            const float2 p1 = float2(sb1[si]);
            acc1 = fma(q4_u4_dot8_raw(w1.x, xae, xao) + q4_u4_dot8_raw(w1.y, xbe, xbo), p1.x, fma(sxt, p1.y, acc1));
        }
    }
    for (; k0 < a.k; k0 += 256u) {
        const uint ki = k0 + 8u * lane;
        if (ki < a.k) {
            const uint wi = (k0 >> 3) + lane;
            const uint si = ki >> gsh;
            float4 xe, xo;
            float sx;
            q4_load_x8_eo(X + ki, xe, xo, sx);
            const float2 p0 = float2(sb0[si]);
            acc0 = fma(q4_u4_dot8_raw(wq0[wi], xe, xo), p0.x, fma(sx, p0.y, acc0));
            if (has1) {
                const float2 p1 = float2(sb1[si]);
                acc1 = fma(q4_u4_dot8_raw(wq1[wi], xe, xo), p1.x, fma(sx, p1.y, acc1));
            }
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) {
        Y[a.col_off + j0] = q4_q4_post(s0, a.act_mode, a.streams);
        if (has1) Y[a.col_off + j1] = q4_q4_post(s1, a.act_mode, a.streams);
    }
}

template <uint ROWS, bool FULL>
inline void q4_q4_gemv_chunk(
    const device bfloat* X, const device uint* wq, const device half2* sb,
    constant Qwen4Q4Args& a, device bfloat* Y, uint j, uint lane, uint base, uint active
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    const uint gsh = a.gshift;
    uint k0 = 0u;
    for (; k0 + 512u <= a.k; k0 += 512u) {
        const uint ki = k0 + 16u * lane;
        const uint2 wv = *(const device uint2*)(wq + (k0 >> 3) + 2u * lane);
        const float2 p = float2(sb[ki >> gsh]);
        const float4 la = float4(as_type<uchar4>(wv.x & 0x0F0F0F0Fu));
        const float4 ha = float4(as_type<uchar4>((wv.x >> 4) & 0x0F0F0F0Fu));
        const float4 lb = float4(as_type<uchar4>(wv.y & 0x0F0F0F0Fu));
        const float4 hb = float4(as_type<uchar4>((wv.y >> 4) & 0x0F0F0F0Fu));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const device bfloat* xp = X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki;
            float4 xae, xao, xbe, xbo;
            float sxa, sxb;
            q4_load_x8_eo(xp, xae, xao, sxa);
            q4_load_x8_eo(xp + 8u, xbe, xbo, sxb);
            const float d = (dot(la, xae) + dot(ha, xao)) + (dot(lb, xbe) + dot(hb, xbo));
            acc[r] = fma(d, p.x, fma(sxa + sxb, p.y, acc[r]));
        }
    }
    for (; k0 < a.k; k0 += 256u) {
        const uint ki = k0 + 8u * lane;
        if (ki < a.k) {
            const uint wv = wq[(k0 >> 3) + lane];
            const float2 p = float2(sb[ki >> gsh]);
            const float4 la = float4(as_type<uchar4>(wv & 0x0F0F0F0Fu));
            const float4 ha = float4(as_type<uchar4>((wv >> 4) & 0x0F0F0F0Fu));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const device bfloat* xp = X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki;
                float4 xe, xo;
                float sx;
                q4_load_x8_eo(xp, xe, xo, sx);
                acc[r] = fma(dot(la, xe) + dot(ha, xo), p.x, fma(sx, p.y, acc[r]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && (FULL || r < active)) Y[ulong(base + r) * a.ldy + a.col_off + j] = q4_q4_post(v, a.act_mode, a.streams);
    }
}

#define Q4_Q4_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* SB [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant Qwen4Q4Args& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    const uint j = tg * sgs + sg; \
    if (a.rows == 0u || j >= a.n) return; \
    const device uint* wq = Wq + ulong(j) * (a.k >> 3); \
    const device half2* sb = SB + ulong(j) * (a.k >> a.gshift); \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) q4_q4_gemv_chunk<ROWS, true>(X, wq, sb, a, Y, j, lane, base, ROWS); \
        else q4_q4_gemv_chunk<ROWS, false>(X, wq, sb, a, Y, j, lane, base, active); \
    } \
}
Q4_Q4_GEMV_KERNEL(qwen4_q4_gemv_r2, 2u)
Q4_Q4_GEMV_KERNEL(qwen4_q4_gemv_r3, 3u)
Q4_Q4_GEMV_KERNEL(qwen4_q4_gemv_r4, 4u)
Q4_Q4_GEMV_KERNEL(qwen4_q4_gemv_r5, 5u)
Q4_Q4_GEMV_KERNEL(qwen4_q4_gemv_r6, 6u)
Q4_Q4_GEMV_KERNEL(qwen4_q4_gemv_r7, 7u)
Q4_Q4_GEMV_KERNEL(qwen4_q4_gemv_r8, 8u)
Q4_Q4_GEMV_KERNEL(qwen4_q4_gemv_r16, 16u)

// Fused HC down (Q4) + inject (verbatim BF16) K-split GEMV: 1 col/TG, 8 SGs split K, 8 weights/thread.
template <uint ROWS, bool FULL>
inline void q4_q4_ksplit_chunk(
    const device bfloat* X, const device uint* wq, const device half2* sb, Qwen4Q4Args a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[8][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    const uint gsh = a.gshift;
    for (uint k0 = 0u; k0 < a.k; k0 += 2048u) {
        const uint ki = k0 + 8u * tid;
        if (ki < a.k) {
            const uint wv = wq[(k0 >> 3) + tid];
            const float2 p = float2(sb[ki >> gsh]);
            const float4 lo = float4(as_type<uchar4>(wv & 0x0F0F0F0Fu));
            const float4 hi = float4(as_type<uchar4>((wv >> 4) & 0x0F0F0F0Fu));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const device bfloat* xp = X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki;
                float4 xe, xo;
                float sx;
                q4_load_x8_eo(xp, xe, xo, sx);
                acc[r] = fma(dot(lo, xe) + dot(hi, xo), p.x, fma(sx, p.y, acc[r]));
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
        const float total = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]) +
                            (part[4][lane] + part[5][lane]) + (part[6][lane] + part[7][lane]);
        Y[ulong(base + lane) * a.ldy + a.col_off + j] = q4_q4_post(total, a.act_mode, a.streams);
    }
}

template <uint ROWS, bool FULL>
inline void q4_bf16_ksplit_chunk(
    const device bfloat* X, const device uint4* wi, Qwen4Q4Args a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[8][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 2048u) {
        const uint ki = k0 + 8u * tid;
        if (ki < a.k) {
            const uint4 wv = wi[(k0 >> 3) + tid];
            const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki);
                acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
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
        const float total = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]) +
                            (part[4][lane] + part[5][lane]) + (part[6][lane] + part[7][lane]);
        Y[ulong(base + lane) * a.ldy + a.col_off + j] = q4_q4_post(total, a.act_mode, a.streams);
    }
}

#define Q4_Q4_HC_DOWN_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wq_d [[buffer(1)]], const device half2* SB_d [[buffer(2)]], \
    const device uint4* W_i [[buffer(3)]], device bfloat* Y_d [[buffer(4)]], device bfloat* Y_i [[buffer(5)]], \
    constant Qwen4Q4HcDownArgs& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[8][ROWS]; \
    const bool is_inj = tg >= a.n_down; \
    const uint j = is_inj ? (tg - a.n_down) : tg, n = is_inj ? a.n_inj : a.n_down; \
    if (a.rows == 0u || j >= n) return; \
    const Qwen4Q4Args b = { a.rows, n, a.k, is_inj ? a.ldy_inj : a.ldy_down, 0u, is_inj ? 2u : 1u, a.streams, a.gshift }; \
    if (is_inj) { \
        const device uint4* wi = W_i + ulong(j) * (a.k >> 3); \
        for (uint base = 0u; base < a.rows; base += ROWS) { \
            if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
            const uint active = min(ROWS, a.rows - base); \
            if (active == ROWS) q4_bf16_ksplit_chunk<ROWS, true>(X, wi, b, Y_i, j, sg, lane, tid, base, ROWS, part); \
            else q4_bf16_ksplit_chunk<ROWS, false>(X, wi, b, Y_i, j, sg, lane, tid, base, active, part); \
        } \
    } else { \
        const device uint* wq = Wq_d + ulong(j) * (a.k >> 3); \
        const device half2* sb = SB_d + ulong(j) * (a.k >> a.gshift); \
        for (uint base = 0u; base < a.rows; base += ROWS) { \
            if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
            const uint active = min(ROWS, a.rows - base); \
            if (active == ROWS) q4_q4_ksplit_chunk<ROWS, true>(X, wq, sb, b, Y_d, j, sg, lane, tid, base, ROWS, part); \
            else q4_q4_ksplit_chunk<ROWS, false>(X, wq, sb, b, Y_d, j, sg, lane, tid, base, active, part); \
        } \
    } \
}
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r1, 1u)
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r2, 2u)
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r3, 3u)
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r4, 4u)
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r5, 5u)
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r6, 6u)
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r7, 7u)
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r8, 8u)
Q4_Q4_HC_DOWN_KERNEL(qwen4_q4_hc_down_r16, 16u)

// Fused Q4 K-split shared gate + up + SwiGLU (rows <= 16, 8 weights/thread).
template <uint ROWS, bool FULL>
inline void q4_q4_gu_swiglu_chunk(
    const device bfloat* X, const device uint* wg, const device half2* sbg,
    const device uint* wu, const device half2* sbu, device bfloat* ACT, constant Qwen4Q4Args& a,
    uint j, uint sg, uint lane, uint tid, uint base, uint active,
    threadgroup float (&pg)[4][ROWS], threadgroup float (&pu)[4][ROWS]
) {
    float ag[ROWS], au[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
    const uint gsh = a.gshift;
    for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
        const uint ki = k0 + 8u * tid;
        if (ki < a.k) {
            const uint wi = (k0 >> 3) + tid, si = ki >> gsh;
            const uint wgv = wg[wi], wuv = wu[wi];
            const float2 p_g = float2(sbg[si]), p_u = float2(sbu[si]);
            const float4 lg = float4(as_type<uchar4>(wgv & 0x0F0F0F0Fu));
            const float4 hg = float4(as_type<uchar4>((wgv >> 4) & 0x0F0F0F0Fu));
            const float4 lu = float4(as_type<uchar4>(wuv & 0x0F0F0F0Fu));
            const float4 hu = float4(as_type<uchar4>((wuv >> 4) & 0x0F0F0F0Fu));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const device bfloat* xp = X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + ki;
                float4 xe, xo;
                float sx;
                q4_load_x8_eo(xp, xe, xo, sx);
                ag[r] = fma(dot(lg, xe) + dot(hg, xo), p_g.x, fma(sx, p_g.y, ag[r]));
                au[r] = fma(dot(lu, xe) + dot(hu, xo), p_u.x, fma(sx, p_u.y, au[r]));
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

#define Q4_Q4_GU_SWIGLU_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wqg [[buffer(1)]], const device half2* SBg [[buffer(2)]], \
    const device uint* Wqu [[buffer(3)]], const device half2* SBu [[buffer(4)]], device bfloat* ACT [[buffer(5)]], \
    constant Qwen4Q4Args& a [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float pg[4][ROWS], pu[4][ROWS]; \
    const uint j = tg; \
    if (a.rows == 0u || j >= a.n) return; \
    const uint kw = a.k >> 3, kg = a.k >> a.gshift; \
    const device uint* wg = Wqg + ulong(j) * kw, *wu = Wqu + ulong(j) * kw; \
    const device half2* sbg = SBg + ulong(j) * kg, *sbu = SBu + ulong(j) * kg; \
    for (uint base = 0u; base < a.rows; base += ROWS) { \
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
        const uint active = min(ROWS, a.rows - base); \
        if (active == ROWS) q4_q4_gu_swiglu_chunk<ROWS, true>(X, wg, sbg, wu, sbu, ACT, a, j, sg, lane, tid, base, ROWS, pg, pu); \
        else q4_q4_gu_swiglu_chunk<ROWS, false>(X, wg, sbg, wu, sbu, ACT, a, j, sg, lane, tid, base, active, pg, pu); \
    } \
}
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r1, 1u)
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r2, 2u)
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r3, 3u)
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r4, 4u)
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r5, 5u)
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r6, 6u)
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r7, 7u)
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r8, 8u)
Q4_Q4_GU_SWIGLU_KERNEL(qwen4_q4_gu_swiglu_r16, 16u)

// Fused Q4 HC up-mix (k in [256, 512], k % 64 == 0, streams=4, rows <= 16).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q4_hc_up_r1(
    const device bfloat* LOW [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* SB [[buffer(2)]],
    const device bfloat* NORMED [[buffer(3)]], device bfloat* MIXED [[buffer(4)]], constant Qwen4Q4HcUpArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint d0 = tg * 8u + sg * 2u, d1 = d0 + 1u;
    if (a.rows == 0u || d0 >= a.hidden) return;
    const bool has1 = d1 < a.hidden;
    const ulong kw = a.k >> 3, kg = a.k >> a.gshift;
    const uint gsh = a.gshift;
    float4 xel, xol, xeh = float4(0.0f), xoh = float4(0.0f);
    float sxl, sxh = 0.0f;
    q4_load_x8_eo(LOW + 8u * lane, xel, xol, sxl);
    const bool has_hi = (256u + 8u * lane) < a.k;
    if (has_hi) q4_load_x8_eo(LOW + 256u + 8u * lane, xeh, xoh, sxh);
    const uint sil = (8u * lane) >> gsh;
    const uint sih = (256u + 8u * lane) >> gsh;
    float a0[4], a1[4];
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const ulong r0 = ulong(s * a.hidden + d0), r1 = ulong(s * a.hidden + d1);
        const float2 p0 = float2(SB[r0 * kg + sil]);
        a0[s] = fma(q4_u4_dot8_raw(Wq[r0 * kw + lane], xel, xol), p0.x, sxl * p0.y);
        if (has_hi) {
            const float2 p0h = float2(SB[r0 * kg + sih]);
            a0[s] = fma(q4_u4_dot8_raw(Wq[r0 * kw + 32ul + lane], xeh, xoh), p0h.x, fma(sxh, p0h.y, a0[s]));
        }
        if (has1) {
            const float2 p1 = float2(SB[r1 * kg + sil]);
            a1[s] = fma(q4_u4_dot8_raw(Wq[r1 * kw + lane], xel, xol), p1.x, sxl * p1.y);
            if (has_hi) {
                const float2 p1h = float2(SB[r1 * kg + sih]);
                a1[s] = fma(q4_u4_dot8_raw(Wq[r1 * kw + 32ul + lane], xeh, xoh), p1h.x, fma(sxh, p1h.y, a1[s]));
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
inline void q4_q4_hc_up_multi(
    const device bfloat* LOW, const device uint* Wq, const device half2* SB, const device bfloat* NORMED,
    device bfloat* MIXED, constant Qwen4Q4HcUpArgs& a, uint tg, uint sgs, uint sg, uint lane
) {
    const uint d = tg * sgs + sg;
    if (a.rows == 0u || d >= a.hidden) return;
    const ulong wide = 4ul * a.hidden, kw = a.k >> 3, kg = a.k >> a.gshift;
    const uint gsh = a.gshift;
    const uint sil = (8u * lane) >> gsh;
    const uint sih = (256u + 8u * lane) >> gsh;
    const bool has_hi = (256u + 8u * lane) < a.k;
    uint w_l[4], w_h[4];
    float2 p_l[4], p_h[4];
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const ulong r0 = ulong(s * a.hidden + d);
        w_l[s] = Wq[r0 * kw + lane];
        p_l[s] = float2(SB[r0 * kg + sil]);
        if (has_hi) {
            w_h[s] = Wq[r0 * kw + 32ul + lane];
            p_h[s] = float2(SB[r0 * kg + sih]);
        } else {
            w_h[s] = 0u;
            p_h[s] = float2(0.0f);
        }
    }
    for (uint base = 0u; base < a.rows; base += ROWS) {
        const uint active = min(ROWS, a.rows - base);
        float4 my_u = float4(0.0f);
        for (uint r = 0u; r < active; ++r) {
            const ulong row_base = ulong(base + r) * a.k;
            float4 xel, xol, xeh = float4(0.0f), xoh = float4(0.0f);
            float sxl, sxh = 0.0f;
            q4_load_x8_eo(LOW + row_base + 8u * lane, xel, xol, sxl);
            if (has_hi) q4_load_x8_eo(LOW + row_base + 256u + 8u * lane, xeh, xoh, sxh);
            float4 u4;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                float acc = fma(q4_u4_dot8_raw(w_l[s], xel, xol), p_l[s].x, sxl * p_l[s].y);
                if (has_hi) acc = fma(q4_u4_dot8_raw(w_h[s], xeh, xoh), p_h[s].x, fma(sxh, p_h[s].y, acc));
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

#define Q4_Q4_HC_UP_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* LOW [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* SB [[buffer(2)]], \
    const device bfloat* NORMED [[buffer(3)]], device bfloat* MIXED [[buffer(4)]], constant Qwen4Q4HcUpArgs& a [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    q4_q4_hc_up_multi<ROWS>(LOW, Wq, SB, NORMED, MIXED, a, tg, sgs, sg, lane); \
}
Q4_Q4_HC_UP_KERNEL(qwen4_q4_hc_up_r4, 4u)
Q4_Q4_HC_UP_KERNEL(qwen4_q4_hc_up_r8, 8u)
Q4_Q4_HC_UP_KERNEL(qwen4_q4_hc_up_r16, 16u)
