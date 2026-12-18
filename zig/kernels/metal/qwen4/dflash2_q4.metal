// Opt-in on-the-fly group-64 affine Q4 (half2 scale+bias) quantization and projections for Qwen4 DFlash2.
#include <metal_stdlib>
using namespace metal;

struct Qwen4DfQ4QuantArgs { uint n, k; };
struct Qwen4DfQ4Args { uint rows, n, k, ldy, col_off, pad0; };

[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_df_quant_q4(
    const device bfloat* W [[buffer(0)]], device uint* Wq [[buffer(1)]], device half2* SB [[buffer(2)]],
    constant Qwen4DfQ4QuantArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint g = tg.x, row = tg.y, groups = a.k >> 6;
    if (g >= groups || row >= a.n) return;
    const ulong base = ulong(row) * a.k + ulong(g) * 64u + 2u * lane;
    const float w0 = float(W[base]), w1 = float(W[base + 1u]);
    const float mn = simd_min(min(w0, w1));
    const float mx = simd_max(max(w0, w1));
    const half h_sc = (isfinite(mn) && isfinite(mx) && mx > mn) ? half(clamp((mx - mn) / 15.0f, 0.0f, 65504.0f)) : half(0.0h);
    const half h_bi = isfinite(mn) ? half(clamp(mn, -65504.0f, 65504.0f)) : half(0.0h);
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

inline void df_q4_load_x8(const device bfloat* xp, thread float4& xe, thread float4& xo, thread float& sx) {
    const float4 x0 = float4(*(const device bfloat4*)xp);
    const float4 x1 = float4(*(const device bfloat4*)(xp + 4u));
    xe = float4(x0.x, x0.z, x1.x, x1.z);
    xo = float4(x0.y, x0.w, x1.y, x1.w);
    const float4 sm = x0 + x1;
    sx = (sm.x + sm.y) + (sm.z + sm.w);
}

inline float df_q4_dot8(uint w, float4 xe, float4 xo) {
    const float4 lo = float4(as_type<uchar4>(w & 0x0F0F0F0Fu));
    const float4 hi = float4(as_type<uchar4>((w >> 4) & 0x0F0F0F0Fu));
    return dot(lo, xe) + dot(hi, xo);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_df_q4_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* SB [[buffer(2)]],
    device bfloat* Y [[buffer(3)]], constant Qwen4DfQ4Args& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const uint kw = a.k >> 3, kg = a.k >> 6;
    const device uint* wq0 = Wq + ulong(j0) * kw, *wq1 = has1 ? (Wq + ulong(j1) * kw) : wq0;
    const device half2* sb0 = SB + ulong(j0) * kg, *sb1 = has1 ? (SB + ulong(j1) * kg) : sb0;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint k0 = 0u; k0 < a.k; k0 += 256u) {
        const uint ki = k0 + 8u * lane, wi = (k0 >> 3) + lane, si = ki >> 6;
        float4 xe, xo; float sx;
        df_q4_load_x8(X + ki, xe, xo, sx);
        const float2 p0 = float2(sb0[si]);
        acc0 = fma(df_q4_dot8(wq0[wi], xe, xo), p0.x, fma(sx, p0.y, acc0));
        if (has1) {
            const float2 p1 = float2(sb1[si]);
            acc1 = fma(df_q4_dot8(wq1[wi], xe, xo), p1.x, fma(sx, p1.y, acc1));
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) { Y[a.col_off + j0] = bfloat(s0); if (has1) Y[a.col_off + j1] = bfloat(s1); }
}

template <uint ROWS>
inline void df_q4_gemv_multi(
    const device bfloat* X, const device uint* Wq, const device half2* SB, device bfloat* Y,
    constant Qwen4DfQ4Args& a, uint tg, uint sgs, uint sg, uint lane
) {
    const uint j = tg * sgs + sg;
    if (a.rows == 0u || j >= a.n) return;
    const device uint* wq = Wq + ulong(j) * (a.k >> 3);
    const device half2* sb = SB + ulong(j) * (a.k >> 6);
    for (uint base_r = 0u; base_r < a.rows; base_r += ROWS) {
        const uint active = min(ROWS, a.rows - base_r);
        float acc[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
        uint k0 = 0u;
        for (; k0 + 512u <= a.k; k0 += 512u) {
            const uint ki = k0 + 16u * lane;
            const uint2 wv = *(const device uint2*)(wq + (k0 >> 3) + 2u * lane);
            const float2 p = float2(sb[ki >> 6]);
            const float4 la = float4(as_type<uchar4>(wv.x & 0x0F0F0F0Fu));
            const float4 ha = float4(as_type<uchar4>((wv.x >> 4) & 0x0F0F0F0Fu));
            const float4 lb = float4(as_type<uchar4>(wv.y & 0x0F0F0F0Fu));
            const float4 hb = float4(as_type<uchar4>((wv.y >> 4) & 0x0F0F0F0Fu));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const device bfloat* xr = X + ulong(base_r + min(r, active - 1u)) * a.k + ki;
                float4 xae, xao, xbe, xbo; float sxa, sxb;
                df_q4_load_x8(xr, xae, xao, sxa);
                df_q4_load_x8(xr + 8u, xbe, xbo, sxb);
                acc[r] = fma((dot(la, xae) + dot(ha, xao)) + (dot(lb, xbe) + dot(hb, xbo)), p.x, fma(sxa + sxb, p.y, acc[r]));
            }
        }
        for (; k0 < a.k; k0 += 256u) {
            const uint ki = k0 + 8u * lane;
            const uint wv = wq[(k0 >> 3) + lane];
            const float2 p = float2(sb[ki >> 6]);
            const float4 la = float4(as_type<uchar4>(wv & 0x0F0F0F0Fu));
            const float4 ha = float4(as_type<uchar4>((wv >> 4) & 0x0F0F0F0Fu));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const device bfloat* xr = X + ulong(base_r + min(r, active - 1u)) * a.k + ki;
                float4 xe, xo; float sx;
                df_q4_load_x8(xr, xe, xo, sx);
                acc[r] = fma(dot(la, xe) + dot(ha, xo), p.x, fma(sx, p.y, acc[r]));
            }
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const float v = simd_sum(acc[r]);
            if (lane == 0u && r < active) Y[ulong(base_r + r) * a.ldy + a.col_off + j] = bfloat(v);
        }
    }
}

#define DF_Q4_GEMV_K(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* SB [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant Qwen4DfQ4Args& a [[buffer(4)]], \
    uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]] \
) { df_q4_gemv_multi<ROWS>(X, Wq, SB, Y, a, tg, sgs, sg, lane); }
DF_Q4_GEMV_K(qwen4_df_q4_gemv_r4, 4u)
DF_Q4_GEMV_K(qwen4_df_q4_gemv_r8, 8u)

template <uint ROWS>
inline void df_q4_ksplit_multi(
    const device bfloat* X, const device uint* Wq, const device half2* SB, device bfloat* Y,
    constant Qwen4DfQ4Args& a, uint j, uint sg, uint lane, uint tid, threadgroup float (&part)[4][ROWS]
) {
    if (a.rows == 0u || j >= a.n) return;
    const device uint* wq = Wq + ulong(j) * (a.k >> 3);
    const device half2* sb = SB + ulong(j) * (a.k >> 6);
    for (uint base_r = 0u; base_r < a.rows; base_r += ROWS) {
        if (base_r != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base_r);
        float acc[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
        for (uint k0 = 0u; k0 < a.k; k0 += 1024u) {
            const uint ki = k0 + 8u * tid;
            if (ki < a.k) {
                const uint wv = wq[(k0 >> 3) + tid];
                const float2 p = float2(sb[ki >> 6]);
                const float4 la = float4(as_type<uchar4>(wv & 0x0F0F0F0Fu));
                const float4 ha = float4(as_type<uchar4>((wv >> 4) & 0x0F0F0F0Fu));
                #pragma unroll
                for (uint r = 0u; r < ROWS; ++r) {
                    const device bfloat* xr = X + ulong(base_r + min(r, active - 1u)) * a.k + ki;
                    float4 xe, xo; float sx;
                    df_q4_load_x8(xr, xe, xo, sx);
                    acc[r] = fma(dot(la, xe) + dot(ha, xo), p.x, fma(sx, p.y, acc[r]));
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
            Y[ulong(base_r + lane) * a.ldy + a.col_off + j] = bfloat(part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane]);
        }
    }
}

#define DF_Q4_KS_K(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device uint* Wq [[buffer(1)]], const device half2* SB [[buffer(2)]], \
    device bfloat* Y [[buffer(3)]], constant Qwen4DfQ4Args& a [[buffer(4)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]] \
) { threadgroup float part[4][ROWS]; df_q4_ksplit_multi<ROWS>(X, Wq, SB, Y, a, tg, sg, lane, tid, part); }
DF_Q4_KS_K(qwen4_df_q4_ksplit_r1, 1u)
DF_Q4_KS_K(qwen4_df_q4_ksplit_r4, 4u)
DF_Q4_KS_K(qwen4_df_q4_ksplit_r8, 8u)
