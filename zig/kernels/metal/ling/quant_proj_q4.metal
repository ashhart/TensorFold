// Group-32 affine INT4 (Q4): quantize BF16 [N, K] to 4-bit + half2(scale, min). Grid=(K/32,N,1), TG=(32,1,1).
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

// Single-row Q4 GEMV: 4 SGs x 2 cols/SG = 8 cols/TG, 2x K-unrolled (512) + 256 tail (K % 256 == 0).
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
