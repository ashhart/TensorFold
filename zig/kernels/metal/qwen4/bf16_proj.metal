// Fast Metal BF16 projections, fused HC boundary kernels, GPU argmax, and GPU-resident MTP MoE for Qwen4.
#include <metal_stdlib>
using namespace metal;

struct Qwen4Bf16Args { uint rows, n, k, ldy, col_off, act_mode, streams, pad0; };
struct Qwen4HcDownInjectArgs { uint rows, n_down, n_inj, k, ldy_down, ldy_inj, streams, pad0; };
struct Qwen4HcNormArgs { uint rows, hidden, streams; float eps; };
struct Qwen4HcWbNormArgs { uint rows, hidden, streams, round_mid; float eps; uint pad0; };
struct Qwen4HcUpMixArgs { uint rows, hidden, k, streams; };
struct Qwen4MtpExpert { const device bfloat* gate; const device bfloat* up; const device bfloat* down; };
struct Qwen4MtpMoeArgs { uint hidden, inter, num_experts, top_k; };
struct Qwen4QsaCacheArgs { uint rows, start, kv, proj_w, index_dim, v_off, ik_off, write_k; };
struct Qwen4QsaMergeArgs { uint rows, heads, parts, proj_w, round_mid, pad0; };

inline bfloat q4_bf16_post(float x, uint act_mode, uint streams) {
    if (act_mode == 0u) return bfloat(x);
    const float divided = float(bfloat(float(bfloat(x)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (act_mode == 2u) {
        const float sig = float(bfloat((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
        return bfloat(2.0f * sig);
    }
    const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
    return bfloat(silu);
}

// Decode single-row GEMV: 4 simdgroups x 2 cols/sg = 8 cols/TG, 128-bit uint4 loads with 2x K-unroll.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_gemv_r1(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint j0 = tg * 8u + sg * 2u, j1 = j0 + 1u;
    if (a.rows == 0u || j0 >= a.n) return;
    const bool has1 = j1 < a.n;
    const device bfloat* w0 = W + ulong(j0) * a.k, *w1 = has1 ? (W + ulong(j1) * a.k) : w0;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint i = 8u * lane;
    for (; i + 256u < a.k; i += 512u) {
        const uint4 xa = *(const device uint4*)(X + i), xb = *(const device uint4*)(X + i + 256u);
        const uint4 w0a = *(const device uint4*)(w0 + i), w0b = *(const device uint4*)(w0 + i + 256u);
        const uint4 w1a = has1 ? *(const device uint4*)(w1 + i) : uint4(0u);
        const uint4 w1b = has1 ? *(const device uint4*)(w1 + i + 256u) : uint4(0u);
        const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
        const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
        acc0 += dot(float4(as_type<bfloat4>(w0a.xy)), xa0) + dot(float4(as_type<bfloat4>(w0a.zw)), xa1);
        acc0 += dot(float4(as_type<bfloat4>(w0b.xy)), xb0) + dot(float4(as_type<bfloat4>(w0b.zw)), xb1);
        if (has1) {
            acc1 += dot(float4(as_type<bfloat4>(w1a.xy)), xa0) + dot(float4(as_type<bfloat4>(w1a.zw)), xa1);
            acc1 += dot(float4(as_type<bfloat4>(w1b.xy)), xb0) + dot(float4(as_type<bfloat4>(w1b.zw)), xb1);
        }
    }
    for (; i < a.k; i += 256u) {
        const uint4 xv = *(const device uint4*)(X + i);
        const uint4 w0v = *(const device uint4*)(w0 + i);
        const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
        acc0 += dot(float4(as_type<bfloat4>(w0v.xy)), x0) + dot(float4(as_type<bfloat4>(w0v.zw)), x1);
        if (has1) {
            const uint4 w1v = *(const device uint4*)(w1 + i);
            acc1 += dot(float4(as_type<bfloat4>(w1v.xy)), x0) + dot(float4(as_type<bfloat4>(w1v.zw)), x1);
        }
    }
    const float s0 = simd_sum(acc0), s1 = simd_sum(acc1);
    if (lane == 0u) { Y[a.col_off + j0] = q4_bf16_post(s0, a.act_mode, a.streams); if (has1) Y[a.col_off + j1] = q4_bf16_post(s1, a.act_mode, a.streams); }
}

template <uint ROWS, bool FULL>
inline void q4_bf16_gemv_chunk(
    const device bfloat* X, const device bfloat* w, constant Qwen4Bf16Args& a, device bfloat* Y,
    uint j, uint lane, uint base, uint active
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    uint i = 8u * lane;
    if constexpr (ROWS <= 8u) {
        for (; i + 256u < a.k; i += 512u) {
            const uint4 wva = *(const device uint4*)(w + i), wvb = *(const device uint4*)(w + i + 256u);
            const float4 wa0 = float4(as_type<bfloat4>(wva.xy)), wb0 = float4(as_type<bfloat4>(wva.zw));
            const float4 wa1 = float4(as_type<bfloat4>(wvb.xy)), wb1 = float4(as_type<bfloat4>(wvb.zw));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + i);
                acc[r] += dot(wa0, float4(as_type<bfloat4>(xv.xy))) + dot(wb0, float4(as_type<bfloat4>(xv.zw)));
            }
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + i + 256u);
                acc[r] += dot(wa1, float4(as_type<bfloat4>(xv.xy))) + dot(wb1, float4(as_type<bfloat4>(xv.zw)));
            }
        }
    }
    for (; i < a.k; i += 256u) {
        const uint4 wv = *(const device uint4*)(w + i);
        const float4 wa = float4(as_type<bfloat4>(wv.xy)), wb = float4(as_type<bfloat4>(wv.zw));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint4 xv = *(const device uint4*)(X + ulong(base + (FULL ? r : min(r, active - 1u))) * a.k + i);
            acc[r] += dot(wa, float4(as_type<bfloat4>(xv.xy))) + dot(wb, float4(as_type<bfloat4>(xv.zw)));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u && r < active) Y[ulong(base + r) * a.ldy + a.col_off + j] = q4_bf16_post(s, a.act_mode, a.streams);
    }
}

template <uint ROWS>
inline void q4_bf16_gemv_multi(
    const device bfloat* X, const device bfloat* W, device bfloat* Y, constant Qwen4Bf16Args& a,
    uint tg, uint sgs, uint sg, uint lane
) {
    const uint j = tg * sgs + sg;
    if (a.rows == 0u || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_gemv_chunk<ROWS, true>(X, w, a, Y, j, lane, base, ROWS);
        else q4_bf16_gemv_chunk<ROWS, false>(X, w, a, Y, j, lane, base, active);
    }
}

#define Q4_BF16_GEMV_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]], \
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]) { \
    q4_bf16_gemv_multi<ROWS>(X, W, Y, a, tg, sgs, sg, lane); \
}
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r4, 4u)
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r8, 8u)
Q4_BF16_GEMV_KERNEL(qwen4_bf16_gemv_r16, 16u)

// K-split GEMV for small-N / large-K projections (HC down/inject, router, shared gate/up): 1 col/TG, 4 SGs split K.
template <uint ROWS, bool FULL>
inline void q4_bf16_ksplit_chunk(
    const device bfloat* X, const device bfloat* w, Qwen4Bf16Args a, device bfloat* Y,
    uint j, uint sg, uint lane, uint tid, uint base, uint active, threadgroup float (&part)[4][ROWS]
) {
    float acc[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
    uint i = 8u * tid;
    if constexpr (ROWS == 1u) {
        for (; i + 1024u < a.k; i += 2048u) {
            const uint4 wa = *(const device uint4*)(w + i), wb = *(const device uint4*)(w + i + 1024u);
            const uint4 xa = *(const device uint4*)(X + ulong(base) * a.k + i);
            const uint4 xb = *(const device uint4*)(X + ulong(base) * a.k + i + 1024u);
            acc[0] += dot(float4(as_type<bfloat4>(wa.xy)), float4(as_type<bfloat4>(xa.xy)))
                    + dot(float4(as_type<bfloat4>(wa.zw)), float4(as_type<bfloat4>(xa.zw)));
            acc[0] += dot(float4(as_type<bfloat4>(wb.xy)), float4(as_type<bfloat4>(xb.xy)))
                    + dot(float4(as_type<bfloat4>(wb.zw)), float4(as_type<bfloat4>(xb.zw)));
        }
    }
    for (; i < a.k; i += 1024u) {
        const uint4 wv = *(const device uint4*)(w + i);
        const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const uint rr = FULL ? r : min(r, active - 1u);
            const uint4 xv = *(const device uint4*)(X + ulong(base + rr) * a.k + i);
            acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) {
        const float s = simd_sum(acc[r]);
        if (lane == 0u) part[sg][r] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < active) {
        const float total = part[0][lane] + part[1][lane] + part[2][lane] + part[3][lane];
        Y[ulong(base + lane) * a.ldy + a.col_off + j] = q4_bf16_post(total, a.act_mode, a.streams);
    }
}

template <uint ROWS>
inline void q4_bf16_ksplit_multi(
    const device bfloat* X, const device bfloat* W, device bfloat* Y, constant Qwen4Bf16Args& a,
    uint tg, uint sg, uint lane, uint tid, threadgroup float (&part)[4][ROWS]
) {
    const uint j = tg;
    if (a.rows == 0u || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_ksplit_chunk<ROWS, true>(X, w, a, Y, j, sg, lane, tid, base, ROWS, part);
        else q4_bf16_ksplit_chunk<ROWS, false>(X, w, a, Y, j, sg, lane, tid, base, active, part);
    }
}

#define Q4_BF16_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]], \
    constant Qwen4Bf16Args& a [[buffer(3)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    q4_bf16_ksplit_multi<ROWS>(X, W, Y, a, tg, sg, lane, tid, part); \
}
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r1, 1u)
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r4, 4u)
Q4_BF16_KSPLIT_KERNEL(qwen4_bf16_ksplit_r8, 8u)
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_bf16_ksplit_r16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant Qwen4Bf16Args& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float part[4][16];
    const uint j = tg.x;
    const uint base = tg.y * 16u;
    if (base >= a.rows || j >= a.n) return;
    const device bfloat* w = W + ulong(j) * a.k;
    const uint active = min(16u, a.rows - base);
    if (active == 16u) q4_bf16_ksplit_chunk<16u, true>(X, w, a, Y, j, sg, lane, tid, base, 16u, part);
    else q4_bf16_ksplit_chunk<16u, false>(X, w, a, Y, j, sg, lane, tid, base, active, part);
}

// Fused HC down + inject k-split GEMV (decode rows <= 16): single dispatch for both projections.
template <uint ROWS>
inline void q4_hc_down_inject_ksplit_multi(
    const device bfloat* X, const device bfloat* W_down, const device bfloat* W_inj,
    device bfloat* Y_down, device bfloat* Y_inj, constant Qwen4HcDownInjectArgs& a,
    uint tg, uint sg, uint lane, uint tid, threadgroup float (&part)[4][ROWS]
) {
    const bool is_inj = tg >= a.n_down;
    const uint j = is_inj ? (tg - a.n_down) : tg;
    const uint n = is_inj ? a.n_inj : a.n_down;
    if (a.rows == 0u || j >= n) return;
    const Qwen4Bf16Args b = { a.rows, n, a.k, is_inj ? a.ldy_inj : a.ldy_down, 0u, is_inj ? 2u : 1u, a.streams, 0u };
    const device bfloat* w = (is_inj ? W_inj : W_down) + ulong(j) * a.k;
    device bfloat* Y = is_inj ? Y_inj : Y_down;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_bf16_ksplit_chunk<ROWS, true>(X, w, b, Y, j, sg, lane, tid, base, ROWS, part);
        else q4_bf16_ksplit_chunk<ROWS, false>(X, w, b, Y, j, sg, lane, tid, base, active, part);
    }
}

#define Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* W_down [[buffer(1)]], const device bfloat* W_inj [[buffer(2)]], \
    device bfloat* Y_down [[buffer(3)]], device bfloat* Y_inj [[buffer(4)]], constant Qwen4HcDownInjectArgs& a [[buffer(5)]], \
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float part[4][ROWS]; \
    q4_hc_down_inject_ksplit_multi<ROWS>(X, W_down, W_inj, Y_down, Y_inj, a, tg, sg, lane, tid, part); \
}
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r1, 1u)
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r4, 4u)
Q4_HC_DOWN_INJECT_KSPLIT_KERNEL(qwen4_hc_down_inject_ksplit_r8, 8u)
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_down_inject_ksplit_r16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W_down [[buffer(1)]], const device bfloat* W_inj [[buffer(2)]],
    device bfloat* Y_down [[buffer(3)]], device bfloat* Y_inj [[buffer(4)]], constant Qwen4HcDownInjectArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float part[4][16];
    const bool is_inj = tg.x >= a.n_down;
    const uint j = is_inj ? (tg.x - a.n_down) : tg.x;
    const uint n = is_inj ? a.n_inj : a.n_down;
    const uint base = tg.y * 16u;
    if (base >= a.rows || j >= n) return;
    const Qwen4Bf16Args b = { a.rows, n, a.k, is_inj ? a.ldy_inj : a.ldy_down, 0u, is_inj ? 2u : 1u, a.streams, 0u };
    const device bfloat* w = (is_inj ? W_inj : W_down) + ulong(j) * a.k;
    device bfloat* Y = is_inj ? Y_inj : Y_down;
    const uint active = min(16u, a.rows - base);
    if (active == 16u) q4_bf16_ksplit_chunk<16u, true>(X, w, b, Y, j, sg, lane, tid, base, 16u, part);
    else q4_bf16_ksplit_chunk<16u, false>(X, w, b, Y, j, sg, lane, tid, base, active, part);
}

// Single-pass register-cached HC stream RMS norm: reads H once when hidden==2048.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_norm_fused(
    const device bfloat* H [[buffer(0)]], const device float* NW [[buffer(1)]], device bfloat* NORMED [[buffer(2)]],
    constant Qwen4HcNormArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint s = tg.x, r = tg.y;
    if (s >= a.streams || r >= a.rows) return;
    const ulong base = ulong(r * a.streams + s) * a.hidden, wbase = ulong(s) * a.hidden;
    threadgroup float tg_sum[8];
    if (a.hidden == 2048u) {
        const uint i0 = tid * 4u, i1 = i0 + 1024u;
        const float4 v0 = float4(*(const device bfloat4*)(H + base + i0)), v1 = float4(*(const device bfloat4*)(H + base + i1));
        const float ssum = simd_sum(dot(v0, v0) + dot(v1, v1));
        if (lane == 0u) tg_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) * (1.0f / 2048.0f) + a.eps);
        *(device bfloat4*)(NORMED + base + i0) = bfloat4((v0 * rv) * *(const device float4*)(NW + wbase + i0));
        *(device bfloat4*)(NORMED + base + i1) = bfloat4((v1 * rv) * *(const device float4*)(NW + wbase + i1));
        return;
    }
    if (a.hidden == 2560u) {
        const uint i0 = tid * 4u, i1 = i0 + 1024u, i2 = 2048u + tid * 4u;
        const bool has2 = tid < 128u;
        const float4 v0 = float4(*(const device bfloat4*)(H + base + i0)), v1 = float4(*(const device bfloat4*)(H + base + i1));
        const float4 v2 = has2 ? float4(*(const device bfloat4*)(H + base + i2)) : float4(0.0f);
        const float ssum = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
        if (lane == 0u) tg_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) * (1.0f / 2560.0f) + a.eps);
        *(device bfloat4*)(NORMED + base + i0) = bfloat4((v0 * rv) * *(const device float4*)(NW + wbase + i0));
        *(device bfloat4*)(NORMED + base + i1) = bfloat4((v1 * rv) * *(const device float4*)(NW + wbase + i1));
        if (has2) *(device bfloat4*)(NORMED + base + i2) = bfloat4((v2 * rv) * *(const device float4*)(NW + wbase + i2));
        return;
    }
    float acc = 0.0f;
    for (uint i = tid * 4u; i < a.hidden; i += 1024u) { const float4 v = float4(*(const device bfloat4*)(H + base + i)); acc += dot(v, v); }
    const float ssum = simd_sum(acc); if (lane == 0u) tg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) / float(a.hidden) + a.eps);
    for (uint i = tid * 4u; i < a.hidden; i += 1024u)
        *(device bfloat4*)(NORMED + base + i) = bfloat4((float4(*(const device bfloat4*)(H + base + i)) * rv) * *(const device float4*)(NW + wbase + i));
}

// Fused HC up-projection + stream sigmoid mix: eliminates the [rows, S*D] intermediate buffer and 1 barrier.
template <uint ROWS, bool FULL>
inline void q4_hc_up_mix_chunk(
    const device bfloat* LOW, const device bfloat* W, const device bfloat* NORMED, device bfloat* MIXED,
    constant Qwen4HcUpMixArgs& a, uint d, uint lane, uint base, uint active
) {
    float total[ROWS];
    #pragma unroll
    for (uint r = 0u; r < ROWS; ++r) total[r] = 0.0f;
    const ulong wide = ulong(a.streams) * a.hidden;
    for (uint s = 0u; s < a.streams; ++s) {
        const device bfloat* w = W + ulong(s * a.hidden + d) * a.k;
        float acc[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) acc[r] = 0.0f;
        for (uint i = 8u * lane; i < a.k; i += 256u) {
            const float4 w0 = float4(*(const device bfloat4*)(w + i));
            const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint rr = FULL ? r : min(r, active - 1u);
                const device bfloat* xr = LOW + ulong(base + rr) * a.k + i;
                acc[r] += dot(w0, float4(*(const device bfloat4*)xr)) + dot(w1, float4(*(const device bfloat4*)(xr + 4u)));
            }
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            const float u = simd_sum(acc[r]);
            if (lane == 0u && r < active) {
                const float uf = float(bfloat(u));
                const float sig = float(bfloat(1.0f / (1.0f + metal::exp(-uf))));
                const float nv = float(NORMED[ulong(base + r) * wide + ulong(s) * a.hidden + d]);
                total[r] += float(bfloat(sig * nv));
            }
        }
    }
    if (lane == 0u) {
        const float inv_s = 1.0f / float(a.streams);
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) {
            if (r < active) MIXED[ulong(base + r) * a.hidden + d] = bfloat(total[r] * inv_s);
        }
    }
}

inline float4 q4_hc_up_row(const thread bfloat4 (&wa)[4], const thread bfloat4 (&wb)[4], const device bfloat* xr) {
    const uint4 xv = *(const device uint4*)xr;
    const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
    return float4(simd_sum(dot(float4(wa[0]), x0) + dot(float4(wb[0]), x1)), simd_sum(dot(float4(wa[1]), x0) + dot(float4(wb[1]), x1)),
                  simd_sum(dot(float4(wa[2]), x0) + dot(float4(wb[2]), x1)), simd_sum(dot(float4(wa[3]), x0) + dot(float4(wb[3]), x1)));
}

template <uint ROWS>
inline void q4_hc_up_mix_multi(
    const device bfloat* LOW, const device bfloat* W, const device bfloat* NORMED, device bfloat* MIXED,
    constant Qwen4HcUpMixArgs& a, uint tg, uint sg, uint lane
) {
    const uint d = tg * 2u + sg;
    if (a.rows == 0u || d >= a.hidden) return;
    if (a.k == 256u && a.streams == 4u) {
        const uint i = 8u * lane;
        const ulong wide = 4ul * a.hidden;
        bfloat4 wa[4], wb[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) { const uint4 wv = *(const device uint4*)(W + ulong(s * a.hidden + d) * 256u + i); wa[s] = as_type<bfloat4>(wv.xy); wb[s] = as_type<bfloat4>(wv.zw); }
        for (uint base = 0u; base < a.rows; base += ROWS) {
            const uint active = min(ROWS, a.rows - base);
            float4 my_u = float4(0.0f);
            if (active == ROWS) {
                #pragma unroll
                for (uint r = 0u; r < ROWS; ++r) { const float4 u4 = q4_hc_up_row(wa, wb, LOW + ulong(base + r) * 256u + i); if (lane == r) my_u = u4; }
            } else {
                for (uint r = 0u; r < active; ++r) { const float4 u4 = q4_hc_up_row(wa, wb, LOW + ulong(base + r) * 256u + i); if (lane == r) my_u = u4; }
            }
            if (lane < active) {
                float tot = 0.0f;
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) tot += float(bfloat(float(bfloat(1.0f / (1.0f + metal::exp(-float(bfloat(my_u[s])))))) * float(NORMED[ulong(base + lane) * wide + ulong(s) * a.hidden + d])));
                MIXED[ulong(base + lane) * a.hidden + d] = bfloat(tot * 0.25f);
            }
        }
        return;
    }
    for (uint base = 0u; base < a.rows; base += ROWS) {
        const uint active = min(ROWS, a.rows - base);
        if (active == ROWS) q4_hc_up_mix_chunk<ROWS, true>(LOW, W, NORMED, MIXED, a, d, lane, base, ROWS);
        else q4_hc_up_mix_chunk<ROWS, false>(LOW, W, NORMED, MIXED, a, d, lane, base, active);
    }
}

#define Q4_HC_UP_MIX_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(64)]] void NAME( \
    const device bfloat* LOW [[buffer(0)]], const device bfloat* W [[buffer(1)]], \
    const device bfloat* NORMED [[buffer(2)]], device bfloat* MIXED [[buffer(3)]], \
    constant Qwen4HcUpMixArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    q4_hc_up_mix_multi<ROWS>(LOW, W, NORMED, MIXED, a, tg, sg, lane); \
}
// Fast rows=1 HC up-mix: 4 SGs x 2 cols/SG, keeps LOW[0..255] in registers and pipelines all 4 streams.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_hc_up_mix_r1(
    const device bfloat* LOW [[buffer(0)]], const device bfloat* W [[buffer(1)]],
    const device bfloat* NORMED [[buffer(2)]], device bfloat* MIXED [[buffer(3)]],
    constant Qwen4HcUpMixArgs& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint d0 = tg * 8u + sg * 2u, d1 = d0 + 1u;
    if (a.rows == 0u || d0 >= a.hidden) return;
    const bool has1 = d1 < a.hidden;
    if (a.k == 256u && a.streams == 4u) {
        const uint i = 8u * lane;
        const uint4 xv = *(const device uint4*)(LOW + i);
        const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
        float a0[4], a1[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const uint4 w0v = *(const device uint4*)(W + ulong(s * a.hidden + d0) * 256u + i);
            const uint4 w1v = has1 ? *(const device uint4*)(W + ulong(s * a.hidden + d1) * 256u + i) : uint4(0u);
            a0[s] = dot(float4(as_type<bfloat4>(w0v.xy)), x0) + dot(float4(as_type<bfloat4>(w0v.zw)), x1);
            a1[s] = has1 ? (dot(float4(as_type<bfloat4>(w1v.xy)), x0) + dot(float4(as_type<bfloat4>(w1v.zw)), x1)) : 0.0f;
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
        return;
    }
    q4_hc_up_mix_chunk<1u, true>(LOW, W, NORMED, MIXED, a, d0, lane, 0u, 1u);
    if (has1) q4_hc_up_mix_chunk<1u, true>(LOW, W, NORMED, MIXED, a, d1, lane, 0u, 1u);
}

Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r4, 4u)
Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r8, 8u)
Q4_HC_UP_MIX_KERNEL(qwen4_hc_up_mix_r16, 16u)
