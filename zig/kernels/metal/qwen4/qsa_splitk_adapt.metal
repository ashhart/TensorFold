// Adaptive exact-BF16 QSA Split-K (16/32/64 splits) preserving fixed-16 16x8 SG reduction order (0-ULP).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint Q4_QSA_D = 256u;
constant constexpr uint Q4_QSA_PER = 8u;
constant constexpr uint Q4_QSA_LOGICAL_PARTS = 16u;
constant constexpr uint Q4_QSA_SGS_PER_PART = 8u;
constant constexpr uint Q4_QSA_SLOTS = 128u;
constant constexpr uint Q4_QSA_MAX_PARTS = 64u;

struct Qwen4QsaSplitkArgs {
    uint rows;
    uint heads;
    uint kv;
    uint parts;
    uint ids_stride;
    uint capacity;
    uint proj_w;
    uint round_mid;
    float scale;
    uint apply_gate;
};

inline uint q4_qsa_simd_or32(uint v) {
    #pragma unroll
    for (ushort off = 1u; off < 32u; off <<= 1) {
        v = v | simd_shuffle_xor(v, off);
    }
    return v;
}

// Adaptive BF16-KV split-K per-SG partial kernel (0 B TG SRAM, parts in {16,32,64}, 128 canonical SG slots).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_qsa_splitk_parts(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]],
    const device int* IDS [[buffer(3)]],
    const device int* NK [[buffer(4)]],
    const device int* SPARSE [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device float* PM [[buffer(7)]],
    constant Qwen4QsaSplitkArgs& a [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x;
    const uint r = tg.y;
    const uint part = tg.z;
    if (h >= a.heads || r >= a.rows || part >= a.parts ||
        (a.parts != 16u && a.parts != 32u && a.parts != 64u) ||
        a.kv == 0u || a.heads < a.kv || (a.heads % a.kv) != 0u) {
        return;
    }
    const uint sub_per_part = a.parts / Q4_QSA_LOGICAL_PARTS;
    const uint sgs_per_tg = Q4_QSA_SGS_PER_PART / sub_per_part;
    if (sg >= sgs_per_tg) return;
    const uint lp = part / sub_per_part;
    const uint sub = part % sub_per_part;
    const uint g = sub * sgs_per_tg + sg;
    const uint slot = lp * Q4_QSA_SGS_PER_PART + g;
    const ulong at = (ulong(r) * a.heads + h) * Q4_QSA_SLOTS + slot;
    const int nk_raw = NK[r];
    if (nk_raw < 0) {
        #pragma unroll
        for (uint i = 0u; i < Q4_QSA_PER; ++i) PO[at * Q4_QSA_D + lane * Q4_QSA_PER + i] = NAN;
        if (lane == 0u) {
            PM[at * 2u] = NAN;
            PM[at * 2u + 1u] = NAN;
        }
        return;
    }
    const uint n = uint(nk_raw);
    const uint lo = uint((ulong(lp) * n) / Q4_QSA_LOGICAL_PARTS);
    const uint hi = uint((ulong(lp + 1u) * n) / Q4_QSA_LOGICAL_PARTS);
    if (lo >= hi) {
        #pragma unroll
        for (uint i = 0u; i < Q4_QSA_PER; ++i) PO[at * Q4_QSA_D + lane * Q4_QSA_PER + i] = 0.0f;
        if (lane == 0u) {
            PM[at * 2u] = -INFINITY;
            PM[at * 2u + 1u] = 0.0f;
        }
        return;
    }
    const uint kvh = h / (a.heads / a.kv);
    const bool sparse = SPARSE[r] != 0;
    const device bfloat* kb = Kc + ulong(kvh) * Q4_QSA_D + lane * Q4_QSA_PER;
    const device bfloat* vb = Vc + ulong(kvh) * Q4_QSA_D + lane * Q4_QSA_PER;
    const device int* ids = IDS + ulong(r) * a.ids_stride;
    const device bfloat* qp = Q + (ulong(r) * a.heads + h) * Q4_QSA_D + lane * Q4_QSA_PER;
    const float4 q0 = float4(*(const device bfloat4*)(qp));
    const float4 q1 = float4(*(const device bfloat4*)(qp + 4u));
    float q[Q4_QSA_PER];
    q[0] = a.scale * q0.x;
    q[1] = a.scale * q0.y;
    q[2] = a.scale * q0.z;
    q[3] = a.scale * q0.w;
    q[4] = a.scale * q1.x;
    q[5] = a.scale * q1.y;
    q[6] = a.scale * q1.z;
    q[7] = a.scale * q1.w;
    float o[Q4_QSA_PER];
    #pragma unroll
    for (uint i = 0u; i < Q4_QSA_PER; ++i) o[i] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    uint poisoned = 0u;
    for (uint j = lo + g; j < hi; j += Q4_QSA_SGS_PER_PART) {
        const int raw_id = sparse ? ids[j] : int(j);
        if (raw_id < 0 || uint(raw_id) >= a.capacity) {
            poisoned = 1u;
            break;
        }
        const ulong key = ulong(uint(raw_id)) * a.kv * Q4_QSA_D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4u));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4u));
        float sc = 0.0f;
        sc = fma(q[0], k0.x, sc);
        sc = fma(q[1], k0.y, sc);
        sc = fma(q[2], k0.z, sc);
        sc = fma(q[3], k0.w, sc);
        sc = fma(q[4], k1.x, sc);
        sc = fma(q[5], k1.y, sc);
        sc = fma(q[6], k1.z, sc);
        sc = fma(q[7], k1.w, sc);
        sc = simd_sum(sc);
        const uint bad_v = uint(isnan(v0.x) || isnan(v0.y) || isnan(v0.z) || isnan(v0.w) ||
            isnan(v1.x) || isnan(v1.y) || isnan(v1.z) || isnan(v1.w));
        if (isnan(sc) || q4_qsa_simd_or32(bad_v) != 0u) {
            poisoned = 1u;
            break;
        }
        const float mn = metal::max(m, sc);
        const float f = (m == -INFINITY) ? 0.0f : metal::exp(m - mn);
        const float e = (sc == -INFINITY) ? 0.0f : metal::exp(sc - mn);
        l = fma(l, f, e);
        o[0] = fma(e, v0.x, o[0] * f);
        o[1] = fma(e, v0.y, o[1] * f);
        o[2] = fma(e, v0.z, o[2] * f);
        o[3] = fma(e, v0.w, o[3] * f);
        o[4] = fma(e, v1.x, o[4] * f);
        o[5] = fma(e, v1.y, o[5] * f);
        o[6] = fma(e, v1.z, o[6] * f);
        o[7] = fma(e, v1.w, o[7] * f);
        m = mn;
    }
    if (poisoned != 0u) {
        m = NAN;
        l = NAN;
        #pragma unroll
        for (uint i = 0u; i < Q4_QSA_PER; ++i) o[i] = NAN;
    }
    #pragma unroll
    for (uint i = 0u; i < Q4_QSA_PER; ++i) PO[at * Q4_QSA_D + lane * Q4_QSA_PER + i] = o[i];
    if (lane == 0u) {
        PM[at * 2u] = m;
        PM[at * 2u + 1u] = l;
    }
}

// Canonical 16x8 SG-then-part FP32 merge matching fixed-16 rounding history bit-for-bit (0 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_qsa_splitk_merge(
    const device float* PO [[buffer(0)]],
    const device float* PM [[buffer(1)]],
    const device bfloat* GP [[buffer(2)]],
    device bfloat* OUT [[buffer(3)]],
    constant Qwen4QsaSplitkArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tg.x;
    const uint r = tg.y;
    if (h >= a.heads || r >= a.rows || (a.parts != 16u && a.parts != 32u && a.parts != 64u)) return;
    const ulong at = (ulong(r) * a.heads + h) * Q4_QSA_SLOTS;
    float part_o[Q4_QSA_LOGICAL_PARTS];
    float part_m[Q4_QSA_LOGICAL_PARTS];
    float part_l[Q4_QSA_LOGICAL_PARTS];
    float top = -INFINITY;
    for (uint lp = 0u; lp < Q4_QSA_LOGICAL_PARTS; ++lp) {
        float top_p = -INFINITY;
        bool any_nan_p = false;
        #pragma unroll
        for (uint g = 0u; g < Q4_QSA_SGS_PER_PART; ++g) {
            const ulong s_idx = at + lp * Q4_QSA_SGS_PER_PART + g;
            const float mg = PM[s_idx * 2u];
            const float lg = PM[s_idx * 2u + 1u];
            if (isnan(mg) || isnan(lg)) any_nan_p = true;
            else if (mg > top_p) top_p = mg;
        }
        if (any_nan_p) {
            OUT[(ulong(r) * a.heads + h) * Q4_QSA_D + tid] = bfloat(NAN);
            return;
        }
        float po_p = 0.0f;
        float pm_l_p = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < Q4_QSA_SGS_PER_PART; ++g) {
            const ulong s_idx = at + lp * Q4_QSA_SGS_PER_PART + g;
            const float mg = PM[s_idx * 2u];
            const float lg = PM[s_idx * 2u + 1u];
            const float og = PO[s_idx * Q4_QSA_D + tid];
            if (isnan(og)) {
                OUT[(ulong(r) * a.heads + h) * Q4_QSA_D + tid] = bfloat(NAN);
                return;
            }
            const float mine = (mg == -INFINITY) ? 0.0f : metal::exp(mg - top_p);
            po_p = po_p + (og * mine);
            pm_l_p = pm_l_p + ((mg == -INFINITY) ? 0.0f : (lg * mine));
        }
        part_o[lp] = po_p;
        part_m[lp] = top_p;
        part_l[lp] = pm_l_p;
        if (top_p > top) top = top_p;
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (uint lp = 0u; lp < Q4_QSA_LOGICAL_PARTS; ++lp) {
        const float mk = part_m[lp];
        const float w = (mk == -INFINITY) ? 0.0f : metal::exp(mk - top);
        total = fma(part_l[lp], w, total);
        acc = fma(part_o[lp], w, acc);
    }
    const float ratio = (total > 0.0f) ? (acc / total) : 0.0f;
    if (a.apply_gate != 0u) {
        const float x = float(bfloat(ratio));
        const float g = float(GP[ulong(r) * a.proj_w + h * 512u + Q4_QSA_D + tid]);
        const float e = metal::precise::exp(a.round_mid != 0u ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
        const float res = (a.round_mid != 0u)
            ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
            : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
        OUT[(ulong(r) * a.heads + h) * Q4_QSA_D + tid] = bfloat(res);
    } else {
        OUT[(ulong(r) * a.heads + h) * Q4_QSA_D + tid] = bfloat(ratio);
    }
}
