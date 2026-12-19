#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint Q4_SF_FAULT_EXPERT_OOB = 1u << 0;
constant constexpr uint Q4_SF_FAULT_DUP_EXPERT = 1u << 1;
constant constexpr uint Q4_SF_FAULT_NONFINITE = 1u << 2;
constant constexpr uint Q4_SF_FAULT_BAD_SHAPE = 1u << 3;
constant constexpr uint Q4_SF_FAULT_PLAN_OVERFLOW = 1u << 4;
constant constexpr uint Q4_SF_MAX_TOPK = 32u;
constant constexpr uint Q4_SF_PREFILL_PAIRS = 4u;

struct Qwen4SfTile {
    uint expert_id;
    uint bucket_begin;
    uint pair_count;
    uint tile_index_in_expert;
};

struct Qwen4SfExpertDesc {
    const device uchar* gate_w;
    const device uchar* gate_s;
    const device uchar* up_w;
    const device uchar* up_s;
    const device uchar* down_w;
    const device uchar* down_s;
    float gate_s2;
    float up_s2;
    float down_s2;
    uint scale_flags;
};

struct Qwen4SfPlanArgs {
    uint num_tokens;
    uint top_k;
    uint num_experts;
    uint tile_pairs;
    uint max_tiles;
    uint pad0;
};

struct Qwen4SfExpertArgs {
    uint num_tokens;
    uint top_k;
    uint num_experts;
    uint hidden;
    uint moe_inter;
    uint max_tiles;
};

struct Qwen4SfCombineArgs {
    uint num_tokens;
    uint top_k;
    uint num_experts;
    uint hidden;
    uint has_shared;
    uint pad0;
};

inline void q4_sf_set_fault(device atomic_uint* status, uint bit) {
    atomic_fetch_or_explicit(status, bit, memory_order_relaxed);
}

inline float q4_sf_simd_sum32(float v) {
    #pragma unroll
    for (ushort off = 16u; off > 0u; off >>= 1) {
        v = v + simd_shuffle_xor(v, off);
    }
    return v;
}

inline uint q4_sf_simd_or32(uint v) {
    #pragma unroll
    for (ushort off = 1u; off < 32u; off <<= 1) {
        v = v | simd_shuffle_xor(v, off);
    }
    return v;
}

inline float q4_sf_decode_e2m1(uint nib) {
    const uint mag = nib & 7u;
    float v = 0.0f;
    if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else if (mag == 7u) v = 6.0f;
    return ((nib & 8u) != 0u) ? as_type<float>(as_type<uint>(v) | 0x80000000u) : v;
}

inline bool q4_sf_e4m3_finite(uchar code) {
    return (uint(code) & 0x7Fu) != 0x7Fu;
}

inline float q4_sf_decode_e4m3(uchar code) {
    const uint c = uint(code);
    const uint sign = (c & 0x80u) << 24u;
    const uint exp = (c >> 3u) & 0x0Fu;
    const uint mant = c & 0x07u;
    if (exp == 15u && mant == 7u) return as_type<float>(0x7FC00000u);
    if (exp == 0u) {
        if (mant == 0u) return as_type<float>(sign);
        const float mag = float(mant) * (1.0f / 512.0f);
        return as_type<float>(as_type<uint>(mag) | sign);
    }
    const uint bits = sign | ((exp + 120u) << 23u) | (mant << 20u);
    return as_type<float>(bits);
}

inline float q4_sf_read_f32_le(const device uchar* p, ulong off) {
    const uint b0 = uint(p[off]);
    const uint b1 = uint(p[off + 1u]);
    const uint b2 = uint(p[off + 2u]);
    const uint b3 = uint(p[off + 3u]);
    return as_type<float>(b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u));
}

inline float q4_sf_read_bf16_le(const device uchar* p, ulong off) {
    const uint b0 = uint(p[off]);
    const uint b1 = uint(p[off + 1u]);
    return as_type<float>((b0 | (b1 << 8u)) << 16u);
}

inline float q4_sf_read_fp8_scale(const device uchar* p, ulong idx, bool is_bf16) {
    return is_bf16 ? q4_sf_read_bf16_le(p, idx * 2u) : q4_sf_read_f32_le(p, idx * 4u);
}

inline bfloat q4_sf_swiglu_bf16(float gsum, float usum, thread uint& nf) {
    if (!isfinite(gsum) || !isfinite(usum)) {
        nf = 1u;
        return bfloat(0.0f);
    }
    const float gv = float(bfloat(gsum));
    const float uv = float(bfloat(usum));
    const float silu = float(bfloat(gv / (1.0f + exp(-gv))));
    const float prod = silu * uv;
    if (!isfinite(prod)) nf = 1u;
    return bfloat(prod);
}

// Deterministic CSR expert-grouped routing plan matching host Plan.build order.
[[kernel, max_total_threads_per_threadgroup(32)]] void q4_sf_plan(
    const device uint* picks [[buffer(0)]],
    const device float* weights [[buffer(1)]],
    device uint* expert_offsets [[buffer(2)]],
    device uint* bucket_tokens [[buffer(3)]],
    device uint* bucket_pairs [[buffer(4)]],
    device float* bucket_weights [[buffer(5)]],
    device Qwen4SfTile* tiles [[buffer(6)]],
    device uint* active_experts [[buffer(7)]],
    device uint* plan_counts [[buffer(8)]],
    device atomic_uint* status [[buffer(9)]],
    constant Qwen4SfPlanArgs& a [[buffer(10)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid != 0u) return;
    atomic_store_explicit(status, 0u, memory_order_relaxed);
    plan_counts[0] = 0u;
    plan_counts[1] = 0u;
    if (a.num_tokens == 0u || a.top_k == 0u || a.num_experts == 0u ||
        a.top_k > a.num_experts || a.top_k > Q4_SF_MAX_TOPK || a.tile_pairs == 0u ||
        ulong(a.num_tokens) * a.top_k > 0xFFFFFFFFul) {
        q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    for (uint e = 0u; e <= a.num_experts; ++e) {
        expert_offsets[e] = 0u;
    }
    for (uint tok = 0u; tok < a.num_tokens; ++tok) {
        const ulong row_base = ulong(tok) * a.top_k;
        for (uint s = 0u; s < a.top_k; ++s) {
            const uint eid = picks[row_base + s];
            if (eid >= a.num_experts) {
                q4_sf_set_fault(status, Q4_SF_FAULT_EXPERT_OOB);
                return;
            }
            const float w = weights[row_base + s];
            if (!isfinite(w)) {
                q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
                return;
            }
            for (uint prev = 0u; prev < s; ++prev) {
                if (picks[row_base + prev] == eid) {
                    q4_sf_set_fault(status, Q4_SF_FAULT_DUP_EXPERT);
                    return;
                }
            }
            expert_offsets[eid + 1u] += 1u;
        }
    }
    uint running = 0u;
    uint active_n = 0u;
    uint tile_n = 0u;
    for (uint e = 0u; e < a.num_experts; ++e) {
        const uint c = expert_offsets[e + 1u];
        expert_offsets[e] = running;
        running += c;
        if (c > 0u) {
            active_experts[active_n] = e;
            active_n += 1u;
            uint local_off = 0u;
            uint et = 0u;
            while (local_off < c) {
                const uint take = min(a.tile_pairs, c - local_off);
                if (tile_n >= a.max_tiles) {
                    q4_sf_set_fault(status, Q4_SF_FAULT_PLAN_OVERFLOW);
                    return;
                }
                tiles[tile_n].expert_id = e;
                tiles[tile_n].bucket_begin = expert_offsets[e] + local_off;
                tiles[tile_n].pair_count = take;
                tiles[tile_n].tile_index_in_expert = et;
                tile_n += 1u;
                et += 1u;
                local_off += take;
            }
        }
    }
    expert_offsets[a.num_experts] = running;
    for (uint tok = 0u; tok < a.num_tokens; ++tok) {
        const uint base_pair = tok * a.top_k;
        for (uint s = 0u; s < a.top_k; ++s) {
            const uint pair_idx = base_pair + s;
            const uint eid = picks[pair_idx];
            const uint dst = expert_offsets[eid];
            expert_offsets[eid] = dst + 1u;
            bucket_tokens[dst] = tok;
            bucket_pairs[dst] = pair_idx;
            bucket_weights[dst] = weights[pair_idx];
        }
    }
    for (uint e = a.num_experts; e > 0u; --e) {
        expert_offsets[e] = expert_offsets[e - 1u];
    }
    expert_offsets[0] = 0u;
    plan_counts[0] = active_n;
    plan_counts[1] = tile_n;
}

// ModelOpt NVFP4 (g16) fused gate+up+SwiGLU for 1-pair decode tiles over zero-copy mmap experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sf_nvfp4_gu_decode(
    const device bfloat* x [[buffer(0)]],
    const device Qwen4SfExpertDesc* experts [[buffer(1)]],
    const device Qwen4SfTile* tiles [[buffer(2)]],
    const device uint* bucket_tokens [[buffer(3)]],
    const device uint* bucket_pairs [[buffer(4)]],
    const device uint* plan_counts [[buffer(5)]],
    device bfloat* act [[buffer(6)]],
    device atomic_uint* status [[buffer(7)]],
    constant Qwen4SfExpertArgs& a [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = gid.y;
    const uint col = gid.x * 4u + sg;
    if (tile_idx >= min(plan_counts[1], a.max_tiles) || col >= a.moe_inter) return;
    const Qwen4SfTile t = tiles[tile_idx];
    const ulong total_pairs = ulong(a.num_tokens) * a.top_k;
    if (t.expert_id >= a.num_experts || t.pair_count != 1u || (a.hidden & 31u) != 0u ||
        ulong(t.bucket_begin) + t.pair_count > total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    const uint tok = bucket_tokens[t.bucket_begin];
    const uint pair_idx = bucket_pairs[t.bucket_begin];
    if (tok >= a.num_tokens || ulong(pair_idx) >= total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    const Qwen4SfExpertDesc desc = experts[t.expert_id];
    const ulong packed_cols = ulong(a.hidden >> 1u);
    const ulong scale_cols = ulong(a.hidden >> 4u);
    const device uchar* gw = desc.gate_w + ulong(col) * packed_cols;
    const device uchar* gs = desc.gate_s + ulong(col) * scale_cols;
    const device uchar* uw = desc.up_w + ulong(col) * packed_cols;
    const device uchar* us = desc.up_s + ulong(col) * scale_cols;
    const device bfloat* xr = x + ulong(tok) * a.hidden;
    float ga = 0.0f;
    float ua = 0.0f;
    uint nf = (!isfinite(desc.gate_s2) || desc.gate_s2 <= 0.0f || !isfinite(desc.up_s2) || desc.up_s2 <= 0.0f) ? 1u : 0u;
    for (uint base = 0u; base < a.hidden; base += 32u) {
        const uint k = base + lane;
        const uint byte_i = k >> 1u;
        const uint shift = (lane & 1u) * 4u;
        const uint scale_i = k >> 4u;
        const uchar gsc = gs[scale_i];
        const uchar usc = us[scale_i];
        if (!q4_sf_e4m3_finite(gsc) || !q4_sf_e4m3_finite(usc)) nf = 1u;
        const float xv = float(xr[k]);
        if (!isfinite(xv)) nf = 1u;
        const float g_val = (q4_sf_decode_e2m1((uint(gw[byte_i]) >> shift) & 0x0Fu) * q4_sf_decode_e4m3(gsc)) * desc.gate_s2;
        const float u_val = (q4_sf_decode_e2m1((uint(uw[byte_i]) >> shift) & 0x0Fu) * q4_sf_decode_e4m3(usc)) * desc.up_s2;
        if (!isfinite(g_val) || !isfinite(u_val)) nf = 1u;
        ga = ga + (g_val * xv);
        ua = ua + (u_val * xv);
    }
    const float gsum = q4_sf_simd_sum32(ga);
    const float usum = q4_sf_simd_sum32(ua);
    uint any_nf = q4_sf_simd_or32(nf);
    if (lane == 0u) {
        const bfloat res = q4_sf_swiglu_bf16(gsum, usum, any_nf);
        act[ulong(pair_idx) * a.moe_inter + col] = res;
        if (any_nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
    }
}

// ModelOpt NVFP4 (g16) down_proj for 1-pair decode tiles over zero-copy mmap experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sf_nvfp4_down_decode(
    const device bfloat* act [[buffer(0)]],
    const device Qwen4SfExpertDesc* experts [[buffer(1)]],
    const device Qwen4SfTile* tiles [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    const device uint* plan_counts [[buffer(4)]],
    device float* pair_out [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]],
    constant Qwen4SfExpertArgs& a [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = gid.y;
    const uint col = gid.x * 4u + sg;
    if (tile_idx >= min(plan_counts[1], a.max_tiles) || col >= a.hidden) return;
    const Qwen4SfTile t = tiles[tile_idx];
    const ulong total_pairs = ulong(a.num_tokens) * a.top_k;
    if (t.expert_id >= a.num_experts || t.pair_count != 1u || (a.moe_inter & 31u) != 0u ||
        ulong(t.bucket_begin) + t.pair_count > total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    const uint pair_idx = bucket_pairs[t.bucket_begin];
    if (ulong(pair_idx) >= total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    const Qwen4SfExpertDesc desc = experts[t.expert_id];
    const ulong packed_cols = ulong(a.moe_inter >> 1u);
    const ulong scale_cols = ulong(a.moe_inter >> 4u);
    const device uchar* dw = desc.down_w + ulong(col) * packed_cols;
    const device uchar* ds = desc.down_s + ulong(col) * scale_cols;
    const device bfloat* ar = act + ulong(pair_idx) * a.moe_inter;
    float acc = 0.0f;
    uint nf = (!isfinite(desc.down_s2) || desc.down_s2 <= 0.0f) ? 1u : 0u;
    for (uint base = 0u; base < a.moe_inter; base += 32u) {
        const uint k = base + lane;
        const uint byte_i = k >> 1u;
        const uint shift = (lane & 1u) * 4u;
        const uint scale_i = k >> 4u;
        const uchar dsc = ds[scale_i];
        if (!q4_sf_e4m3_finite(dsc)) nf = 1u;
        const float av = float(ar[k]);
        if (!isfinite(av)) nf = 1u;
        const float d_val = (q4_sf_decode_e2m1((uint(dw[byte_i]) >> shift) & 0x0Fu) * q4_sf_decode_e4m3(dsc)) * desc.down_s2;
        if (!isfinite(d_val)) nf = 1u;
        acc = acc + (d_val * av);
    }
    const float sum = q4_sf_simd_sum32(acc);
    uint any_nf = q4_sf_simd_or32(nf);
    if (lane == 0u) {
        if (!isfinite(sum)) any_nf = 1u;
        pair_out[ulong(pair_idx) * a.hidden + col] = sum;
        if (any_nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
    }
}

// ModelOpt NVFP4 (g16) 4-pair grouped prefill gate+up+SwiGLU (0-ULP identical to decode).
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sf_nvfp4_gu_prefill(
    const device bfloat* x [[buffer(0)]],
    const device Qwen4SfExpertDesc* experts [[buffer(1)]],
    const device Qwen4SfTile* tiles [[buffer(2)]],
    const device uint* bucket_tokens [[buffer(3)]],
    const device uint* bucket_pairs [[buffer(4)]],
    const device uint* plan_counts [[buffer(5)]],
    device bfloat* act [[buffer(6)]],
    device atomic_uint* status [[buffer(7)]],
    constant Qwen4SfExpertArgs& a [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = gid.y;
    const uint col = gid.x * 4u + sg;
    if (tile_idx >= min(plan_counts[1], a.max_tiles) || col >= a.moe_inter) return;
    const Qwen4SfTile t = tiles[tile_idx];
    const ulong total_pairs = ulong(a.num_tokens) * a.top_k;
    if (t.expert_id >= a.num_experts || t.pair_count == 0u || t.pair_count > Q4_SF_PREFILL_PAIRS ||
        (a.hidden & 31u) != 0u || ulong(t.bucket_begin) + t.pair_count > total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    uint toks[Q4_SF_PREFILL_PAIRS];
    uint pairs[Q4_SF_PREFILL_PAIRS];
    for (uint p = 0u; p < t.pair_count; ++p) {
        toks[p] = bucket_tokens[t.bucket_begin + p];
        pairs[p] = bucket_pairs[t.bucket_begin + p];
        if (toks[p] >= a.num_tokens || ulong(pairs[p]) >= total_pairs) {
            if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
            return;
        }
    }
    const Qwen4SfExpertDesc desc = experts[t.expert_id];
    const ulong packed_cols = ulong(a.hidden >> 1u);
    const ulong scale_cols = ulong(a.hidden >> 4u);
    const device uchar* gw = desc.gate_w + ulong(col) * packed_cols;
    const device uchar* gs = desc.gate_s + ulong(col) * scale_cols;
    const device uchar* uw = desc.up_w + ulong(col) * packed_cols;
    const device uchar* us = desc.up_s + ulong(col) * scale_cols;
    float ga[Q4_SF_PREFILL_PAIRS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ua[Q4_SF_PREFILL_PAIRS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint nf = (!isfinite(desc.gate_s2) || desc.gate_s2 <= 0.0f || !isfinite(desc.up_s2) || desc.up_s2 <= 0.0f) ? 1u : 0u;
    for (uint base = 0u; base < a.hidden; base += 32u) {
        const uint k = base + lane;
        const uint byte_i = k >> 1u;
        const uint shift = (lane & 1u) * 4u;
        const uint scale_i = k >> 4u;
        const uchar gsc = gs[scale_i];
        const uchar usc = us[scale_i];
        if (!q4_sf_e4m3_finite(gsc) || !q4_sf_e4m3_finite(usc)) nf = 1u;
        const float g_val = (q4_sf_decode_e2m1((uint(gw[byte_i]) >> shift) & 0x0Fu) * q4_sf_decode_e4m3(gsc)) * desc.gate_s2;
        const float u_val = (q4_sf_decode_e2m1((uint(uw[byte_i]) >> shift) & 0x0Fu) * q4_sf_decode_e4m3(usc)) * desc.up_s2;
        if (!isfinite(g_val) || !isfinite(u_val)) nf = 1u;
        for (uint p = 0u; p < t.pair_count; ++p) {
            const float xv = float(x[ulong(toks[p]) * a.hidden + k]);
            if (!isfinite(xv)) nf = 1u;
            ga[p] = ga[p] + (g_val * xv);
            ua[p] = ua[p] + (u_val * xv);
        }
    }
    uint any_nf = q4_sf_simd_or32(nf);
    for (uint p = 0u; p < t.pair_count; ++p) {
        const float gsum = q4_sf_simd_sum32(ga[p]);
        const float usum = q4_sf_simd_sum32(ua[p]);
        if (lane == 0u) {
            act[ulong(pairs[p]) * a.moe_inter + col] = q4_sf_swiglu_bf16(gsum, usum, any_nf);
        }
    }
    if (lane == 0u && any_nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
}

// ModelOpt NVFP4 (g16) 4-pair grouped prefill down_proj (0-ULP identical to decode).
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sf_nvfp4_down_prefill(
    const device bfloat* act [[buffer(0)]],
    const device Qwen4SfExpertDesc* experts [[buffer(1)]],
    const device Qwen4SfTile* tiles [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    const device uint* plan_counts [[buffer(4)]],
    device float* pair_out [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]],
    constant Qwen4SfExpertArgs& a [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = gid.y;
    const uint col = gid.x * 4u + sg;
    if (tile_idx >= min(plan_counts[1], a.max_tiles) || col >= a.hidden) return;
    const Qwen4SfTile t = tiles[tile_idx];
    const ulong total_pairs = ulong(a.num_tokens) * a.top_k;
    if (t.expert_id >= a.num_experts || t.pair_count == 0u || t.pair_count > Q4_SF_PREFILL_PAIRS ||
        (a.moe_inter & 31u) != 0u || ulong(t.bucket_begin) + t.pair_count > total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    uint pairs[Q4_SF_PREFILL_PAIRS];
    for (uint p = 0u; p < t.pair_count; ++p) {
        pairs[p] = bucket_pairs[t.bucket_begin + p];
        if (ulong(pairs[p]) >= total_pairs) {
            if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
            return;
        }
    }
    const Qwen4SfExpertDesc desc = experts[t.expert_id];
    const ulong packed_cols = ulong(a.moe_inter >> 1u);
    const ulong scale_cols = ulong(a.moe_inter >> 4u);
    const device uchar* dw = desc.down_w + ulong(col) * packed_cols;
    const device uchar* ds = desc.down_s + ulong(col) * scale_cols;
    float acc[Q4_SF_PREFILL_PAIRS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint nf = (!isfinite(desc.down_s2) || desc.down_s2 <= 0.0f) ? 1u : 0u;
    for (uint base = 0u; base < a.moe_inter; base += 32u) {
        const uint k = base + lane;
        const uint byte_i = k >> 1u;
        const uint shift = (lane & 1u) * 4u;
        const uint scale_i = k >> 4u;
        const uchar dsc = ds[scale_i];
        if (!q4_sf_e4m3_finite(dsc)) nf = 1u;
        const float d_val = (q4_sf_decode_e2m1((uint(dw[byte_i]) >> shift) & 0x0Fu) * q4_sf_decode_e4m3(dsc)) * desc.down_s2;
        if (!isfinite(d_val)) nf = 1u;
        for (uint p = 0u; p < t.pair_count; ++p) {
            const float av = float(act[ulong(pairs[p]) * a.moe_inter + k]);
            if (!isfinite(av)) nf = 1u;
            acc[p] = acc[p] + (d_val * av);
        }
    }
    uint any_nf = q4_sf_simd_or32(nf);
    for (uint p = 0u; p < t.pair_count; ++p) {
        const float sum = q4_sf_simd_sum32(acc[p]);
        if (lane == 0u) {
            if (!isfinite(sum)) any_nf = 1u;
            pair_out[ulong(pairs[p]) * a.hidden + col] = sum;
        }
    }
    if (lane == 0u && any_nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
}

// Canonical ascending expert_id weighted combine (+ optional gated shared expert) into BF16.
[[kernel, max_total_threads_per_threadgroup(256)]] void q4_sf_combine(
    const device float* pair_out [[buffer(0)]],
    const device uint* picks [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    const device bfloat* shared_out [[buffer(3)]],
    const device float* shared_scales [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]],
    constant Qwen4SfCombineArgs& a [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint tok = gid.y;
    if (tok >= a.num_tokens || col >= a.hidden) return;
    if (a.top_k == 0u || a.top_k > Q4_SF_MAX_TOPK) {
        q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    uint eids[Q4_SF_MAX_TOPK];
    uint p_idx[Q4_SF_MAX_TOPK];
    float wts[Q4_SF_MAX_TOPK];
    const uint base = tok * a.top_k;
    for (uint s = 0u; s < a.top_k; ++s) {
        const uint eid = picks[base + s];
        const float wt = weights[base + s];
        if (eid >= a.num_experts) {
            q4_sf_set_fault(status, Q4_SF_FAULT_EXPERT_OOB);
            return;
        }
        uint pos = s;
        while (pos > 0u && eids[pos - 1u] > eid) {
            eids[pos] = eids[pos - 1u];
            p_idx[pos] = p_idx[pos - 1u];
            wts[pos] = wts[pos - 1u];
            pos -= 1u;
        }
        eids[pos] = eid;
        p_idx[pos] = base + s;
        wts[pos] = wt;
    }
    float acc = 0.0f;
    uint nf = 0u;
    for (uint s = 0u; s < a.top_k; ++s) {
        const float v = pair_out[ulong(p_idx[s]) * a.hidden + col];
        const float w = wts[s];
        if (!isfinite(v) || !isfinite(w)) nf = 1u;
        acc = acc + (w * v);
    }
    if (a.has_shared != 0u) {
        const float sv = float(shared_out[ulong(tok) * a.hidden + col]);
        const float sc = shared_scales[tok];
        if (!isfinite(sv) || !isfinite(sc)) nf = 1u;
        acc = acc + (sc * sv);
    }
    if (!isfinite(acc)) nf = 1u;
    out[ulong(tok) * a.hidden + col] = bfloat(acc);
    if (nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
}
