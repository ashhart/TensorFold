// Xe2 F16/BF16 split-KV FlashAttention decode: subgroup-cooperative lossless online softmax.
#pragma OPENCL FP_CONTRACT OFF

#define XE2_SG 16u
#define TILE_K 16u
#define MAX_HD 256u
#define KV_FMT_F16 0u
#define KV_FMT_BF16 1u

inline float f16_to_f32(ushort h) {
    const uint sign = ((uint)(h & 0x8000u)) << 16u;
    const uint exp = ((uint)h >> 10u) & 0x1fu;
    uint mant = (uint)(h & 0x03ffu);
    if (exp == 0u) {
        if (mant == 0u) return as_float(sign);
        uint e = 113u;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1u;
            e -= 1u;
        }
        return as_float(sign | (e << 23u) | ((mant & 0x03ffu) << 13u));
    }
    if (exp == 31u) {
        if (mant == 0u) return as_float(sign | 0x7f800000u);
        return as_float(sign | 0x7fc00000u | (mant << 13u));
    }
    return as_float(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

inline ushort f32_to_f16(float f) {
    const uint u = as_uint(f);
    const uint sign = (u >> 16u) & 0x8000u;
    const uint exp = (u >> 23u) & 0xffu;
    const uint mant = u & 0x007fffffu;
    if (exp == 0xffu) {
        if (mant == 0u) return (ushort)(sign | 0x7c00u);
        return (ushort)(sign | 0x7e00u | (mant >> 13u));
    }
    const int unbiased = (int)exp - 127;
    if (unbiased > 15) return (ushort)(sign | 0x7c00u);
    if (unbiased >= -14) {
        uint he = (uint)(unbiased + 15);
        const uint rem = mant & 0x00001fffu;
        uint hm = mant >> 13u;
        if (rem > 0x00001000u || (rem == 0x00001000u && (hm & 1u) != 0u)) {
            hm += 1u;
            if (hm == 0x0400u) {
                hm = 0u;
                he += 1u;
                if (he >= 31u) return (ushort)(sign | 0x7c00u);
            }
        }
        return (ushort)(sign | (he << 10u) | hm);
    }
    if (unbiased >= -25) {
        const uint sig = mant | 0x00800000u;
        const uint shift = (uint)(-1 - unbiased);
        uint hm = sig >> shift;
        const uint mask = (1u << shift) - 1u;
        const uint rem = sig & mask;
        const uint half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (hm & 1u) != 0u)) hm += 1u;
        return (ushort)(sign | hm);
    }
    return (ushort)sign;
}

inline float bf16_to_f32(ushort h) { return as_float((uint)h << 16u); }

inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (ushort)((u >> 16u) | 0x0040u);
    u += 0x7fffu + ((u >> 16u) & 1u);
    return (ushort)(u >> 16u);
}

inline float kv_to_f32(ushort h, uint kv_fmt) {
    return (kv_fmt == KV_FMT_F16) ? f16_to_f32(h) : bf16_to_f32(h);
}

inline ushort f32_to_kv(float f, uint kv_fmt) {
    return (kv_fmt == KV_FMT_F16) ? f32_to_f16(f) : f32_to_bf16(f);
}

// NaN-propagating maximum: never drops a NaN score during online softmax.
inline float nan_max(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return fmax(a, b);
}

inline uint key_lo(uint p, uint window) {
    return (window == 0u || p + 1u <= window) ? 0u : (p + 1u - window);
}

// Pass 1: work-group (kv_head, split, row), local (16 * gqa, 1, 1); cooperative 16-key SLM tile.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void b70_flash_attn_partial(
    __global const ushort *q,
    __global const ushort *kc,
    __global const ushort *vc,
    __global float *po,
    __global float *pm,
    __global float *pl,
    uint pos0,
    uint split_kv,
    uint ring,
    uint window,
    uint nkv,
    uint gqa,
    uint head_dim,
    uint max_splits,
    uint kv_fmt,
    float scale) {
    __local ushort k_tile[TILE_K * MAX_HD];
    __local ushort v_tile[TILE_K * MAX_HD];
    const uint hk = get_group_id(0);
    const uint split_idx = get_group_id(1);
    const uint z = get_group_id(2);
    const uint lid = get_local_id(0);
    const uint wg_size = get_local_size(0);
    const uint sg = get_sub_group_id();
    const uint lane = get_sub_group_local_id();
    const uint nq = nkv * gqa;
    const uint h = hk * gqa + sg;
    const uint d_per_lane = head_dim / XE2_SG;
    const uint p = pos0 + z;
    const uint lo = key_lo(p, window) + split_idx * split_kv;
    const uint hi = min(p + 1u, lo + split_kv);
    const ulong slot = ((ulong)z * nq + h) * max_splits + split_idx;
    if (lo >= hi) {
        if (sg < gqa) {
            for (uint i = 0u; i < d_per_lane; i++) {
                po[slot * head_dim + i * XE2_SG + lane] = 0.0f;
            }
            if (lane == 0u) {
                pm[slot] = -INFINITY;
                pl[slot] = 0.0f;
            }
        }
        return;
    }
    float qv[16];
    float ov[16];
    for (uint i = 0u; i < d_per_lane; i++) {
        const ulong q_idx = ((ulong)z * nq + h) * head_dim + i * XE2_SG + lane;
        qv[i] = (sg < gqa) ? kv_to_f32(q[q_idx], kv_fmt) : 0.0f;
        ov[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;
    for (uint t0 = lo; t0 < hi; t0 += TILE_K) {
        const uint tile_len = min(TILE_K, hi - t0);
        const uint total_elems = tile_len * head_dim;
        for (uint idx = lid; idx < total_elems; idx += wg_size) {
            const uint tk = idx / head_dim;
            const uint td = idx % head_dim;
            const uint kpos = t0 + tk;
            const ulong phys = (ring == 0u) ? (ulong)kpos : (ulong)(kpos % ring);
            const ulong kv_off = (phys * nkv + hk) * head_dim + td;
            k_tile[idx] = kc[kv_off];
            v_tile[idx] = vc[kv_off];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < gqa) {
            for (uint tk = 0u; tk < tile_len; tk++) {
                const uint base = tk * head_dim;
                float dot = 0.0f;
                for (uint i = 0u; i < d_per_lane; i++) {
                    dot += qv[i] * kv_to_f32(k_tile[base + i * XE2_SG + lane], kv_fmt);
                }
                const float s = sub_group_reduce_add(dot) * scale;
                const float mn = nan_max(m, s);
                float corr = 1.0f;
                float w = 0.0f;
                if (!(isinf(mn) && mn < 0.0f)) {
                    corr = (isinf(m) && m < 0.0f && !isnan(mn)) ? 0.0f : exp(m - mn);
                    w = exp(s - mn);
                }
                l = l * corr + w;
                for (uint i = 0u; i < d_per_lane; i++) {
                    const float vv = kv_to_f32(v_tile[base + i * XE2_SG + lane], kv_fmt);
                    ov[i] = ov[i] * corr + w * vv;
                }
                m = mn;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (sg < gqa) {
        for (uint i = 0u; i < d_per_lane; i++) {
            po[slot * head_dim + i * XE2_SG + lane] = ov[i];
        }
        if (lane == 0u) {
            pm[slot] = m;
            pl[slot] = l;
        }
    }
}

// Pass 2: work-group (q_head, row, 1), local (16, 1, 1); deterministic split-order FP32 merge.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void b70_flash_attn_merge(
    __global const float *po,
    __global const float *pm,
    __global const float *pl,
    __global ushort *out,
    uint pos0,
    uint split_kv,
    uint window,
    uint nq,
    uint head_dim,
    uint max_splits,
    uint kv_fmt) {
    const uint h = get_group_id(0);
    const uint z = get_group_id(1);
    const uint lane = get_sub_group_local_id();
    const uint d_per_lane = head_dim / XE2_SG;
    const uint p = pos0 + z;
    const uint len = p + 1u - key_lo(p, window);
    const uint nsplits = (len + split_kv - 1u) / split_kv;
    const ulong base = ((ulong)z * nq + h) * max_splits;
    float mx = -INFINITY;
    for (uint c = 0u; c < nsplits; c++) {
        mx = nan_max(mx, pm[base + c]);
    }
    float denom = 0.0f;
    float acc[16];
    for (uint i = 0u; i < d_per_lane; i++) acc[i] = 0.0f;
    for (uint c = 0u; c < nsplits; c++) {
        const float mc = pm[base + c];
        float w = 0.0f;
        if (!(isinf(mx) && mx < 0.0f)) {
            w = (isinf(mc) && mc < 0.0f && !isnan(mx)) ? 0.0f : exp(mc - mx);
        }
        denom += pl[base + c] * w;
        const ulong po_base = (base + c) * head_dim;
        for (uint i = 0u; i < d_per_lane; i++) {
            acc[i] += po[po_base + i * XE2_SG + lane] * w;
        }
    }
    const ulong dst = ((ulong)z * nq + h) * head_dim;
    for (uint i = 0u; i < d_per_lane; i++) {
        out[dst + i * XE2_SG + lane] = f32_to_kv(acc[i] / denom, kv_fmt);
    }
}
