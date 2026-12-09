#include <metal_stdlib>
using namespace metal;

struct Qwen4Exl3Args {
    uint rows;
    uint hidden;
    uint num_experts;
    uint top_k;
    uint moe_inter;
    uint has_shared;
};

// Matches core/exl3_projection.metal::TfExl3Expert (72 bytes).
struct Qwen4Exl3Expert {
    const device uchar* trellis;
    const device ushort* su;
    const device ushort* sv;
    const device half* bias;
    ulong tile_k_stride;
    ulong tile_n_stride;
    uint halves;
    uint codebook;
    uint su_signs;
    uint sv_signs;
    uint has_bias;
    uint reserved;
};

inline float q4_exl3_scale(const device ushort* p, uint i, uint signs) {
    if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
    return float(as_type<half>(p[i]));
}

inline float4 q4_exl3_scale4(const device ushort* p, uint k0, uint signs) {
    if (signs) {
        const uint bits = (uint(p[k0 >> 4]) >> (k0 & 15u)) & 15u;
        return float4(
            (bits & 1u) ? -1.0f : 1.0f,
            (bits & 2u) ? -1.0f : 1.0f,
            (bits & 4u) ? -1.0f : 1.0f,
            (bits & 8u) ? -1.0f : 1.0f
        );
    }
    return float4(*(const device half4*)(p + k0));
}

inline half q4_exl3_val(ushort state, uint codebook) {
    uint x = uint(state) * (codebook == 2u ? 0x83DCD12Du : codebook == 1u ? 0xCBAC1FEDu : 89226354u);
    if (codebook == 2u) {
        const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
        return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
    }
    if (codebook == 0u) x += 64248484u;
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
}

inline uint q4_exl3_word_u16(const device ushort* tile, uint i) {
    return uint(tile[2u * i]) | (uint(tile[2u * i + 1u]) << 16);
}

inline ushort q4_exl3_mapped_u16(const device ushort* tile, uint map) {
    const uint wi = map & 63u;
    const uint off = (map >> 6) & 31u;
    const uint lo = q4_exl3_word_u16(tile, wi);
    const uint hi = q4_exl3_word_u16(tile, map >> 11);
    const uint carry = (hi >> ((32u - off) & 31u)) & (0u - uint(off != 0u));
    return ushort(((lo << off) | carry) >> 16);
}

inline void q4_exl3_hadamard(thread float (&v)[4], uint lane) {
    for (uint d = 1u; d < 32u; d <<= 1) {
        for (uint j = 0u; j < 4u; ++j) {
            const float peer = simd_shuffle_xor(v[j], ushort(d));
            v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
        }
    }
    const float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
    const float e = v[0], f = v[1], g = v[2], h = v[3];
    v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

template <uint CB>
inline half2 q4_exl3_val_h2(uint sa, uint sb) {
    const uint s0 = sa & 0xFFFFu, s1 = sb & 0xFFFFu;
    if constexpr (CB == 2u) {
        const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
        const uint t0 = (x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu);
        const uint t1 = (x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu);
        const uint h0 = (t0 + (t0 << 16)) >> 16, h1 = (t1 + (t1 << 16)) & 0xFFFF0000u;
        return fma(as_type<half2>(0x64006400u | h0 | h1),
                   half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
    } else if constexpr (CB == 1u) {
        const half2 a = as_type<half2>(((s0 * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u);
        const half2 b = as_type<half2>(((s1 * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u);
        return half2(a.x + a.y, b.x + b.y);
    } else {
        const half2 a = as_type<half2>(((s0 * 89226354u + 64248484u) & 0x8FFF8FFFu) ^ 0x3B603B60u);
        const half2 b = as_type<half2>(((s1 * 89226354u + 64248484u) & 0x8FFF8FFFu) ^ 0x3B603B60u);
        return half2(a.x + a.y, b.x + b.y);
    }
}

// Fast 4.0 bpw (halves == 8) tile dot: coalesced uint4 + simd_shuffle, 32-bit shifts, packed half2 decode.
template <uint CB>
inline float q4_exl3_tile_4bpw_t(const device uint* tile, const device half* x_ptr, uint cc, ushort src_cur, ushort src_prev) {
    const float4 fx0 = float4(*(const device half4*)(x_ptr + 0u));
    const float4 fx1 = float4(*(const device half4*)(x_ptr + 4u));
    const float4 fx2 = float4(*(const device half4*)(x_ptr + 8u));
    const float4 fx3 = float4(*(const device half4*)(x_ptr + 12u));
    const uint4 tv = (cc >= 8u) ? *(const device uint4*)(tile + 4u * (cc & 7u)) : uint4(0u);
    const uint w1 = simd_shuffle(tv.x, src_cur);
    const uint w2 = simd_shuffle(tv.y, src_cur);
    const uint w3 = simd_shuffle(tv.z, src_cur);
    const uint w4 = simd_shuffle(tv.w, src_cur);
    const uint w0 = simd_shuffle(tv.w, src_prev);
    const uint p0 = (cc >= 8u) ? w1 : ((w0 << 16) | (w1 >> 16));
    const uint p1 = (cc >= 8u) ? w2 : ((w1 << 16) | (w2 >> 16));
    const uint p2 = (cc >= 8u) ? w3 : ((w2 << 16) | (w3 >> 16));
    const uint p3 = (cc >= 8u) ? w4 : ((w3 << 16) | (w4 >> 16));
    float acc = 0.0f;
    float2 v;
    v = float2(q4_exl3_val_h2<CB>(p0 >> 12, p0 >> 8)); acc = fma(fx0[0], v.x, fma(fx0[1], v.y, acc));
    v = float2(q4_exl3_val_h2<CB>(p0 >> 4,  p0));      acc = fma(fx2[0], v.x, fma(fx2[1], v.y, acc));
    v = float2(q4_exl3_val_h2<CB>(p1 >> 12, p1 >> 8)); acc = fma(fx0[2], v.x, fma(fx0[3], v.y, acc));
    v = float2(q4_exl3_val_h2<CB>(p1 >> 4,  p1));      acc = fma(fx2[2], v.x, fma(fx2[3], v.y, acc));
    v = float2(q4_exl3_val_h2<CB>(p2 >> 12, p2 >> 8)); acc = fma(fx1[0], v.x, fma(fx1[1], v.y, acc));
    v = float2(q4_exl3_val_h2<CB>(p2 >> 4,  p2));      acc = fma(fx3[0], v.x, fma(fx3[1], v.y, acc));
    v = float2(q4_exl3_val_h2<CB>(p3 >> 12, p3 >> 8)); acc = fma(fx1[2], v.x, fma(fx1[3], v.y, acc));
    v = float2(q4_exl3_val_h2<CB>(p3 >> 4,  p3));      acc = fma(fx3[2], v.x, fma(fx3[3], v.y, acc));
    return acc;
}

template <uint CB>
inline float q4_exl3_loop_4bpw(
    const device uchar* col_base, ulong ks, const device half* xr, uint kt0, uint kt1,
    uint cc, ushort src_cur, ushort src_prev
) {
    float acc = 0.0f;
    for (uint kt = kt0; kt < kt1; ++kt) {
        const device uint* tile = reinterpret_cast<const device uint*>(col_base + ulong(kt) * ks);
        acc += q4_exl3_tile_4bpw_t<CB>(tile, xr + (kt << 4), cc, src_cur, src_prev);
    }
    return acc;
}

// Fast 2.5 bpw (halves == 5) tile dot: 4 direct-L1 32-bit loads/col, zero ulong shifts, exact k-order FP32 FMA.
template <uint CB>
inline float q4_exl3_fma2(float acc, half2 xh, uint sa, uint sb) {
    const float2 xf = float2(xh), wf = float2(q4_exl3_val_h2<CB>(sa, sb));
    return fma(xf.y, wf.y, fma(xf.x, wf.x, acc));
}

template <uint CB>
inline float q4_exl3_loop_2p5bpw(
    const device uchar* col_base, ulong ks, const device half* xr, uint kt0, uint kt1,
    uint wi0, uint wi1, uint wi2, uint wi3, uint off, uint rsh
) {
    float acc = 0.0f;
    for (uint kt = kt0; kt < kt1; ++kt) {
        const device uint* tile = reinterpret_cast<const device uint*>(col_base + ulong(kt) * ks);
        const device half2* xp2 = reinterpret_cast<const device half2*>(xr + (kt << 4));
        const uint w0 = tile[wi0], w1 = tile[wi1], w2 = tile[wi2], w3 = tile[wi3];
        const uint v0 = (w0 << off) | (w1 >> rsh), v1 = (w1 << off) | (w2 >> rsh), v2 = (w2 << off) | (w3 >> rsh);
        const uint u1 = (v0 << 20) | (v1 >> 12);
        const uint u2 = v1 << 8, u3 = (v1 << 28) | (v2 >> 4);
        acc = q4_exl3_fma2<CB>(q4_exl3_fma2<CB>(acc, xp2[0], v0 >> 16, v0 >> 13), xp2[1], u1 >> 16, u1 >> 13);
        acc = q4_exl3_fma2<CB>(q4_exl3_fma2<CB>(acc, xp2[2], u2 >> 16, u2 >> 13), xp2[3], u3 >> 16, u3 >> 13);
        acc = q4_exl3_fma2<CB>(q4_exl3_fma2<CB>(acc, xp2[4], v0 >> 11, v0 >> 8), xp2[5], u1 >> 11, u1 >> 8);
        acc = q4_exl3_fma2<CB>(q4_exl3_fma2<CB>(acc, xp2[6], u2 >> 11, u2 >> 8), xp2[7], u3 >> 11, u3 >> 8);
    }
    return acc;
}

template <uint SG_COUNT>
inline void q4_exl3_matmul_ksplit(
    const device half* x_rot, const device Qwen4Exl3Expert* desc, const device int* picks, device float* sums,
    uint k_dim, uint n_dim, uint num_experts, uint pair, uint nb, uint sg, uint lane,
    threadgroup float (&part)[SG_COUNT][32]
) {
    const int expert_i = picks[pair];
    if (expert_i < 0 || uint(expert_i) >= num_experts) {
        if (sg == 0u) sums[ulong(pair) * n_dim + nb + lane] = 0.0f;
        return;
    }
    const device Qwen4Exl3Expert* d = desc + uint(expert_i);
    const device uchar* data = d->trellis;
    const ulong ks = d->tile_k_stride;
    const ulong ns = d->tile_n_stride;
    const uint halves = d->halves;
    const uint codebook = d->codebook;
    const uint cc = lane & 15u;
    const ulong tile_col = ulong(nb >> 4) + ulong(lane >> 4);
    const uint k_tiles = k_dim >> 4;
    const uint k_per = (k_tiles + SG_COUNT - 1u) / SG_COUNT;
    const uint kt0 = sg * k_per;
    const uint kt1 = min(k_tiles, kt0 + k_per);
    const device half* xr = x_rot + ulong(pair) * k_dim;
    float acc = 0.0f;
    const device uchar* col_base = (d->reserved != 0u)
        ? (data + ulong(nb >> 5) * ns + ulong(lane >> 4) * (ks >> 1))
        : (data + tile_col * ns);
    if (halves == 8u && ((ulong(data) | ks | ns) & 15u) == 0u) {
        const ushort src_cur = ushort((lane & 16u) | 8u | (cc & 7u));
        const ushort src_prev = ushort((lane & 16u) | 8u | ((cc + 7u) & 7u));
        if (codebook == 1u) {
            acc = q4_exl3_loop_4bpw<1u>(col_base, ks, xr, kt0, kt1, cc, src_cur, src_prev);
        } else if (codebook == 2u) {
            acc = q4_exl3_loop_4bpw<2u>(col_base, ks, xr, kt0, kt1, cc, src_cur, src_prev);
        } else {
            acc = q4_exl3_loop_4bpw<0u>(col_base, ks, xr, kt0, kt1, cc, src_cur, src_prev);
        }
    } else if (halves == 5u && ((ulong(data) | ks | ns) & 3u) == 0u) {
        const uint base0 = (80u * (cc & 7u) + 10u * (cc >> 3) + 626u) % 640u;
        const uint wi0 = base0 >> 5;
        const uint wi1 = (wi0 + 1u == 20u) ? 0u : (wi0 + 1u);
        const uint wi2 = (wi1 + 1u == 20u) ? 0u : (wi1 + 1u);
        const uint wi3 = (wi2 + 1u == 20u) ? 0u : (wi2 + 1u);
        const uint off = base0 & 31u, rsh = 32u - off;
        if (codebook == 2u) acc = q4_exl3_loop_2p5bpw<2u>(col_base, ks, xr, kt0, kt1, wi0, wi1, wi2, wi3, off, rsh);
        else if (codebook == 1u) acc = q4_exl3_loop_2p5bpw<1u>(col_base, ks, xr, kt0, kt1, wi0, wi1, wi2, wi3, off, rsh);
        else acc = q4_exl3_loop_2p5bpw<0u>(col_base, ks, xr, kt0, kt1, wi0, wi1, wi2, wi3, off, rsh);
    } else {
        const uint ring = 128u * halves;
        uint maps[16];
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint m = (i & 7u) >> 1;
            const uint n = (i & 1u) + 2u * ((i >> 3) & 1u);
            const uint p = (4u * (cc & 7u) + m) * 8u + 4u * (cc >> 3) + n;
            const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1;
            const uint start = (end + ring - 16u) % ring;
            const uint wi = start >> 5;
            const uint off = start & 31u;
            const uint next = wi + 1u == 4u * halves ? 0u : wi + 1u;
            maps[i] = wi | (off << 6) | (next << 11);
        }
        for (uint kt = kt0; kt < kt1; ++kt) {
            const device ushort* tile = reinterpret_cast<const device ushort*>(col_base + ulong(kt) * ks);
            const device half* xp = xr + (kt << 4);
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                const ushort st = q4_exl3_mapped_u16(tile, maps[i]);
                acc = fma(float(xp[i]), float(q4_exl3_val(st, codebook)), acc);
            }
        }
    }
    part[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float total = part[0][lane];
        #pragma unroll
        for (uint s = 1u; s < SG_COUNT; ++s) total += part[s][lane];
        sums[ulong(pair) * n_dim + nb + lane] = total;
    }
}

inline bool q4_route_better(float v, int id, float best_v, int best_id) {
    if (best_id < 0) return id >= 0;
    if (id < 0) return false;
    if (isnan(v)) return !isnan(best_v) || id < best_id;
    if (isnan(best_v)) return false;
    return v > best_v || (v == best_v && id < best_id);
}

// 0. Parallel 32-lane simdgroup top-k router matching q4_route tie-breaking and FP32 softmax bit-for-bit.
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_moe_exl3_route(
    const device bfloat* logits [[buffer(0)]],
    device int* picks [[buffer(1)]],
    device bfloat* weights [[buffer(2)]],
    constant Qwen4Exl3Args& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    const uint row = tg;
    if (row >= a.rows || a.top_k == 0u || a.top_k > 16u || a.num_experts < a.top_k) return;
    const device bfloat* row_logits = logits + ulong(row) * a.num_experts;
    float lv[8];
    bool alive[8];
    const bool cached = a.num_experts <= 256u;
    if (cached) {
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = lane + j * 32u;
            alive[j] = idx < a.num_experts;
            lv[j] = alive[j] ? float(row_logits[idx]) : -INFINITY;
        }
    }
    int out_ids[16];
    float out_vals[16];
    for (uint k = 0u; k < a.top_k; ++k) {
        float best_v = -INFINITY;
        int best_id = -1;
        if (cached) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (!alive[j]) continue;
                const int id = int(lane + j * 32u);
                if (q4_route_better(lv[j], id, best_v, best_id)) {
                    best_v = lv[j];
                    best_id = id;
                }
            }
        } else {
            for (uint idx = lane; idx < a.num_experts; idx += 32u) {
                bool taken = false;
                for (uint prev = 0u; prev < k; ++prev) {
                    if (out_ids[prev] == int(idx)) { taken = true; break; }
                }
                if (taken) continue;
                const float v = float(row_logits[idx]);
                if (q4_route_better(v, int(idx), best_v, best_id)) {
                    best_v = v;
                    best_id = int(idx);
                }
            }
        }
        #pragma unroll
        for (ushort off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int oid = simd_shuffle_xor(best_id, off);
            if (q4_route_better(ov, oid, best_v, best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        out_ids[k] = best_id;
        out_vals[k] = best_v;
        if (cached && best_id >= 0 && (uint(best_id) & 31u) == lane) {
            alive[uint(best_id) >> 5] = false;
        }
    }
    if (lane == 0u) {
        const float hi = out_vals[0];
        float sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
            out_vals[k] = precise::exp(out_vals[k] - hi);
            sum += out_vals[k];
        }
        const ulong base = ulong(row) * a.top_k;
        for (uint k = 0u; k < a.top_k; ++k) {
            picks[base + k] = out_ids[k];
            weights[base + k] = bfloat(out_vals[k] / sum);
        }
    }
}

// 1. Fused gate + up input rotation: 4 SGs (128 threads/TG) read 4 x-blocks per TG (4x fewer TG launches).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_exl3_rot_gu_in(
    const device ushort* x [[buffer(0)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_u [[buffer(2)]],
    const device int* picks [[buffer(3)]],
    device half* x_rot_g [[buffer(4)]],
    device half* x_rot_u [[buffer(5)]],
    constant Qwen4Exl3Args& a [[buffer(6)]],
    const device uint* bucket_pairs [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint dst_slot = tg.y, pairs = a.rows * a.top_k;
    const uint base = (tg.x * 4u + sg) * 128u;
    if (dst_slot >= pairs || base >= a.hidden) return;
    const uint pair = ((a.has_shared & 2u) != 0u) ? bucket_pairs[dst_slot] : dst_slot;
    const int expert_i = picks[pair];
    if (expert_i < 0 || uint(expert_i) >= a.num_experts) return;
    const uint expert = uint(expert_i), row = pair / a.top_k;
    const device Qwen4Exl3Expert* dg = desc_g + expert, *du = desc_u + expert;
    const uint k0 = base + lane * 4u;
    const ushort4 xr = *(const device ushort4*)(x + ulong(row) * a.hidden + k0);
    const float4 xv = float4(
        as_type<float>(uint(xr.x) << 16),
        as_type<float>(uint(xr.y) << 16),
        as_type<float>(uint(xr.z) << 16),
        as_type<float>(uint(xr.w) << 16)
    );
    const float4 sg4 = xv * q4_exl3_scale4(dg->su, k0, dg->su_signs);
    const float4 su4 = xv * q4_exl3_scale4(du->su, k0, du->su_signs);
    float vg[4] = { sg4.x, sg4.y, sg4.z, sg4.w };
    float vu[4] = { su4.x, su4.y, su4.z, su4.w };
    q4_exl3_hadamard(vg, lane);
    q4_exl3_hadamard(vu, lane);
    device half* out_g = x_rot_g + ulong(dst_slot) * a.hidden;
    device half* out_u = x_rot_u + ulong(dst_slot) * a.hidden;
    const float inv_s = 0.08838834764831845f;
    *(device half4*)(out_g + k0) = half4(half(vg[0] * inv_s), half(vg[1] * inv_s), half(vg[2] * inv_s), half(vg[3] * inv_s));
    *(device half4*)(out_u + k0) = half4(half(vu[0] * inv_s), half(vu[1] * inv_s), half(vu[2] * inv_s), half(vu[3] * inv_s));
}

// 1b. Fused rows=1 top-k router + gate/up input rotation: eliminates the 1-TG route dispatch and 1 barrier per layer.
[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_exl3_route_rot_gu_r1(
    const device bfloat* logits [[buffer(0)]],
    const device ushort* x [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(2)]],
    const device Qwen4Exl3Expert* desc_u [[buffer(3)]],
    device int* picks [[buffer(4)]],
    device bfloat* weights [[buffer(5)]],
    device half* x_rot_g [[buffer(6)]],
    device half* x_rot_u [[buffer(7)]],
    constant Qwen4Exl3Args& a [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint slot = tg.y;
    if (slot >= a.top_k || a.top_k == 0u || a.top_k > 16u || a.num_experts > 256u || a.num_experts < a.top_k) return;
    threadgroup int picked;
    threadgroup int tg_ids[16];
    threadgroup float tg_vals[16];
    if (sg == 0u) {
        float lv[8];
        bool alive[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = lane + j * 32u;
            alive[j] = idx < a.num_experts;
            lv[j] = alive[j] ? float(logits[idx]) : -INFINITY;
        }
        const bool write_route = (tg.x == 0u && slot == 0u);
        const uint rounds = write_route ? a.top_k : (slot + 1u);
        int last_id = -1;
        for (uint k = 0u; k < rounds; ++k) {
            float best_v = -INFINITY;
            int best_id = -1;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (!alive[j]) continue;
                const int id = int(lane + j * 32u);
                if (q4_route_better(lv[j], id, best_v, best_id)) { best_v = lv[j]; best_id = id; }
            }
            #pragma unroll
            for (ushort off = 16u; off > 0u; off >>= 1) {
                const float ov = simd_shuffle_xor(best_v, off);
                const int oid = simd_shuffle_xor(best_id, off);
                if (q4_route_better(ov, oid, best_v, best_id)) { best_v = ov; best_id = oid; }
            }
            if (write_route && lane == 0u) { tg_ids[k] = best_id; tg_vals[k] = best_v; }
            if (k == slot) last_id = best_id;
            if (best_id >= 0 && (uint(best_id) & 31u) == lane) alive[uint(best_id) >> 5] = false;
        }
        if (lane == 0u) {
            picked = last_id;
            if (write_route) {
                const float hi = tg_vals[0];
                float sum = 0.0f;
                for (uint k = 0u; k < a.top_k; ++k) { tg_vals[k] = precise::exp(tg_vals[k] - hi); sum += tg_vals[k]; }
                for (uint k = 0u; k < a.top_k; ++k) { picks[k] = tg_ids[k]; weights[k] = bfloat(tg_vals[k] / sum); }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int expert_i = picked;
    if (expert_i < 0 || uint(expert_i) >= a.num_experts) return;
    const uint base = tg.x * 128u;
    const uint k0 = base + lane * 4u;
    const device Qwen4Exl3Expert* d = (sg == 0u ? desc_g : desc_u) + uint(expert_i);
    device half* dst = (sg == 0u ? x_rot_g : x_rot_u) + ulong(slot) * a.hidden;
    const ushort4 xr = *(const device ushort4*)(x + k0);
    const float4 xv = float4(
        as_type<float>(uint(xr.x) << 16),
        as_type<float>(uint(xr.y) << 16),
        as_type<float>(uint(xr.z) << 16),
        as_type<float>(uint(xr.w) << 16)
    );
    const float4 sc = xv * q4_exl3_scale4(d->su, k0, d->su_signs);
    float v[4] = { sc.x, sc.y, sc.z, sc.w };
    q4_exl3_hadamard(v, lane);
    const float inv_s = 0.08838834764831845f;
    *(device half4*)(dst + k0) = half4(half(v[0] * inv_s), half(v[1] * inv_s), half(v[2] * inv_s), half(v[3] * inv_s));
}

// 2. Unified gate + up EXL3 matmul (tg.z = 0 gate, tg.z = 1 up), 8-simdgroup K-split, zero-LUT decode.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_gu_matmul(
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(2)]], const device Qwen4Exl3Expert* desc_u [[buffer(3)]],
    const device int* picks [[buffer(4)]], device float* sums_g [[buffer(5)]], device float* sums_u [[buffer(6)]],
    constant Qwen4Exl3Args& a [[buffer(7)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]
) {
    const uint pairs = a.rows * a.top_k;
    if (tg.y >= pairs) return;
    threadgroup float part[8][32];
    const bool is_up = (tg.z != 0u);
    q4_exl3_matmul_ksplit<8u>(
        is_up ? x_rot_u : x_rot_g, is_up ? desc_u : desc_g, picks, is_up ? sums_u : sums_g,
        a.hidden, a.moe_inter, a.num_experts, tg.y, tg.x * 32u, sg, lane, part
    );
}

// 3. Zero-barrier gate/up rotate_out + SwiGLU + down rotate_in (1 SG/TG on rows=1, 4 SGs/TG on prefill).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_exl3_swiglu_rot_in(
    const device float* sums_g [[buffer(0)]], const device float* sums_u [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(2)]], const device Qwen4Exl3Expert* desc_u [[buffer(3)]],
    const device Qwen4Exl3Expert* desc_d [[buffer(4)]], const device int* picks [[buffer(5)]],
    device half* act_rot [[buffer(6)]], constant Qwen4Exl3Args& a [[buffer(7)]],
    const device uint* bucket_pairs [[buffer(8)]],
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint slot = tg.y, pairs = a.rows * a.top_k;
    const uint base = (tg.x * sgs + sg) * 128u;
    if (slot >= pairs || base >= a.moe_inter) return;
    const uint pair = ((a.has_shared & 2u) != 0u) ? bucket_pairs[slot] : slot;
    const int expert_i = picks[pair];
    if (expert_i < 0 || uint(expert_i) >= a.num_experts) return;
    const uint expert = uint(expert_i);
    const device Qwen4Exl3Expert* dg = desc_g + expert;
    const device Qwen4Exl3Expert* du = desc_u + expert;
    const device Qwen4Exl3Expert* dd = desc_d + expert;
    const device float* pg = sums_g + ulong(slot) * a.moe_inter;
    const device float* pu = sums_u + ulong(slot) * a.moe_inter;
    const uint k0 = base + lane * 4u;
    const float4 pg4 = *(const device float4*)(pg + k0);
    const float4 pu4 = *(const device float4*)(pu + k0);
    float vg[4] = { pg4.x, pg4.y, pg4.z, pg4.w };
    float vu[4] = { pu4.x, pu4.y, pu4.z, pu4.w };
    q4_exl3_hadamard(vg, lane);
    q4_exl3_hadamard(vu, lane);
    const float4 svg = q4_exl3_scale4(dg->sv, k0, dg->sv_signs);
    const float4 svu = q4_exl3_scale4(du->sv, k0, du->sv_signs);
    const float4 sud = q4_exl3_scale4(dd->su, k0, dd->su_signs);
    const float4 bg = dg->has_bias ? float4(*(const device half4*)(dg->bias + k0)) : float4(0.0f);
    const float4 bu = du->has_bias ? float4(*(const device half4*)(du->bias + k0)) : float4(0.0f);
    const float inv_s = 0.08838834764831845f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float og = (vg[j] * inv_s) * svg[j] + bg[j];
        const float ou = (vu[j] * inv_s) * svu[j] + bu[j];
        const float gv = float(bfloat(og)), uv = float(bfloat(ou));
        const float e = exp(-abs(gv));
        const float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
        vg[j] = float(bfloat(silu * uv)) * sud[j];
    }
    q4_exl3_hadamard(vg, lane);
    device half* dst = act_rot + ulong(slot) * a.moe_inter;
    *(device half4*)(dst + k0) = half4(half(vg[0] * inv_s), half(vg[1] * inv_s), half(vg[2] * inv_s), half(vg[3] * inv_s));
}

// 4. Down projection EXL3 matmul, 4-simdgroup K-split, zero-LUT decode.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_exl3_down_matmul(
    const device half* act_rot [[buffer(0)]],
    const device Qwen4Exl3Expert* desc_d [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    device float* sums_d [[buffer(3)]],
    constant Qwen4Exl3Args& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint pairs = a.rows * a.top_k;
    if (tg.y >= pairs) return;
    threadgroup float part[4][32];
    q4_exl3_matmul_ksplit<4u>(act_rot, desc_d, picks, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.y, tg.x * 32u, sg, lane, part);
}

// 5. Parallel 8-SG down rotate_out + BF16 weighted top-k combine + sigmoid-gated shared expert add into final BF16 y.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_rot_out_combine(
    const device float* sums_d [[buffer(0)]], const device Qwen4Exl3Expert* desc_d [[buffer(1)]],
    const device int* picks [[buffer(2)]], const device bfloat* weights [[buffer(3)]],
    const device bfloat* shared_out [[buffer(4)]], const device bfloat* shared_gate [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant Qwen4Exl3Args& a [[buffer(7)]],
    const device uint* pair_to_slot [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row = tg.y;
    if (row >= a.rows) return;
    const uint base = tg.x * 128u;
    const ulong pair_base = ulong(row) * a.top_k;
    threadgroup float slot_vals[8][128];
    const uint chunks = (a.top_k + 7u) >> 3;
    float4 acc_hi = float4(0.0f);
    const uint k0 = base + lane * 4u;
    for (uint ch = 0u; ch < chunks; ++ch) {
        const uint s = ch * 8u + sg;
        if (s < a.top_k) {
            const ulong pair = pair_base + s;
            const int expert_i = picks[pair];
            if (expert_i >= 0 && uint(expert_i) < a.num_experts) {
                const device Qwen4Exl3Expert* dd = desc_d + uint(expert_i);
                const ulong src_slot = ((a.has_shared & 2u) != 0u) ? ulong(pair_to_slot[pair]) : pair;
                const device float* sr = sums_d + src_slot * a.hidden;
                const float4 sr4 = *(const device float4*)(sr + k0);
                float v[4] = { sr4.x, sr4.y, sr4.z, sr4.w };
                q4_exl3_hadamard(v, lane);
                const float w = float(weights[pair]);
                const float4 sv4 = q4_exl3_scale4(dd->sv, k0, dd->sv_signs);
                const float4 bd4 = dd->has_bias ? float4(*(const device half4*)(dd->bias + k0)) : float4(0.0f);
                const float inv_s = 0.08838834764831845f;
                float4 out4;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const float val = (v[j] * inv_s) * sv4[j] + bd4[j];
                    out4[j] = float(bfloat(float(bfloat(val)) * w));
                }
                *(threadgroup float4*)(&slot_vals[sg][lane * 4u]) = out4;
            } else {
                *(threadgroup float4*)(&slot_vals[sg][lane * 4u]) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const uint take = min(8u, a.top_k - ch * 8u);
            float4 acc = (ch == 0u) ? float4(0.0f) : acc_hi;
            for (uint i = 0u; i < take; ++i) acc += *(const threadgroup float4*)(&slot_vals[i][tid * 4u]);
            acc_hi = acc;
        }
        if (ch + 1u < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32u) {
        device bfloat* yr = out + ulong(row) * a.hidden + base + tid * 4u;
        if ((a.has_shared & 1u) != 0u) {
            const float g = float(bfloat(1.0f / (1.0f + precise::exp(-float(shared_gate[row])))));
            const bfloat4 sh4 = *(const device bfloat4*)(shared_out + ulong(row) * a.hidden + base + tid * 4u);
            bfloat4 res;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const bfloat gated = bfloat(float(sh4[j]) * g);
                res[j] = bfloat(float(bfloat(acc_hi[j])) + float(gated));
            }
            *(device bfloat4*)yr = res;
        } else {
            *(device bfloat4*)yr = bfloat4(bfloat(acc_hi.x), bfloat(acc_hi.y), bfloat(acc_hi.z), bfloat(acc_hi.w));
        }
    }
}
