// Metal 4 NAX direct-L1 compact-TG bucketed EXL3 MoE matmul (4/5/8 bpw mcg/mul1, 1KB/512B m1 + bucketed m8/m16/p32/p64).
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4Exl3NaxArgs {
    uint rows;
    uint hidden;
    uint num_experts;
    uint top_k;
    uint moe_inter;
    uint use_buckets;
};

struct Qwen4Exl3NaxExpert {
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

struct Qwen4Exl3Bucket {
    uint expert;
    uint offset;
    uint count;
    uint pad;
};

// Groups active (row, slot) pairs by expert id into <=8-row NAX buckets using a parallel 256-thread prefix scan.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_bucket(
    const device int* picks [[buffer(0)]],
    device Qwen4Exl3Bucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* bucket_count [[buffer(3)]],
    device uint* pair_to_slot [[buffer(4)]],
    constant Qwen4Exl3NaxArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint sg_cnt[8];
    threadgroup uint sg_bkt[8];
    const uint ne = min(a.num_experts, 512u);
    const uint pairs = a.rows * a.top_k;
    for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += 256u) {
        const int e = picks[p];
        if (e >= 0 && uint(e) < ne) atomic_fetch_add_explicit(&counts[uint(e)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint e0 = tid, e1 = tid + 256u;
    const uint c0 = e0 < ne ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
    const uint c1 = e1 < ne ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
    const uint c_sum = c0 + c1;
    const bool use_p64 = (a.rows >= 3072u) || (a.rows >= 1024u && a.num_experts <= 256u);
    const uint bmax = use_p64 ? 64u : ((a.rows >= 32u) ? 32u : ((a.rows > 8u) ? 16u : 8u));
    const uint bsh = use_p64 ? 6u : ((a.rows >= 32u) ? 5u : ((a.rows > 8u) ? 4u : 3u));
    const uint nb0 = (c0 + bmax - 1u) >> bsh, nb1 = (c1 + bmax - 1u) >> bsh;
    const uint nb_sum = nb0 + nb1;
    const uint pc = simd_prefix_exclusive_sum(c_sum);
    const uint pb = simd_prefix_exclusive_sum(nb_sum);
    if (lane == 31u) { sg_cnt[sg] = pc + c_sum; sg_bkt[sg] = pb + nb_sum; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        const uint tc = sg_cnt[lane], tb = sg_bkt[lane];
        sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
        const uint pb_sg = simd_prefix_exclusive_sum(tb);
        sg_bkt[lane] = pb_sg;
        if (lane == 7u) bucket_count[0] = pb_sg + tb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint off0 = sg_cnt[sg] + pc;
    const uint bo0 = sg_bkt[sg] + pb;
    if (e0 < ne) {
        atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
        uint rem = c0, cur = off0, bi = bo0;
        while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { e0, cur, take, 0u }; cur += take; rem -= take; }
    }
    if (e1 < ne) {
        const uint off1 = off0 + c0;
        atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
        uint rem = c1, cur = off1, bi = bo0 + nb0;
        while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { e1, cur, take, 0u }; cur += take; rem -= take; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += 256u) {
        const int e = picks[p];
        if (e >= 0 && uint(e) < ne) {
            const uint slot = atomic_fetch_add_explicit(&cursors[uint(e)], 1u, memory_order_relaxed);
            bucket_pairs[slot] = p;
            pair_to_slot[p] = slot;
        }
    }
}

inline bool q4_nax_route_better(float v, int id, float best_v, int best_id) {
    if (best_id < 0) return id >= 0;
    if (id < 0) return false;
    if (isnan(v)) return !isnan(best_v) || id < best_id;
    if (isnan(best_v)) return false;
    return v > best_v || (v == best_v && id < best_id);
}

// Fused 1-TG 256-thread router + NAX expert bucketer for rows<=16, num_experts<=256, top_k<=8 (0-ULP softmax parity).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_route_bucket(
    const device bfloat* logits [[buffer(0)]],
    device int* picks [[buffer(1)]],
    device bfloat* weights [[buffer(2)]],
    device Qwen4Exl3Bucket* buckets [[buffer(3)]],
    device uint* bucket_pairs [[buffer(4)]],
    device uint* bucket_count [[buffer(5)]],
    constant Qwen4Exl3NaxArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint cursors[256];
    threadgroup int tg_picks[128];
    threadgroup uint sg_cnt[8], sg_bkt[8];
    const uint ne = min(a.num_experts, 256u);
    if (tid < ne) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.top_k > 0u && a.top_k <= 8u && ne >= a.top_k) {
        for (uint row = sg; row < a.rows; row += 8u) {
            const device bfloat* row_logits = logits + ulong(row) * a.num_experts;
            float lv[8];
            bool alive[8];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                const uint idx = lane + j * 32u;
                alive[j] = idx < ne;
                lv[j] = alive[j] ? float(row_logits[idx]) : -INFINITY;
            }
            int out_ids[8];
            float out_vals[8];
            for (uint k = 0u; k < a.top_k; ++k) {
                float best_v = -INFINITY;
                int best_id = -1;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (!alive[j]) continue;
                    const int id = int(lane + j * 32u);
                    if (q4_nax_route_better(lv[j], id, best_v, best_id)) { best_v = lv[j]; best_id = id; }
                }
                #pragma unroll
                for (ushort off = 16u; off > 0u; off >>= 1) {
                    const float ov = simd_shuffle_xor(best_v, off);
                    const int oid = simd_shuffle_xor(best_id, off);
                    if (q4_nax_route_better(ov, oid, best_v, best_id)) { best_v = ov; best_id = oid; }
                }
                out_ids[k] = best_id;
                out_vals[k] = best_v;
                if (best_id >= 0 && (uint(best_id) & 31u) == lane) alive[uint(best_id) >> 5] = false;
            }
            if (lane == 0u) {
                const float hi = out_vals[0];
                float sum = 0.0f;
                for (uint k = 0u; k < a.top_k; ++k) { out_vals[k] = precise::exp(out_vals[k] - hi); sum += out_vals[k]; }
                const uint base = row * a.top_k;
                for (uint k = 0u; k < a.top_k; ++k) {
                    const int id = out_ids[k];
                    picks[base + k] = id;
                    weights[base + k] = bfloat(out_vals[k] / sum);
                    tg_picks[base + k] = id;
                    if (id >= 0 && uint(id) < ne) atomic_fetch_add_explicit(&counts[uint(id)], 1u, memory_order_relaxed);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool use_p64 = (a.rows >= 3072u) || (a.rows >= 1024u && a.num_experts <= 256u);
    const uint bmax = use_p64 ? 64u : ((a.rows >= 32u) ? 32u : ((a.rows > 8u) ? 16u : 8u));
    const uint bsh = use_p64 ? 6u : ((a.rows >= 32u) ? 5u : ((a.rows > 8u) ? 4u : 3u));
    const uint c0 = tid < ne ? atomic_load_explicit(&counts[tid], memory_order_relaxed) : 0u;
    const uint nb0 = (c0 + bmax - 1u) >> bsh;
    const uint pc = simd_prefix_exclusive_sum(c0);
    const uint pb = simd_prefix_exclusive_sum(nb0);
    if (lane == 31u) { sg_cnt[sg] = pc + c0; sg_bkt[sg] = pb + nb0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 8u) {
        const uint tc = sg_cnt[lane], tb = sg_bkt[lane];
        sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
        const uint pb_sg = simd_prefix_exclusive_sum(tb);
        sg_bkt[lane] = pb_sg;
        if (lane == 7u) bucket_count[0] = pb_sg + tb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < ne && c0 > 0u) {
        const uint off0 = sg_cnt[sg] + pc;
        atomic_store_explicit(&cursors[tid], off0, memory_order_relaxed);
        uint rem = c0, cur = off0, bi = sg_bkt[sg] + pb;
        while (rem > 0u) { const uint take = min(rem, bmax); buckets[bi++] = { tid, cur, take, 0u }; cur += take; rem -= take; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint pairs = a.rows * a.top_k;
    if (tid < pairs) {
        const int e = tg_picks[tid];
        if (e >= 0 && uint(e) < ne) {
            const uint slot = atomic_fetch_add_explicit(&cursors[uint(e)], 1u, memory_order_relaxed);
            bucket_pairs[slot] = tid;
        }
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 q4_nax_frag_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline half q4_nax_mcg_half(uint s) {
    const uint x = ((s * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 p = as_type<half2>(x);
    return p.x + p.y;
}

inline half2 q4_nax_mul1_h2(uint s0, uint s1) {
    const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
    const ushort2 t0 = as_type<ushort2>((x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu));
    const ushort2 t1 = as_type<ushort2>((x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu));
    return fma(as_type<half2>(ushort2(0x6400u | (t0.x + t0.y), 0x6400u | (t1.x + t1.y))),
               half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}

// Direct-L1 minimal-register 3.0 bpw (halves=6, 24 uint32/tile, 192B pair) NAX fragment decode (for m16 & prefill).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_3bpw_dev(
    const device uint* t0,
    ushort j0, ushort j1, ushort s, ushort rs, bool odd,
    thread R& right
) {
    const device uint* t1 = t0 + 24u;
    auto pair = [&](uint sa, uint sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    auto decode_one = [&](const device uint* tile, uint base) {
        const uint a0 = tile[j0], a1 = tile[j1], a2 = odd ? 0u : tile[j1 + 1u];
        const uint hi = (a0 << s) | (a1 >> rs), lo = (a1 << s) | (a2 >> rs);
        half2 h;
        h = pair(hi >> 16, uint(ushort(hi >> 13)));                                              right[base + 0u] = h.x; right[base + 1u] = h.y;
        h = pair(uint(ushort(hi >> 4)), uint(ushort(hi >> 1)));                                   right[base + 4u] = h.x; right[base + 5u] = h.y;
        h = pair(uint(ushort((hi << 8) | (lo >> 24))), uint(ushort((hi << 11) | (lo >> 21))));   right[base + 2u] = h.x; right[base + 3u] = h.y;
        h = pair(uint(ushort(lo >> 12)), uint(ushort(lo >> 9)));                                  right[base + 6u] = h.x; right[base + 7u] = h.y;
    };
    decode_one(t0, 0u);
    decode_one(t1, 8u);
}

// Direct-L1 32-bit 4.0 bpw NAX fragment decode (zero ulong shifts, zero TG-SRAM, zero inner barriers).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_4bpw_dev(
    const device uint* t0,
    uint s0, uint s1, uint s2, uint sl,
    thread R& right
) {
    const device uint* t1 = t0 + 32u;
    const uint a0 = t0[s0];
    const uint2 a12 = *(const device uint2*)(t0 + s1);
    const uint a1 = a12.x, a2 = a12.y;
    const uint b0 = t1[s0];
    const uint2 b12 = *(const device uint2*)(t1 + s1);
    const uint b1 = b12.x, b2 = b12.y;
    (void)s2;
    const uint sh_a = sl + 4u, sh_b = 28u - sl, sh_c = sl + 8u, sh_d = 24u - sl;
    const uint sh_e = 12u - sl, sh_f = 8u - sl;
    auto pair = [&](uint sa, uint sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    half2 h;
    h = pair(uint(ushort((a0 << sh_a) | (a1 >> sh_b))), uint(ushort((a0 << sh_c) | (a1 >> sh_d)))); right[0] = h.x; right[1] = h.y;
    h = pair(uint(ushort(a1 >> sh_e)), uint(ushort(a1 >> sh_f)));                                   right[4] = h.x; right[5] = h.y;
    h = pair(uint(ushort((a1 << sh_a) | (a2 >> sh_b))), uint(ushort((a1 << sh_c) | (a2 >> sh_d)))); right[2] = h.x; right[3] = h.y;
    h = pair(uint(ushort(a2 >> sh_e)), uint(ushort(a2 >> sh_f)));                                   right[6] = h.x; right[7] = h.y;
    h = pair(uint(ushort((b0 << sh_a) | (b1 >> sh_b))), uint(ushort((b0 << sh_c) | (b1 >> sh_d)))); right[8] = h.x; right[9] = h.y;
    h = pair(uint(ushort(b1 >> sh_e)), uint(ushort(b1 >> sh_f)));                                   right[12] = h.x; right[13] = h.y;
    h = pair(uint(ushort((b1 << sh_a) | (b2 >> sh_b))), uint(ushort((b1 << sh_c) | (b2 >> sh_d)))); right[10] = h.x; right[11] = h.y;
    h = pair(uint(ushort(b2 >> sh_e)), uint(ushort(b2 >> sh_f)));                                   right[14] = h.x; right[15] = h.y;
}

// Direct-L1 branchless 5.0 bpw (halves=10, 40 uint32/tile, 320B pair) NAX fragment decode (zero divergence, zero TG-SRAM).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_5bpw_dev(
    const device uint* t0,
    uint i0, uint i1, uint sh, uint rsh, uint cm,
    thread R& right
) {
    const device uint* t1 = t0 + 40u;
    auto pair = [&](uint sa, uint sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    auto decode_one = [&](const device uint* tile, uint base) {
        const uint a0 = tile[i0];
        const uint a1 = tile[i1];
        const uint a2 = tile[i1 + 1u];
        const uint a3 = tile[i1 + 2u];
        const uint v0 = (a0 << sh) | ((a1 >> rsh) & cm);
        const uint v1 = (a1 << sh) | ((a2 >> rsh) & cm);
        const uint v2 = (a2 << sh) | ((a3 >> rsh) & cm);
        const uint v3 = a3 << sh;
        half2 h;
        h = pair(uint(ushort((v0 << 5) | (v1 >> 27))), uint(ushort((v0 << 10) | (v1 >> 22)))); right[base + 0u] = h.x; right[base + 1u] = h.y;
        h = pair(uint(ushort(v1 >> 7)), uint(ushort(v1 >> 2)));                                right[base + 4u] = h.x; right[base + 5u] = h.y;
        h = pair(uint(ushort((v1 << 13) | (v2 >> 19))), uint(ushort(v2 >> 14)));               right[base + 2u] = h.x; right[base + 3u] = h.y;
        h = pair(uint(ushort((v2 << 1) | (v3 >> 31))), uint(ushort((v2 << 6) | (v3 >> 26))));  right[base + 6u] = h.x; right[base + 7u] = h.y;
    };
    decode_one(t0, 0u);
    decode_one(t1, 8u);
}

// Direct-L1 branchless byte-aligned 8.0 bpw NAX fragment decode (simd_shuffle prev word, zero divergence).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_8bpw_dev(
    const device uint* t0,
    uint w0,
    bool hi,
    ushort wm_src,
    thread R& right
) {
    const device uint* t1 = t0 + 64u;
    const uint sh = hi ? 0u : 16u;
    auto pair = [&](uint sa, uint sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    auto decode_one = [&](const device uint* tile, uint base) {
        const uint4 v = *(const device uint4*)(tile + w0);
        const uint wm = simd_shuffle(v.w, wm_src);
        const uint a0 = hi ? (v.x >> 8) : ((wm << 8) | (v.x >> 24));
        const uint a1 = hi ? (v.y >> 8) : ((v.x << 8) | (v.y >> 24));
        const uint a2 = hi ? (v.z >> 8) : ((v.y << 8) | (v.z >> 24));
        const uint a3 = hi ? (v.w >> 8) : ((v.z << 8) | (v.w >> 24));
        half2 h;
        h = pair(uint(ushort(a0)), uint(ushort(v.x >> sh))); right[base + 0u] = h.x; right[base + 1u] = h.y;
        h = pair(uint(ushort(a1)), uint(ushort(v.y >> sh))); right[base + 4u] = h.x; right[base + 5u] = h.y;
        h = pair(uint(ushort(a2)), uint(ushort(v.z >> sh))); right[base + 2u] = h.x; right[base + 3u] = h.y;
        h = pair(uint(ushort(a3)), uint(ushort(v.w >> sh))); right[base + 6u] = h.x; right[base + 7u] = h.y;
    };
    decode_one(t0, 0u);
    decode_one(t1, 8u);
}

template <bool IS_MCG, uint BPW, uint SK, uint MAX_M>
inline void q4_nax_moe_impl(
    const device half* X, const device Qwen4Exl3NaxExpert* desc, const device int* picks,
    const device Qwen4Exl3Bucket* buckets, const device uint* bucket_pairs, const device uint* bucket_count,
    device half* sums, uint k_dim, uint n_dim, uint num_experts, uint tg_x, uint tg_y,
    ushort sg, ushort lane, threadgroup float* part
) {
    constexpr bool BUCKETED = (MAX_M > 1u);
    uint expert = 0u, b_off = 0u, count = 1u;
    if constexpr (BUCKETED) {
        if (tg_y >= bucket_count[0]) return;
        const Qwen4Exl3Bucket b = buckets[tg_y];
        expert = b.expert; b_off = b.offset; count = b.count;
    } else {
        const int e = picks[tg_y];
        if (e < 0 || uint(e) >= num_experts) {
            if (sg == 0u) sums[ulong(tg_y) * n_dim + 32u * tg_x + lane] = half(0.0);
            return;
        }
        expert = uint(e);
    }
    constexpr uint TILE_B = (BPW == 8u) ? 512u : ((BPW == 5u) ? 320u : ((BPW == 3u) ? 192u : 256u));
    const device Qwen4Exl3NaxExpert* d = desc + expert;
    const uint w0 = 32u * tg_x, k_tiles = k_dim >> 4;
    const uint kt0 = (k_tiles * uint(sg)) / SK, kt1 = (k_tiles * (uint(sg) + 1u)) / SK, steps = kt1 - kt0;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
    const uint sl = uint(lane) & 8u, w0_8 = 8u * hy + 4u * (uint(lane) & 1u);
    const bool hi_8 = (sl != 0u);
    const uint idx8_p = ((w0_8 >> 2) + 15u) & 15u;
    const ushort wm8_src = ushort(((idx8_p & 8u) << 1) | (idx8_p & 7u));
    const uint odd_5 = uint(lane) & 1u, w5 = 5u * hy;
    const uint i0_5 = odd_5 ? (w5 + 1u) : ((w5 == 0u) ? 39u : (w5 - 1u));
    const uint i1_5 = w5 + (odd_5 ? 2u : 0u);
    const uint sh_5 = (odd_5 ? 16u : 0u) + (hi_8 ? 10u : 0u);
    const uint rsh_5 = (32u - sh_5) & 31u, cm_5 = (sh_5 != 0u) ? 0xFFFFFFFFu : 0u;
    const bool odd_3 = (odd_5 != 0u);
    const uint w3 = 3u * hy;
    const ushort j0_3 = ushort(odd_3 ? (w3 + 1u) : ((w3 == 0u) ? 23u : (w3 - 1u)));
    const ushort j1_3 = ushort(odd_3 ? (w3 + 2u) : w3);
    const ushort s_3 = ushort((odd_3 ? 3u : 19u) + (hi_8 ? 6u : 0u));
    const ushort rs_3 = ushort(32u - uint(s_3));
    const device uchar* r0 = d->trellis + ulong(tg_x) * d->tile_n_stride + ulong(kt0) * ulong(TILE_B);
    constexpr bool HAS_HI = (MAX_M > 8u);
    const bool live0 = BUCKETED ? (hy < count) : (hy == 0u);
    const bool live1 = HAS_HI && ((hy + 8u) < count);
    const uint pair_id = BUCKETED ? bucket_pairs[b_off + (live0 ? hy : 0u)] : tg_y;
    const uint pair_id1 = HAS_HI ? bucket_pairs[b_off + (live1 ? (hy + 8u) : 0u)] : 0u;
    const device half* x0 = X + ulong(pair_id) * k_dim + hx + 16u * kt0;
    const device half* x1 = X + ulong(pair_id1) * k_dim + hx + 16u * kt0;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    if constexpr (!HAS_HI) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }
    for (uint step = 0u; step < steps; ++step) {
        const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
        x0 += 16u;
        if constexpr (HAS_HI) {
            const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0));
            x1 += 16u;
            left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        }
        if constexpr (BPW == 8u) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
        else if constexpr (BPW == 5u) q4_nax_decode_5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), i0_5, i1_5, sh_5, rsh_5, cm_5, right);
        else if constexpr (BPW == 3u) q4_nax_decode_3bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), j0_3, j1_3, s_3, rs_3, odd_3, right);
        else q4_nax_decode_4bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
        r0 += TILE_B;
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        op.run(left, right, acc);
    }
    if (live0) {
        const uint b = (uint(sg) * MAX_M + hy) * 32u + hx;
        for (short e = 0; e < 4; ++e) {
            part[b + uint(e)] = acc[e];
            part[b + 16u + uint(e)] = acc[8 + e];
        }
    }
    if constexpr (HAS_HI) if (live1) {
        const uint b1 = (uint(sg) * MAX_M + hy + 8u) * 32u + hx;
        for (short e = 0; e < 4; ++e) {
            part[b1 + uint(e)] = acc[4 + e];
            part[b1 + 16u + uint(e)] = acc[12 + e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (BUCKETED) {
        for (uint r = uint(sg); r < count; r += SK) {
            float v = part[r * 32u + lane];
            #pragma unroll
            for (uint o = 1u; o < SK; ++o) v += part[(o * MAX_M + r) * 32u + lane];
            sums[ulong(bucket_pairs[b_off + r]) * n_dim + w0 + lane] = half(v);
        }
    } else if (sg == 0u) {
        float v = part[lane];
        #pragma unroll
        for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
        sums[ulong(tg_y) * n_dim + w0 + lane] = half(v);
    }
}

#define Q4_NAX_GU_KERNEL(NAME, IS_MCG, BPW_V, SK_V, NT_V, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(NT_V)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device Qwen4Exl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device half* sums_g [[buffer(8)]], device half* sums_u [[buffer(9)]], \
    constant Qwen4Exl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    if (tg.z == 0u) q4_nax_moe_impl<IS_MCG, BPW_V, SK_V, MAX_M>(x_rot_g, desc_g, picks, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.x, tg.y, sg, lane, part); \
    else q4_nax_moe_impl<IS_MCG, BPW_V, SK_V, MAX_M>(x_rot_u, desc_u, picks, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.x, tg.y, sg, lane, part); \
}

#define Q4_NAX_DOWN_KERNEL(NAME, IS_MCG, BPW_V, SK_V, NT_V, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(NT_V)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device Qwen4Exl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device half* sums_d [[buffer(6)]], constant Qwen4Exl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    q4_nax_moe_impl<IS_MCG, BPW_V, SK_V, MAX_M>(act_rot, desc_d, picks, buckets, bucket_pairs, bucket_count, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.x, tg.y, sg, lane, part); \
}

Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mcg, true, 4u, 8u, 256, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mcg, true, 4u, 8u, 256, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mcg, true, 4u, 8u, 256, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mcg, true, 4u, 4u, 128, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mcg, true, 4u, 4u, 128, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mcg, true, 4u, 4u, 128, 16u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1, false, 4u, 8u, 256, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1, false, 4u, 8u, 256, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mul1, false, 4u, 8u, 256, 16u, 4096u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1_sk4, false, 4u, 4u, 128, 1u, 128u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1_sk4, false, 4u, 4u, 128, 8u, 1024u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mul1_sk4, false, 4u, 4u, 128, 16u, 2048u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1, false, 4u, 4u, 128, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1, false, 4u, 4u, 128, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mul1, false, 4u, 4u, 128, 16u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1_5bpw, false, 5u, 8u, 256, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1_5bpw, false, 5u, 8u, 256, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mul1_5bpw, false, 5u, 8u, 256, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1_5bpw, false, 5u, 4u, 128, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1_5bpw, false, 5u, 4u, 128, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mul1_5bpw, false, 5u, 4u, 128, 16u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1_8bpw, false, 8u, 8u, 256, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1_8bpw, false, 8u, 8u, 256, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mul1_8bpw, false, 8u, 8u, 256, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1_8bpw, false, 8u, 4u, 128, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1_8bpw, false, 8u, 4u, 128, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mul1_8bpw, false, 8u, 4u, 128, 16u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1_3bpw, false, 3u, 8u, 256, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1_3bpw, false, 3u, 8u, 256, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mul1_3bpw, false, 3u, 8u, 256, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1_3bpw, false, 3u, 4u, 128, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1_3bpw, false, 3u, 4u, 128, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mul1_3bpw, false, 3u, 4u, 128, 16u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mcg_3bpw, true, 3u, 8u, 256, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mcg_3bpw, true, 3u, 8u, 256, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mcg_3bpw, true, 3u, 8u, 256, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mcg_3bpw, true, 3u, 4u, 128, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mcg_3bpw, true, 3u, 4u, 128, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mcg_3bpw, true, 3u, 4u, 128, 16u, 2048u)
// Prefill grouped EXL3 NAX matmul (IS_P64: bmax=64 double-buffered Xs[2][64][36]; else bmax=32 Xs[32][20]).
template <bool IS_MCG, uint BPW, bool IS_P64>
static inline void q4_nax_moe_prefill_impl(
    const device half* X, const device Qwen4Exl3NaxExpert* desc, const device Qwen4Exl3Bucket* buckets,
    const device uint* bucket_pairs, const device uint* bucket_count, device half* sums,
    uint k_dim, uint n_dim, uint tg_x, uint tg_y, ushort sg, ushort lane, uint tid, threadgroup half* Xs
) {
    (void)bucket_pairs;
    if (tg_y >= bucket_count[0]) return;
    const uint tile_n = tg_x * 4u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < n_dim;
    const Qwen4Exl3Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count;
    constexpr uint TILE_B = (BPW == 8u) ? 512u : ((BPW == 5u) ? 320u : ((BPW == 3u) ? 192u : 256u));
    constexpr uint XLD = 36u;
    const device Qwen4Exl3NaxExpert* d = desc + b.expert;
    const uint k_tiles = k_dim >> 4;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
    const uint sl = uint(lane) & 8u, w0_8 = 8u * hy + 4u * (uint(lane) & 1u);
    const bool hi_8 = (sl != 0u);
    const uint idx8_p = ((w0_8 >> 2) + 15u) & 15u;
    const ushort wm8_src = ushort(((idx8_p & 8u) << 1) | (idx8_p & 7u));
    const uint odd_5 = uint(lane) & 1u, w5 = 5u * hy;
    const uint i0_5 = odd_5 ? (w5 + 1u) : ((w5 == 0u) ? 39u : (w5 - 1u));
    const uint i1_5 = w5 + (odd_5 ? 2u : 0u);
    const uint sh_5 = (odd_5 ? 16u : 0u) + (hi_8 ? 10u : 0u);
    const uint rsh_5 = (32u - sh_5) & 31u, cm_5 = (sh_5 != 0u) ? 0xFFFFFFFFu : 0u;
    const bool odd_3 = (odd_5 != 0u);
    const uint w3 = 3u * hy;
    const ushort j0_3 = ushort(odd_3 ? (w3 + 1u) : ((w3 == 0u) ? 23u : (w3 - 1u)));
    const ushort j1_3 = ushort(odd_3 ? (w3 + 2u) : w3);
    const ushort s_3 = ushort((odd_3 ? 3u : 19u) + (hi_8 ? 6u : 0u));
    const ushort rs_3 = ushort(32u - uint(s_3));
    const device uchar* r0 = active_sg ? (d->trellis + ulong(tile_n) * d->tile_n_stride) : d->trellis;
    const bool has_m1 = count > 16u, has_m2 = IS_P64 && (count > 32u), has_m3 = IS_P64 && (count > 48u);

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; if constexpr (IS_P64) { acc2[e] = 0.0f; acc3[e] = 0.0f; } }

    auto run_m = [&](threadgroup half* Xb, uint mb, uint bk_off, thread decltype(acc0)& cc) {
        const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + bk_off + hx);
        const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + bk_off + hx);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, cc);
    };

    if constexpr (IS_P64) {
        const uint load_r0 = tid >> 2, load_r1 = load_r0 + 32u, load_c = (tid & 3u) << 3;
        const bool load_ok0 = load_r0 < count, load_ok1 = load_r1 < count;
        const device half* x_base0 = X + ulong(b_off + (load_ok0 ? load_r0 : 0u)) * k_dim + load_c;
        const device half* x_base1 = X + ulong(b_off + (load_ok1 ? load_r1 : 0u)) * k_dim + load_c;
        auto load_x = [&](threadgroup half* Xb, uint step) {
            const uint k0 = step * 16u;
            const bool has_s1 = (step + 1u) < k_tiles;
            *(threadgroup half4*)(Xb + load_r0 * XLD + load_c) = load_ok0 ? *(const device half4*)(x_base0 + k0) : half4(half(0.0));
            *(threadgroup half4*)(Xb + load_r0 * XLD + load_c + 4u) = (load_ok0 && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base0 + k0 + 4u) : half4(half(0.0));
            if (has_m2) {
                *(threadgroup half4*)(Xb + load_r1 * XLD + load_c) = load_ok1 ? *(const device half4*)(x_base1 + k0) : half4(half(0.0));
                *(threadgroup half4*)(Xb + load_r1 * XLD + load_c + 4u) = (load_ok1 && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base1 + k0 + 4u) : half4(half(0.0));
            }
        };
        if (k_tiles > 0u) load_x(Xs, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < k_tiles; step += 2u) {
            const uint cur = (step >> 1) & 1u, nxt = cur ^ 1u;
            const bool has_s1 = (step + 1u) < k_tiles, has_next = (step + 2u) < k_tiles;
            threadgroup half* Xcur = Xs + cur * (64u * XLD);
            if (has_next) load_x(Xs + nxt * (64u * XLD), step + 2u);
            if (active_sg) {
                #pragma unroll
                for (uint sub = 0u; sub < 2u; ++sub) {
                    if (sub == 1u && !has_s1) break;
                    if constexpr (BPW == 8u) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
                    else if constexpr (BPW == 5u) q4_nax_decode_5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), i0_5, i1_5, sh_5, rsh_5, cm_5, right);
                    else if constexpr (BPW == 3u) q4_nax_decode_3bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), j0_3, j1_3, s_3, rs_3, odd_3, right);
                    else q4_nax_decode_4bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
                    r0 += TILE_B;
                    run_m(Xcur, 0u, sub * 16u, acc0);
                    if (has_m1) run_m(Xcur, 16u, sub * 16u, acc1);
                    if (has_m2) run_m(Xcur, 32u, sub * 16u, acc2);
                    if (has_m3) run_m(Xcur, 48u, sub * 16u, acc3);
                }
            }
            if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint load_r = tid >> 2, load_c = (tid & 3u) << 3;
        const bool load_ok = load_r < count;
        const device half* x_base = X + ulong(b_off + (load_ok ? load_r : 0u)) * k_dim + load_c;
        auto load_x32 = [&](threadgroup half* Xb, uint step) {
            const uint k0 = step * 16u;
            const bool has_s1 = (step + 1u) < k_tiles;
            *(threadgroup half4*)(Xb + load_r * XLD + load_c) = load_ok ? *(const device half4*)(x_base + k0) : half4(half(0.0));
            *(threadgroup half4*)(Xb + load_r * XLD + load_c + 4u) = (load_ok && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base + k0 + 4u) : half4(half(0.0));
        };
        if (k_tiles > 0u) load_x32(Xs, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < k_tiles; step += 2u) {
            const uint cur = (step >> 1) & 1u, nxt = cur ^ 1u;
            const bool has_s1 = (step + 1u) < k_tiles, has_next = (step + 2u) < k_tiles;
            threadgroup half* Xcur = Xs + cur * (32u * XLD);
            if (has_next) load_x32(Xs + nxt * (32u * XLD), step + 2u);
            if (active_sg) {
                #pragma unroll
                for (uint sub = 0u; sub < 2u; ++sub) {
                    if (sub == 1u && !has_s1) break;
                    if constexpr (BPW == 8u) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
                    else if constexpr (BPW == 5u) q4_nax_decode_5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), i0_5, i1_5, sh_5, rsh_5, cm_5, right);
                    else if constexpr (BPW == 3u) q4_nax_decode_3bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), j0_3, j1_3, s_3, rs_3, odd_3, right);
                    else q4_nax_decode_4bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
                    r0 += TILE_B;
                    run_m(Xcur, 0u, sub * 16u, acc0);
                    if (has_m1) run_m(Xcur, 16u, sub * 16u, acc1);
                }
            }
            if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (!active_sg) return;
    auto store_pair = [&](uint row_in_b, const thread decltype(acc0)& cc, short lo_base, short hi_base) {
        if (row_in_b >= count) return;
        device half* out = sums + ulong(b_off + row_in_b) * n_dim + w0 + hx;
        *(device half4*)out = half4(half(cc[lo_base]), half(cc[lo_base + 1]), half(cc[lo_base + 2]), half(cc[lo_base + 3]));
        *(device half4*)(out + 16u) = half4(half(cc[hi_base]), half(cc[hi_base + 1]), half(cc[hi_base + 2]), half(cc[hi_base + 3]));
    };
    store_pair(hy, acc0, 0, 8); store_pair(hy + 8u, acc0, 4, 12);
    if (has_m1) { store_pair(hy + 16u, acc1, 0, 8); store_pair(hy + 24u, acc1, 4, 12); }
    if constexpr (IS_P64) {
        if (has_m2) { store_pair(hy + 32u, acc2, 0, 8); store_pair(hy + 40u, acc2, 4, 12); }
        if (has_m3) { store_pair(hy + 48u, acc3, 0, 8); store_pair(hy + 56u, acc3, 4, 12); }
    }
}

#define Q4_NAX_GU_P_KERNEL(NAME, IS_MCG, BPW_V, IS_P64, XS_N) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device Qwen4Exl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device half* sums_g [[buffer(8)]], device half* sums_u [[buffer(9)]], constant Qwen4Exl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    (void)picks; threadgroup half Xs[XS_N]; \
    if (tg.z == 0u) q4_nax_moe_prefill_impl<IS_MCG, BPW_V, IS_P64>(x_rot_g, desc_g, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
    else q4_nax_moe_prefill_impl<IS_MCG, BPW_V, IS_P64>(x_rot_u, desc_u, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
}

#define Q4_NAX_DOWN_P_KERNEL(NAME, IS_MCG, BPW_V, IS_P64, XS_N) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device Qwen4Exl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device half* sums_d [[buffer(6)]], constant Qwen4Exl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    (void)picks; threadgroup half Xs[XS_N]; \
    q4_nax_moe_prefill_impl<IS_MCG, BPW_V, IS_P64>(act_rot, desc_d, buckets, bucket_pairs, bucket_count, sums_d, a.moe_inter, a.hidden, tg.x, tg.y, sg, lane, tid, Xs); \
}

Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mcg, true, 4u, false, 2u * 32u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mcg, true, 4u, false, 2u * 32u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1, false, 4u, false, 2u * 32u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mul1, false, 4u, false, 2u * 32u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_5bpw, false, 5u, false, 2u * 32u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mul1_5bpw, false, 5u, false, 2u * 32u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_8bpw, false, 8u, false, 2u * 32u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mul1_8bpw, false, 8u, false, 2u * 32u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mcg, true, 4u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mcg, true, 4u, true, 2u * 64u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1, false, 4u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mul1, false, 4u, true, 2u * 64u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_5bpw, false, 5u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mul1_5bpw, false, 5u, true, 2u * 64u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_8bpw, false, 8u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mul1_8bpw, false, 8u, true, 2u * 64u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_3bpw, false, 3u, false, 2u * 32u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mul1_3bpw, false, 3u, false, 2u * 32u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_3bpw, false, 3u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mul1_3bpw, false, 3u, true, 2u * 64u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mcg_3bpw, true, 3u, false, 2u * 32u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mcg_3bpw, true, 3u, false, 2u * 32u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mcg_3bpw, true, 3u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mcg_3bpw, true, 3u, true, 2u * 64u * 36u)

inline float q4_nax_su_scale(const device ushort* p, uint i, uint signs) {
    if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
    return float(as_type<half>(p[i]));
}

inline void q4_nax_hadamard128(thread float (&v)[4], ushort lane) {
    #pragma unroll
    for (ushort d = 1u; d < 32u; d <<= 1) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float peer = simd_shuffle_xor(v[j], d);
            v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
        }
    }
    const float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
    const float e = v[0], f = v[1], g = v[2], h = v[3];
    v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// Fused raw-BF16 load + per-expert su sign + 128-pt Hadamard + grouped EXL3 NAX matmul (eliminates rot_gu_in DRAM round-trip).
template <bool IS_MCG, uint BPW, bool IS_P64>
static inline void q4_nax_moe_prefill_gu_fused_impl(
    const device ushort* x_raw, const device Qwen4Exl3NaxExpert* desc, const device Qwen4Exl3Bucket* buckets,
    const device uint* bucket_pairs, const device uint* bucket_count, device half* sums,
    uint k_dim, uint n_dim, uint top_k, uint tg_x, uint tg_y, ushort sg, ushort lane, uint tid,
    threadgroup half* Xs, threadgroup uint* row_ids
) {
    if (tg_y >= bucket_count[0]) return;
    const uint tile_n = tg_x * 4u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < n_dim;
    const Qwen4Exl3Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count;
    const uint pad_count = (count + 15u) & ~15u;
    if (tid < count) row_ids[tid] = bucket_pairs[b_off + tid] / top_k;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint TILE_B = (BPW == 8u) ? 512u : ((BPW == 5u) ? 320u : ((BPW == 3u) ? 192u : 256u));
    constexpr uint XLD = 132u;
    const device Qwen4Exl3NaxExpert* d = desc + b.expert;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
    const uint sl = uint(lane) & 8u, w0_8 = 8u * hy + 4u * (uint(lane) & 1u);
    const bool hi_8 = (sl != 0u);
    const uint idx8_p = ((w0_8 >> 2) + 15u) & 15u;
    const ushort wm8_src = ushort(((idx8_p & 8u) << 1) | (idx8_p & 7u));
    const uint odd_5 = uint(lane) & 1u, w5 = 5u * hy;
    const uint i0_5 = odd_5 ? (w5 + 1u) : ((w5 == 0u) ? 39u : (w5 - 1u));
    const uint i1_5 = w5 + (odd_5 ? 2u : 0u);
    const uint sh_5 = (odd_5 ? 16u : 0u) + (hi_8 ? 10u : 0u);
    const uint rsh_5 = (32u - sh_5) & 31u, cm_5 = (sh_5 != 0u) ? 0xFFFFFFFFu : 0u;
    const bool odd_3 = (odd_5 != 0u);
    const uint w3 = 3u * hy;
    const ushort j0_3 = ushort(odd_3 ? (w3 + 1u) : ((w3 == 0u) ? 23u : (w3 - 1u)));
    const ushort j1_3 = ushort(odd_3 ? (w3 + 2u) : w3);
    const ushort s_3 = ushort((odd_3 ? 3u : 19u) + (hi_8 ? 6u : 0u));
    const ushort rs_3 = ushort(32u - uint(s_3));
    const device uchar* r0 = active_sg ? (d->trellis + ulong(tile_n) * d->tile_n_stride) : d->trellis;
    const bool has_m1 = count > 16u, has_m2 = IS_P64 && (count > 32u), has_m3 = IS_P64 && (count > 48u);

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; if constexpr (IS_P64) { acc2[e] = 0.0f; acc3[e] = 0.0f; } }

    auto run_m = [&](uint mb, uint bk_off, thread decltype(acc0)& cc) {
        const half4 lx0 = *(const threadgroup half4*)(Xs + (mb + hy) * XLD + bk_off + hx);
        const half4 lx1 = *(const threadgroup half4*)(Xs + (mb + hy + 8u) * XLD + bk_off + hx);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, cc);
    };

    const device ushort* su_ptr = d->su;
    const uint su_signs = d->su_signs;
    for (uint kb = 0u; kb < k_dim; kb += 128u) {
        float su_s[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) su_s[j] = q4_nax_su_scale(su_ptr, kb + uint(lane) + 32u * j, su_signs);
        for (uint r = uint(sg); r < pad_count; r += 4u) {
            threadgroup half* xdst = Xs + r * XLD;
            if (r < count) {
                const device ushort* xr = x_raw + ulong(row_ids[r]) * k_dim + kb;
                float v[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) v[j] = as_type<float>(uint(xr[uint(lane) + 32u * j]) << 16) * su_s[j];
                q4_nax_hadamard128(v, lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) xdst[uint(lane) + 32u * j] = half(v[j] * 0.08838834764831845f);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) xdst[uint(lane) + 32u * j] = half(0.0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sg) {
            #pragma unroll
            for (uint sub = 0u; sub < 8u; ++sub) {
                if constexpr (BPW == 8u) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
                else if constexpr (BPW == 5u) q4_nax_decode_5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), i0_5, i1_5, sh_5, rsh_5, cm_5, right);
                else if constexpr (BPW == 3u) q4_nax_decode_3bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), j0_3, j1_3, s_3, rs_3, odd_3, right);
                else q4_nax_decode_4bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
                r0 += TILE_B;
                run_m(0u, sub * 16u, acc0);
                if (has_m1) run_m(16u, sub * 16u, acc1);
                if (has_m2) run_m(32u, sub * 16u, acc2);
                if (has_m3) run_m(48u, sub * 16u, acc3);
            }
        }
        if (kb + 128u < k_dim) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active_sg) return;
    auto store_pair = [&](uint row_in_b, const thread decltype(acc0)& cc, short lo_base, short hi_base) {
        if (row_in_b >= count) return;
        device half* out = sums + ulong(b_off + row_in_b) * n_dim + w0 + hx;
        *(device half4*)out = half4(half(cc[lo_base]), half(cc[lo_base + 1]), half(cc[lo_base + 2]), half(cc[lo_base + 3]));
        *(device half4*)(out + 16u) = half4(half(cc[hi_base]), half(cc[hi_base + 1]), half(cc[hi_base + 2]), half(cc[hi_base + 3]));
    };
    store_pair(hy, acc0, 0, 8); store_pair(hy + 8u, acc0, 4, 12);
    if (has_m1) { store_pair(hy + 16u, acc1, 0, 8); store_pair(hy + 24u, acc1, 4, 12); }
    if constexpr (IS_P64) {
        if (has_m2) { store_pair(hy + 32u, acc2, 0, 8); store_pair(hy + 40u, acc2, 4, 12); }
        if (has_m3) { store_pair(hy + 48u, acc3, 0, 8); store_pair(hy + 56u, acc3, 4, 12); }
    }
}

#define Q4_NAX_GU_PFUSED_KERNEL(NAME, IS_MCG, BPW_V, IS_P64, MAX_M) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device ushort* x_raw [[buffer(0)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(1)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(2)]], \
    const device Qwen4Exl3Bucket* buckets [[buffer(3)]], const device uint* bucket_pairs [[buffer(4)]], \
    const device uint* bucket_count [[buffer(5)]], device half* sums_g [[buffer(6)]], device half* sums_u [[buffer(7)]], \
    constant Qwen4Exl3NaxArgs& a [[buffer(8)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half Xs[(MAX_M) * 132u]; \
    threadgroup uint row_ids[MAX_M]; \
    if (tg.z == 0u) q4_nax_moe_prefill_gu_fused_impl<IS_MCG, BPW_V, IS_P64>(x_raw, desc_g, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, tid, Xs, row_ids); \
    else q4_nax_moe_prefill_gu_fused_impl<IS_MCG, BPW_V, IS_P64>(x_raw, desc_u, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, tid, Xs, row_ids); \
}

Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mcg_fused, true, 4u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_fused, false, 4u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_5bpw_fused, false, 5u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused, false, 8u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mcg_fused, true, 4u, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_fused, false, 4u, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_5bpw_fused, false, 5u, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused, false, 8u, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_3bpw_fused, false, 3u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_3bpw_fused, false, 3u, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mcg_3bpw_fused, true, 3u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mcg_3bpw_fused, true, 3u, true, 64u)

// Software-pipelined 8-SG (BN=256) K=64 double-buffered EXL3 3/4bpw mcg/mul1 prefill (0-ULP vs p32, 50% fewer barriers & X reads).
struct Q4NaxTrel4Raw { uint a0, a1, a2, b0, b1, b2; };

inline Q4NaxTrel4Raw q4_nax_load_4bpw_raw(const device uint* t0, uint s0, uint s1) {
    const device uint* t1 = t0 + 32u;
    const uint2 a12 = *(const device uint2*)(t0 + s1);
    const uint2 b12 = *(const device uint2*)(t1 + s1);
    return { t0[s0], a12.x, a12.y, t1[s0], b12.x, b12.y };
}

inline Q4NaxTrel4Raw q4_nax_load_3bpw_raw(const device uint* t0, ushort j0, ushort j1, bool odd) {
    const device uint* t1 = t0 + 24u;
    return { t0[j0], t0[j1], odd ? 0u : t0[j1 + 1u], t1[j0], t1[j1], odd ? 0u : t1[j1 + 1u] };
}

template <bool IS_MCG>
inline half2 q4_nax_cb_h2(uint sa, uint sb) {
    if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
    else return q4_nax_mul1_h2(sa, sb);
}

template <bool IS_MCG, typename R>
inline void q4_nax_decode_3bpw_raw(Q4NaxTrel4Raw r, ushort s, ushort rs, thread R& right) {
    const uint ahi = (r.a0 << s) | (r.a1 >> rs), alo = (r.a1 << s) | (r.a2 >> rs);
    const uint bhi = (r.b0 << s) | (r.b1 >> rs), blo = (r.b1 << s) | (r.b2 >> rs);
    half2 h;
    h = q4_nax_cb_h2<IS_MCG>(ahi >> 16, uint(ushort(ahi >> 13)));                                              right[0] = h.x;  right[1] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort(ahi >> 4)), uint(ushort(ahi >> 1)));                                   right[4] = h.x;  right[5] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort((ahi << 8) | (alo >> 24))), uint(ushort((ahi << 11) | (alo >> 21))));  right[2] = h.x;  right[3] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort(alo >> 12)), uint(ushort(alo >> 9)));                                  right[6] = h.x;  right[7] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(bhi >> 16, uint(ushort(bhi >> 13)));                                               right[8] = h.x;  right[9] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort(bhi >> 4)), uint(ushort(bhi >> 1)));                                   right[12] = h.x; right[13] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort((bhi << 8) | (blo >> 24))), uint(ushort((bhi << 11) | (blo >> 21))));  right[10] = h.x; right[11] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort(blo >> 12)), uint(ushort(blo >> 9)));                                  right[14] = h.x; right[15] = h.y;
}

template <bool IS_MCG, typename R>
inline void q4_nax_decode_4bpw_raw(Q4NaxTrel4Raw r, uint sl, thread R& right) {
    const uint sh_a = sl + 4u, sh_b = 28u - sl, sh_c = sl + 8u, sh_d = 24u - sl;
    const uint sh_e = 12u - sl, sh_f = 8u - sl;
    half2 h;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort((r.a0 << sh_a) | (r.a1 >> sh_b))), uint(ushort((r.a0 << sh_c) | (r.a1 >> sh_d)))); right[0] = h.x; right[1] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort(r.a1 >> sh_e)), uint(ushort(r.a1 >> sh_f)));                                       right[4] = h.x; right[5] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort((r.a1 << sh_a) | (r.a2 >> sh_b))), uint(ushort((r.a1 << sh_c) | (r.a2 >> sh_d)))); right[2] = h.x; right[3] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort(r.a2 >> sh_e)), uint(ushort(r.a2 >> sh_f)));                                       right[6] = h.x; right[7] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort((r.b0 << sh_a) | (r.b1 >> sh_b))), uint(ushort((r.b0 << sh_c) | (r.b1 >> sh_d)))); right[8] = h.x; right[9] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort(r.b1 >> sh_e)), uint(ushort(r.b1 >> sh_f)));                                       right[12] = h.x; right[13] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort((r.b1 << sh_a) | (r.b2 >> sh_b))), uint(ushort((r.b1 << sh_c) | (r.b2 >> sh_d)))); right[10] = h.x; right[11] = h.y;
    h = q4_nax_cb_h2<IS_MCG>(uint(ushort(r.b2 >> sh_e)), uint(ushort(r.b2 >> sh_f)));                                       right[14] = h.x; right[15] = h.y;
}

template <bool IS_MCG, uint BPW>
static inline void q4_nax_moe_p32_k64_8sg_impl(
    const device half* X, const device Qwen4Exl3NaxExpert* desc, const device Qwen4Exl3Bucket* buckets,
    const device uint* bucket_count, device half* sums, uint k_dim, uint n_dim,
    uint tg_x, uint tg_y, ushort sg, ushort lane, uint tid, threadgroup half* Xs
) {
    if (tg_y >= bucket_count[0]) return;
    const uint tile_n = tg_x * 8u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < n_dim;
    const Qwen4Exl3Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count;
    constexpr uint XLD = 68u;
    constexpr uint TILE_B = (BPW == 3u) ? 192u : 256u;
    const device Qwen4Exl3NaxExpert* d = desc + b.expert;
    const uint k_tiles = k_dim >> 4;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u;
    const uint sl = uint(lane) & 8u;
    const bool odd_3 = (uint(lane) & 1u) != 0u;
    const uint w3 = 3u * hy;
    const ushort j0_3 = ushort(odd_3 ? (w3 + 1u) : ((w3 == 0u) ? 23u : (w3 - 1u)));
    const ushort j1_3 = ushort(odd_3 ? (w3 + 2u) : w3);
    const ushort s_3 = ushort((odd_3 ? 3u : 19u) + ((sl != 0u) ? 6u : 0u));
    const ushort rs_3 = ushort(32u - uint(s_3));
    const device uchar* r0 = active_sg ? (d->trellis + ulong(tile_n) * d->tile_n_stride) : d->trellis;
    const bool has_m1 = count > 16u;

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0  = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc1  = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

    auto run_m = [&](threadgroup half* Xb, uint mb, uint bk_off, thread decltype(acc0)& cc) {
        const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + bk_off + hx);
        const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + bk_off + hx);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, cc);
    };
    auto load_tr = [&](const device uchar* p) -> Q4NaxTrel4Raw {
        if constexpr (BPW == 3u) return q4_nax_load_3bpw_raw(reinterpret_cast<const device uint*>(p), j0_3, j1_3, odd_3);
        else return q4_nax_load_4bpw_raw(reinterpret_cast<const device uint*>(p), s0, s1);
    };
    auto dec_tr = [&](Q4NaxTrel4Raw tr) {
        if constexpr (BPW == 3u) q4_nax_decode_3bpw_raw<IS_MCG>(tr, s_3, rs_3, right);
        else q4_nax_decode_4bpw_raw<IS_MCG>(tr, sl, right);
    };

    const uint lr = tid >> 3, lc = (tid & 7u) << 3;
    const bool ok = lr < count;
    const device half* xb = X + ulong(b_off + (ok ? lr : 0u)) * k_dim + lc;
    auto load_x64 = [&](threadgroup half* Xb, uint k0) {
        *(threadgroup uint4*)(Xb + lr * XLD + lc) = ok ? *(const device uint4*)(xb + k0) : uint4(0u);
    };

    if (k_tiles == 0u) return;
    load_x64(Xs, 0u);
    Q4NaxTrel4Raw tr_cur;
    if (active_sg) { tr_cur = load_tr(r0); r0 += TILE_B; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 0u; step < k_tiles; step += 4u) {
        const uint cur = (step >> 2) & 1u, nxt = cur ^ 1u;
        const bool has_next = (step + 4u) < k_tiles;
        threadgroup half* Xcur = Xs + cur * (32u * XLD);
        if (has_next) load_x64(Xs + nxt * (32u * XLD), (step + 4u) << 4);
        if (active_sg) {
            #pragma unroll
            for (uint sub = 0u; sub < 4u; ++sub) {
                dec_tr(tr_cur);
                if (sub < 3u || has_next) {
                    tr_cur = load_tr(r0);
                    r0 += TILE_B;
                }
                run_m(Xcur, 0u, sub * 16u, acc0);
                if (has_m1) run_m(Xcur, 16u, sub * 16u, acc1);
            }
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active_sg) return;
    auto store_pair = [&](uint row_in_b, const thread decltype(acc0)& cc, short lo_base, short hi_base) {
        if (row_in_b >= count) return;
        device half* out = sums + ulong(b_off + row_in_b) * n_dim + w0 + hx;
        *(device half4*)out = half4(half(cc[lo_base]), half(cc[lo_base + 1]), half(cc[lo_base + 2]), half(cc[lo_base + 3]));
        *(device half4*)(out + 16u) = half4(half(cc[hi_base]), half(cc[hi_base + 1]), half(cc[hi_base + 2]), half(cc[hi_base + 3]));
    };
    store_pair(hy, acc0, 0, 8); store_pair(hy + 8u, acc0, 4, 12);
    if (has_m1) { store_pair(hy + 16u, acc1, 0, 8); store_pair(hy + 24u, acc1, 4, 12); }
}

#define Q4_NAX_P32_K64_KERNELS(SFX, IS_MCG, BPW_V) \
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_nax_gu_p32_##SFX( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device Qwen4Exl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device half* sums_g [[buffer(8)]], device half* sums_u [[buffer(9)]], constant Qwen4Exl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]] \
) { \
    (void)picks; (void)bucket_pairs; \
    threadgroup half Xs[2u * 32u * 68u]; \
    if (tg.z == 0u) q4_nax_moe_p32_k64_8sg_impl<IS_MCG, BPW_V>(x_rot_g, desc_g, buckets, bucket_count, sums_g, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
    else q4_nax_moe_p32_k64_8sg_impl<IS_MCG, BPW_V>(x_rot_u, desc_u, buckets, bucket_count, sums_u, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
} \
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_nax_down_p32_##SFX( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device Qwen4Exl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device half* sums_d [[buffer(6)]], constant Qwen4Exl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]] \
) { \
    (void)picks; (void)bucket_pairs; \
    threadgroup half Xs[2u * 32u * 68u]; \
    q4_nax_moe_p32_k64_8sg_impl<IS_MCG, BPW_V>(act_rot, desc_d, buckets, bucket_count, sums_d, a.moe_inter, a.hidden, tg.x, tg.y, sg, lane, tid, Xs); \
}
Q4_NAX_P32_K64_KERNELS(mul1_k64, false, 4u)
Q4_NAX_P32_K64_KERNELS(mul1_3bpw_k64, false, 3u)
Q4_NAX_P32_K64_KERNELS(mcg_k64, true, 4u)
Q4_NAX_P32_K64_KERNELS(mcg_3bpw_k64, true, 3u)

// Software-pipelined 8-SG (BN=256) p64 EXL3 3/4bpw mcg/mul1 prefill (Xs[2][64][36] = 9.2 KB, 1 uint4/thread).
template <bool IS_MCG, uint BPW>
static inline void q4_nax_moe_p64_8sg_impl(
    const device half* X, const device Qwen4Exl3NaxExpert* desc, const device Qwen4Exl3Bucket* buckets,
    const device uint* bucket_count, device half* sums, uint k_dim, uint n_dim,
    uint tg_x, uint tg_y, ushort sg, ushort lane, uint tid, threadgroup half* Xs
) {
    if (tg_y >= bucket_count[0]) return;
    const uint tile_n = tg_x * 8u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < n_dim;
    const Qwen4Exl3Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count;
    constexpr uint XLD = 36u;
    constexpr uint TILE_B = (BPW == 3u) ? 192u : 256u;
    const device Qwen4Exl3NaxExpert* d = desc + b.expert;
    const uint k_tiles = k_dim >> 4;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u;
    const uint sl = uint(lane) & 8u;
    const bool odd_3 = (uint(lane) & 1u) != 0u;
    const uint w3 = 3u * hy;
    const ushort j0_3 = ushort(odd_3 ? (w3 + 1u) : ((w3 == 0u) ? 23u : (w3 - 1u)));
    const ushort j1_3 = ushort(odd_3 ? (w3 + 2u) : w3);
    const ushort s_3 = ushort((odd_3 ? 3u : 19u) + ((sl != 0u) ? 6u : 0u));
    const ushort rs_3 = ushort(32u - uint(s_3));
    const device uchar* r0 = active_sg ? (d->trellis + ulong(tile_n) * d->tile_n_stride) : d->trellis;
    const bool has_m1 = count > 16u, has_m2 = count > 32u, has_m3 = count > 48u;

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0  = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc1  = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc2  = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc3  = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f; }

    auto run_m = [&](threadgroup half* Xb, uint mb, uint bk_off, thread decltype(acc0)& cc) {
        const half4 lx0 = *(const threadgroup half4*)(Xb + (mb + hy) * XLD + bk_off + hx);
        const half4 lx1 = *(const threadgroup half4*)(Xb + (mb + hy + 8u) * XLD + bk_off + hx);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, cc);
    };
    auto load_tr = [&](const device uchar* p) -> Q4NaxTrel4Raw {
        if constexpr (BPW == 3u) return q4_nax_load_3bpw_raw(reinterpret_cast<const device uint*>(p), j0_3, j1_3, odd_3);
        else return q4_nax_load_4bpw_raw(reinterpret_cast<const device uint*>(p), s0, s1);
    };
    auto dec_tr = [&](Q4NaxTrel4Raw tr) {
        if constexpr (BPW == 3u) q4_nax_decode_3bpw_raw<IS_MCG>(tr, s_3, rs_3, right);
        else q4_nax_decode_4bpw_raw<IS_MCG>(tr, sl, right);
    };

    const uint lr = tid >> 2, lc = (tid & 3u) << 3;
    const bool ok = lr < count;
    const device half* xb = X + ulong(b_off + (ok ? lr : 0u)) * k_dim + lc;
    auto load_x32 = [&](threadgroup half* Xb, uint k0) {
        *(threadgroup uint4*)(Xb + lr * XLD + lc) = ok ? *(const device uint4*)(xb + k0) : uint4(0u);
    };

    if (k_tiles == 0u) return;
    load_x32(Xs, 0u);
    Q4NaxTrel4Raw tr_cur;
    if (active_sg) { tr_cur = load_tr(r0); r0 += TILE_B; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 0u; step < k_tiles; step += 2u) {
        const uint cur = (step >> 1) & 1u, nxt = cur ^ 1u;
        const bool has_next = (step + 2u) < k_tiles;
        threadgroup half* Xcur = Xs + cur * (64u * XLD);
        if (has_next) load_x32(Xs + nxt * (64u * XLD), (step + 2u) << 4);
        if (active_sg) {
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                dec_tr(tr_cur);
                if (sub < 1u || has_next) {
                    tr_cur = load_tr(r0);
                    r0 += TILE_B;
                }
                run_m(Xcur, 0u, sub * 16u, acc0);
                if (has_m1) run_m(Xcur, 16u, sub * 16u, acc1);
                if (has_m2) run_m(Xcur, 32u, sub * 16u, acc2);
                if (has_m3) run_m(Xcur, 48u, sub * 16u, acc3);
            }
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active_sg) return;
    auto store_pair = [&](uint row_in_b, const thread decltype(acc0)& cc, short lo_base, short hi_base) {
        if (row_in_b >= count) return;
        device half* out = sums + ulong(b_off + row_in_b) * n_dim + w0 + hx;
        *(device half4*)out = half4(half(cc[lo_base]), half(cc[lo_base + 1]), half(cc[lo_base + 2]), half(cc[lo_base + 3]));
        *(device half4*)(out + 16u) = half4(half(cc[hi_base]), half(cc[hi_base + 1]), half(cc[hi_base + 2]), half(cc[hi_base + 3]));
    };
    store_pair(hy, acc0, 0, 8); store_pair(hy + 8u, acc0, 4, 12);
    if (has_m1) { store_pair(hy + 16u, acc1, 0, 8); store_pair(hy + 24u, acc1, 4, 12); }
    if (has_m2) { store_pair(hy + 32u, acc2, 0, 8); store_pair(hy + 40u, acc2, 4, 12); }
    if (has_m3) { store_pair(hy + 48u, acc3, 0, 8); store_pair(hy + 56u, acc3, 4, 12); }
}

#define Q4_NAX_P64_8SG_KERNELS(SFX, IS_MCG, BPW_V) \
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_nax_gu_p64_##SFX( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device Qwen4Exl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device half* sums_g [[buffer(8)]], device half* sums_u [[buffer(9)]], constant Qwen4Exl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]] \
) { \
    (void)picks; (void)bucket_pairs; \
    threadgroup half Xs[2u * 64u * 36u]; \
    if (tg.z == 0u) q4_nax_moe_p64_8sg_impl<IS_MCG, BPW_V>(x_rot_g, desc_g, buckets, bucket_count, sums_g, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
    else q4_nax_moe_p64_8sg_impl<IS_MCG, BPW_V>(x_rot_u, desc_u, buckets, bucket_count, sums_u, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
} \
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_nax_down_p64_##SFX( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device Qwen4Exl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device half* sums_d [[buffer(6)]], constant Qwen4Exl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]] \
) { \
    (void)picks; (void)bucket_pairs; \
    threadgroup half Xs[2u * 64u * 36u]; \
    q4_nax_moe_p64_8sg_impl<IS_MCG, BPW_V>(act_rot, desc_d, buckets, bucket_count, sums_d, a.moe_inter, a.hidden, tg.x, tg.y, sg, lane, tid, Xs); \
}
Q4_NAX_P64_8SG_KERNELS(mul1_8sg, false, 4u)
Q4_NAX_P64_8SG_KERNELS(mul1_3bpw_8sg, false, 3u)
Q4_NAX_P64_8SG_KERNELS(mcg_8sg, true, 4u)
Q4_NAX_P64_8SG_KERNELS(mcg_3bpw_8sg, true, 3u)

#endif
