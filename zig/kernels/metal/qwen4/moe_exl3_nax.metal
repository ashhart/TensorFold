// Metal 4 NAX direct-L1 compact-TG bucketed EXL3 MoE matmul (4.0 bpw mcg/mul1, 1KB/512B m1 + bucketed m8).
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4Exl3NaxArgs { uint rows, hidden, num_experts, top_k, moe_inter, use_buckets; };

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

struct Qwen4Exl3Bucket { uint expert, offset, count, pad; };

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
    const uint bmax = (a.rows >= 1024u) ? 64u : ((a.rows >= 32u) ? 32u : ((a.rows > 8u) ? 16u : 8u));
    const uint bsh = (a.rows >= 1024u) ? 6u : ((a.rows >= 32u) ? 5u : ((a.rows > 8u) ? 4u : 3u));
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

// Fused 1-TG 256-thread router + NAX bucketer for rows<=64, experts<=512, top_k<=16, pairs<=512 (0-ULP parity).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_route_bucket(
    const device bfloat* logits [[buffer(0)]], device int* picks [[buffer(1)]], device bfloat* weights [[buffer(2)]],
    device Qwen4Exl3Bucket* buckets [[buffer(3)]], device uint* bucket_pairs [[buffer(4)]],
    device uint* bucket_count [[buffer(5)]], device uint* pair_to_slot [[buffer(6)]],
    constant Qwen4Exl3NaxArgs& a [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512], cursors[512];
    threadgroup int tg_picks[512];
    threadgroup uint sg_cnt[8], sg_bkt[8];
    const uint ne = min(a.num_experts, 512u);
    for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a.top_k > 0u && a.top_k <= 16u && a.rows * a.top_k <= 512u && ne >= a.top_k) {
        const uint slots = (ne + 31u) >> 5;
        for (uint row = sg; row < a.rows; row += 8u) {
            const device bfloat* row_logits = logits + ulong(row) * a.num_experts;
            float lv[16];
            ushort alive = 0u;
            for (uint j = 0u; j < slots; ++j) {
                const uint idx = lane + j * 32u;
                if (idx < ne) { lv[j] = float(row_logits[idx]); alive |= ushort(1u << j); } else { lv[j] = -INFINITY; }
            }
            int out_ids[16];
            float out_vals[16];
            for (uint k = 0u; k < a.top_k; ++k) {
                float best_v = -INFINITY;
                int best_id = -1;
                for (uint j = 0u; j < slots; ++j) {
                    if ((alive & ushort(1u << j)) == 0u) continue;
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
                if (best_id >= 0 && (uint(best_id) & 31u) == lane) alive &= ushort(~(1u << (uint(best_id) >> 5)));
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
    const uint e0 = tid, e1 = tid + 256u;
    const uint c0 = e0 < ne ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
    const uint c1 = e1 < ne ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
    const uint c_sum = c0 + c1;
    const uint bmax = (a.rows >= 1024u) ? 64u : ((a.rows >= 32u) ? 32u : ((a.rows > 8u) ? 16u : 8u));
    const uint bsh = (a.rows >= 1024u) ? 6u : ((a.rows >= 32u) ? 5u : ((a.rows > 8u) ? 4u : 3u));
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
    const uint pairs = a.rows * a.top_k;
    for (uint p = tid; p < pairs; p += 256u) {
        const int e = tg_picks[p];
        if (e >= 0 && uint(e) < ne) {
            const uint slot = atomic_fetch_add_explicit(&cursors[uint(e)], 1u, memory_order_relaxed);
            bucket_pairs[slot] = p;
            pair_to_slot[p] = slot;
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

inline half2 q4_nax_mul1_h2(ushort s0, ushort s1) {
    const uint x0 = uint(s0) * 0x83DCD12Du, x1 = uint(s1) * 0x83DCD12Du;
    const ushort2 t0 = as_type<ushort2>((x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu));
    const ushort2 t1 = as_type<ushort2>((x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu));
    const ushort2 h = ushort2(ushort(t0.x + t0.y + 0x6400u), ushort(t1.x + t1.y + 0x6400u));
    return fma(as_type<half2>(h), half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}

// Direct-L1 4.0 bpw NAX fragment decode (64-bit funnel shift + ushort2 half2 FMA, 0-ULP bit-exact).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_4bpw_dev(const device uint* t0, uint s0, uint s1, uint s2, uint sl, thread R& right) {
    const device uint* t1 = t0 + 32u;
    const uint a0 = t0[s0];
    const uint2 a12 = *(const device uint2*)(t0 + s1);
    const uint a1 = a12.x, a2 = a12.y;
    const uint b0 = t1[s0];
    const uint2 b12 = *(const device uint2*)(t1 + s1);
    const uint b1 = b12.x, b2 = b12.y;
    (void)s2;
    const uint sh_b = 28u - sl, sh_d = 24u - sl, sh_e = 12u - sl, sh_f = 8u - sl;
    auto pair = [&](ushort sa, ushort sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    auto ext = [](uint hi, uint lo, uint sh) -> ushort { return ushort(uint(as_type<ulong>(uint2(lo, hi)) >> sh)); };
    half2 h;
    h = pair(ext(a0, a1, sh_b), ext(a0, a1, sh_d)); right[0] = h.x; right[1] = h.y;
    h = pair(ushort(a1 >> sh_e), ushort(a1 >> sh_f)); right[4] = h.x; right[5] = h.y;
    h = pair(ext(a1, a2, sh_b), ext(a1, a2, sh_d)); right[2] = h.x; right[3] = h.y;
    h = pair(ushort(a2 >> sh_e), ushort(a2 >> sh_f)); right[6] = h.x; right[7] = h.y;
    h = pair(ext(b0, b1, sh_b), ext(b0, b1, sh_d)); right[8] = h.x; right[9] = h.y;
    h = pair(ushort(b1 >> sh_e), ushort(b1 >> sh_f)); right[12] = h.x; right[13] = h.y;
    h = pair(ext(b1, b2, sh_b), ext(b1, b2, sh_d)); right[10] = h.x; right[11] = h.y;
    h = pair(ushort(b2 >> sh_e), ushort(b2 >> sh_f)); right[14] = h.x; right[15] = h.y;
}

// Direct-L1 branchless byte-aligned 8.0 bpw NAX fragment decode (simd_shuffle prev word, 64-bit funnel shift).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_8bpw_dev(const device uint* t0, uint w0, bool hi, ushort wm_src, thread R& right) {
    const device uint* t1 = t0 + 64u;
    const uint sh = hi ? 0u : 16u;
    auto pair = [&](ushort sa, ushort sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    auto decode_one = [&](const device uint* tile, uint base) {
        const uint4 v = *(const device uint4*)(tile + w0);
        const uint wm = simd_shuffle(v.w, wm_src);
        const uint a0 = hi ? (v.x >> 8) : uint(as_type<ulong>(uint2(v.x, wm)) >> 24u);
        const uint a1 = hi ? (v.y >> 8) : uint(as_type<ulong>(uint2(v.y, v.x)) >> 24u);
        const uint a2 = hi ? (v.z >> 8) : uint(as_type<ulong>(uint2(v.z, v.y)) >> 24u);
        const uint a3 = hi ? (v.w >> 8) : uint(as_type<ulong>(uint2(v.w, v.z)) >> 24u);
        half2 h;
        h = pair(ushort(a0), ushort(v.x >> sh)); right[base + 0u] = h.x; right[base + 1u] = h.y;
        h = pair(ushort(a1), ushort(v.y >> sh)); right[base + 4u] = h.x; right[base + 5u] = h.y;
        h = pair(ushort(a2), ushort(v.z >> sh)); right[base + 2u] = h.x; right[base + 3u] = h.y;
        h = pair(ushort(a3), ushort(v.w >> sh)); right[base + 6u] = h.x; right[base + 7u] = h.y;
    };
    decode_one(t0, 0u);
    decode_one(t1, 8u);
}

template <bool IS_MCG, typename R>
inline void q4_nax_decode_2p5bpw_dev(const device uint* t0, ushort lane, ushort wi0, ushort wi1, ushort wi2, uint off0, uint rsh0, thread R& right);

inline void q4_nax_2p5_addr(uint hy, ushort lane, thread ushort& wi0, thread ushort& wi1, thread ushort& wi2, thread uint& off0, thread uint& rsh0) {
    const uint st0 = (5u * (((4u * hy + 2u * (uint(lane) & 1u)) * 8u + ((uint(lane) & 8u) >> 2)) >> 1) + 626u) % 640u;
    wi0 = ushort(st0 >> 5);
    wi1 = (wi0 + 1u == 20u) ? ushort(0u) : ushort(wi0 + 1u);
    wi2 = (wi1 + 1u == 20u) ? ushort(0u) : ushort(wi1 + 1u);
    off0 = st0 & 31u; rsh0 = 32u - off0;
}

// BPW_MODE: 0 = 4.0 bpw (256B), 1 = 8.0 bpw (512B), 2 = 2.5 bpw (160B).
template <bool IS_MCG, uint BPW_MODE, uint SK, uint MAX_M>
inline void q4_nax_moe_impl(
    const device half* X, const device Qwen4Exl3NaxExpert* desc, const device int* picks,
    const device Qwen4Exl3Bucket* buckets, const device uint* bucket_pairs, const device uint* bucket_count,
    device float* sums, uint k_dim, uint n_dim, uint num_experts, uint tg_x, uint tg_y,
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
            if (sg == 0u) sums[ulong(tg_y) * n_dim + 32u * tg_x + lane] = 0.0f;
            return;
        }
        expert = uint(e);
    }
    constexpr uint TILE_B = (BPW_MODE == 1u) ? 512u : ((BPW_MODE == 2u) ? 160u : 256u);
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
    ushort wi0_25 = 0u, wi1_25 = 0u, wi2_25 = 0u; uint off0_25 = 0u, rsh0_25 = 0u;
    if constexpr (BPW_MODE == 2u) q4_nax_2p5_addr(hy, lane, wi0_25, wi1_25, wi2_25, off0_25, rsh0_25);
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
        if constexpr (BPW_MODE == 1u) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
        else if constexpr (BPW_MODE == 2u) q4_nax_decode_2p5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), lane, wi0_25, wi1_25, wi2_25, off0_25, rsh0_25, right);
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
            sums[ulong(bucket_pairs[b_off + r]) * n_dim + w0 + lane] = v;
        }
    } else if (sg == 0u) {
        float v = part[lane];
        #pragma unroll
        for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
        sums[ulong(tg_y) * n_dim + w0 + lane] = v;
    }
}

#define Q4_NAX_GU_KERNEL(NAME, IS_MCG, BPW_MODE, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device Qwen4Exl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device float* sums_g [[buffer(8)]], device float* sums_u [[buffer(9)]], \
    constant Qwen4Exl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    if (tg.z == 0u) q4_nax_moe_impl<IS_MCG, BPW_MODE, 8u, MAX_M>(x_rot_g, desc_g, picks, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.x, tg.y, sg, lane, part); \
    else q4_nax_moe_impl<IS_MCG, BPW_MODE, 8u, MAX_M>(x_rot_u, desc_u, picks, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.x, tg.y, sg, lane, part); \
}

#define Q4_NAX_DOWN_KERNEL(NAME, IS_MCG, BPW_MODE, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device Qwen4Exl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device float* sums_d [[buffer(6)]], constant Qwen4Exl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    q4_nax_moe_impl<IS_MCG, BPW_MODE, 4u, MAX_M>(act_rot, desc_d, picks, buckets, bucket_pairs, bucket_count, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.x, tg.y, sg, lane, part); \
}

Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mcg, true, 0u, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mcg, true, 0u, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mcg, true, 0u, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mcg, true, 0u, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mcg, true, 0u, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mcg, true, 0u, 16u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1, false, 0u, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1, false, 0u, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mul1, false, 0u, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1, false, 0u, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1, false, 0u, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mul1, false, 0u, 16u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1_8bpw, false, 1u, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1_8bpw, false, 1u, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mul1_8bpw, false, 1u, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1_8bpw, false, 1u, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1_8bpw, false, 1u, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mul1_8bpw, false, 1u, 16u, 2048u)
// Prefill grouped EXL3 NAX matmul (matches SK split-K reduction order; IS_P64 uses double-buffered Xs[2][64][36]).
template <bool IS_MCG, uint BPW_MODE, bool IS_P64, uint SK>
static inline void q4_nax_moe_prefill_impl(
    const device half* X, const device Qwen4Exl3NaxExpert* desc, const device Qwen4Exl3Bucket* buckets,
    const device uint* bucket_pairs, const device uint* bucket_count, device float* sums,
    uint k_dim, uint n_dim, uint tg_x, uint tg_y, ushort sg, ushort lane, uint tid, threadgroup half* Xs
) {
    (void)bucket_pairs;
    if (tg_y >= bucket_count[0]) return;
    const uint tile_n = tg_x * 4u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < n_dim;
    const Qwen4Exl3Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count;
    constexpr uint TILE_B = (BPW_MODE == 1u) ? 512u : ((BPW_MODE == 2u) ? 160u : 256u);
    constexpr uint XLD = IS_P64 ? 36u : 20u;
    const device Qwen4Exl3NaxExpert* d = desc + b.expert;
    const uint k_tiles = k_dim >> 4;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
    const uint sl = uint(lane) & 8u, w0_8 = 8u * hy + 4u * (uint(lane) & 1u);
    const bool hi_8 = (sl != 0u);
    const uint idx8_p = ((w0_8 >> 2) + 15u) & 15u;
    const ushort wm8_src = ushort(((idx8_p & 8u) << 1) | (idx8_p & 7u));
    ushort wi0_25 = 0u, wi1_25 = 0u, wi2_25 = 0u; uint off0_25 = 0u, rsh0_25 = 0u;
    if constexpr (BPW_MODE == 2u) q4_nax_2p5_addr(hy, lane, wi0_25, wi1_25, wi2_25, off0_25, rsh0_25);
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
    auto zero_acc = [&]() {
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; if constexpr (IS_P64) { acc2[e] = 0.0f; acc3[e] = 0.0f; } }
    };
    zero_acc();
    auto store_pair = [&](uint row_in_b, const thread decltype(acc0)& cc, short lo_base, short hi_base, bool first) {
        if (row_in_b >= count) return;
        device float* out = sums + ulong(b_off + row_in_b) * n_dim + w0 + hx;
        if (first) {
            *(device float4*)out = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
            *(device float4*)(out + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
        } else {
            *(device float4*)out += float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
            *(device float4*)(out + 16u) += float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
        }
    };
    uint seg = 0u, seg_end = k_tiles / SK;
    auto finish_kt = [&](uint done_kt) {
        while (seg < SK && done_kt == seg_end) {
            const bool first = (seg == 0u);
            store_pair(hy, acc0, 0, 8, first); store_pair(hy + 8u, acc0, 4, 12, first);
            if (has_m1) { store_pair(hy + 16u, acc1, 0, 8, first); store_pair(hy + 24u, acc1, 4, 12, first); }
            if constexpr (IS_P64) {
                if (has_m2) { store_pair(hy + 32u, acc2, 0, 8, first); store_pair(hy + 40u, acc2, 4, 12, first); }
                if (has_m3) { store_pair(hy + 48u, acc3, 0, 8, first); store_pair(hy + 56u, acc3, 4, 12, first); }
            }
            zero_acc(); ++seg; seg_end = (k_tiles * (seg + 1u)) / SK;
        }
    };
    if (active_sg) finish_kt(0u);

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
                    if constexpr (BPW_MODE == 1u) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
                    else if constexpr (BPW_MODE == 2u) q4_nax_decode_2p5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), lane, wi0_25, wi1_25, wi2_25, off0_25, rsh0_25, right);
                    else q4_nax_decode_4bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
                    r0 += TILE_B;
                    run_m(Xcur, 0u, sub * 16u, acc0);
                    if (has_m1) run_m(Xcur, 16u, sub * 16u, acc1);
                    if (has_m2) run_m(Xcur, 32u, sub * 16u, acc2);
                    if (has_m3) run_m(Xcur, 48u, sub * 16u, acc3);
                    finish_kt(step + sub + 1u);
                }
            }
            if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint load_r = tid >> 2, load_c = (tid & 3u) << 2;
        const bool load_ok = load_r < count;
        const device half* x_base = X + ulong(b_off + (load_ok ? load_r : 0u)) * k_dim + load_c;
        for (uint step = 0u; step < k_tiles; ++step) {
            *(threadgroup half4*)(Xs + load_r * XLD + load_c) = load_ok ? *(const device half4*)(x_base + step * 16u) : half4(half(0.0));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active_sg) {
                if constexpr (BPW_MODE == 1u) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
                else if constexpr (BPW_MODE == 2u) q4_nax_decode_2p5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), lane, wi0_25, wi1_25, wi2_25, off0_25, rsh0_25, right);
                else q4_nax_decode_4bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
                r0 += TILE_B;
                run_m(Xs, 0u, 0u, acc0);
                if (has_m1) run_m(Xs, 16u, 0u, acc1);
                finish_kt(step + 1u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define Q4_NAX_GU_P_KERNEL(NAME, IS_MCG, BPW_MODE, IS_P64, XS_N) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device Qwen4Exl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device float* sums_g [[buffer(8)]], device float* sums_u [[buffer(9)]], constant Qwen4Exl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    (void)picks; threadgroup half Xs[XS_N]; \
    if (tg.z == 0u) q4_nax_moe_prefill_impl<IS_MCG, BPW_MODE, IS_P64, 8u>(x_rot_g, desc_g, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
    else q4_nax_moe_prefill_impl<IS_MCG, BPW_MODE, IS_P64, 8u>(x_rot_u, desc_u, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
}

#define Q4_NAX_DOWN_P_KERNEL(NAME, IS_MCG, BPW_MODE, IS_P64, XS_N) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device Qwen4Exl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device float* sums_d [[buffer(6)]], constant Qwen4Exl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    (void)picks; threadgroup half Xs[XS_N]; \
    q4_nax_moe_prefill_impl<IS_MCG, BPW_MODE, IS_P64, 4u>(act_rot, desc_d, buckets, bucket_pairs, bucket_count, sums_d, a.moe_inter, a.hidden, tg.x, tg.y, sg, lane, tid, Xs); \
}

#endif
