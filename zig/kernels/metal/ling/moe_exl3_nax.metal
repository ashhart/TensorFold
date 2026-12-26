// Metal 4 NAX direct-L1 2.5 bpw EXL3 MoE matmul (mul1 + mcg, m1/m8/m16 decode + p32/p64 prefill) and bucketer.
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LingExl3NaxArgs {
    uint rows, hidden, num_experts, top_k, moe_inter, use_buckets;
};
static_assert(sizeof(LingExl3NaxArgs) == 24, "LingExl3NaxArgs ABI size mismatch");

struct LingExl3Expert {
    const device uchar* trellis;
    const device ushort* su;
    const device ushort* sv;
    const device half* bias;
    ulong tile_k_stride, tile_n_stride;
    uint halves, codebook, su_signs, sv_signs, has_bias, reserved;
};
static_assert(sizeof(LingExl3Expert) == 72, "LingExl3Expert ABI size mismatch");

struct LingExl3Bucket {
    uint expert, offset, count, pad;
};
static_assert(sizeof(LingExl3Bucket) == 16, "LingExl3Bucket ABI size mismatch");

// Group active (row, slot) pairs by expert id into NAX buckets (256-thread prefix scan, up to 512 experts).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_exl3_bucket(
    const device int* picks [[buffer(0)]],
    device LingExl3Bucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* bucket_count [[buffer(3)]],
    device uint* pair_to_slot [[buffer(4)]],
    constant LingExl3NaxArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint sg_cnt[8], sg_bkt[8];
    const uint ne = min(a.num_experts, 512u), pairs = a.rows * a.top_k;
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
    const uint nb0 = (c0 + bmax - 1u) >> bsh, nb1 = (c1 + bmax - 1u) >> bsh, nb_sum = nb0 + nb1;
    const uint pc = simd_prefix_exclusive_sum(c_sum), pb = simd_prefix_exclusive_sum(nb_sum);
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
    const uint off0 = sg_cnt[sg] + pc, bo0 = sg_bkt[sg] + pb;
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

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline short2 ling_nax_frag_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline half ling_nax_mcg_half(uint s) {
    const uint x = ((s * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const half2 p = as_type<half2>(x);
    return p.x + p.y;
}

inline half2 ling_nax_mul1_h2(uint s0, uint s1) {
    const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
    const ushort2 t0 = as_type<ushort2>((x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu));
    const ushort2 t1 = as_type<ushort2>((x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu));
    return fma(as_type<half2>(ushort2(0x6400u | (t0.x + t0.y), 0x6400u | (t1.x + t1.y))),
               half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
}

// Direct-L1 coalesced 32-bit 2.5 bpw (halves=5, 20 uint32/tile, 160B pair) NAX fragment decode.
inline void ling_nax_2p5_addr(
    uint hy, ushort lane,
    thread ushort& wi0, thread ushort& wi1, thread ushort& wi2,
    thread uint& off0, thread uint& rsh0, thread uint& cm0
) {
    const uint st0 = (5u * (((4u * hy + 2u * (uint(lane) & 1u)) * 8u + ((uint(lane) & 8u) >> 2)) >> 1) + 626u) % 640u;
    wi0 = ushort(st0 >> 5);
    wi1 = (wi0 + 1u == 20u) ? ushort(0u) : ushort(wi0 + 1u);
    wi2 = (wi1 + 1u == 20u) ? ushort(0u) : ushort(wi1 + 1u);
    off0 = st0 & 31u;
    rsh0 = (32u - off0) & 31u;
    cm0 = (off0 != 0u) ? 0xFFFFFFFFu : 0u;
}

template <bool IS_MCG, typename R>
inline void ling_nax_decode_2p5bpw_dev(
    const device uint* t0, ushort lane, ushort wi0, ushort wi1, ushort wi2, uint off0, uint rsh0, uint cm0, thread R& right
) {
    const uint raw0 = (lane < 20u) ? t0[lane] : 0u;
    const uint raw1 = (lane < 20u) ? t0[20u + lane] : 0u;
    auto pair = [&](uint sa, uint sb) -> half2 {
        if constexpr (IS_MCG) return half2(ling_nax_mcg_half(sa), ling_nax_mcg_half(sb));
        else return ling_nax_mul1_h2(sa, sb);
    };
    auto decode_one = [&](uint raw, uint base) {
        const uint w0 = simd_shuffle(raw, wi0), w1 = simd_shuffle(raw, wi1), w2 = simd_shuffle(raw, wi2);
        const uint u0 = (w0 << off0) | ((w1 >> rsh0) & cm0);
        const uint u1 = (w1 << off0) | ((w2 >> rsh0) & cm0);
        const uint mid = (u0 << 20) | (u1 >> 12);
        half2 h;
        h = pair(uint(ushort(u0 >> 16)), uint(ushort(u0 >> 13)));   right[base + 0u] = h.x; right[base + 1u] = h.y;
        h = pair(uint(ushort(u0 >> 6)), uint(ushort(u0 >> 3)));     right[base + 4u] = h.x; right[base + 5u] = h.y;
        h = pair(uint(ushort(mid >> 16)), uint(ushort(mid >> 13))); right[base + 2u] = h.x; right[base + 3u] = h.y;
        h = pair(uint(ushort(mid >> 6)), uint(ushort(mid >> 3)));   right[base + 6u] = h.x; right[base + 7u] = h.y;
    };
    decode_one(raw0, 0u);
    decode_one(raw1, 8u);
}

// Decode and small-batch (m1 / m8 / m16) 2.5 bpw EXL3 NAX matmul (160B tile pair).
template <bool IS_MCG, uint SK, uint MAX_M>
inline void ling_nax_moe_2p5_impl(
    const device half* X, const device LingExl3Expert* desc, const device int* picks,
    const device LingExl3Bucket* buckets, const device uint* bucket_pairs, const device uint* bucket_count,
    device half* sums, uint k_dim, uint n_dim, uint num_experts, uint tg_x, uint tg_y,
    ushort sg, ushort lane, threadgroup float* part
) {
    constexpr bool BUCKETED = (MAX_M > 1u);
    uint expert = 0u, b_off = 0u, count = 1u;
    if constexpr (BUCKETED) {
        if (tg_y >= bucket_count[0]) return;
        const LingExl3Bucket b = buckets[tg_y];
        expert = b.expert; b_off = b.offset; count = b.count;
    } else {
        const int e = picks[tg_y];
        if (e < 0 || uint(e) >= num_experts) {
            if (sg == 0u) sums[ulong(tg_y) * n_dim + 32u * tg_x + lane] = half(0.0);
            return;
        }
        expert = uint(e);
    }
    constexpr uint TILE_B = 160u;
    const device LingExl3Expert* d = desc + expert;
    const uint w0 = 32u * tg_x, k_tiles = k_dim >> 4;
    const uint kt0 = (k_tiles * uint(sg)) / SK, kt1 = (k_tiles * (uint(sg) + 1u)) / SK, steps = kt1 - kt0;
    const short2 home = ling_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    ushort wi0 = 0u, wi1 = 0u, wi2 = 0u; uint off0 = 0u, rsh0 = 0u, cm0 = 0u;
    ling_nax_2p5_addr(hy, lane, wi0, wi1, wi2, off0, rsh0, cm0);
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
        ling_nax_decode_2p5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), lane, wi0, wi1, wi2, off0, rsh0, cm0, right);
        r0 += TILE_B;
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        op.run(left, right, acc);
    }
    if (live0) {
        const uint b = (uint(sg) * MAX_M + hy) * 32u + hx;
        for (short e = 0; e < 4; ++e) { part[b + uint(e)] = acc[e]; part[b + 16u + uint(e)] = acc[8 + e]; }
    }
    if constexpr (HAS_HI) if (live1) {
        const uint b1 = (uint(sg) * MAX_M + hy + 8u) * 32u + hx;
        for (short e = 0; e < 4; ++e) { part[b1 + uint(e)] = acc[4 + e]; part[b1 + 16u + uint(e)] = acc[12 + e]; }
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

// Prefill grouped 2.5 bpw EXL3 NAX matmul (IS_P64: bmax=64 Xs[2][64][36]; else bmax=32 Xs[2][32][36]).
template <bool IS_MCG, bool IS_P64>
static inline void ling_nax_moe_prefill_2p5_impl(
    const device half* X, const device LingExl3Expert* desc, const device LingExl3Bucket* buckets,
    const device uint* bucket_pairs, const device uint* bucket_count, device half* sums,
    uint k_dim, uint n_dim, uint tg_x, uint tg_y, ushort sg, ushort lane, uint tid, threadgroup half* Xs
) {
    (void)bucket_pairs;
    if (tg_y >= bucket_count[0]) return;
    const uint tile_n = tg_x * 4u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < n_dim;
    const LingExl3Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count;
    constexpr uint TILE_B = 160u, XLD = 36u, BM = IS_P64 ? 64u : 32u;
    const device LingExl3Expert* d = desc + b.expert;
    const uint k_tiles = k_dim >> 4;
    const short2 home = ling_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    ushort wi0 = 0u, wi1 = 0u, wi2 = 0u; uint off0 = 0u, rsh0 = 0u, cm0 = 0u;
    ling_nax_2p5_addr(hy, lane, wi0, wi1, wi2, off0, rsh0, cm0);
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

    const uint load_r0 = tid >> 2, load_r1 = load_r0 + 32u, load_c = (tid & 3u) << 3;
    const bool load_ok0 = load_r0 < count, load_ok1 = IS_P64 && (load_r1 < count);
    const device half* x_base0 = X + ulong(b_off + (load_ok0 ? load_r0 : 0u)) * k_dim + load_c;
    const device half* x_base1 = X + ulong(b_off + (load_ok1 ? load_r1 : 0u)) * k_dim + load_c;
    auto load_x = [&](threadgroup half* Xb, uint step) {
        const uint k0 = step * 16u;
        const bool has_s1 = (step + 1u) < k_tiles;
        *(threadgroup half4*)(Xb + load_r0 * XLD + load_c) = load_ok0 ? *(const device half4*)(x_base0 + k0) : half4(half(0.0));
        *(threadgroup half4*)(Xb + load_r0 * XLD + load_c + 4u) = (load_ok0 && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base0 + k0 + 4u) : half4(half(0.0));
        if constexpr (IS_P64) {
            if (has_m2) {
                *(threadgroup half4*)(Xb + load_r1 * XLD + load_c) = load_ok1 ? *(const device half4*)(x_base1 + k0) : half4(half(0.0));
                *(threadgroup half4*)(Xb + load_r1 * XLD + load_c + 4u) = (load_ok1 && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base1 + k0 + 4u) : half4(half(0.0));
            }
        }
    };
    if (k_tiles > 0u) load_x(Xs, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 0u; step < k_tiles; step += 2u) {
        const uint cur = (step >> 1) & 1u, nxt = cur ^ 1u;
        const bool has_s1 = (step + 1u) < k_tiles, has_next = (step + 2u) < k_tiles;
        threadgroup half* Xcur = Xs + cur * (BM * XLD);
        if (has_next) load_x(Xs + nxt * (BM * XLD), step + 2u);
        if (active_sg) {
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                if (sub == 1u && !has_s1) break;
                ling_nax_decode_2p5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), lane, wi0, wi1, wi2, off0, rsh0, cm0, right);
                r0 += TILE_B;
                run_m(Xcur, 0u, sub * 16u, acc0);
                if (has_m1) run_m(Xcur, 16u, sub * 16u, acc1);
                if constexpr (IS_P64) {
                    if (has_m2) run_m(Xcur, 32u, sub * 16u, acc2);
                    if (has_m3) run_m(Xcur, 48u, sub * 16u, acc3);
                }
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
    if constexpr (IS_P64) {
        if (has_m2) { store_pair(hy + 32u, acc2, 0, 8); store_pair(hy + 40u, acc2, 4, 12); }
        if (has_m3) { store_pair(hy + 48u, acc3, 0, 8); store_pair(hy + 56u, acc3, 4, 12); }
    }
}

#define LING_NAX_GU_KERNEL(NAME, IS_MCG, SK_V, NT_V, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(NT_V)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device LingExl3Expert* desc_g [[buffer(2)]], const device LingExl3Expert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device LingExl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device half* sums_g [[buffer(8)]], device half* sums_u [[buffer(9)]], \
    constant LingExl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    if (tg.z == 0u) ling_nax_moe_2p5_impl<IS_MCG, SK_V, MAX_M>(x_rot_g, desc_g, picks, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.x, tg.y, sg, lane, part); \
    else ling_nax_moe_2p5_impl<IS_MCG, SK_V, MAX_M>(x_rot_u, desc_u, picks, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.x, tg.y, sg, lane, part); \
}

#define LING_NAX_DOWN_KERNEL(NAME, IS_MCG, SK_V, NT_V, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(NT_V)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device LingExl3Expert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device LingExl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device half* sums_d [[buffer(6)]], constant LingExl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    ling_nax_moe_2p5_impl<IS_MCG, SK_V, MAX_M>(act_rot, desc_d, picks, buckets, bucket_pairs, bucket_count, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.x, tg.y, sg, lane, part); \
}

#define LING_NAX_GU_P_KERNEL(NAME, IS_MCG, IS_P64, XS_N) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device LingExl3Expert* desc_g [[buffer(2)]], const device LingExl3Expert* desc_u [[buffer(3)]], \
    const device int* picks [[buffer(4)]], const device LingExl3Bucket* buckets [[buffer(5)]], \
    const device uint* bucket_pairs [[buffer(6)]], const device uint* bucket_count [[buffer(7)]], \
    device half* sums_g [[buffer(8)]], device half* sums_u [[buffer(9)]], constant LingExl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    (void)picks; threadgroup half Xs[XS_N]; \
    if (tg.z == 0u) ling_nax_moe_prefill_2p5_impl<IS_MCG, IS_P64>(x_rot_g, desc_g, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
    else ling_nax_moe_prefill_2p5_impl<IS_MCG, IS_P64>(x_rot_u, desc_u, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, tid, Xs); \
}

#define LING_NAX_DOWN_P_KERNEL(NAME, IS_MCG, IS_P64, XS_N) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device LingExl3Expert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device LingExl3Bucket* buckets [[buffer(3)]], \
    const device uint* bucket_pairs [[buffer(4)]], const device uint* bucket_count [[buffer(5)]], \
    device half* sums_d [[buffer(6)]], constant LingExl3NaxArgs& a [[buffer(7)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    (void)picks; threadgroup half Xs[XS_N]; \
    ling_nax_moe_prefill_2p5_impl<IS_MCG, IS_P64>(act_rot, desc_d, buckets, bucket_pairs, bucket_count, sums_d, a.moe_inter, a.hidden, tg.x, tg.y, sg, lane, tid, Xs); \
}

LING_NAX_GU_KERNEL(tf_ling_exl3_nax_gu_m1_mul1_2p5bpw, false, 8u, 256, 1u, 256u)
LING_NAX_GU_KERNEL(tf_ling_exl3_nax_gu_m8_mul1_2p5bpw, false, 8u, 256, 8u, 2048u)
LING_NAX_GU_KERNEL(tf_ling_exl3_nax_gu_m16_mul1_2p5bpw, false, 8u, 256, 16u, 4096u)
LING_NAX_DOWN_KERNEL(tf_ling_exl3_nax_down_m1_mul1_2p5bpw, false, 4u, 128, 1u, 128u)
LING_NAX_DOWN_KERNEL(tf_ling_exl3_nax_down_m8_mul1_2p5bpw, false, 4u, 128, 8u, 1024u)
LING_NAX_DOWN_KERNEL(tf_ling_exl3_nax_down_m16_mul1_2p5bpw, false, 4u, 128, 16u, 2048u)
LING_NAX_GU_KERNEL(tf_ling_exl3_nax_gu_m1_mcg_2p5bpw, true, 8u, 256, 1u, 256u)
LING_NAX_GU_KERNEL(tf_ling_exl3_nax_gu_m8_mcg_2p5bpw, true, 8u, 256, 8u, 2048u)
LING_NAX_GU_KERNEL(tf_ling_exl3_nax_gu_m16_mcg_2p5bpw, true, 8u, 256, 16u, 4096u)
LING_NAX_DOWN_KERNEL(tf_ling_exl3_nax_down_m1_mcg_2p5bpw, true, 4u, 128, 1u, 128u)
LING_NAX_DOWN_KERNEL(tf_ling_exl3_nax_down_m8_mcg_2p5bpw, true, 4u, 128, 8u, 1024u)
LING_NAX_DOWN_KERNEL(tf_ling_exl3_nax_down_m16_mcg_2p5bpw, true, 4u, 128, 16u, 2048u)
LING_NAX_GU_P_KERNEL(tf_ling_exl3_nax_gu_p32_mul1_2p5bpw, false, false, 2u * 32u * 36u)
LING_NAX_DOWN_P_KERNEL(tf_ling_exl3_nax_down_p32_mul1_2p5bpw, false, false, 2u * 32u * 36u)
LING_NAX_GU_P_KERNEL(tf_ling_exl3_nax_gu_p64_mul1_2p5bpw, false, true, 2u * 64u * 36u)
LING_NAX_DOWN_P_KERNEL(tf_ling_exl3_nax_down_p64_mul1_2p5bpw, false, true, 2u * 64u * 36u)
LING_NAX_GU_P_KERNEL(tf_ling_exl3_nax_gu_p32_mcg_2p5bpw, true, false, 2u * 32u * 36u)
LING_NAX_DOWN_P_KERNEL(tf_ling_exl3_nax_down_p32_mcg_2p5bpw, true, false, 2u * 32u * 36u)
LING_NAX_GU_P_KERNEL(tf_ling_exl3_nax_gu_p64_mcg_2p5bpw, true, true, 2u * 64u * 36u)
LING_NAX_DOWN_P_KERNEL(tf_ling_exl3_nax_down_p64_mcg_2p5bpw, true, true, 2u * 64u * 36u)
#undef LING_NAX_GU_KERNEL
#undef LING_NAX_DOWN_KERNEL
#undef LING_NAX_GU_P_KERNEL
#undef LING_NAX_DOWN_P_KERNEL
#endif
