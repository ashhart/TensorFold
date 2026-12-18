// Metal 4 NAX EXL3 MoE prefill kernels concatenated into ling_sources.nax.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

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

// Fused raw-BF16 load + per-expert su sign + 128-pt Hadamard + grouped EXL3 NAX matmul.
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

#endif
