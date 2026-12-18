// Metal 4 NAX EXL3 MoE 8-SG prefill kernels concatenated into ling_sources.nax.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Software-pipelined 8-SG (BN=256) K=64 double-buffered EXL3 3/4bpw mcg/mul1 prefill.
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
