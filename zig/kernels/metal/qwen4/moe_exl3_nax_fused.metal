// Fused raw-BF16 Hadamard input rotation + grouped EXL3 NAX gate/up prefill matmul (appended to moe_exl3_nax.metal).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Direct-L1 coalesced 32-bit 2.5 bpw (halves == 5) NAX tile decode (20 words/tile, simd_shuffle, zero branches).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_2p5bpw_dev(
    const device uint* t0, ushort lane, ushort wi0, ushort wi1, ushort wi2, uint off0, uint rsh0, thread R& right
) {
    const uint raw0 = (lane < 20u) ? t0[lane] : 0u;
    const uint raw1 = (lane < 20u) ? t0[20u + lane] : 0u;
    auto pair = [&](uint sa, uint sb) -> half2 {
        if constexpr (IS_MCG) return half2(q4_nax_mcg_half(sa), q4_nax_mcg_half(sb));
        else return q4_nax_mul1_h2(sa, sb);
    };
    auto decode_one = [&](uint raw, uint base) {
        const uint w0 = simd_shuffle(raw, wi0), w1 = simd_shuffle(raw, wi1), w2 = simd_shuffle(raw, wi2);
        const uint u0 = (w0 << off0) | (w1 >> rsh0), u1 = (w1 << off0) | (w2 >> rsh0);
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

Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mcg, true, 0u, false, 32u * 20u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mcg, true, 0u, false, 32u * 20u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1, false, 0u, false, 32u * 20u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mul1, false, 0u, false, 32u * 20u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_8bpw, false, 1u, false, 32u * 20u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mul1_8bpw, false, 1u, false, 32u * 20u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mcg, true, 0u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mcg, true, 0u, true, 2u * 64u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1, false, 0u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mul1, false, 0u, true, 2u * 64u * 36u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_8bpw, false, 1u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mul1_8bpw, false, 1u, true, 2u * 64u * 36u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m1_mul1_2p5bpw, false, 2u, 1u, 256u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m8_mul1_2p5bpw, false, 2u, 8u, 2048u)
Q4_NAX_GU_KERNEL(qwen4_moe_exl3_nax_gu_m16_mul1_2p5bpw, false, 2u, 16u, 4096u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m1_mul1_2p5bpw, false, 2u, 1u, 128u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m8_mul1_2p5bpw, false, 2u, 8u, 1024u)
Q4_NAX_DOWN_KERNEL(qwen4_moe_exl3_nax_down_m16_mul1_2p5bpw, false, 2u, 16u, 2048u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_2p5bpw, false, 2u, false, 32u * 20u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p32_mul1_2p5bpw, false, 2u, false, 32u * 20u)
Q4_NAX_GU_P_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_2p5bpw, false, 2u, true, 2u * 64u * 36u)
Q4_NAX_DOWN_P_KERNEL(qwen4_moe_exl3_nax_down_p64_mul1_2p5bpw, false, 2u, true, 2u * 64u * 36u)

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

// Eliminates rot_gu_in DRAM round-trip for rows >= 32 while keeping exact SK=8 split-K reduction order.
template <bool IS_MCG, uint BPW_MODE, bool IS_P64, uint SK>
static inline void q4_nax_moe_prefill_gu_fused_impl(
    const device ushort* x_raw, const device Qwen4Exl3NaxExpert* desc, const device Qwen4Exl3Bucket* buckets,
    const device uint* bucket_pairs, const device uint* bucket_count, device float* sums,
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

    constexpr uint TILE_B = (BPW_MODE == 1u) ? 512u : ((BPW_MODE == 2u) ? 160u : 256u);
    constexpr uint XLD = 132u;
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
                if constexpr (BPW_MODE == 1u) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
                else if constexpr (BPW_MODE == 2u) q4_nax_decode_2p5bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), lane, wi0_25, wi1_25, wi2_25, off0_25, rsh0_25, right);
                else q4_nax_decode_4bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), s0, s1, s2, sl, right);
                r0 += TILE_B;
                run_m(0u, sub * 16u, acc0);
                if (has_m1) run_m(16u, sub * 16u, acc1);
                if (has_m2) run_m(32u, sub * 16u, acc2);
                if (has_m3) run_m(48u, sub * 16u, acc3);
                finish_kt((kb >> 4) + sub + 1u);
            }
        }
        if (kb + 128u < k_dim) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define Q4_NAX_GU_PFUSED_KERNEL(NAME, IS_MCG, BPW_MODE, IS_P64, MAX_M) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device ushort* x_raw [[buffer(0)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(1)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(2)]], \
    const device Qwen4Exl3Bucket* buckets [[buffer(3)]], const device uint* bucket_pairs [[buffer(4)]], \
    const device uint* bucket_count [[buffer(5)]], device float* sums_g [[buffer(6)]], device float* sums_u [[buffer(7)]], \
    constant Qwen4Exl3NaxArgs& a [[buffer(8)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half Xs[(MAX_M) * 132u]; \
    threadgroup uint row_ids[MAX_M]; \
    if (tg.z == 0u) q4_nax_moe_prefill_gu_fused_impl<IS_MCG, BPW_MODE, IS_P64, 8u>(x_raw, desc_g, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, tid, Xs, row_ids); \
    else q4_nax_moe_prefill_gu_fused_impl<IS_MCG, BPW_MODE, IS_P64, 8u>(x_raw, desc_u, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, tid, Xs, row_ids); \
}

Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mcg_fused, true, 0u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_fused, false, 0u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused, false, 1u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_2p5bpw_fused, false, 2u, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mcg_fused, true, 0u, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_fused, false, 0u, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused, false, 1u, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_2p5bpw_fused, false, 2u, true, 64u)

// Device-coherent last-arriving-TG barrier with automatic counter reset to 0.
inline bool q4_nax_last_tg(device atomic_uint* c, uint expect, uint tid, threadgroup uint* flag) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        const uint seen = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
        const bool last = (seen + 1u == expect);
        if (last) atomic_store_explicit(c, 0u, memory_order_relaxed);
        *flag = last ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool last = (*flag != 0u);
    if (last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    return last;
}

// TG-staged 4.0 bpw NAX fragment decode (64-bit funnel shift + ushort2 half2 FMA, 0-ULP bit-exact).
template <bool IS_MCG, typename R>
inline void q4_nax_decode_4bpw_tg(const threadgroup uint* t0, uint s0, uint s1, uint s2, uint sl, thread R& right) {
    const threadgroup uint* t1 = t0 + 32u;
    const uint a0 = t0[s0], a1 = t0[s1], a2 = t0[s2];
    const uint b0 = t1[s0], b1 = t1[s1], b2 = t1[s2];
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

// 1-row EXL3 NAX matmul into coherent(device) sums (4-bit coalesced uint4->TG staging, 0-ULP bit-exact).
template <bool IS_MCG, bool IS_8BPW, uint SK>
inline void q4_nax_moe_m1_body(
    const device half* X, const device Qwen4Exl3NaxExpert* desc, const device int* picks,
    coherent(device) device float* sums, uint k_dim, uint n_dim, uint num_experts,
    uint tg_x, uint slot, ushort sg, ushort lane, threadgroup float* part, threadgroup uint* tbuf
) {
    const int e_i = picks[slot];
    if (e_i < 0 || uint(e_i) >= num_experts) {
        if (sg == 0u) sums[ulong(slot) * n_dim + 32u * tg_x + uint(lane)] = 0.0f;
        return;
    }
    constexpr uint TILE_B = IS_8BPW ? 512u : 256u;
    const device Qwen4Exl3NaxExpert* d = desc + uint(e_i);
    const uint w0 = 32u * tg_x, k_tiles = k_dim >> 4;
    const uint kt0 = (k_tiles * uint(sg)) / SK, kt1 = (k_tiles * (uint(sg) + 1u)) / SK, steps = kt1 - kt0;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
    const uint sl = uint(lane) & 8u, w0_8 = 8u * hy + 4u * (uint(lane) & 1u);
    const bool hi_8 = (sl != 0u);
    const uint idx8_p = ((w0_8 >> 2) + 15u) & 15u;
    const ushort wm8_src = ushort(((idx8_p & 8u) << 1) | (idx8_p & 7u));
    const device uchar* r0 = d->trellis + ulong(tg_x) * d->tile_n_stride + ulong(kt0) * ulong(TILE_B);
    const bool live0 = (hy == 0u);
    const device half* x0 = X + ulong(slot) * k_dim + hx + 16u * kt0;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
    if constexpr (!IS_8BPW) {
        threadgroup uint* st = tbuf + uint(sg) * 128u;
        const uint pairs = steps & ~1u;
        if (pairs > 0u) {
            uint4 reg = reinterpret_cast<const device uint4*>(r0)[lane];
            r0 += 2u * TILE_B;
            for (uint step = 0u; step < pairs; step += 2u) {
                reinterpret_cast<threadgroup uint4*>(st)[lane] = reg;
                if (step + 2u < pairs) {
                    reg = reinterpret_cast<const device uint4*>(r0)[lane];
                    r0 += 2u * TILE_B;
                }
                const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
                const half4 lx1 = live0 ? *(const device half4*)(x0 + 16u) : half4(half(0.0));
                x0 += 32u;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                q4_nax_decode_4bpw_tg<IS_MCG>(st, s0, s1, s2, sl, right);
                left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
                op.run(left, right, acc);
                q4_nax_decode_4bpw_tg<IS_MCG>(st + 64u, s0, s1, s2, sl, right);
                left[0] = lx1[0]; left[1] = lx1[1]; left[2] = lx1[2]; left[3] = lx1[3];
                op.run(left, right, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if ((steps & 1u) != 0u) {
            if (lane < 16u) reinterpret_cast<threadgroup uint4*>(st)[lane] = reinterpret_cast<const device uint4*>(r0)[lane];
            const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
            simdgroup_barrier(mem_flags::mem_threadgroup);
            q4_nax_decode_4bpw_tg<IS_MCG>(st, s0, s1, s2, sl, right);
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            op.run(left, right, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (uint step = 0u; step < steps; ++step) {
            const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0));
            x0 += 16u;
            q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
            r0 += TILE_B;
            left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
            op.run(left, right, acc);
        }
    }
    if (live0) {
        const uint b = uint(sg) * 32u + hx;
        for (short e = 0; e < 4; ++e) {
            part[b + uint(e)] = acc[e];
            part[b + 16u + uint(e)] = acc[8 + e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = part[lane];
        #pragma unroll
        for (uint o = 1u; o < SK; ++o) v += part[o * 32u + lane];
        sums[ulong(slot) * n_dim + w0 + lane] = v;
    }
}

// Fused 1-row gate/up NAX matmul + H128 + SwiGLU + down input rotation (0-ULP bit-exact to gu_m1 + swiglu_rot_in).
template <bool IS_MCG, bool IS_8BPW>
inline void q4_nax_gu_swiglu_m1_impl(
    const device half* x_rot_g, const device half* x_rot_u,
    const device Qwen4Exl3NaxExpert* desc_g, const device Qwen4Exl3NaxExpert* desc_u,
    const device Qwen4Exl3NaxExpert* desc_d, const device int* picks,
    coherent(device) device float* sums_g, coherent(device) device float* sums_u,
    device half* act_rot, device atomic_uint* cnt, constant Qwen4Exl3NaxArgs& a,
    uint3 tg, ushort sg, ushort lane, uint tid,
    threadgroup uint* tbuf, threadgroup float* part, threadgroup float* tmp, threadgroup uint* flag
) {
    const uint slot = tg.y, block = tg.x >> 2u, blocks = a.moe_inter >> 7u;
    if (tg.z == 0u) q4_nax_moe_m1_body<IS_MCG, IS_8BPW, 8u>(x_rot_g, desc_g, picks, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.x, slot, sg, lane, part, tbuf);
    else q4_nax_moe_m1_body<IS_MCG, IS_8BPW, 8u>(x_rot_u, desc_u, picks, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.x, slot, sg, lane, part, tbuf);
    if (!q4_nax_last_tg(cnt + slot * blocks + block, 8u, tid, flag)) return;
    const int expert_i = picks[slot];
    if (expert_i < 0 || uint(expert_i) >= a.num_experts) return;
    const uint expert = uint(expert_i), base = block * 128u;
    if (sg == 0u) {
        const device Qwen4Exl3NaxExpert* dg = desc_g + expert;
        const coherent(device) device float* pg = sums_g + ulong(slot) * a.moe_inter;
        float vg[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) vg[j] = pg[base + uint(lane) + 32u * j];
        q4_nax_hadamard128(vg, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            float og = (vg[j] * 0.08838834764831845f) * q4_nax_su_scale(dg->sv, n, dg->sv_signs);
            if (dg->has_bias) og += float(dg->bias[n]);
            const float gv = float(bfloat(og));
            const float ex = exp(-abs(gv));
            tmp[c] = float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex)));
        }
    } else if (sg == 1u) {
        const device Qwen4Exl3NaxExpert* du = desc_u + expert;
        const coherent(device) device float* pu = sums_u + ulong(slot) * a.moe_inter;
        float vu[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) vu[j] = pu[base + uint(lane) + 32u * j];
        q4_nax_hadamard128(vu, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            float ou = (vu[j] * 0.08838834764831845f) * q4_nax_su_scale(du->sv, n, du->sv_signs);
            if (du->has_bias) ou += float(du->bias[n]);
            tmp[128u + c] = float(bfloat(ou));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const device Qwen4Exl3NaxExpert* dd = desc_d + expert;
        float dv[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            dv[j] = float(bfloat(tmp[c] * tmp[128u + c])) * q4_nax_su_scale(dd->su, n, dd->su_signs);
        }
        q4_nax_hadamard128(dv, lane);
        device half* dst = act_rot + ulong(slot) * a.moe_inter;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) dst[base + uint(lane) + 32u * j] = half(dv[j] * 0.08838834764831845f);
    }
}

// Fused 1-row down NAX matmul + H128 + weighted combine + optional shared gate (0-ULP bit-exact to down_m1 + combine).
template <bool IS_MCG, bool IS_8BPW>
inline void q4_nax_down_comb_m1_impl(
    const device half* act_rot, const device Qwen4Exl3NaxExpert* desc_d, const device int* picks,
    const device bfloat* weights, const device bfloat* shared_out, const device bfloat* shared_gate,
    coherent(device) device float* sums_d, device bfloat* out, device atomic_uint* cnt,
    constant Qwen4Exl3NaxArgs& a, uint2 tg, ushort sg, ushort lane, uint tid,
    threadgroup uint* tbuf, threadgroup float* part, threadgroup float* slot_vals, threadgroup uint* flag
) {
    q4_nax_moe_m1_body<IS_MCG, IS_8BPW, 4u>(act_rot, desc_d, picks, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.x, tg.y, sg, lane, part, tbuf);
    const uint block = tg.x >> 2u;
    if (!q4_nax_last_tg(cnt + block, 4u * a.top_k, tid, flag)) return;
    const uint base = block * 128u, chunks = (a.top_k + 7u) >> 3u;
    float acc_hi = 0.0f;
    for (uint ch = 0u; ch < chunks; ++ch) {
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint sc = sub * 4u + uint(sg), s = ch * 8u + sc;
            if (s < a.top_k) {
                const int expert_i = picks[s];
                if (expert_i >= 0 && uint(expert_i) < a.num_experts) {
                    const device Qwen4Exl3NaxExpert* dd = desc_d + uint(expert_i);
                    const coherent(device) device float* sr = sums_d + ulong(s) * a.hidden;
                    float v[4];
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) v[j] = sr[base + uint(lane) + 32u * j];
                    q4_nax_hadamard128(v, lane);
                    const float w = float(weights[s]);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const uint c = uint(lane) + 32u * j, col = base + c;
                        float val = (v[j] * 0.08838834764831845f) * q4_nax_su_scale(dd->sv, col, dd->sv_signs);
                        if (dd->has_bias) val += float(dd->bias[col]);
                        slot_vals[sc * 128u + c] = float(bfloat(float(bfloat(val)) * w));
                    }
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) slot_vals[sc * 128u + uint(lane) + 32u * j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint take = min(8u, a.top_k - ch * 8u);
        float acc = (ch == 0u) ? 0.0f : acc_hi;
        for (uint i = 0u; i < take; ++i) acc += slot_vals[i * 128u + tid];
        acc_hi = acc;
        if (ch + 1u < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if ((a.use_buckets & 1u) != 0u) {
        const bfloat g = bfloat(1.0f / (1.0f + precise::exp(-float(shared_gate[0]))));
        const bfloat gated = bfloat(float(shared_out[base + tid]) * float(g));
        out[base + tid] = bfloat(float(bfloat(acc_hi)) + float(gated));
    } else {
        out[base + tid] = bfloat(acc_hi);
    }
}

#define Q4_NAX_R1_GU_KERNEL(NAME, IS_MCG, IS_8BPW) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device half* x_rot_g [[buffer(0)]], const device half* x_rot_u [[buffer(1)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(2)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(3)]], \
    const device Qwen4Exl3NaxExpert* desc_d [[buffer(4)]], const device int* picks [[buffer(5)]], \
    coherent(device) device float* sums_g [[buffer(6)]], coherent(device) device float* sums_u [[buffer(7)]], \
    device half* act_rot [[buffer(8)]], device atomic_uint* cnt [[buffer(9)]], constant Qwen4Exl3NaxArgs& a [[buffer(10)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { uint tbuf[8u * 128u]; float part[256u]; float tmp[256u]; } sm; \
    threadgroup uint flag; \
    q4_nax_gu_swiglu_m1_impl<IS_MCG, IS_8BPW>(x_rot_g, x_rot_u, desc_g, desc_u, desc_d, picks, sums_g, sums_u, act_rot, cnt, a, tg, sg, lane, tid, sm.tbuf, sm.part, sm.tmp, &flag); \
}

#define Q4_NAX_R1_DOWN_KERNEL(NAME, IS_MCG, IS_8BPW) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Exl3NaxExpert* desc_d [[buffer(1)]], \
    const device int* picks [[buffer(2)]], const device bfloat* weights [[buffer(3)]], \
    const device bfloat* shared_out [[buffer(4)]], const device bfloat* shared_gate [[buffer(5)]], \
    coherent(device) device float* sums_d [[buffer(6)]], device bfloat* out [[buffer(7)]], \
    device atomic_uint* cnt [[buffer(8)]], constant Qwen4Exl3NaxArgs& a [[buffer(9)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { uint tbuf[4u * 128u]; float part[128u]; float slot_vals[8u * 128u]; } sm; \
    threadgroup uint flag; \
    q4_nax_down_comb_m1_impl<IS_MCG, IS_8BPW>(act_rot, desc_d, picks, weights, shared_out, shared_gate, sums_d, out, cnt, a, tg, sg, lane, tid, sm.tbuf, sm.part, sm.slot_vals, &flag); \
}

Q4_NAX_R1_GU_KERNEL(qwen4_moe_exl3_nax_gu_swiglu_m1_mcg, true, false)
Q4_NAX_R1_GU_KERNEL(qwen4_moe_exl3_nax_gu_swiglu_m1_mul1, false, false)
Q4_NAX_R1_GU_KERNEL(qwen4_moe_exl3_nax_gu_swiglu_m1_mul1_8bpw, false, true)
Q4_NAX_R1_DOWN_KERNEL(qwen4_moe_exl3_nax_down_comb_m1_mcg, true, false)
Q4_NAX_R1_DOWN_KERNEL(qwen4_moe_exl3_nax_down_comb_m1_mul1, false, false)
Q4_NAX_R1_DOWN_KERNEL(qwen4_moe_exl3_nax_down_comb_m1_mul1_8bpw, false, true)
#undef Q4_NAX_R1_GU_KERNEL
#undef Q4_NAX_R1_DOWN_KERNEL

#endif
