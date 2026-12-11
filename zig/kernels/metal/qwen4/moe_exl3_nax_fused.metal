// Fused raw-BF16 Hadamard input rotation + grouped EXL3 NAX gate/up prefill matmul (appended to moe_exl3_nax.metal).
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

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

// Eliminates the separate rot_gu_in DRAM round-trip for rows >= 32 by rotating each 128-wide K-slice in TG SRAM.
template <bool IS_MCG, bool IS_8BPW, bool IS_P64>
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

    constexpr uint TILE_B = IS_8BPW ? 512u : 256u;
    constexpr uint XLD = 132u;
    const device Qwen4Exl3NaxExpert* d = desc + b.expert;
    const short2 home = q4_nax_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y);
    const uint s0 = (4u * hy + 2u * (uint(lane) & 1u) + 31u) & 31u, s1 = (s0 + 1u) & 31u, s2 = (s0 + 2u) & 31u;
    const uint sl = uint(lane) & 8u, w0_8 = 8u * hy + 4u * (uint(lane) & 1u);
    const bool hi_8 = (sl != 0u);
    const uint idx8_p = ((w0_8 >> 2) + 15u) & 15u;
    const ushort wm8_src = ushort(((idx8_p & 8u) << 1) | (idx8_p & 7u));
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

    auto run_m = [&](uint mb, uint bk_off, decltype(acc0)& cc) {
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
                if constexpr (IS_8BPW) q4_nax_decode_8bpw_dev<IS_MCG>(reinterpret_cast<const device uint*>(r0), w0_8, hi_8, wm8_src, right);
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
    auto store_pair = [&](uint row_in_b, const decltype(acc0)& cc, short lo_base, short hi_base) {
        if (row_in_b >= count) return;
        device float* out = sums + ulong(b_off + row_in_b) * n_dim + w0 + hx;
        *(device float4*)out = float4(cc[lo_base], cc[lo_base + 1], cc[lo_base + 2], cc[lo_base + 3]);
        *(device float4*)(out + 16u) = float4(cc[hi_base], cc[hi_base + 1], cc[hi_base + 2], cc[hi_base + 3]);
    };
    store_pair(hy, acc0, 0, 8); store_pair(hy + 8u, acc0, 4, 12);
    if (has_m1) { store_pair(hy + 16u, acc1, 0, 8); store_pair(hy + 24u, acc1, 4, 12); }
    if constexpr (IS_P64) {
        if (has_m2) { store_pair(hy + 32u, acc2, 0, 8); store_pair(hy + 40u, acc2, 4, 12); }
        if (has_m3) { store_pair(hy + 48u, acc3, 0, 8); store_pair(hy + 56u, acc3, 4, 12); }
    }
}

#define Q4_NAX_GU_PFUSED_KERNEL(NAME, IS_MCG, IS_8BPW, IS_P64, MAX_M) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device ushort* x_raw [[buffer(0)]], \
    const device Qwen4Exl3NaxExpert* desc_g [[buffer(1)]], const device Qwen4Exl3NaxExpert* desc_u [[buffer(2)]], \
    const device Qwen4Exl3Bucket* buckets [[buffer(3)]], const device uint* bucket_pairs [[buffer(4)]], \
    const device uint* bucket_count [[buffer(5)]], device float* sums_g [[buffer(6)]], device float* sums_u [[buffer(7)]], \
    constant Qwen4Exl3NaxArgs& a [[buffer(8)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half Xs[(MAX_M) * 132u]; \
    threadgroup uint row_ids[MAX_M]; \
    if (tg.z == 0u) q4_nax_moe_prefill_gu_fused_impl<IS_MCG, IS_8BPW, IS_P64>(x_raw, desc_g, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, tid, Xs, row_ids); \
    else q4_nax_moe_prefill_gu_fused_impl<IS_MCG, IS_8BPW, IS_P64>(x_raw, desc_u, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, tid, Xs, row_ids); \
}

Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mcg_fused, true, false, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_fused, false, false, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p32_mul1_8bpw_fused, false, true, false, 32u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mcg_fused, true, false, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_fused, false, false, true, 64u)
Q4_NAX_GU_PFUSED_KERNEL(qwen4_moe_exl3_nax_gu_p64_mul1_8bpw_fused, false, true, true, 64u)

#endif
