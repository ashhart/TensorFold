// Metal 4 NAX bucketed m8/m16 decode, epilogues, and p32/p64 prefill FITQ 2.0 MoE kernels.

// Post-GU epilogue: scale*s_row -> H128 -> sign_out -> SwiGLU -> down.sign_in -> H128 -> half act_rot.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_fitq2_swiglu_rot_in(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device Qwen4Fitq2NaxExpert* desc_g [[buffer(2)]],
    const device Qwen4Fitq2NaxExpert* desc_u [[buffer(3)]],
    const device Qwen4Fitq2NaxExpert* desc_d [[buffer(4)]],
    const device int* picks [[buffer(5)]],
    device half* act_rot [[buffer(6)]],
    constant Qwen4Fitq2NaxArgs& a [[buffer(7)]],
    const device uint* bucket_pairs [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint slot = tg.y, blk = tg.x * 4u + uint(sg), base = blk * 128u;
    if (slot >= a.rows * a.top_k || base >= a.moe_inter) return;
    const uint pair = ((a.flags & 2u) != 0u) ? bucket_pairs[slot] : slot;
    const int e_i = picks[pair];
    if (e_i < 0 || uint(e_i) >= a.num_experts) {
        device half* dst = act_rot + ulong(slot) * a.moe_inter;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) dst[base + uint(lane) + 32u * j] = half(0.0h);
        return;
    }
    const uint e = uint(e_i);
    const device Qwen4Fitq2NaxExpert* dg = desc_g + e;
    const device Qwen4Fitq2NaxExpert* du = desc_u + e;
    const device Qwen4Fitq2NaxExpert* dd = desc_d + e;
    const device float* pg = sums_g + ulong(slot) * a.moe_inter;
    const device float* pu = sums_u + ulong(slot) * a.moe_inter;
    float vg[4], vu[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + uint(lane) + 32u * j;
        vg[j] = (pg[n] * dg->unit) * dg->s_row[n];
        vu[j] = (pu[n] * du->unit) * du->s_row[n];
    }
    q4_fq2_hadamard128(vg, lane);
    q4_fq2_hadamard128(vu, lane);
    float dv[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint n = base + uint(lane) + 32u * j;
        const float gv = float(bfloat((vg[j] * 0.08838834764831845f) * q4_fq2_sign(dg->sign_out, n)));
        const float uv = float(bfloat((vu[j] * 0.08838834764831845f) * q4_fq2_sign(du->sign_out, n)));
        const float ex = precise::exp(-abs(gv));
        const float act = float(bfloat(float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex))) * uv));
        dv[j] = act * q4_fq2_sign(dd->sign_in, n);
    }
    q4_fq2_hadamard128(dv, lane);
    device half* dst = act_rot + ulong(slot) * a.moe_inter;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        dst[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(dv[j] * 0.08838834764831845f);
    }
}

// Post-down epilogue: scale*s_row -> H128 -> sign_out -> weighted top-k combine + optional shared expert.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_fitq2_rot_out_combine(
    const device float* sums_d [[buffer(0)]],
    const device Qwen4Fitq2NaxExpert* desc_d [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    const device bfloat* weights [[buffer(3)]],
    const device bfloat* shared_out [[buffer(4)]],
    const device bfloat* shared_gate [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant Qwen4Fitq2NaxArgs& a [[buffer(7)]],
    const device uint* pair_to_slot [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float slot_vals[8u * 128u];
    const uint row = tg.y, base = tg.x * 128u;
    if (row >= a.rows || base >= a.hidden) return;
    const bool sorted = (a.flags & 2u) != 0u;
    const uint chunks = (a.top_k + 7u) >> 3u;
    float acc_hi = 0.0f;
    for (uint ch = 0u; ch < chunks; ++ch) {
        const uint s = ch * 8u + uint(sg);
        if (s < a.top_k) {
            const uint pair = row * a.top_k + s;
            const int e_i = picks[pair];
            if (e_i >= 0 && uint(e_i) < a.num_experts) {
                const device Qwen4Fitq2NaxExpert* dd = desc_d + uint(e_i);
                const uint sd_row = sorted ? pair_to_slot[pair] : pair;
                const device float* sr = sums_d + ulong(sd_row) * a.hidden;
                float v[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint col = base + uint(lane) + 32u * j;
                    v[j] = (sr[col] * dd->unit) * dd->s_row[col];
                }
                q4_fq2_hadamard128(v, lane);
                const float w = float(weights[pair]);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint c = uint(lane) + 32u * j, col = base + c;
                    const float val = (v[j] * 0.08838834764831845f) * q4_fq2_sign(dd->sign_out, col);
                    slot_vals[uint(sg) * 128u + c] = float(bfloat(float(bfloat(val)) * w));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) slot_vals[uint(sg) * 128u + uint(lane) + 32u * j] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            const uint take = min(8u, a.top_k - ch * 8u);
            float acc = (ch == 0u) ? 0.0f : acc_hi;
            for (uint i = 0u; i < take; ++i) acc += slot_vals[i * 128u + tid];
            acc_hi = acc;
        }
        if (ch + 1u < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 128u) {
        const ulong idx = ulong(row) * a.hidden + base + tid;
        if ((a.flags & 1u) != 0u) {
            const bfloat g = bfloat(1.0f / (1.0f + precise::exp(-float(shared_gate[row]))));
            const bfloat gated = bfloat(float(shared_out[idx]) * float(g));
            out[idx] = bfloat(float(bfloat(acc_hi)) + float(gated));
        } else {
            out[idx] = bfloat(acc_hi);
        }
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

template <uint CODE, bool HAS_HI, typename Op, typename L, typename R, typename Acc>
inline void q4_fq2_mb_kloop(
    const device uint* r0, const device half* x0, const device half* x1, uint steps,
    uint hy, uint s, bool live0, bool live1, thread Op& op, thread L& left, thread R& right, thread Acc& acc
) {
    constexpr uint PAIR_W = 2u * q4_fq2_code_w<CODE>();
    const Q4Fq2V4Addr ad = q4_fq2_make_addr<q4_fq2_code_wc<CODE>(), q4_fq2_code_ks<CODE>()>(hy, s);
    for (uint step = 0u; step < steps; ++step) {
        const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0h));
        x0 += 16u;
        if constexpr (HAS_HI) {
            const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0h));
            x1 += 16u;
            left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        }
        q4_fq2_decode_nax_fast<CODE>(r0, hy, s, ad, right);
        r0 += PAIR_W;
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        op.run(left, right, acc);
    }
}

template <uint SK, uint MAX_M, bool SHARED_X>
inline void q4_fq2_nax_mb_impl(
    const device half* X, const device Qwen4Fitq2NaxExpert* desc, const device Qwen4Fitq2Bucket* buckets,
    const device uint* bucket_pairs, const device uint* bucket_count, device float* sums,
    uint k_dim, uint n_dim, uint top_k, uint tg_x, uint tg_y, ushort sg, ushort lane, threadgroup float* part
) {
    if (tg_y >= bucket_count[0]) return;
    const Qwen4Fitq2Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count;
    const device Qwen4Fitq2NaxExpert* d = desc + b.expert;
    const uint w0 = 32u * tg_x, k_tiles = k_dim >> 4;
    const uint kt0 = (k_tiles * uint(sg)) / SK, kt1 = (k_tiles * (uint(sg) + 1u)) / SK, steps = kt1 - kt0;
    const short2 home = q4_fq2_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y), s = hx >> 2;
    const device uint* r0 = d->payload + ulong(tg_x) * d->tile_n_stride + ulong(kt0) * ulong(2u * d->words);
    constexpr bool HAS_HI = (MAX_M > 8u);
    const bool live0 = hy < count, live1 = HAS_HI && ((hy + 8u) < count);
    const uint p0 = bucket_pairs[b_off + (live0 ? hy : 0u)];
    const uint p1 = HAS_HI ? bucket_pairs[b_off + (live1 ? (hy + 8u) : 0u)] : 0u;
    const uint xrow0 = SHARED_X ? (p0 / top_k) : p0;
    const uint xrow1 = SHARED_X ? (p1 / top_k) : p1;
    const device half* x0 = X + ulong(xrow0) * k_dim + hx + 16u * kt0;
    const device half* x1 = X + ulong(xrow1) * k_dim + hx + 16u * kt0;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    if constexpr (!HAS_HI) { left[4] = half(0.0h); left[5] = half(0.0h); left[6] = half(0.0h); left[7] = half(0.0h); }
    switch (d->code) {
        case 6u:  q4_fq2_mb_kloop<6u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, op, left, right, acc); break;
        case 7u:  q4_fq2_mb_kloop<7u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, op, left, right, acc); break;
        case 8u:  q4_fq2_mb_kloop<8u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, op, left, right, acc); break;
        case 9u:  q4_fq2_mb_kloop<9u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, op, left, right, acc); break;
        case 10u: q4_fq2_mb_kloop<10u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, op, left, right, acc); break;
        case 12u: q4_fq2_mb_kloop<12u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, op, left, right, acc); break;
        case 14u: q4_fq2_mb_kloop<14u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, op, left, right, acc); break;
        case 15u: q4_fq2_mb_kloop<15u, HAS_HI>(r0, x0, x1, steps, hy, s, live0, live1, op, left, right, acc); break;
        default: {
            const uint pair_w = 2u * d->words;
            for (uint step = 0u; step < steps; ++step) {
                const half4 lx0 = live0 ? *(const device half4*)x0 : half4(half(0.0h));
                x0 += 16u;
                if constexpr (HAS_HI) {
                    const half4 lx1 = live1 ? *(const device half4*)x1 : half4(half(0.0h));
                    x1 += 16u;
                    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
                }
                q4_fq2_decode_nax_gen(r0, d->code, d->words, hy, s, right);
                r0 += pair_w;
                left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
                op.run(left, right, acc);
            }
            break;
        }
    }
    if (live0) {
        const uint p = (uint(sg) * MAX_M + hy) * 32u + hx;
        for (short e = 0; e < 4; ++e) { part[p + uint(e)] = acc[e]; part[p + 16u + uint(e)] = acc[8 + e]; }
    }
    if constexpr (HAS_HI) if (live1) {
        const uint p1o = (uint(sg) * MAX_M + hy + 8u) * 32u + hx;
        for (short e = 0; e < 4; ++e) { part[p1o + uint(e)] = acc[4 + e]; part[p1o + 16u + uint(e)] = acc[12 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < count; r += SK) {
        float v = part[r * 32u + lane];
        #pragma unroll
        for (uint o = 1u; o < SK; ++o) v += part[(o * MAX_M + r) * 32u + lane];
        sums[ulong(bucket_pairs[b_off + r]) * n_dim + w0 + lane] = v;
    }
}

#define Q4_FQ2_MB_GU(NAME, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device half* x_rot [[buffer(0)]], \
    const device Qwen4Fitq2NaxExpert* desc_g [[buffer(1)]], const device Qwen4Fitq2NaxExpert* desc_u [[buffer(2)]], \
    const device Qwen4Fitq2Bucket* buckets [[buffer(3)]], const device uint* bucket_pairs [[buffer(4)]], \
    const device uint* bucket_count [[buffer(5)]], device float* sums_g [[buffer(6)]], device float* sums_u [[buffer(7)]], \
    constant Qwen4Fitq2NaxArgs& a [[buffer(8)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    if (tg.z == 0u) q4_fq2_nax_mb_impl<8u, MAX_M, true>(x_rot, desc_g, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, part); \
    else q4_fq2_nax_mb_impl<8u, MAX_M, true>(x_rot, desc_u, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, part); \
}

#define Q4_FQ2_MB_DN(NAME, MAX_M, NP) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Fitq2NaxExpert* desc_d [[buffer(1)]], \
    const device Qwen4Fitq2Bucket* buckets [[buffer(2)]], const device uint* bucket_pairs [[buffer(3)]], \
    const device uint* bucket_count [[buffer(4)]], device float* sums_d [[buffer(5)]], \
    constant Qwen4Fitq2NaxArgs& a [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[NP]; \
    q4_fq2_nax_mb_impl<4u, MAX_M, false>(act_rot, desc_d, buckets, bucket_pairs, bucket_count, sums_d, a.moe_inter, a.hidden, a.top_k, tg.x, tg.y, sg, lane, part); \
}

Q4_FQ2_MB_GU(qwen4_moe_fitq2_nax_gu_m8, 8u, 2048u)
Q4_FQ2_MB_GU(qwen4_moe_fitq2_nax_gu_m16, 16u, 4096u)
Q4_FQ2_MB_DN(qwen4_moe_fitq2_nax_down_m8, 8u, 1024u)
Q4_FQ2_MB_DN(qwen4_moe_fitq2_nax_down_m16, 16u, 2048u)

// Executes sub_n steps (16 K cols each) of NAX 16x32x16 over TG SRAM Xs for a compile-time code.
template <uint CODE, bool IS_P64, uint XLD, typename Op, typename L, typename R, typename Acc>
inline void q4_fq2_pre_sub(
    const device uint*& r0, const threadgroup half* Xs, uint sub_n, uint hx, uint hy, uint s,
    bool has_m1, bool has_m2, bool has_m3, thread Op& op, thread L& left, thread R& right,
    thread Acc& acc0, thread Acc& acc1, thread Acc& acc2, thread Acc& acc3
) {
    constexpr uint PAIR_W = 2u * q4_fq2_code_w<CODE>();
    const Q4Fq2V4Addr ad = q4_fq2_make_addr<q4_fq2_code_wc<CODE>(), q4_fq2_code_ks<CODE>()>(hy, s);
    auto run_m = [&](uint mb, uint bk_off, thread Acc& cc) {
        const half4 lx0 = *(const threadgroup half4*)(Xs + (mb + hy) * XLD + bk_off + hx);
        const half4 lx1 = *(const threadgroup half4*)(Xs + (mb + hy + 8u) * XLD + bk_off + hx);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, cc);
    };
    #pragma unroll
    for (uint sub = 0u; sub < sub_n; ++sub) {
        q4_fq2_decode_nax_fast<CODE>(r0, hy, s, ad, right);
        r0 += PAIR_W;
        run_m(0u, sub * 16u, acc0);
        if (has_m1) run_m(16u, sub * 16u, acc1);
        if constexpr (IS_P64) {
            if (has_m2) run_m(32u, sub * 16u, acc2);
            if (has_m3) run_m(48u, sub * 16u, acc3);
        }
    }
}

template <bool IS_P64, uint XLD, typename Op, typename L, typename R, typename Acc>
inline void q4_fq2_pre_dispatch(
    uint code, uint words, const device uint*& r0, const threadgroup half* Xs, uint sub_n,
    uint hx, uint hy, uint s, bool has_m1, bool has_m2, bool has_m3,
    thread Op& op, thread L& left, thread R& right,
    thread Acc& acc0, thread Acc& acc1, thread Acc& acc2, thread Acc& acc3
) {
    switch (code) {
        case 6u:  q4_fq2_pre_sub<6u,  IS_P64, XLD>(r0, Xs, sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3); break;
        case 7u:  q4_fq2_pre_sub<7u,  IS_P64, XLD>(r0, Xs, sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3); break;
        case 8u:  q4_fq2_pre_sub<8u,  IS_P64, XLD>(r0, Xs, sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3); break;
        case 9u:  q4_fq2_pre_sub<9u,  IS_P64, XLD>(r0, Xs, sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3); break;
        case 10u: q4_fq2_pre_sub<10u, IS_P64, XLD>(r0, Xs, sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3); break;
        case 12u: q4_fq2_pre_sub<12u, IS_P64, XLD>(r0, Xs, sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3); break;
        case 14u: q4_fq2_pre_sub<14u, IS_P64, XLD>(r0, Xs, sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3); break;
        case 15u: q4_fq2_pre_sub<15u, IS_P64, XLD>(r0, Xs, sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3); break;
        default: {
            const uint pair_w = 2u * words;
            for (uint sub = 0u; sub < sub_n; ++sub) {
                q4_fq2_decode_nax_gen(r0, code, words, hy, s, right);
                r0 += pair_w;
                auto run_m = [&](uint mb, thread Acc& cc) {
                    const half4 lx0 = *(const threadgroup half4*)(Xs + (mb + hy) * XLD + sub * 16u + hx);
                    const half4 lx1 = *(const threadgroup half4*)(Xs + (mb + hy + 8u) * XLD + sub * 16u + hx);
                    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
                    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
                    op.run(left, right, cc);
                };
                run_m(0u, acc0);
                if (has_m1) run_m(16u, acc1);
                if constexpr (IS_P64) { if (has_m2) run_m(32u, acc2); if (has_m3) run_m(48u, acc3); }
            }
            break;
        }
    }
}

// Fused inline-Hadamard128 + grouped FITQ 2.0 NAX gate/up prefill matmul (bmax=32 or 64).
template <bool IS_P64, uint FIXED_CODE>
static inline void q4_fq2_moe_pre_gu_fused(
    const device ushort* x_raw, const device Qwen4Fitq2NaxExpert* desc, const device Qwen4Fitq2Bucket* buckets,
    const device uint* bucket_pairs, const device uint* bucket_count, device float* sums,
    uint k_dim, uint n_dim, uint top_k, uint tg_x, uint tg_y, ushort sg, ushort lane, uint tid,
    threadgroup half* Xs, threadgroup uint* row_ids
) {
    if (tg_y >= bucket_count[0]) return;
    const uint tile_n = tg_x * 4u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < n_dim;
    const Qwen4Fitq2Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count, pad_count = (count + 15u) & ~15u;
    if (tid < count) row_ids[tid] = bucket_pairs[b_off + tid] / top_k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint XLD = 132u;
    const device Qwen4Fitq2NaxExpert* d = desc + b.expert;
    const short2 home = q4_fq2_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y), s = hx >> 2;
    const device uint* r0 = active_sg ? (d->payload + ulong(tile_n) * d->tile_n_stride) : d->payload;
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
    const device uint* sin_p = d->sign_in;
    for (uint kb = 0u; kb < k_dim; kb += 128u) {
        float su_s[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) su_s[j] = q4_fq2_sign(sin_p, kb + uint(lane) + 32u * j);
        for (uint r = uint(sg); r < pad_count; r += 4u) {
            threadgroup half* xdst = Xs + r * XLD;
            if (r < count) {
                const device ushort* xr = x_raw + ulong(row_ids[r]) * k_dim + kb;
                float v[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) v[j] = as_type<float>(uint(xr[uint(lane) + 32u * j]) << 16) * su_s[j];
                q4_fq2_hadamard128(v, lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) xdst[uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j] * 0.08838834764831845f);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) xdst[uint(lane) + 32u * j] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_sg) {
            if constexpr (FIXED_CODE != 0u) {
                q4_fq2_pre_sub<FIXED_CODE, IS_P64, XLD>(r0, Xs, 8u, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3);
            } else {
                q4_fq2_pre_dispatch<IS_P64, XLD>(d->code, d->words, r0, Xs, 8u, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3);
            }
        }
        if (kb + 128u < k_dim) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active_sg) return;
    auto store_pair = [&](uint row_in_b, const thread decltype(acc0)& cc, short lo_base, short hi_base) {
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

// Grouped FITQ 2.0 NAX down prefill matmul reading pre-rotated sorted act_rot (bmax=32 or 64).
template <bool IS_P64, uint FIXED_CODE>
static inline void q4_fq2_moe_pre_down(
    const device half* X, const device Qwen4Fitq2NaxExpert* desc, const device Qwen4Fitq2Bucket* buckets,
    const device uint* bucket_count, device float* sums,
    uint k_dim, uint n_dim, uint tg_x, uint tg_y, ushort sg, ushort lane, uint tid, threadgroup half* Xs
) {
    if (tg_y >= bucket_count[0]) return;
    const uint tile_n = tg_x * 4u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < n_dim;
    const Qwen4Fitq2Bucket b = buckets[tg_y];
    const uint b_off = b.offset, count = b.count;
    constexpr uint XLD = IS_P64 ? 36u : 20u;
    const device Qwen4Fitq2NaxExpert* d = desc + b.expert;
    const uint k_tiles = k_dim >> 4;
    const short2 home = q4_fq2_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y), s = hx >> 2;
    const device uint* r0 = active_sg ? (d->payload + ulong(tile_n) * d->tile_n_stride) : d->payload;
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
    if constexpr (IS_P64) {
        const uint load_r0 = tid >> 2, load_r1 = load_r0 + 32u, load_c = (tid & 3u) << 3;
        const bool load_ok0 = load_r0 < count, load_ok1 = load_r1 < count;
        const device half* x_base0 = X + ulong(b_off + (load_ok0 ? load_r0 : 0u)) * k_dim + load_c;
        const device half* x_base1 = X + ulong(b_off + (load_ok1 ? load_r1 : 0u)) * k_dim + load_c;
        auto load_x = [&](threadgroup half* Xb, uint step) {
            const uint k0 = step * 16u;
            const bool has_s1 = (step + 1u) < k_tiles;
            *(threadgroup half4*)(Xb + load_r0 * XLD + load_c) = load_ok0 ? *(const device half4*)(x_base0 + k0) : half4(half(0.0h));
            *(threadgroup half4*)(Xb + load_r0 * XLD + load_c + 4u) = (load_ok0 && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base0 + k0 + 4u) : half4(half(0.0h));
            if (has_m2) {
                *(threadgroup half4*)(Xb + load_r1 * XLD + load_c) = load_ok1 ? *(const device half4*)(x_base1 + k0) : half4(half(0.0h));
                *(threadgroup half4*)(Xb + load_r1 * XLD + load_c + 4u) = (load_ok1 && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base1 + k0 + 4u) : half4(half(0.0h));
            }
        };
        if (k_tiles > 0u) load_x(Xs, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 0u; step < k_tiles; step += 2u) {
            const uint cur = (step >> 1) & 1u, nxt = cur ^ 1u;
            const uint sub_n = ((step + 1u) < k_tiles) ? 2u : 1u;
            const bool has_next = (step + 2u) < k_tiles;
            if (has_next) load_x(Xs + nxt * (64u * XLD), step + 2u);
            if (active_sg) {
                if constexpr (FIXED_CODE != 0u) {
                    q4_fq2_pre_sub<FIXED_CODE, true, XLD>(r0, Xs + cur * (64u * XLD), sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3);
                } else {
                    q4_fq2_pre_dispatch<true, XLD>(d->code, d->words, r0, Xs + cur * (64u * XLD), sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3);
                }
            }
            if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const uint load_r = tid >> 2, load_c = (tid & 3u) << 2;
        const bool load_ok = load_r < count;
        const device half* x_base = X + ulong(b_off + (load_ok ? load_r : 0u)) * k_dim + load_c;
        for (uint step = 0u; step < k_tiles; ++step) {
            *(threadgroup half4*)(Xs + load_r * XLD + load_c) = load_ok ? *(const device half4*)(x_base + step * 16u) : half4(half(0.0h));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active_sg) {
                if constexpr (FIXED_CODE != 0u) {
                    q4_fq2_pre_sub<FIXED_CODE, false, XLD>(r0, Xs, 1u, hx, hy, s, has_m1, false, false, op, left, right, acc0, acc1, acc2, acc3);
                } else {
                    q4_fq2_pre_dispatch<false, XLD>(d->code, d->words, r0, Xs, 1u, hx, hy, s, has_m1, false, false, op, left, right, acc0, acc1, acc2, acc3);
                }
            }
            if (step + 1u < k_tiles) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!active_sg) return;
    auto store_pair = [&](uint row_in_b, const thread decltype(acc0)& cc, short lo_base, short hi_base) {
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

#define Q4_FQ2_GU_PFUSED(NAME, IS_P64, MAX_M, FIXED_CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device ushort* x_raw [[buffer(0)]], \
    const device Qwen4Fitq2NaxExpert* desc_g [[buffer(1)]], const device Qwen4Fitq2NaxExpert* desc_u [[buffer(2)]], \
    const device Qwen4Fitq2Bucket* buckets [[buffer(3)]], const device uint* bucket_pairs [[buffer(4)]], \
    const device uint* bucket_count [[buffer(5)]], device float* sums_g [[buffer(6)]], device float* sums_u [[buffer(7)]], \
    constant Qwen4Fitq2NaxArgs& a [[buffer(8)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half Xs[(MAX_M) * 132u]; \
    threadgroup uint row_ids[MAX_M]; \
    if (tg.z == 0u) q4_fq2_moe_pre_gu_fused<IS_P64, FIXED_CODE>(x_raw, desc_g, buckets, bucket_pairs, bucket_count, sums_g, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, tid, Xs, row_ids); \
    else q4_fq2_moe_pre_gu_fused<IS_P64, FIXED_CODE>(x_raw, desc_u, buckets, bucket_pairs, bucket_count, sums_u, a.hidden, a.moe_inter, a.top_k, tg.x, tg.y, sg, lane, tid, Xs, row_ids); \
}

#define Q4_FQ2_DN_P(NAME, IS_P64, XS_N, FIXED_CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* act_rot [[buffer(0)]], const device Qwen4Fitq2NaxExpert* desc_d [[buffer(1)]], \
    const device Qwen4Fitq2Bucket* buckets [[buffer(2)]], const device uint* bucket_count [[buffer(3)]], \
    device float* sums_d [[buffer(4)]], constant Qwen4Fitq2NaxArgs& a [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half Xs[XS_N]; \
    q4_fq2_moe_pre_down<IS_P64, FIXED_CODE>(act_rot, desc_d, buckets, bucket_count, sums_d, a.moe_inter, a.hidden, tg.x, tg.y, sg, lane, tid, Xs); \
}

Q4_FQ2_GU_PFUSED(qwen4_moe_fitq2_nax_gu_p32_fused, false, 32u, 0u)
Q4_FQ2_GU_PFUSED(qwen4_moe_fitq2_nax_gu_p64_fused, true, 64u, 0u)
Q4_FQ2_GU_PFUSED(qwen4_moe_fitq2_nax_gu_p64_fq4, true, 64u, 10u)
Q4_FQ2_DN_P(qwen4_moe_fitq2_nax_down_p32, false, 32u * 20u, 0u)
Q4_FQ2_DN_P(qwen4_moe_fitq2_nax_down_p64, true, 2u * 64u * 36u, 0u)
Q4_FQ2_DN_P(qwen4_moe_fitq2_nax_down_p64_fq4, true, 2u * 64u * 36u, 10u)
#undef Q4_FQ2_GU_PFUSED
#undef Q4_FQ2_DN_P
#endif
