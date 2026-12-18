// Metal 4 NAX MLA v2 prefill, decode, and merge kernels concatenated into ling_sources.mla_nax.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// NAX tensor_inline FlashMLA causal prefill: BQ=32, BK=192, 8 SGs. Grid=(heads,(rows+31)/32,1), TG=(256,1,1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_mla_attend_nax_v2(
    const device bfloat* qpack [[buffer(0)]],
    const device LingMlaRow* mrows [[buffer(1)]],
    device float* olat [[buffer(2)]],
    constant LingMlaNaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BQ = 32, BK = 192, KEY = 576, LAT = 512;
    const uint hl = tg.x, q0 = tg.y * uint(BQ);
    if (hl >= a.heads || q0 >= a.rows) return;

    const uint slot = mrows[q0].slot;
    const uint last_q = min(q0 + uint(BQ), a.rows) - 1u;
    const uint k_limit = mrows[last_q].pos + 1u;
    const device bfloat* keys = a.cache + ulong(slot) * ulong(a.slot_keys) * ulong(KEY);

    // 24 KB Ss aliased with 12 KB Ps -> 24.4 KB total TG SRAM!
    threadgroup float Ss[BQ * BK];
    threadgroup bfloat* Ps = reinterpret_cast<threadgroup bfloat*>(Ss);
    threadgroup float RowM[BQ], RowL[BQ], RowAlpha[BQ];
    threadgroup atomic_uint AnyRescale;
    if (tid < uint(BQ)) {
        RowM[tid] = -INFINITY;
        RowL[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
        const_cast<device bfloat*>(qpack) + ulong(hl) * ulong(a.rows) * ulong(KEY),
        dextents<int32_t, 2>(KEY, int(a.rows)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
        const_cast<device bfloat*>(keys), dextents<int32_t, 2>(KEY, int(k_limit)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
        const_cast<device bfloat*>(keys), dextents<int32_t, 2>(KEY, int(k_limit)));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(Ps, dextents<int32_t, 2>(BK, BQ));

    constexpr auto desc_qk = matmul2d_descriptor(BQ, BK, KEY, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(BQ, 256, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto sQ = tQ.slice(0, int(q0));
    auto sV_dummy = tV.slice(0, 0);
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(sV_dummy), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(sV_dummy), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o0.get_capacity(); ++i) { o0[i] = 0.0f; o1[i] = 0.0f; }

    const float sc_log2 = a.scale * 1.4426950408889634f;
    for (uint k0 = 0u; k0 < k_limit; k0 += uint(BK)) {
        if (tid == 0u) atomic_store_explicit(&AnyRescale, 0u, memory_order_relaxed);
        auto sK = tK.slice(0, int(k0));
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
        op_qk.run(sQ, sK, s_acc);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) {
                const auto idx = s_acc.get_multidimensional_index(i);
                Ss[uint(idx[1]) * uint(BK) + uint(idx[0])] = s_acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Read all 4 rows owned by this SG into registers BEFORE overwriting Ss with Ps!
        float vs[4][6];
        #pragma unroll
        for (uint rk = 0u; rk < 4u; ++rk) {
            const uint r = sg + rk * 8u;
            const uint qr = q0 + r;
            const uint lim = (qr < a.rows) ? (mrows[qr].pos + 1u) : 0u;
            const bool full_row = (k0 + uint(BK) <= lim);
            #pragma unroll
            for (uint j = 0u; j < 6u; ++j) {
                const uint c = lane + j * 32u;
                vs[rk][j] = (full_row || k0 + c < lim) ? (Ss[r * uint(BK) + c] * sc_log2) : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint rk = 0u; rk < 4u; ++rk) {
            const uint r = sg + rk * 8u;
            float mx = max(max(max(vs[rk][0], vs[rk][1]), max(vs[rk][2], vs[rk][3])), max(vs[rk][4], vs[rk][5]));
            mx = simd_max(mx);
            const float m_old = RowM[r];
            const float m_new = max(m_old, mx);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float psum = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 6u; ++j) {
                const float ev = (vs[rk][j] == -INFINITY) ? 0.0f : exp2(vs[rk][j] - m_new);
                psum += ev;
                Ps[r * uint(BK) + lane + j * 32u] = bfloat(ev);
            }
            psum = simd_sum(psum);
            if (lane == 0u) {
                RowM[r] = m_new;
                RowL[r] = fma(RowL[r], alpha, psum);
                RowAlpha[r] = alpha;
                if (alpha != 1.0f) atomic_store_explicit(&AnyRescale, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&AnyRescale, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    const auto idx = o0.get_multidimensional_index(i);
                    const float al = RowAlpha[uint(idx[1])];
                    o0[i] *= al;
                    o1[i] *= al;
                }
            }
        }
        auto sV0 = tV.slice(0, int(k0));   op_pv.run(tP, sV0, o0);
        auto sV1 = tV.slice(256, int(k0)); op_pv.run(tP, sV1, o1);
        if (k0 + uint(BK) < k_limit) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            const auto idx = o0.get_multidimensional_index(i);
            const uint r = q0 + uint(idx[1]);
            if (r < a.rows) {
                const float inv_l = (RowL[uint(idx[1])] > 0.0f) ? (1.0f / RowL[uint(idx[1])]) : 0.0f;
                const ulong base = (ulong(r) * a.heads + hl) * ulong(LAT) + uint(idx[0]);
                olat[base] = o0[i] * inv_l;
                olat[base + 256u] = o1[i] * inv_l;
            }
        }
    }
}

// Pack Q_nope_lat + Q_rope -> qpack_dec [rows,heads,576] bf16 (row-major). Grid=(heads,rows,1), TG=(128,1,1).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_mla_qpack_dec(
    const device bfloat* q [[buffer(0)]],
    const device float* qlat [[buffer(1)]],
    device bfloat* qpack [[buffer(2)]],
    constant LingMlaNaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint LAT = 512u, KEY = 576u, NOPE = 128u, QD = 192u;
    const uint hl = tg.x, r = tg.y;
    if (hl >= a.heads || r >= a.rows) return;
    const device float* src_l = qlat + (ulong(r) * a.heads + hl) * LAT;
    device bfloat* dst = qpack + (ulong(r) * a.heads + hl) * KEY;
    *(device bfloat4*)(dst + tid * 4u) = bfloat4(*(const device float4*)(src_l + tid * 4u));
    if (tid < 16u) {
        const device bfloat* src_r = q + ulong(r) * a.q_stride + hl * QD + NOPE;
        *(device bfloat4*)(dst + LAT + tid * 4u) = *(const device bfloat4*)(src_r + tid * 4u);
    }
}

inline uint2 ling_mla_split_dyn(uint n, uint sp_id, uint n_splits, uint align_bk) {
    const uint blocks = (n + align_bk - 1u) / align_bk;
    const uint per = (blocks + n_splits - 1u) / n_splits;
    const uint lo = min(sp_id * per * align_bk, n);
    const uint hi = min((sp_id + 1u) * per * align_bk, n);
    return uint2(lo, hi);
}

// NAX tensor_inline split-K MLA decode: BQ=32, BK=192, 8 SGs. Grid=(rows*((heads+31)/32),n_splits,1), TG=(256,1,1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_mla_decode_nax_v2(
    const device bfloat* qpack [[buffer(0)]],
    const device LingMlaRow* mrows [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant LingMlaNaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 tgs [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr int BQ = 32, BK = 192, KEY = 576, LAT = 512;
    const uint hblocks = (a.heads + uint(BQ) - 1u) / uint(BQ);
    const uint r = tg.x / hblocks;
    const uint hb = tg.x - r * hblocks;
    const uint h0 = hb * uint(BQ);
    const uint sp_id = tg.y;
    const uint n_splits = tgs.y;
    if (r >= a.rows || h0 >= a.heads) return;

    const LingMlaRow mr = mrows[r];
    const uint n = mr.pos + 1u;
    const uint2 span = ling_mla_split_dyn(n, sp_id, n_splits, uint(BK));
    if (span.x >= span.y) {
        if (tid < uint(BQ)) {
            const uint hl = h0 + tid;
            if (hl < a.heads) {
                device float* dst = partial + ((ulong(r) * a.heads + hl) * n_splits + sp_id) * (LAT + 2u);
                dst[0] = -INFINITY;
                dst[1] = 0.0f;
            }
        }
        return;
    }

    const device bfloat* keys = a.cache + ulong(mr.slot) * ulong(a.slot_keys) * ulong(KEY);

    // Alias Ps (bfloat[32*128] = 8 KB) into the first half of Ss (float[32*128] = 16 KB) -> 16.5 KB total TG SRAM!
    threadgroup float Ss[BQ * BK];
    threadgroup bfloat* Ps = reinterpret_cast<threadgroup bfloat*>(Ss);
    threadgroup float RowM[BQ], RowL[BQ], RowAlpha[BQ];
    threadgroup atomic_uint AnyRescale;
    if (tid < uint(BQ)) {
        RowM[tid] = -INFINITY;
        RowL[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
        const_cast<device bfloat*>(qpack) + ulong(r) * ulong(a.heads) * ulong(KEY),
        dextents<int32_t, 2>(KEY, int(a.heads)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
        const_cast<device bfloat*>(keys), dextents<int32_t, 2>(KEY, int(span.y)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
        const_cast<device bfloat*>(keys), dextents<int32_t, 2>(KEY, int(span.y)));
    tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tP(Ps, dextents<int32_t, 2>(BK, BQ));

    constexpr auto desc_qk = matmul2d_descriptor(BQ, BK, KEY, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    constexpr auto desc_pv = matmul2d_descriptor(BQ, 256, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto sQ = tQ.slice(0, int(h0));
    auto sV_dummy = tV.slice(0, 0);
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(sV_dummy), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(sV_dummy), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o0.get_capacity(); ++i) { o0[i] = 0.0f; o1[i] = 0.0f; }

    const float sc_log2 = a.scale * 1.4426950408889634f;
    for (uint k0 = span.x; k0 < span.y; k0 += uint(BK)) {
        if (tid == 0u) atomic_store_explicit(&AnyRescale, 0u, memory_order_relaxed);
        auto sK = tK.slice(0, int(k0));
        auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(sQ), decltype(sK), float>();
        op_qk.run(sQ, sK, s_acc);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) {
                const auto idx = s_acc.get_multidimensional_index(i);
                Ss[uint(idx[1]) * uint(BK) + uint(idx[0])] = s_acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Read all 4 rows owned by this SG into registers BEFORE overwriting Ss with Ps!
        float vs0[6], vs1[6], vs2[6], vs3[6];
        const bool full_blk = (k0 + uint(BK) <= span.y);
        auto load_row = [&](uint rr, thread float (&vs)[6]) {
            #pragma unroll
            for (uint j = 0u; j < 6u; ++j) {
                const uint c = lane + j * 32u;
                vs[j] = (full_blk || k0 + c < span.y) ? (Ss[rr * uint(BK) + c] * sc_log2) : -INFINITY;
            }
        };
        load_row(sg + 0u, vs0);
        load_row(sg + 8u, vs1);
        load_row(sg + 16u, vs2);
        load_row(sg + 24u, vs3);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto softmax_row = [&](uint rr, const thread float (&vs)[6]) {
            float mx = max(max(max(vs[0], vs[1]), max(vs[2], vs[3])), max(vs[4], vs[5]));
            mx = simd_max(mx);
            const float m_old = RowM[rr];
            const float m_new = max(m_old, mx);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp2(m_old - m_new);
            float psum = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 6u; ++j) {
                const float ev = (vs[j] == -INFINITY) ? 0.0f : exp2(vs[j] - m_new);
                psum += ev;
                Ps[rr * uint(BK) + lane + j * 32u] = bfloat(ev);
            }
            psum = simd_sum(psum);
            if (lane == 0u) {
                RowM[rr] = m_new;
                RowL[rr] = fma(RowL[rr], alpha, psum);
                RowAlpha[rr] = alpha;
                if (alpha != 1.0f) atomic_store_explicit(&AnyRescale, 1u, memory_order_relaxed);
            }
        };
        softmax_row(sg + 0u, vs0);
        softmax_row(sg + 8u, vs1);
        softmax_row(sg + 16u, vs2);
        softmax_row(sg + 24u, vs3);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&AnyRescale, memory_order_relaxed) != 0u) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    const auto idx = o0.get_multidimensional_index(i);
                    const float al = RowAlpha[uint(idx[1])];
                    o0[i] *= al;
                    o1[i] *= al;
                }
            }
        }
        auto sV0 = tV.slice(0, int(k0));   op_pv.run(tP, sV0, o0);
        auto sV1 = tV.slice(256, int(k0)); op_pv.run(tP, sV1, o1);
        if (k0 + uint(BK) < span.y) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store partial [r, hl, sp_id, 0..513]: (m_log2 * ln2, l, o[0..511])
    if (tid < uint(BQ)) {
        const uint hl = h0 + tid;
        if (hl < a.heads) {
            device float* dst = partial + ((ulong(r) * a.heads + hl) * n_splits + sp_id) * (LAT + 2u);
            dst[0] = RowM[tid] * 0.6931471805599453f;
            dst[1] = RowL[tid];
        }
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            const auto idx = o0.get_multidimensional_index(i);
            const uint hl = h0 + uint(idx[1]);
            if (hl < a.heads) {
                device float* dst = partial + ((ulong(r) * a.heads + hl) * n_splits + sp_id) * (LAT + 2u) + 2u + uint(idx[0]);
                dst[0] = o0[i];
                dst[256u] = o1[i];
            }
        }
    }
}

// Dynamic-splits merge for tf_ling_mla_decode_nax_v2. Grid = (heads, rows, 1), TG = (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_mla_merge_v2(
    const device float* partial [[buffer(0)]],
    device float* olat [[buffer(1)]],
    constant LingMlaNaxArgs& a [[buffer(2)]],
    constant uint& n_splits [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint LAT = 512u;
    const uint hl = tg.x, r = tg.y;
    if (hl >= a.heads || r >= a.rows) return;
    const device float* base = partial + (ulong(r) * a.heads + hl) * ulong(n_splits) * (LAT + 2u);

    threadgroup float M[64], L[64], W[64], InvL;
    if (tid < n_splits) {
        M[tid] = base[ulong(tid) * (LAT + 2u) + 0u];
        L[tid] = base[ulong(tid) * (LAT + 2u) + 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float mx = -INFINITY;
        for (uint s = 0u; s < n_splits; ++s) mx = max(mx, M[s]);
        float lsum = 0.0f;
        for (uint s = 0u; s < n_splits; ++s) {
            const float w = (L[s] > 0.0f && M[s] > -INFINITY) ? exp(M[s] - mx) : 0.0f;
            W[s] = w;
            lsum += L[s] * w;
        }
        InvL = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint s = 0u; s < n_splits; ++s) {
        const float w = W[s];
        if (w == 0.0f) continue;
        const device float* p = base + ulong(s) * (LAT + 2u) + 2u;
        acc0 = fma(p[tid], w, acc0);
        acc1 = fma(p[tid + 256u], w, acc1);
    }
    const float il = InvL;
    device float* out = olat + (ulong(r) * a.heads + hl) * LAT;
    out[tid] = acc0 * il;
    out[tid + 256u] = acc1 * il;
}

#endif
