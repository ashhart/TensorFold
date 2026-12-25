// Metal 4 NAX MLA split-K decode and merge kernels for Ling (LAT=512, ROPE=64, KEY=576).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LingMlaRow {
    uint slot;
    uint pos;
};

struct LingMlaNaxArgs {
    device bfloat* cache;
    uint slot_keys;
    uint heads;
    uint head0;
    uint rows;
    uint q_stride;
    uint kv_stride;
    uint gate_stride;
    uint out_stride;
    float eps;
    float scale;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 ling_mla_nax_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline uint2 ling_mla_split(uint n, uint s) {
    constexpr uint SPLITS = 16u;
    const uint span = 512u * ((n + 512u * SPLITS - 1u) / (512u * SPLITS));
    return uint2(min(s * span, n), min((s + 1u) * span, n));
}

// Prefill FlashMLA NAX: Grid = (heads, (rows + 15) / 16, 1), TG = (128, 1, 1), 7.4 KB TG SRAM, 2 barriers/step.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_mla_decode_nax(
    const device bfloat* q [[buffer(0)]],
    const device float* qlat [[buffer(1)]],
    const device LingMlaRow* mrows [[buffer(2)]],
    device float* partial [[buffer(3)]],
    constant LingMlaNaxArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint LAT = 512u, ROPE = 64u, KEY = LAT + ROPE, NOPE = 128u, QD = NOPE + ROPE;
    constexpr uint SPLITS = 16u, BK = 32u, LD_P = 36u;

    const uint h0 = tg.x * 16u;
    const uint sp_id = tg.y;
    const uint r = tg.z;
    if (h0 >= a.heads || r >= a.rows) return;

    const LingMlaRow mr = mrows[r];
    const uint n = mr.pos + 1u;
    const uint2 span = ling_mla_split(n, sp_id);
    if (span.x >= span.y) return;

    const short2 hm = ling_mla_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);
    const uint hr0 = h0 + hy, hr1 = hr0 + 8u;
    const bool h0_ok = hr0 < a.heads, h1_ok = hr1 < a.heads;
    const device bfloat* keys = a.cache + ulong(mr.slot) * ulong(a.slot_keys) * ulong(KEY);

    threadgroup float Spart[3u * 16u * 32u]; // 6,144 B
    threadgroup bfloat Ps[16u * LD_P];       // 1,152 B
    threadgroup float Alpha[16u];            // 64 B

    using namespace mpp::tensor_ops;
    constexpr auto shape_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto shape_qk0 = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto shape_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_qk, execution_simdgroup> op_qk;
    matmul2d<shape_qk0, execution_simdgroup> op_qk0;
    matmul2d<shape_pv, execution_simdgroup> op_pv;
    auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; o2[e] = 0.0f; o3[e] = 0.0f; }

    float m_lo = -INFINITY, m_hi = -INFINITY;
    float l_lo = 0.0f, l_hi = 0.0f;

    const uint d_qk0 = sg * 144u;
    const device float* ql0 = qlat + (ulong(r) * a.heads + (h0_ok ? hr0 : 0u)) * LAT;
    const device float* ql1 = qlat + (ulong(r) * a.heads + (h1_ok ? hr1 : 0u)) * LAT;
    const device bfloat* qr0 = q + ulong(r) * a.q_stride + (h0_ok ? hr0 : 0u) * QD + NOPE;
    const device bfloat* qr1 = q + ulong(r) * a.q_stride + (h1_ok ? hr1 : 0u) * QD + NOPE;

    bfloat4 qreg0[9], qreg1[9];
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) {
        const uint d = d_qk0 + s * 16u + hx;
        if (d < LAT) {
            qreg0[s] = h0_ok ? bfloat4(*(const device float4*)(ql0 + d)) : bfloat4(bfloat(0.0f));
            qreg1[s] = h1_ok ? bfloat4(*(const device float4*)(ql1 + d)) : bfloat4(bfloat(0.0f));
        } else {
            const uint rd = d - LAT;
            qreg0[s] = h0_ok ? *(const device bfloat4*)(qr0 + rd) : bfloat4(bfloat(0.0f));
            qreg1[s] = h1_ok ? *(const device bfloat4*)(qr1 + rd) : bfloat4(bfloat(0.0f));
        }
    }

    const uint d_vbase = sg * 128u;
    const bfloat4 z4 = bfloat4(bfloat(0.0f));

    for (uint k0 = span.x; k0 < span.y; k0 += BK) {
        auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();

        const uint kr0 = k0 + hy, kr1 = kr0 + 8u, kr2 = kr0 + 16u, kr3 = kr0 + 24u;
        const bool k0_ok = kr0 < span.y, k1_ok = kr1 < span.y, k2_ok = kr2 < span.y, k3_ok = kr3 < span.y;
        const device bfloat* kp0 = keys + ulong(k0_ok ? kr0 : 0u) * KEY + d_qk0 + hx;
        const device bfloat* kp1 = keys + ulong(k1_ok ? kr1 : 0u) * KEY + d_qk0 + hx;
        const device bfloat* kp2 = keys + ulong(k2_ok ? kr2 : 0u) * KEY + d_qk0 + hx;
        const device bfloat* kp3 = keys + ulong(k3_ok ? kr3 : 0u) * KEY + d_qk0 + hx;

        #pragma unroll
        for (uint s = 0u; s < 9u; ++s) {
            const uint dk = s * 16u;
            const bfloat4 qa = qreg0[s], qb = qreg1[s];
            lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
            lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];

            const bfloat4 r0 = k0_ok ? *(const device bfloat4*)(kp0 + dk) : z4;
            const bfloat4 r1 = k1_ok ? *(const device bfloat4*)(kp1 + dk) : z4;
            const bfloat4 r2 = k2_ok ? *(const device bfloat4*)(kp2 + dk) : z4;
            const bfloat4 r3 = k3_ok ? *(const device bfloat4*)(kp3 + dk) : z4;
            rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
            rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
            rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
            rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
            if (s == 0u) op_qk0.run(lq, rk, s_acc);
            else op_qk.run(lq, rk, s_acc);
        }

        if (sg > 0u) {
            threadgroup float* sp = Spart + (sg - 1u) * 512u;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                sp[hy * 32u + hx + uint(e)] = s_acc[e];
                sp[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
                sp[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
                sp[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float sl0[4], sl1[4], sh0[4], sh1[4];
            float mx0 = -INFINITY, mx1 = -INFINITY;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const uint ia = hy * 32u + hx + uint(e);
                const uint ib = ia + 16u;
                const uint ic = (hy + 8u) * 32u + hx + uint(e);
                const uint id = ic + 16u;
                const uint k_a = k0 + hx + uint(e), k_b = k_a + 16u;
                const float va0 = s_acc[e] + Spart[ia] + Spart[512u + ia] + Spart[1024u + ia];
                const float vb0 = s_acc[8 + e] + Spart[ib] + Spart[512u + ib] + Spart[1024u + ib];
                const float va1 = s_acc[4 + e] + Spart[ic] + Spart[512u + ic] + Spart[1024u + ic];
                const float vb1 = s_acc[12 + e] + Spart[id] + Spart[512u + id] + Spart[1024u + id];
                sl0[e] = (k_a < span.y) ? (va0 * a.scale) : -INFINITY;
                sl1[e] = (k_b < span.y) ? (vb0 * a.scale) : -INFINITY;
                sh0[e] = (k_a < span.y) ? (va1 * a.scale) : -INFINITY;
                sh1[e] = (k_b < span.y) ? (vb1 * a.scale) : -INFINITY;
                mx0 = metal::max(mx0, metal::max(sl0[e], sl1[e]));
                mx1 = metal::max(mx1, metal::max(sh0[e], sh1[e]));
            }
            mx0 = metal::max(mx0, simd_shuffle_xor(mx0, 1));
            mx0 = metal::max(mx0, simd_shuffle_xor(mx0, 8));
            mx1 = metal::max(mx1, simd_shuffle_xor(mx1, 1));
            mx1 = metal::max(mx1, simd_shuffle_xor(mx1, 8));

            const float mn0 = metal::max(m_lo, mx0);
            const float mn1 = metal::max(m_hi, mx1);
            const float a0 = (m_lo == -INFINITY) ? 0.0f : precise::exp(m_lo - mn0);
            const float a1 = (m_hi == -INFINITY) ? 0.0f : precise::exp(m_hi - mn1);
            float p_sum0 = 0.0f, p_sum1 = 0.0f;
            bfloat4 p0a, p0b, p1a, p1b;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const float ea0 = (sl0[e] == -INFINITY) ? 0.0f : precise::exp(sl0[e] - mn0);
                const float eb0 = (sl1[e] == -INFINITY) ? 0.0f : precise::exp(sl1[e] - mn0);
                const float ea1 = (sh0[e] == -INFINITY) ? 0.0f : precise::exp(sh0[e] - mn1);
                const float eb1 = (sh1[e] == -INFINITY) ? 0.0f : precise::exp(sh1[e] - mn1);
                p_sum0 += ea0 + eb0;
                p_sum1 += ea1 + eb1;
                p0a[e] = bfloat(ea0); p0b[e] = bfloat(eb0);
                p1a[e] = bfloat(ea1); p1b[e] = bfloat(eb1);
            }
            p_sum0 += simd_shuffle_xor(p_sum0, 1); p_sum0 += simd_shuffle_xor(p_sum0, 8);
            p_sum1 += simd_shuffle_xor(p_sum1, 1); p_sum1 += simd_shuffle_xor(p_sum1, 8);
            m_lo = mn0; l_lo = fma(l_lo, a0, p_sum0);
            m_hi = mn1; l_hi = fma(l_hi, a1, p_sum1);

            *(threadgroup bfloat4*)(Ps + hy * LD_P + hx) = p0a;
            *(threadgroup bfloat4*)(Ps + hy * LD_P + 16u + hx) = p0b;
            *(threadgroup bfloat4*)(Ps + (hy + 8u) * LD_P + hx) = p1a;
            *(threadgroup bfloat4*)(Ps + (hy + 8u) * LD_P + 16u + hx) = p1b;
            if (hx == 0u) {
                Alpha[hy] = a0;
                Alpha[hy + 8u] = a1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sc0 = Alpha[hy];
        const float sc1 = Alpha[hy + 8u];
        auto rescale_o = [&](thread decltype(o0)& oo) {
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                oo[e] *= sc0; oo[8 + e] *= sc0;
                oo[4 + e] *= sc1; oo[12 + e] *= sc1;
            }
        };
        rescale_o(o0); rescale_o(o1); rescale_o(o2); rescale_o(o3);

        #pragma unroll
        for (uint pk = 0u; pk < BK; pk += 16u) {
            const threadgroup bfloat* pq = Ps + hy * LD_P + pk + hx;
            const bfloat4 pa = *(const threadgroup bfloat4*)pq;
            const bfloat4 pb2 = *(const threadgroup bfloat4*)(pq + 8u * LD_P);
            lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
            lp[4] = pb2[0]; lp[5] = pb2[1]; lp[6] = pb2[2]; lp[7] = pb2[3];

            const uint vr0 = k0 + pk + hy, vr1 = vr0 + 8u;
            const bool v0_ok = vr0 < span.y, v1_ok = vr1 < span.y;
            const device bfloat* vp0 = keys + ulong(v0_ok ? vr0 : 0u) * KEY + d_vbase + hx;
            const device bfloat* vp1 = keys + ulong(v1_ok ? vr1 : 0u) * KEY + d_vbase + hx;

            auto run_v = [&](thread decltype(o0)& oo, uint dc) {
                const bfloat4 a0 = v0_ok ? *(const device bfloat4*)(vp0 + dc) : z4;
                const bfloat4 a1 = v1_ok ? *(const device bfloat4*)(vp1 + dc) : z4;
                const bfloat4 b0 = v0_ok ? *(const device bfloat4*)(vp0 + dc + 16u) : z4;
                const bfloat4 b1 = v1_ok ? *(const device bfloat4*)(vp1 + dc + 16u) : z4;
                rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3];
                rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3];
                rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3];
                rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3];
                op_pv.run(lp, rv, oo);
            };
            run_v(o0, 0u);
            run_v(o1, 32u);
            run_v(o2, 64u);
            run_v(o3, 96u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u && hx == 0u) {
        if (h0_ok) {
            device float* p0 = partial + ((ulong(r) * a.heads + hr0) * SPLITS + sp_id) * (LAT + 2u);
            p0[0] = m_lo;
            p0[1] = l_lo;
        }
        if (h1_ok) {
            device float* p1 = partial + ((ulong(r) * a.heads + hr1) * SPLITS + sp_id) * (LAT + 2u);
            p1[0] = m_hi;
            p1[1] = l_hi;
        }
    }
    auto store_part = [&](const thread decltype(o0)& oo, uint dc) {
        const uint c_lo = 2u + d_vbase + dc + hx, c_hi = c_lo + 16u;
        if (h0_ok) {
            device float* p0 = partial + ((ulong(r) * a.heads + hr0) * SPLITS + sp_id) * (LAT + 2u);
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                p0[c_lo + uint(e)] = oo[e];
                p0[c_hi + uint(e)] = oo[8 + e];
            }
        }
        if (h1_ok) {
            device float* p1 = partial + ((ulong(r) * a.heads + hr1) * SPLITS + sp_id) * (LAT + 2u);
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                p1[c_lo + uint(e)] = oo[4 + e];
                p1[c_hi + uint(e)] = oo[12 + e];
            }
        }
    };
    store_part(o0, 0u);
    store_part(o1, 32u);
    store_part(o2, 64u);
    store_part(o3, 96u);
}

// Pack Q_nope_lat [rows, heads, 512] float + Q_rope [rows, heads, 64] bfloat -> qpack [heads, rows, 576] bfl...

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

// High-throughput Metal 4 NAX tensor_inline split-K MLA decode attention: BQ=32 heads, BK=192, 8 SGs, 24.4 K...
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

    // Alias Ps (bfloat[32*128] = 8 KB) into the first half of Ss (float[32*128] = 16 KB) -> 16.5 KB total TG...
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
