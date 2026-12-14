// Tiled Metal 4 NAX causal FlashAttention + fused output gate for Qwen4 QSA dense prefill (rows >= 32, D = 256).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4QsaFlashArgs {
    uint rows;
    uint start;
    uint heads;
    uint kv;
    uint proj_w;
    uint round_mid;
    float scale;
    uint pad0;
};

struct Qwen4QsaSparseArgs {
    uint rows;
    uint heads;
    uint kv;
    uint proj_w;
    uint ids_stride;
    uint round_mid;
    float scale;
    uint row_off;
};

struct Qwen4QsaIdxScoresArgs {
    uint rows;
    uint nb;
    uint widest;
    uint top;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 q4_qsa_nax_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Tile BQ=32, BK=32, D=256, 4 SGs (2 Q-bands x 2 D-halves): 22.9 KB TG SRAM, zero parts buffer traffic.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_qsa_flash_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]],
    const device bfloat* GP [[buffer(3)]],
    device bfloat* OUT [[buffer(4)]],
    constant Qwen4QsaFlashArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint BQ = 32u, BK = 32u, D = 256u, LD_KV = 260u, LD_P = 36u;
    const uint h = tg.x;
    const uint q0 = tg.y * BQ;
    if (h >= a.heads || q0 >= a.rows) return;

    const uint kvh = h / (a.heads / a.kv);
    const uint sg_q = sg >> 1;      // 0..1 -> 16 query rows per band
    const uint sg_d = sg & 1u;      // 0..1 -> 128 dims per half
    const uint qr_base = q0 + sg_q * 16u;
    const uint d_base = sg_d * 128u;
    const short2 hm = q4_qsa_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);

    threadgroup bfloat KV[BK * LD_KV];      // 16,640 B: reused for K tile then V tile
    threadgroup float Spart[2u * 16u * 32u]; // 4,096 B: sg_d=1 partial S handoff to sg_d=0
    threadgroup bfloat Ps[2u * 16u * LD_P];  // 2,304 B: softmax P tiles
    threadgroup float Alpha[2u * 16u];       // 128 B: rescale factors exp(m_old - m_new)
    threadgroup float InvL[2u * 16u];        // 128 B: final 1/l

    using namespace mpp::tensor_ops;
    constexpr auto shape_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto shape_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_qk, execution_simdgroup> op_qk;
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

    const uint max_q_in_tg = min(q0 + BQ, a.rows) - 1u;
    const uint k_limit = a.start + max_q_in_tg + 1u;
    const ulong q_row_stride = ulong(a.heads) * D;
    const ulong kv_row_stride = ulong(a.kv) * D;
    const uint q_r0 = qr_base + hy, q_r1 = q_r0 + 8u;
    const bool q0_ok = q_r0 < a.rows, q1_ok = q_r1 < a.rows;

    // Cooperative load mapping: 128 threads load 32 rows x 256 bf16 = 2048 bfloat4 = 16 bfloat4/thread.
    const uint load_r = tid >> 4;          // 0..7 (4 iterations of +8 rows)
    const uint load_c = (tid & 15u) << 4;  // 0, 16, ..., 240 (4 bfloat4 per row)

    for (uint k0 = 0u; k0 < k_limit; k0 += BK) {
        // 1. Load K tile [32, 256] into KV[32][LD_KV]
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint kr = load_r + ri * 8u;
            const uint gk = k0 + kr;
            threadgroup bfloat* dst = KV + kr * LD_KV + load_c;
            if (gk < k_limit) {
                const device bfloat* src = Kc + ulong(gk) * kv_row_stride + ulong(kvh) * D + load_c;
                *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
                *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
                *(threadgroup bfloat4*)(dst + 8u) = *(const device bfloat4*)(src + 8u);
                *(threadgroup bfloat4*)(dst + 12u) = *(const device bfloat4*)(src + 12u);
            } else {
                const bfloat4 z = bfloat4(bfloat(0.0f));
                *(threadgroup bfloat4*)(dst + 0u) = z;
                *(threadgroup bfloat4*)(dst + 4u) = z;
                *(threadgroup bfloat4*)(dst + 8u) = z;
                *(threadgroup bfloat4*)(dst + 12u) = z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Partial S = Q[:, d_base..d_base+127] @ K[:, d_base..d_base+127]^T
        auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;

        const device bfloat* qp0 = Q + ulong(q0_ok ? q_r0 : 0u) * q_row_stride + ulong(h) * D + d_base + hx;
        const device bfloat* qp1 = Q + ulong(q1_ok ? q_r1 : 0u) * q_row_stride + ulong(h) * D + d_base + hx;

        #pragma unroll
        for (uint dk = 0u; dk < 128u; dk += 16u) {
            const bfloat4 qa = q0_ok ? *(const device bfloat4*)(qp0 + dk) : bfloat4(bfloat(0.0f));
            const bfloat4 qb = q1_ok ? *(const device bfloat4*)(qp1 + dk) : bfloat4(bfloat(0.0f));
            lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
            lq[4] = qb[0]; lq[5] = qb[1]; lq[6] = qb[2]; lq[7] = qb[3];

            const threadgroup bfloat* ka = KV + hy * LD_KV + d_base + dk + hx;
            const threadgroup bfloat* kb = KV + (16u + hy) * LD_KV + d_base + dk + hx;
            const bfloat4 r0 = *(const threadgroup bfloat4*)ka;
            const bfloat4 r1 = *(const threadgroup bfloat4*)(ka + 8u * LD_KV);
            const bfloat4 r2 = *(const threadgroup bfloat4*)kb;
            const bfloat4 r3 = *(const threadgroup bfloat4*)(kb + 8u * LD_KV);
            rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
            rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
            rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
            rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
            op_qk.run(lq, rk, s_acc);
        }

        // Combine sg_d=1 partial scores into sg_d=0
        threadgroup float* sp = Spart + sg_q * 512u;
        if (sg_d == 1u) {
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                sp[hy * 32u + hx + uint(e)] = s_acc[e];
                sp[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
                sp[(hy + 8u) * 32u + hx + uint(e)] = s_acc[4 + e];
                sp[(hy + 8u) * 32u + 16u + hx + uint(e)] = s_acc[12 + e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax on sg_d=0 (only 2 simd_shuffle_xor per row, zero barriers!)
        if (sg_d == 0u) {
            const uint lim0 = q0_ok ? (a.start + q_r0 + 1u) : 0u;
            const uint lim1 = q1_ok ? (a.start + q_r1 + 1u) : 0u;
            float sl0[4], sl1[4], sh0[4], sh1[4];
            float mx0 = -INFINITY, mx1 = -INFINITY;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const uint k_a = k0 + hx + uint(e), k_b = k_a + 16u;
                sl0[e] = (k_a < lim0) ? ((s_acc[e] + sp[hy * 32u + hx + uint(e)]) * a.scale) : -INFINITY;
                sl1[e] = (k_b < lim0) ? ((s_acc[8 + e] + sp[hy * 32u + 16u + hx + uint(e)]) * a.scale) : -INFINITY;
                sh0[e] = (k_a < lim1) ? ((s_acc[4 + e] + sp[(hy + 8u) * 32u + hx + uint(e)]) * a.scale) : -INFINITY;
                sh1[e] = (k_b < lim1) ? ((s_acc[12 + e] + sp[(hy + 8u) * 32u + 16u + hx + uint(e)]) * a.scale) : -INFINITY;
                mx0 = metal::max(mx0, metal::max(sl0[e], sl1[e]));
                mx1 = metal::max(mx1, metal::max(sh0[e], sh1[e]));
            }
            mx0 = metal::max(mx0, simd_shuffle_xor(mx0, 1));
            mx0 = metal::max(mx0, simd_shuffle_xor(mx0, 8));
            mx1 = metal::max(mx1, simd_shuffle_xor(mx1, 1));
            mx1 = metal::max(mx1, simd_shuffle_xor(mx1, 8));

            const float mn0 = metal::max(m_lo, mx0);
            const float mn1 = metal::max(m_hi, mx1);
            const float a0 = (m_lo == -INFINITY) ? 0.0f : metal::exp(m_lo - mn0);
            const float a1 = (m_hi == -INFINITY) ? 0.0f : metal::exp(m_hi - mn1);
            float p_sum0 = 0.0f, p_sum1 = 0.0f;
            bfloat4 p0a, p0b, p1a, p1b;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const float ea0 = (sl0[e] == -INFINITY) ? 0.0f : metal::exp(sl0[e] - mn0);
                const float eb0 = (sl1[e] == -INFINITY) ? 0.0f : metal::exp(sl1[e] - mn0);
                const float ea1 = (sh0[e] == -INFINITY) ? 0.0f : metal::exp(sh0[e] - mn1);
                const float eb1 = (sh1[e] == -INFINITY) ? 0.0f : metal::exp(sh1[e] - mn1);
                p_sum0 += ea0 + eb0;
                p_sum1 += ea1 + eb1;
                p0a[e] = bfloat(ea0); p0b[e] = bfloat(eb0);
                p1a[e] = bfloat(ea1); p1b[e] = bfloat(eb1);
            }
            p_sum0 += simd_shuffle_xor(p_sum0, 1); p_sum0 += simd_shuffle_xor(p_sum0, 8);
            p_sum1 += simd_shuffle_xor(p_sum1, 1); p_sum1 += simd_shuffle_xor(p_sum1, 8);
            m_lo = mn0; l_lo = fma(l_lo, a0, p_sum0);
            m_hi = mn1; l_hi = fma(l_hi, a1, p_sum1);

            threadgroup bfloat* pb = Ps + sg_q * 16u * LD_P;
            *(threadgroup bfloat4*)(pb + hy * LD_P + hx) = p0a;
            *(threadgroup bfloat4*)(pb + hy * LD_P + 16u + hx) = p0b;
            *(threadgroup bfloat4*)(pb + (hy + 8u) * LD_P + hx) = p1a;
            *(threadgroup bfloat4*)(pb + (hy + 8u) * LD_P + 16u + hx) = p1b;
            if (hx == 0u) {
                Alpha[sg_q * 16u + hy] = a0;
                Alpha[sg_q * 16u + hy + 8u] = a1;
            }
        }

        // 4. Load V tile [32, 256] into KV[32][LD_KV] (reusing KV buffer!)
        #pragma unroll
        for (uint ri = 0u; ri < 4u; ++ri) {
            const uint kr = load_r + ri * 8u;
            const uint gk = k0 + kr;
            threadgroup bfloat* dst = KV + kr * LD_KV + load_c;
            if (gk < k_limit) {
                const device bfloat* src = Vc + ulong(gk) * kv_row_stride + ulong(kvh) * D + load_c;
                *(threadgroup bfloat4*)(dst + 0u) = *(const device bfloat4*)(src + 0u);
                *(threadgroup bfloat4*)(dst + 4u) = *(const device bfloat4*)(src + 4u);
                *(threadgroup bfloat4*)(dst + 8u) = *(const device bfloat4*)(src + 8u);
                *(threadgroup bfloat4*)(dst + 12u) = *(const device bfloat4*)(src + 12u);
            } else {
                const bfloat4 z = bfloat4(bfloat(0.0f));
                *(threadgroup bfloat4*)(dst + 0u) = z;
                *(threadgroup bfloat4*)(dst + 4u) = z;
                *(threadgroup bfloat4*)(dst + 8u) = z;
                *(threadgroup bfloat4*)(dst + 12u) = z;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Rescale O accumulators and accumulate O += P @ V[:, d_base..d_base+127]
        const float sc0 = Alpha[sg_q * 16u + hy];
        const float sc1 = Alpha[sg_q * 16u + hy + 8u];
        auto rescale_o = [&](thread decltype(o0)& oo) {
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                oo[e] *= sc0; oo[8 + e] *= sc0;
                oo[4 + e] *= sc1; oo[12 + e] *= sc1;
            }
        };
        rescale_o(o0); rescale_o(o1); rescale_o(o2); rescale_o(o3);

        const threadgroup bfloat* pb = Ps + sg_q * 16u * LD_P;
        #pragma unroll
        for (uint pk = 0u; pk < BK; pk += 16u) {
            const threadgroup bfloat* pq = pb + hy * LD_P + pk + hx;
            const bfloat4 pa = *(const threadgroup bfloat4*)pq;
            const bfloat4 pb2 = *(const threadgroup bfloat4*)(pq + 8u * LD_P);
            lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
            lp[4] = pb2[0]; lp[5] = pb2[1]; lp[6] = pb2[2]; lp[7] = pb2[3];

            auto run_v = [&](thread decltype(o0)& oo, uint dc) {
                const threadgroup bfloat* vq0 = KV + (pk + hy) * LD_KV + d_base + dc + hx;
                const threadgroup bfloat* vq1 = vq0 + 16u;
                const bfloat4 a0 = *(const threadgroup bfloat4*)vq0;
                const bfloat4 a1 = *(const threadgroup bfloat4*)(vq0 + 8u * LD_KV);
                const bfloat4 b0 = *(const threadgroup bfloat4*)vq1;
                const bfloat4 b1 = *(const threadgroup bfloat4*)(vq1 + 8u * LD_KV);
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

    if (sg_d == 0u && hx == 0u) {
        InvL[sg_q * 16u + hy] = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        InvL[sg_q * 16u + hy + 8u] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float il0 = InvL[sg_q * 16u + hy];
    const float il1 = InvL[sg_q * 16u + hy + 8u];
    auto gate_out = [&](float val, float g) -> bfloat {
        const float x = float(bfloat(val));
        const float e = metal::precise::exp(a.round_mid != 0u ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
        const float res = (a.round_mid != 0u) ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
            : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
        return bfloat(res);
    };
    auto store_o = [&](const thread decltype(o0)& oo, uint dc) {
        const uint c_lo = d_base + dc + hx, c_hi = c_lo + 16u;
        if (q0_ok) {
            device bfloat* y0 = OUT + (ulong(q_r0) * a.heads + h) * D;
            const device bfloat* g0 = GP + ulong(q_r0) * a.proj_w + h * 512u + 256u;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                y0[c_lo + uint(e)] = gate_out(oo[e] * il0, float(g0[c_lo + uint(e)]));
                y0[c_hi + uint(e)] = gate_out(oo[8 + e] * il0, float(g0[c_hi + uint(e)]));
            }
        }
        if (q1_ok) {
            device bfloat* y1 = OUT + (ulong(q_r1) * a.heads + h) * D;
            const device bfloat* g1 = GP + ulong(q_r1) * a.proj_w + h * 512u + 256u;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                y1[c_lo + uint(e)] = gate_out(oo[4 + e] * il1, float(g1[c_lo + uint(e)]));
                y1[c_hi + uint(e)] = gate_out(oo[12 + e] * il1, float(g1[c_hi + uint(e)]));
            }
        }
    };
    store_o(o0, 0u);
    store_o(o1, 32u);
    store_o(o2, 64u);
    store_o(o3, 96u);
}

// Native Metal 4 NAX index block scorer for QSA sparse prefill (HI=4, DI=128): 16 query rows x 64 blocks/TG.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_qsa_idx_scores_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* POOLED [[buffer(1)]],
    const device int* COMPLETE [[buffer(2)]],
    device float* SC [[buffer(3)]],
    constant Qwen4QsaIdxScoresArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint RQ = 16u, BN = 64u, DI = 128u;
    const uint r0 = tg.y * RQ;
    const uint b0 = tg.x * BN;
    if (r0 >= a.rows || b0 >= a.widest) return;
    const uint r_last = min(r0 + RQ, a.rows) - 1u;
    const int max_c = COMPLETE[r_last];
    if (max_c <= int(a.top) || int(b0) >= max_c) return;

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
        const_cast<device bfloat*>(Q), dextents<int32_t, 2>(int(DI), int(a.rows * 4u)));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tP(
        const_cast<device bfloat*>(POOLED), dextents<int32_t, 2>(int(DI), int(a.nb)));
    constexpr auto desc = matmul2d_descriptor(
        64, 64, 128, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto sQ = tQ.slice(0, int(r0 * 4u));
    auto sP = tP.slice(0, int(b0));
    auto acc = op.template get_destination_cooperative_tensor<decltype(sQ), decltype(sP), float>();
    op.run(sQ, sP, acc);

    threadgroup float S[64u * 64u];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto idx = acc.get_multidimensional_index(i);
            S[uint(idx[1]) * 64u + uint(idx[0])] = metal::max(acc[i], 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_sqrt = 1.0f / metal::precise::sqrt(float(DI));
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint flat = tid + k * 128u;
        const uint qr = flat >> 6;
        const uint bc = flat & 63u;
        const uint r = r0 + qr;
        const uint b = b0 + bc;
        if (r < a.rows && b < a.widest) {
            const int c = COMPLETE[r];
            if (c > int(a.top) && int(b) < c) {
                const uint base = qr * 256u + bc;
                const float sum = S[base] + S[base + 64u] + S[base + 128u] + S[base + 192u];
                SC[ulong(r) * a.nb + b] = sum * inv_sqrt;
            }
        }
    }
}

// Direct-register GQA-grouped Metal 4 NAX sparse QSA FlashAttention + gate (gqa <= 8, D = 256); grid (kv, rows, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_qsa_sparse_flash_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* Kc [[buffer(1)]],
    const device bfloat* Vc [[buffer(2)]],
    const device bfloat* GP [[buffer(3)]],
    const device int* IDS [[buffer(4)]],
    const device int* KEYS [[buffer(5)]],
    const device int* SPARSE [[buffer(6)]],
    device bfloat* OUT [[buffer(7)]],
    constant Qwen4QsaSparseArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BK = 32u, D = 256u, LD_P = 36u;
    const uint kvh = tg.x;
    const uint r = a.row_off + tg.y;
    if (kvh >= a.kv || r >= a.rows) return;

    const uint gqa = a.heads / a.kv;
    const uint h_base = kvh * gqa;
    const uint d_base = sg * 64u;
    const short2 hm = q4_qsa_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);
    const bool h0_ok = hy < gqa;

    const uint n_keys = uint(KEYS[r]);
    const bool is_sparse = SPARSE[r] != 0;
    const device int* ids_row = IDS + ulong(r) * a.ids_stride;
    const ulong kv_row_stride = ulong(a.kv) * D;
    const ulong kv_head_off = ulong(kvh) * D + d_base + hx;

    threadgroup float Spart[4u * 8u * 32u]; // 4,096 B: all 4 SGs partial scores [sg][h][k]
    threadgroup bfloat Ps[8u * LD_P];       // 576 B: softmax weights P[8, 32]
    threadgroup float Alpha[8u];            // 32 B: online softmax rescale
    threadgroup float InvL[8u];             // 32 B: final 1/l

    bfloat4 q_lo[4];
    const device bfloat* qp0 = Q + (ulong(r) * a.heads + h_base + (h0_ok ? hy : 0u)) * D + d_base + hx;
    const bfloat4 zbf = bfloat4(bfloat(0.0f));
    #pragma unroll
    for (uint qi = 0u; qi < 4u; ++qi) q_lo[qi] = h0_ok ? *(const device bfloat4*)(qp0 + qi * 16u) : zbf;

    using namespace mpp::tensor_ops;
    constexpr auto shape_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto shape_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_qk, execution_simdgroup> op_qk;
    matmul2d<shape_pv, execution_simdgroup> op_pv;
    auto lq = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto rk = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto lp = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto rv = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lp)>, metal::remove_addrspace_t<decltype(rv)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { o0[e] = 0.0f; o1[e] = 0.0f; }
    lq[4] = bfloat(0.0f); lq[5] = bfloat(0.0f); lq[6] = bfloat(0.0f); lq[7] = bfloat(0.0f);
    lp[4] = bfloat(0.0f); lp[5] = bfloat(0.0f); lp[6] = bfloat(0.0f); lp[7] = bfloat(0.0f);

    float m_s0 = -INFINITY, m_s1 = -INFINITY;
    float l_s0 = 0.0f, l_s1 = 0.0f;
    const uint sh0 = sg * 2u, sh1 = sh0 + 1u;

    for (uint k0 = 0u; k0 < n_keys; k0 += BK) {
        const uint j0 = k0 + hy, j1 = j0 + 8u, j2 = j0 + 16u, j3 = j0 + 24u;
        const bool ok0 = j0 < n_keys, ok1 = j1 < n_keys, ok2 = j2 < n_keys, ok3 = j3 < n_keys;
        const ulong off0 = ok0 ? (ulong(is_sparse ? uint(ids_row[j0]) : j0) * kv_row_stride + kv_head_off) : 0ul;
        const ulong off1 = ok1 ? (ulong(is_sparse ? uint(ids_row[j1]) : j1) * kv_row_stride + kv_head_off) : 0ul;
        const ulong off2 = ok2 ? (ulong(is_sparse ? uint(ids_row[j2]) : j2) * kv_row_stride + kv_head_off) : 0ul;
        const ulong off3 = ok3 ? (ulong(is_sparse ? uint(ids_row[j3]) : j3) * kv_row_stride + kv_head_off) : 0ul;

        // 1. Partial S = Q[:, d_base..+63] @ K[:, d_base..+63]^T directly from device L1/L2.
        auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) s_acc[e] = 0.0f;

        const device bfloat* kp0 = Kc + off0, *kp1 = Kc + off1, *kp2 = Kc + off2, *kp3 = Kc + off3;
        #pragma unroll
        for (uint qi = 0u; qi < 4u; ++qi) {
            const uint dk = qi * 16u;
            const bfloat4 qa = q_lo[qi];
            lq[0] = qa[0]; lq[1] = qa[1]; lq[2] = qa[2]; lq[3] = qa[3];
            const bfloat4 r0 = ok0 ? *(const device bfloat4*)(kp0 + dk) : zbf;
            const bfloat4 r1 = ok1 ? *(const device bfloat4*)(kp1 + dk) : zbf;
            const bfloat4 r2 = ok2 ? *(const device bfloat4*)(kp2 + dk) : zbf;
            const bfloat4 r3 = ok3 ? *(const device bfloat4*)(kp3 + dk) : zbf;
            rk[0] = r0[0]; rk[1] = r0[1]; rk[2] = r0[2]; rk[3] = r0[3];
            rk[4] = r1[0]; rk[5] = r1[1]; rk[6] = r1[2]; rk[7] = r1[3];
            rk[8] = r2[0]; rk[9] = r2[1]; rk[10] = r2[2]; rk[11] = r2[3];
            rk[12] = r3[0]; rk[13] = r3[1]; rk[14] = r3[2]; rk[15] = r3[3];
            op_qk.run(lq, rk, s_acc);
        }

        threadgroup float* sp = Spart + sg * 256u;
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            sp[hy * 32u + hx + uint(e)] = s_acc[e];
            sp[hy * 32u + 16u + hx + uint(e)] = s_acc[8 + e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. 4-SG parallel online softmax: each SG owns 2 GQA heads, 1 lane per key column (0..31).
        const bool col_ok = (k0 + lane) < n_keys;
        auto do_head = [&](uint hh, thread float& m_cur, thread float& l_cur) {
            if (hh < gqa) {
                const uint off = hh * 32u + lane;
                const float tot_s = Spart[off] + Spart[256u + off] + Spart[512u + off] + Spart[768u + off];
                const float sc = col_ok ? (tot_s * a.scale) : -INFINITY;
                const float mx = simd_max(sc);
                const float mn = metal::max(m_cur, mx);
                const float al = (m_cur == -INFINITY) ? 0.0f : metal::exp(m_cur - mn);
                const float w = (sc == -INFINITY) ? 0.0f : metal::exp(sc - mn);
                l_cur = l_cur * al + simd_sum(w);
                m_cur = mn;
                Ps[hh * LD_P + lane] = bfloat(w);
                if (lane == 0u) Alpha[hh] = al;
            } else if (lane == 0u) {
                Alpha[hh] = 0.0f;
            }
        };
        do_head(sh0, m_s0, l_s0);
        do_head(sh1, m_s1, l_s1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O and accumulate O += P @ V directly from device L1/L2.
        const float sc0 = Alpha[hy];
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            o0[e] *= sc0; o0[8 + e] *= sc0;
            o1[e] *= sc0; o1[8 + e] *= sc0;
        }

        const device bfloat* vp0 = Vc + off0, *vp1 = Vc + off1, *vp2 = Vc + off2, *vp3 = Vc + off3;
        auto run_v_pair = [&](uint pk, const device bfloat* va, bool oka, const device bfloat* vb, bool okb) {
            const bfloat4 pa = *(const threadgroup bfloat4*)(Ps + hy * LD_P + pk + hx);
            lp[0] = pa[0]; lp[1] = pa[1]; lp[2] = pa[2]; lp[3] = pa[3];
            auto run_dc = [&](thread decltype(o0)& oo, uint dc) {
                const bfloat4 a0 = oka ? *(const device bfloat4*)(va + dc) : zbf;
                const bfloat4 a1 = okb ? *(const device bfloat4*)(vb + dc) : zbf;
                const bfloat4 b0 = oka ? *(const device bfloat4*)(va + dc + 16u) : zbf;
                const bfloat4 b1 = okb ? *(const device bfloat4*)(vb + dc + 16u) : zbf;
                rv[0] = a0[0]; rv[1] = a0[1]; rv[2] = a0[2]; rv[3] = a0[3];
                rv[4] = a1[0]; rv[5] = a1[1]; rv[6] = a1[2]; rv[7] = a1[3];
                rv[8] = b0[0]; rv[9] = b0[1]; rv[10] = b0[2]; rv[11] = b0[3];
                rv[12] = b1[0]; rv[13] = b1[1]; rv[14] = b1[2]; rv[15] = b1[3];
                op_pv.run(lp, rv, oo);
            };
            run_dc(o0, 0u);
            run_dc(o1, 32u);
        };
        run_v_pair(0u, vp0, ok0, vp1, ok1);
        run_v_pair(16u, vp2, ok2, vp3, ok3);
    }

    if (lane == 0u) {
        if (sh0 < gqa) InvL[sh0] = (l_s0 == 0.0f) ? 0.0f : (1.0f / l_s0);
        if (sh1 < gqa) InvL[sh1] = (l_s1 == 0.0f) ? 0.0f : (1.0f / l_s1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!h0_ok) return;
    const float il0 = InvL[hy];
    const uint hh = h_base + hy;
    device bfloat* y0 = OUT + (ulong(r) * a.heads + hh) * D;
    const device bfloat* g0 = GP + ulong(r) * a.proj_w + hh * 512u + 256u;
    auto gate_out = [&](float val, float g) -> bfloat {
        const float x = float(bfloat(val));
        const float e = metal::precise::exp(a.round_mid != 0u ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
        const float res = (a.round_mid != 0u) ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
            : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
        return bfloat(res);
    };
    auto store_o = [&](const thread decltype(o0)& oo, uint dc) {
        const uint c_lo = d_base + dc + hx, c_hi = c_lo + 16u;
        const bfloat4 gv_lo = *(const device bfloat4*)(g0 + c_lo);
        const bfloat4 gv_hi = *(const device bfloat4*)(g0 + c_hi);
        bfloat4 out_lo, out_hi;
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            out_lo[e] = gate_out(oo[e] * il0, float(gv_lo[e]));
            out_hi[e] = gate_out(oo[8 + e] * il0, float(gv_hi[e]));
        }
        *(device bfloat4*)(y0 + c_lo) = out_lo;
        *(device bfloat4*)(y0 + c_hi) = out_hi;
    };
    store_o(o0, 0u);
    store_o(o1, 32u);
}

#endif
