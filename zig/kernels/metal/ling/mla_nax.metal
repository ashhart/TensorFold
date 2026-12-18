// Metal 4 NAX FlashMLA causal prefill and 16-head decode attention for Ling-3.1/3.2 (LAT=512, ROPE=64, KEY=576).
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
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_mla_attend_nax(
    const device bfloat* q [[buffer(0)]],
    const device float* qlat [[buffer(1)]],
    const device LingMlaRow* mrows [[buffer(2)]],
    device float* olat [[buffer(3)]],
    constant LingMlaNaxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint LAT = 512u, ROPE = 64u, KEY = LAT + ROPE, NOPE = 128u, QD = NOPE + ROPE;
    constexpr uint BQ = 16u, BK = 32u, LD_P = 36u;

    const uint hl = tg.x;
    const uint q0 = tg.y * BQ;
    if (hl >= a.heads || q0 >= a.rows) return;

    const short2 hm = ling_mla_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);

    const uint q_r0 = q0 + hy, q_r1 = q_r0 + 8u;
    const bool q0_ok = q_r0 < a.rows, q1_ok = q_r1 < a.rows;
    const uint slot = mrows[q0].slot;
    const uint last_q = min(q0 + BQ, a.rows) - 1u;
    const uint k_limit = mrows[last_q].pos + 1u;
    const uint lim0 = q0_ok ? (mrows[q_r0].pos + 1u) : 0u;
    const uint lim1 = q1_ok ? (mrows[q_r1].pos + 1u) : 0u;
    const device bfloat* keys = a.cache + ulong(slot) * ulong(a.slot_keys) * ulong(KEY);

    threadgroup float Spart[3u * 16u * 32u]; // 6,144 B
    threadgroup bfloat Ps[16u * LD_P];       // 1,152 B
    threadgroup float Alpha[16u];            // 64 B
    threadgroup float InvL[16u];             // 64 B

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
    const device float* ql0 = qlat + (ulong(q0_ok ? q_r0 : 0u) * a.heads + hl) * LAT;
    const device float* ql1 = qlat + (ulong(q1_ok ? q_r1 : 0u) * a.heads + hl) * LAT;
    const device bfloat* qr0 = q + ulong(q0_ok ? q_r0 : 0u) * a.q_stride + hl * QD + NOPE;
    const device bfloat* qr1 = q + ulong(q1_ok ? q_r1 : 0u) * a.q_stride + hl * QD + NOPE;

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    bfloat4 qreg0[9], qreg1[9];
    #pragma unroll
    for (uint s = 0u; s < 9u; ++s) {
        const uint d = d_qk0 + s * 16u + hx;
        if (d < LAT) {
            qreg0[s] = q0_ok ? bfloat4(*(const device float4*)(ql0 + d)) : z4;
            qreg1[s] = q1_ok ? bfloat4(*(const device float4*)(ql1 + d)) : z4;
        } else {
            const uint rd = d - LAT;
            qreg0[s] = q0_ok ? *(const device bfloat4*)(qr0 + rd) : z4;
            qreg1[s] = q1_ok ? *(const device bfloat4*)(qr1 + rd) : z4;
        }
    }

    const uint d_vbase = sg * 128u;

    for (uint k0 = 0u; k0 < k_limit; k0 += BK) {
        auto s_acc = op_qk.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(lq)>, metal::remove_addrspace_t<decltype(rk)>, float>();

        const uint kr0 = k0 + hy, kr1 = kr0 + 8u, kr2 = kr0 + 16u, kr3 = kr0 + 24u;
        const bool k0_ok = kr0 < k_limit, k1_ok = kr1 < k_limit, k2_ok = kr2 < k_limit, k3_ok = kr3 < k_limit;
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
                sl0[e] = (k_a < lim0) ? (va0 * a.scale) : -INFINITY;
                sl1[e] = (k_b < lim0) ? (vb0 * a.scale) : -INFINITY;
                sh0[e] = (k_a < lim1) ? (va1 * a.scale) : -INFINITY;
                sh1[e] = (k_b < lim1) ? (vb1 * a.scale) : -INFINITY;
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
            const bool v0_ok = vr0 < k_limit, v1_ok = vr1 < k_limit;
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
        InvL[hy] = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
        InvL[hy + 8u] = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float il0 = InvL[hy];
    const float il1 = InvL[hy + 8u];
    auto store_o = [&](const thread decltype(o0)& oo, uint dc) {
        const uint c_lo = d_vbase + dc + hx, c_hi = c_lo + 16u;
        if (q0_ok) {
            device float* y0 = olat + (ulong(q_r0) * a.heads + hl) * LAT;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                y0[c_lo + uint(e)] = oo[e] * il0;
                y0[c_hi + uint(e)] = oo[8 + e] * il0;
            }
        }
        if (q1_ok) {
            device float* y1 = olat + (ulong(q_r1) * a.heads + hl) * LAT;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                y1[c_lo + uint(e)] = oo[4 + e] * il1;
                y1[c_hi + uint(e)] = oo[12 + e] * il1;
            }
        }
    };
    store_o(o0, 0u);
    store_o(o1, 32u);
    store_o(o2, 64u);
    store_o(o3, 96u);
}

// Batched NAX MLA qlat: qlat[r,h]=q[r,h]@kvb[h]. Grid=(heads,(rows+31)/32,4), TG=(128,1,1), 0 B SRAM.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_mla_qlat_nax(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* kvb [[buffer(1)]],
    device float* qlat [[buffer(2)]],
    constant LingMlaNaxArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint LAT = 512u, NOPE = 128u, VD = 128u, QD = 192u;
    const uint hl = tg.x;
    const uint r_base = tg.y * 32u;
    const uint c_base = tg.z * 128u + sg * 32u;
    if (hl >= a.heads || r_base >= a.rows) return;

    const short2 hm = ling_mla_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);
    const uint r0 = r_base + hy, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    const bool ok0 = r0 < a.rows, ok1 = r1 < a.rows, ok2 = r2 < a.rows, ok3 = r3 < a.rows;

    const device bfloat* q0 = q + ulong(ok0 ? r0 : 0u) * a.q_stride + hl * QD + hx;
    const device bfloat* q1 = q + ulong(ok1 ? r1 : 0u) * a.q_stride + hl * QD + hx;
    const device bfloat* q2 = q + ulong(ok2 ? r2 : 0u) * a.q_stride + hl * QD + hx;
    const device bfloat* q3 = q + ulong(ok3 ? r3 : 0u) * a.q_stride + hl * QD + hx;
    const device bfloat* wk = kvb + ulong(a.head0 + hl) * (NOPE + VD) * LAT + c_base + hx;

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto r = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l)>, metal::remove_addrspace_t<decltype(r)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l)>, metal::remove_addrspace_t<decltype(r)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint k = 0u; k < NOPE; k += 16u) {
        const device bfloat* wp0 = wk + ulong(k + hy) * LAT;
        const device bfloat* wp1 = wp0 + 8u * LAT;
        const bfloat4 w0 = *(const device bfloat4*)wp0;
        const bfloat4 w1 = *(const device bfloat4*)wp1;
        const bfloat4 w2 = *(const device bfloat4*)(wp0 + 16u);
        const bfloat4 w3 = *(const device bfloat4*)(wp1 + 16u);
        r[0] = w0[0]; r[1] = w0[1]; r[2] = w0[2]; r[3] = w0[3];
        r[4] = w1[0]; r[5] = w1[1]; r[6] = w1[2]; r[7] = w1[3];
        r[8] = w2[0]; r[9] = w2[1]; r[10] = w2[2]; r[11] = w2[3];
        r[12] = w3[0]; r[13] = w3[1]; r[14] = w3[2]; r[15] = w3[3];

        const bfloat4 a0 = ok0 ? *(const device bfloat4*)(q0 + k) : z4;
        const bfloat4 a1 = ok1 ? *(const device bfloat4*)(q1 + k) : z4;
        l[0] = a0[0]; l[1] = a0[1]; l[2] = a0[2]; l[3] = a0[3];
        l[4] = a1[0]; l[5] = a1[1]; l[6] = a1[2]; l[7] = a1[3];
        op.run(l, r, acc0);

        if (r_base + 16u < a.rows) {
            const bfloat4 a2 = ok2 ? *(const device bfloat4*)(q2 + k) : z4;
            const bfloat4 a3 = ok3 ? *(const device bfloat4*)(q3 + k) : z4;
            l[0] = a2[0]; l[1] = a2[1]; l[2] = a2[2]; l[3] = a2[3];
            l[4] = a3[0]; l[5] = a3[1]; l[6] = a3[2]; l[7] = a3[3];
            op.run(l, r, acc1);
        }
    }

    auto store_tile = [&](const thread decltype(acc0)& cc, uint ra, bool oka, uint rb, bool okb) {
        const uint c_lo = c_base + hx, c_hi = c_lo + 16u;
        if (oka) {
            device float* dst = qlat + (ulong(ra) * a.heads + hl) * LAT;
            #pragma unroll
            for (short e = 0; e < 4; ++e) { dst[c_lo + uint(e)] = cc[e]; dst[c_hi + uint(e)] = cc[8 + e]; }
        }
        if (okb) {
            device float* dst = qlat + (ulong(rb) * a.heads + hl) * LAT;
            #pragma unroll
            for (short e = 0; e < 4; ++e) { dst[c_lo + uint(e)] = cc[4 + e]; dst[c_hi + uint(e)] = cc[12 + e]; }
        }
    };
    store_tile(acc0, r0, ok0, r1, ok1);
    if (r_base + 16u < a.rows) store_tile(acc1, r2, ok2, r3, ok3);
}

// Batched NAX MLA W_uv + sigmoid gate: y=bf16(bf16(olat@W_uv^T)*bf16(sigmoid(gate))). Grid=(heads,(rows+31)/32,1).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_mla_uv_nax(
    const device float* olat [[buffer(0)]],
    const device bfloat* kvb [[buffer(1)]],
    const device bfloat* gate [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LingMlaNaxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint LAT = 512u, NOPE = 128u, VD = 128u;
    const uint hl = tg.x;
    const uint r_base = tg.y * 32u;
    const uint v_base = sg * 32u;
    if (hl >= a.heads || r_base >= a.rows) return;

    const short2 hm = ling_mla_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);
    const uint r0 = r_base + hy, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    const bool ok0 = r0 < a.rows, ok1 = r1 < a.rows, ok2 = r2 < a.rows, ok3 = r3 < a.rows;

    const device float* o0 = olat + (ulong(ok0 ? r0 : 0u) * a.heads + hl) * LAT + hx;
    const device float* o1 = olat + (ulong(ok1 ? r1 : 0u) * a.heads + hl) * LAT + hx;
    const device float* o2 = olat + (ulong(ok2 ? r2 : 0u) * a.heads + hl) * LAT + hx;
    const device float* o3 = olat + (ulong(ok3 ? r3 : 0u) * a.heads + hl) * LAT + hx;
    const device bfloat* wv = kvb + (ulong(a.head0 + hl) * (NOPE + VD) + NOPE + v_base) * LAT + hx;

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto r = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l)>, metal::remove_addrspace_t<decltype(r)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l)>, metal::remove_addrspace_t<decltype(r)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint k = 0u; k < LAT; k += 16u) {
        const device bfloat* wp = wv + k;
        const bfloat4 w0 = *(const device bfloat4*)(wp + ulong(hy) * LAT);
        const bfloat4 w1 = *(const device bfloat4*)(wp + ulong(hy + 8u) * LAT);
        const bfloat4 w2 = *(const device bfloat4*)(wp + ulong(hy + 16u) * LAT);
        const bfloat4 w3 = *(const device bfloat4*)(wp + ulong(hy + 24u) * LAT);
        r[0] = w0[0]; r[1] = w0[1]; r[2] = w0[2]; r[3] = w0[3];
        r[4] = w1[0]; r[5] = w1[1]; r[6] = w1[2]; r[7] = w1[3];
        r[8] = w2[0]; r[9] = w2[1]; r[10] = w2[2]; r[11] = w2[3];
        r[12] = w3[0]; r[13] = w3[1]; r[14] = w3[2]; r[15] = w3[3];

        const bfloat4 a0 = ok0 ? bfloat4(*(const device float4*)(o0 + k)) : z4;
        const bfloat4 a1 = ok1 ? bfloat4(*(const device float4*)(o1 + k)) : z4;
        l[0] = a0[0]; l[1] = a0[1]; l[2] = a0[2]; l[3] = a0[3];
        l[4] = a1[0]; l[5] = a1[1]; l[6] = a1[2]; l[7] = a1[3];
        op.run(l, r, acc0);

        if (r_base + 16u < a.rows) {
            const bfloat4 a2 = ok2 ? bfloat4(*(const device float4*)(o2 + k)) : z4;
            const bfloat4 a3 = ok3 ? bfloat4(*(const device float4*)(o3 + k)) : z4;
            l[0] = a2[0]; l[1] = a2[1]; l[2] = a2[2]; l[3] = a2[3];
            l[4] = a3[0]; l[5] = a3[1]; l[6] = a3[2]; l[7] = a3[3];
            op.run(l, r, acc1);
        }
    }

    auto store_tile = [&](const thread decltype(acc0)& cc, uint ra, bool oka, uint rb, bool okb) {
        const uint col_lo = hl * VD + v_base + hx, col_hi = col_lo + 16u;
        if (oka) {
            const device bfloat* gp = gate + ulong(ra) * a.gate_stride;
            device bfloat* yp = y + ulong(ra) * a.out_stride;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const float g0 = float(bfloat(1.0f / (1.0f + precise::exp(-float(gp[col_lo + uint(e)])))));
                const float g1 = float(bfloat(1.0f / (1.0f + precise::exp(-float(gp[col_hi + uint(e)])))));
                yp[col_lo + uint(e)] = bfloat(float(bfloat(cc[e])) * g0);
                yp[col_hi + uint(e)] = bfloat(float(bfloat(cc[8 + e])) * g1);
            }
        }
        if (okb) {
            const device bfloat* gp = gate + ulong(rb) * a.gate_stride;
            device bfloat* yp = y + ulong(rb) * a.out_stride;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const float g0 = float(bfloat(1.0f / (1.0f + precise::exp(-float(gp[col_lo + uint(e)])))));
                const float g1 = float(bfloat(1.0f / (1.0f + precise::exp(-float(gp[col_hi + uint(e)])))));
                yp[col_lo + uint(e)] = bfloat(float(bfloat(cc[4 + e])) * g0);
                yp[col_hi + uint(e)] = bfloat(float(bfloat(cc[12 + e])) * g1);
            }
        }
    };
    store_tile(acc0, r0, ok0, r1, ok1);
    if (r_base + 16u < a.rows) store_tile(acc1, r2, ok2, r3, ok3);
}

// K-split=4 NAX MLA W_uv + sigmoid gate for rows <= 16. Grid=(heads,(rows+15)/16,4), TG=(128,1,1).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_mla_uv_nax_ks4(
    const device float* olat [[buffer(0)]],
    const device bfloat* kvb [[buffer(1)]],
    const device bfloat* gate [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LingMlaNaxArgs& a [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint LAT = 512u, NOPE = 128u, VD = 128u;
    const uint hl = tg.x;
    const uint r_base = tg.y * 16u;
    const uint v_base = tg.z * 32u;
    if (hl >= a.heads || r_base >= a.rows) return;

    const short2 hm = ling_mla_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);
    const uint r0 = r_base + hy, r1 = r0 + 8u;
    const bool ok0 = r0 < a.rows, ok1 = r1 < a.rows;
    const uint k0_s = sg * 128u, k1_s = k0_s + 128u;

    const device float* o0 = olat + (ulong(ok0 ? r0 : 0u) * a.heads + hl) * LAT + hx;
    const device float* o1 = olat + (ulong(ok1 ? r1 : 0u) * a.heads + hl) * LAT + hx;
    const device bfloat* wv = kvb + (ulong(a.head0 + hl) * (NOPE + VD) + NOPE + v_base) * LAT + hx;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroup> op0;
    matmul2d<da, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto r = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l)>, metal::remove_addrspace_t<decltype(r)>, float>();

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint k = k0_s; k < k1_s; k += 16u) {
        const device bfloat* wp = wv + k;
        const bfloat4 w0 = *(const device bfloat4*)(wp + ulong(hy) * LAT);
        const bfloat4 w1 = *(const device bfloat4*)(wp + ulong(hy + 8u) * LAT);
        const bfloat4 w2 = *(const device bfloat4*)(wp + ulong(hy + 16u) * LAT);
        const bfloat4 w3 = *(const device bfloat4*)(wp + ulong(hy + 24u) * LAT);
        r[0] = w0[0]; r[1] = w0[1]; r[2] = w0[2]; r[3] = w0[3];
        r[4] = w1[0]; r[5] = w1[1]; r[6] = w1[2]; r[7] = w1[3];
        r[8] = w2[0]; r[9] = w2[1]; r[10] = w2[2]; r[11] = w2[3];
        r[12] = w3[0]; r[13] = w3[1]; r[14] = w3[2]; r[15] = w3[3];

        const bfloat4 a0 = ok0 ? bfloat4(*(const device float4*)(o0 + k)) : z4;
        const bfloat4 a1 = ok1 ? bfloat4(*(const device float4*)(o1 + k)) : z4;
        l[0] = a0[0]; l[1] = a0[1]; l[2] = a0[2]; l[3] = a0[3];
        l[4] = a1[0]; l[5] = a1[1]; l[6] = a1[2]; l[7] = a1[3];
        if (k == k0_s) op0.run(l, r, acc);
        else op.run(l, r, acc);
    }

    threadgroup float part[4][16][32];
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        part[sg][hy][hx + e] = acc[e]; part[sg][hy][16u + hx + e] = acc[8 + e];
        part[sg][hy + 8u][hx + e] = acc[4 + e]; part[sg][hy + 8u][16u + hx + e] = acc[12 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m_rem = min(16u, a.rows - r_base);
    for (uint rr = sg; rr < m_rem; rr += 4u) {
        const float v = part[0][rr][lane] + part[1][rr][lane] + part[2][rr][lane] + part[3][rr][lane];
        const uint col = hl * VD + v_base + lane;
        const float gv = float(bfloat(1.0f / (1.0f + precise::exp(-float(gate[ulong(r_base + rr) * a.gate_stride + col])))));
        y[ulong(r_base + rr) * a.out_stride + col] = bfloat(float(bfloat(v)) * gv);
    }
}

#endif
