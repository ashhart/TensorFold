// Chunkwise WY Parallel Gated DeltaNet (chunk=64) on Metal 4 NAX for prefill (last_only, rows >= 32).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Qwen4GdnChunkArgs {
    uint nk;
    uint nv;
    uint rows;
    uint nc;
    uint is_sigmoid;
    uint norm_round;
    uint conv_round;
    float eps;
    ulong off_q;
    ulong off_k;
    ulong off_v;
    ulong off_w;
    ulong off_u;
    ulong off_kdt;
    ulong off_m;
    ulong off_lg;
    ulong off_beta;
    ulong off_gend;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 q4_gdn_nax_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

inline float q4_gc_bsig(float x) {
    const float e = metal::exp(-metal::abs(x));
    return float(bfloat((x < 0.0f ? e : 1.0f) / (1.0f + e)));
}

inline float q4_gc_bsilu(float x) {
    const float e = metal::exp(-metal::abs(x));
    return float(bfloat((x < 0.0f ? x * e : x) / (1.0f + e)));
}

inline float q4_gc_log1p(float x) {
    const float u = 1.0f + x;
    return u == 1.0f ? x : x * (metal::log(u) / (u - 1.0f));
}

inline float q4_gc_softplus(float x) {
    return x > 20.0f ? x : q4_gc_log1p(metal::exp(x));
}

// Kernel 1A: 8-row sliding Conv1d + SiLU + L2-norm + gates + final conv tail; grid (NV, NC*8, 1), TG 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_gdn_chunk_qkv(
    const device bfloat* P [[buffer(0)]],
    const device bfloat* CS [[buffer(1)]],
    const device float* CW [[buffer(2)]],
    const device float* ALOG [[buffer(3)]],
    const device float* DT [[buffer(4)]],
    device bfloat* CSO [[buffer(5)]],
    device uchar* SCR [[buffer(6)]],
    constant Qwen4GdnChunkArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, TAPS = 4u, RB = 8u;
    const uint hv = tg.x;
    const uint r_base = tg.y * RB;
    const uint r_pad = a.nc * 64u;
    if (hv >= a.nv || r_base >= r_pad) return;

    const uint NK = a.nk, NV = a.nv;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const bool owns_qk = (hv % ratio) == 0u;
    const uint C = (2u * NK + NV) * DK;
    const uint PW = C + NV * DV + 2u * NV;

    device bfloat* Q_buf = reinterpret_cast<device bfloat*>(SCR + a.off_q);
    device bfloat* K_buf = reinterpret_cast<device bfloat*>(SCR + a.off_k);
    device bfloat* V_buf = reinterpret_cast<device bfloat*>(SCR + a.off_v);
    device float* LG_buf = reinterpret_cast<device float*>(SCR + a.off_lg);
    device float* BT_buf = reinterpret_cast<device float*>(SCR + a.off_beta);

    if (r_base >= a.rows) {
        for (uint ri = 0u; ri < RB; ++ri) {
            const uint r = r_base + ri;
            const ulong dst_v = (ulong(hv) * r_pad + r) * DK + tid;
            V_buf[dst_v] = bfloat(0.0f);
            if (owns_qk) {
                K_buf[(ulong(hk) * r_pad + r) * DK + tid] = bfloat(0.0f);
                for (uint s = 0u; s < ratio; ++s) Q_buf[(ulong(hv + s) * r_pad + r) * DK + tid] = bfloat(0.0f);
            }
            if (tid == 0u) {
                LG_buf[ulong(hv) * r_pad + r] = 0.0f;
                BT_buf[ulong(hv) * r_pad + r] = 0.0f;
            }
        }
        return;
    }

    const uint cq = hk * DK + tid;
    const uint ck = NK * DK + hk * DK + tid;
    const uint cv_c = 2u * NK * DK + hv * DV + tid;
    const float4 cw_v = *(const device float4*)(CW + ulong(cv_c) * TAPS);
    const float4 cw_q = owns_qk ? *(const device float4*)(CW + ulong(cq) * TAPS) : float4(0.0f);
    const float4 cw_k = owns_qk ? *(const device float4*)(CW + ulong(ck) * TAPS) : float4(0.0f);

    auto load_hist = [&](uint c, uint row_m3) -> bfloat {
        return (row_m3 < 3u) ? CS[ulong(row_m3) * C + c] : P[ulong(row_m3 - 3u) * PW + c];
    };
    bfloat v0 = load_hist(cv_c, r_base + 0u), v1 = load_hist(cv_c, r_base + 1u), v2 = load_hist(cv_c, r_base + 2u);
    bfloat q0 = bfloat(0.0f), q1 = bfloat(0.0f), q2 = bfloat(0.0f);
    bfloat k0 = bfloat(0.0f), k1 = bfloat(0.0f), k2 = bfloat(0.0f);
    if (owns_qk) {
        q0 = load_hist(cq, r_base + 0u); q1 = load_hist(cq, r_base + 1u); q2 = load_hist(cq, r_base + 2u);
        k0 = load_hist(ck, r_base + 0u); k1 = load_hist(ck, r_base + 1u); k2 = load_hist(ck, r_base + 2u);
    }

    const float neg_exp_a = -metal::exp(ALOG[hv]);
    const float dt_h = DT[hv];
    threadgroup float sq_sg[2][4], sk_sg[2][4];

    for (uint ri = 0u; ri < RB; ++ri) {
        const uint r = r_base + ri;
        const ulong dst_v = (ulong(hv) * r_pad + r) * DK + tid;
        if (r >= a.rows) {
            V_buf[dst_v] = bfloat(0.0f);
            if (owns_qk) {
                K_buf[(ulong(hk) * r_pad + r) * DK + tid] = bfloat(0.0f);
                for (uint s = 0u; s < ratio; ++s) Q_buf[(ulong(hv + s) * r_pad + r) * DK + tid] = bfloat(0.0f);
            }
            if (tid == 0u) {
                LG_buf[ulong(hv) * r_pad + r] = 0.0f;
                BT_buf[ulong(hv) * r_pad + r] = 0.0f;
            }
            continue;
        }
        const bool is_last = (r + 1u == a.rows);
        const bfloat v3 = P[ulong(r) * PW + cv_c];
        float v_sum = fma(cw_v.w, float(v3), fma(cw_v.z, float(v2), fma(cw_v.y, float(v1), cw_v.x * float(v0))));
        if (is_last) {
            CSO[0u * C + cv_c] = v1; CSO[1u * C + cv_c] = v2; CSO[2u * C + cv_c] = v3;
        }
        V_buf[dst_v] = bfloat(q4_gc_bsilu(a.conv_round != 0u ? float(bfloat(v_sum)) : v_sum));
        v0 = v1; v1 = v2; v2 = v3;

        if (owns_qk) {
            const bfloat q3 = P[ulong(r) * PW + cq];
            const bfloat k3 = P[ulong(r) * PW + ck];
            float q_sum = fma(cw_q.w, float(q3), fma(cw_q.z, float(q2), fma(cw_q.y, float(q1), cw_q.x * float(q0))));
            float k_sum = fma(cw_k.w, float(k3), fma(cw_k.z, float(k2), fma(cw_k.y, float(k1), cw_k.x * float(k0))));
            if (is_last) {
                CSO[0u * C + cq] = q1; CSO[1u * C + cq] = q2; CSO[2u * C + cq] = q3;
                CSO[0u * C + ck] = k1; CSO[1u * C + ck] = k2; CSO[2u * C + ck] = k3;
            }
            const float qv = q4_gc_bsilu(a.conv_round != 0u ? float(bfloat(q_sum)) : q_sum);
            const float kv = q4_gc_bsilu(a.conv_round != 0u ? float(bfloat(k_sum)) : k_sum);
            const float q_ss = simd_sum(qv * qv);
            const float k_ss = simd_sum(kv * kv);
            const uint sb = ri & 1u;
            if (lane == 0u) { sq_sg[sb][sg] = q_ss; sk_sg[sb][sg] = k_ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float iq = metal::rsqrt(sq_sg[sb][0] + sq_sg[sb][1] + sq_sg[sb][2] + sq_sg[sb][3] + 1e-6f) * metal::rsqrt(float(DK));
            const float ik = metal::rsqrt(sk_sg[sb][0] + sk_sg[sb][1] + sk_sg[sb][2] + sk_sg[sb][3] + 1e-6f);
            const bfloat qn = bfloat(qv * iq);
            K_buf[(ulong(hk) * r_pad + r) * DK + tid] = bfloat(kv * ik);
            for (uint s = 0u; s < ratio; ++s) Q_buf[(ulong(hv + s) * r_pad + r) * DK + tid] = qn;
            q0 = q1; q1 = q2; q2 = q3;
            k0 = k1; k1 = k2; k2 = k3;
        }

        if (tid == 0u) {
            const float b = float(P[ulong(r) * PW + C + NV * DV + hv]);
            const float av = float(P[ulong(r) * PW + C + NV * DV + NV + hv]);
            LG_buf[ulong(hv) * r_pad + r] = neg_exp_a * q4_gc_softplus(av + dt_h);
            BT_buf[ulong(hv) * r_pad + r] = q4_gc_bsig(b);
        }
    }
}

// Kernel 1B: Parallel WY prep per (hv, chunk) on Metal 4 NAX: T=(I+A)^-1, M, W, U, Qd, KdT; grid (NV, NC, 1), TG 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_gdn_chunk_wy(
    device uchar* SCR [[buffer(0)]],
    constant Qwen4GdnChunkArgs& a [[buffer(1)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint C = 64u, DK = 128u, DV = 128u;
    const uint hv = tg.x, ch = tg.y;
    if (hv >= a.nv || ch >= a.nc) return;
    const uint r_pad = a.nc * C;
    const ulong row_base = ulong(hv) * r_pad + ulong(ch) * C;

    const uint hk = hv / (a.nv / a.nk);
    const ulong k_row_base = ulong(hk) * r_pad + ulong(ch) * C;
    device bfloat* Q_c = reinterpret_cast<device bfloat*>(SCR + a.off_q) + row_base * DK;
    const device bfloat* K_c = reinterpret_cast<const device bfloat*>(SCR + a.off_k) + k_row_base * DK;
    const device bfloat* V_c = reinterpret_cast<const device bfloat*>(SCR + a.off_v) + row_base * DV;
    device bfloat* W_c = reinterpret_cast<device bfloat*>(SCR + a.off_w) + row_base * DK;
    device bfloat* U_c = reinterpret_cast<device bfloat*>(SCR + a.off_u) + row_base * DV;
    device bfloat* KdT_c = reinterpret_cast<device bfloat*>(SCR + a.off_kdt) + (ulong(hv) * a.nc + ch) * DK * C;
    device bfloat* M_c = reinterpret_cast<device bfloat*>(SCR + a.off_m) + (ulong(hv) * a.nc + ch) * C * C;
    const device float* LG_c = reinterpret_cast<const device float*>(SCR + a.off_lg) + row_base;
    const device float* BT_c = reinterpret_cast<const device float*>(SCR + a.off_beta) + row_base;
    device float* Gend_buf = reinterpret_cast<device float*>(SCR + a.off_gend);

    threadgroup float Tm[C * C];       // 16 KB: holds A then T = (I + A)^{-1}
    threadgroup float Tmp[32u * 32u];  // 4 KB: scratch for 5-barrier block-16 inversion & KdT transpose
    threadgroup float Gp[C];           // 256 B: cumulative log decay G[0..63]
    threadgroup float Bt[C];           // 256 B: beta[0..63]
    threadgroup float ExpG[C];         // 256 B: exp(G[0..63])

    if (tid < C) {
        Gp[tid] = LG_c[tid];
        Bt[tid] = BT_c[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 64-element inclusive prefix sum for G[i] = sum_{m=0..i} log_g[m] (single-thread 64 adds, <0.2 us).
    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < C; ++i) {
            acc += Gp[i];
            Gp[i] = acc;
        }
        Gend_buf[ulong(hv) * a.nc + ch] = metal::exp(acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < C) ExpG[tid] = metal::exp(Gp[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Compute KK = K@K^T and QK = Q@K^T ([64, 64]) via NAX (TB=true); each SG owns 16 rows x 64 cols.
    const short2 h = q4_gdn_nax_home(ushort(lane));
    const uint r0 = sg * 16u;
    using namespace mpp::tensor_ops;
    {
        constexpr auto shape_nt = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<shape_nt, execution_simdgroup> op;
        auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto kk0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        auto kk1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        auto qk0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        auto qk1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { kk0[e] = 0.0f; kk1[e] = 0.0f; qk0[e] = 0.0f; qk1[e] = 0.0f; }

        auto load_16x16_dev = [&](decltype(left)& dst_l, const device bfloat* mat, uint mr, uint mc) {
            const device bfloat* p0 = mat + ulong(mr + uint(h.y)) * DK + mc + uint(h.x);
            const bfloat4 v0 = *(const device bfloat4*)p0;
            const bfloat4 v1 = *(const device bfloat4*)(p0 + 8u * DK);
            dst_l[0] = v0[0]; dst_l[1] = v0[1]; dst_l[2] = v0[2]; dst_l[3] = v0[3];
            dst_l[4] = v1[0]; dst_l[5] = v1[1]; dst_l[6] = v1[2]; dst_l[7] = v1[3];
        };
        auto load_32x16_dev = [&](decltype(right)& dst_r, const device bfloat* mat, uint nr, uint mc) {
            const device bfloat* p0 = mat + ulong(nr + uint(h.y)) * DK + mc + uint(h.x);
            const device bfloat* p1 = mat + ulong(nr + 16u + uint(h.y)) * DK + mc + uint(h.x);
            const bfloat4 v0 = *(const device bfloat4*)p0;
            const bfloat4 v1 = *(const device bfloat4*)(p0 + 8u * DK);
            const bfloat4 v2 = *(const device bfloat4*)p1;
            const bfloat4 v3 = *(const device bfloat4*)(p1 + 8u * DK);
            dst_r[0] = v0[0]; dst_r[1] = v0[1]; dst_r[2] = v0[2]; dst_r[3] = v0[3];
            dst_r[4] = v1[0]; dst_r[5] = v1[1]; dst_r[6] = v1[2]; dst_r[7] = v1[3];
            dst_r[8] = v2[0]; dst_r[9] = v2[1]; dst_r[10] = v2[2]; dst_r[11] = v2[3];
            dst_r[12] = v3[0]; dst_r[13] = v3[1]; dst_r[14] = v3[2]; dst_r[15] = v3[3];
        };

        for (uint k0 = 0u; k0 < DK; k0 += 16u) {
            load_32x16_dev(right, K_c, 0u, k0);
            load_16x16_dev(left, K_c, r0, k0);
            op.run(left, right, kk0);
            load_16x16_dev(left, Q_c, r0, k0);
            op.run(left, right, qk0);

            load_32x16_dev(right, K_c, 32u, k0);
            op.run(left, right, qk1);
            load_16x16_dev(left, K_c, r0, k0);
            op.run(left, right, kk1);
        }

        auto write_am = [&](const decltype(kk0)& kk, const decltype(qk0)& qk, uint c0) {
            const uint ra = r0 + uint(h.y), rb = ra + 8u;
            const uint ca = c0 + uint(h.x), cb = ca + 16u;
            const float ga = Gp[ra], gb = Gp[rb], ba = Bt[ra], bb = Bt[rb];
            bfloat4 maa, mab, mba, mbb;
            #pragma unroll
            for (short e = 0; e < 4; ++e) {
                const uint ja = ca + uint(e), jb = cb + uint(e);
                const float d_aa = (ja <= ra) ? metal::exp(ga - Gp[ja]) : 0.0f;
                const float d_ab = (jb <= ra) ? metal::exp(ga - Gp[jb]) : 0.0f;
                const float d_ba = (ja <= rb) ? metal::exp(gb - Gp[ja]) : 0.0f;
                const float d_bb = (jb <= rb) ? metal::exp(gb - Gp[jb]) : 0.0f;
                Tm[ra * C + ja] = (ja < ra) ? (ba * d_aa * kk[e]) : ((ja == ra) ? 1.0f : 0.0f);
                Tm[ra * C + jb] = (jb < ra) ? (ba * d_ab * kk[8 + e]) : ((jb == ra) ? 1.0f : 0.0f);
                Tm[rb * C + ja] = (ja < rb) ? (bb * d_ba * kk[4 + e]) : ((ja == rb) ? 1.0f : 0.0f);
                Tm[rb * C + jb] = (jb < rb) ? (bb * d_bb * kk[12 + e]) : ((jb == rb) ? 1.0f : 0.0f);
                maa[e] = bfloat((ja <= ra) ? (d_aa * qk[e]) : 0.0f);
                mab[e] = bfloat((jb <= ra) ? (d_ab * qk[8 + e]) : 0.0f);
                mba[e] = bfloat((ja <= rb) ? (d_ba * qk[4 + e]) : 0.0f);
                mbb[e] = bfloat((jb <= rb) ? (d_bb * qk[12 + e]) : 0.0f);
            }
            *(device bfloat4*)(M_c + ra * C + ca) = maa;
            *(device bfloat4*)(M_c + ra * C + cb) = mab;
            *(device bfloat4*)(M_c + rb * C + ca) = mba;
            *(device bfloat4*)(M_c + rb * C + cb) = mbb;
        };
        write_am(kk0, qk0, 0u);
        write_am(kk1, qk1, 32u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact FP32 5-barrier block-16 inversion T = (I + A)^{-1} in Tm[64][64]: invert 4 diagonal 16x16 blocks.
    {
        const uint b0 = sg * 16u;
        for (uint i = 1u; i < 16u; ++i) {
            float val = 0.0f;
            if (lane < i) {
                float acc = 0.0f;
                for (uint m = lane; m < i; ++m) acc = fma(Tm[(b0 + i) * C + (b0 + m)], Tm[(b0 + m) * C + (b0 + lane)], acc);
                val = -acc;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < i) Tm[(b0 + i) * C + (b0 + lane)] = val;
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2b. Compute sub-diagonal 16x16 blocks T_{10} = -T_{11} A_{10} T_{00} and T_{32} = -T_{33} A_{32} T_{22}.
    {
        const uint pair_id = sg >> 1;      // 0 -> (1,0), 1 -> (3,2)
        const uint r_hi = (pair_id * 2u + 1u) * 16u;
        const uint c_lo = (pair_id * 2u) * 16u;
        const uint local_tid = (sg & 1u) * 32u + lane; // 0..63 -> 4 elements each of 16x16
        threadgroup float* Bsub = Tmp + pair_id * 256u;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint idx = local_tid + k * 64u;
            const uint ri = idx >> 4, ci = idx & 15u;
            float acc = 0.0f;
            for (uint m = ci; m < 16u; ++m) acc = fma(Tm[(r_hi + ri) * C + (c_lo + m)], Tm[(c_lo + m) * C + (c_lo + ci)], acc);
            Bsub[idx] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint idx = local_tid + k * 64u;
            const uint ri = idx >> 4, ci = idx & 15u;
            float acc = 0.0f;
            for (uint m = 0u; m <= ri; ++m) acc = fma(Tm[(r_hi + ri) * C + (r_hi + m)], Bsub[m * 16u + ci], acc);
            Tm[(r_hi + ri) * C + (c_lo + ci)] = -acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2c. Compute bottom-left 32x32 block T_BL = -T_hi @ (A_BL @ T_lo) across all 128 threads (8 elems/thread).
    {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint idx = tid + k * 128u;
            const uint ri = idx >> 5, ci = idx & 31u;
            float acc = 0.0f;
            for (uint m = ci; m < 32u; ++m) acc = fma(Tm[(32u + ri) * C + m], Tm[m * C + ci], acc);
            Tmp[idx] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint idx = tid + k * 128u;
            const uint ri = idx >> 5, ci = idx & 31u;
            float acc = 0.0f;
            for (uint m = 0u; m <= ri; ++m) acc = fma(Tm[(32u + ri) * C + (32u + m)], Tmp[m * 32u + ci], acc);
            Tm[(32u + ri) * C + ci] = -acc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Compute W = T @ (beta * exp(G) * K) and U = T @ (beta * V) ([64, 128]) via NAX (TA=false, TB=false).
    {
        constexpr auto shape_nn = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<shape_nn, execution_simdgroup> op;
        auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();

        for (uint n0 = 0u; n0 < DK; n0 += 32u) {
            auto acc_w = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
            auto acc_u = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
            #pragma clang loop unroll(full)
            for (short e = 0; e < 16; ++e) { acc_w[e] = 0.0f; acc_u[e] = 0.0f; }

            // Lower-triangular T: only k0 <= r0 is non-zero!
            for (uint k0 = 0u; k0 <= r0; k0 += 16u) {
                const threadgroup float* t0 = Tm + (r0 + uint(h.y)) * C + k0 + uint(h.x);
                #pragma unroll
                for (short e = 0; e < 4; ++e) {
                    left[e] = bfloat(t0[e]);
                    left[4 + e] = bfloat(t0[8u * C + e]);
                }

                const uint kr0 = k0 + uint(h.y), kr1 = kr0 + 8u;
                const float bw0 = Bt[kr0] * ExpG[kr0], bw1 = Bt[kr1] * ExpG[kr1];
                const float bu0 = Bt[kr0], bu1 = Bt[kr1];

                // K scaled by beta * exp(G)
                {
                    const device bfloat* p0 = K_c + ulong(kr0) * DK + n0 + uint(h.x);
                    const device bfloat* p1 = K_c + ulong(kr1) * DK + n0 + uint(h.x);
                    const bfloat4 a0 = *(const device bfloat4*)p0;
                    const bfloat4 a1 = *(const device bfloat4*)p1;
                    const bfloat4 b0 = *(const device bfloat4*)(p0 + 16u);
                    const bfloat4 b1 = *(const device bfloat4*)(p1 + 16u);
                    #pragma unroll
                    for (short e = 0; e < 4; ++e) {
                        right[e] = bfloat(float(a0[e]) * bw0);
                        right[4 + e] = bfloat(float(a1[e]) * bw1);
                        right[8 + e] = bfloat(float(b0[e]) * bw0);
                        right[12 + e] = bfloat(float(b1[e]) * bw1);
                    }
                    op.run(left, right, acc_w);
                }
                // V scaled by beta
                {
                    const device bfloat* p0 = V_c + ulong(kr0) * DV + n0 + uint(h.x);
                    const device bfloat* p1 = V_c + ulong(kr1) * DV + n0 + uint(h.x);
                    const bfloat4 a0 = *(const device bfloat4*)p0;
                    const bfloat4 a1 = *(const device bfloat4*)p1;
                    const bfloat4 b0 = *(const device bfloat4*)(p0 + 16u);
                    const bfloat4 b1 = *(const device bfloat4*)(p1 + 16u);
                    #pragma unroll
                    for (short e = 0; e < 4; ++e) {
                        right[e] = bfloat(float(a0[e]) * bu0);
                        right[4 + e] = bfloat(float(a1[e]) * bu1);
                        right[8 + e] = bfloat(float(b0[e]) * bu0);
                        right[12 + e] = bfloat(float(b1[e]) * bu1);
                    }
                    op.run(left, right, acc_u);
                }
            }

            const uint ra = r0 + uint(h.y), rb = ra + 8u;
            const uint ca = n0 + uint(h.x), cb = ca + 16u;
            device bfloat* wa = W_c + ulong(ra) * DK, *wb = W_c + ulong(rb) * DK;
            device bfloat* ua = U_c + ulong(ra) * DV, *ub = U_c + ulong(rb) * DV;
            *(device bfloat4*)(wa + ca) = bfloat4(bfloat(acc_w[0]), bfloat(acc_w[1]), bfloat(acc_w[2]), bfloat(acc_w[3]));
            *(device bfloat4*)(wa + cb) = bfloat4(bfloat(acc_w[8]), bfloat(acc_w[9]), bfloat(acc_w[10]), bfloat(acc_w[11]));
            *(device bfloat4*)(wb + ca) = bfloat4(bfloat(acc_w[4]), bfloat(acc_w[5]), bfloat(acc_w[6]), bfloat(acc_w[7]));
            *(device bfloat4*)(wb + cb) = bfloat4(bfloat(acc_w[12]), bfloat(acc_w[13]), bfloat(acc_w[14]), bfloat(acc_w[15]));
            *(device bfloat4*)(ua + ca) = bfloat4(bfloat(acc_u[0]), bfloat(acc_u[1]), bfloat(acc_u[2]), bfloat(acc_u[3]));
            *(device bfloat4*)(ua + cb) = bfloat4(bfloat(acc_u[8]), bfloat(acc_u[9]), bfloat(acc_u[10]), bfloat(acc_u[11]));
            *(device bfloat4*)(ub + ca) = bfloat4(bfloat(acc_u[4]), bfloat(acc_u[5]), bfloat(acc_u[6]), bfloat(acc_u[7]));
            *(device bfloat4*)(ub + cb) = bfloat4(bfloat(acc_u[12]), bfloat(acc_u[13]), bfloat(acc_u[14]), bfloat(acc_u[15]));
        }
    }

    // 4. Scale Q -> Qd = exp(G) * Q in-place (bfloat4), and write coalesced KdT[dk, t] = exp(G_end - G[t]) * K[t, dk].
    const float g_end = Gp[C - 1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat* Ktg = reinterpret_cast<threadgroup bfloat*>(Tm); // 64 * 68 * 2 = 8,704 B inside Tm (16 KB)
    const uint q_r = tid >> 5;          // 0..3 (4 rows/step)
    const uint q_c = (tid & 31u) << 2;  // 0, 4, ..., 124 (bfloat4)
    #pragma unroll
    for (uint ti = 0u; ti < 16u; ++ti) {
        const uint t = q_r + ti * 4u;
        const float eq = ExpG[t];
        device bfloat4* qp = reinterpret_cast<device bfloat4*>(Q_c + ulong(t) * DK + q_c);
        *qp = bfloat4(float4(*qp) * eq);
    }
    #pragma unroll
    for (uint half_d = 0u; half_d < 2u; ++half_d) {
        const uint d0 = half_d * 64u;
        const uint r_ld = tid >> 4;          // 0..7 (8 rows/step)
        const uint c_ld = (tid & 15u) << 2;  // 0, 4, ..., 60 (bfloat4)
        #pragma unroll
        for (uint ti = 0u; ti < 8u; ++ti) {
            const uint t = r_ld + ti * 8u;
            const float ek = metal::exp(g_end - Gp[t]);
            const bfloat4 kv = *(const device bfloat4*)(K_c + ulong(t) * DK + d0 + c_ld);
            *(threadgroup bfloat4*)(Ktg + t * 68u + c_ld) = bfloat4(float4(kv) * ek);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Coalesced write to KdT_c[d0 + ri, 0..63]: 128 threads = 16 threads/row x 8 rows x bfloat4!
        const uint d_st = tid >> 4;
        const uint t_st = (tid & 15u) << 2;
        #pragma unroll
        for (uint di = 0u; di < 8u; ++di) {
            const uint d = d_st + di * 8u;
            bfloat4 out4;
            out4[0] = Ktg[(t_st + 0u) * 68u + d];
            out4[1] = Ktg[(t_st + 1u) * 68u + d];
            out4[2] = Ktg[(t_st + 2u) * 68u + d];
            out4[3] = Ktg[(t_st + 3u) * 68u + d];
            *(device bfloat4*)(KdT_c + ulong(d0 + d) * C + t_st) = out4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void q27_gdn_chunk_recur_marks_nax(
    const device float* SI [[buffer(0)]],
    const device uchar* SCR [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    device float* SO [[buffer(3)]],
    constant Qwen4GdnChunkArgs& a [[buffer(4)]],
    const device uint* mark_rows [[buffer(5)]],
    device float* mark_states [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint C = 64u, DK = 128u, DV = 128u, LD = 36u;
    const uint vb = tg.x, hv = tg.y;
    if (vb >= 4u || hv >= a.nv) return;
    const uint v0 = vb * 32u;
    const uint dk0 = sg * 32u;
    const uint r_pad = a.nc * C;

    const device bfloat* W_h = reinterpret_cast<const device bfloat*>(SCR + a.off_w) + ulong(hv) * r_pad * DK;
    const device bfloat* U_h = reinterpret_cast<const device bfloat*>(SCR + a.off_u) + ulong(hv) * r_pad * DV;
    const device bfloat* Qd_h = reinterpret_cast<const device bfloat*>(SCR + a.off_q) + ulong(hv) * r_pad * DK;
    const device bfloat* KdT_h = reinterpret_cast<const device bfloat*>(SCR + a.off_kdt) + ulong(hv) * a.nc * DK * C;
    const device bfloat* M_h = reinterpret_cast<const device bfloat*>(SCR + a.off_m) + ulong(hv) * a.nc * C * C;
    const device float* Gend_h = reinterpret_cast<const device float*>(SCR + a.off_gend) + ulong(hv) * a.nc;

    threadgroup bfloat Hb[DK * LD];
    threadgroup bfloat Unet[C * LD];

    const short2 h = q4_gdn_nax_home(ushort(lane));
    using namespace mpp::tensor_ops;
    constexpr auto shape_nn = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_nn, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto h0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto h1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    const device float* SIh = SI + ulong(hv) * DV * DK;
    auto load_h = [&](decltype(h0)& hh, uint dkb) {
        const uint k_a = dkb + uint(h.y), k_b = k_a + 8u;
        const uint v_a = v0 + uint(h.x), v_b = v_a + 16u;
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            hh[e] = SIh[ulong(v_a + uint(e)) * DK + k_a];
            hh[4 + e] = SIh[ulong(v_a + uint(e)) * DK + k_b];
            hh[8 + e] = SIh[ulong(v_b + uint(e)) * DK + k_a];
            hh[12 + e] = SIh[ulong(v_b + uint(e)) * DK + k_b];
        }
    };
    load_h(h0, dk0);
    load_h(h1, dk0 + 16u);

    auto load_tg_r = [&](decltype(right)& dst_r, const threadgroup bfloat* base, uint k0) {
        const threadgroup bfloat* q0 = base + (k0 + uint(h.y)) * LD + uint(h.x);
        const threadgroup bfloat* q1 = q0 + 16u;
        const bfloat4 a0 = *(const threadgroup bfloat4*)q0;
        const bfloat4 a1 = *(const threadgroup bfloat4*)(q0 + 8u * LD);
        const bfloat4 b0 = *(const threadgroup bfloat4*)q1;
        const bfloat4 b1 = *(const threadgroup bfloat4*)(q1 + 8u * LD);
        dst_r[0] = a0[0]; dst_r[1] = a0[1]; dst_r[2] = a0[2]; dst_r[3] = a0[3];
        dst_r[4] = a1[0]; dst_r[5] = a1[1]; dst_r[6] = a1[2]; dst_r[7] = a1[3];
        dst_r[8] = b0[0]; dst_r[9] = b0[1]; dst_r[10] = b0[2]; dst_r[11] = b0[3];
        dst_r[12] = b1[0]; dst_r[13] = b1[1]; dst_r[14] = b1[2]; dst_r[15] = b1[3];
    };
    auto load_dev_l = [&](decltype(left)& dst_l, const device bfloat* mat, uint ld, uint r0, uint k0) {
        const device bfloat* p0 = mat + ulong(r0 + uint(h.y)) * ld + k0 + uint(h.x);
        const bfloat4 v0b = *(const device bfloat4*)p0;
        const bfloat4 v1b = *(const device bfloat4*)(p0 + 8u * ld);
        dst_l[0] = v0b[0]; dst_l[1] = v0b[1]; dst_l[2] = v0b[2]; dst_l[3] = v0b[3];
        dst_l[4] = v1b[0]; dst_l[5] = v1b[1]; dst_l[6] = v1b[2]; dst_l[7] = v1b[3];
    };
    auto store_h_to = [&](device float* dst_h, const decltype(h0)& hh, uint dkb) {
        const uint k_a = dkb + uint(h.y), k_b = k_a + 8u;
        const uint v_a = v0 + uint(h.x), v_b = v_a + 16u;
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
            dst_h[ulong(v_a + uint(e)) * DK + k_a] = hh[e];
            dst_h[ulong(v_a + uint(e)) * DK + k_b] = hh[4 + e];
            dst_h[ulong(v_b + uint(e)) * DK + k_a] = hh[8 + e];
            dst_h[ulong(v_b + uint(e)) * DK + k_b] = hh[12 + e];
        }
    };

    const uint mr0 = mark_rows[0], mr1 = mark_rows[1], mr2 = mark_rows[2], mr3 = mark_rows[3];
    const ulong state_words = ulong(a.nv) * DV * DK;
    const uint r_sg = sg * 16u;
    for (uint ch = 0u; ch < a.nc; ++ch) {
        auto stage_h = [&](const decltype(h0)& hh, uint dkb) {
            threadgroup bfloat* qa = Hb + (dkb + uint(h.y)) * LD + uint(h.x);
            threadgroup bfloat* qb = qa + 8u * LD;
            *(threadgroup bfloat4*)qa = bfloat4(bfloat(hh[0]), bfloat(hh[1]), bfloat(hh[2]), bfloat(hh[3]));
            *(threadgroup bfloat4*)(qa + 16u) = bfloat4(bfloat(hh[8]), bfloat(hh[9]), bfloat(hh[10]), bfloat(hh[11]));
            *(threadgroup bfloat4*)qb = bfloat4(bfloat(hh[4]), bfloat(hh[5]), bfloat(hh[6]), bfloat(hh[7]));
            *(threadgroup bfloat4*)(qb + 16u) = bfloat4(bfloat(hh[12]), bfloat(hh[13]), bfloat(hh[14]), bfloat(hh[15]));
        };
        stage_h(h0, dk0);
        stage_h(h1, dk0 + 16u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const ulong c_off = ulong(ch) * C;
        const device bfloat* W_c = W_h + c_off * DK;
        const device bfloat* U_c = U_h + c_off * DV;
        const device bfloat* Qd_c = Qd_h + c_off * DK;
        const device bfloat* KdT_c = KdT_h + ulong(ch) * DK * C;
        const device bfloat* M_c = M_h + ulong(ch) * C * C;

        auto u_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        auto o_acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { u_acc[e] = 0.0f; o_acc[e] = 0.0f; }
        for (uint k0 = 0u; k0 < DK; k0 += 16u) {
            load_tg_r(right, Hb, k0);
            load_dev_l(left, W_c, DK, r_sg, k0);
            op.run(left, right, u_acc);
            load_dev_l(left, Qd_c, DK, r_sg, k0);
            op.run(left, right, o_acc);
        }
        {
            const uint ra = r_sg + uint(h.y), rb = ra + 8u;
            const uint ca = uint(h.x), cb = ca + 16u;
            const device bfloat* ua = U_c + ulong(ra) * DV + v0;
            const device bfloat* ub = U_c + ulong(rb) * DV + v0;
            threadgroup bfloat* da = Unet + ra * LD;
            threadgroup bfloat* db = Unet + rb * LD;
            const float4 u_aa = float4(*(const device bfloat4*)(ua + ca));
            const float4 u_ab = float4(*(const device bfloat4*)(ua + cb));
            const float4 u_ba = float4(*(const device bfloat4*)(ub + ca));
            const float4 u_bb = float4(*(const device bfloat4*)(ub + cb));
            *(threadgroup bfloat4*)(da + ca) = bfloat4(u_aa - float4(u_acc[0], u_acc[1], u_acc[2], u_acc[3]));
            *(threadgroup bfloat4*)(da + cb) = bfloat4(u_ab - float4(u_acc[8], u_acc[9], u_acc[10], u_acc[11]));
            *(threadgroup bfloat4*)(db + ca) = bfloat4(u_ba - float4(u_acc[4], u_acc[5], u_acc[6], u_acc[7]));
            *(threadgroup bfloat4*)(db + cb) = bfloat4(u_bb - float4(u_acc[12], u_acc[13], u_acc[14], u_acc[15]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t0 = 0u; t0 <= r_sg; t0 += 16u) {
            load_dev_l(left, M_c, C, r_sg, t0);
            load_tg_r(right, Unet, t0);
            op.run(left, right, o_acc);
        }
        {
            const uint ra = uint(c_off) + r_sg + uint(h.y), rb = ra + 8u;
            const uint ca = v0 + uint(h.x), cb = ca + 16u;
            if (ra < a.rows) {
                device bfloat* oa = OUT + (ulong(ra) * a.nv + hv) * DV;
                *(device bfloat4*)(oa + ca) = bfloat4(bfloat(o_acc[0]), bfloat(o_acc[1]), bfloat(o_acc[2]), bfloat(o_acc[3]));
                *(device bfloat4*)(oa + cb) = bfloat4(bfloat(o_acc[8]), bfloat(o_acc[9]), bfloat(o_acc[10]), bfloat(o_acc[11]));
            }
            if (rb < a.rows) {
                device bfloat* ob = OUT + (ulong(rb) * a.nv + hv) * DV;
                *(device bfloat4*)(ob + ca) = bfloat4(bfloat(o_acc[4]), bfloat(o_acc[5]), bfloat(o_acc[6]), bfloat(o_acc[7]));
                *(device bfloat4*)(ob + cb) = bfloat4(bfloat(o_acc[12]), bfloat(o_acc[13]), bfloat(o_acc[14]), bfloat(o_acc[15]));
            }
        }

        const float g_end = Gend_h[ch];
        #pragma clang loop unroll(full)
        for (short e = 0; e < 16; ++e) { h0[e] *= g_end; h1[e] *= g_end; }
        for (uint t0 = 0u; t0 < C; t0 += 16u) {
            load_tg_r(right, Unet, t0);
            load_dev_l(left, KdT_c, C, dk0, t0);
            op.run(left, right, h0);
            load_dev_l(left, KdT_c, C, dk0 + 16u, t0);
            op.run(left, right, h1);
        }

        const uint end_row = (ch + 1u) * C;
        if (mr0 == end_row) { device float* d0 = mark_states + 0u * state_words + ulong(hv) * DV * DK; store_h_to(d0, h0, dk0); store_h_to(d0, h1, dk0 + 16u); }
        if (mr1 == end_row) { device float* d1 = mark_states + 1u * state_words + ulong(hv) * DV * DK; store_h_to(d1, h0, dk0); store_h_to(d1, h1, dk0 + 16u); }
        if (mr2 == end_row) { device float* d2 = mark_states + 2u * state_words + ulong(hv) * DV * DK; store_h_to(d2, h0, dk0); store_h_to(d2, h1, dk0 + 16u); }
        if (mr3 == end_row) { device float* d3 = mark_states + 3u * state_words + ulong(hv) * DV * DK; store_h_to(d3, h0, dk0); store_h_to(d3, h1, dk0 + 16u); }
    }

    device float* SOh = SO + ulong(hv) * DV * DK;
    store_h_to(SOh, h0, dk0);
    store_h_to(SOh, h1, dk0 + 16u);
}


// Kernel 1A-q27: Pack pre-normalized qwen27 (query, key, value, decay, mixing) into chunk-WY scratch layout.
// Grid: (NV, (NC * 64) / 8, 1), TG: 128 threads (1 thread per D=128 channel).
[[kernel, max_total_threads_per_threadgroup(128)]] void q27_gdn_chunk_pack(
    const device bfloat* query [[buffer(0)]],
    const device bfloat* key [[buffer(1)]],
    const device bfloat* value [[buffer(2)]],
    const device float* decay [[buffer(3)]],
    const device bfloat* mixing [[buffer(4)]],
    device uchar* SCR [[buffer(5)]],
    constant Qwen4GdnChunkArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, RB = 8u;
    const uint hv = tg.x;
    const uint r_base = tg.y * RB;
    const uint r_pad = a.nc * 64u;
    if (hv >= a.nv || r_base >= r_pad) return;

    const uint NK = a.nk, NV = a.nv;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const bool owns_k = (hv % ratio) == 0u;

    device bfloat* Q_buf = reinterpret_cast<device bfloat*>(SCR + a.off_q);
    device bfloat* K_buf = reinterpret_cast<device bfloat*>(SCR + a.off_k);
    device bfloat* V_buf = reinterpret_cast<device bfloat*>(SCR + a.off_v);
    device float* LG_buf = reinterpret_cast<device float*>(SCR + a.off_lg);
    device float* BT_buf = reinterpret_cast<device float*>(SCR + a.off_beta);

    for (uint ri = 0u; ri < RB; ++ri) {
        const uint r = r_base + ri;
        const ulong dst_v = (ulong(hv) * r_pad + r) * DV + tid;
        if (r < a.rows) {
            V_buf[dst_v] = value[(ulong(r) * NV + hv) * DV + tid];
            Q_buf[dst_v] = query[(ulong(r) * NK + hk) * DK + tid];
            if (owns_k) K_buf[(ulong(hk) * r_pad + r) * DK + tid] = key[(ulong(r) * NK + hk) * DK + tid];
            if (tid == 0u) {
                const ulong at = ulong(r) * NV + hv;
                LG_buf[ulong(hv) * r_pad + r] = metal::log(metal::max(decay[at], 1e-30f));
                BT_buf[ulong(hv) * r_pad + r] = float(mixing[at]);
            }
        } else {
            V_buf[dst_v] = bfloat(0.0f);
            Q_buf[dst_v] = bfloat(0.0f);
            if (owns_k) K_buf[(ulong(hk) * r_pad + r) * DK + tid] = bfloat(0.0f);
            if (tid == 0u) {
                LG_buf[ulong(hv) * r_pad + r] = 0.0f;
                BT_buf[ulong(hv) * r_pad + r] = 0.0f;
            }
        }
    }
}
#endif
