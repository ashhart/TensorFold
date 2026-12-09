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

// Kernel 1B: Metal 4.1 NAX 64x64x128 + FP32 NAX 16x16x16/32x32x32 WY inversion + 64x64x64 W/U; grid (NV, NC), TG 128.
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

    // 20 KB TGSM arena: Tm[64*64]+Tmp[32*32] f32, then T_bf[64*64]+KV_sm[64*68] bf16.
    threadgroup float Arena[C * C + 32u * 32u];
    threadgroup float* Tm = Arena;
    threadgroup float* Tmp = Arena + C * C;
    threadgroup float Gp[C];
    threadgroup float Bt[C];
    threadgroup float ExpG[C];

    if (tid < C) {
        Gp[tid] = LG_c[tid];
        Bt[tid] = BT_c[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

    using namespace mpp::tensor_ops;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(
        const_cast<device bfloat*>(K_c), dextents<int32_t, 2>(DK, C));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(
        Q_c, dextents<int32_t, 2>(DK, C));

    // 1. Full-TG 1-call NAX 64x64x128: KK = K@K^T -> masked Tm, QK = Q@K^T -> masked M_c.
    {
        constexpr auto d_64x64 = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<d_64x64, execution_simdgroups<4>> op;
        auto ks = tk.slice(0, 0);
        auto kk = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ks)>, metal::remove_addrspace_t<decltype(ks)>, float>();
        op.run(tk, tk, kk);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < kk.get_capacity(); ++i) if (kk.is_valid_element(i)) {
            auto idx = kk.get_multidimensional_index(i);
            const uint r = uint(idx[1]), j = uint(idx[0]);
            Tm[r * C + j] = (j < r) ? (Bt[r] * metal::exp(Gp[r] - Gp[j]) * kk[i]) : ((j == r) ? 1.0f : 0.0f);
        }

        auto qs = tq.slice(0, 0);
        auto qk = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qs)>, metal::remove_addrspace_t<decltype(ks)>, float>();
        op.run(tq, tk, qk);
        auto qk_bf = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qs)>, metal::remove_addrspace_t<decltype(ks)>, bfloat>();
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < qk.get_capacity(); ++i) {
            if (qk.is_valid_element(i)) {
                auto idx = qk.get_multidimensional_index(i);
                const uint r = uint(idx[1]), j = uint(idx[0]);
                qk_bf[i] = (j <= r) ? bfloat(metal::exp(Gp[r] - Gp[j]) * qk[i]) : bfloat(0.0f);
            } else {
                qk_bf[i] = bfloat(0.0f);
            }
        }
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tm_out(M_c, dextents<int32_t, 2>(C, C));
        qk_bf.store(tm_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact FP32 block-16 inversion T = (I + A)^-1 in Tm[64][64] using Metal 4.1 FP32 NAX off-diagonal blocks.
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
    {
        constexpr auto d16 = matmul2d_descriptor(16, 16, 16, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<d16, execution_simdgroup> op16;
        if (sg == 0u || sg == 2u) {
            const uint pair_id = sg >> 1;
            const uint r_hi = (pair_id * 2u + 1u) * 16u;
            const uint c_lo = (pair_id * 2u) * 16u;
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_a(Tm + r_hi * C + c_lo, dextents<int32_t, 2>(C, 16));
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_lo(Tm + c_lo * C + c_lo, dextents<int32_t, 2>(C, 16));
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_hi(Tm + r_hi * C + r_hi, dextents<int32_t, 2>(C, 16));
            tensor<threadgroup float, extents<int32_t, 16, 16>, tensor_inline> t_b(Tmp + pair_id * 256u, extents<int32_t, 16, 16>());
            op16.run(t_a, t_lo, t_b);
            auto ls = t_hi.slice(0, 0), rs = t_b.slice(0, 0);
            auto neg_t = op16.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ls)>, metal::remove_addrspace_t<decltype(rs)>, float>();
            op16.run(t_hi, t_b, neg_t);
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < neg_t.get_capacity(); ++i) neg_t[i] = -neg_t[i];
            neg_t.store(t_a);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        constexpr auto d32 = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<d32, execution_simdgroups<4>> op32;
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_a21(Tm + 32u * C, dextents<int32_t, 2>(C, 32));
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_t11(Tm, dextents<int32_t, 2>(C, 32));
        tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> t_tmp(Tmp, extents<int32_t, 32, 32>());
        op32.run(t_a21, t_t11, t_tmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_t22(Tm + 32u * C + 32u, dextents<int32_t, 2>(C, 32));
        auto ls = t_t22.slice(0, 0), rs = t_tmp.slice(0, 0);
        auto neg_t21 = op32.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ls)>, metal::remove_addrspace_t<decltype(rs)>, float>();
        op32.run(t_t22, t_tmp, neg_t21);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < neg_t21.get_capacity(); ++i) neg_t21[i] = -neg_t21[i];
        neg_t21.store(t_a21);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Convert FP32 Tm[64,64] -> BF16 T_bf[64,64] in Arena[0..8KB], reusing Arena[8KB..20KB] for KV_sm.
    threadgroup bfloat* T_bf = reinterpret_cast<threadgroup bfloat*>(Arena);
    threadgroup bfloat* KV_sm = T_bf + 4096u;
    {
        const uint rw = tid >> 1;
        const uint c32 = (tid & 1u) << 5;
        bfloat4 tb[8];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            threadgroup const float* src = Tm + rw * C + c32 + j * 4u;
            tb[j] = bfloat4(bfloat(src[0]), bfloat(src[1]), bfloat(src[2]), bfloat(src[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(T_bf + rw * C + c32);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) dst[j] = tb[j];
    }

    // Scale Q_c[0..63] in-place by ExpG[t] before computing U_c and W_c.
    {
        const uint q_r = tid >> 5;
        const uint q_c = (tid & 31u) << 2;
        #pragma unroll
        for (uint ti = 0u; ti < 16u; ++ti) {
            const uint t = q_r + ti * 4u;
            device bfloat4* qp = reinterpret_cast<device bfloat4*>(Q_c + ulong(t) * DK + q_c);
            *qp = bfloat4(float4(*qp) * ExpG[t]);
        }
    }

    constexpr auto d_64 = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_64, execution_simdgroups<4>> op_64;
    tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tt(T_bf, extents<int32_t, 64, 64>());
    tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tkv_sm(KV_sm, extents<int32_t, 64, 64>());

    const uint r_ld = tid >> 4;
    const uint c_ld = (tid & 15u) << 2;

    // 4. U_c = T_bf @ (Bt * V_c) in two 64-col halves via 64x64x64 NAX.
    #pragma unroll
    for (uint half_d = 0u; half_d < 2u; ++half_d) {
        const uint d0 = half_d * 64u;
        #pragma unroll
        for (uint ti = 0u; ti < 8u; ++ti) {
            const uint p = r_ld + ti * 8u;
            const bfloat4 vv = *(const device bfloat4*)(V_c + ulong(p) * DV + d0 + c_ld);
            *(threadgroup bfloat4*)(KV_sm + p * 64u + c_ld) = bfloat4(float4(vv) * Bt[p]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tu_out(U_c + d0, dextents<int32_t, 2>(DV, C));
        op_64.run(tt, tkv_sm, tu_out);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Two 64-col halves of K_c: read once -> transpose KdT_c, then W_c = T_bf @ (Bt * ExpG * K_c) via NAX.
    const float g_end = Gp[C - 1u];
    #pragma unroll
    for (uint half_d = 0u; half_d < 2u; ++half_d) {
        const uint d0 = half_d * 64u;
        bfloat4 ks_reg[8];
        #pragma unroll
        for (uint ti = 0u; ti < 8u; ++ti) {
            const uint p = r_ld + ti * 8u;
            const float ek = metal::exp(g_end - Gp[p]);
            const float bw = Bt[p] * ExpG[p];
            const float4 kv = float4(*(const device bfloat4*)(K_c + ulong(p) * DK + d0 + c_ld));
            *(threadgroup bfloat4*)(KV_sm + p * 68u + c_ld) = bfloat4(kv * ek);
            ks_reg[ti] = bfloat4(kv * bw);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint di = 0u; di < 8u; ++di) {
            const uint d = r_ld + di * 8u;
            bfloat4 out4;
            out4[0] = KV_sm[(c_ld + 0u) * 68u + d];
            out4[1] = KV_sm[(c_ld + 1u) * 68u + d];
            out4[2] = KV_sm[(c_ld + 2u) * 68u + d];
            out4[3] = KV_sm[(c_ld + 3u) * 68u + d];
            *(device bfloat4*)(KdT_c + ulong(d0 + d) * C + c_ld) = out4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ti = 0u; ti < 8u; ++ti) {
            const uint p = r_ld + ti * 8u;
            *(threadgroup bfloat4*)(KV_sm + p * 64u + c_ld) = ks_reg[ti];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw_out(W_c + d0, dextents<int32_t, 2>(DK, C));
        op_64.run(tt, tkv_sm, tw_out);
        if (half_d == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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
