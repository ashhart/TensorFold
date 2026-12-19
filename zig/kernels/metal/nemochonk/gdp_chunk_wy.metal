// NemoChonk Metal 4 chunkwise WY 3-Householder GDP prep and intra-chunk WY kernels.
#include "gdp_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
constant constexpr uint C_TOK = 21u;
constant constexpr uint C_STEP = 64u;
constant constexpr uint C_QT = 32u;

inline short2 nc_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Kernel 3A: Parallel sliding Conv1d + SiLU + L2-norm + decay/beta across all (24 heads, nc chunks). Read-only on
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_gdp_chunk_qkv(
    device const bfloat* qkvg [[buffer(0)]],
    device uchar* SCR [[buffer(1)]],
    constant GdpState& base [[buffer(2)]],
    constant GdpWeights& w [[buffer(3)]],
    constant GdpChunkArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint h = tg.x, ch = tg.y;
  if (h >= H_NUM || ch >= a.nc) return;
  const uint r_base = ch * C_TOK;
  const uint q_pad = a.nc * C_QT;
  const uint k_pad = a.nc * C_STEP;

  device bfloat* Q_c = reinterpret_cast<device bfloat*>(SCR + a.off_q) + (ulong(h) * q_pad + ulong(ch) * C_QT) * DK;
  device bfloat* K_c = reinterpret_cast<device bfloat*>(SCR + a.off_k) + (ulong(h) * k_pad + ulong(ch) * C_STEP) * DK;
  device bfloat* V_c = reinterpret_cast<device bfloat*>(SCR + a.off_v) + (ulong(h) * k_pad + ulong(ch) * C_STEP) * DV;
  device float* LG_c = reinterpret_cast<device float*>(SCR + a.off_lg) + ulong(h) * k_pad + ulong(ch) * C_STEP;
  device float* BT_c = reinterpret_cast<device float*>(SCR + a.off_bt) + ulong(h) * k_pad + ulong(ch) * C_STEP;
  device const bfloat* conv_head = base.conv + (ulong(a.slot) * H_NUM + h) * (3 * HEAD_CH);

  const uint cq = Q_OFF + h * DK + tid;
  const float4 cw_q = nc_load_bf16x4(w.conv_q + (h * DK + tid) * TAPS);
  uint ck[3], cv[3];
  float4 cw_k[3], cw_v[3];
  #pragma clang loop unroll(full)
  for (uint m = 0; m < NH; ++m) {
    ck[m] = K_OFF + (h * NH + m) * DK + tid;
    cw_k[m] = nc_load_bf16x4(w.conv_k + ((h * NH + m) * DK + tid) * TAPS);
    if (tid < DV) {
      cv[m] = V_OFF + (h * NH + m) * DV + tid;
      cw_v[m] = nc_load_bf16x4(w.conv_v + ((h * NH + m) * DV + tid) * TAPS);
    }
  }

  auto load_hist = [&](uint c_qkv, uint c_lc, uint row_m3) -> float {
    return float((row_m3 < 3u) ? conv_head[row_m3 * HEAD_CH + c_lc] : qkvg[ulong(row_m3 - 3u) * QKVG_STRIDE + c_qkv]);
  };

  float q0 = load_hist(cq, tid, r_base + 0u);
  float q1 = load_hist(cq, tid, r_base + 1u);
  float q2 = load_hist(cq, tid, r_base + 2u);
  float k0[3], k1[3], k2[3], v0[3], v1[3], v2[3];
  #pragma clang loop unroll(full)
  for (uint m = 0; m < NH; ++m) {
    const uint klc = DK + m * DK + tid;
    k0[m] = load_hist(ck[m], klc, r_base + 0u);
    k1[m] = load_hist(ck[m], klc, r_base + 1u);
    k2[m] = load_hist(ck[m], klc, r_base + 2u);
    if (tid < DV) {
      const uint vlc = DK + NH * DK + m * DV + tid;
      v0[m] = load_hist(cv[m], vlc, r_base + 0u);
      v1[m] = load_hist(cv[m], vlc, r_base + 1u);
      v2[m] = load_hist(cv[m], vlc, r_base + 2u);
    }
  }

  const float neg_A = -precise::exp(float(w.A_log[h]));
  const float dt_b = float(w.dt_bias[h]);
  threadgroup float ss_sg[2][4][4]; // ping-ponged 4-way reductions (1 barrier per token instead of 2!)

  for (uint tc = 0; tc < C_TOK; ++tc) {
    const uint r = r_base + tc;
    const uint p0 = tc * 3u;
    if (r >= a.rows) {
      Q_c[tc * DK + tid] = bfloat(0.0f);
      #pragma clang loop unroll(full)
      for (uint m = 0; m < NH; ++m) {
        K_c[(p0 + m) * DK + tid] = bfloat(0.0f);
        if (tid < DV) V_c[(p0 + m) * DV + tid] = bfloat(0.0f);
      }
      if (tid == 0u) {
        LG_c[p0 + 0u] = 0.0f; LG_c[p0 + 1u] = 0.0f; LG_c[p0 + 2u] = 0.0f;
        BT_c[p0 + 0u] = 0.0f; BT_c[p0 + 1u] = 0.0f; BT_c[p0 + 2u] = 0.0f;
      }
      continue;
    }

    device const bfloat* qkvg_row = qkvg + ulong(r) * QKVG_STRIDE;
    const float q3 = float(qkvg_row[cq]);
    const float q_act = float(bfloat(nc_silu(fma(cw_q.w, q3, fma(cw_q.z, q2, fma(cw_q.y, q1, cw_q.x * q0))))));
    q0 = q1; q1 = q2; q2 = q3;

    float k_act[3];
    #pragma clang loop unroll(full)
    for (uint m = 0; m < NH; ++m) {
      const float k3 = float(qkvg_row[ck[m]]);
      k_act[m] = float(bfloat(nc_silu(fma(cw_k[m].w, k3, fma(cw_k[m].z, k2[m], fma(cw_k[m].y, k1[m], cw_k[m].x * k0[m]))))));
      k0[m] = k1[m]; k1[m] = k2[m]; k2[m] = k3;
      if (tid < DV) {
        const float v3 = float(qkvg_row[cv[m]]);
        const float v_act = nc_silu(fma(cw_v[m].w, v3, fma(cw_v[m].z, v2[m], fma(cw_v[m].y, v1[m], cw_v[m].x * v0[m]))));
        V_c[(p0 + m) * DV + tid] = bfloat(v_act);
        v0[m] = v1[m]; v1[m] = v2[m]; v2[m] = v3;
      }
    }

    // Batch all 4 L2 norm reductions (q, k0, k1, k2) behind ONE barrier per token!
    const float sq = simd_sum(q_act * q_act);
    const float sk0 = simd_sum(k_act[0] * k_act[0]);
    const float sk1 = simd_sum(k_act[1] * k_act[1]);
    const float sk2 = simd_sum(k_act[2] * k_act[2]);
    const uint pp = tc & 1u;
    if (lane == 0u) {
      ss_sg[pp][0][sg] = sq; ss_sg[pp][1][sg] = sk0; ss_sg[pp][2][sg] = sk1; ss_sg[pp][3][sg] = sk2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float iq = rsqrt(ss_sg[pp][0][0] + ss_sg[pp][0][1] + ss_sg[pp][0][2] + ss_sg[pp][0][3] + 1e-6f) * Q_SCALE;
    const float ik0 = rsqrt(ss_sg[pp][1][0] + ss_sg[pp][1][1] + ss_sg[pp][1][2] + ss_sg[pp][1][3] + 1e-6f);
    const float ik1 = rsqrt(ss_sg[pp][2][0] + ss_sg[pp][2][1] + ss_sg[pp][2][2] + ss_sg[pp][2][3] + 1e-6f);
    const float ik2 = rsqrt(ss_sg[pp][3][0] + ss_sg[pp][3][1] + ss_sg[pp][3][2] + ss_sg[pp][3][3] + 1e-6f);

    Q_c[tc * DK + tid] = bfloat(q_act * iq);
    K_c[(p0 + 0u) * DK + tid] = bfloat(k_act[0] * ik0);
    K_c[(p0 + 1u) * DK + tid] = bfloat(k_act[1] * ik1);
    K_c[(p0 + 2u) * DK + tid] = bfloat(k_act[2] * ik2);

    if (tid == 0u) {
      LG_c[p0 + 0u] = nc_gdp_log_decay(neg_A, float(qkvg_row[D_OFF + h]), dt_b, a.decay_lower_bound);
      LG_c[p0 + 1u] = 0.0f;
      LG_c[p0 + 2u] = 0.0f;
      BT_c[p0 + 0u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 0]));
      BT_c[p0 + 1u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 1]));
      BT_c[p0 + 2u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 2]));
    }
  }

  // Zero-pad Q rows 21..31 and delta step 63.
  for (uint tc = C_TOK; tc < C_QT; ++tc) Q_c[tc * DK + tid] = bfloat(0.0f);
  K_c[63u * DK + tid] = bfloat(0.0f);
  if (tid < DV) V_c[63u * DV + tid] = bfloat(0.0f);
  if (tid == 0u) { LG_c[63u] = 0.0f; BT_c[63u] = 0.0f; }
}

// Kernel 3B: Full-TG Metal 4.1 NAX WY prep (KK/QK, FP32 block-16 T, TGSM KdT + W/U).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_gdp_chunk_wy(
    device uchar* SCR [[buffer(0)]],
    constant GdpChunkArgs& a [[buffer(1)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint C = C_STEP;
  const uint h = tg.x, ch = tg.y;
  if (h >= H_NUM || ch >= a.nc) return;
  const uint q_pad = a.nc * C_QT;
  const uint k_pad = a.nc * C;
  const ulong k_base = ulong(h) * k_pad + ulong(ch) * C;
  const ulong q_base = ulong(h) * q_pad + ulong(ch) * C_QT;

  device bfloat* Q_c = reinterpret_cast<device bfloat*>(SCR + a.off_q) + q_base * DK;
  device const bfloat* K_c = reinterpret_cast<device const bfloat*>(SCR + a.off_k) + k_base * DK;
  device const bfloat* V_c = reinterpret_cast<device const bfloat*>(SCR + a.off_v) + k_base * DV;
  device bfloat* W_c = reinterpret_cast<device bfloat*>(SCR + a.off_w) + k_base * DK;
  device bfloat* U_c = reinterpret_cast<device bfloat*>(SCR + a.off_u) + k_base * DV;
  device bfloat* KdT_c = reinterpret_cast<device bfloat*>(SCR + a.off_kdt) + (ulong(h) * a.nc + ch) * DK * C;
  device bfloat* M_c = reinterpret_cast<device bfloat*>(SCR + a.off_m) + (ulong(h) * a.nc + ch) * C_QT * C;
  device const float* LG_c = reinterpret_cast<device const float*>(SCR + a.off_lg) + k_base;
  device const float* BT_c = reinterpret_cast<device const float*>(SCR + a.off_bt) + k_base;
  device float* Gend_buf = reinterpret_cast<device float*>(SCR + a.off_gend);

  // 20 KB TGSM arena: Tm[64*64]+Tmp[32*32] f32, then T_bf[64*64]+KV_sm/Ktg bf16.
  threadgroup float Arena[C * C + 32u * 32u];
  threadgroup float* Tm = Arena;
  threadgroup float* Tmp = Arena + C * C;
  threadgroup float Gp[C];
  threadgroup float Bt[C];
  threadgroup float ExpG[C];

  if (tid < C) { Gp[tid] = LG_c[tid]; Bt[tid] = BT_c[tid]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < C; ++i) { acc += Gp[i]; Gp[i] = acc; }
    Gend_buf[ulong(h) * a.nc + ch] = metal::exp(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < C) ExpG[tid] = metal::exp(Gp[tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(
      const_cast<device bfloat*>(K_c), dextents<int32_t, 2>(DK, C));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(Q_c, dextents<int32_t, 2>(DK, C_QT));

  // 1. Full-TG 1-call NAX: KK = K@K^T [64, 64] -> masked Tm, and QK = Q@K^T [32, 64] -> masked M_c.
  {
    constexpr auto d_kk = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_kk, execution_simdgroups<4>> op_kk;
    auto ks = tk.slice(0, 0);
    auto kk = op_kk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ks)>, metal::remove_addrspace_t<decltype(ks)>, float>();
    op_kk.run(tk, tk, kk);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < kk.get_capacity(); ++i) if (kk.is_valid_element(i)) {
      auto idx = kk.get_multidimensional_index(i);
      const uint r = uint(idx[1]), j = uint(idx[0]);
      Tm[r * C + j] = (j < r) ? (Bt[r] * metal::exp(Gp[r] - Gp[j]) * kk[i]) : ((j == r) ? 1.0f : 0.0f);
    }

    constexpr auto d_qk = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_qk, execution_simdgroups<4>> op_qk;
    auto qs = tq.slice(0, 0);
    auto qk = op_qk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qs)>, metal::remove_addrspace_t<decltype(ks)>, float>();
    op_qk.run(tq, tk, qk);
    auto qk_bf = op_qk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qs)>, metal::remove_addrspace_t<decltype(ks)>, bfloat>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < qk.get_capacity(); ++i) {
      if (qk.is_valid_element(i)) {
        auto idx = qk.get_multidimensional_index(i);
        const uint r = uint(idx[1]), j = uint(idx[0]);
        const uint p_lim = 3u * r + 2u;
        qk_bf[i] = (r < C_TOK && j <= p_lim) ? bfloat(metal::exp(Gp[p_lim] - Gp[j]) * qk[i]) : bfloat(0.0f);
      } else {
        qk_bf[i] = bfloat(0.0f);
      }
    }
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tm_out(M_c, dextents<int32_t, 2>(C, C_QT));
    qk_bf.store(tm_out);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Exact FP32 block-16 inversion T = (I + A)^-1 in Tm[64][64].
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
    // Exact FP32 Metal 4.1 NAX 16x16x16 off-diagonal pairs (pair 0: T10=-T11@A10@T00, pair 1: T32=-T33@A32@T22)!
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
    // Exact FP32 Metal 4.1 NAX 32x32x32 block inversion step (T21 = -T22 @ (A21 @ T11))!
    constexpr auto d32 = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d32, execution_simdgroups<4>> op32;
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_a21(Tm + 32u * C, dextents<int32_t, 2>(C, 32));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_t11(Tm, dextents<int32_t, 2>(C, 32));
    tensor<threadgroup float, extents<int32_t, 32, 32>, tensor_inline> t_tmp(Tmp, extents<int32_t, 32, 32>());
    op32.run(t_a21, t_t11, t_tmp);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> t_t22(Tm + 32u * C + 32u, dextents<int32_t, 2>(C, 32));
    auto ls = t_t22.slice(0, 0);
    auto rs = t_tmp.slice(0, 0);
    auto neg_t21 = op32.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ls)>, metal::remove_addrspace_t<decltype(rs)>, float>();
    op32.run(t_t22, t_tmp, neg_t21);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < neg_t21.get_capacity(); ++i) neg_t21[i] = -neg_t21[i];
    neg_t21.store(t_a21);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Convert FP32 Tm[64,64] -> BF16 T_bf[64,64] in Arena[0..8KB]; Arena[8KB..20KB] = 12 KB scratch for KV_sm/Ktg!
  threadgroup bfloat* T_bf = reinterpret_cast<threadgroup bfloat*>(Arena);
  threadgroup bfloat* KV_sm = T_bf + 4096u; // 64*68 = 4352 bf16 (8.7 KB <= 12 KB remaining!)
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

  // Scale Q_c[0..20] in-place by ExpG[3*tc+2] while loading scaled V_c -> KV_sm for U_c = T_bf @ V_scaled!
  {
    const uint q_r = tid >> 5;
    const uint q_c = (tid & 31u) << 2;
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint tc = q_r + ti * 4u;
      if (tc < C_TOK) {
        const float eq = ExpG[3u * tc + 2u];
        device bfloat4* qp = reinterpret_cast<device bfloat4*>(Q_c + ulong(tc) * DK + q_c);
        *qp = bfloat4(float4(*qp) * eq);
      }
    }
    const uint v_r = tid >> 4;
    const uint v_c = (tid & 15u) << 2;
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint p = v_r + ti * 8u;
      const bfloat4 vv = *(device const bfloat4*)(V_c + ulong(p) * DV + v_c);
      *(threadgroup bfloat4*)(KV_sm + p * 64u + v_c) = bfloat4(float4(vv) * Bt[p]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_64 = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_64, execution_simdgroups<4>> op_64;
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tt(T_bf, extents<int32_t, 64, 64>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tkv_sm(KV_sm, extents<int32_t, 64, 64>());
  {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tu_out(U_c, dextents<int32_t, 2>(DV, C));
    op_64.run(tt, tkv_sm, tu_out);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4. Two 64-col halves of K_c: read once -> keep K_scaled in regs, transpose KdT_c, then W_c via NAX.
  const float g_end = Gp[C - 1u];
  const uint r_ld = tid >> 4;
  const uint c_ld = (tid & 15u) << 2;
  #pragma unroll
  for (uint half_d = 0u; half_d < 2u; ++half_d) {
    const uint d0 = half_d * 64u;
    bfloat4 ks_reg[8];
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint p = r_ld + ti * 8u;
      const float ek = metal::exp(g_end - Gp[p]);
      const float bw = Bt[p] * ExpG[p];
      const float4 kv = float4(*(device const bfloat4*)(K_c + ulong(p) * DK + d0 + c_ld));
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
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw_out(
        W_c + d0, dextents<int32_t, 2>(DK, C));
    op_64.run(tt, tkv_sm, tw_out);
    if (half_d == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

#endif
