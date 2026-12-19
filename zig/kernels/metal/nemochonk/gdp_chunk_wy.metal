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
  threadgroup float ss_sg[4][4]; // 4 parallel reductions (q, k0, k1, k2) in ONE single barrier per token!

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
    if (lane == 0u) {
      ss_sg[0][sg] = sq; ss_sg[1][sg] = sk0; ss_sg[2][sg] = sk1; ss_sg[3][sg] = sk2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float iq = rsqrt(ss_sg[0][0] + ss_sg[0][1] + ss_sg[0][2] + ss_sg[0][3] + 1e-6f) * Q_SCALE;
    const float ik0 = rsqrt(ss_sg[1][0] + ss_sg[1][1] + ss_sg[1][2] + ss_sg[1][3] + 1e-6f);
    const float ik1 = rsqrt(ss_sg[2][0] + ss_sg[2][1] + ss_sg[2][2] + ss_sg[2][3] + 1e-6f);
    const float ik2 = rsqrt(ss_sg[3][0] + ss_sg[3][1] + ss_sg[3][2] + ss_sg[3][3] + 1e-6f);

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
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Zero-pad Q rows 21..31 and delta step 63.
  for (uint tc = C_TOK; tc < C_QT; ++tc) Q_c[tc * DK + tid] = bfloat(0.0f);
  K_c[63u * DK + tid] = bfloat(0.0f);
  if (tid < DV) V_c[63u * DV + tid] = bfloat(0.0f);
  if (tid == 0u) { LG_c[63u] = 0.0f; BT_c[63u] = 0.0f; }
}

// Kernel 3B: Parallel WY prep per (head, chunk) on Metal 4 NAX: T=(I+A)^-1, M[32,64], W[64,128], U[64,64]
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

  threadgroup float Tm[C * C];      // 16 KB: A then T = (I + A)^-1
  threadgroup float Tmp[32u * 32u]; // 4 KB: block inversion scratch
  threadgroup float Gp[C];          // cumulative log decay G[0..63]
  threadgroup float Bt[C];          // beta[0..63]
  threadgroup float ExpG[C];        // exp(G[0..63])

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

  // 1. KK = K@K^T [64, 64] (all 4 SGs x 2 cols) and QK = Q@K^T [32, 64] (1 tile per SG!).
  const short2 hm = nc_nax_home(ushort(lane));
  const uint r0 = sg * 16u;
  const uint rq = (sg & 1u) * 16u;
  const uint cq = (sg >> 1) * 32u;
  using namespace mpp::tensor_ops;
  {
    constexpr auto shape_nt = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape_nt, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto kk0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto kk1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto qk = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { kk0[e] = 0.0f; kk1[e] = 0.0f; qk[e] = 0.0f; }

    auto load_16x16 = [&](thread metal::remove_addrspace_t<decltype(left)>& dst_l, device const bfloat* mat, uint mr, uint mc) {
      device const bfloat* p0 = mat + ulong(mr + uint(hm.y)) * DK + mc + uint(hm.x);
      const bfloat4 v0 = *(device const bfloat4*)p0;
      const bfloat4 v1 = *(device const bfloat4*)(p0 + 8u * DK);
      dst_l[0] = v0[0]; dst_l[1] = v0[1]; dst_l[2] = v0[2]; dst_l[3] = v0[3];
      dst_l[4] = v1[0]; dst_l[5] = v1[1]; dst_l[6] = v1[2]; dst_l[7] = v1[3];
    };
    auto load_32x16 = [&](thread metal::remove_addrspace_t<decltype(right)>& dst_r, device const bfloat* mat, uint nr, uint mc) {
      device const bfloat* p0 = mat + ulong(nr + uint(hm.y)) * DK + mc + uint(hm.x);
      device const bfloat* p1 = mat + ulong(nr + 16u + uint(hm.y)) * DK + mc + uint(hm.x);
      const bfloat4 v0 = *(device const bfloat4*)p0;
      const bfloat4 v1 = *(device const bfloat4*)(p0 + 8u * DK);
      const bfloat4 v2 = *(device const bfloat4*)p1;
      const bfloat4 v3 = *(device const bfloat4*)(p1 + 8u * DK);
      dst_r[0] = v0[0]; dst_r[1] = v0[1]; dst_r[2] = v0[2]; dst_r[3] = v0[3];
      dst_r[4] = v1[0]; dst_r[5] = v1[1]; dst_r[6] = v1[2]; dst_r[7] = v1[3];
      dst_r[8] = v2[0]; dst_r[9] = v2[1]; dst_r[10] = v2[2]; dst_r[11] = v2[3];
      dst_r[12] = v3[0]; dst_r[13] = v3[1]; dst_r[14] = v3[2]; dst_r[15] = v3[3];
    };

    for (uint k0 = 0u; k0 < DK; k0 += 16u) {
      load_32x16(right, K_c, 0u, k0);
      load_16x16(left, K_c, r0, k0);
      op.run(left, right, kk0);
      if (sg < 2u) {
        load_16x16(left, Q_c, rq, k0);
        op.run(left, right, qk);
      }
      load_32x16(right, K_c, 32u, k0);
      load_16x16(left, K_c, r0, k0);
      op.run(left, right, kk1);
      if (sg >= 2u) {
        load_16x16(left, Q_c, rq, k0);
        op.run(left, right, qk);
      }
    }

    auto write_a = [&](const thread metal::remove_addrspace_t<decltype(kk0)>& kk, uint c0) {
      const uint ra = r0 + uint(hm.y), rb = ra + 8u;
      const uint ca = c0 + uint(hm.x), cb = ca + 16u;
      const float ga = Gp[ra], gb = Gp[rb], ba = Bt[ra], bb = Bt[rb];
      #pragma unroll
      for (short e = 0; e < 4; ++e) {
        const uint ja = ca + uint(e), jb = cb + uint(e);
        Tm[ra * C + ja] = (ja < ra) ? (ba * metal::exp(ga - Gp[ja]) * kk[e]) : ((ja == ra) ? 1.0f : 0.0f);
        Tm[ra * C + jb] = (jb < ra) ? (ba * metal::exp(ga - Gp[jb]) * kk[8 + e]) : ((jb == ra) ? 1.0f : 0.0f);
        Tm[rb * C + ja] = (ja < rb) ? (bb * metal::exp(gb - Gp[ja]) * kk[4 + e]) : ((ja == rb) ? 1.0f : 0.0f);
        Tm[rb * C + jb] = (jb < rb) ? (bb * metal::exp(gb - Gp[jb]) * kk[12 + e]) : ((jb == rb) ? 1.0f : 0.0f);
      }
    };
    write_a(kk0, 0u);
    write_a(kk1, 32u);

    // Write M_c[32, 64] with 3-Householder causal mask j <= 3*tc + 2!
    {
      const uint ra = rq + uint(hm.y), rb = ra + 8u;
      const uint ca = cq + uint(hm.x), cb = ca + 16u;
      const uint pa = (ra < C_TOK) ? (3u * ra + 2u) : 0u;
      const uint pb = (rb < C_TOK) ? (3u * rb + 2u) : 0u;
      const float ga = (ra < C_TOK) ? Gp[pa] : 0.0f;
      const float gb = (rb < C_TOK) ? Gp[pb] : 0.0f;
      bfloat4 maa, mab, mba, mbb;
      #pragma unroll
      for (short e = 0; e < 4; ++e) {
        const uint ja = ca + uint(e), jb = cb + uint(e);
        maa[e] = bfloat((ra < C_TOK && ja <= pa) ? (metal::exp(ga - Gp[ja]) * qk[e]) : 0.0f);
        mab[e] = bfloat((ra < C_TOK && jb <= pa) ? (metal::exp(ga - Gp[jb]) * qk[8 + e]) : 0.0f);
        mba[e] = bfloat((rb < C_TOK && ja <= pb) ? (metal::exp(gb - Gp[ja]) * qk[4 + e]) : 0.0f);
        mbb[e] = bfloat((rb < C_TOK && jb <= pb) ? (metal::exp(gb - Gp[jb]) * qk[12 + e]) : 0.0f);
      }
      *(device bfloat4*)(M_c + ra * C + ca) = maa;
      *(device bfloat4*)(M_c + ra * C + cb) = mab;
      *(device bfloat4*)(M_c + rb * C + ca) = mba;
      *(device bfloat4*)(M_c + rb * C + cb) = mbb;
    }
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
    const uint pair_id = sg >> 1;
    const uint r_hi = (pair_id * 2u + 1u) * 16u;
    const uint c_lo = (pair_id * 2u) * 16u;
    const uint local_tid = (sg & 1u) * 32u + lane;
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

  // 3. W = T @ (beta * exp(G) * K) [64, 128] and U = T @ (beta * V) [64, 64] via NAX.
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

      for (uint k0 = 0u; k0 <= r0; k0 += 16u) {
        threadgroup const float* t0 = Tm + (r0 + uint(hm.y)) * C + k0 + uint(hm.x);
        #pragma unroll
        for (short e = 0; e < 4; ++e) {
          left[e] = bfloat(t0[e]);
          left[4 + e] = bfloat(t0[8u * C + e]);
        }
        const uint kr0 = k0 + uint(hm.y), kr1 = kr0 + 8u;
        const float bw0 = Bt[kr0] * ExpG[kr0], bw1 = Bt[kr1] * ExpG[kr1];
        {
          device const bfloat* p0 = K_c + ulong(kr0) * DK + n0 + uint(hm.x);
          device const bfloat* p1 = K_c + ulong(kr1) * DK + n0 + uint(hm.x);
          const bfloat4 a0 = *(device const bfloat4*)p0, a1 = *(device const bfloat4*)p1;
          const bfloat4 b0 = *(device const bfloat4*)(p0 + 16u), b1 = *(device const bfloat4*)(p1 + 16u);
          #pragma unroll
          for (short e = 0; e < 4; ++e) {
            right[e] = bfloat(float(a0[e]) * bw0);
            right[4 + e] = bfloat(float(a1[e]) * bw1);
            right[8 + e] = bfloat(float(b0[e]) * bw0);
            right[12 + e] = bfloat(float(b1[e]) * bw1);
          }
          op.run(left, right, acc_w);
        }
        if (n0 < DV) {
          const float bu0 = Bt[kr0], bu1 = Bt[kr1];
          device const bfloat* p0 = V_c + ulong(kr0) * DV + n0 + uint(hm.x);
          device const bfloat* p1 = V_c + ulong(kr1) * DV + n0 + uint(hm.x);
          const bfloat4 a0 = *(device const bfloat4*)p0, a1 = *(device const bfloat4*)p1;
          const bfloat4 b0 = *(device const bfloat4*)(p0 + 16u), b1 = *(device const bfloat4*)(p1 + 16u);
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

      const uint ra = r0 + uint(hm.y), rb = ra + 8u;
      const uint ca = n0 + uint(hm.x), cb = ca + 16u;
      device bfloat* wa = W_c + ulong(ra) * DK, *wb = W_c + ulong(rb) * DK;
      *(device bfloat4*)(wa + ca) = bfloat4(bfloat(acc_w[0]), bfloat(acc_w[1]), bfloat(acc_w[2]), bfloat(acc_w[3]));
      *(device bfloat4*)(wa + cb) = bfloat4(bfloat(acc_w[8]), bfloat(acc_w[9]), bfloat(acc_w[10]), bfloat(acc_w[11]));
      *(device bfloat4*)(wb + ca) = bfloat4(bfloat(acc_w[4]), bfloat(acc_w[5]), bfloat(acc_w[6]), bfloat(acc_w[7]));
      *(device bfloat4*)(wb + cb) = bfloat4(bfloat(acc_w[12]), bfloat(acc_w[13]), bfloat(acc_w[14]), bfloat(acc_w[15]));
      if (n0 < DV) {
        device bfloat* ua = U_c + ulong(ra) * DV, *ub = U_c + ulong(rb) * DV;
        *(device bfloat4*)(ua + ca) = bfloat4(bfloat(acc_u[0]), bfloat(acc_u[1]), bfloat(acc_u[2]), bfloat(acc_u[3]));
        *(device bfloat4*)(ua + cb) = bfloat4(bfloat(acc_u[8]), bfloat(acc_u[9]), bfloat(acc_u[10]), bfloat(acc_u[11]));
        *(device bfloat4*)(ub + ca) = bfloat4(bfloat(acc_u[4]), bfloat(acc_u[5]), bfloat(acc_u[6]), bfloat(acc_u[7]));
        *(device bfloat4*)(ub + cb) = bfloat4(bfloat(acc_u[12]), bfloat(acc_u[13]), bfloat(acc_u[14]), bfloat(acc_u[15]));
      }
    }
  }

  // 4. Scale Q_c[tc] by ExpG[3*tc+2] in-place, and write transposed KdT_c[128, 64] = exp(g_end - G[p]) * K[p]^T.
  const float g_end = Gp[C - 1u];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat* Ktg = reinterpret_cast<threadgroup bfloat*>(Tm);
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
  #pragma unroll
  for (uint half_d = 0u; half_d < 2u; ++half_d) {
    const uint d0 = half_d * 64u;
    const uint r_ld = tid >> 4;
    const uint c_ld = (tid & 15u) << 2;
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
      const uint p = r_ld + ti * 8u;
      const float ek = metal::exp(g_end - Gp[p]);
      const bfloat4 kv = *(device const bfloat4*)(K_c + ulong(p) * DK + d0 + c_ld);
      *(threadgroup bfloat4*)(Ktg + p * 68u + c_ld) = bfloat4(float4(kv) * ek);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Kernel 3C: Inter-chunk recurrence + gated output on Metal 4 NAX + race-free conv tail update!
#endif
