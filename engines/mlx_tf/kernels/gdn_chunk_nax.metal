// Chunkwise WY parallel Gated DeltaNet (chunk=64, DK=128, DV=128) on Metal 4 NAX for prefill.
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct GdnChunkNaxParams {
  uint nk;
  uint nv;
  uint rows;
  uint nc;
  ulong off_qd;
  ulong off_w;
  ulong off_u;
  ulong off_kdt;
  ulong off_m;
  ulong off_gend;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 mlx_gdn_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Kernel 1: Full-NAX per-chunk WY factorization (64x64x128 KK/QK, FP32 NAX T=(I+A)^-1, 64x64x64 W/U).
[[kernel, max_total_threads_per_threadgroup(128)]] void gdn_chunk_wy_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    const device float* DECAY [[buffer(3)]],
    const device bfloat* MIX [[buffer(4)]],
    device uchar* SCR [[buffer(5)]],
    constant GdnChunkNaxParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint C = 64u, DK = 128u, DV = 128u;
  const uint hv = tg.x, ch = tg.y;
  if (hv >= p.nv || ch >= p.nc) return;
  const uint hk = hv / (p.nv / p.nk);
  const uint r0 = ch * C;
  const uint len = min(C, p.rows - r0);
  const uint r_pad = p.nc * C;

  device bfloat* Qd_c  = reinterpret_cast<device bfloat*>(SCR + p.off_qd)  + (ulong(hv) * r_pad + r0) * DK;
  device bfloat* W_c   = reinterpret_cast<device bfloat*>(SCR + p.off_w)   + (ulong(hv) * r_pad + r0) * DK;
  device bfloat* U_c   = reinterpret_cast<device bfloat*>(SCR + p.off_u)   + (ulong(hv) * r_pad + r0) * DV;
  device bfloat* KdT_c = reinterpret_cast<device bfloat*>(SCR + p.off_kdt) + (ulong(hv) * p.nc + ch) * DK * C;
  device bfloat* M_c   = reinterpret_cast<device bfloat*>(SCR + p.off_m)   + (ulong(hv) * p.nc + ch) * C * C;
  device float* Gend_c = reinterpret_cast<device float*>(SCR + p.off_gend) + ulong(hv) * p.nc + ch;

  threadgroup float Arena[C * C + 32u * 32u];
  threadgroup float* Tm = Arena;
  threadgroup float* Tmp = Arena + C * C;
  threadgroup float G[C];
  threadgroup float Bt[C];
  threadgroup float ExpG[C];

  if (tid < C) {
    const float dec = (tid < len) ? max(DECAY[(r0 + tid) * p.nv + hv], 1e-30f) : 1.0f;
    G[tid] = (tid < len) ? log(dec) : 0.0f;
    Bt[tid] = (tid < len) ? float(MIX[(r0 + tid) * p.nv + hv]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float acc = 0.0f;
    for (uint i = 0u; i < C; ++i) {
      acc += G[i];
      G[i] = acc;
    }
    *Gend_c = exp(G[len - 1u]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < C) ExpG[tid] = (tid < len) ? exp(G[tid]) : 0.0f;
  const float g_end = G[len - 1u];

  // Stage zero-padded Q_raw -> W_c and K_raw -> U_c (L2-hot Private scratch) while writing Qd_c & KdT_c in one read.
  for (uint i = sg; i < C; i += 4u) {
    const float eq = (i < len) ? exp(G[i]) : 0.0f;
    const float ek = (i < len) ? exp(g_end - G[i]) : 0.0f;
    float4 q4 = float4(0.0f);
    float4 k4 = float4(0.0f);
    if (i < len) {
      const ulong k_idx = (ulong(r0 + i) * p.nk + hk) * DK + lane * 4u;
      q4 = float4(*(const device vec<bfloat, 4>*)(Q + k_idx));
      k4 = float4(*(const device vec<bfloat, 4>*)(K + k_idx));
    }
    *(device vec<bfloat, 4>*)(W_c + i * DK + lane * 4u) = vec<bfloat, 4>(q4);
    *(device vec<bfloat, 4>*)(U_c + i * DK + lane * 4u) = vec<bfloat, 4>(k4);
    *(device vec<bfloat, 4>*)(Qd_c + i * DK + lane * 4u) = vec<bfloat, 4>(q4 * eq);
    const float4 kds = k4 * ek;
    KdT_c[(lane * 4u + 0u) * C + i] = bfloat(kds.x);
    KdT_c[(lane * 4u + 1u) * C + i] = bfloat(kds.y);
    KdT_c[(lane * 4u + 2u) * C + i] = bfloat(kds.z);
    KdT_c[(lane * 4u + 3u) * C + i] = bfloat(kds.w);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tq(W_c, dextents<int32_t, 2>(DK, C));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk(U_c, dextents<int32_t, 2>(DK, C));

  // 1. Full-TG NAX 64x64x128: KK = K@K^T -> masked Tm, QK = Q@K^T -> masked M_c.
  {
    constexpr auto d_64 = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d_64, execution_simdgroups<4>> op;
    auto ks = tk.slice(0, 0);
    auto kk = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ks)>, metal::remove_addrspace_t<decltype(ks)>, float>();
    op.run(tk, tk, kk);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < kk.get_capacity(); ++i) if (kk.is_valid_element(i)) {
      auto idx = kk.get_multidimensional_index(i);
      const uint r = uint(idx[1]), j = uint(idx[0]);
      Tm[r * C + j] = (r < len && j < r) ? (Bt[r] * exp(G[r] - G[j]) * kk[i]) : ((j == r) ? 1.0f : 0.0f);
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
        qk_bf[i] = (r < len && j <= r) ? bfloat(exp(G[r] - G[j]) * qk[i]) : bfloat(0.0f);
      } else {
        qk_bf[i] = bfloat(0.0f);
      }
    }
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tm_out(M_c, dextents<int32_t, 2>(C, C));
    qk_bf.store(tm_out);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Exact FP32 block-16 inversion T = (I + A)^-1 using FP32 NAX 16x16x16 and 32x32x32 off-diagonal blocks.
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

  // 3. Full-TG NAX 64x64x64 for W_c = (T*beta*exp(G))@K_raw and U_c = (T*beta)@V_raw (reusing Arena).
  float tb_lo[32];
  for (uint idx = tid; idx < C * C; idx += 128u) {
    const uint j = idx & 63u;
    const uint r = idx >> 6;
    const float v_u = (r < len && j <= r) ? (Tm[idx] * Bt[j]) : 0.0f;
    tb_lo[idx >> 7] = v_u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat* T_w = reinterpret_cast<threadgroup bfloat*>(Arena);
  threadgroup bfloat* T_u = T_w + C * C;
  for (uint idx = tid; idx < C * C; idx += 128u) {
    const uint j = idx & 63u;
    const float v_u = tb_lo[idx >> 7];
    T_u[idx] = bfloat(v_u);
    T_w[idx] = bfloat(v_u * ExpG[j]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_wu = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<d_wu, execution_simdgroups<4>> op_wu;
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> t_tw(T_w, extents<int32_t, 64, 64>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> t_tu(T_u, extents<int32_t, 64, 64>());

  // W_c = T_w @ K_raw (K_raw is still intact in U_c!)
  for (uint d0 = 0u; d0 < DK; d0 += 64u) {
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk_h(U_c + d0, dextents<int32_t, 2>(DK, C));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tw_out(W_c + d0, dextents<int32_t, 2>(DK, C));
    op_wu.run(t_tw, tk_h, tw_out);
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  // Stage V_raw[64][64] halves in T_w (no longer needed!) -> U_c = T_u @ V_raw!
  for (uint d0 = 0u; d0 < DV; d0 += 64u) {
    for (uint i = sg; i < C; i += 4u) {
      if (i < len) {
        const ulong vi = (ulong(r0 + i) * p.nv + hv) * DV + d0 + lane * 2u;
        T_w[i * 64u + lane * 2u] = V[vi];
        T_w[i * 64u + lane * 2u + 1u] = V[vi + 1u];
      } else {
        T_w[i * 64u + lane * 2u] = bfloat(0.0f);
        T_w[i * 64u + lane * 2u + 1u] = bfloat(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline> tv_h(T_w, extents<int32_t, 64, 64>());
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tu_out(U_c + d0, dextents<int32_t, 2>(DV, C));
    op_wu.run(t_tu, tv_h, tu_out);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Inter-chunk state recurrence and chunk output on Metal 4 NAX; grid (4, nv, 1), TG 128 (4 SGs).
[[kernel, max_total_threads_per_threadgroup(128)]] void gdn_chunk_recur_nax(
    device float* STATE [[buffer(0)]],
    const device uchar* SCR [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant GdnChunkNaxParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint C = 64u, DK = 128u, DV = 128u, LD = 36u;
  const uint sub = tg.x, hv = tg.y;
  if (hv >= p.nv || sub >= 4u) return;
  const uint v0 = sub * 32u;
  const uint r_pad = p.nc * C;
  const short2 h = mlx_gdn_nax_home(ushort(lane));

  const device bfloat* Qd_h  = reinterpret_cast<const device bfloat*>(SCR + p.off_qd)  + ulong(hv) * r_pad * DK;
  const device bfloat* W_h   = reinterpret_cast<const device bfloat*>(SCR + p.off_w)   + ulong(hv) * r_pad * DK;
  const device bfloat* U_h   = reinterpret_cast<const device bfloat*>(SCR + p.off_u)   + ulong(hv) * r_pad * DV;
  const device bfloat* KdT_h = reinterpret_cast<const device bfloat*>(SCR + p.off_kdt) + ulong(hv) * p.nc * DK * C;
  const device bfloat* M_h   = reinterpret_cast<const device bfloat*>(SCR + p.off_m)   + ulong(hv) * p.nc * C * C;
  const device float* Gend_h = reinterpret_cast<const device float*>(SCR + p.off_gend) + ulong(hv) * p.nc;

  threadgroup bfloat Hb[DK * LD];
  threadgroup bfloat Unet[C * LD];

  using namespace mpp::tensor_ops;
  constexpr auto shape_nn = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_nn, execution_simdgroup> op;
  auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto h0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto h1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

  const uint dk0 = sg * 32u;
  device float* S_head = STATE + ulong(hv) * DV * DK;
  auto load_h = [&](thread metal::remove_addrspace_t<decltype(h0)>& hh, uint dkb) {
    const uint k_a = dkb + uint(h.y), k_b = k_a + 8u;
    const uint v_a = v0 + uint(h.x), v_b = v_a + 16u;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      hh[e]      = S_head[ulong(v_a + uint(e)) * DK + k_a];
      hh[4 + e]  = S_head[ulong(v_a + uint(e)) * DK + k_b];
      hh[8 + e]  = S_head[ulong(v_b + uint(e)) * DK + k_a];
      hh[12 + e] = S_head[ulong(v_b + uint(e)) * DK + k_b];
    }
  };
  load_h(h0, dk0);
  load_h(h1, dk0 + 16u);

  auto load_tg_r = [&](thread metal::remove_addrspace_t<decltype(right)>& dst_r, threadgroup const bfloat* base, uint k0) {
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
  auto load_dev_l = [&](thread metal::remove_addrspace_t<decltype(left)>& dst_l, const device bfloat* mat, uint ld, uint r0_l, uint k0) {
    const device bfloat* p0 = mat + ulong(r0_l + uint(h.y)) * ld + k0 + uint(h.x);
    const bfloat4 v0b = *(const device bfloat4*)p0;
    const bfloat4 v1b = *(const device bfloat4*)(p0 + 8u * ld);
    dst_l[0] = v0b[0]; dst_l[1] = v0b[1]; dst_l[2] = v0b[2]; dst_l[3] = v0b[3];
    dst_l[4] = v1b[0]; dst_l[5] = v1b[1]; dst_l[6] = v1b[2]; dst_l[7] = v1b[3];
  };

  const uint r_sg = sg * 16u;
  for (uint ch = 0u; ch < p.nc; ++ch) {
    const uint r0 = ch * C;
    const uint len = min(C, p.rows - r0);
    const device bfloat* Qd_c  = Qd_h  + ulong(r0) * DK;
    const device bfloat* W_c   = W_h   + ulong(r0) * DK;
    const device bfloat* U_c   = U_h   + ulong(r0) * DV;
    const device bfloat* KdT_c = KdT_h + ulong(ch) * DK * C;
    const device bfloat* M_c   = M_h   + ulong(ch) * C * C;
    const float ge = Gend_h[ch];

    auto stage_h = [&](thread const metal::remove_addrspace_t<decltype(h0)>& hh, uint dkb) {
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

    // Fuse W_c @ Hb and Qd_c @ Hb in one k0 loop (halves Hb TGSM reads!).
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

    const uint ra = r_sg + uint(h.y), rb = ra + 8u;
    const uint ca = uint(h.x), cb = ca + 16u;
    {
      const device bfloat* ua = U_c + ulong(ra) * DV + v0;
      const device bfloat* ub = U_c + ulong(rb) * DV + v0;
      threadgroup bfloat* da = Unet + ra * LD;
      threadgroup bfloat* db = Unet + rb * LD;
      const bfloat4 ua0 = (ra < len) ? *(const device bfloat4*)(ua + ca) : bfloat4(bfloat(0.0f));
      const bfloat4 ua1 = (ra < len) ? *(const device bfloat4*)(ua + cb) : bfloat4(bfloat(0.0f));
      const bfloat4 ub0 = (rb < len) ? *(const device bfloat4*)(ub + ca) : bfloat4(bfloat(0.0f));
      const bfloat4 ub1 = (rb < len) ? *(const device bfloat4*)(ub + cb) : bfloat4(bfloat(0.0f));
      *(threadgroup bfloat4*)(da + ca) = (ra < len) ? bfloat4(bfloat(float(ua0[0]) - u_acc[0]), bfloat(float(ua0[1]) - u_acc[1]), bfloat(float(ua0[2]) - u_acc[2]), bfloat(float(ua0[3]) - u_acc[3])) : bfloat4(bfloat(0.0f));
      *(threadgroup bfloat4*)(da + cb) = (ra < len) ? bfloat4(bfloat(float(ua1[0]) - u_acc[8]), bfloat(float(ua1[1]) - u_acc[9]), bfloat(float(ua1[2]) - u_acc[10]), bfloat(float(ua1[3]) - u_acc[11])) : bfloat4(bfloat(0.0f));
      *(threadgroup bfloat4*)(db + ca) = (rb < len) ? bfloat4(bfloat(float(ub0[0]) - u_acc[4]), bfloat(float(ub0[1]) - u_acc[5]), bfloat(float(ub0[2]) - u_acc[6]), bfloat(float(ub0[3]) - u_acc[7])) : bfloat4(bfloat(0.0f));
      *(threadgroup bfloat4*)(db + cb) = (rb < len) ? bfloat4(bfloat(float(ub1[0]) - u_acc[12]), bfloat(float(ub1[1]) - u_acc[13]), bfloat(float(ub1[2]) - u_acc[14]), bfloat(float(ub1[3]) - u_acc[15])) : bfloat4(bfloat(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < C; k0 += 16u) {
      load_dev_l(left, M_c, C, r_sg, k0);
      load_tg_r(right, Unet, k0);
      op.run(left, right, o_acc);
    }
    if (ra < len) {
      device bfloat* oa = OUT + (ulong(r0 + ra) * p.nv + hv) * DV + v0;
      *(device bfloat4*)(oa + ca) = bfloat4(bfloat(o_acc[0]), bfloat(o_acc[1]), bfloat(o_acc[2]), bfloat(o_acc[3]));
      *(device bfloat4*)(oa + cb) = bfloat4(bfloat(o_acc[8]), bfloat(o_acc[9]), bfloat(o_acc[10]), bfloat(o_acc[11]));
    }
    if (rb < len) {
      device bfloat* ob = OUT + (ulong(r0 + rb) * p.nv + hv) * DV + v0;
      *(device bfloat4*)(ob + ca) = bfloat4(bfloat(o_acc[4]), bfloat(o_acc[5]), bfloat(o_acc[6]), bfloat(o_acc[7]));
      *(device bfloat4*)(ob + cb) = bfloat4(bfloat(o_acc[12]), bfloat(o_acc[13]), bfloat(o_acc[14]), bfloat(o_acc[15]));
    }

    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { h0[e] *= ge; h1[e] *= ge; }
    for (uint k0 = 0u; k0 < C; k0 += 16u) {
      load_tg_r(right, Unet, k0);
      load_dev_l(left, KdT_c, C, dk0, k0);
      op.run(left, right, h0);
      load_dev_l(left, KdT_c, C, dk0 + 16u, k0);
      op.run(left, right, h1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  auto store_h = [&](thread const metal::remove_addrspace_t<decltype(h0)>& hh, uint dkb) {
    const uint k_a = dkb + uint(h.y), k_b = k_a + 8u;
    const uint v_a = v0 + uint(h.x), v_b = v_a + 16u;
    #pragma clang loop unroll(full)
    for (short e = 0; e < 4; ++e) {
      S_head[ulong(v_a + uint(e)) * DK + k_a] = hh[e];
      S_head[ulong(v_a + uint(e)) * DK + k_b] = hh[4 + e];
      S_head[ulong(v_b + uint(e)) * DK + k_a] = hh[8 + e];
      S_head[ulong(v_b + uint(e)) * DK + k_b] = hh[12 + e];
    }
  };
  store_h(h0, dk0);
  store_h(h1, dk0 + 16u);
}

#endif
