// Chunkwise WY Parallel Gated DeltaNet (chunk=64, DK=128, DV=128) on Metal 4 NAX for prefill (rows >= 32).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct TfGdnChunkNaxParams {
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

inline short2 tf_gdn_nax_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Kernel 1: Per-chunk WY factorization (A = beta*exp(G_i-G_j)*K@K^T, T=(I+A)^-1, W, U, Qd, KdT, M, gend).
[[kernel, max_total_threads_per_threadgroup(128)]] void gdn_chunk_wy_nax(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    const device float* DECAY [[buffer(3)]],
    const device bfloat* MIX [[buffer(4)]],
    device uchar* SCR [[buffer(5)]],
    constant TfGdnChunkNaxParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint C = 64u, DK = 128u, DV = 128u;
  const uint hv = tg.x, ch = tg.y;
  if (hv >= p.nv || ch >= p.nc || p.nk == 0u || p.nv < p.nk) return;
  const uint hk = hv / (p.nv / p.nk);
  const uint r0 = ch * C;
  if (r0 >= p.rows) return;
  const uint len = min(C, p.rows - r0);
  const uint r_pad = p.nc * C;

  device bfloat* Qd_c  = reinterpret_cast<device bfloat*>(SCR + p.off_qd)  + (ulong(hv) * r_pad + r0) * DK;
  device bfloat* W_c   = reinterpret_cast<device bfloat*>(SCR + p.off_w)   + (ulong(hv) * r_pad + r0) * DK;
  device bfloat* U_c   = reinterpret_cast<device bfloat*>(SCR + p.off_u)   + (ulong(hv) * r_pad + r0) * DV;
  device bfloat* KdT_c = reinterpret_cast<device bfloat*>(SCR + p.off_kdt) + (ulong(hv) * p.nc + ch) * DK * C;
  device bfloat* M_c   = reinterpret_cast<device bfloat*>(SCR + p.off_m)   + (ulong(hv) * p.nc + ch) * C * C;
  device float* Gend_c = reinterpret_cast<device float*>(SCR + p.off_gend) + ulong(hv) * p.nc + ch;

  threadgroup float G[C];
  threadgroup float Bt[C];
  threadgroup float Tmat[C * C];

  if (tid < C) {
    const float dec = (tid < len) ? max(DECAY[(r0 + tid) * p.nv + hv], 1e-30f) : 1.0f;
    G[tid] = (tid < len) ? log(dec) : 0.0f;
    Bt[tid] = (tid < len) ? float(MIX[(r0 + tid) * p.nv + hv]) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float acc = 0.0f;
    for (uint i = 0; i < C; ++i) {
      acc += G[i];
      G[i] = acc;
    }
    *Gend_c = exp(G[len - 1u]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float g_end = G[len - 1u];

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
    *(device vec<bfloat, 4>*)(Qd_c + i * DK + lane * 4u) = vec<bfloat, 4>(q4 * eq);
    const float4 kds = k4 * ek;
    KdT_c[(lane * 4u + 0u) * C + i] = bfloat(kds.x);
    KdT_c[(lane * 4u + 1u) * C + i] = bfloat(kds.y);
    KdT_c[(lane * 4u + 2u) * C + i] = bfloat(kds.z);
    KdT_c[(lane * 4u + 3u) * C + i] = bfloat(kds.w);
  }

  for (uint i = sg; i < C; i += 4u) {
    float4 qi = float4(0.0f), ki = float4(0.0f);
    if (i < len) {
      const ulong i_idx = (ulong(r0 + i) * p.nk + hk) * DK + lane * 4u;
      qi = float4(*(const device vec<bfloat, 4>*)(Q + i_idx));
      ki = float4(*(const device vec<bfloat, 4>*)(K + i_idx));
    }
    const float gi = G[i];
    const float bi = Bt[i];
    for (uint j = 0; j < C; ++j) {
      if (i < len && j <= i) {
        const ulong j_idx = (ulong(r0 + j) * p.nk + hk) * DK + lane * 4u;
        const float4 kj = float4(*(const device vec<bfloat, 4>*)(K + j_idx));
        const float qk = simd_sum(dot(qi, kj));
        const float kk = (j < i) ? simd_sum(dot(ki, kj)) : 0.0f;
        if (lane == 0u) {
          const float eg = exp(gi - G[j]);
          M_c[i * C + j] = bfloat(qk * eg);
          Tmat[i * C + j] = (j < i) ? (bi * eg * kk) : 1.0f;
        }
      } else if (lane == 0u) {
        M_c[i * C + j] = bfloat(0.0f);
        Tmat[i * C + j] = (j == i) ? 1.0f : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = 1u; i < len; ++i) {
    if (tid < i) {
      const uint j = tid;
      float s = 0.0f;
      for (uint m = j; m < i; ++m) {
        s = fma(Tmat[i * C + m], Tmat[m * C + j], s);
      }
      Tmat[j * C + i] = -s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < i) {
      Tmat[i * C + tid] = Tmat[tid * C + i];
      Tmat[tid * C + i] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = sg; i < C; i += 4u) {
    float4 w4 = float4(0.0f);
    float4 u4 = float4(0.0f);
    if (i < len) {
      for (uint j = 0u; j <= i; ++j) {
        const float tij = Tmat[i * C + j];
        const float bj = Bt[j];
        const float sw = tij * bj * exp(G[j]);
        const float su = tij * bj;
        const ulong kj_idx = (ulong(r0 + j) * p.nk + hk) * DK + lane * 4u;
        const ulong vj_idx = (ulong(r0 + j) * p.nv + hv) * DV + lane * 4u;
        w4 = fma(float4(sw), float4(*(const device vec<bfloat, 4>*)(K + kj_idx)), w4);
        u4 = fma(float4(su), float4(*(const device vec<bfloat, 4>*)(V + vj_idx)), u4);
      }
    }
    *(device vec<bfloat, 4>*)(W_c + i * DK + lane * 4u) = vec<bfloat, 4>(w4);
    *(device vec<bfloat, 4>*)(U_c + i * DV + lane * 4u) = vec<bfloat, 4>(u4);
  }
}

// Kernel 2: Inter-chunk state recurrence + chunk output on Metal 4 NAX; grid (4, nv, 1), TG 128 (4 SGs).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_gdn_chunk_recur_nax(
    device float* STATE [[buffer(0)]],
    const device uchar* SCR [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant TfGdnChunkNaxParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint C = 64u, DK = 128u, DV = 128u, LD = 36u;
  const uint sub = tg.x, hv = tg.y;
  if (hv >= p.nv || sub >= 4u) return;
  const uint v0 = sub * 32u;
  const uint r_pad = p.nc * C;
  const short2 h = tf_gdn_nax_home(ushort(lane));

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
    if (r0 >= p.rows) break;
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

struct TfMambaDec1FusedParams {
    uint num_heads;
    uint head_dim;
    uint n_groups;
    uint d_state;
    uint inter_dim;
    uint conv_dim;
    uint in_proj_stride;
    uint group_size;
    uint sums_stride;
    float dt_min;
    float dt_max;
    float eps;
};

inline float tf_silu(float x) { return x / (1.0f + exp(-x)); }

inline bfloat tf_mamba_conv1(
    uint ch,
    const device bfloat* in_proj,
    const device bfloat* conv_w,
    const device bfloat* conv_b,
    const device bfloat* hist_in,
    device bfloat* hist_out,
    uint inter_dim,
    uint conv_dim
) {
    const ulong cdim = ulong(conv_dim);
    const ulong u = ulong(ch);
    const bfloat x0 = in_proj[ulong(inter_dim) + u];
    const bfloat h0 = hist_in[u];
    const bfloat h1 = hist_in[cdim + u];
    const bfloat h2 = hist_in[2ul * cdim + u];
    hist_out[u] = h1;
    hist_out[cdim + u] = h2;
    hist_out[2ul * cdim + u] = x0;
    const device bfloat* wp = conv_w + u * 4ul;
    const float acc = fma(float(h0), float(wp[0]),
        fma(float(h1), float(wp[1]), fma(float(h2), float(wp[2]), fma(float(x0), float(wp[3]), float(conv_b[u])))));
    return bfloat(tf_silu(acc));
}

// 1-dispatch fused Mamba-2 decode (conv1d + SiLU + SSM state update + gated RMSNorm + Q4 xsum).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_mamba2_dec1_fused(
    const device bfloat* in_proj [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* conv_b [[buffer(2)]],
    const device bfloat* hist_in [[buffer(3)]],
    device bfloat* hist_out [[buffer(4)]],
    device float* state_io [[buffer(5)]],
    const device float* a_log [[buffer(6)]],
    const device bfloat* d_skip [[buffer(7)]],
    const device bfloat* dt_bias [[buffer(8)]],
    const device bfloat* norm_w [[buffer(9)]],
    device bfloat* act_out [[buffer(10)]],
    device float* sums_out [[buffer(11)]],
    constant TfMambaDec1FusedParams& p [[buffer(12)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (g >= p.n_groups || p.num_heads == 0u || p.head_dim == 0u || p.d_state == 0u || p.d_state > 128u ||
        p.group_size != 512u || ulong(p.n_groups) * 512ul > ulong(p.num_heads) * ulong(p.head_dim)) return;

    threadgroup float b_s[128];
    threadgroup float c_s[128];
    threadgroup float y_s[512];
    threadgroup float sg_sq[8];

    const uint b_off = p.inter_dim + g * p.d_state;
    const uint c_off = p.inter_dim + p.n_groups * p.d_state + g * p.d_state;
    if (tid < p.d_state) {
        b_s[tid] = float(tf_mamba_conv1(b_off + tid, in_proj, conv_w, conv_b, hist_in, hist_out, p.inter_dim, p.conv_dim));
        c_s[tid] = float(tf_mamba_conv1(c_off + tid, in_proj, conv_w, conv_b, hist_in, hist_out, p.inter_dim, p.conv_dim));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint ch_base = g * p.group_size;
    const uint dt_off = p.inter_dim + p.conv_dim;
    float local_sq = 0.0f;
    for (uint j = 0; j < 2u; ++j) {
        const uint k = tid + j * 256u;
        const uint ch = ch_base + k;
        const uint h = ch / p.head_dim;
        const float x_val = float(tf_mamba_conv1(ch, in_proj, conv_w, conv_b, hist_in, hist_out, p.inter_dim, p.conv_dim));
        const float dt_raw = float(in_proj[dt_off + h]) + float(dt_bias[h]);
        const float dt_sp = (dt_raw > 20.0f) ? dt_raw : log(1.0f + exp(dt_raw));
        const float dt = clamp(dt_sp, p.dt_min, p.dt_max);
        const float dA = exp(-exp(a_log[h]) * dt);
        device float* st = state_io + ulong(ch) * ulong(p.d_state);
        float acc = 0.0f;
        for (uint s = 0; s < p.d_state; ++s) {
            const float ns = fma(st[s], dA, dt * b_s[s] * x_val);
            st[s] = ns;
            acc = fma(ns, c_s[s], acc);
        }
        const float y_bf = float(bfloat(acc + float(d_skip[h]) * x_val));
        const float z = float(in_proj[ch]);
        const float y = y_bf * tf_silu(z);
        y_s[k] = y;
        local_sq += y * y;
    }
    const float ssum = simd_sum(local_sq);
    if ((tid & 31u) == 0u) sg_sq[tid >> 5u] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_sq = 0.0f;
    for (uint i = 0; i < 8u; ++i) total_sq += sg_sq[i];
    const float rinv = rsqrt(total_sq / float(p.group_size) + p.eps);

    for (uint j = 0; j < 2u; ++j) {
        const uint k = tid + j * 256u;
        const uint ch = ch_base + k;
        const bfloat v = bfloat(y_s[k] * rinv * float(norm_w[ch]));
        act_out[ch] = v;
        y_s[k] = float(v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.sums_stride > 0u && tid < 8u) {
        const uint blk = tid;
        float s64 = 0.0f;
        for (uint i = 0; i < 64u; ++i) s64 += y_s[blk * 64u + i];
        sums_out[ulong(g * 8u + blk) * ulong(p.sums_stride)] = s64;
    }
}
