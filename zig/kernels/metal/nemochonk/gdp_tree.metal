// NemoChonk 100% bit-exact Speculative Tree GDP kernels (rows <= 16, arbitrary parent[i] < i).
#include "gdp_common.h"

struct TreeGdpArgs {
  uint rows;        // tree nodes (1..16)
  uint slot;        // committed state slot
  float eps;        // 1e-5
  uint save_snap;   // 1 = save per-node S_tree & conv_tree for O(0) commit
  int accepted_node;// used by nc_gdp_tree_commit (-1 = no-op)
  uint h_num;       // number of GDP heads (24 Nano, 40 Flash)
  float decay_lower_bound;
};

// Stage 1: Tree conv1d + SiLU + L2-norm Q/K + decay/beta + per-node conv_tree snapshot!
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_gdp_tree_conv(
    device const bfloat* qkvg [[buffer(0)]],
    device const int* parents [[buffer(1)]],
    device float4* t_qk [[buffer(2)]],        // [rows, 24, 4, 32] L2-normalized (Q*Q_SCALE, K0, K1, K2)
    device bfloat* t_v [[buffer(3)]],         // [rows, 24, 3, 64] SiLU(conv(V))
    device float4* t_gb [[buffer(4)]],        // [rows, 24] (ge, b0, b1, b2)
    device bfloat* conv_tree [[buffer(5)]],   // [rows, 24, 3, HEAD_CH] per-node conv snapshot
    constant GdpState& base [[buffer(6)]],
    constant GdpWeights& w [[buffer(7)]],
    constant TreeGdpArgs& a [[buffer(8)]],
    uint h [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (h >= H_NUM) return;
  device const bfloat* conv_comm = base.conv + (ulong(a.slot) * H_NUM + h) * (3u * HEAD_CH);
  const ulong conv_node_stride = ulong(H_NUM) * (3u * HEAD_CH);

  if (sg < 4u) {
    const uint base_lc = sg * 128u + lane * 4u;
    const uint ch_qkv = (sg == 0u) ? (Q_OFF + h * DK + lane * 4u)
                                   : (K_OFF + h * (NH * DK) + (sg - 1u) * DK + lane * 4u);
    device const bfloat* cwp = (sg == 0u) ? (w.conv_q + (h * DK + lane * 4u) * TAPS)
                                          : (w.conv_k + (h * (NH * DK) + (sg - 1u) * DK + lane * 4u) * TAPS);
    const float4 c0 = nc_load_bf16x4(cwp + 0u), c1 = nc_load_bf16x4(cwp + 4u);
    const float4 c2 = nc_load_bf16x4(cwp + 8u), c3 = nc_load_bf16x4(cwp + 12u);
    const float4 t0 = float4(c0.x, c1.x, c2.x, c3.x), t1 = float4(c0.y, c1.y, c2.y, c3.y);
    const float4 t2 = float4(c0.z, c1.z, c2.z, c3.z), t3 = float4(c0.w, c1.w, c2.w, c3.w);

    const uint2 r0 = *reinterpret_cast<device const uint2*>(conv_comm + 0u * HEAD_CH + base_lc);
    const uint2 r1 = *reinterpret_cast<device const uint2*>(conv_comm + 1u * HEAD_CH + base_lc);
    const uint2 r2 = *reinterpret_cast<device const uint2*>(conv_comm + 2u * HEAD_CH + base_lc);

    uint2 w0[16], w1[16], w2[16];
    for (uint r = 0u; r < a.rows; ++r) {
      const int p = parents[r];
      const uint2 u0 = (p < 0) ? r0 : w0[p];
      const uint2 u1 = (p < 0) ? r1 : w1[p];
      const uint2 u2 = (p < 0) ? r2 : w2[p];
      const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(r) * QKVG_STRIDE + ch_qkv);
      const float4 a4 = fma(nc_bf16x4(ux), t3, fma(nc_bf16x4(u2), t2, fma(nc_bf16x4(u1), t1, nc_bf16x4(u0) * t0)));
      const bfloat4 sv = bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w)));
      const float4 sf = float4(sv);
      const float inv = rsqrt(simd_sum(dot(sf, sf)) + 1e-6f) * ((sg == 0u) ? Q_SCALE : 1.0f);
      t_qk[((ulong(r) * H_NUM + h) * 4u + sg) * 32u + lane] = sf * inv;
      w0[r] = u1; w1[r] = u2; w2[r] = ux;
      if ((a.save_snap & 1u) != 0u) {
        device bfloat* dst = conv_tree + ulong(r) * conv_node_stride + ulong(h) * (3u * HEAD_CH);
        *reinterpret_cast<device uint2*>(dst + 0u * HEAD_CH + base_lc) = u1;
        *reinterpret_cast<device uint2*>(dst + 1u * HEAD_CH + base_lc) = u2;
        *reinterpret_cast<device uint2*>(dst + 2u * HEAD_CH + base_lc) = ux;
      }
    }
  } else if (sg == 4u || (sg == 5u && lane < 16u)) {
    const uint vo = ((sg - 4u) * 32u + lane) * 4u;
    const uint lc = DK + NH * DK + vo;
    const uint ch_qkv = V_OFF + h * (NH * DV) + vo;
    device const bfloat* cwp = w.conv_v + (h * (NH * DV) + vo) * TAPS;
    const float4 c0 = nc_load_bf16x4(cwp + 0u), c1 = nc_load_bf16x4(cwp + 4u);
    const float4 c2 = nc_load_bf16x4(cwp + 8u), c3 = nc_load_bf16x4(cwp + 12u);
    const float4 t0 = float4(c0.x, c1.x, c2.x, c3.x), t1 = float4(c0.y, c1.y, c2.y, c3.y);
    const float4 t2 = float4(c0.z, c1.z, c2.z, c3.z), t3 = float4(c0.w, c1.w, c2.w, c3.w);

    const uint2 r0 = *reinterpret_cast<device const uint2*>(conv_comm + 0u * HEAD_CH + lc);
    const uint2 r1 = *reinterpret_cast<device const uint2*>(conv_comm + 1u * HEAD_CH + lc);
    const uint2 r2 = *reinterpret_cast<device const uint2*>(conv_comm + 2u * HEAD_CH + lc);

    uint2 w0[16], w1[16], w2[16];
    for (uint r = 0u; r < a.rows; ++r) {
      const int p = parents[r];
      const uint2 u0 = (p < 0) ? r0 : w0[p];
      const uint2 u1 = (p < 0) ? r1 : w1[p];
      const uint2 u2 = (p < 0) ? r2 : w2[p];
      const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(r) * QKVG_STRIDE + ch_qkv);
      const float4 a4 = fma(nc_bf16x4(ux), t3, fma(nc_bf16x4(u2), t2, fma(nc_bf16x4(u1), t1, nc_bf16x4(u0) * t0)));
      *reinterpret_cast<device bfloat4*>(t_v + (ulong(r) * H_NUM + h) * (NH * DV) + vo) =
          bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w)));
      w0[r] = u1; w1[r] = u2; w2[r] = ux;
      if ((a.save_snap & 1u) != 0u) {
        device bfloat* dst = conv_tree + ulong(r) * conv_node_stride + ulong(h) * (3u * HEAD_CH);
        *reinterpret_cast<device uint2*>(dst + 0u * HEAD_CH + lc) = u1;
        *reinterpret_cast<device uint2*>(dst + 1u * HEAD_CH + lc) = u2;
        *reinterpret_cast<device uint2*>(dst + 2u * HEAD_CH + lc) = ux;
      }
    }
  } else if (sg == 6u && lane < a.rows) {
    const uint r = lane;
    const float neg_A = -precise::exp(float(w.A_log[h]));
    const float dt_b = float(w.dt_bias[h]);
    device const bfloat* qr = qkvg + ulong(r) * QKVG_STRIDE;
    t_gb[ulong(r) * H_NUM + h] = float4(
        precise::exp(nc_gdp_log_decay(neg_A, float(qr[D_OFF + h]), dt_b, a.decay_lower_bound)),
        nc_sigmoid(float(qr[B_OFF + h * NH + 0u])),
        nc_sigmoid(float(qr[B_OFF + h * NH + 1u])),
        nc_sigmoid(float(qr[B_OFF + h * NH + 2u])));
  }
}

// Stage 2: 1-Dispatch In-Register Tree 3-Householder Delta Rule (1,536 TGs = 24 heads x 64 V-rows, 32 th/TG)!
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_gdp_tree_step(
    device const float4* t_qk [[buffer(0)]],
    device const bfloat* t_v [[buffer(1)]],
    device const float4* t_gb [[buffer(2)]],
    device const bfloat* qkvg [[buffer(3)]],
    device const int* parents [[buffer(4)]],
    device const float* S_comm_all [[buffer(5)]],
    device float* S_tree_all [[buffer(6)]],
    device float* gdp_u [[buffer(7)]],
    constant TreeGdpArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, v = tg.y;
  if (h >= H_NUM || v >= DV) return;
  const ulong state_f4_stride = ulong(H_NUM) * DV * 32u;
  const ulong hv_f4 = (ulong(h) * DV + v) * 32u + lane;
  device const float4* S_comm = reinterpret_cast<device const float4*>(S_comm_all) + ulong(a.slot) * state_f4_stride;
  device float4* S_tree = reinterpret_cast<device float4*>(S_tree_all);

  const float4 root = S_comm[hv_f4];
  float4 kept0 = 0.0f, kept1 = 0.0f, kept2 = 0.0f, kept3 = 0.0f;
  float4 kept4 = 0.0f, kept5 = 0.0f, kept6 = 0.0f, kept7 = 0.0f;
  float4 kept8 = 0.0f, kept9 = 0.0f, kept10 = 0.0f, kept11 = 0.0f;
  float4 kept12 = 0.0f, kept13 = 0.0f, kept14 = 0.0f, kept15 = 0.0f;

  auto run_node = [&](uint r, float4 s) -> float4 {
    const float4 gb = t_gb[ulong(r) * H_NUM + h];
    s *= gb.x;
    const ulong qk_base = (ulong(r) * H_NUM + h) * 128u;
    const ulong v_base = (ulong(r) * H_NUM + h) * (NH * DV);
    {
      const float4 k0 = t_qk[qk_base + 32u + lane];
      const float d0 = (float(t_v[v_base + 0u * DV + v]) - simd_sum(dot(s, k0))) * gb.y;
      s = fma(float4(d0), k0, s);
    }
    {
      const float4 k1 = t_qk[qk_base + 64u + lane];
      const float d1 = (float(t_v[v_base + 1u * DV + v]) - simd_sum(dot(s, k1))) * gb.z;
      s = fma(float4(d1), k1, s);
    }
    {
      const float4 k2 = t_qk[qk_base + 96u + lane];
      const float d2 = (float(t_v[v_base + 2u * DV + v]) - simd_sum(dot(s, k2))) * gb.w;
      s = fma(float4(d2), k2, s);
    }
    const float4 qn = t_qk[qk_base + lane];
    const float oj = float(bfloat(simd_sum(dot(s, qn))));
    if (lane == 0u) {
      const float gv = float(qkvg[ulong(r) * QKVG_STRIDE + G_OFF + h * DV + v]);
      gdp_u[(ulong(r) * H_NUM + h) * DV + v] = oj * nc_silu(gv);
    }
    if ((a.save_snap & 1u) != 0u) S_tree[ulong(r) * state_f4_stride + hv_f4] = s;
    return s;
  };

#define NC_TPICK(j) case j: s = kept##j; break;
#define NC_TNODE(i) \
  if (i < a.rows) { \
    float4 s = root; \
    switch (parents[i]) { \
      NC_TPICK(0) NC_TPICK(1) NC_TPICK(2) NC_TPICK(3) NC_TPICK(4) NC_TPICK(5) NC_TPICK(6) NC_TPICK(7) \
      NC_TPICK(8) NC_TPICK(9) NC_TPICK(10) NC_TPICK(11) NC_TPICK(12) NC_TPICK(13) NC_TPICK(14) default: break; \
    } \
    kept##i = run_node(i, s); \
  }
  NC_TNODE(0) NC_TNODE(1) NC_TNODE(2) NC_TNODE(3) NC_TNODE(4) NC_TNODE(5) NC_TNODE(6) NC_TNODE(7)
  NC_TNODE(8) NC_TNODE(9) NC_TNODE(10) NC_TNODE(11) NC_TNODE(12) NC_TNODE(13) NC_TNODE(14) NC_TNODE(15)
  (void)kept15;
#undef NC_TNODE
#undef NC_TPICK
}


// Stage 2 (rows <= 8 specialized): HALF register pressure (kept0..kept7 only -> 2x occupancy for Dyn8!)
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_gdp_tree_step_r8(
    device const float4* t_qk [[buffer(0)]],
    device const bfloat* t_v [[buffer(1)]],
    device const float4* t_gb [[buffer(2)]],
    device const bfloat* qkvg [[buffer(3)]],
    device const int* parents [[buffer(4)]],
    device const float* S_comm_all [[buffer(5)]],
    device float* S_tree_all [[buffer(6)]],
    device float* gdp_u [[buffer(7)]],
    constant TreeGdpArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, v = tg.y;
  if (h >= H_NUM || v >= DV) return;
  const ulong state_f4_stride = ulong(H_NUM) * DV * 32u;
  const ulong hv_f4 = (ulong(h) * DV + v) * 32u + lane;
  device const float4* S_comm = reinterpret_cast<device const float4*>(S_comm_all) + ulong(a.slot) * state_f4_stride;
  device float4* S_tree = reinterpret_cast<device float4*>(S_tree_all);

  const float4 root = S_comm[hv_f4];
  float4 kept0 = 0.0f, kept1 = 0.0f, kept2 = 0.0f, kept3 = 0.0f;
  float4 kept4 = 0.0f, kept5 = 0.0f, kept6 = 0.0f, kept7 = 0.0f;

  auto run_node = [&](uint r, float4 s) -> float4 {
    const float4 gb = t_gb[ulong(r) * H_NUM + h];
    s *= gb.x;
    const ulong qk_base = (ulong(r) * H_NUM + h) * 128u;
    const ulong v_base = (ulong(r) * H_NUM + h) * (NH * DV);
    {
      const float4 k0 = t_qk[qk_base + 32u + lane];
      const float d0 = (float(t_v[v_base + 0u * DV + v]) - simd_sum(dot(s, k0))) * gb.y;
      s = fma(float4(d0), k0, s);
    }
    {
      const float4 k1 = t_qk[qk_base + 64u + lane];
      const float d1 = (float(t_v[v_base + 1u * DV + v]) - simd_sum(dot(s, k1))) * gb.z;
      s = fma(float4(d1), k1, s);
    }
    {
      const float4 k2 = t_qk[qk_base + 96u + lane];
      const float d2 = (float(t_v[v_base + 2u * DV + v]) - simd_sum(dot(s, k2))) * gb.w;
      s = fma(float4(d2), k2, s);
    }
    const float4 qn = t_qk[qk_base + lane];
    const float oj = float(bfloat(simd_sum(dot(s, qn))));
    if (lane == 0u) {
      const float gv = float(qkvg[ulong(r) * QKVG_STRIDE + G_OFF + h * DV + v]);
      gdp_u[(ulong(r) * H_NUM + h) * DV + v] = oj * nc_silu(gv);
    }
    if ((a.save_snap & 1u) != 0u) S_tree[ulong(r) * state_f4_stride + hv_f4] = s;
    return s;
  };

#define NC_TPICK8(j) case j: s = kept##j; break;
#define NC_TNODE8(i) \
  if (i < a.rows) { \
    float4 s = root; \
    switch (parents[i]) { \
      NC_TPICK8(0) NC_TPICK8(1) NC_TPICK8(2) NC_TPICK8(3) NC_TPICK8(4) NC_TPICK8(5) NC_TPICK8(6) default: break; \
    } \
    kept##i = run_node(i, s); \
  }
  NC_TNODE8(0) NC_TNODE8(1) NC_TNODE8(2) NC_TNODE8(3) NC_TNODE8(4) NC_TNODE8(5) NC_TNODE8(6) NC_TNODE8(7)
  (void)kept7;
#undef NC_TNODE8
#undef NC_TPICK8
}

// Stage 3: Exact 64-dim per-head RMSNorm across all tree nodes! Grid: (24, rows, 1), TG: (32, 1, 1).
[[kernel, max_total_threads_per_threadgroup(32)]] void nc_gdp_tree_onorm(
    device const float* gdp_u [[buffer(0)]],
    device const bfloat* o_norm [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant TreeGdpArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, r = tg.y;
  if (h >= H_NUM || r >= a.rows) return;
  device const float* ur = gdp_u + (ulong(r) * H_NUM + h) * DV;
  const float u0 = ur[lane], u1 = ur[32u + lane];
  const float rstd = rsqrt(simd_sum(fma(u0, u0, u1 * u1)) / float(DV) + a.eps);
  const bfloat y0 = bfloat(u0 * rstd * float(o_norm[h * DV + lane]));
  const bfloat y1 = bfloat(u1 * rstd * float(o_norm[h * DV + 32u + lane]));
  if ((a.save_snap & 2u) != 0u) {
    const uint c0 = h * DV + lane, c1 = h * DV + 32u + lane;
    const uint d8_0 = c0 >> 3, d8_1 = c1 >> 3;
    y[(ulong((d8_0 >> 5) * a.rows + r) * 32ul + (d8_0 & 31u)) * 8ul + (c0 & 7u)] = y0;
    y[(ulong((d8_1 >> 5) * a.rows + r) * 32ul + (d8_1 & 31u)) * 8ul + (c1 & 7u)] = y1;
  } else {
    device bfloat* yr = y + (ulong(r) * H_NUM + h) * DV;
    yr[lane] = y0;
    yr[32u + lane] = y1;
  }
}

// Stage 4: O(0) Accepted-Leaf Tree Commit! Copies S_tree[accepted_node] -> S_comm and conv_tree -> conv_comm.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_gdp_tree_commit(
    device const float* S_tree_all [[buffer(0)]],
    device const bfloat* conv_tree [[buffer(1)]],
    constant GdpState& base [[buffer(2)]],
    constant TreeGdpArgs& a [[buffer(3)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (h >= H_NUM || a.accepted_node < 0) return;
  const uint node = uint(a.accepted_node);
  const ulong f4_per_head = DV * 32u;
  device const float4* src_s = reinterpret_cast<device const float4*>(S_tree_all)
      + (ulong(node) * H_NUM + h) * f4_per_head;
  device float4* dst_s = reinterpret_cast<device float4*>(base.S)
      + (ulong(a.slot) * H_NUM + h) * f4_per_head;
  for (uint i = tid; i < f4_per_head; i += 256u) dst_s[i] = src_s[i];

  const uint conv_u2 = (3u * HEAD_CH) >> 2;
  device const uint2* src_c = reinterpret_cast<device const uint2*>(
      conv_tree + (ulong(node) * H_NUM + h) * (3u * HEAD_CH));
  device uint2* dst_c = reinterpret_cast<device uint2*>(
      base.conv + (ulong(a.slot) * H_NUM + h) * (3u * HEAD_CH));
  for (uint i = tid; i < conv_u2; i += 256u) dst_c[i] = src_c[i];
}
