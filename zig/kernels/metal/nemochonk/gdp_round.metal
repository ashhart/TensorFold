// NemoChonk generic multi-segment 3-stage GDP kernels (conv, state, o_norm).
#include "gdp_common.h"
// 2. GENERIC 3-STAGE FALLBACK (also nc_gdp_onorm is reused after Chunkwise NAX!)
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_gdp_conv(
    device bfloat* qkvg [[buffer(0)]],
    device float* gdp_gb [[buffer(1)]],
    device const GdpSeg* segs [[buffer(2)]],
    constant GdpState& base [[buffer(3)]],
    constant GdpWeights& w [[buffer(4)]],
    constant GdpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint h = tg.x;
  const GdpSeg seg = segs[tg.y];
  const ulong slot = ulong(seg.slot);
  const ulong lr = ulong(a.log_rows);
  const bool commit = (seg.flags & SEG_COMMIT) != 0;

  device bfloat* conv_head = base.conv + (slot * H_NUM + h) * (3 * HEAD_CH);
  device bfloat* lx_slot = base.log_x + slot * lr * H_NUM * HEAD_CH;

  uint ch_qkv[3], ch_lc[3];
  float cw[3][TAPS], win[3][TAPS - 1];
  const uint nch = (t < HEAD_CH - 512) ? 3u : 2u;
  for (uint c = 0; c < nch; ++c) {
    const uint lc = t + 256 * c;
    ch_lc[c] = lc;
    device const bfloat* cwp;
    if (lc < DK) {
      ch_qkv[c] = Q_OFF + h * DK + lc;
      cwp = w.conv_q + (h * DK + lc) * TAPS;
    } else if (lc < DK + NH * DK) {
      const uint ko = lc - DK;
      ch_qkv[c] = K_OFF + h * (NH * DK) + ko;
      cwp = w.conv_k + (h * (NH * DK) + ko) * TAPS;
    } else {
      const uint vo = lc - (DK + NH * DK);
      ch_qkv[c] = V_OFF + h * (NH * DV) + vo;
      cwp = w.conv_v + (h * (NH * DV) + vo) * TAPS;
    }
    cw[c][0] = float(cwp[0]); cw[c][1] = float(cwp[1]);
    cw[c][2] = float(cwp[2]); cw[c][3] = float(cwp[3]);
    win[c][0] = float(conv_head[0 * HEAD_CH + lc]);
    win[c][1] = float(conv_head[1 * HEAD_CH + lc]);
    win[c][2] = float(conv_head[2 * HEAD_CH + lc]);
  }

  for (uint r = 0; r < seg.kept; ++r) {
    device const bfloat* lxr = lx_slot + (r * H_NUM + h) * HEAD_CH;
    for (uint c = 0; c < nch; ++c) {
      win[c][0] = win[c][1]; win[c][1] = win[c][2]; win[c][2] = float(lxr[ch_lc[c]]);
    }
  }
  if (seg.kept > 0 && !commit) {
    for (uint c = 0; c < nch; ++c) {
      conv_head[0 * HEAD_CH + ch_lc[c]] = bfloat(win[c][0]);
      conv_head[1 * HEAD_CH + ch_lc[c]] = bfloat(win[c][1]);
      conv_head[2 * HEAD_CH + ch_lc[c]] = bfloat(win[c][2]);
    }
  }

  const float neg_A = -precise::exp(float(w.A_log[h]));
  const float dt_b = float(w.dt_bias[h]);

  for (uint r = 0; r < seg.rows; ++r) {
    const uint row = seg.first + r;
    device bfloat* qkvg_row = qkvg + ulong(row) * QKVG_STRIDE;
    device bfloat* lxr = lx_slot + (r * H_NUM + h) * HEAD_CH;
    for (uint c = 0; c < nch; ++c) {
      const float x = float(qkvg_row[ch_qkv[c]]);
      float acc = win[c][0] * cw[c][0];
      acc = fma(win[c][1], cw[c][1], acc);
      acc = fma(win[c][2], cw[c][2], acc);
      acc = fma(x, cw[c][3], acc);
      qkvg_row[ch_qkv[c]] = bfloat(nc_silu(acc));
      win[c][0] = win[c][1]; win[c][1] = win[c][2]; win[c][2] = x;
      if (!commit) lxr[ch_lc[c]] = bfloat(x);
    }
    if (t == 0) {
      device float* gbr = gdp_gb + (ulong(row) * H_NUM + h) * 4u;
      gbr[0] = precise::exp(nc_gdp_log_decay(neg_A, float(qkvg_row[D_OFF + h]), dt_b, a.decay_lower_bound));
      gbr[1] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 0]));
      gbr[2] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 1]));
      gbr[3] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 2]));
    }
  }

  if (commit) {
    for (uint c = 0; c < nch; ++c) {
      conv_head[0 * HEAD_CH + ch_lc[c]] = bfloat(win[c][0]);
      conv_head[1 * HEAD_CH + ch_lc[c]] = bfloat(win[c][1]);
      conv_head[2 * HEAD_CH + ch_lc[c]] = bfloat(win[c][2]);
    }
  }
}

// One threadgroup per (head, segment): four V-tile quads, barrier-ordered replay reads and log writes.
[[kernel, max_total_threads_per_threadgroup(512)]] void nc_gdp_state(
    device const bfloat* qkvg [[buffer(0)]],
    device const float* gdp_gb [[buffer(1)]],
    device float* gdp_u [[buffer(2)]],
    device const GdpSeg* segs [[buffer(3)]],
    constant GdpState& base [[buffer(4)]],
    constant GdpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x;
  const uint tile = sg >> 2;
  const uint quad = sg & 3u;
  const uint v_base = tile * 16u;
  const GdpSeg seg = segs[tg.y];
  const ulong slot = ulong(seg.slot);
  const ulong lr = ulong(a.log_rows);
  const bool commit = (seg.flags & SEG_COMMIT) != 0;

  device float* S_head = base.S + (slot * H_NUM + h) * (DV * DK);
  device float* lg_slot = base.log_g + slot * lr * H_NUM;
  device float* lk_slot = base.log_k + slot * lr * H_NUM * NH * DK;
  device float* lu_slot = base.log_u + slot * lr * H_NUM * NH * DV;

  float4 st[4];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    st[j] = *reinterpret_cast<device const float4*>(S_head + (v_base + quad * 4u + j) * DK + 4u * lane);
  }

  for (uint r = 0; r < seg.kept; ++r) {
    const float ge = lg_slot[r * H_NUM + h];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) st[j] *= ge;
    #pragma clang loop unroll(full)
    for (uint m = 0; m < NH; ++m) {
      const float4 km = *reinterpret_cast<device const float4*>(lk_slot + ((r * H_NUM + h) * NH + m) * DK + 4u * lane);
      device const float* up = lu_slot + ((r * H_NUM + h) * NH + m) * DV + v_base + quad * 4u;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) st[j] = fma(float4(up[j]), km, st[j]);
    }
  }
  // Every tile's replay read of lg/lk/lu row r must finish before tile 0 writes that row below.
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  if (seg.kept > 0 && !commit) {
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      *reinterpret_cast<device float4*>(S_head + (v_base + quad * 4u + j) * DK + 4u * lane) = st[j];
    }
  }

  for (uint r = 0; r < seg.rows; ++r) {
    const uint row = seg.first + r;
    device const bfloat* qkvg_row = qkvg + ulong(row) * QKVG_STRIDE;
    device const float* gbr = gdp_gb + (ulong(row) * H_NUM + h) * 4u;
    const float ge = gbr[0];
    if (!commit && t == 0u) lg_slot[r * H_NUM + h] = ge;

    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) st[j] *= ge;

    #pragma clang loop unroll(full)
    for (uint m = 0; m < NH; ++m) {
      const float bm = gbr[1u + m];
      device const bfloat* k_ptr = qkvg_row + K_OFF + h * (NH * DK) + m * DK + 4u * lane;
      float4 km = nc_bf16x4(*reinterpret_cast<device const uint2*>(k_ptr));
      km *= rsqrt(simd_sum(dot(km, km)) + 1e-6f);
      if (!commit && tile == 0u && quad == 0u) {
        *reinterpret_cast<device float4*>(lk_slot + ((r * H_NUM + h) * NH + m) * DK + 4u * lane) = km;
      }
      device const bfloat* v_ptr = qkvg_row + V_OFF + h * (NH * DV) + m * DV + v_base + quad * 4u;
      const float4 vv = nc_bf16x4(*reinterpret_cast<device const uint2*>(v_ptr));
      const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
      device float* up = lu_slot + ((r * H_NUM + h) * NH + m) * DV + v_base + quad * 4u;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        const float kv_mem = simd_sum(dot(st[j], km));
        const float delta = (v_arr[j] - kv_mem) * bm;
        st[j] = fma(float4(delta), km, st[j]);
        if (!commit && lane == 0u) up[j] = delta;
      }
    }

    device const bfloat* q_ptr = qkvg_row + Q_OFF + h * DK + 4u * lane;
    float4 qn = nc_bf16x4(*reinterpret_cast<device const uint2*>(q_ptr));
    qn *= rsqrt(simd_sum(dot(qn, qn)) + 1e-6f) * Q_SCALE;

    device const bfloat* g_ptr = qkvg_row + G_OFF + h * DV + v_base + quad * 4u;
    device float* u_dst = gdp_u + ulong(row) * (H_NUM * DV) + h * DV + v_base + quad * 4u;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const float oj = float(bfloat(simd_sum(dot(st[j], qn))));
      if (lane == 0u) u_dst[j] = oj * nc_silu(float(g_ptr[j]));
    }
  }

  if (commit) {
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      *reinterpret_cast<device float4*>(S_head + (v_base + quad * 4u + j) * DK + 4u * lane) = st[j];
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(32)]] void nc_gdp_onorm(
    device const float* gdp_u [[buffer(0)]],
    device const bfloat* o_norm [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant float& eps [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, row = tg.y, h_num = ntg.x;
  device const float* ur = gdp_u + ulong(row) * (h_num * DV) + h * DV;
  const float u0 = ur[lane];
  const float u1 = ur[32u + lane];
  const float tot = simd_sum(fma(u0, u0, u1 * u1));
  const float rstd = rsqrt(tot / float(DV) + eps);
  device bfloat* yr = y + ulong(row) * (h_num * DV) + h * DV;
  yr[lane] = bfloat(u0 * rstd * float(o_norm[h * DV + lane]));
  yr[32u + lane] = bfloat(u1 * rstd * float(o_norm[h * DV + 32u + lane]));
}
