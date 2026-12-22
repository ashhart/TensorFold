// NemoChonk 100% bit-exact single-dispatch fused decode GDP kernel (extended to rows <= 5) & 96-TG commit path.
#include "gdp_common.h"

// 1. SINGLE-DISPATCH FUSED DECODE KERNEL (conv1d + SiLU + 3-Householder state + gate + o_norm)
[[kernel, max_total_threads_per_threadgroup(512)]] void nc_gdp_dec(
    device const bfloat* qkvg [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    device const GdpSeg* segs [[buffer(2)]],
    constant GdpState& base [[buffer(3)]],
    constant GdpWeights& w [[buffer(4)]],
    constant GdpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat t_qk[5u * 512u]; // 5120 B: [q(128), k0..k2(384)] x up to 5 rows
  threadgroup bfloat t_v[5u * 192u];  // 1920 B: [v0..v2(192)] x up to 5 rows
  threadgroup float t_u[5u * DV];     // 1280 B: gated output for 64-dim RMSNorm x up to 5 rows
  threadgroup float t_gb[20u];        //   80 B: [ge, b0, b1, b2] x up to 5 rows
  threadgroup float t_inv[20u];       //   80 B: [iq, ik0, ik1, ik2] x up to 5 rows

  const uint h = tg.x;
  const GdpSeg seg = segs[tg.y];
  const ulong slot = ulong(seg.slot);
  const ulong lr = ulong(a.log_rows);
  const bool commit = (seg.flags & SEG_COMMIT) != 0u;

  device float* S_head = base.S + (slot * H_NUM + h) * (DV * DK);
  device bfloat* conv_head = base.conv + (slot * H_NUM + h) * (3u * HEAD_CH);

  float4 st[4];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    st[j] = *reinterpret_cast<device const float4*>(S_head + (sg * 4u + j) * DK + 4u * lane);
  }

  // ---- FAST PATH: committed decode (rows <= 5, kept == 0) ----
  if (commit && seg.kept == 0u && seg.rows <= 5u) {
    if (sg < 4u) {
      const uint base_lc = sg * 128u + lane * 4u;
      const uint ch_qkv = (sg == 0u) ? (Q_OFF + h * DK + lane * 4u)
                                     : (K_OFF + h * (NH * DK) + (sg - 1u) * DK + lane * 4u);
      device const bfloat* cwp = (sg == 0u) ? (w.conv_q + (h * DK + lane * 4u) * TAPS)
                                            : (w.conv_k + (h * (NH * DK) + (sg - 1u) * DK + lane * 4u) * TAPS);
      float4 t0, t1, t2, t3; nc_load_conv_taps(cwp, t0, t1, t2, t3);
      uint2 u0 = *reinterpret_cast<device const uint2*>(conv_head + 0u * HEAD_CH + base_lc);
      uint2 u1 = *reinterpret_cast<device const uint2*>(conv_head + 1u * HEAD_CH + base_lc);
      uint2 u2 = *reinterpret_cast<device const uint2*>(conv_head + 2u * HEAD_CH + base_lc);
      for (uint r = 0; r < seg.rows; ++r) {
        const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(seg.first + r) * QKVG_STRIDE + ch_qkv);
        const float4 a4 = fma(nc_bf16x4(ux), t3, fma(nc_bf16x4(u2), t2, fma(nc_bf16x4(u1), t1, nc_bf16x4(u0) * t0)));
        const bfloat4 sv = bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w)));
        *reinterpret_cast<threadgroup bfloat4*>(t_qk + r * 512u + base_lc) = sv;
        const float4 sf = float4(sv);
        const float ss = simd_sum(dot(sf, sf));
        if (lane == 0u) t_inv[r * 4u + sg] = rsqrt(ss + 1e-6f) * ((sg == 0u) ? Q_SCALE : 1.0f);
        u0 = u1; u1 = u2; u2 = ux;
      }
      *reinterpret_cast<device uint2*>(conv_head + 0u * HEAD_CH + base_lc) = u0;
      *reinterpret_cast<device uint2*>(conv_head + 1u * HEAD_CH + base_lc) = u1;
      *reinterpret_cast<device uint2*>(conv_head + 2u * HEAD_CH + base_lc) = u2;
    } else if (sg == 4u || (sg == 5u && lane < 16u)) {
      const uint vo = ((sg - 4u) * 32u + lane) * 4u;
      const uint lc = DK + NH * DK + vo;
      const uint ch_qkv = V_OFF + h * (NH * DV) + vo;
      device const bfloat* cwp = w.conv_v + (h * (NH * DV) + vo) * TAPS;
      float4 t0, t1, t2, t3; nc_load_conv_taps(cwp, t0, t1, t2, t3);
      uint2 u0 = *reinterpret_cast<device const uint2*>(conv_head + 0u * HEAD_CH + lc);
      uint2 u1 = *reinterpret_cast<device const uint2*>(conv_head + 1u * HEAD_CH + lc);
      uint2 u2 = *reinterpret_cast<device const uint2*>(conv_head + 2u * HEAD_CH + lc);
      for (uint r = 0; r < seg.rows; ++r) {
        const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(seg.first + r) * QKVG_STRIDE + ch_qkv);
        const float4 a4 = fma(nc_bf16x4(ux), t3, fma(nc_bf16x4(u2), t2, fma(nc_bf16x4(u1), t1, nc_bf16x4(u0) * t0)));
        *reinterpret_cast<threadgroup bfloat4*>(t_v + r * 192u + vo) =
            bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w)));
        u0 = u1; u1 = u2; u2 = ux;
      }
      *reinterpret_cast<device uint2*>(conv_head + 0u * HEAD_CH + lc) = u0;
      *reinterpret_cast<device uint2*>(conv_head + 1u * HEAD_CH + lc) = u1;
      *reinterpret_cast<device uint2*>(conv_head + 2u * HEAD_CH + lc) = u2;
    } else if (sg == 6u && lane < seg.rows) {
      const uint r = lane;
      const float neg_A = -precise::exp(float(w.A_log[h]));
      const float dt_b = float(w.dt_bias[h]);
      device const bfloat* qkvg_row = qkvg + ulong(seg.first + r) * QKVG_STRIDE;
      t_gb[r * 4u + 0u] = precise::exp(nc_gdp_log_decay(neg_A, float(qkvg_row[D_OFF + h]), dt_b, a.decay_lower_bound));
      t_gb[r * 4u + 1u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 0u]));
      t_gb[r * 4u + 2u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 1u]));
      t_gb[r * 4u + 3u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 2u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0; r < seg.rows; ++r) {
      const uint row = seg.first + r;
      const float ge = t_gb[r * 4u + 0u];
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) st[j] *= ge;

      #pragma clang loop unroll(full)
      for (uint m = 0; m < NH; ++m) {
        const float bm = t_gb[r * 4u + 1u + m];
        const float ik = t_inv[r * 4u + 1u + m];
        const float4 km = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_qk + r * 512u + (1u + m) * 128u + 4u * lane)) * ik;
        const float4 vv = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_v + r * 192u + m * DV + sg * 4u));
        const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
          const float delta = (v_arr[j] - simd_sum(dot(st[j], km))) * bm;
          st[j] = fma(float4(delta), km, st[j]);
        }
      }

      const float iq = t_inv[r * 4u + 0u];
      const float4 qn = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_qk + r * 512u + 4u * lane)) * iq;
      device const bfloat* g_ptr = qkvg + ulong(row) * QKVG_STRIDE + G_OFF + h * DV + sg * 4u;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        const float oj = float(bfloat(simd_sum(dot(st[j], qn))));
        if (lane == 0u) t_u[r * DV + sg * 4u + j] = oj * nc_silu(float(g_ptr[j]));
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < seg.rows) {
      const uint r = sg, row = seg.first + r;
      const float u0 = t_u[r * DV + lane], u1 = t_u[r * DV + 32u + lane];
      const float rstd = rsqrt(simd_sum(fma(u0, u0, u1 * u1)) / float(DV) + a.eps);
      device bfloat* yr = y + ulong(row) * (H_NUM * DV) + h * DV;
      yr[lane] = bfloat(u0 * rstd * float(w.o_norm[h * DV + lane]));
      yr[32u + lane] = bfloat(u1 * rstd * float(w.o_norm[h * DV + 32u + lane]));
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      *reinterpret_cast<device float4*>(S_head + (sg * 4u + j) * DK + 4u * lane) = st[j];
    }
    return;
  }

  // ---- GENERAL PATH: speculative (!commit), replay (kept > 0), or rows > 5 ----
  threadgroup bfloat* t_qkv = t_qk;
  device float* lg_slot = base.log_g + slot * lr * H_NUM;
  device float* lk_slot = base.log_k + slot * lr * H_NUM * NH * DK;
  device float* lu_slot = base.log_u + slot * lr * H_NUM * NH * DV;
  device bfloat* lx_slot = base.log_x + slot * lr * H_NUM * HEAD_CH;

  uint ch_qkv[2], ch_lc[2];
  float cw[2][TAPS], win[2][TAPS - 1];
  const uint nch = (t < HEAD_CH - 512u) ? 2u : 1u;
  for (uint c = 0; c < nch; ++c) {
    const uint lc = t + 512u * c;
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
    const float4 cf = nc_load_bf16x4(cwp);
    cw[c][0] = cf.x; cw[c][1] = cf.y; cw[c][2] = cf.z; cw[c][3] = cf.w;
    win[c][0] = float(conv_head[0u * HEAD_CH + lc]);
    win[c][1] = float(conv_head[1u * HEAD_CH + lc]);
    win[c][2] = float(conv_head[2u * HEAD_CH + lc]);
  }

  if (seg.kept > 0u) {
    for (uint r = 0; r < seg.kept; ++r) {
      device const bfloat* lxr = lx_slot + (r * H_NUM + h) * HEAD_CH;
      for (uint c = 0; c < nch; ++c) {
        win[c][0] = win[c][1]; win[c][1] = win[c][2]; win[c][2] = float(lxr[ch_lc[c]]);
      }
      const float ge = lg_slot[r * H_NUM + h];
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) st[j] *= ge;
      #pragma clang loop unroll(full)
      for (uint m = 0; m < NH; ++m) {
        const float4 km = *reinterpret_cast<device const float4*>(lk_slot + ((r * H_NUM + h) * NH + m) * DK + 4u * lane);
        device const float* up = lu_slot + ((r * H_NUM + h) * NH + m) * DV + sg * 4u;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) st[j] = fma(float4(up[j]), km, st[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); // replay reads before the log writes
    if (!commit) {
      for (uint c = 0; c < nch; ++c) {
        conv_head[0u * HEAD_CH + ch_lc[c]] = bfloat(win[c][0]);
        conv_head[1u * HEAD_CH + ch_lc[c]] = bfloat(win[c][1]);
        conv_head[2u * HEAD_CH + ch_lc[c]] = bfloat(win[c][2]);
      }
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        *reinterpret_cast<device float4*>(S_head + (sg * 4u + j) * DK + 4u * lane) = st[j];
      }
    }
  }

  const float neg_A = -precise::exp(float(w.A_log[h]));
  const float dt_b = float(w.dt_bias[h]);

  for (uint r = 0; r < seg.rows; ++r) {
    if (r > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = seg.first + r;
    device const bfloat* qkvg_row = qkvg + ulong(row) * QKVG_STRIDE;
    device bfloat* lxr = lx_slot + (r * H_NUM + h) * HEAD_CH;

    for (uint c = 0; c < nch; ++c) {
      const float x = float(qkvg_row[ch_qkv[c]]);
      const float acc = fma(x, cw[c][3], fma(win[c][2], cw[c][2], fma(win[c][1], cw[c][1], win[c][0] * cw[c][0])));
      t_qkv[ch_lc[c]] = bfloat(nc_silu(acc));
      win[c][0] = win[c][1]; win[c][1] = win[c][2]; win[c][2] = x;
      if (!commit) lxr[ch_lc[c]] = bfloat(x);
    }
    if (t == 0u) {
      const float ge = precise::exp(nc_gdp_log_decay(neg_A, float(qkvg_row[D_OFF + h]), dt_b, a.decay_lower_bound));
      t_gb[0] = ge;
      t_gb[1] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 0u]));
      t_gb[2] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 1u]));
      t_gb[3] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 2u]));
      if (!commit) lg_slot[r * H_NUM + h] = ge;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float ge = t_gb[0];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) st[j] *= ge;

    #pragma clang loop unroll(full)
    for (uint m = 0; m < NH; ++m) {
      const float bm = t_gb[1u + m];
      threadgroup const bfloat2* kp2 = reinterpret_cast<threadgroup const bfloat2*>(t_qkv + DK + m * DK + 4u * lane);
      float4 km = float4(float2(kp2[0]), float2(kp2[1]));
      km *= rsqrt(simd_sum(dot(km, km)) + 1e-6f);
      if (!commit && sg == 0u) {
        *reinterpret_cast<device float4*>(lk_slot + ((r * H_NUM + h) * NH + m) * DK + 4u * lane) = km;
      }
      threadgroup const bfloat2* vp2 = reinterpret_cast<threadgroup const bfloat2*>(t_qkv + DK + NH * DK + m * DV + sg * 4u);
      const float4 vv = float4(float2(vp2[0]), float2(vp2[1]));
      const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
      device float* up = lu_slot + ((r * H_NUM + h) * NH + m) * DV + sg * 4u;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        const float kv_mem = simd_sum(dot(st[j], km));
        const float delta = (v_arr[j] - kv_mem) * bm;
        st[j] = fma(float4(delta), km, st[j]);
        if (!commit && lane == 0u) up[j] = delta;
      }
    }

    threadgroup const bfloat2* qp2 = reinterpret_cast<threadgroup const bfloat2*>(t_qkv + 4u * lane);
    float4 qn = float4(float2(qp2[0]), float2(qp2[1]));
    qn *= rsqrt(simd_sum(dot(qn, qn)) + 1e-6f) * Q_SCALE;

    device const bfloat* g_ptr = qkvg_row + G_OFF + h * DV + sg * 4u;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const float oj = float(bfloat(simd_sum(dot(st[j], qn))));
      if (lane == 0u) t_u[sg * 4u + j] = oj * nc_silu(float(g_ptr[j]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const float u0 = t_u[lane], u1 = t_u[32u + lane];
      const float rstd = rsqrt(simd_sum(fma(u0, u0, u1 * u1)) / float(DV) + a.eps);
      device bfloat* yr = y + ulong(row) * (H_NUM * DV) + h * DV;
      yr[lane] = bfloat(u0 * rstd * float(w.o_norm[h * DV + lane]));
      yr[32u + lane] = bfloat(u1 * rstd * float(w.o_norm[h * DV + 32u + lane]));
    }
  }

  if (commit) {
    for (uint c = 0; c < nch; ++c) {
      conv_head[0u * HEAD_CH + ch_lc[c]] = bfloat(win[c][0]);
      conv_head[1u * HEAD_CH + ch_lc[c]] = bfloat(win[c][1]);
      conv_head[2u * HEAD_CH + ch_lc[c]] = bfloat(win[c][2]);
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      *reinterpret_cast<device float4*>(S_head + (sg * 4u + j) * DK + 4u * lane) = st[j];
    }
  }
}

// 2. OPTIMIZED 96-TG (80-CORE SATURATED) COMMITTED DECODE (nseg == 1, commit, kept == 0, rows <= 5)!
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_gdp_dec4_commit(
    device const bfloat* qkvg [[buffer(0)]],
    device float* gdp_u [[buffer(1)]],
    device const GdpSeg* segs [[buffer(2)]],
    constant GdpState& base [[buffer(3)]],
    constant GdpWeights& w [[buffer(4)]],
    constant GdpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat t_qk[5u * 512u];
  threadgroup bfloat t_v[5u * 48u];
  threadgroup float t_gb[20u];
  threadgroup float t_inv[20u];

  const uint h = tg.x >> 2;
  const uint tile = tg.x & 3u;
  const uint v_base = tile * 16u;
  const GdpSeg seg = segs[tg.y];
  const ulong slot = ulong(seg.slot);

  device const bfloat* conv_head = base.conv + (slot * H_NUM + h) * (3u * HEAD_CH);
  device float* S_head = base.S + (slot * H_NUM + h) * (DV * DK);

  float4 st[4];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    st[j] = *reinterpret_cast<device const float4*>(S_head + (v_base + sg * 4u + j) * DK + 4u * lane);
  }

  {
    const uint base_lc = sg * 128u + lane * 4u;
    const uint ch_qkv = (sg == 0u) ? (Q_OFF + h * DK + lane * 4u)
                                   : (K_OFF + h * (NH * DK) + (sg - 1u) * DK + lane * 4u);
    device const bfloat* cwp = (sg == 0u) ? (w.conv_q + (h * DK + lane * 4u) * TAPS)
                                          : (w.conv_k + (h * (NH * DK) + (sg - 1u) * DK + lane * 4u) * TAPS);
    float4 t0, t1, t2, t3; nc_load_conv_taps(cwp, t0, t1, t2, t3);
    uint2 u0 = *reinterpret_cast<device const uint2*>(conv_head + 0u * HEAD_CH + base_lc);
    uint2 u1 = *reinterpret_cast<device const uint2*>(conv_head + 1u * HEAD_CH + base_lc);
    uint2 u2 = *reinterpret_cast<device const uint2*>(conv_head + 2u * HEAD_CH + base_lc);
    for (uint r = 0; r < seg.rows; ++r) {
      const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(seg.first + r) * QKVG_STRIDE + ch_qkv);
      const float4 a4 = fma(nc_bf16x4(ux), t3, fma(nc_bf16x4(u2), t2, fma(nc_bf16x4(u1), t1, nc_bf16x4(u0) * t0)));
      const bfloat4 sv = bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w)));
      *reinterpret_cast<threadgroup bfloat4*>(t_qk + r * 512u + base_lc) = sv;
      const float4 sf = float4(sv);
      const float ss = simd_sum(dot(sf, sf));
      if (lane == 0u) t_inv[r * 4u + sg] = rsqrt(ss + 1e-6f) * ((sg == 0u) ? Q_SCALE : 1.0f);
      u0 = u1; u1 = u2; u2 = ux;
    }
  }

  if (t < 12u) {
    const uint m = t >> 2, v4 = (t & 3u) * 4u;
    const uint vo = m * DV + v_base + v4;
    const uint lc = DK + NH * DK + vo;
    const uint ch_qkv = V_OFF + h * (NH * DV) + vo;
    device const bfloat* cwp = w.conv_v + (h * (NH * DV) + vo) * TAPS;
    float4 t0, t1, t2, t3; nc_load_conv_taps(cwp, t0, t1, t2, t3);
    uint2 u0 = *reinterpret_cast<device const uint2*>(conv_head + 0u * HEAD_CH + lc);
    uint2 u1 = *reinterpret_cast<device const uint2*>(conv_head + 1u * HEAD_CH + lc);
    uint2 u2 = *reinterpret_cast<device const uint2*>(conv_head + 2u * HEAD_CH + lc);
    for (uint r = 0; r < seg.rows; ++r) {
      const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(seg.first + r) * QKVG_STRIDE + ch_qkv);
      const float4 a4 = fma(nc_bf16x4(ux), t3, fma(nc_bf16x4(u2), t2, fma(nc_bf16x4(u1), t1, nc_bf16x4(u0) * t0)));
      *reinterpret_cast<threadgroup bfloat4*>(t_v + r * 48u + m * 16u + v4) =
          bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w)));
      u0 = u1; u1 = u2; u2 = ux;
    }
  } else if (t >= 16u && t < 16u + seg.rows) {
    const uint r = t - 16u;
    const float neg_A = -precise::exp(float(w.A_log[h]));
    const float dt_b = float(w.dt_bias[h]);
    device const bfloat* qkvg_row = qkvg + ulong(seg.first + r) * QKVG_STRIDE;
    t_gb[r * 4u + 0u] = precise::exp(nc_gdp_log_decay(neg_A, float(qkvg_row[D_OFF + h]), dt_b, a.decay_lower_bound));
    t_gb[r * 4u + 1u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 0u]));
    t_gb[r * 4u + 2u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 1u]));
    t_gb[r * 4u + 3u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 2u]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = 0; r < seg.rows; ++r) {
    const uint row = seg.first + r;
    const float ge = t_gb[r * 4u + 0u];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) st[j] *= ge;
    #pragma clang loop unroll(full)
    for (uint m = 0; m < NH; ++m) {
      const float bm = t_gb[r * 4u + 1u + m];
      const float ik = t_inv[r * 4u + 1u + m];
      const float4 km = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_qk + r * 512u + (1u + m) * 128u + 4u * lane)) * ik;
      const float4 vv = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_v + r * 48u + m * 16u + sg * 4u));
      const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        const float delta = (v_arr[j] - simd_sum(dot(st[j], km))) * bm;
        st[j] = fma(float4(delta), km, st[j]);
      }
    }
    const float iq = t_inv[r * 4u + 0u];
    const float4 qn = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_qk + r * 512u + 4u * lane)) * iq;
    device const bfloat* g_ptr = qkvg + ulong(row) * QKVG_STRIDE + G_OFF + h * DV + v_base + sg * 4u;
    device float* u_dst = gdp_u + ulong(row) * (H_NUM * DV) + h * DV + v_base + sg * 4u;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      const float oj = float(bfloat(simd_sum(dot(st[j], qn))));
      if (lane == 0u) u_dst[j] = oj * nc_silu(float(g_ptr[j]));
    }
  }

  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    *reinterpret_cast<device float4*>(S_head + (v_base + sg * 4u + j) * DK + 4u * lane) = st[j];
  }
}

// 3. Race-free 96-TG o_norm + vectorized conv_head tail shift after nc_gdp_dec4_commit!
[[kernel, max_total_threads_per_threadgroup(64)]] void nc_gdp_onorm_tail(
    device const bfloat* qkvg [[buffer(0)]],
    device const float* gdp_u [[buffer(1)]],
    device const bfloat* o_norm [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const GdpSeg* segs [[buffer(4)]],
    constant GdpState& base [[buffer(5)]],
    constant GdpArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg >> 2;
  const uint tile = tg & 3u;
  const GdpSeg seg = segs[0];
  if (tile == 0u && sg == 0u) {
    for (uint r = 0; r < seg.rows; ++r) {
      const uint row = seg.first + r;
      device const float* ur = gdp_u + ulong(row) * (H_NUM * DV) + h * DV;
      const float u0 = ur[lane], u1 = ur[32u + lane];
      const float rstd = rsqrt(simd_sum(fma(u0, u0, u1 * u1)) / float(DV) + a.eps);
      device bfloat* yr = y + ulong(row) * (H_NUM * DV) + h * DV;
      yr[lane] = bfloat(u0 * rstd * float(o_norm[h * DV + lane]));
      yr[32u + lane] = bfloat(u1 * rstd * float(o_norm[h * DV + 32u + lane]));
    }
  }
  if (t < 44u) {
    const uint lc = tile * 176u + t * 4u;
    uint ch_qkv;
    if (lc < DK) ch_qkv = Q_OFF + h * DK + lc;
    else if (lc < DK + NH * DK) ch_qkv = K_OFF + h * (NH * DK) + (lc - DK);
    else ch_qkv = V_OFF + h * (NH * DV) + (lc - DK - NH * DK);
    device bfloat* conv_head = base.conv + (ulong(seg.slot) * H_NUM + h) * (3u * HEAD_CH);
    uint2 w0 = *reinterpret_cast<device const uint2*>(conv_head + 0u * HEAD_CH + lc);
    uint2 w1 = *reinterpret_cast<device const uint2*>(conv_head + 1u * HEAD_CH + lc);
    uint2 w2 = *reinterpret_cast<device const uint2*>(conv_head + 2u * HEAD_CH + lc);
    for (uint r = 0; r < seg.rows; ++r) {
      w0 = w1; w1 = w2;
      w2 = *reinterpret_cast<device const uint2*>(qkvg + ulong(seg.first + r) * QKVG_STRIDE + ch_qkv);
    }
    *reinterpret_cast<device uint2*>(conv_head + 0u * HEAD_CH + lc) = w0;
    *reinterpret_cast<device uint2*>(conv_head + 1u * HEAD_CH + lc) = w1;
    *reinterpret_cast<device uint2*>(conv_head + 2u * HEAD_CH + lc) = w2;
  }
}

// 4. Register-minimal 4-row-tiled committed fast GDP decode (rows <= 16; y_wv via buf 6 when log_rows MSB set).
[[kernel, max_total_threads_per_threadgroup(512)]] void nc_gdp_dec_fast(
    device const bfloat* qkvg [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    device const GdpSeg* segs [[buffer(2)]],
    constant GdpState& base [[buffer(3)]],
    constant GdpWeights& w [[buffer(4)]],
    constant GdpArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat t_qk[4u * 512u]; // 4096 B
  threadgroup bfloat t_v[4u * 192u];  // 1536 B
  threadgroup float t_u[4u * DV];     // 1024 B
  threadgroup float t_gb[16u];        //   64 B
  threadgroup float t_inv[16u];       //   64 B

  const uint h = tg.x;
  const GdpSeg seg = segs[tg.y];
  const ulong slot = ulong(seg.slot);
  const bool write_wv = (a.log_rows & 0x80000000u) != 0u;
  device float* S_head = base.S + (slot * H_NUM + h) * (DV * DK);
  device bfloat* conv_head = base.conv + (slot * H_NUM + h) * (3u * HEAD_CH);

  float4 st[4];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    st[j] = *reinterpret_cast<device const float4*>(S_head + (sg * 4u + j) * DK + 4u * lane);
  }

  float4 ct0 = 0.0f, ct1 = 0.0f, ct2 = 0.0f, ct3 = 0.0f;
  uint2 u0 = uint2(0), u1 = uint2(0), u2 = uint2(0);
  uint base_lc = 0u, ch_qkv = 0u;
  const bool is_qk = (sg < 4u);
  const bool is_v  = (sg == 4u || (sg == 5u && lane < 16u));
  if (is_qk) {
    base_lc = sg * 128u + lane * 4u;
    ch_qkv = (sg == 0u) ? (Q_OFF + h * DK + lane * 4u)
                        : (K_OFF + h * (NH * DK) + (sg - 1u) * DK + lane * 4u);
    device const bfloat* cwp = (sg == 0u) ? (w.conv_q + (h * DK + lane * 4u) * TAPS)
                                          : (w.conv_k + (h * (NH * DK) + (sg - 1u) * DK + lane * 4u) * TAPS);
    nc_load_conv_taps(cwp, ct0, ct1, ct2, ct3);
    u0 = *reinterpret_cast<device const uint2*>(conv_head + 0u * HEAD_CH + base_lc);
    u1 = *reinterpret_cast<device const uint2*>(conv_head + 1u * HEAD_CH + base_lc);
    u2 = *reinterpret_cast<device const uint2*>(conv_head + 2u * HEAD_CH + base_lc);
  } else if (is_v) {
    const uint vo = ((sg - 4u) * 32u + lane) * 4u;
    base_lc = DK + NH * DK + vo;
    ch_qkv = V_OFF + h * (NH * DV) + vo;
    device const bfloat* cwp = w.conv_v + (h * (NH * DV) + vo) * TAPS;
    nc_load_conv_taps(cwp, ct0, ct1, ct2, ct3);
    u0 = *reinterpret_cast<device const uint2*>(conv_head + 0u * HEAD_CH + base_lc);
    u1 = *reinterpret_cast<device const uint2*>(conv_head + 1u * HEAD_CH + base_lc);
    u2 = *reinterpret_cast<device const uint2*>(conv_head + 2u * HEAD_CH + base_lc);
  }
  const float neg_A = (sg == 6u) ? -precise::exp(float(w.A_log[h])) : 0.0f;
  const float dt_b  = (sg == 6u) ? float(w.dt_bias[h]) : 0.0f;

  for (uint r0 = 0u; r0 < seg.rows; r0 += 4u) {
    const uint nr = min(4u, seg.rows - r0);
    if (is_qk) {
      for (uint r = 0u; r < nr; ++r) {
        const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(seg.first + r0 + r) * QKVG_STRIDE + ch_qkv);
        const float4 a4 = fma(nc_bf16x4(ux), ct3, fma(nc_bf16x4(u2), ct2, fma(nc_bf16x4(u1), ct1, nc_bf16x4(u0) * ct0)));
        const bfloat4 sv = bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w)));
        *reinterpret_cast<threadgroup bfloat4*>(t_qk + r * 512u + base_lc) = sv;
        const float4 sf = float4(sv);
        const float ss = simd_sum(dot(sf, sf));
        if (lane == 0u) t_inv[r * 4u + sg] = rsqrt(ss + 1e-6f) * ((sg == 0u) ? Q_SCALE : 1.0f);
        u0 = u1; u1 = u2; u2 = ux;
      }
    } else if (is_v) {
      const uint vo = base_lc - (DK + NH * DK);
      for (uint r = 0u; r < nr; ++r) {
        const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(seg.first + r0 + r) * QKVG_STRIDE + ch_qkv);
        const float4 a4 = fma(nc_bf16x4(ux), ct3, fma(nc_bf16x4(u2), ct2, fma(nc_bf16x4(u1), ct1, nc_bf16x4(u0) * ct0)));
        *reinterpret_cast<threadgroup bfloat4*>(t_v + r * 192u + vo) =
            bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w)));
        u0 = u1; u1 = u2; u2 = ux;
      }
    } else if (sg == 6u && lane < nr) {
      device const bfloat* qkvg_row = qkvg + ulong(seg.first + r0 + lane) * QKVG_STRIDE;
      t_gb[lane * 4u + 0u] = precise::exp(nc_gdp_log_decay(neg_A, float(qkvg_row[D_OFF + h]), dt_b, a.decay_lower_bound));
      t_gb[lane * 4u + 1u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 0u]));
      t_gb[lane * 4u + 2u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 1u]));
      t_gb[lane * 4u + 3u] = nc_sigmoid(float(qkvg_row[B_OFF + h * NH + 2u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < nr; ++r) {
      const uint row = seg.first + r0 + r;
      const float ge = t_gb[r * 4u + 0u];
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) st[j] *= ge;
      #pragma clang loop unroll(full)
      for (uint m = 0; m < NH; ++m) {
        const float bm = t_gb[r * 4u + 1u + m];
        const float ik = t_inv[r * 4u + 1u + m];
        const float4 km = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_qk + r * 512u + (1u + m) * 128u + 4u * lane)) * ik;
        const float4 vv = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_v + r * 192u + m * DV + sg * 4u));
        const float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
          const float delta = (v_arr[j] - simd_sum(dot(st[j], km))) * bm;
          st[j] = fma(float4(delta), km, st[j]);
        }
      }
      const float iq = t_inv[r * 4u + 0u];
      const float4 qn = float4(*reinterpret_cast<threadgroup const bfloat4*>(t_qk + r * 512u + 4u * lane)) * iq;
      device const bfloat* g_ptr = qkvg + ulong(row) * QKVG_STRIDE + G_OFF + h * DV + sg * 4u;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        const float oj = float(bfloat(simd_sum(dot(st[j], qn))));
        if (lane == 0u) t_u[r * DV + sg * 4u + j] = oj * nc_silu(float(g_ptr[j]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < nr) {
      const uint r = sg, row = seg.first + r0 + r;
      const float u0v = t_u[r * DV + lane], u1v = t_u[r * DV + 32u + lane];
      const float rstd = rsqrt(simd_sum(fma(u0v, u0v, u1v * u1v)) / float(DV) + a.eps);
      const bfloat y0 = bfloat(u0v * rstd * float(w.o_norm[h * DV + lane]));
      const bfloat y1 = bfloat(u1v * rstd * float(w.o_norm[h * DV + 32u + lane]));
      if (write_wv) {
        const uint col0 = h * DV + lane, col1 = h * DV + 32u + lane;
        const uint d8_0 = col0 >> 3, d8_1 = col1 >> 3;
        y[(ulong((d8_0 >> 5) * seg.rows + row) * 32ul + (d8_0 & 31u)) * 8ul + (col0 & 7u)] = y0;
        y[(ulong((d8_1 >> 5) * seg.rows + row) * 32ul + (d8_1 & 31u)) * 8ul + (col1 & 7u)] = y1;
      } else {
        device bfloat* yr = y + ulong(row) * (H_NUM * DV) + h * DV;
        yr[lane] = y0;
        yr[32u + lane] = y1;
      }
    }
    if (r0 + 4u < seg.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (is_qk || is_v) {
    *reinterpret_cast<device uint2*>(conv_head + 0u * HEAD_CH + base_lc) = u0;
    *reinterpret_cast<device uint2*>(conv_head + 1u * HEAD_CH + base_lc) = u1;
    *reinterpret_cast<device uint2*>(conv_head + 2u * HEAD_CH + base_lc) = u2;
  }
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 4; ++j) {
    *reinterpret_cast<device float4*>(S_head + (sg * 4u + j) * DK + 4u * lane) = st[j];
  }
}
