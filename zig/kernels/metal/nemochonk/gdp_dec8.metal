// NemoChonk 192-TG (8-tile/head) 100% Bit-Exact Committed GDP Decode + 2D o_norm + Fused LBF11 GWO+o_norm!
#include "gdp_common.h"
#include "lbf11_common.h"

// 1. 192-TG (24h x 8t, 128th) 4-row exact 3-Householder GDP decode -> wave-packed gdp_u_wv + head_ss.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_gdp_dec8_wv(
    device const bfloat* qkvg [[buffer(0)]],
    device float* gdp_u_wv [[buffer(1)]],
    device float* head_ss [[buffer(2)]],
    device const GdpSeg* segs [[buffer(3)]],
    constant GdpState& base [[buffer(4)]],
    constant GdpWeights& w [[buffer(5)]],
    constant GdpArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)a;
  const uint h = tg >> 3;
  const uint tile = tg & 7u;
  const uint j_base = tile * 8u + sg * 2u;
  const uint wv_id = h >> 2;
  const uint ln_id = ((h & 3u) << 3) | tile;
  const GdpSeg seg = segs[0];
  const ulong slot = ulong(seg.slot);

  threadgroup float t_qk[4u * 512u];
  threadgroup float t_v[4u * 24u];
  threadgroup float t_gb[16u];
  threadgroup float t_u[4u * 8u];

  device float* S_head = base.S + (slot * H_NUM + h) * (DV * DK);
  device bfloat* conv_head = base.conv + (slot * H_NUM + h) * (3u * HEAD_CH);

  float4 st0 = *reinterpret_cast<device const float4*>(S_head + (j_base + 0u) * DK + 4u * lane);
  float4 st1 = *reinterpret_cast<device const float4*>(S_head + (j_base + 1u) * DK + 4u * lane);

  const uint base_lc = sg * 128u + lane * 4u;
  const uint ch_qk = (sg == 0u) ? (Q_OFF + h * DK + lane * 4u)
                                : (K_OFF + h * (NH * DK) + (sg - 1u) * DK + lane * 4u);
  device const bfloat* cwp_qk = (sg == 0u) ? (w.conv_q + (h * DK + lane * 4u) * TAPS)
                                           : (w.conv_k + (h * (NH * DK) + (sg - 1u) * DK + lane * 4u) * TAPS);
  float4 ct0, ct1, ct2, ct3;
  nc_load_conv_taps(cwp_qk, ct0, ct1, ct2, ct3);
  uint2 u0 = *reinterpret_cast<device const uint2*>(conv_head + 0u * HEAD_CH + base_lc);
  uint2 u1 = *reinterpret_cast<device const uint2*>(conv_head + 1u * HEAD_CH + base_lc);
  uint2 u2 = *reinterpret_cast<device const uint2*>(conv_head + 2u * HEAD_CH + base_lc);

  const uint v_m = lane >> 3, v_d = lane & 7u;
  const bool is_v_lane = (sg == 0u && lane < 24u);
  const uint v_off_h = v_m * DV + tile * 8u + v_d;
  const uint v_lc = (DK + NH * DK) + v_off_h;
  const uint v_ch = V_OFF + h * (NH * DV) + v_off_h;
  float4 vt = float4(0.0f);
  bfloat vu0 = bfloat(0), vu1 = bfloat(0), vu2 = bfloat(0);
  if (is_v_lane) {
    vt = nc_load_bf16x4(w.conv_v + (h * (NH * DV) + v_off_h) * TAPS);
    vu0 = conv_head[0u * HEAD_CH + v_lc];
    vu1 = conv_head[1u * HEAD_CH + v_lc];
    vu2 = conv_head[2u * HEAD_CH + v_lc];
  }
  const float neg_A = (sg == 1u && lane == 0u) ? -precise::exp(float(w.A_log[h])) : 0.0f;
  const float dt_b = (sg == 1u && lane == 0u) ? float(w.dt_bias[h]) : 0.0f;

  for (uint r0 = 0u; r0 < seg.rows; r0 += 4u) {
    const uint nr = min(4u, seg.rows - r0);
    for (uint r = 0u; r < nr; ++r) {
      const uint row = seg.first + r0 + r;
      const uint2 ux = *reinterpret_cast<device const uint2*>(qkvg + ulong(row) * QKVG_STRIDE + ch_qk);
      const float4 a4 = fma(nc_bf16x4(ux), ct3, fma(nc_bf16x4(u2), ct2, fma(nc_bf16x4(u1), ct1, nc_bf16x4(u0) * ct0)));
      const float4 sf = float4(bfloat4(bfloat(nc_silu(a4.x)), bfloat(nc_silu(a4.y)), bfloat(nc_silu(a4.z)), bfloat(nc_silu(a4.w))));
      const float inv = rsqrt(simd_sum(dot(sf, sf)) + 1e-6f) * ((sg == 0u) ? Q_SCALE : 1.0f);
      *reinterpret_cast<threadgroup float4*>(t_qk + r * 512u + base_lc) = sf * inv;
      u0 = u1; u1 = u2; u2 = ux;

      if (is_v_lane) {
        const bfloat vx = qkvg[ulong(row) * QKVG_STRIDE + v_ch];
        const float va = fma(float(vx), vt.w, fma(float(vu2), vt.z, fma(float(vu1), vt.y, float(vu0) * vt.x)));
        t_v[r * 24u + lane] = float(bfloat(nc_silu(va)));
        vu0 = vu1; vu1 = vu2; vu2 = vx;
      }
      if (sg == 1u && lane == 0u) {
        device const bfloat* qr = qkvg + ulong(row) * QKVG_STRIDE;
        t_gb[r * 4u + 0u] = precise::exp(neg_A * nc_softplus(float(qr[D_OFF + h]) + dt_b));
        t_gb[r * 4u + 1u] = nc_sigmoid(float(qr[B_OFF + h * NH + 0u]));
        t_gb[r * 4u + 2u] = nc_sigmoid(float(qr[B_OFF + h * NH + 1u]));
        t_gb[r * 4u + 3u] = nc_sigmoid(float(qr[B_OFF + h * NH + 2u]));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < nr; ++r) {
      const uint row = seg.first + r0 + r;
      const float ge = t_gb[r * 4u + 0u];
      st0 *= ge; st1 *= ge;
      #pragma clang loop unroll(full)
      for (uint m = 0; m < NH; ++m) {
        const float bm = t_gb[r * 4u + 1u + m];
        const float4 km = *reinterpret_cast<threadgroup const float4*>(t_qk + r * 512u + (1u + m) * 128u + 4u * lane);
        const float v0 = t_v[r * 24u + m * 8u + sg * 2u + 0u];
        const float v1 = t_v[r * 24u + m * 8u + sg * 2u + 1u];
        st0 = fma(float4((v0 - simd_sum(dot(st0, km))) * bm), km, st0);
        st1 = fma(float4((v1 - simd_sum(dot(st1, km))) * bm), km, st1);
      }
      const float4 qn = *reinterpret_cast<threadgroup const float4*>(t_qk + r * 512u + 4u * lane);
      device const bfloat* gp = qkvg + ulong(row) * QKVG_STRIDE + G_OFF + h * DV + j_base;
      const float o0 = float(bfloat(simd_sum(dot(st0, qn)))) * nc_silu(float(gp[0]));
      const float o1 = float(bfloat(simd_sum(dot(st1, qn)))) * nc_silu(float(gp[1]));
      if (lane == 0u) {
        t_u[r * 8u + sg * 2u + 0u] = o0;
        t_u[r * 8u + sg * 2u + 1u] = o1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < nr) {
      const uint r = lane, row = seg.first + r0 + r;
      const float4 u0v = *reinterpret_cast<threadgroup const float4*>(t_u + r * 8u + 0u);
      const float4 u1v = *reinterpret_cast<threadgroup const float4*>(t_u + r * 8u + 4u);
      const ulong dst = (ulong(wv_id * seg.rows + row) * 32ul + ln_id) * 2ul;
      reinterpret_cast<device float4*>(gdp_u_wv)[dst + 0ul] = u0v;
      reinterpret_cast<device float4*>(gdp_u_wv)[dst + 1ul] = u1v;
      head_ss[(ulong(row) * H_NUM + h) * 8ul + tile] = dot(u0v, u0v) + dot(u1v, u1v);
    }
    if (r0 + 4u < seg.rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tile == 0u) {
    *reinterpret_cast<device uint2*>(conv_head + 0u * HEAD_CH + base_lc) = u0;
    *reinterpret_cast<device uint2*>(conv_head + 1u * HEAD_CH + base_lc) = u1;
    *reinterpret_cast<device uint2*>(conv_head + 2u * HEAD_CH + base_lc) = u2;
  }
  if (is_v_lane) {
    conv_head[0u * HEAD_CH + v_lc] = vu0;
    conv_head[1u * HEAD_CH + v_lc] = vu1;
    conv_head[2u * HEAD_CH + v_lc] = vu2;
  }
  *reinterpret_cast<device float4*>(S_head + (j_base + 0u) * DK + 4u * lane) = st0;
  *reinterpret_cast<device float4*>(S_head + (j_base + 1u) * DK + 4u * lane) = st1;
}

// 2. Ultra-fast 2D o_norm (grid = (24, rows, 1), TG = 64): reads SLC-hot gdp_u_wv + head_ss -> writes gdp_y (bf or wv)!
[[kernel, max_total_threads_per_threadgroup(64)]] void nc_gdp_onorm_2d(
    device const float* gdp_u_wv [[buffer(0)]],
    device const float* head_ss [[buffer(1)]],
    device const bfloat* o_norm [[buffer(2)]],
    device bfloat* gdp_y [[buffer(3)]],
    constant GdpArgs& a [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint2 ngrid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint h = gid.x, r = gid.y, rows = ngrid.y;
  const uint wv_id = h >> 2;
  const uint tile = tid >> 3, sub = tid & 7u;
  const uint ln_id = ((h & 3u) << 3) | tile;
  device const float4* SS4 = reinterpret_cast<device const float4*>(head_ss);
  const ulong hi = ulong(r) * H_NUM + h;
  const float4 s0 = SS4[hi * 2ul], s1 = SS4[hi * 2ul + 1ul];
  const float ss = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
  const float rstd = rsqrt(ss * (1.0f / float(DV)) + a.eps);
  const ulong src = (ulong(wv_id * rows + r) * 32ul + ln_id) * 8ul + sub;
  const bfloat yv = bfloat(gdp_u_wv[src] * (rstd * float(o_norm[h * DV + tid])));
  if ((a.log_rows & 1u) != 0u) gdp_y[src] = yv;
  else gdp_y[ulong(r) * (H_NUM * DV) + h * DV + tid] = yv;
}

// 3. Fused SK=2 LBF11 GWO + exact o_norm for r=1,2 (ZERO onorm dispatch, ZERO extra barrier!)
template <int RB>
[[kernel, max_total_threads_per_threadgroup(64)]] void nc_lbf11_gwo_onorm_wv_impl(
    device const float* gdp_u_wv [[buffer(0)]],
    device const float* head_ss [[buffer(1)]],
    device const bfloat* o_norm [[buffer(2)]],
    device const uchar* data [[buffer(3)]],
    device const uchar* esc [[buffer(4)]],
    device const uint4* row_esc [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant Lbf11Args& a [[buffer(7)]],
    uint n [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2][RB];
  if (n >= a.N) return;
  const uint wv0 = sg * 3u, wv1 = wv0 + 3u;
  const ulong row_stride = 6ul * LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  const uint4 re4 = row_esc[n];
  uint esc_cur = (sg == 0u) ? re4.x : re4.z;
  device const float4* U4 = reinterpret_cast<device const float4*>(gdp_u_wv);
  device const float4* SS4 = reinterpret_cast<device const float4*>(head_ss);
  device const uint4* ON4 = reinterpret_cast<device const uint4*>(o_norm);
  const float eps = a.clamp_scale;
  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint wv = wv0; wv < wv1; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wp = dp + ulong(wv) * LBF11_WAVE_BYTES;
    const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
    const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
    const uint4 wv4 = nc_lbf11_unpack8(sm2, bits24, esc, esc_cur, a.base_pair);
    const float4 w0 = nc_bf16x4(wv4.xy), w1 = nc_bf16x4(wv4.zw);
    const uint4 on_v = ON4[b];
    const float4 on0 = nc_bf16x4(on_v.xy), on1 = nc_bf16x4(on_v.zw);
    device const float4* uw = U4 + (ulong(wv * a.rows) * 32ul + lane) * 2ul;
    const uint h_head = (wv << 2) + (lane >> 3);
    const uint src_ln = lane & ~7u;
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      const uint rr = min(uint(r), a.rows - 1u);
      float rstd = 0.0f;
      if ((lane & 7u) == 0u) {
        const ulong hi = ulong(rr) * (a.K / DV) + h_head;
        const float4 s0 = SS4[hi * 2ul], s1 = SS4[hi * 2ul + 1ul];
        rstd = rsqrt((((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w))) * (1.0f / float(DV)) + eps);
      }
      rstd = simd_shuffle(rstd, src_ln);
      const ulong uo = ulong(rr) * 64ul;
      const float4 x0 = float4(bfloat4(uw[uo + 0ul] * (rstd * on0)));
      const float4 x1 = float4(bfloat4(uw[uo + 1ul] * (rstd * on1)));
      acc[r] += dot(x0, w0) + dot(x1, w1);
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u) part[sg][r] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < a.rows && lane < uint(RB)) {
    Y[ulong(lane) * a.y_stride + n] = bfloat(part[0][lane] + part[1][lane]);
  }
}

template [[host_name("nc_lbf11_gwo_onorm_wv_r1")]] kernel void nc_lbf11_gwo_onorm_wv_impl<1>(
    device const float*, device const float*, device const bfloat*, device const uchar*,
    device const uchar*, device const uint4*, device bfloat*, constant Lbf11Args&, uint, uint, uint);
template [[host_name("nc_lbf11_gwo_onorm_wv_r2")]] kernel void nc_lbf11_gwo_onorm_wv_impl<2>(
    device const float*, device const float*, device const bfloat*, device const uchar*,
    device const uchar*, device const uint4*, device bfloat*, constant Lbf11Args&, uint, uint, uint);
