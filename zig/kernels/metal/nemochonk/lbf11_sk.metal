// NemoChonk Intra-TG Split-K LBF11 GEMV (SK=2,3,4), Fused Gate+Down, & Greedy Xf32/WV LMHead (100% bit-exact!).
#include "lbf11_common.h"

// 1. Intra-TG split-K LBF11 GEMV (X_MODE: 0=bf16, 1=f32, 2=wv; flags&1 writes wave-packed bfloat output).
template <typename OutT, int RB, int SK, int X_MODE>
[[kernel, max_total_threads_per_threadgroup(SK * 32)]] void nc_lbf11_sk_gemv_impl(
    device const uchar* Xraw [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device OutT* Y [[buffer(4)]],
    constant Lbf11Args& a [[buffer(5)]],
    uint n [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[SK][RB];
  if (n >= a.N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const uint wv0 = (SK == 3 && n_waves == 3u) ? sg : ((n_waves * sg) / uint(SK));
  const uint wv1 = (SK == 3 && n_waves == 3u) ? (sg + 1u) : ((n_waves * (sg + 1u)) / uint(SK));
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  const uint4 re4 = row_esc[n];
  uint esc_cur = (SK == 2) ? ((sg == 0u) ? re4.x : re4.z) : re4[sg];

  const ulong xs4 = ulong(a.x_stride >> 3);
  const ulong xsf = ulong(a.x_stride >> 2);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(Xraw);
  device const float4* Xf = reinterpret_cast<device const float4*>(Xraw);

  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint wv = wv0; wv < wv1; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wp = dp + ulong(wv) * LBF11_WAVE_BYTES;
    const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
    const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
    const uint4 wv4 = nc_lbf11_unpack8(sm2, bits24, esc, esc_cur, a.base_pair);
    if (b < blocks) {
      const float4 w0 = nc_bf16x4(wv4.xy), w1 = nc_bf16x4(wv4.zw);
      if constexpr (X_MODE == 1) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < RB; ++r) {
          const uint rr = min(uint(r), a.rows - 1u);
          const ulong xb = ulong(rr) * xsf + b * 2u;
          acc[r] += dot(Xf[xb], w0) + dot(Xf[xb + 1u], w1);
        }
      } else if constexpr (X_MODE == 2) {
        device const uint4* xw = X4 + ulong(wv * a.rows) * 32ul + lane;
        #pragma clang loop unroll(full)
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = xw[min(uint(r), a.rows - 1u) * 32u];
          acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
        }
      } else {
        #pragma clang loop unroll(full)
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = X4[ulong(min(uint(r), a.rows - 1u)) * xs4 + b];
          acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
        }
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u) part[sg][r] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < a.rows && lane < uint(RB)) {
    float tot = part[0][lane];
    #pragma clang loop unroll(full)
    for (int s = 1; s < SK; ++s) tot += part[s][lane];
    if (a.clamp_scale > 0.0f) tot = nc_clamped_relu2(tot, a.clamp_scale);
    if ((a.flags & 1u) != 0u) {
      const uint d8 = n >> 3, sub = n & 7u, wv = d8 >> 5, ln = d8 & 31u;
      Y[(ulong(wv * a.rows + lane) * 32ul + ln) * 8ul + sub] = OutT(tot);
    } else {
      Y[ulong(lane) * a.y_stride + n] = OutT(tot);
    }
  }
}

#define NC_SK_BF16(SK, XM, MN, RB) \
  template [[host_name("nc_lbf11_sk" #SK "_" #MN "_bf16_r" #RB)]] kernel void nc_lbf11_sk_gemv_impl<bfloat, RB, SK, XM>( \
      device const uchar*, device const uchar*, device const uchar*, device const uint4*, device bfloat*, \
      constant Lbf11Args&, uint, uint, uint);

// SK=2: qkvg, wo, dsa_qkv, dense_w1, shared_w1 (r=1..16)
NC_SK_BF16(2, 0, bf, 1) NC_SK_BF16(2, 0, bf, 2) NC_SK_BF16(2, 0, bf, 3) NC_SK_BF16(2, 0, bf, 4) NC_SK_BF16(2, 0, bf, 5)
NC_SK_BF16(2, 0, bf, 8) NC_SK_BF16(2, 0, bf, 12) NC_SK_BF16(2, 0, bf, 16)
NC_SK_BF16(2, 1, xf, 1) NC_SK_BF16(2, 1, xf, 2) NC_SK_BF16(2, 1, xf, 3) NC_SK_BF16(2, 1, xf, 4) NC_SK_BF16(2, 1, xf, 5)
NC_SK_BF16(2, 2, wv, 8) NC_SK_BF16(2, 2, wv, 12) NC_SK_BF16(2, 2, wv, 16)

// SK=3: up_proj (K=768, nw=3 -> 3 SGs x 1 wave = 3,072 TGs!)
NC_SK_BF16(3, 0, bf, 1) NC_SK_BF16(3, 0, bf, 2) NC_SK_BF16(3, 0, bf, 3) NC_SK_BF16(3, 0, bf, 4) NC_SK_BF16(3, 0, bf, 5)
NC_SK_BF16(3, 0, bf, 8) NC_SK_BF16(3, 0, bf, 12) NC_SK_BF16(3, 0, bf, 16)

// SK=4: shared_w2, dsa_wo, dense_w2 (r=1..16)
NC_SK_BF16(4, 0, bf, 1) NC_SK_BF16(4, 0, bf, 2) NC_SK_BF16(4, 0, bf, 3) NC_SK_BF16(4, 0, bf, 4) NC_SK_BF16(4, 0, bf, 5)
NC_SK_BF16(4, 0, bf, 8) NC_SK_BF16(4, 0, bf, 12) NC_SK_BF16(4, 0, bf, 16)
NC_SK_BF16(4, 1, xf, 1) NC_SK_BF16(4, 1, xf, 2) NC_SK_BF16(4, 1, xf, 3) NC_SK_BF16(4, 1, xf, 4) NC_SK_BF16(4, 1, xf, 5)
NC_SK_BF16(4, 2, wv, 8) NC_SK_BF16(4, 2, wv, 12) NC_SK_BF16(4, 2, wv, 16)

// 2. INTRA-TG SPLIT-K=4 FUSED GATE[512] + DOWN_PROJ[768]: Grid (1280, 1, 1), TG (128, 1, 1) (-20% vs 320 TGs!)
template <int RB, int X_MODE>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_sk4_gate_down_impl(
    device const uchar* Xraw [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device float* Y_gate [[buffer(4)]],
    device bfloat* Y_down [[buffer(5)]],
    constant Lbf11GateDownArgs& a [[buffer(6)]],
    uint n [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4][RB];
  const uint total_N = a.N_gate + a.N_down;
  if (n >= total_N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const uint wv0 = (n_waves * sg) >> 2;
  const uint wv1 = (n_waves * (sg + 1u)) >> 2;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  uint esc_cur = row_esc[n][sg];
  const ulong xs4 = ulong(blocks);
  const ulong xsf = ulong(a.K >> 2);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(Xraw);
  device const float4* Xf = reinterpret_cast<device const float4*>(Xraw);

  float acc[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

  for (uint wv = wv0; wv < wv1; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wp = dp + ulong(wv) * LBF11_WAVE_BYTES;
    const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
    const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
    const uint4 wv4 = nc_lbf11_unpack8(sm2, bits24, esc, esc_cur, a.base_pair);
    if (b < blocks) {
      const float4 w0 = nc_bf16x4(wv4.xy), w1 = nc_bf16x4(wv4.zw);
      if constexpr (X_MODE == 1) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < RB; ++r) {
          const ulong xb = ulong(min(uint(r), a.rows - 1u)) * xsf + b * 2u;
          acc[r] += dot(Xf[xb], w0) + dot(Xf[xb + 1u], w1);
        }
      } else if constexpr (X_MODE == 2) {
        device const uint4* xw = X4 + ulong(wv * a.rows) * 32ul + lane;
        #pragma clang loop unroll(full)
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = xw[min(uint(r), a.rows - 1u) * 32u];
          acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
        }
      } else {
        #pragma clang loop unroll(full)
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = X4[ulong(min(uint(r), a.rows - 1u)) * xs4 + b];
          acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
        }
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u) part[sg][r] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < a.rows && lane < uint(RB)) {
    const float tot = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]);
    if (n < a.N_gate) Y_gate[ulong(lane) * a.N_gate + n] = tot;
    else Y_down[ulong(lane) * a.N_down + (n - a.N_gate)] = bfloat(tot);
  }
}

#define NC_SK4_GD(XM, MN, RB) \
  template [[host_name("nc_lbf11_sk4_gd_" #MN "_r" #RB)]] kernel void nc_lbf11_sk4_gate_down_impl<RB, XM>( \
      device const uchar*, device const uchar*, device const uchar*, device const uint4*, \
      device float*, device bfloat*, constant Lbf11GateDownArgs&, uint, uint, uint);
NC_SK4_GD(0, bf, 1) NC_SK4_GD(0, bf, 2) NC_SK4_GD(0, bf, 3) NC_SK4_GD(0, bf, 4) NC_SK4_GD(0, bf, 5)
NC_SK4_GD(0, bf, 8) NC_SK4_GD(0, bf, 12) NC_SK4_GD(0, bf, 16)
NC_SK4_GD(1, xf, 1) NC_SK4_GD(1, xf, 2) NC_SK4_GD(1, xf, 3) NC_SK4_GD(1, xf, 4) NC_SK4_GD(1, xf, 5)
NC_SK4_GD(2, wv, 8) NC_SK4_GD(2, wv, 12) NC_SK4_GD(2, wv, 16)

// 3. GREEDY FAST-PATH LBF11 LMHEAD + ARGMAX (ZERO Gumbel regs! bf/xf for r<=5, 2-row/SG WV for r=8,12!)
template <int RB, int X_MODE, int ROWS_PER_SG>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_lmh_greedy_impl(
    device const uchar* Xraw [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device uint2* parts [[buffer(4)]],
    constant Lbf11Args& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[RB][4];
  threadgroup uint sg_id[RB][4];
  const uint chunk = (a.N + ntg - 1u) / ntg;
  const uint lo_n = tg * chunk, hi_n = min(a.N, lo_n + chunk);
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  const ulong xs4 = ulong(a.x_stride >> 3), xsf = ulong(a.x_stride >> 2);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(Xraw);
  device const float4* Xf = reinterpret_cast<device const float4*>(Xraw);

  float bv[RB]; uint bi[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) { bv[r] = -INFINITY; bi[r] = 0xFFFFFFFFu; }

  if constexpr (ROWS_PER_SG == 1) {
    for (uint n = lo_n + sg; n < hi_n; n += 4u) {
      uint esc_cur = row_esc[n].x;
      device const uchar* dp = data + ulong(n) * row_stride;
      float acc[RB];
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
      for (uint wv = 0u; wv < n_waves; ++wv) {
        const uint b = wv * 32u + lane;
        device const uchar* wp = dp + ulong(wv) * LBF11_WAVE_BYTES;
        const uint2 sm2 = reinterpret_cast<device const uint2*>(wp)[lane];
        const uint bits24 = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
        const uint4 wv4 = nc_lbf11_unpack8(sm2, bits24, esc, esc_cur, a.base_pair);
        if (b < blocks) {
          const float4 w0 = nc_bf16x4(wv4.xy), w1 = nc_bf16x4(wv4.zw);
          if constexpr (X_MODE == 1) {
            #pragma clang loop unroll(full)
            for (int r = 0; r < RB; ++r) {
              const ulong xb = ulong(min(uint(r), a.rows - 1u)) * xsf + b * 2u;
              acc[r] += dot(Xf[xb], w0) + dot(Xf[xb + 1u], w1);
            }
          } else if constexpr (X_MODE == 2) {
            device const uint4* xw = X4 + ulong(wv * a.rows) * 32ul + lane;
            #pragma clang loop unroll(full)
            for (int r = 0; r < RB; ++r) {
              const uint4 xv = xw[min(uint(r), a.rows - 1u) * 32u];
              acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
            }
          } else {
            #pragma clang loop unroll(full)
            for (int r = 0; r < RB; ++r) {
              const uint4 xv = X4[ulong(min(uint(r), a.rows - 1u)) * xs4 + b];
              acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
            }
          }
        }
      }
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u && (v > bv[r] || (v == bv[r] && n < bi[r]))) { bv[r] = v; bi[r] = n; }
      }
    }
  } else {
    for (uint n0 = lo_n + sg * 2u; n0 < hi_n; n0 += 8u) {
      const uint n1 = n0 + 1u;
      const bool has1 = (n1 < hi_n);
      uint ec0 = row_esc[n0].x, ec1 = row_esc[has1 ? n1 : n0].x;
      device const uchar* dp0 = data + ulong(n0) * row_stride;
      device const uchar* dp1 = data + ulong(has1 ? n1 : n0) * row_stride;
      float a0[RB], a1[RB];
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
      for (uint wv = 0u; wv < n_waves; ++wv) {
        const uint b = wv * 32u + lane;
        device const uchar* wp0 = dp0 + ulong(wv) * LBF11_WAVE_BYTES;
        device const uchar* wp1 = dp1 + ulong(wv) * LBF11_WAVE_BYTES;
        const uint2 sm0 = reinterpret_cast<device const uint2*>(wp0)[lane];
        const uint b24_0 = uint(reinterpret_cast<device const ushort*>(wp0 + 256u)[lane]) | (uint(wp0[320u + lane]) << 16);
        const uint2 sm1 = reinterpret_cast<device const uint2*>(wp1)[lane];
        const uint b24_1 = uint(reinterpret_cast<device const ushort*>(wp1 + 256u)[lane]) | (uint(wp1[320u + lane]) << 16);
        const uint4 wv0 = nc_lbf11_unpack8(sm0, b24_0, esc, ec0, a.base_pair);
        const uint4 wv1 = nc_lbf11_unpack8(sm1, b24_1, esc, ec1, a.base_pair);
        if (b < blocks) {
          const float4 u0 = nc_bf16x4(wv0.xy), u1 = nc_bf16x4(wv0.zw);
          const float4 v0 = nc_bf16x4(wv1.xy), v1 = nc_bf16x4(wv1.zw);
          device const uint4* xw = X4 + ulong(wv * a.rows) * 32ul + lane;
          #pragma clang loop unroll(full)
          for (int r = 0; r < RB; ++r) {
            const uint4 xv = xw[min(uint(r), a.rows - 1u) * 32u];
            const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
            a0[r] += dot(x0, u0) + dot(x1, u1);
            a1[r] += dot(x0, v0) + dot(x1, v1);
          }
        }
      }
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const float v0 = simd_sum(a0[r]), v1 = simd_sum(a1[r]);
        if (lane == 0u) {
          if (v0 > bv[r] || (v0 == bv[r] && n0 < bi[r])) { bv[r] = v0; bi[r] = n0; }
          if (has1 && (v1 > bv[r] || (v1 == bv[r] && n1 < bi[r]))) { bv[r] = v1; bi[r] = n1; }
        }
      }
    }
  }
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) { sg_val[r][sg] = bv[r]; sg_id[r][sg] = bi[r]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < a.rows && lane < uint(RB)) {
    float v = -INFINITY; uint id = 0xFFFFFFFFu;
    for (uint g = 0; g < 4u; ++g) {
      if (sg_val[lane][g] > v || (sg_val[lane][g] == v && sg_id[lane][g] < id)) {
        v = sg_val[lane][g]; id = sg_id[lane][g];
      }
    }
    parts[ulong(lane) * ntg + tg] = uint2(as_type<uint>(v), id);
  }
}

#define NC_LMH_G(XM, R2, MN, RB) \
  template [[host_name("nc_lbf11_lmh_g_" #MN "_r" #RB)]] kernel void nc_lbf11_lmh_greedy_impl<RB, XM, R2>( \
      device const uchar*, device const uchar*, device const uchar*, device const uint4*, device uint2*, \
      constant Lbf11Args&, uint, uint, uint, uint);
NC_LMH_G(0, 1, bf, 1) NC_LMH_G(0, 1, bf, 2) NC_LMH_G(0, 1, bf, 3) NC_LMH_G(0, 1, bf, 4) NC_LMH_G(0, 1, bf, 5)
NC_LMH_G(1, 1, xf, 1) NC_LMH_G(1, 1, xf, 2) NC_LMH_G(1, 1, xf, 3) NC_LMH_G(1, 1, xf, 4) NC_LMH_G(1, 1, xf, 5)
NC_LMH_G(2, 2, wv, 8) NC_LMH_G(2, 2, wv, 12) NC_LMH_G(2, 1, wv, 16)

// 5. 2-OUTPUT-ROW/TG SPLIT-K WV GEMV (halves X loads vs sk2/sk4 for r=6..16, 0-ULP identical K-order!).
template <int RB, int SK>
[[kernel, max_total_threads_per_threadgroup(SK * 32)]] void nc_lbf11_sk_wv_2r_impl(
    device const uchar* Xraw [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant Lbf11Args& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part0[SK][RB], part1[SK][RB];
  const uint n0 = tg * 2u;
  if (n0 >= a.N) return;
  const uint n1 = n0 + 1u;
  const bool has1 = (n1 < a.N);
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const uint wv0 = (n_waves * sg) / uint(SK);
  const uint wv1 = (n_waves * (sg + 1u)) / uint(SK);
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  device const uchar* dp0 = data + ulong(n0) * row_stride;
  device const uchar* dp1 = data + ulong(has1 ? n1 : n0) * row_stride;
  const uint4 re0 = row_esc[n0], re1 = row_esc[has1 ? n1 : n0];
  uint ec0 = (SK == 2) ? ((sg == 0u) ? re0.x : re0.z) : re0[sg];
  uint ec1 = (SK == 2) ? ((sg == 0u) ? re1.x : re1.z) : re1[sg];
  device const uint4* X4 = reinterpret_cast<device const uint4*>(Xraw);

  float a0[RB], a1[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }

  for (uint wv = wv0; wv < wv1; ++wv) {
    const uint b = wv * 32u + lane;
    device const uchar* wp0 = dp0 + ulong(wv) * LBF11_WAVE_BYTES;
    device const uchar* wp1 = dp1 + ulong(wv) * LBF11_WAVE_BYTES;
    const uint2 sm0 = reinterpret_cast<device const uint2*>(wp0)[lane];
    const uint b24_0 = uint(reinterpret_cast<device const ushort*>(wp0 + 256u)[lane]) | (uint(wp0[320u + lane]) << 16);
    const uint2 sm1 = reinterpret_cast<device const uint2*>(wp1)[lane];
    const uint b24_1 = uint(reinterpret_cast<device const ushort*>(wp1 + 256u)[lane]) | (uint(wp1[320u + lane]) << 16);
    const uint4 wv0_4 = nc_lbf11_unpack8(sm0, b24_0, esc, ec0, a.base_pair);
    const uint4 wv1_4 = nc_lbf11_unpack8(sm1, b24_1, esc, ec1, a.base_pair);
    if (b < blocks) {
      const float4 u0 = nc_bf16x4(wv0_4.xy), u1 = nc_bf16x4(wv0_4.zw);
      const float4 v0 = nc_bf16x4(wv1_4.xy), v1 = nc_bf16x4(wv1_4.zw);
      device const uint4* xw = X4 + ulong(wv * a.rows) * 32ul + lane;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xw[min(uint(r), a.rows - 1u) * 32u];
        const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
        a0[r] += dot(x0, u0) + dot(x1, u1);
        a1[r] += dot(x0, v0) + dot(x1, v1);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v0 = simd_sum(a0[r]), v1 = simd_sum(a1[r]);
    if (lane == 0u) { part0[sg][r] = v0; part1[sg][r] = v1; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < a.rows && lane < uint(RB)) {
    float t0 = part0[0][lane], t1 = part1[0][lane];
    #pragma clang loop unroll(full)
    for (int s = 1; s < SK; ++s) { t0 += part0[s][lane]; t1 += part1[s][lane]; }
    if (a.clamp_scale > 0.0f) { t0 = nc_clamped_relu2(t0, a.clamp_scale); t1 = nc_clamped_relu2(t1, a.clamp_scale); }
    if ((a.flags & 1u) != 0u) {
      const uint d8_0 = n0 >> 3, sub0 = n0 & 7u, w0 = d8_0 >> 5, ln0 = d8_0 & 31u;
      Y[(ulong(w0 * a.rows + lane) * 32ul + ln0) * 8ul + sub0] = bfloat(t0);
      if (has1) {
        const uint d8_1 = n1 >> 3, sub1 = n1 & 7u, w1 = d8_1 >> 5, ln1 = d8_1 & 31u;
        Y[(ulong(w1 * a.rows + lane) * 32ul + ln1) * 8ul + sub1] = bfloat(t1);
      }
    } else {
      Y[ulong(lane) * a.y_stride + n0] = bfloat(t0);
      if (has1) Y[ulong(lane) * a.y_stride + n1] = bfloat(t1);
    }
  }
}

#define NC_SK_WV_2R(SK, RB)   template [[host_name("nc_lbf11_sk" #SK "_wv_2r_bf16_r" #RB)]] kernel void nc_lbf11_sk_wv_2r_impl<RB, SK>(       device const uchar*, device const uchar*, device const uchar*, device const uint4*, device bfloat*,       constant Lbf11Args&, uint, uint, uint);
NC_SK_WV_2R(2, 8) NC_SK_WV_2R(2, 12) NC_SK_WV_2R(2, 16)
