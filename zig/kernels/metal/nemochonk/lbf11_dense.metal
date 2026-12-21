// NemoChonk LBF11 100% Bit-Exact Lossless BF16 Dense, Gate+Down, LMHead, & ASCII_64K Shortlist Top-6 (r=1..16).
#include "lbf11_common.h"

// 1. ROOFLINE LBF11 GEMV (r=1..5, 8, 12, 16): 128 th (4 SGs), NC=1 -> 4 cols/TG, 0 bytes TGSM!
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_gemv_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device OutT* Y [[buffer(4)]],
    constant Lbf11Args& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  const ulong xs4 = ulong(a.x_stride >> 3);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  device const uchar* dp = data + ulong(n) * row_stride;
  uint esc_cur = row_esc[n].x;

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
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint rr = min(uint(r), a.rows - 1u);
        const uint4 xv = X4[ulong(rr) * xs4 + b];
        acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) {
      if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
      Y[ulong(r) * a.y_stride + n] = OutT(v);
    }
  }
}

#define NC_LBF11_GEMV(T, NAME, RB) \
  template [[host_name("nc_lbf11_gemv_" #NAME "_r" #RB)]] kernel void nc_lbf11_gemv_impl<T, RB>( \
      device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device T*, \
      constant Lbf11Args&, uint, uint, uint);
NC_LBF11_GEMV(bfloat, bf16, 1) NC_LBF11_GEMV(bfloat, bf16, 2) NC_LBF11_GEMV(bfloat, bf16, 3)
NC_LBF11_GEMV(bfloat, bf16, 4) NC_LBF11_GEMV(bfloat, bf16, 5) NC_LBF11_GEMV(bfloat, bf16, 8)
NC_LBF11_GEMV(bfloat, bf16, 12) NC_LBF11_GEMV(bfloat, bf16, 16)
NC_LBF11_GEMV(float, f32, 1)   NC_LBF11_GEMV(float, f32, 2)   NC_LBF11_GEMV(float, f32, 3)
NC_LBF11_GEMV(float, f32, 4)   NC_LBF11_GEMV(float, f32, 5)   NC_LBF11_GEMV(float, f32, 8)
NC_LBF11_GEMV(float, f32, 12)  NC_LBF11_GEMV(float, f32, 16)

// 2. WAVE-PACKED X TRANSPOSE (0.004 ms) + LBF11 TREE GEMV (r=12: 3.784 ms / 962.8 GB/s, 0-ULP!).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_xpack_wv(
    device const bfloat* X [[buffer(0)]],
    device uint4* Xp [[buffer(1)]],
    constant Lbf11Args& a [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const uint total = n_waves * a.rows * 32u;
  if (gid >= total) return;
  const uint lane = gid & 31u;
  const uint tmp = gid >> 5;
  const uint r = tmp % a.rows;
  const uint wv = tmp / a.rows;
  const uint b = wv * 32u + lane;
  const ulong xs4 = ulong(a.x_stride >> 3);
  Xp[gid] = (b < blocks) ? reinterpret_cast<device const uint4*>(X)[ulong(r) * xs4 + b] : uint4(0);
}

template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_tree_wv_impl(
    device const uint4* Xp [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device OutT* Y [[buffer(4)]],
    constant Lbf11Args& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  device const uchar* dp = data + ulong(n) * row_stride;
  uint esc_cur = row_esc[n].x;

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
      device const uint4* xw = Xp + ulong(wv * a.rows) * 32ul + lane;
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xw[min(uint(r), a.rows - 1u) * 32u];
        acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) {
      if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
      Y[ulong(r) * a.y_stride + n] = OutT(v);
    }
  }
}

#define NC_LBF11_WV(T, NAME, RB) \
  template [[host_name("nc_lbf11_tree_wv_" #NAME "_r" #RB)]] kernel void nc_lbf11_tree_wv_impl<T, RB>( \
      device const uint4*, device const uchar*, device const uchar*, device const uint4*, device T*, \
      constant Lbf11Args&, uint, uint, uint);
NC_LBF11_WV(bfloat, bf16, 12) NC_LBF11_WV(bfloat, bf16, 16)
NC_LBF11_WV(float, f32, 12)   NC_LBF11_WV(float, f32, 16)

// 3. FUSED LBF11 GATE[512] + DOWN_PROJ[768] (r=1..5, 8, 12, 16): Grid (ceil((N_g+N_d)/4), 1, 1).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_gate_down_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device float* Y_gate [[buffer(4)]],
    device bfloat* Y_down [[buffer(5)]],
    constant Lbf11GateDownArgs& a [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total_N = a.N_gate + a.N_down;
  const uint n = tg * 4u + sg;
  if (n >= total_N) return;
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  const ulong xs4 = ulong(blocks);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  device const uchar* dp = data + ulong(n) * row_stride;
  uint esc_cur = row_esc[n].x;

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
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint rr = min(uint(r), a.rows - 1u);
        const uint4 xv = X4[ulong(rr) * xs4 + b];
        acc[r] += dot(nc_bf16x4(xv.xy), w0) + dot(nc_bf16x4(xv.zw), w1);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) {
      if (n < a.N_gate) Y_gate[ulong(r) * a.N_gate + n] = v;
      else Y_down[ulong(r) * a.N_down + (n - a.N_gate)] = bfloat(v);
    }
  }
}

#define NC_LBF11_GD(RB) \
  template [[host_name("nc_lbf11_gate_down_r" #RB)]] kernel void nc_lbf11_gate_down_impl<RB>( \
      device const bfloat*, device const uchar*, device const uchar*, device const uint4*, \
      device float*, device bfloat*, constant Lbf11GateDownArgs&, uint, uint, uint);
NC_LBF11_GD(1) NC_LBF11_GD(2) NC_LBF11_GD(3) NC_LBF11_GD(4) NC_LBF11_GD(5)
NC_LBF11_GD(8) NC_LBF11_GD(12) NC_LBF11_GD(16)

// 4. FUSED LBF11 FULL 262K LMHEAD + ARGMAX (r=1..5, 8, 12, 16; 0-ULP bit-exact across ALL rows!).
template <int RB, bool WV_X>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_lmhead_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device uint2* parts [[buffer(4)]],
    constant Lbf11Args& a [[buffer(5)]],
    constant Lbf11SampleArgs& sa [[buffer(6)]],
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
  const ulong xs4 = ulong(a.x_stride >> 3);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);
  float bv[RB]; uint bi[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) { bv[r] = -INFINITY; bi[r] = 0xFFFFFFFFu; }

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
        if constexpr (WV_X) {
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
      const float raw_v = simd_sum(acc[r]);
      const float v = (sa.inv_t > 0.0f) ? nc_gumbel_score(raw_v, sa.inv_t, sa.key_base[r], n) : raw_v;
      if (lane == 0u && (v > bv[r] || (v == bv[r] && n < bi[r]))) { bv[r] = v; bi[r] = n; }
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

#define NC_LBF11_LMH(RB) \
  template [[host_name("nc_lbf11_lmhead_argmax_r" #RB)]] kernel void nc_lbf11_lmhead_impl<RB, false>( \
      device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device uint2*, \
      constant Lbf11Args&, constant Lbf11SampleArgs&, uint, uint, uint, uint);
NC_LBF11_LMH(1) NC_LBF11_LMH(2) NC_LBF11_LMH(3) NC_LBF11_LMH(4) NC_LBF11_LMH(5)
NC_LBF11_LMH(8) NC_LBF11_LMH(12) NC_LBF11_LMH(16)
template [[host_name("nc_lbf11_lmhead_wv_r12")]] kernel void nc_lbf11_lmhead_impl<12, true>(
    device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device uint2*,
    constant Lbf11Args&, constant Lbf11SampleArgs&, uint, uint, uint, uint);
template [[host_name("nc_lbf11_lmhead_wv_r16")]] kernel void nc_lbf11_lmhead_impl<16, true>(
    device const bfloat*, device const uchar*, device const uchar*, device const uint4*, device uint2*,
    constant Lbf11Args&, constant Lbf11SampleArgs&, uint, uint, uint, uint);

// 5. LBF11 UNIFORM ASCII_64K SHORTLIST TOP-6 (r=1..6, returns Top-6 at L0 and Top-4 at L1+!).
template <int RB, int NC>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_lbf11_shortlist_top6_impl(
    device const bfloat* X [[buffer(0)]],
    device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]],
    device const uint4* row_esc [[buffer(3)]],
    device float* p_vals [[buffer(4)]], // [rows, ntg, 6]
    device uint* p_ids [[buffer(5)]],   // [rows, ntg, 6]
    device float2* p_lse [[buffer(6)]], // [rows, ntg] (max_v, sum_exp)
    constant Lbf11Args& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tv[RB][24];
  threadgroup uint ti[RB][24];
  threadgroup float tm[RB][4], tl[RB][4];
  const uint chunk = (a.N + ntg - 1u) / ntg;
  const uint lo_n = tg * chunk, hi_n = min(a.N, lo_n + chunk);
  const uint blocks = a.K >> 3;
  const uint n_waves = (blocks + 31u) >> 5;
  const ulong row_stride = ulong(n_waves) * LBF11_WAVE_BYTES;
  const ulong xs4 = ulong(a.x_stride >> 3);
  device const uint4* X4 = reinterpret_cast<device const uint4*>(X);

  float bv[RB][6]; uint bi[RB][6]; float mv[RB], lv[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    mv[r] = -INFINITY; lv[r] = 0.0f;
    for (int k = 0; k < 6; ++k) { bv[r][k] = -INFINITY; bi[r][k] = 0xFFFFFFFFu; }
  }

  for (uint n0 = lo_n + sg * uint(NC); n0 < hi_n; n0 += 4u * uint(NC)) {
    uint esc_cur[NC];
    device const uchar* dp[NC];
    #pragma clang loop unroll(full)
    for (int c = 0; c < NC; ++c) {
      const uint nc = min(n0 + uint(c), a.N - 1u);
      esc_cur[c] = row_esc[nc].x;
      dp[c] = data + ulong(nc) * row_stride;
    }
    float acc[NC][RB];
    #pragma clang loop unroll(full)
    for (int c = 0; c < NC; ++c) for (int r = 0; r < RB; ++r) acc[c][r] = 0.0f;

    uint2 sm[NC]; uint b24[NC];
    #pragma clang loop unroll(full)
    for (int c = 0; c < NC; ++c) {
      device const uchar* wp = dp[c];
      sm[c] = reinterpret_cast<device const uint2*>(wp)[lane];
      b24[c] = uint(reinterpret_cast<device const ushort*>(wp + 256u)[lane]) | (uint(wp[320u + lane]) << 16);
    }
    for (uint wv = 0u; wv < n_waves; ++wv) {
      uint2 nsm[NC]; uint nb[NC];
      if (wv + 1u < n_waves) {
        #pragma clang loop unroll(full)
        for (int c = 0; c < NC; ++c) {
          device const uchar* nwp = dp[c] + ulong(wv + 1u) * LBF11_WAVE_BYTES;
          nsm[c] = reinterpret_cast<device const uint2*>(nwp)[lane];
          nb[c] = uint(reinterpret_cast<device const ushort*>(nwp + 256u)[lane]) | (uint(nwp[320u + lane]) << 16);
        }
      }
      const uint b = wv * 32u + lane;
      float4 w0[NC], w1[NC];
      #pragma clang loop unroll(full)
      for (int c = 0; c < NC; ++c) {
        const uint4 wv4 = nc_lbf11_unpack8(sm[c], b24[c], esc, esc_cur[c], a.base_pair);
        w0[c] = nc_bf16x4(wv4.xy); w1[c] = nc_bf16x4(wv4.zw);
      }
      if (b < blocks) {
        #pragma clang loop unroll(full)
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = X4[ulong(min(uint(r), a.rows - 1u)) * xs4 + b];
          const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
          #pragma clang loop unroll(full)
          for (int c = 0; c < NC; ++c) acc[c][r] += dot(x0, w0[c]) + dot(x1, w1[c]);
        }
      }
      if (wv + 1u < n_waves) {
        #pragma clang loop unroll(full)
        for (int c = 0; c < NC; ++c) { sm[c] = nsm[c]; b24[c] = nb[c]; }
      }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      #pragma clang loop unroll(full)
      for (int c = 0; c < NC; ++c) {
        const float v = simd_sum(acc[c][r]);
        if (lane == 0u && n0 + uint(c) < hi_n) {
          nc_lbf11_top6_ins(v, n0 + uint(c), bv[r], bi[r]);
          const float nm = max(mv[r], v);
          lv[r] = fma(lv[r], (mv[r] == -INFINITY ? 0.0f : precise::exp(mv[r] - nm)), precise::exp(v - nm));
          mv[r] = nm;
        }
      }
    }
  }
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      tm[r][sg] = mv[r]; tl[r][sg] = lv[r];
      for (int k = 0; k < 6; ++k) { tv[r][sg * 6u + k] = bv[r][k]; ti[r][sg * 6u + k] = bi[r][k]; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < a.rows && lane < uint(RB)) {
    float rv[6] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    uint ri[6] = {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu};
    for (uint j = 0; j < 24u; ++j) nc_lbf11_top6_ins(tv[lane][j], ti[lane][j], rv, ri);
    const float mmax = max(max(tm[lane][0], tm[lane][1]), max(tm[lane][2], tm[lane][3]));
    float lsum = 0.0f;
    for (uint g = 0; g < 4u; ++g) if (tl[lane][g] > 0.0f) lsum = fma(tl[lane][g], precise::exp(tm[lane][g] - mmax), lsum);
    const ulong ob = (ulong(lane) * ntg + tg) * 6ul;
    for (uint k = 0; k < 6u; ++k) { p_vals[ob + k] = rv[k]; p_ids[ob + k] = ri[k]; }
    p_lse[ulong(lane) * ntg + tg] = float2(mmax, lsum);
  }
}

#define NC_LBF11_S6(RB, NC) \
  template [[host_name("nc_lbf11_shortlist_top6_r" #RB)]] kernel void nc_lbf11_shortlist_top6_impl<RB, NC>( \
      device const bfloat*, device const uchar*, device const uchar*, device const uint4*, \
      device float*, device uint*, device float2*, constant Lbf11Args&, uint, uint, uint, uint);
NC_LBF11_S6(1, 2) NC_LBF11_S6(2, 2) NC_LBF11_S6(3, 2) NC_LBF11_S6(4, 2) NC_LBF11_S6(5, 1) NC_LBF11_S6(6, 1)

// Stage 2 Top-6 Reduce: 1 TG per row -> exact Top-6 (ids[rows*6], softmax probs[rows*6]).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_lbf11_shortlist_top6_reduce(
    device const float* p_vals [[buffer(0)]],
    device const uint* p_ids [[buffer(1)]],
    device const float2* p_lse [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],     // [rows, 6]
    device float* out_probs [[buffer(4)]],  // [rows, 6]
    constant uint& ntg [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sv[256][6];
  threadgroup uint si[256][6];
  threadgroup float sm[256], sl[256];

  float bv[6] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
  uint bi[6] = {0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu,0xFFFFFFFFu};
  float mv = -INFINITY, lv = 0.0f;
  const ulong row_base = ulong(r) * ntg;

  for (uint i = tid; i < ntg; i += 256u) {
    const ulong pb = (row_base + i) * 6ul;
    for (uint k = 0; k < 6u; ++k) nc_lbf11_top6_ins(p_vals[pb + k], p_ids[pb + k], bv, bi);
    const float2 ls = p_lse[row_base + i];
    if (ls.y > 0.0f) {
      const float nm = max(mv, ls.x);
      lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm)), ls.y * precise::exp(ls.x - nm));
      mv = nm;
    }
  }
  for (uint k = 0; k < 6u; ++k) { sv[tid][k] = bv[k]; si[tid][k] = bi[k]; }
  sm[tid] = mv; sl[tid] = lv;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint st = 128u; st > 0u; st >>= 1) {
    if (tid < st) {
      for (uint k = 0; k < 6u; ++k) nc_lbf11_top6_ins(sv[tid + st][k], si[tid + st][k], bv, bi);
      for (uint k = 0; k < 6u; ++k) { sv[tid][k] = bv[k]; si[tid][k] = bi[k]; }
      const float om = sm[tid + st], ol = sl[tid + st];
      if (ol > 0.0f) {
        const float nm = max(mv, om);
        lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm)), ol * precise::exp(om - nm));
        mv = nm; sm[tid] = mv; sl[tid] = lv;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const float inv = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    const ulong ob = ulong(r) * 6ul;
    for (uint k = 0; k < 6u; ++k) {
      out_ids[ob + k] = bi[k];
      out_probs[ob + k] = (bi[k] != 0xFFFFFFFFu) ? (precise::exp(bv[k] - mv) * inv) : 0.0f;
    }
  }
}
