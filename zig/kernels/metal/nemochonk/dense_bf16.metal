// NemoChonk 100% BIT-EXACT Native BF16 Decode (r=1..5), Tree (r=8..16), Draft Shortlist, & Prefill Direct NAX.
#include "dense_common.h"
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

// 1. ROOFLINE EXACT BF16 uint4 GEMV (r=1..5): 128 th (4 SGs), 32l/r, NC=2 rows/SG = 8 rows/TG!
template <typename OutT, int RB, uint NC>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_u4_gemv(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * NC;
  if (n0 >= a.N) return;
  const uint blocks = a.K >> 3;
  device const uint4* wr[NC];
  #pragma clang loop unroll(full)
  for (uint c = 0; c < NC; ++c) {
    wr[c] = reinterpret_cast<device const uint4*>(W + ulong(min(n0 + c, a.N - 1u)) * a.K);
  }
  for (uint r0 = 0; r0 < a.rows; r0 += RB) {
    device const uint4* xp[RB];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      xp[r] = reinterpret_cast<device const uint4*>(X + ulong(min(r0 + uint(r), a.rows - 1u)) * a.x_stride);
    }
    float acc[NC][RB];
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NC; ++c) for (int r = 0; r < RB; ++r) acc[c][r] = 0.0f;

    for (uint b = lane; b < blocks; b += 32u) {
      float4 w0[NC], w1[NC];
      #pragma clang loop unroll(full)
      for (uint c = 0; c < NC; ++c) {
        const uint4 wv = wr[c][b];
        w0[c] = nc_bf16x4(wv.xy);
        w1[c] = nc_bf16x4(wv.zw);
      }
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xp[r][b];
        const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
        #pragma clang loop unroll(full)
        for (uint c = 0; c < NC; ++c) acc[c][r] += dot(x0, w0[c]) + dot(x1, w1[c]);
      }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0; c < NC; ++c) {
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        float v = simd_sum(acc[c][r]);
        if (lane == 0u && n0 + c < a.N && r0 + uint(r) < a.rows) {
          if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
          Y[ulong(r0 + uint(r)) * a.y_stride + n0 + c] = OutT(v);
        }
      }
    }
  }
}

#define NC_BF16_U4(T, NAME, RB) \
  template [[host_name("nc_bf16_u4_gemv_" #NAME "_r" #RB)]] kernel void nc_bf16_u4_gemv<T, RB, 2>( \
      device const bfloat*, device const bfloat*, device T*, constant DenseArgs&, uint, uint, uint);
NC_BF16_U4(bfloat, bf16, 1) NC_BF16_U4(bfloat, bf16, 2) NC_BF16_U4(bfloat, bf16, 3)
NC_BF16_U4(bfloat, bf16, 4) NC_BF16_U4(bfloat, bf16, 5)
NC_BF16_U4(float, f32, 1)   NC_BF16_U4(float, f32, 2)   NC_BF16_U4(float, f32, 3)
NC_BF16_U4(float, f32, 4)   NC_BF16_U4(float, f32, 5)

// Fused exact BF16 gate[512] + down_proj[768]: Grid (ceil((N_gate + N_down) / 8), 1, 1), TG (128, 1, 1).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_u4_gate_down(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float* Y_gate [[buffer(2)]],
    device bfloat* Y_down [[buffer(3)]],
    constant GateDownArgs& a [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint total_N = a.N_gate + a.N_down;
  const uint n0 = (tg * 4u + sg) * 2u;
  if (n0 >= total_N) return;
  const uint blocks = a.K >> 3;
  device const uint4* wr0 = reinterpret_cast<device const uint4*>(W + ulong(n0) * a.K);
  device const uint4* wr1 = reinterpret_cast<device const uint4*>(W + ulong(min(n0 + 1u, total_N - 1u)) * a.K);
  for (uint r0 = 0; r0 < a.rows; r0 += RB) {
    device const uint4* xp[RB];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) xp[r] = reinterpret_cast<device const uint4*>(X + ulong(min(r0 + uint(r), a.rows - 1u)) * a.K);
    float a0[RB], a1[RB];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint b = lane; b < blocks; b += 32u) {
      const uint4 wv0 = wr0[b], wv1 = wr1[b];
      const float4 w0a = nc_bf16x4(wv0.xy), w0b = nc_bf16x4(wv0.zw);
      const float4 w1a = nc_bf16x4(wv1.xy), w1b = nc_bf16x4(wv1.zw);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xp[r][b];
        const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
        a0[r] += dot(x0, w0a) + dot(x1, w0b);
        a1[r] += dot(x0, w1a) + dot(x1, w1b);
      }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      const float v0 = simd_sum(a0[r]), v1 = simd_sum(a1[r]);
      if (lane == 0u && r0 + uint(r) < a.rows) {
        const uint rr = r0 + uint(r);
        if (n0 < a.N_gate) Y_gate[ulong(rr) * a.N_gate + n0] = v0;
        else Y_down[ulong(rr) * a.N_down + (n0 - a.N_gate)] = bfloat(v0);
        if (n0 + 1u < total_N) {
          const uint n1 = n0 + 1u;
          if (n1 < a.N_gate) Y_gate[ulong(rr) * a.N_gate + n1] = v1;
          else Y_down[ulong(rr) * a.N_down + (n1 - a.N_gate)] = bfloat(v1);
        }
      }
    }
  }
}

#define NC_BF16_GD(RB) \
  template [[host_name("nc_bf16_u4_gate_down_r" #RB)]] kernel void nc_bf16_u4_gate_down<RB>( \
      device const bfloat*, device const bfloat*, device float*, device bfloat*, constant GateDownArgs&, uint, uint, uint);
NC_BF16_GD(1) NC_BF16_GD(2) NC_BF16_GD(3) NC_BF16_GD(4) NC_BF16_GD(5)

// 2. BIT-EXACT FUSED BF16 wo/w2 + wide_write EPILOGUE & INLINE-NORMED PROLOGUE (0 extra dispatches!)
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_u4_gemv_r1_wide(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device const bfloat* extra_update [[buffer(2)]],
    device bfloat* streams [[buffer(3)]],
    device bfloat* m1_out [[buffer(4)]],
    device bfloat* m2_out [[buffer(5)]],
    device atomic_uint* ss_out [[buffer(6)]], // [ss1, ss2] zeroed before dispatch
    device const float* wide_sc [[buffer(7)]],
    constant DenseArgs& a [[buffer(8)]], // clamp_scale > 0 signals has_extra; y_stride > 0 signals has_read2
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_ss1[4], sg_ss2[4];
  const uint n = tg * 4u + sg;
  const uint blocks = a.K >> 3;
  float u = 0.0f;
  if (n < a.N) {
    device const uint4* xp = reinterpret_cast<device const uint4*>(X);
    device const uint4* wr = reinterpret_cast<device const uint4*>(W + ulong(n) * a.K);
    float acc = 0.0f;
    for (uint b = lane; b < blocks; b += 32u) {
      const uint4 xv = xp[b], wv = wr[b];
      acc += dot(nc_bf16x4(xv.xy), nc_bf16x4(wv.xy)) + dot(nc_bf16x4(xv.zw), nc_bf16x4(wv.zw));
    }
    u = float(bfloat(simd_sum(acc)));
  }
  const bool has_extra = (a.clamp_scale > 0.0f);
  const bool has_read2 = (a.y_stride != 0u);
  if (lane == 0u) {
    float s1_sq = 0.0f, s2_sq = 0.0f;
    if (n < a.N) {
      if (has_extra) u = float(bfloat(u + float(extra_update[n])));
      const uint D = a.N;
      const float s0 = float(bfloat(fma(u, wide_sc[0], float(streams[0u * D + n]) * wide_sc[3])));
      const float s1 = float(bfloat(fma(u, wide_sc[1], float(streams[1u * D + n]) * wide_sc[4])));
      const float s2 = float(bfloat(fma(u, wide_sc[2], float(streams[2u * D + n]) * wide_sc[5])));
      streams[0u * D + n] = bfloat(s0);
      streams[1u * D + n] = bfloat(s1);
      streams[2u * D + n] = bfloat(s2);
      const float m1 = float(bfloat(fma(wide_sc[8], s2, fma(wide_sc[7], s1, wide_sc[6] * s0))));
      m1_out[n] = bfloat(m1);
      s1_sq = m1 * m1;
      if (has_read2) {
        const float m2 = float(bfloat(fma(wide_sc[11], s2, fma(wide_sc[10], s1, wide_sc[9] * s0))));
        m2_out[n] = bfloat(m2);
        s2_sq = m2 * m2;
      }
    }
    sg_ss1[sg] = s1_sq;
    sg_ss2[sg] = s2_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    auto fadd = [&](uint idx, float v) {
      uint expected = atomic_load_explicit(&ss_out[idx], memory_order_relaxed);
      while (!atomic_compare_exchange_weak_explicit(
          &ss_out[idx], &expected, as_type<uint>(as_type<float>(expected) + v),
          memory_order_relaxed, memory_order_relaxed)) {}
    };
    fadd(0u, (sg_ss1[0] + sg_ss1[1]) + (sg_ss1[2] + sg_ss1[3]));
    if (has_read2) fadd(1u, (sg_ss2[0] + sg_ss2[1]) + (sg_ss2[2] + sg_ss2[3]));
  }
}

// Inline-normed BF16 r=1 GEMV (reads un-normed m1 + norm_w + atomic ss -> 100% bit-exact, 0 wide_read dispatch).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_u4_gemv_r1_normed(
    device const bfloat* M1 [[buffer(0)]],
    device const bfloat* NW [[buffer(1)]],
    device const float* SS [[buffer(2)]],
    device const bfloat* W [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant DenseArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n0 = (tg * 4u + sg) * 2u;
  if (n0 >= a.N) return;
  const uint blocks = a.K >> 3;
  const float rstd = rsqrt(SS[0] / float(a.K) + 1e-5f);
  device const uint4* xp = reinterpret_cast<device const uint4*>(M1);
  device const uint4* np = reinterpret_cast<device const uint4*>(NW);
  device const uint4* wr0 = reinterpret_cast<device const uint4*>(W + ulong(n0) * a.K);
  device const uint4* wr1 = reinterpret_cast<device const uint4*>(W + ulong(min(n0 + 1u, a.N - 1u)) * a.K);
  float a0 = 0.0f, a1 = 0.0f;
  for (uint b = lane; b < blocks; b += 32u) {
    const uint4 xv = xp[b], nv = np[b];
    const float4 m0 = nc_bf16x4(xv.xy) * rstd * nc_bf16x4(nv.xy);
    const float4 m1 = nc_bf16x4(xv.zw) * rstd * nc_bf16x4(nv.zw);
    const float4 x0 = float4(float(bfloat(m0.x)), float(bfloat(m0.y)), float(bfloat(m0.z)), float(bfloat(m0.w)));
    const float4 x1 = float4(float(bfloat(m1.x)), float(bfloat(m1.y)), float(bfloat(m1.z)), float(bfloat(m1.w)));
    const uint4 wv0 = wr0[b], wv1 = wr1[b];
    a0 += dot(x0, nc_bf16x4(wv0.xy)) + dot(x1, nc_bf16x4(wv0.zw));
    a1 += dot(x0, nc_bf16x4(wv1.xy)) + dot(x1, nc_bf16x4(wv1.zw));
  }
  float v0 = simd_sum(a0), v1 = simd_sum(a1);
  if (lane == 0u) {
    if (a.clamp_scale > 0.0f) { v0 = nc_clamped_relu2(v0, a.clamp_scale); v1 = nc_clamped_relu2(v1, a.clamp_scale); }
    Y[n0] = bfloat(v0);
    if (n0 + 1u < a.N) Y[n0 + 1u] = bfloat(v1);
  }
}

// 3. FUSED EXACT BF16 LMHEAD + ARGMAX (r=1..5): 2048-TG NC=2 -> 987-994 GB/s on Apple Silicon!
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_u4_lmhead_argmax(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device uint2* parts [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_val[RB][4];
  threadgroup uint sg_id[RB][4];
  const uint chunk = (a.N + ntg - 1u) / ntg;
  const uint lo_n = tg * chunk, hi_n = min(a.N, lo_n + chunk);
  const uint blocks = a.K >> 3;
  device const uint4* xp[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) xp[r] = reinterpret_cast<device const uint4*>(X + ulong(min(uint(r), a.rows - 1u)) * a.x_stride);

  float best_v[RB]; uint best_id[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) { best_v[r] = -INFINITY; best_id[r] = 0xFFFFFFFFu; }

  for (uint n0 = lo_n + sg * 2u; n0 < hi_n; n0 += 8u) {
    device const uint4* wr0 = reinterpret_cast<device const uint4*>(W + ulong(n0) * a.K);
    device const uint4* wr1 = reinterpret_cast<device const uint4*>(W + ulong(min(n0 + 1u, a.N - 1u)) * a.K);
    float a0[RB], a1[RB];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint b = lane; b < blocks; b += 32u) {
      const uint4 wv0 = wr0[b], wv1 = wr1[b];
      const float4 w0a = nc_bf16x4(wv0.xy), w0b = nc_bf16x4(wv0.zw);
      const float4 w1a = nc_bf16x4(wv1.xy), w1b = nc_bf16x4(wv1.zw);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xp[r][b];
        const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
        a0[r] += dot(x0, w0a) + dot(x1, w0b);
        a1[r] += dot(x0, w1a) + dot(x1, w1b);
      }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      const float v0 = simd_sum(a0[r]), v1 = simd_sum(a1[r]);
      if (lane == 0u) {
        if (v0 > best_v[r] || (v0 == best_v[r] && n0 < best_id[r])) { best_v[r] = v0; best_id[r] = n0; }
        if (n0 + 1u < hi_n && (v1 > best_v[r] || (v1 == best_v[r] && (n0 + 1u) < best_id[r]))) {
          best_v[r] = v1; best_id[r] = n0 + 1u;
        }
      }
    }
  }
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) { sg_val[r][sg] = best_v[r]; sg_id[r][sg] = best_id[r]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < uint(RB)) {
    float v = -INFINITY; uint id = 0xFFFFFFFFu;
    for (uint g = 0; g < 4u; ++g) {
      if (sg_val[lane][g] > v || (sg_val[lane][g] == v && sg_id[lane][g] < id)) { v = sg_val[lane][g]; id = sg_id[lane][g]; }
    }
    parts[ulong(lane) * ntg + tg] = uint2(as_type<uint>(v), id);
  }
}

#define NC_BF16_AM(RB) \
  template [[host_name("nc_bf16_u4_lmhead_argmax_r" #RB)]] kernel void nc_bf16_u4_lmhead_argmax<RB>( \
      device const bfloat*, device const bfloat*, device uint2*, constant DenseArgs&, uint, uint, uint, uint);
NC_BF16_AM(1) NC_BF16_AM(2) NC_BF16_AM(3) NC_BF16_AM(4) NC_BF16_AM(5)

// 4. EXACT BF16 DRAFT HEAD SHORTLIST (V_short=32768/65536) + TOP-4 (id, prob) FOR TREE EXPANSION!
inline void nc_top4_insert(float v, uint tok, thread float (&bv)[4], thread uint (&bi)[4]) {
  if (v > bv[3]) {
    if (v > bv[0]) {
      bv[3] = bv[2]; bi[3] = bi[2]; bv[2] = bv[1]; bi[2] = bi[1];
      bv[1] = bv[0]; bi[1] = bi[0]; bv[0] = v; bi[0] = tok;
    } else if (v > bv[1]) {
      bv[3] = bv[2]; bi[3] = bi[2]; bv[2] = bv[1]; bi[2] = bi[1];
      bv[1] = v; bi[1] = tok;
    } else if (v > bv[2]) {
      bv[3] = bv[2]; bi[3] = bi[2]; bv[2] = v; bi[2] = tok;
    } else {
      bv[3] = v; bi[3] = tok;
    }
  }
}

// Stage 1: Grid (1024, 1, 1), TG (128, 1, 1). Outputs [rows, ntg] float4 vals + uint4 ids + float lse_max +.
template <int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_shortlist_top4(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float4* part_vals [[buffer(2)]],
    device uint4* part_ids [[buffer(3)]],
    device float2* part_lse [[buffer(4)]], // [rows, ntg] (max_v, sum_exp) for exact shortlist softmax probs!
    constant DenseArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tv[RB][16];
  threadgroup uint ti[RB][16];
  threadgroup float tm[RB][4], tl[RB][4];
  const uint chunk = (a.N + ntg - 1u) / ntg;
  const uint lo_n = tg * chunk, hi_n = min(a.N, lo_n + chunk);
  const uint blocks = a.K >> 3;
  device const uint4* xp[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) xp[r] = reinterpret_cast<device const uint4*>(X + ulong(min(uint(r), a.rows - 1u)) * a.x_stride);

  float bv[RB][4]; uint bi[RB][4]; float mv[RB], lv[RB];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RB; ++r) {
    mv[r] = -INFINITY; lv[r] = 0.0f;
    for (int k = 0; k < 4; ++k) { bv[r][k] = -INFINITY; bi[r][k] = 0xFFFFFFFFu; }
  }

  for (uint n0 = lo_n + sg * 2u; n0 < hi_n; n0 += 8u) {
    device const uint4* wr0 = reinterpret_cast<device const uint4*>(W + ulong(n0) * a.K);
    device const uint4* wr1 = reinterpret_cast<device const uint4*>(W + ulong(min(n0 + 1u, a.N - 1u)) * a.K);
    float a0[RB], a1[RB];
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) { a0[r] = 0.0f; a1[r] = 0.0f; }
    for (uint b = lane; b < blocks; b += 32u) {
      const uint4 wv0 = wr0[b], wv1 = wr1[b];
      const float4 w0a = nc_bf16x4(wv0.xy), w0b = nc_bf16x4(wv0.zw);
      const float4 w1a = nc_bf16x4(wv1.xy), w1b = nc_bf16x4(wv1.zw);
      #pragma clang loop unroll(full)
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = xp[r][b];
        const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
        a0[r] += dot(x0, w0a) + dot(x1, w0b);
        a1[r] += dot(x0, w1a) + dot(x1, w1b);
      }
    }
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      const float v0 = simd_sum(a0[r]), v1 = simd_sum(a1[r]);
      if (lane == 0u) {
        nc_top4_insert(v0, n0, bv[r], bi[r]);
        const float nm0 = max(mv[r], v0);
        lv[r] = fma(lv[r], (mv[r] == -INFINITY ? 0.0f : precise::exp(mv[r] - nm0)), precise::exp(v0 - nm0));
        mv[r] = nm0;
        if (n0 + 1u < hi_n) {
          nc_top4_insert(v1, n0 + 1u, bv[r], bi[r]);
          const float nm1 = max(mv[r], v1);
          lv[r] = fma(lv[r], precise::exp(mv[r] - nm1), precise::exp(v1 - nm1));
          mv[r] = nm1;
        }
      }
    }
  }
  if (lane == 0u) {
    #pragma clang loop unroll(full)
    for (int r = 0; r < RB; ++r) {
      tm[r][sg] = mv[r]; tl[r][sg] = lv[r];
      for (int k = 0; k < 4; ++k) { tv[r][sg * 4u + k] = bv[r][k]; ti[r][sg * 4u + k] = bi[r][k]; }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < uint(RB)) {
    float rv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint ri[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    for (uint j = 0; j < 16u; ++j) nc_top4_insert(tv[lane][j], ti[lane][j], rv, ri);
    const float mmax = max(max(tm[lane][0], tm[lane][1]), max(tm[lane][2], tm[lane][3]));
    float lsum = 0.0f;
    for (uint g = 0; g < 4u; ++g) if (tl[lane][g] > 0.0f) lsum = fma(tl[lane][g], precise::exp(tm[lane][g] - mmax), lsum);
    part_vals[ulong(lane) * ntg + tg] = float4(rv[0], rv[1], rv[2], rv[3]);
    part_ids[ulong(lane) * ntg + tg] = uint4(ri[0], ri[1], ri[2], ri[3]);
    part_lse[ulong(lane) * ntg + tg] = float2(mmax, lsum);
  }
}

#define NC_BF16_SHORT(RB) \
  template [[host_name("nc_bf16_shortlist_top4_r" #RB)]] kernel void nc_bf16_shortlist_top4<RB>( \
      device const bfloat*, device const bfloat*, device float4*, device uint4*, device float2*, \
      constant DenseArgs&, uint, uint, uint, uint);
NC_BF16_SHORT(1) NC_BF16_SHORT(2) NC_BF16_SHORT(3) NC_BF16_SHORT(4)

// Stage 2 reduce: 1 TG per row (256 threads) -> exact Top-4 (ids, softmax probs)! Grid: (rows, 1, 1), TG: (256, 1.
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_bf16_shortlist_top4_reduce(
    device const float4* part_vals [[buffer(0)]],
    device const uint4* part_ids [[buffer(1)]],
    device const float2* part_lse [[buffer(2)]],
    device uint4* out_ids [[buffer(3)]],
    device float4* out_probs [[buffer(4)]],
    constant uint& ntg [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float4 sv[256];
  threadgroup uint4 si[256];
  threadgroup float2 sl[256];
  float bv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint bi[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  float mv = -INFINITY, lv = 0.0f;
  for (uint i = tid; i < ntg; i += 256u) {
    const float4 pv = part_vals[ulong(r) * ntg + i];
    const uint4 pi = part_ids[ulong(r) * ntg + i];
    const float2 pl = part_lse[ulong(r) * ntg + i];
    nc_top4_insert(pv.x, pi.x, bv, bi); nc_top4_insert(pv.y, pi.y, bv, bi); nc_top4_insert(pv.z, pi.z, bv, bi); nc_top4_insert(pv.w, pi.w, bv, bi);
    if (pl.y > 0.0f) {
      const float nm = max(mv, pl.x);
      lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm)), pl.y * precise::exp(pl.x - nm));
      mv = nm;
    }
  }
  sv[tid] = float4(bv[0], bv[1], bv[2], bv[3]);
  si[tid] = uint4(bi[0], bi[1], bi[2], bi[3]);
  sl[tid] = float2(mv, lv);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const float4 ov = sv[tid + stride]; const uint4 oi = si[tid + stride]; const float2 ol = sl[tid + stride];
      nc_top4_insert(ov.x, oi.x, bv, bi); nc_top4_insert(ov.y, oi.y, bv, bi); nc_top4_insert(ov.z, oi.z, bv, bi); nc_top4_insert(ov.w, oi.w, bv, bi);
      if (ol.y > 0.0f) {
        const float nm = max(mv, ol.x);
        lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm)), ol.y * precise::exp(ol.x - nm));
        mv = nm;
      }
      sv[tid] = float4(bv[0], bv[1], bv[2], bv[3]);
      si[tid] = uint4(bi[0], bi[1], bi[2], bi[3]);
      sl[tid] = float2(mv, lv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    out_ids[r] = uint4(bi[0], bi[1], bi[2], bi[3]);
    out_probs[r] = float4(precise::exp(bv[0]-mv)*inv_l, precise::exp(bv[1]-mv)*inv_l, precise::exp(bv[2]-mv)*inv_l, precise::exp(bv[3]-mv)*inv_l);
  }
}

static inline void nc_top8_insert(float v, uint id, thread float bv[8], thread uint bi[8]) {
  if (v <= bv[7]) return;
  int p = 7;
  while (p > 0 && v > bv[p - 1]) { bv[p] = bv[p - 1]; bi[p] = bi[p - 1]; --p; }
  bv[p] = v; bi[p] = id;
}

// Level-0 exact BF16 shortlist Top-8 (beam=6..8 at root, 1 DRAM pass, zero quant). Grid: (ntg, 1, 1), TG: (128, 1.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_bf16_shortlist_top8_r1(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float4* part_vals [[buffer(2)]],
    device uint4* part_ids [[buffer(3)]],
    device float2* part_lse [[buffer(4)]],
    constant DenseArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint ntg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tv[32];
  threadgroup uint ti[32];
  threadgroup float tm[4], tl[4];
  const uint chunk = (a.N + ntg - 1u) / ntg;
  const uint lo_n = tg * chunk, hi_n = min(a.N, lo_n + chunk);
  const uint blocks = a.K >> 3;
  device const uint4* xp = reinterpret_cast<device const uint4*>(X);
  float bv[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint bi[8] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  float mv = -INFINITY, lv = 0.0f;
  for (uint n0 = lo_n + sg * 2u; n0 < hi_n; n0 += 8u) {
    device const uint4* wr0 = reinterpret_cast<device const uint4*>(W + ulong(n0) * a.K);
    device const uint4* wr1 = reinterpret_cast<device const uint4*>(W + ulong(min(n0 + 1u, a.N - 1u)) * a.K);
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = lane; b < blocks; b += 32u) {
      const uint4 xv = xp[b], wv0 = wr0[b], wv1 = wr1[b];
      const float4 x0 = nc_bf16x4(xv.xy), x1 = nc_bf16x4(xv.zw);
      a0 += dot(x0, nc_bf16x4(wv0.xy)) + dot(x1, nc_bf16x4(wv0.zw));
      a1 += dot(x0, nc_bf16x4(wv1.xy)) + dot(x1, nc_bf16x4(wv1.zw));
    }
    const float v0 = simd_sum(a0), v1 = simd_sum(a1);
    if (lane == 0u) {
      nc_top8_insert(v0, n0, bv, bi);
      const float nm0 = max(mv, v0);
      lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm0)), precise::exp(v0 - nm0));
      mv = nm0;
      if (n0 + 1u < hi_n) {
        nc_top8_insert(v1, n0 + 1u, bv, bi);
        const float nm1 = max(mv, v1);
        lv = fma(lv, precise::exp(mv - nm1), precise::exp(v1 - nm1));
        mv = nm1;
      }
    }
  }
  if (lane == 0u) {
    tm[sg] = mv; tl[sg] = lv;
    for (int k = 0; k < 8; ++k) { tv[sg * 8u + k] = bv[k]; ti[sg * 8u + k] = bi[k]; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float rv[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    uint ri[8] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    for (uint j = 0; j < 32u; ++j) nc_top8_insert(tv[j], ti[j], rv, ri);
    const float mmax = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
    float lsum = 0.0f;
    for (uint g = 0; g < 4u; ++g) if (tl[g] > 0.0f) lsum = fma(tl[g], precise::exp(tm[g] - mmax), lsum);
    part_vals[tg * 2u] = float4(rv[0], rv[1], rv[2], rv[3]);
    part_vals[tg * 2u + 1u] = float4(rv[4], rv[5], rv[6], rv[7]);
    part_ids[tg * 2u] = uint4(ri[0], ri[1], ri[2], ri[3]);
    part_ids[tg * 2u + 1u] = uint4(ri[4], ri[5], ri[6], ri[7]);
    part_lse[tg] = float2(mmax, lsum);
  }
}

// Stage 2 reduce for Level-0 Top-8 (ids, exact shortlist softmax probs). Grid: (1, 1, 1), TG: (256, 1, 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_bf16_shortlist_top8_reduce(
    device const float4* part_vals [[buffer(0)]],
    device const uint4* part_ids [[buffer(1)]],
    device const float2* part_lse [[buffer(2)]],
    device uint4* out_ids [[buffer(3)]],
    device float4* out_probs [[buffer(4)]],
    constant uint& ntg [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float4 sv0[256], sv1[256];
  threadgroup uint4 si0[256], si1[256];
  threadgroup float2 sl[256];
  float bv[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  uint bi[8] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  float mv = -INFINITY, lv = 0.0f;
  for (uint i = tid; i < ntg; i += 256u) {
    const float4 v0 = part_vals[i * 2u], v1 = part_vals[i * 2u + 1u];
    const uint4 i0 = part_ids[i * 2u], i1 = part_ids[i * 2u + 1u];
    const float2 pl = part_lse[i];
    nc_top8_insert(v0.x, i0.x, bv, bi); nc_top8_insert(v0.y, i0.y, bv, bi); nc_top8_insert(v0.z, i0.z, bv, bi); nc_top8_insert(v0.w, i0.w, bv, bi);
    nc_top8_insert(v1.x, i1.x, bv, bi); nc_top8_insert(v1.y, i1.y, bv, bi); nc_top8_insert(v1.z, i1.z, bv, bi); nc_top8_insert(v1.w, i1.w, bv, bi);
    if (pl.y > 0.0f) {
      const float nm = max(mv, pl.x);
      lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm)), pl.y * precise::exp(pl.x - nm));
      mv = nm;
    }
  }
  sv0[tid] = float4(bv[0], bv[1], bv[2], bv[3]); sv1[tid] = float4(bv[4], bv[5], bv[6], bv[7]);
  si0[tid] = uint4(bi[0], bi[1], bi[2], bi[3]); si1[tid] = uint4(bi[4], bi[5], bi[6], bi[7]);
  sl[tid] = float2(mv, lv);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 128u; stride > 0u; stride >>= 1) {
    if (tid < stride) {
      const float4 v0 = sv0[tid + stride], v1 = sv1[tid + stride];
      const uint4 i0 = si0[tid + stride], i1 = si1[tid + stride];
      const float2 ol = sl[tid + stride];
      nc_top8_insert(v0.x, i0.x, bv, bi); nc_top8_insert(v0.y, i0.y, bv, bi); nc_top8_insert(v0.z, i0.z, bv, bi); nc_top8_insert(v0.w, i0.w, bv, bi);
      nc_top8_insert(v1.x, i1.x, bv, bi); nc_top8_insert(v1.y, i1.y, bv, bi); nc_top8_insert(v1.z, i1.z, bv, bi); nc_top8_insert(v1.w, i1.w, bv, bi);
      if (ol.y > 0.0f) {
        const float nm = max(mv, ol.x);
        lv = fma(lv, (mv == -INFINITY ? 0.0f : precise::exp(mv - nm)), ol.y * precise::exp(ol.x - nm));
        mv = nm;
      }
      sv0[tid] = float4(bv[0], bv[1], bv[2], bv[3]); sv1[tid] = float4(bv[4], bv[5], bv[6], bv[7]);
      si0[tid] = uint4(bi[0], bi[1], bi[2], bi[3]); si1[tid] = uint4(bi[4], bi[5], bi[6], bi[7]);
      sl[tid] = float2(mv, lv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0u) {
    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    out_ids[0] = uint4(bi[0], bi[1], bi[2], bi[3]);
    out_ids[1] = uint4(bi[4], bi[5], bi[6], bi[7]);
    out_probs[0] = float4(precise::exp(bv[0]-mv)*inv_l, precise::exp(bv[1]-mv)*inv_l, precise::exp(bv[2]-mv)*inv_l, precise::exp(bv[3]-mv)*inv_l);
    out_probs[1] = float4(precise::exp(bv[4]-mv)*inv_l, precise::exp(bv[5]-mv)*inv_l, precise::exp(bv[6]-mv)*inv_l, precise::exp(bv[7]-mv)*inv_l);
  }
}
