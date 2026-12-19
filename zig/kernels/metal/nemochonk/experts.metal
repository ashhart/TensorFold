// NemoChonk 100% bit-exact native MXFP4 routed expert decode (legacy + Private 16B-aligned slab r=1..5).
#include "experts_common.h"

// Legacy single-token MXFP4 w1 (ExpertPtrs): 128 th, 8 lanes/row = 16 rows/TG, fast parallel-half2 decode.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_r1(
    device const bfloat* X [[buffer(0)]],
    device const ExpertPtrs* table [[buffer(1)]],
    device const uint* topk_ids [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant XpArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint k_idx = tg.y;
  if (k_idx >= a.topk) return;
  const uint sg_base = (tg.x * 4u + sg) * 4u;
  if (sg_base >= a.N) return;
  const uint n = sg_base + (lane >> 3);
  const uint c = lane & 7u;
  const bool live = n < a.N;
  const ExpertPtrs w = table[topk_ids[k_idx]];
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const uchar* wp = w.w1p + ulong(live ? n : 0u) * rowb;
  device const uchar* ws = w.w1s + ulong(live ? n : 0u) * groups;
  float acc = 0.0f;
  if ((reinterpret_cast<ulong>(wp) & 15ul) == 0ul) {
    for (uint g = c; g < groups; g += 8u) {
      acc = fma(nc_fp4_dot32_u16(wp + g * 16u, reinterpret_cast<device const uint4*>(X + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
    }
  } else {
    for (uint g = c; g < groups; g += 8u) {
      acc = fma(nc_fp4_dot32_us(wp + g * 16u, reinterpret_cast<device const uint4*>(X + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
    }
  }
  const float v = nc_tree8(acc);
  if (c == 0u && live) act[ulong(k_idx) * a.N + n] = bfloat(nc_clamped_relu2(v, a.clamp_scale));
}

// Legacy single-token MXFP4 w2 (ExpertPtrs): 128 th, 32 lanes/row x 2 rows/SG = 8 rows/TG.
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w2_r1(
    device const bfloat* act [[buffer(0)]],
    device const ExpertPtrs* table [[buffer(1)]],
    device const uint* topk_ids [[buffer(2)]],
    device bfloat* xout [[buffer(3)]],
    constant XpArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint k_idx = tg.y;
  if (k_idx >= a.topk) return;
  const uint n0 = (tg.x * 4u + sg) * 2u;
  if (n0 >= a.N) return;
  const bool live1 = (n0 + 1u) < a.N;
  const ExpertPtrs w = table[topk_ids[k_idx]];
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const bfloat* xk = act + ulong(k_idx) * a.K;
  device const uchar* wp0 = w.w2p + ulong(n0) * rowb;
  device const uchar* ws0 = w.w2s + ulong(n0) * groups;
  device const uchar* wp1 = live1 ? (wp0 + rowb) : wp0;
  device const uchar* ws1 = live1 ? (ws0 + groups) : ws0;
  float acc0 = 0.0f, acc1 = 0.0f;
  if ((reinterpret_cast<ulong>(wp0) & 15ul) == 0ul) {
    for (uint g = lane; g < groups; g += 32u) {
      float g0, g1;
      nc_fp4_dot32_u16_2r(wp0 + g * 16u, wp1 + g * 16u, reinterpret_cast<device const uint4*>(xk + (g << 5)), g0, g1);
      acc0 = fma(g0, nc_e8m0_fp4(ws0[g]), acc0);
      acc1 = fma(g1, nc_e8m0_fp4(ws1[g]), acc1);
    }
  } else {
    for (uint g = lane; g < groups; g += 32u) {
      float g0, g1;
      nc_fp4_dot32_us_2r(wp0 + g * 16u, wp1 + g * 16u, reinterpret_cast<device const uint4*>(xk + (g << 5)), g0, g1);
      acc0 = fma(g0, nc_e8m0_fp4(ws0[g]), acc0);
      acc1 = fma(g1, nc_e8m0_fp4(ws1[g]), acc1);
    }
  }
  const float v0 = simd_sum(acc0), v1 = simd_sum(acc1);
  if (lane == 0u) {
    device bfloat* dst = xout + ulong(k_idx) * a.N + n0;
    dst[0] = bfloat(v0);
    if (live1) dst[1] = bfloat(v1);
  }
}

// Vectorized single-token combine + routed_expert_norm (bfloat4/uint2 loads & stores: 1 iter for L=768).
[[kernel, max_total_threads_per_threadgroup(256)]] void nc_xp_combine_norm_r1(
    device const bfloat* xout [[buffer(0)]],
    device const float* tw [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device bfloat* ynorm [[buffer(3)]],
    constant XpArgs& a [[buffer(4)]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8];
  float w_k[16];
  for (uint k = 0; k < a.topk; ++k) w_k[k] = tw[k];
  const uint N4 = a.N >> 2;
  float4 v_reg[4];
  float ss = 0.0f;
  uint n_loc = 0;
  for (uint d4 = t; d4 < N4; d4 += 256u) {
    float4 s = float4(0.0f);
    for (uint k = 0; k < a.topk; ++k) {
      const uint2 xw = *reinterpret_cast<device const uint2*>(xout + ulong(k) * a.N + (d4 << 2));
      s = fma(float4(w_k[k]), nc_bf16x4(xw), s);
    }
    const float4 v = float4(float(bfloat(s.x)), float(bfloat(s.y)), float(bfloat(s.z)), float(bfloat(s.w)));
    v_reg[n_loc++] = v;
    ss += dot(v, v);
  }
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.0f;
  for (uint i = 0; i < 8; ++i) tot += part[i];
  const float rstd = rsqrt(tot / float(a.N) + 1e-5f);
  n_loc = 0;
  for (uint d4 = t; d4 < N4; d4 += 256u) {
    const float4 o = v_reg[n_loc++] * rstd * nc_load_bf16x4(norm_w + (d4 << 2));
    *reinterpret_cast<device uint2*>(ynorm + (d4 << 2)) =
        uint2(as_type<uint>(bfloat2(bfloat(o.x), bfloat(o.y))),
              as_type<uint>(bfloat2(bfloat(o.z), bfloat(o.w))));
  }
}

// Legacy GPU route planner (backward-compatible with b07e3c4a).
kernel void nc_route_plan(device const uint* ids [[buffer(0)]],
                          device uint* slots [[buffer(1)]],
                          device uint* nslots [[buffer(2)]],
                          device uint* pairs [[buffer(3)]],
                          device uint* where [[buffer(4)]],
                          device uint4* tiles [[buffer(5)]],
                          device uint* ind_args [[buffer(6)]],
                          constant PlanArgs& a [[buffer(7)]],
                          uint t [[thread_index_in_threadgroup]],
                          uint nt [[threads_per_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint count[512], cursor[512];
  threadgroup uint start[512], part_n[16], part_s[16], part_t[16];
  for (uint e = t; e < 512; e += nt) {
    atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
    atomic_store_explicit(&cursor[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    if (e < a.experts) atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n = t < a.experts ? atomic_load_explicit(&count[t], memory_order_relaxed) : 0u;
  const uint nt_e = (n + XP_TM - 1u) / XP_TM;
  const uint before_n = simd_prefix_exclusive_sum(n);
  const uint before_s = simd_prefix_exclusive_sum(n > 0 ? 1u : 0u);
  const uint before_t = simd_prefix_exclusive_sum(nt_e);
  if (lane == 31) {
    part_n[sg] = before_n + n;
    part_s[sg] = before_s + (n > 0 ? 1u : 0u);
    part_t[sg] = before_t + nt_e;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint base_n = 0, base_s = 0, base_t = 0;
  for (uint g = 0; g < sg; ++g) { base_n += part_n[g]; base_s += part_s[g]; base_t += part_t[g]; }
  const uint s_off = base_n + before_n;
  if (t < a.experts) start[t] = s_off;
  if (t < a.experts && n > 0) {
    const uint sidx = base_s + before_s;
    slots[3 * sidx + 0] = t;
    slots[3 * sidx + 1] = s_off;
    slots[3 * sidx + 2] = n;
    const uint t0 = base_t + before_t;
    for (uint ti = 0; ti < nt_e; ++ti) {
      const uint r0 = ti * XP_TM;
      tiles[t0 + ti] = uint4(t, s_off + r0, min(XP_TM, n - r0), 0u);
    }
  }
  if (t == nt - 1) {
    uint total_s = 0, total_t = 0;
    for (uint g = 0; g < nt / 32; ++g) { total_s += part_s[g]; total_t += part_t[g]; }
    nslots[0] = total_s;
    nslots[1] = total_t;
    ind_args[0] = (a.I + 15u) / 16u; ind_args[1] = total_s; ind_args[2] = 1u; ind_args[3] = 0u;
    ind_args[4] = (a.L + 3u) / 4u;   ind_args[5] = total_s; ind_args[6] = 1u; ind_args[7] = 0u;
    ind_args[8] = (a.I + 63u) / 64u; ind_args[9] = total_t; ind_args[10] = 1u; ind_args[11] = 0u;
    ind_args[12] = (a.L + 63u) / 64u; ind_args[13] = total_t; ind_args[14] = 1u; ind_args[15] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = t; p < a.pairs; p += nt) {
    const uint e = ids[p];
    uint pos = NOWHERE;
    if (e < a.experts) {
      pos = start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
      pairs[pos] = p;
    }
    where[p] = pos;
  }
}

// PHASE 4 100% BIT-EXACT PRIVATE 16B-ALIGNED CONTIGUOUS MXFP4 SLAB DECODE KERNELS (r=1..5)

// Single-token slab w1: 128 th (4 SGs), 8l/r = 16 rows/TG (2,560 TGs, zero TGSM barrier, 0-ULP exact).
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_r1_slab(
    device const bfloat* X [[buffer(0)]],
    device const uchar* w1p_slab [[buffer(1)]],
    device const uchar* w1s_slab [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* act [[buffer(4)]],
    constant XpSlabArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint k_idx = tg.y;
  if (k_idx >= a.topk) return;
  const uint n = (tg.x * 4u + sg) * 4u + (lane >> 3);
  const uint c = lane & 7u;
  if (n >= a.N) return;
  const uint e = topk_ids[k_idx];
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const uchar* wp = w1p_slab + ulong(e) * a.w1p_stride + ulong(n) * rowb;
  device const uchar* ws = w1s_slab + ulong(e) * a.w1s_stride + ulong(n) * groups;
  float acc = 0.0f;
  for (uint g = c; g < groups; g += 8u) {
    acc = fma(nc_fp4_dot32_u16(wp + g * 16u, reinterpret_cast<device const uint4*>(X + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
  }
  const float v = nc_tree8(acc);
  if (c == 0u) act[ulong(k_idx) * a.N + n] = bfloat(nc_clamped_relu2(v, a.clamp_scale));
}

// Single-token slab w2: 64 th (2 SGs), ultra-lean 1 row/SG = 2 rows/TG (min registers -> max occupancy).
[[kernel, max_total_threads_per_threadgroup(64)]] void nc_xp_w2_r1_slab(
    device const bfloat* act [[buffer(0)]],
    device const uchar* w2p_slab [[buffer(1)]],
    device const uchar* w2s_slab [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* xout [[buffer(4)]],
    constant XpSlabArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint k_idx = tg.y;
  if (k_idx >= a.topk) return;
  const uint n = tg.x * 2u + sg;
  if (n >= a.N) return;
  const uint e = topk_ids[k_idx];
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const bfloat* xk = act + ulong(k_idx) * a.K;
  device const uchar* wp = w2p_slab + ulong(e) * a.w2p_stride + ulong(n) * rowb;
  device const uchar* ws = w2s_slab + ulong(e) * a.w2s_stride + ulong(n) * groups;
  float acc = 0.0f;
  for (uint g = lane; g < groups; g += 32u) {
    acc = fma(nc_fp4_dot32_u16(wp + g * 16u, reinterpret_cast<device const uint4*>(xk + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
  }
  const float v = simd_sum(acc);
  if (lane == 0u) xout[ulong(k_idx) * a.N + n] = bfloat(v);
}

template <int RN>
inline void nc_w1_slab_run(device const bfloat* const thread (&xp)[RN], device const uchar* wp, device const uchar* ws,
                           device bfloat* act, uint groups, uint N, uint first_r0, uint n, uint c, bool live, float cs) {
  float acc[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = 0.0f;
  for (uint g = c; g < groups; g += 8u) nc_fp4_dot32_u16_rn<RN>(wp + g * 16u, nc_e8m0_fp4(ws[g]), xp, g << 5, acc);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) {
    const float v = nc_tree8(acc[r]);
    if (c == 0u && live) act[ulong(first_r0 + uint(r)) * N + n] = bfloat(nc_clamped_relu2(v, cs));
  }
}

template <int RN>
inline void nc_w2_slab_run_seq(device const bfloat* x0, device const uchar* wp, device const uchar* ws,
                               device bfloat* xout, uint K, uint groups, uint N, uint first_r0, uint n, uint lane) {
  float acc[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = 0.0f;
  for (uint g = lane; g < groups; g += 32u) nc_fp4_dot32_u16_seq_rn<RN>(wp + g * 16u, nc_e8m0_fp4(ws[g]), x0, K, g << 5, acc);
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u) xout[ulong(first_r0 + uint(r)) * N + n] = bfloat(v);
  }
}

// Templated slab w1 (MAX_M=4 lean m<=4 skips count>=5 for concurrent NAX8/NAX16; MAX_M=0 full fallback).
template <uint MAX_M>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_slab_impl(
    device const bfloat* X [[buffer(0)]], device const uchar* w1p_slab [[buffer(1)]],
    device const uchar* w1s_slab [[buffer(2)]], device const uint* slots [[buffer(3)]],
    device const uint* nslots [[buffer(4)]], device const uint* pairs [[buffer(5)]],
    device bfloat* act [[buffer(6)]], constant XpSlabArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint count = slots[3u * tg.y + 2u];
  if constexpr (MAX_M > 0u) { if (count > MAX_M) return; }
  const uint sg_base = (tg.x * 4u + sg) * 4u;
  if (sg_base >= a.N) return;
  const uint n = sg_base + (lane >> 3), c = lane & 7u;
  const bool live = n < a.N;
  const uint e = slots[3u * tg.y + 0u], first = slots[3u * tg.y + 1u];
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const uchar* wp = w1p_slab + ulong(e) * a.w1p_stride + ulong(live ? n : 0u) * rowb;
  device const uchar* ws = w1s_slab + ulong(e) * a.w1s_stride + ulong(live ? n : 0u) * groups;
  if (count == 1u) {
    device const bfloat* xr = X + ulong(pairs[first] / a.topk) * a.K;
    float acc = 0.0f;
    for (uint g = c; g < groups; g += 8u)
      acc = fma(nc_fp4_dot32_u16(wp + g * 16u, reinterpret_cast<device const uint4*>(xr + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
    const float v = nc_tree8(acc);
    if (c == 0u && live) act[ulong(first) * a.N + n] = bfloat(nc_clamped_relu2(v, a.clamp_scale));
    return;
  }
  const uint step = (MAX_M == 4u) ? 4u : 8u;
  for (uint r0 = 0; r0 < count; r0 += step) {
    const uint rn = (MAX_M == 4u) ? count : min(8u, count - r0);
    if (rn == 2u) {
      device const bfloat* xp[2] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K };
      nc_w1_slab_run<2>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
    } else if (rn == 3u) {
      device const bfloat* xp[3] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K, X + ulong(pairs[first+r0+2]/a.topk)*a.K };
      nc_w1_slab_run<3>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
    } else if (rn == 4u || MAX_M == 4u) {
      device const bfloat* xp[4] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K, X + ulong(pairs[first+r0+2]/a.topk)*a.K, X + ulong(pairs[first+r0+3]/a.topk)*a.K };
      nc_w1_slab_run<4>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
    } else if constexpr (MAX_M != 4u) {
      if (rn == 5u) {
        device const bfloat* xp[5] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K, X + ulong(pairs[first+r0+2]/a.topk)*a.K, X + ulong(pairs[first+r0+3]/a.topk)*a.K, X + ulong(pairs[first+r0+4]/a.topk)*a.K };
        nc_w1_slab_run<5>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
      } else if (rn == 6u) {
        device const bfloat* xp[6] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K, X + ulong(pairs[first+r0+2]/a.topk)*a.K, X + ulong(pairs[first+r0+3]/a.topk)*a.K, X + ulong(pairs[first+r0+4]/a.topk)*a.K, X + ulong(pairs[first+r0+5]/a.topk)*a.K };
        nc_w1_slab_run<6>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
      } else if (rn == 7u) {
        device const bfloat* xp[7] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K, X + ulong(pairs[first+r0+2]/a.topk)*a.K, X + ulong(pairs[first+r0+3]/a.topk)*a.K, X + ulong(pairs[first+r0+4]/a.topk)*a.K, X + ulong(pairs[first+r0+5]/a.topk)*a.K, X + ulong(pairs[first+r0+6]/a.topk)*a.K };
        nc_w1_slab_run<7>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
      } else if (rn == 8u) {
        device const bfloat* xp[8] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K, X + ulong(pairs[first+r0+2]/a.topk)*a.K, X + ulong(pairs[first+r0+3]/a.topk)*a.K, X + ulong(pairs[first+r0+4]/a.topk)*a.K, X + ulong(pairs[first+r0+5]/a.topk)*a.K, X + ulong(pairs[first+r0+6]/a.topk)*a.K, X + ulong(pairs[first+r0+7]/a.topk)*a.K };
        nc_w1_slab_run<8>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
      } else {
        device const bfloat* xr = X + ulong(pairs[first + r0] / a.topk) * a.K;
        float acc = 0.0f;
        for (uint g = c; g < groups; g += 8u)
          acc = fma(nc_fp4_dot32_u16(wp + g * 16u, reinterpret_cast<device const uint4*>(xr + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
        const float v = nc_tree8(acc);
        if (c == 0u && live) act[ulong(first + r0) * a.N + n] = bfloat(nc_clamped_relu2(v, a.clamp_scale));
      }
    }
    if constexpr (MAX_M == 4u) break;
  }
}

template [[host_name("nc_xp_w1_m14_slab")]] kernel void nc_xp_w1_slab_impl<4u>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device const uint*, device const uint*, device bfloat*, constant XpSlabArgs&, uint2, uint, uint);
template [[host_name("nc_xp_w1_rp5_slab")]] kernel void nc_xp_w1_slab_impl<0u>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device const uint*, device const uint*, device bfloat*, constant XpSlabArgs&, uint2, uint, uint);

// Templated slab w2 (MAX_M=4 lean m<=4; MAX_M=8 skips count>=9 for concurrent NAX16; MAX_M=0 full fallback).
template <uint MAX_M>
[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w2_slab_impl(
    device const bfloat* act [[buffer(0)]], device const uchar* w2p_slab [[buffer(1)]],
    device const uchar* w2s_slab [[buffer(2)]], device const uint* slots [[buffer(3)]],
    device const uint* nslots [[buffer(4)]], device const uint* pairs [[buffer(5)]],
    device bfloat* xout [[buffer(6)]], constant XpSlabArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint count = slots[3u * tg.y + 2u];
  if constexpr (MAX_M > 0u) { if (count > MAX_M) return; }
  const uint n = tg.x * 4u + sg;
  if (n >= a.N) return;
  const uint e = slots[3u * tg.y + 0u], first = slots[3u * tg.y + 1u];
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const uchar* wp = w2p_slab + ulong(e) * a.w2p_stride + ulong(n) * rowb;
  device const uchar* ws = w2s_slab + ulong(e) * a.w2s_stride + ulong(n) * groups;
  if (count == 1u) {
    device const bfloat* xk = act + ulong(first) * a.K;
    float acc = 0.0f;
    for (uint g = lane; g < groups; g += 32u)
      acc = fma(nc_fp4_dot32_u16(wp + g * 16u, reinterpret_cast<device const uint4*>(xk + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
    const float v = simd_sum(acc);
    if (lane == 0u) xout[ulong(first) * a.N + n] = bfloat(v);
    return;
  }
  for (uint r0 = 0; r0 < count; r0 += 8u) {
    const uint rn = (MAX_M > 0u) ? count : min(8u, count - r0);
    device const bfloat* x0 = act + ulong(first + r0) * a.K;
    if (rn == 2u) { nc_w2_slab_run_seq<2>(x0, wp, ws, xout, a.K, groups, a.N, first + r0, n, lane); }
    else if (rn == 3u) { nc_w2_slab_run_seq<3>(x0, wp, ws, xout, a.K, groups, a.N, first + r0, n, lane); }
    else if (rn == 4u || MAX_M == 4u) { nc_w2_slab_run_seq<4>(x0, wp, ws, xout, a.K, groups, a.N, first + r0, n, lane); }
    else if constexpr (MAX_M != 4u) {
      if (rn == 5u) { nc_w2_slab_run_seq<5>(x0, wp, ws, xout, a.K, groups, a.N, first + r0, n, lane); }
      else if (rn == 6u) { nc_w2_slab_run_seq<6>(x0, wp, ws, xout, a.K, groups, a.N, first + r0, n, lane); }
      else if (rn == 7u) { nc_w2_slab_run_seq<7>(x0, wp, ws, xout, a.K, groups, a.N, first + r0, n, lane); }
      else if (rn == 8u || MAX_M == 8u) { nc_w2_slab_run_seq<8>(x0, wp, ws, xout, a.K, groups, a.N, first + r0, n, lane); }
      else {
        float acc = 0.0f;
        for (uint g = lane; g < groups; g += 32u)
          acc = fma(nc_fp4_dot32_u16(wp + g * 16u, reinterpret_cast<device const uint4*>(x0 + (g << 5))), nc_e8m0_fp4(ws[g]), acc);
        const float v = simd_sum(acc);
        if (lane == 0u) xout[ulong(first + r0) * a.N + n] = bfloat(v);
      }
    }
    if constexpr (MAX_M > 0u) break;
  }
}

template [[host_name("nc_xp_w2_m14_slab")]] kernel void nc_xp_w2_slab_impl<4u>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device const uint*, device const uint*, device bfloat*, constant XpSlabArgs&, uint2, uint, uint);
template [[host_name("nc_xp_w2_m18_slab")]] kernel void nc_xp_w2_slab_impl<8u>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device const uint*, device const uint*, device bfloat*, constant XpSlabArgs&, uint2, uint, uint);
template [[host_name("nc_xp_w2_rp5_slab")]] kernel void nc_xp_w2_slab_impl<0u>(device const bfloat*, device const uchar*, device const uchar*, device const uint*, device const uint*, device const uint*, device bfloat*, constant XpSlabArgs&, uint2, uint, uint);

// Legacy ExpertPtrs rp4 wrappers (upgraded with parallel half2 + u16 fix on rn==1 tail).
template <int RN>
inline void nc_w1_rp4_run(device const bfloat* const thread (&xp)[RN], device const uchar* wp, device const uchar* ws,
                          device bfloat* act, uint groups, uint N, uint first_r0, uint n, uint c, bool live, float cs) {
  float acc[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = 0.0f;
  if ((reinterpret_cast<ulong>(wp) & 15ul) == 0ul) {
    for (uint g = c; g < groups; g += 8u) nc_fp4_dot32_u16_rn<RN>(wp + g * 16u, nc_e8m0_fp4(ws[g]), xp, g << 5, acc);
  } else {
    for (uint g = c; g < groups; g += 8u) nc_fp4_dot32_us_rn<RN>(wp + g * 16u, nc_e8m0_fp4(ws[g]), xp, g << 5, acc);
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) {
    const float v = nc_tree8(acc[r]);
    if (c == 0u && live) act[ulong(first_r0 + uint(r)) * N + n] = bfloat(nc_clamped_relu2(v, cs));
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w1_rp4(
    device const bfloat* X [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* act [[buffer(5)]],
    constant XpArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint sg_base = (tg.x * 4u + sg) * 4u;
  if (sg_base >= a.N) return;
  const uint n = sg_base + (lane >> 3), c = lane & 7u;
  const bool live = n < a.N;
  const uint e = slots[3u * tg.y + 0u], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const ExpertPtrs w = table[e];
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const uchar* wp = w.w1p + ulong(live ? n : 0u) * rowb;
  device const uchar* ws = w.w1s + ulong(live ? n : 0u) * groups;
  for (uint r0 = 0; r0 < count; r0 += 4u) {
    const uint rn = min(4u, count - r0);
    if (rn == 1u) {
      device const bfloat* xp[1] = { X + ulong(pairs[first + r0] / a.topk) * a.K };
      nc_w1_rp4_run<1>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
    } else if (rn == 2u) {
      device const bfloat* xp[2] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K };
      nc_w1_rp4_run<2>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
    } else if (rn == 3u) {
      device const bfloat* xp[3] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K,
                                     X + ulong(pairs[first+r0+2]/a.topk)*a.K };
      nc_w1_rp4_run<3>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
    } else {
      device const bfloat* xp[4] = { X + ulong(pairs[first+r0]/a.topk)*a.K, X + ulong(pairs[first+r0+1]/a.topk)*a.K,
                                     X + ulong(pairs[first+r0+2]/a.topk)*a.K, X + ulong(pairs[first+r0+3]/a.topk)*a.K };
      nc_w1_rp4_run<4>(xp, wp, ws, act, groups, a.N, first + r0, n, c, live, a.clamp_scale);
    }
  }
}

template <int RN>
inline void nc_w2_rp4_run(device const bfloat* const thread (&xp)[RN], device const uchar* wp, device const uchar* ws,
                          device bfloat* xout, uint groups, uint N, uint first_r0, uint n, uint lane) {
  float acc[RN];
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) acc[r] = 0.0f;
  if ((reinterpret_cast<ulong>(wp) & 15ul) == 0ul) {
    for (uint g = lane; g < groups; g += 32u) nc_fp4_dot32_u16_rn<RN>(wp + g * 16u, nc_e8m0_fp4(ws[g]), xp, g << 5, acc);
  } else {
    for (uint g = lane; g < groups; g += 32u) nc_fp4_dot32_us_rn<RN>(wp + g * 16u, nc_e8m0_fp4(ws[g]), xp, g << 5, acc);
  }
  #pragma clang loop unroll(full)
  for (int r = 0; r < RN; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u) xout[ulong(first_r0 + uint(r)) * N + n] = bfloat(v);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nc_xp_w2_rp4(
    device const bfloat* act [[buffer(0)]], device const ExpertPtrs* table [[buffer(1)]],
    device const uint* slots [[buffer(2)]], device const uint* nslots [[buffer(3)]],
    device const uint* pairs [[buffer(4)]], device bfloat* xout [[buffer(5)]],
    constant XpArgs& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= nslots[0]) return;
  const uint n = tg.x * 4u + sg;
  if (n >= a.N) return;
  const uint e = slots[3u * tg.y + 0u], first = slots[3u * tg.y + 1u], count = slots[3u * tg.y + 2u];
  const ExpertPtrs w = table[e];
  const uint rowb = a.K >> 1, groups = a.K >> 5;
  device const uchar* wp = w.w2p + ulong(n) * rowb;
  device const uchar* ws = w.w2s + ulong(n) * groups;
  for (uint r0 = 0; r0 < count; r0 += 4u) {
    const uint rn = min(4u, count - r0);
    if (rn == 1u) {
      device const bfloat* xp[1] = { act + ulong(first + r0) * a.K };
      nc_w2_rp4_run<1>(xp, wp, ws, xout, groups, a.N, first + r0, n, lane);
    } else if (rn == 2u) {
      device const bfloat* xp[2] = { act + ulong(first+r0)*a.K, act + ulong(first+r0+1)*a.K };
      nc_w2_rp4_run<2>(xp, wp, ws, xout, groups, a.N, first + r0, n, lane);
    } else if (rn == 3u) {
      device const bfloat* xp[3] = { act + ulong(first+r0)*a.K, act + ulong(first+r0+1)*a.K, act + ulong(first+r0+2)*a.K };
      nc_w2_rp4_run<3>(xp, wp, ws, xout, groups, a.N, first + r0, n, lane);
    } else {
      device const bfloat* xp[4] = { act + ulong(first+r0)*a.K, act + ulong(first+r0+1)*a.K,
                                     act + ulong(first+r0+2)*a.K, act + ulong(first+r0+3)*a.K };
      nc_w2_rp4_run<4>(xp, wp, ws, xout, groups, a.N, first + r0, n, lane);
    }
  }
}
