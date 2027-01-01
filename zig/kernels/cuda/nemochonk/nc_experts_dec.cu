#include "nc_experts_common.cuh"

// Accumulate 32 MXFP4 weights (two adjacent output rows) against 32 BF16 activations in shared memory.
__device__ __forceinline__ void nc_xp_fp4_accum32(
    uint4 q0, uint4 q1, float sc0, float sc1, const uint4* xq, float& acc0, float& acc1) {
  float g0 = 0.0f, g1 = 0.0f;
  { const uint4 xv = xq[0]; const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y)), xb = nc_bf16x4(make_uint2(xv.z, xv.w));
    g0 = nc_fp4_dot8(q0.x, xa, xb, g0); g1 = nc_fp4_dot8(q1.x, xa, xb, g1); }
  { const uint4 xv = xq[1]; const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y)), xb = nc_bf16x4(make_uint2(xv.z, xv.w));
    g0 = nc_fp4_dot8(q0.y, xa, xb, g0); g1 = nc_fp4_dot8(q1.y, xa, xb, g1); }
  { const uint4 xv = xq[2]; const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y)), xb = nc_bf16x4(make_uint2(xv.z, xv.w));
    g0 = nc_fp4_dot8(q0.z, xa, xb, g0); g1 = nc_fp4_dot8(q1.z, xa, xb, g1); }
  { const uint4 xv = xq[3]; const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y)), xb = nc_bf16x4(make_uint2(xv.z, xv.w));
    g0 = nc_fp4_dot8(q0.w, xa, xb, g0); g1 = nc_fp4_dot8(q1.w, xa, xb, g1); }
  acc0 = fmaf(g0, sc0, acc0);
  acc1 = fmaf(g1, sc1, acc1);
}

__device__ __forceinline__ float nc_fp4_dot8_f(
    float4 xa, float4 xb, float2 f0, float2 f1, float2 f2, float2 f3, float a) {
  a = fmaf(xa.x, f0.x, a); a = fmaf(xa.y, f0.y, a); a = fmaf(xa.z, f1.x, a); a = fmaf(xa.w, f1.y, a);
  a = fmaf(xb.x, f2.x, a); a = fmaf(xb.y, f2.y, a); a = fmaf(xb.z, f3.x, a); a = fmaf(xb.w, f3.y, a);
  return a;
}

__device__ __forceinline__ void nc_xp_store_pair(__nv_bfloat16* dst, float v0, float v1, bool has1) {
  if (has1 && ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u)) {
    *reinterpret_cast<uint32_t*>(dst) = nc_pack_bf2_u32(v0, v1);
  } else {
    dst[0] = __float2bfloat16(v0);
    if (has1) dst[1] = __float2bfloat16(v1);
  }
}

// Single-row MXFP4 w2 core: cp.async act into SMEM overlapped with evict-first weight prologue + K-prefetch.
__device__ __forceinline__ void nc_xp_w2_1row_run(
    uint4 (&sm_x)[512], const __nv_bfloat16* act_row, const uint8_t* wp0, const uint8_t* ws0,
    const uint8_t* wp1, const uint8_t* ws1, __nv_bfloat16* xout_row,
    uint32_t K, uint32_t n0, bool live0, bool has1, uint32_t tid, uint32_t lane, uint64_t ev_pol) {
  const uint32_t groups = K >> 5;
  const uint32_t x_u4 = K >> 3;
  const bool use_smem = (x_u4 <= 512u) && ((reinterpret_cast<uintptr_t>(act_row) & 15u) == 0u);
  const uint4* xsrc = reinterpret_cast<const uint4*>(act_row);
  if (use_smem) {
    for (uint32_t i = tid; i < x_u4; i += 128u) nc_cp_async_cg_16(&sm_x[i], xsrc + i);
    nc_cp_async_commit();
  }
  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint8_t s0 = 0u, s1 = 0u;
  if (live0 && lane < groups) {
    q0 = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp0 + lane * 16u), ev_pol);
    q1 = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp1 + lane * 16u), ev_pol);
    s0 = __ldg(ws0 + lane);
    s1 = __ldg(ws1 + lane);
  }
  if (use_smem) { nc_cp_async_wait<0>(); __syncthreads(); }
  if (!live0) return;
  const uint4* xbuf = use_smem ? sm_x : xsrc;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t g = lane; g < groups; g += 32u) {
    uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
    uint8_t s0_n = 0u, s1_n = 0u;
    const bool has_nxt = (g + 32u < groups);
    if (has_nxt) {
      q0_n = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp0 + (g + 32u) * 16u), ev_pol);
      q1_n = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp1 + (g + 32u) * 16u), ev_pol);
      s0_n = __ldg(ws0 + g + 32u);
      s1_n = __ldg(ws1 + g + 32u);
    }
    nc_xp_fp4_accum32(q0, q1, nc_e8m0_fp4(s0), nc_e8m0_fp4(s1), xbuf + g * 4u, acc0, acc1);
    if (has_nxt) { q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n; }
  }
  const float v0 = nc_warp_sum(acc0), v1 = nc_warp_sum(acc1);
  if (lane == 0u) nc_xp_store_pair(xout_row + n0, v0, v1, has1);
}

// Single-token MXFP4 w1: streaming evict-first weights, K-prefetch, vectorized stores, PDL. Grid: ((N+31)/32, topk).
extern "C" __global__ void __launch_bounds__(128) nc_xp_w1_r1(
    const __nv_bfloat16* __restrict__ X,
    const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ act,
    XpArgs a) {
  qmm_frag::grid_launch();
  __shared__ uint4 sm_x[96];
  const uint32_t k_idx = blockIdx.y;
  if (k_idx >= a.topk) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 8u + (lane >> 3) * 2u;
  const uint32_t n1 = n0 + 1u;
  const bool live0 = n0 < a.N;
  const bool has1 = n1 < a.N;
  const uint32_t c = lane & 7u;
  const uint32_t rowb = a.K >> 1;
  const uint32_t groups = a.K >> 5;
  const uint64_t ev_pol = tf_common::ld_nc_evict_pol();

  qmm_frag::grid_wait();
  const ExpertPtrs w = table[topk_ids[k_idx]];
  const uint8_t* wp0 = w.w1p + static_cast<uint64_t>(live0 ? n0 : 0u) * rowb;
  const uint8_t* ws0 = w.w1s + static_cast<uint64_t>(live0 ? n0 : 0u) * groups;
  const uint8_t* wp1 = w.w1p + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * rowb;
  const uint8_t* ws1 = w.w1s + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * groups;

  uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
  uint8_t s0 = 0u, s1 = 0u;
  if (live0 && c < groups) {
    q0 = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp0 + c * 16u), ev_pol);
    q1 = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp1 + c * 16u), ev_pol);
    s0 = __ldg(ws0 + c);
    s1 = __ldg(ws1 + c);
  }
  if (tid < (a.K >> 3)) sm_x[tid] = reinterpret_cast<const uint4*>(X)[tid];
  __syncthreads();
  if (!live0) return;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t g = c; g < groups; g += 8u) {
    uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
    uint8_t s0_n = 0u, s1_n = 0u;
    const bool has_nxt = (g + 8u < groups);
    if (has_nxt) {
      q0_n = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp0 + (g + 8u) * 16u), ev_pol);
      q1_n = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp1 + (g + 8u) * 16u), ev_pol);
      s0_n = __ldg(ws0 + g + 8u);
      s1_n = __ldg(ws1 + g + 8u);
    }
    nc_xp_fp4_accum32(q0, q1, nc_e8m0_fp4(s0), nc_e8m0_fp4(s1), sm_x + g * 4u, acc0, acc1);
    if (has_nxt) { q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n; }
  }
  const float v0 = nc_tree8(acc0), v1 = nc_tree8(acc1);
  if (c == 0u) {
    const uint64_t base = static_cast<uint64_t>(k_idx) * a.N;
    nc_xp_store_pair(act + base + n0, nc_clamped_relu2(v0, a.clamp_scale), nc_clamped_relu2(v1, a.clamp_scale), has1);
  }
}

// Single-token MXFP4 w2: streaming evict-first weights, SMEM act cp.async, K-prefetch, PDL.
extern "C" __global__ void __launch_bounds__(128) nc_xp_w2_r1(
    const __nv_bfloat16* __restrict__ act,
    const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ xout,
    XpArgs a) {
  qmm_frag::grid_launch();
  __shared__ uint4 sm_x[512];
  const uint32_t k_idx = blockIdx.y;
  if (k_idx >= a.topk) return;
  const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u, n1 = n0 + 1u;
  const bool live0 = n0 < a.N, has1 = n1 < a.N;
  const uint32_t rowb = a.K >> 1, groups = a.K >> 5;
  const uint64_t ev_pol = tf_common::ld_nc_evict_pol();
  qmm_frag::grid_wait();
  const ExpertPtrs w = table[topk_ids[k_idx]];
  const uint8_t* wp0 = w.w2p + static_cast<uint64_t>(live0 ? n0 : 0u) * rowb;
  const uint8_t* ws0 = w.w2s + static_cast<uint64_t>(live0 ? n0 : 0u) * groups;
  const uint8_t* wp1 = w.w2p + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * rowb;
  const uint8_t* ws1 = w.w2s + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * groups;
  nc_xp_w2_1row_run(sm_x, act + static_cast<uint64_t>(k_idx) * a.K, wp0, ws0, wp1, ws1,
                    xout + static_cast<uint64_t>(k_idx) * a.N, a.K, n0, live0, has1, tid, lane, ev_pol);
}

// Single-token combine + RMSNorm 768 (uint4 vectorized + norm_w preload + 0-ULP + PDL).
extern "C" __global__ void __launch_bounds__(256) nc_xp_combine_norm_r1(
    const __nv_bfloat16* __restrict__ xout,
    const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ ynorm,
    XpArgs a) {
  qmm_frag::grid_launch();
  __shared__ float part[8], sm_w[16], sm_v[768];
  const uint32_t t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  const bool vec768 = (a.N == 768u) &&
      (((reinterpret_cast<uintptr_t>(xout) | reinterpret_cast<uintptr_t>(norm_w) | reinterpret_cast<uintptr_t>(ynorm)) & 15u) == 0u);
  uint4 nwv = make_uint4(0u, 0u, 0u, 0u);
  if (vec768 && t < 96u) nwv = __ldg(reinterpret_cast<const uint4*>(norm_w) + t);
  qmm_frag::grid_wait();
  if (t < a.topk) sm_w[t] = tw[t];
  __syncthreads();

  if (vec768) {
    if (t < 96u) {
      float4 sa = make_float4(0.0f, 0.0f, 0.0f, 0.0f), sb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (uint32_t k = 0u; k < a.topk; ++k) {
        const float wk = sm_w[k];
        const uint4 xv = reinterpret_cast<const uint4*>(xout + static_cast<uint64_t>(k) * 768u)[t];
        const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y)), xb = nc_bf16x4(make_uint2(xv.z, xv.w));
        sa.x = fmaf(wk, xa.x, sa.x); sa.y = fmaf(wk, xa.y, sa.y); sa.z = fmaf(wk, xa.z, sa.z); sa.w = fmaf(wk, xa.w, sa.w);
        sb.x = fmaf(wk, xb.x, sb.x); sb.y = fmaf(wk, xb.y, sb.y); sb.z = fmaf(wk, xb.z, sb.z); sb.w = fmaf(wk, xb.w, sb.w);
      }
      *reinterpret_cast<float4*>(sm_v + t * 8u) = nc_round_bf4(sa);
      *reinterpret_cast<float4*>(sm_v + t * 8u + 4u) = nc_round_bf4(sb);
    }
    __syncthreads();
    const float v0 = sm_v[t], v1 = sm_v[t + 256u], v2 = sm_v[t + 512u];
    const float ss = nc_warp_sum(fmaf(v2, v2, fmaf(v1, v1, v0 * v0)));
    if (lane == 0u) part[sg] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) tot += part[i];
    const float rstd = rsqrtf(tot / 768.0f + 1e-5f);
    if (t < 96u) {
      const float4 nwa = nc_bf16x4(make_uint2(nwv.x, nwv.y)), nwb = nc_bf16x4(make_uint2(nwv.z, nwv.w));
      const float4 va = *reinterpret_cast<const float4*>(sm_v + t * 8u), vb = *reinterpret_cast<const float4*>(sm_v + t * 8u + 4u);
      const uint2 o0 = nc_pack_bf4(make_float4(va.x * rstd * nwa.x, va.y * rstd * nwa.y, va.z * rstd * nwa.z, va.w * rstd * nwa.w));
      const uint2 o1 = nc_pack_bf4(make_float4(vb.x * rstd * nwb.x, vb.y * rstd * nwb.y, vb.z * rstd * nwb.z, vb.w * rstd * nwb.w));
      reinterpret_cast<uint4*>(ynorm)[t] = make_uint4(o0.x, o0.y, o1.x, o1.y);
    }
    return;
  }

  auto combine_d = [&](uint32_t d) -> float {
    float s = 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) s = fmaf(sm_w[k], __bfloat162float(xout[static_cast<uint64_t>(k) * a.N + d]), s);
    return nc_bf16_round(s);
  };

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  float ss = 0.0f;
  if (t < a.N) { v0 = combine_d(t); ss = fmaf(v0, v0, ss); }
  if (t + 256u < a.N) { v1 = combine_d(t + 256u); ss = fmaf(v1, v1, ss); }
  if (t + 512u < a.N) { v2 = combine_d(t + 512u); ss = fmaf(v2, v2, ss); }
  if (t + 768u < a.N) { v3 = combine_d(t + 768u); ss = fmaf(v3, v3, ss); }
  ss = nc_warp_sum(ss);
  if (lane == 0u) part[sg] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) tot += part[i];
  const float rstd = rsqrtf(tot / static_cast<float>(a.N) + 1e-5f);
  if (t < a.N) ynorm[t] = __float2bfloat16(v0 * rstd * __bfloat162float(__ldg(norm_w + t)));
  if (t + 256u < a.N) ynorm[t + 256u] = __float2bfloat16(v1 * rstd * __bfloat162float(__ldg(norm_w + t + 256u)));
  if (t + 512u < a.N) ynorm[t + 512u] = __float2bfloat16(v2 * rstd * __bfloat162float(__ldg(norm_w + t + 512u)));
  if (t + 768u < a.N) ynorm[t + 768u] = __float2bfloat16(v3 * rstd * __bfloat162float(__ldg(norm_w + t + 768u)));
}

// Route plan: groups pairs by expert ID into slots, nslots, pairs, where, and 32-row MMA tiles.
extern "C" __global__ void __launch_bounds__(512) nc_route_plan(
    const uint32_t* __restrict__ ids,
    uint32_t* __restrict__ slots,
    uint32_t* __restrict__ nslots,
    uint32_t* __restrict__ pairs,
    uint32_t* __restrict__ where,
    uint4* __restrict__ tiles,
    PlanArgs a) {
  qmm_frag::grid_launch();
  __shared__ uint32_t count[512], cursor[512], start[512];
  __shared__ uint32_t part_n[16], part_s[16], part_t[16];
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;

  count[t] = 0u;
  cursor[t] = 0u;
  qmm_frag::grid_wait();
  __syncthreads();
  for (uint32_t p = t; p < a.pairs; p += 512u) {
    const uint32_t e = ids[p];
    if (e < a.experts) atomicAdd(&count[e], 1u);
  }
  __syncthreads();

  const uint32_t n = (t < a.experts) ? count[t] : 0u;
  const uint32_t nt_e = (n + XP_TM - 1u) / XP_TM;
  const uint32_t before_n = nc_warp_excl_scan_u32(n, lane);
  const uint32_t before_s = nc_warp_excl_scan_u32(n > 0u ? 1u : 0u, lane);
  const uint32_t before_t = nc_warp_excl_scan_u32(nt_e, lane);
  if (lane == 31u) {
    part_n[sg] = before_n + n;
    part_s[sg] = before_s + (n > 0u ? 1u : 0u);
    part_t[sg] = before_t + nt_e;
  }
  __syncthreads();

  uint32_t base_n = 0u, base_s = 0u, base_t = 0u;
  for (uint32_t g = 0u; g < sg; ++g) {
    base_n += part_n[g];
    base_s += part_s[g];
    base_t += part_t[g];
  }
  const uint32_t s_off = base_n + before_n;
  if (t < a.experts) start[t] = s_off;
  if (t < a.experts && n > 0u) {
    const uint32_t sidx = base_s + before_s;
    slots[3u * sidx + 0u] = t;
    slots[3u * sidx + 1u] = s_off;
    slots[3u * sidx + 2u] = n;
    const uint32_t t0 = base_t + before_t;
    for (uint32_t ti = 0u; ti < nt_e; ++ti) {
      const uint32_t r0 = ti * XP_TM;
      const uint32_t rem = n - r0;
      tiles[t0 + ti] = make_uint4(t, s_off + r0, rem < XP_TM ? rem : XP_TM, 0u);
    }
  }
  if (t == 511u) {
    uint32_t total_s = 0u, total_t = 0u;
    for (uint32_t g = 0u; g < 16u; ++g) { total_s += part_s[g]; total_t += part_t[g]; }
    nslots[0] = total_s;
    nslots[1] = total_t;
  }
  __syncthreads();

  for (uint32_t p = t; p < a.pairs; p += 512u) {
    const uint32_t e = ids[p];
    uint32_t pos = NOWHERE;
    if (e < a.experts) {
      pos = start[e] + atomicAdd(&cursor[e], 1u);
      pairs[pos] = p;
    }
    where[p] = pos;
  }
}

template <int RN>
__device__ __forceinline__ void nc_w1_rp4_smem_run(
    const uint4 (&sm_x)[4][96], const uint8_t* wp0, const uint8_t* ws0,
    const uint8_t* wp1, const uint8_t* ws1, __nv_bfloat16* act,
    uint32_t groups, uint32_t N, uint32_t first_r0, uint32_t n0, bool has1,
    uint32_t c, float clamp_scale) {
  const uint64_t ev_pol = tf_common::ld_nc_evict_pol();
  float acc0[RN], acc1[RN];
#pragma unroll
  for (int r = 0; r < RN; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
  if (c < groups) {
    uint4 q0 = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp0 + c * 16u), ev_pol);
    uint4 q1 = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp1 + c * 16u), ev_pol);
    uint8_t s0 = __ldg(ws0 + c), s1 = __ldg(ws1 + c);
    for (uint32_t g = c; g < groups; g += 8u) {
      uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
      uint8_t s0_n = 0u, s1_n = 0u;
      const bool has_nxt = (g + 8u < groups);
      if (has_nxt) {
        q0_n = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp0 + (g + 8u) * 16u), ev_pol);
        q1_n = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp1 + (g + 8u) * 16u), ev_pol);
        s0_n = __ldg(ws0 + g + 8u);
        s1_n = __ldg(ws1 + g + 8u);
      }
      const float sc0 = nc_e8m0_fp4(s0), sc1 = nc_e8m0_fp4(s1);
      float g0[RN], g1[RN];
#pragma unroll
      for (int r = 0; r < RN; ++r) { g0[r] = 0.0f; g1[r] = 0.0f; }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w0 = (j == 0) ? q0.x : (j == 1 ? q0.y : (j == 2 ? q0.z : q0.w));
        const uint32_t w1 = (j == 0) ? q1.x : (j == 1 ? q1.y : (j == 2 ? q1.z : q1.w));
        const float2 f0 = nc_fp4_pair(w0 & 0xFFu), f1 = nc_fp4_pair((w0 >> 8) & 0xFFu);
        const float2 f2 = nc_fp4_pair((w0 >> 16) & 0xFFu), f3 = nc_fp4_pair(w0 >> 24);
        const float2 h0 = nc_fp4_pair(w1 & 0xFFu), h1 = nc_fp4_pair((w1 >> 8) & 0xFFu);
        const float2 h2 = nc_fp4_pair((w1 >> 16) & 0xFFu), h3 = nc_fp4_pair(w1 >> 24);
#pragma unroll
        for (int r = 0; r < RN; ++r) {
          const uint4 xv = sm_x[r][g * 4u + j];
          const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y)), xb = nc_bf16x4(make_uint2(xv.z, xv.w));
          g0[r] = nc_fp4_dot8_f(xa, xb, f0, f1, f2, f3, g0[r]);
          g1[r] = nc_fp4_dot8_f(xa, xb, h0, h1, h2, h3, g1[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < RN; ++r) { acc0[r] = fmaf(g0[r], sc0, acc0[r]); acc1[r] = fmaf(g1[r], sc1, acc1[r]); }
      if (has_nxt) { q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n; }
    }
  }
#pragma unroll
  for (int r = 0; r < RN; ++r) {
    const float v0 = nc_tree8(acc0[r]), v1 = nc_tree8(acc1[r]);
    if (c == 0u) {
      const uint64_t base = static_cast<uint64_t>(first_r0 + static_cast<uint32_t>(r)) * N;
      nc_xp_store_pair(act + base + n0, nc_clamped_relu2(v0, clamp_scale), nc_clamped_relu2(v1, clamp_scale), has1);
    }
  }
}

// Batched MXFP4 w1 (MTP verify): MAX_M=4 skips count>4 for concurrent MMA16; MAX_M=0 handles arbitrary count.
template <uint32_t MAX_M>
__device__ __forceinline__ void nc_xp_w1_rp4_impl(
    const __nv_bfloat16* __restrict__ X,
    const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ slots,
    const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs,
    __nv_bfloat16* __restrict__ act,
    XpArgs a) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  if (blockIdx.y >= nslots[0]) return;
  const uint32_t count = slots[3u * blockIdx.y + 2u];
  if constexpr (MAX_M > 0u) { if (count > MAX_M) return; }
  __shared__ uint4 sm_x[4][96];
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 8u + (lane >> 3) * 2u;
  const uint32_t n1 = n0 + 1u;
  const bool live0 = n0 < a.N;
  const bool has1 = n1 < a.N;
  const uint32_t c = lane & 7u;
  const uint32_t e = slots[3u * blockIdx.y + 0u];
  const uint32_t first = slots[3u * blockIdx.y + 1u];
  const ExpertPtrs w = table[e];
  const uint32_t rowb = a.K >> 1;
  const uint32_t groups = a.K >> 5;
  const uint32_t x_u4 = a.K >> 3;
  const uint8_t* wp0 = w.w1p + static_cast<uint64_t>(live0 ? n0 : 0u) * rowb;
  const uint8_t* ws0 = w.w1s + static_cast<uint64_t>(live0 ? n0 : 0u) * groups;
  const uint8_t* wp1 = w.w1p + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * rowb;
  const uint8_t* ws1 = w.w1s + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * groups;

  for (uint32_t r0 = 0; r0 < count; r0 += 4u) {
    const uint32_t rem = count - r0;
    const uint32_t rn = rem < 4u ? rem : 4u;
    for (uint32_t r = 0; r < rn; ++r) {
      const uint32_t src_row = pairs[first + r0 + r] / a.topk;
      if (tid < x_u4) sm_x[r][tid] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(src_row) * a.K)[tid];
    }
    __syncthreads();
    if (live0) {
      if (rn == 1u) nc_w1_rp4_smem_run<1>(sm_x, wp0, ws0, wp1, ws1, act, groups, a.N, first + r0, n0, has1, c, a.clamp_scale);
      else if (rn == 2u) nc_w1_rp4_smem_run<2>(sm_x, wp0, ws0, wp1, ws1, act, groups, a.N, first + r0, n0, has1, c, a.clamp_scale);
      else if (rn == 3u) nc_w1_rp4_smem_run<3>(sm_x, wp0, ws0, wp1, ws1, act, groups, a.N, first + r0, n0, has1, c, a.clamp_scale);
      else nc_w1_rp4_smem_run<4>(sm_x, wp0, ws0, wp1, ws1, act, groups, a.N, first + r0, n0, has1, c, a.clamp_scale);
    }
    if constexpr (MAX_M > 0u) break;
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_w1_rp4(
    const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ slots, const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, __nv_bfloat16* __restrict__ act, XpArgs a) {
  nc_xp_w1_rp4_impl<0u>(X, table, slots, nslots, pairs, act, a);
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_w1_rp4_m4(
    const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ slots, const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, __nv_bfloat16* __restrict__ act, XpArgs a) {
  nc_xp_w1_rp4_impl<4u>(X, table, slots, nslots, pairs, act, a);
}

template <int RN>
__device__ __forceinline__ void nc_w2_rp4_2row_run(
    const __nv_bfloat16* const (&xp)[RN], const uint8_t* wp0, const uint8_t* ws0,
    const uint8_t* wp1, const uint8_t* ws1, __nv_bfloat16* xout,
    uint32_t groups, uint32_t N, uint32_t first_r0, uint32_t n0, bool has1, uint32_t lane) {
  const uint64_t ev_pol = tf_common::ld_nc_evict_pol();
  float acc0[RN], acc1[RN];
#pragma unroll
  for (int r = 0; r < RN; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
  if (lane < groups) {
    uint4 q0 = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp0 + lane * 16u), ev_pol);
    uint4 q1 = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp1 + lane * 16u), ev_pol);
    uint8_t s0 = __ldg(ws0 + lane), s1 = __ldg(ws1 + lane);
    for (uint32_t g = lane; g < groups; g += 32u) {
      uint4 q0_n = make_uint4(0u, 0u, 0u, 0u), q1_n = make_uint4(0u, 0u, 0u, 0u);
      uint8_t s0_n = 0u, s1_n = 0u;
      const bool has_nxt = (g + 32u < groups);
      if (has_nxt) {
        q0_n = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp0 + (g + 32u) * 16u), ev_pol);
        q1_n = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp1 + (g + 32u) * 16u), ev_pol);
        s0_n = __ldg(ws0 + g + 32u);
        s1_n = __ldg(ws1 + g + 32u);
      }
      const float sc0 = nc_e8m0_fp4(s0), sc1 = nc_e8m0_fp4(s1);
      const uint32_t k0 = g << 5;
      float g0[RN], g1[RN];
#pragma unroll
      for (int r = 0; r < RN; ++r) { g0[r] = 0.0f; g1[r] = 0.0f; }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t w0 = (j == 0) ? q0.x : (j == 1 ? q0.y : (j == 2 ? q0.z : q0.w));
        const uint32_t w1 = (j == 0) ? q1.x : (j == 1 ? q1.y : (j == 2 ? q1.z : q1.w));
        const float2 f0 = nc_fp4_pair(w0 & 0xFFu), f1 = nc_fp4_pair((w0 >> 8) & 0xFFu);
        const float2 f2 = nc_fp4_pair((w0 >> 16) & 0xFFu), f3 = nc_fp4_pair(w0 >> 24);
        const float2 h0 = nc_fp4_pair(w1 & 0xFFu), h1 = nc_fp4_pair((w1 >> 8) & 0xFFu);
        const float2 h2 = nc_fp4_pair((w1 >> 16) & 0xFFu), h3 = nc_fp4_pair(w1 >> 24);
#pragma unroll
        for (int r = 0; r < RN; ++r) {
          const uint4 xv = *reinterpret_cast<const uint4*>(xp[r] + k0 + j * 8u);
          const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y)), xb = nc_bf16x4(make_uint2(xv.z, xv.w));
          g0[r] = nc_fp4_dot8_f(xa, xb, f0, f1, f2, f3, g0[r]);
          g1[r] = nc_fp4_dot8_f(xa, xb, h0, h1, h2, h3, g1[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < RN; ++r) { acc0[r] = fmaf(g0[r], sc0, acc0[r]); acc1[r] = fmaf(g1[r], sc1, acc1[r]); }
      if (has_nxt) { q0 = q0_n; q1 = q1_n; s0 = s0_n; s1 = s1_n; }
    }
  }
#pragma unroll
  for (int r = 0; r < RN; ++r) {
    const float v0 = nc_warp_sum(acc0[r]), v1 = nc_warp_sum(acc1[r]);
    if (lane == 0u) {
      const uint64_t base = static_cast<uint64_t>(first_r0 + static_cast<uint32_t>(r)) * N;
      nc_xp_store_pair(xout + base + n0, v0, v1, has1);
    }
  }
}

// Batched MXFP4 w2 (MTP verify): MAX_M=4 skips count>4 for concurrent MMA16; MAX_M=0 handles arbitrary count.
template <uint32_t MAX_M>
__device__ __forceinline__ void nc_xp_w2_rp4_impl(
    const __nv_bfloat16* __restrict__ act,
    const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ slots,
    const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs,
    __nv_bfloat16* __restrict__ xout,
    XpArgs a) {
  qmm_frag::grid_launch();
  (void)pairs;
  qmm_frag::grid_wait();
  if (blockIdx.y >= nslots[0]) return;
  const uint32_t count = slots[3u * blockIdx.y + 2u];
  if constexpr (MAX_M > 0u) { if (count > MAX_M) return; }
  __shared__ uint4 sm_x[512];
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  const uint32_t n1 = n0 + 1u;
  const bool live0 = n0 < a.N;
  const bool has1 = n1 < a.N;
  const uint32_t e = slots[3u * blockIdx.y + 0u];
  const uint32_t first = slots[3u * blockIdx.y + 1u];
  const ExpertPtrs w = table[e];
  const uint32_t rowb = a.K >> 1, groups = a.K >> 5;
  const uint64_t ev_pol = tf_common::ld_nc_evict_pol();
  const uint8_t* wp0 = w.w2p + static_cast<uint64_t>(live0 ? n0 : 0u) * rowb;
  const uint8_t* ws0 = w.w2s + static_cast<uint64_t>(live0 ? n0 : 0u) * groups;
  const uint8_t* wp1 = w.w2p + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * rowb;
  const uint8_t* ws1 = w.w2s + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * groups;

  for (uint32_t r0 = 0; r0 < count; r0 += 4u) {
    const uint32_t rem = count - r0;
    const uint32_t rn = rem < 4u ? rem : 4u;
    if (rn == 1u) {
      nc_xp_w2_1row_run(sm_x, act + static_cast<uint64_t>(first + r0) * a.K, wp0, ws0, wp1, ws1,
                        xout + static_cast<uint64_t>(first + r0) * a.N, a.K, n0, live0, has1, tid, lane, ev_pol);
      if constexpr (MAX_M > 0u) break;
      __syncthreads();
    } else if (live0) {
      if (rn == 2u) {
        const __nv_bfloat16* xp[2] = { act + static_cast<uint64_t>(first + r0) * a.K, act + static_cast<uint64_t>(first + r0 + 1u) * a.K };
        nc_w2_rp4_2row_run<2>(xp, wp0, ws0, wp1, ws1, xout, groups, a.N, first + r0, n0, has1, lane);
      } else if (rn == 3u) {
        const __nv_bfloat16* xp[3] = { act + static_cast<uint64_t>(first + r0) * a.K, act + static_cast<uint64_t>(first + r0 + 1u) * a.K, act + static_cast<uint64_t>(first + r0 + 2u) * a.K };
        nc_w2_rp4_2row_run<3>(xp, wp0, ws0, wp1, ws1, xout, groups, a.N, first + r0, n0, has1, lane);
      } else {
        const __nv_bfloat16* xp[4] = { act + static_cast<uint64_t>(first + r0) * a.K, act + static_cast<uint64_t>(first + r0 + 1u) * a.K, act + static_cast<uint64_t>(first + r0 + 2u) * a.K, act + static_cast<uint64_t>(first + r0 + 3u) * a.K };
        nc_w2_rp4_2row_run<4>(xp, wp0, ws0, wp1, ws1, xout, groups, a.N, first + r0, n0, has1, lane);
      }
    }
    if constexpr (MAX_M > 0u) break;
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_w2_rp4(
    const __nv_bfloat16* __restrict__ act, const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ slots, const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, __nv_bfloat16* __restrict__ xout, XpArgs a) {
  nc_xp_w2_rp4_impl<0u>(act, table, slots, nslots, pairs, xout, a);
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_w2_rp4_m4(
    const __nv_bfloat16* __restrict__ act, const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ slots, const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, __nv_bfloat16* __restrict__ xout, XpArgs a) {
  nc_xp_w2_rp4_impl<4u>(act, table, slots, nslots, pairs, xout, a);
}
