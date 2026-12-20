#include "nc_experts_common.cuh"

// Single-token MXFP4 w1: 32 rows/block (2 rows per 8-lane group), smem X[768]. Grid: ((N+31)/32, topk, 1).
extern "C" __global__ void __launch_bounds__(128) nc_xp_w1_r1(
    const __nv_bfloat16* __restrict__ X,
    const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ act,
    XpArgs a) {
  __shared__ uint4 sm_x[96];
  const uint32_t tid = threadIdx.x;
  if (tid < (a.K >> 3)) sm_x[tid] = __ldg(reinterpret_cast<const uint4*>(X) + tid);
  __syncthreads();

  const uint32_t k_idx = blockIdx.y;
  if (k_idx >= a.topk) return;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 8u + (lane >> 3) * 2u;
  if (n0 >= a.N) return;
  const uint32_t n1 = n0 + 1u;
  const bool has1 = n1 < a.N;
  const uint32_t c = lane & 7u;
  const ExpertPtrs w = table[topk_ids[k_idx]];
  const uint32_t rowb = a.K >> 1;
  const uint32_t groups = a.K >> 5;
  const uint8_t* wp0 = w.w1p + static_cast<uint64_t>(n0) * rowb;
  const uint8_t* ws0 = w.w1s + static_cast<uint64_t>(n0) * groups;
  const uint8_t* wp1 = w.w1p + static_cast<uint64_t>(has1 ? n1 : n0) * rowb;
  const uint8_t* ws1 = w.w1s + static_cast<uint64_t>(has1 ? n1 : n0) * groups;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t g = c; g < groups; g += 8u) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(wp0 + g * 16u));
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(wp1 + g * 16u));
    const float sc0 = nc_e8m0_fp4(__ldg(ws0 + g));
    const float sc1 = nc_e8m0_fp4(__ldg(ws1 + g));
    const uint4* xq = sm_x + g * 4u;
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
  const float v0 = nc_tree8(acc0), v1 = nc_tree8(acc1);
  if (c == 0u) {
    const uint64_t base = static_cast<uint64_t>(k_idx) * a.N;
    act[base + n0] = __float2bfloat16(nc_clamped_relu2(v0, a.clamp_scale));
    if (has1) act[base + n1] = __float2bfloat16(nc_clamped_relu2(v1, a.clamp_scale));
  }
}

// Single-token MXFP4 w2: 8 rows/block (2 rows/warp), smem X[4096]. Grid: ((N+7)/8, topk, 1).
extern "C" __global__ void __launch_bounds__(128) nc_xp_w2_r1(
    const __nv_bfloat16* __restrict__ act,
    const ExpertPtrs* __restrict__ table,
    const uint32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ xout,
    XpArgs a) {
  __shared__ uint4 sm_x[512];
  const uint32_t k_idx = blockIdx.y;
  if (k_idx >= a.topk) return;
  const uint32_t tid = threadIdx.x;
  const uint4* xsrc = reinterpret_cast<const uint4*>(act + static_cast<uint64_t>(k_idx) * a.K);
  const uint32_t x_u4 = a.K >> 3;
  for (uint32_t i = tid; i < x_u4; i += 128u) sm_x[i] = __ldg(xsrc + i);
  __syncthreads();

  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t n0 = (blockIdx.x * 4u + sg) * 2u;
  if (n0 >= a.N) return;
  const uint32_t n1 = n0 + 1u;
  const bool has1 = n1 < a.N;
  const ExpertPtrs w = table[topk_ids[k_idx]];
  const uint32_t rowb = a.K >> 1;
  const uint32_t groups = a.K >> 5;
  const uint8_t* wp0 = w.w2p + static_cast<uint64_t>(n0) * rowb;
  const uint8_t* ws0 = w.w2s + static_cast<uint64_t>(n0) * groups;
  const uint8_t* wp1 = w.w2p + static_cast<uint64_t>(has1 ? n1 : n0) * rowb;
  const uint8_t* ws1 = w.w2s + static_cast<uint64_t>(has1 ? n1 : n0) * groups;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t g = lane; g < groups; g += 32u) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(wp0 + g * 16u));
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(wp1 + g * 16u));
    const float sc0 = nc_e8m0_fp4(__ldg(ws0 + g));
    const float sc1 = nc_e8m0_fp4(__ldg(ws1 + g));
    const uint4* xq = sm_x + g * 4u;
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
  const float v0 = nc_warp_sum(acc0), v1 = nc_warp_sum(acc1);
  if (lane == 0u) {
    const uint64_t base = static_cast<uint64_t>(k_idx) * a.N;
    xout[base + n0] = __float2bfloat16(v0);
    if (has1) xout[base + n1] = __float2bfloat16(v1);
  }
}

// Single-token combine + RMSNorm 768. Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_xp_combine_norm_r1(
    const __nv_bfloat16* __restrict__ xout,
    const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ ynorm,
    XpArgs a) {
  __shared__ float part[8];
  __shared__ float sm_w[16];
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (t < a.topk) sm_w[t] = tw[t];
  __syncthreads();

  auto combine_d = [&](uint32_t d) -> float {
    float s = 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) s = fmaf(sm_w[k], __bfloat162float(__ldg(xout + static_cast<uint64_t>(k) * a.N + d)), s);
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

__device__ __forceinline__ uint32_t nc_warp_excl_scan(uint32_t x, uint32_t lane) {
  uint32_t v = x;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= static_cast<uint32_t>(off)) v += up;
  }
  return v - x;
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
  __shared__ uint32_t count[512], cursor[512], start[512];
  __shared__ uint32_t part_n[16], part_s[16], part_t[16];
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;

  count[t] = 0u;
  cursor[t] = 0u;
  __syncthreads();
  for (uint32_t p = t; p < a.pairs; p += 512u) {
    const uint32_t e = ids[p];
    if (e < a.experts) atomicAdd(&count[e], 1u);
  }
  __syncthreads();

  const uint32_t n = (t < a.experts) ? count[t] : 0u;
  const uint32_t nt_e = (n + XP_TM - 1u) / XP_TM;
  const uint32_t before_n = nc_warp_excl_scan(n, lane);
  const uint32_t before_s = nc_warp_excl_scan(n > 0u ? 1u : 0u, lane);
  const uint32_t before_t = nc_warp_excl_scan(nt_e, lane);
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
  float acc0[RN], acc1[RN];
#pragma unroll
  for (int r = 0; r < RN; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
  for (uint32_t g = c; g < groups; g += 8u) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(wp0 + g * 16u));
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(wp1 + g * 16u));
    const float sc0 = nc_e8m0_fp4(__ldg(ws0 + g));
    const float sc1 = nc_e8m0_fp4(__ldg(ws1 + g));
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
        float a0 = g0[r];
        a0 = fmaf(xa.x, f0.x, a0); a0 = fmaf(xa.y, f0.y, a0); a0 = fmaf(xa.z, f1.x, a0); a0 = fmaf(xa.w, f1.y, a0);
        a0 = fmaf(xb.x, f2.x, a0); a0 = fmaf(xb.y, f2.y, a0); a0 = fmaf(xb.z, f3.x, a0); a0 = fmaf(xb.w, f3.y, a0);
        g0[r] = a0;
        float a1 = g1[r];
        a1 = fmaf(xa.x, h0.x, a1); a1 = fmaf(xa.y, h0.y, a1); a1 = fmaf(xa.z, h1.x, a1); a1 = fmaf(xa.w, h1.y, a1);
        a1 = fmaf(xb.x, h2.x, a1); a1 = fmaf(xb.y, h2.y, a1); a1 = fmaf(xb.z, h3.x, a1); a1 = fmaf(xb.w, h3.y, a1);
        g1[r] = a1;
      }
    }
#pragma unroll
    for (int r = 0; r < RN; ++r) {
      acc0[r] = fmaf(g0[r], sc0, acc0[r]);
      acc1[r] = fmaf(g1[r], sc1, acc1[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < RN; ++r) {
    const float v0 = nc_tree8(acc0[r]), v1 = nc_tree8(acc1[r]);
    if (c == 0u) {
      const uint64_t base = static_cast<uint64_t>(first_r0 + static_cast<uint32_t>(r)) * N;
      act[base + n0] = __float2bfloat16(nc_clamped_relu2(v0, clamp_scale));
      if (has1) act[base + n0 + 1u] = __float2bfloat16(nc_clamped_relu2(v1, clamp_scale));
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
      if (tid < x_u4) sm_x[r][tid] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(src_row) * a.K) + tid);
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
  float acc0[RN], acc1[RN];
#pragma unroll
  for (int r = 0; r < RN; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
  for (uint32_t g = lane; g < groups; g += 32u) {
    const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(wp0 + g * 16u));
    const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(wp1 + g * 16u));
    const float sc0 = nc_e8m0_fp4(__ldg(ws0 + g));
    const float sc1 = nc_e8m0_fp4(__ldg(ws1 + g));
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
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp[r] + k0 + j * 8u));
        const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y)), xb = nc_bf16x4(make_uint2(xv.z, xv.w));
        float a0 = g0[r];
        a0 = fmaf(xa.x, f0.x, a0); a0 = fmaf(xa.y, f0.y, a0); a0 = fmaf(xa.z, f1.x, a0); a0 = fmaf(xa.w, f1.y, a0);
        a0 = fmaf(xb.x, f2.x, a0); a0 = fmaf(xb.y, f2.y, a0); a0 = fmaf(xb.z, f3.x, a0); a0 = fmaf(xb.w, f3.y, a0);
        g0[r] = a0;
        float a1 = g1[r];
        a1 = fmaf(xa.x, h0.x, a1); a1 = fmaf(xa.y, h0.y, a1); a1 = fmaf(xa.z, h1.x, a1); a1 = fmaf(xa.w, h1.y, a1);
        a1 = fmaf(xb.x, h2.x, a1); a1 = fmaf(xb.y, h2.y, a1); a1 = fmaf(xb.z, h3.x, a1); a1 = fmaf(xb.w, h3.y, a1);
        g1[r] = a1;
      }
    }
#pragma unroll
    for (int r = 0; r < RN; ++r) {
      acc0[r] = fmaf(g0[r], sc0, acc0[r]);
      acc1[r] = fmaf(g1[r], sc1, acc1[r]);
    }
  }
#pragma unroll
  for (int r = 0; r < RN; ++r) {
    const float v0 = nc_warp_sum(acc0[r]), v1 = nc_warp_sum(acc1[r]);
    if (lane == 0u) {
      const uint64_t base = static_cast<uint64_t>(first_r0 + static_cast<uint32_t>(r)) * N;
      xout[base + n0] = __float2bfloat16(v0);
      if (has1) xout[base + n0 + 1u] = __float2bfloat16(v1);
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
  (void)pairs;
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
  const uint32_t rowb = a.K >> 1;
  const uint32_t groups = a.K >> 5;
  const uint32_t x_u4 = a.K >> 3;
  const uint8_t* wp0 = w.w2p + static_cast<uint64_t>(live0 ? n0 : 0u) * rowb;
  const uint8_t* ws0 = w.w2s + static_cast<uint64_t>(live0 ? n0 : 0u) * groups;
  const uint8_t* wp1 = w.w2p + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * rowb;
  const uint8_t* ws1 = w.w2s + static_cast<uint64_t>(has1 ? n1 : (live0 ? n0 : 0u)) * groups;

  for (uint32_t r0 = 0; r0 < count; r0 += 4u) {
    const uint32_t rem = count - r0;
    const uint32_t rn = rem < 4u ? rem : 4u;
    if (rn == 1u) {
      const uint4* xsrc = reinterpret_cast<const uint4*>(act + static_cast<uint64_t>(first + r0) * a.K);
      for (uint32_t i = tid; i < x_u4; i += 128u) sm_x[i] = __ldg(xsrc + i);
      __syncthreads();
      if (live0) {
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t g = lane; g < groups; g += 32u) {
          const uint4 q0 = __ldg(reinterpret_cast<const uint4*>(wp0 + g * 16u));
          const uint4 q1 = __ldg(reinterpret_cast<const uint4*>(wp1 + g * 16u));
          const float sc0 = nc_e8m0_fp4(__ldg(ws0 + g));
          const float sc1 = nc_e8m0_fp4(__ldg(ws1 + g));
          const uint4* xq = sm_x + g * 4u;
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
        const float v0 = nc_warp_sum(acc0), v1 = nc_warp_sum(acc1);
        if (lane == 0u) {
          const uint64_t base = static_cast<uint64_t>(first + r0) * a.N;
          xout[base + n0] = __float2bfloat16(v0);
          if (has1) xout[base + n1] = __float2bfloat16(v1);
        }
      }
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
