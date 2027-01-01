#include "nc_experts_common.cuh"

extern "C" __global__ void __launch_bounds__(128) nc_xp_gather_x(
    const __nv_bfloat16* __restrict__ X, const uint32_t* __restrict__ pairs,
    __nv_bfloat16* __restrict__ X_sorted, XpArgs a) {
  qmm_frag::grid_launch();
  const uint32_t sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t pos = blockIdx.x * 4u + sg;
  if (pos >= a.rows * a.topk) return;
  qmm_frag::grid_wait();
  const uint32_t src_row = pairs[pos] / a.topk;
  const uint32_t K8 = a.K >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(src_row) * a.K);
  uint4* dst = reinterpret_cast<uint4*>(X_sorted + static_cast<uint64_t>(pos) * a.K);
  for (uint32_t d8 = lane; d8 < K8; d8 += 32u) dst[d8] = src[d8];
}

// Contiguous multi-tile allocation per expert in bucket 2 so L2 cache stays warm across chunks of hot experts!
extern "C" __global__ void __launch_bounds__(512) nc_route_plan_buckets(
    const uint32_t* __restrict__ ids, uint32_t* __restrict__ slots, uint32_t* __restrict__ nslots,
    uint32_t* __restrict__ pairs, uint32_t* __restrict__ where, uint4* __restrict__ tiles_b, PlanBucketArgs a) {
  qmm_frag::grid_launch();
  __shared__ uint32_t count[512], cursor[512], start[512];
  __shared__ uint32_t part_n[16], part_s[16], bcnt[3];
  const uint32_t t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  count[t] = 0u; cursor[t] = 0u;
  if (t < 3u) bcnt[t] = 0u;
  qmm_frag::grid_wait();
  __syncthreads();
  for (uint32_t p = t; p < a.pairs; p += 512u) {
    const uint32_t e = ids[p];
    if (e < a.experts) atomicAdd(&count[e], 1u);
  }
  __syncthreads();
  const uint32_t n = (t < a.experts) ? count[t] : 0u;
  const uint32_t before_n = nc_warp_excl_scan_u32(n, lane);
  const uint32_t before_s = nc_warp_excl_scan_u32(n > 0u ? 1u : 0u, lane);
  if (lane == 31u) { part_n[sg] = before_n + n; part_s[sg] = before_s + (n > 0u ? 1u : 0u); }
  __syncthreads();
  uint32_t base_n = 0u, base_s = 0u;
  for (uint32_t g = 0u; g < sg; ++g) { base_n += part_n[g]; base_s += part_s[g]; }
  const uint32_t s_off = base_n + before_n;
  if (t < a.experts) start[t] = s_off;
  if (t < a.experts && n > 0u) {
    const uint32_t sidx = base_s + before_s;
    slots[3u * sidx + 0u] = t; slots[3u * sidx + 1u] = s_off; slots[3u * sidx + 2u] = n;
    if (a.verify_mode != 0u) {
      if (n >= 5u) {
        const uint32_t slot = atomicAdd(&bcnt[0], 1u);
        if (slot < a.b_stride) tiles_b[slot] = make_uint4(t, s_off, n, 0u);
      }
    } else if (n <= 16u) {
      const uint32_t slot = atomicAdd(&bcnt[0], 1u);
      if (slot < a.b_stride) tiles_b[slot] = make_uint4(t, s_off, n, 0u);
    } else if (n <= 32u) {
      const uint32_t slot = atomicAdd(&bcnt[1], 1u);
      if (slot < a.b_stride) tiles_b[a.b_stride + slot] = make_uint4(t, s_off, n, 0u);
    } else {
      // Allocate ALL 64-row tiles of this expert CONTIGUOUSLY in bucket 2 (hot L2 weight reuse, zero straggler!).
      const uint32_t nt = (n + 63u) >> 6;
      const uint32_t base_slot = atomicAdd(&bcnt[2], nt);
      for (uint32_t i = 0u; i < nt; ++i) {
        const uint32_t off = i << 6;
        const uint32_t rn = (n - off < 64u) ? (n - off) : 64u;
        if (base_slot + i < a.b_stride) tiles_b[2u * a.b_stride + base_slot + i] = make_uint4(t, s_off + off, rn, 0u);
      }
    }
  }
  __syncthreads();
  if (t == 0u) {
    uint32_t total_s = 0u;
    for (uint32_t g = 0u; g < 16u; ++g) total_s += part_s[g];
    nslots[0] = total_s;
    nslots[1] = (bcnt[0] < a.b_stride) ? bcnt[0] : a.b_stride;
    nslots[2] = (bcnt[1] < a.b_stride) ? bcnt[1] : a.b_stride;
    nslots[3] = (bcnt[2] < a.b_stride) ? bcnt[2] : a.b_stride;
  }
  for (uint32_t p = t; p < a.pairs; p += 512u) {
    const uint32_t e = ids[p];
    uint32_t pos = NOWHERE;
    if (e < a.experts) { pos = start[e] + atomicAdd(&cursor[e], 1u); pairs[pos] = p; }
    where[p] = pos;
  }
}

// Single-buffered XOR-swizzled ldmatrix + cp.async X (ZERO extra SMEM, <=64 regs -> MAX OCCUPANCY!)
template <uint32_t TM, uint32_t NTH, bool IS_W1, uint32_t B_IDX>
__device__ __forceinline__ void nc_xp_mma_fast_impl(
    const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles, const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, __nv_bfloat16* __restrict__ Y, XpArgs a) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  if (blockIdx.y >= nslots[1u + B_IDX]) return;
  const uint32_t n0 = blockIdx.x * 64u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[blockIdx.y];
  const uint32_t e = tile.x, first = tile.y, rn = tile.z;
  const ExpertPtrs w = table[e];
  const uint64_t ev_pol = tf_common::ld_nc_evict_pol();
  (void)ev_pol;

  __shared__ uint4 sm_x[TM * 8u];
  __shared__ uint4 sm_w[64u * 8u];
  __shared__ uint32_t row_idx[TM];

  const uint32_t tid = threadIdx.x, sg = tid >> 5, lane = tid & 31u;
  const uint32_t gq = lane >> 2, tl = lane & 3u;
  const bool gather_inline = (IS_W1 && pairs != nullptr);
  if (gather_inline) {
    if (tid < TM) row_idx[tid] = (tid < rn) ? (pairs[first + tid] / a.topk) : 0u;
    __syncthreads();
  }

  constexpr uint32_t NT = (TM == 64u) ? 4u : 2u;
  constexpr uint32_t NT2 = NT >> 1;
  constexpr uint32_t X_ITERS = (TM * 8u) / NTH;
  float acc[NT][4];
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

  const uint32_t k_groups = a.K >> 5;
  const uint32_t rowb = a.K >> 1;
  const uint8_t* wp_base = IS_W1 ? w.w1p : w.w2p;
  const uint8_t* ws_base = IS_W1 ? w.w1s : w.w2s;

  const uint32_t rw = (NTH == 256u) ? (tid >> 2) : (tid >> 1);
  const uint32_t cq = (NTH == 256u) ? (tid & 3u) : (tid & 1u);
  const uint32_t cg = (NTH == 256u) ? (cq >> 1) : cq;
  const uint32_t half = (NTH == 256u) ? (cq & 1u) : 0u;
  const uint32_t base_c8 = (NTH == 256u) ? (cq << 1) : (cg << 2);
  const uint32_t rw_sw = rw & 7u;
  const bool rw_live = ((n0 + rw) < a.N);
  const uint8_t* wp_row = wp_base + static_cast<uint64_t>(rw_live ? (n0 + rw) : 0u) * rowb + half * 8u;
  const uint8_t* ws_row = ws_base + static_cast<uint64_t>(rw_live ? (n0 + rw) : 0u) * k_groups;

  const uint32_t wm = (TM == 16u) ? 0u : ((TM == 32u) ? ((sg >> 2) * 16u) : ((sg >> 1) * 16u));
  const uint32_t wn = (TM == 16u) ? (sg * 16u) : ((TM == 32u) ? ((sg & 3u) * 16u) : ((sg & 1u) * 32u));
  const uint32_t a_idx0 = nc_swiz64(wm + (lane & 15u), lane >> 4);
  const uint32_t b_idx0_0 = nc_swiz64(wn + ((lane >> 4) << 3) + (lane & 7u), (lane >> 3) & 1u);
  const uint32_t b_idx0_1 = (NT2 == 2u) ? nc_swiz64(wn + 16u + ((lane >> 4) << 3) + (lane & 7u), (lane >> 3) & 1u) : 0u;

  for (uint32_t k0 = 0u; k0 < a.K; k0 += 64u) {
#pragma unroll
    for (uint32_t it = 0u; it < X_ITERS; ++it) {
      const uint32_t idx = tid + it * NTH;
      const uint32_t rx = idx >> 3, c8 = idx & 7u;
      const bool live = (rx < rn);
      const uint32_t src_r = live ? (gather_inline ? row_idx[rx] : (first + rx)) : 0u;
      nc_cp_async_cg_16_z(&sm_x[nc_swiz64(rx, c8)],
                          X + static_cast<uint64_t>(src_r) * a.K + k0 + (c8 << 3), live);
    }
    nc_cp_async_commit();

    uint4* row_u4 = sm_w + (rw << 3);
    if constexpr (NTH == 256u) {
      if (rw_live) {
        const uint32_t g = (k0 >> 5) + cg;
        nc_xp_fp4_dequant16_swiz(tf_common::ld_u2_nc_evict_first(wp_row + g * 16u), __ldg(ws_row + g), row_u4, base_c8, rw_sw);
      } else {
        row_u4[(base_c8 + 0u) ^ rw_sw] = make_uint4(0u, 0u, 0u, 0u);
        row_u4[(base_c8 + 1u) ^ rw_sw] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      if (rw_live) {
        const uint32_t g = (k0 >> 5) + cg;
        nc_xp_fp4_dequant32_swiz(tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wp_row + g * 16u), ev_pol), __ldg(ws_row + g), row_u4, base_c8, rw_sw);
      } else {
        row_u4[(base_c8 + 0u) ^ rw_sw] = make_uint4(0u, 0u, 0u, 0u);
        row_u4[(base_c8 + 1u) ^ rw_sw] = make_uint4(0u, 0u, 0u, 0u);
        row_u4[(base_c8 + 2u) ^ rw_sw] = make_uint4(0u, 0u, 0u, 0u);
        row_u4[(base_c8 + 3u) ^ rw_sw] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    nc_cp_async_wait<0>();
    __syncthreads();

#pragma unroll
    for (uint32_t k8 = 0u; k8 < 8u; k8 += 2u) {
      uint32_t a0, a1, a2, a3;
      nc_ldmatrix_x4(a0, a1, a2, a3, &sm_x[a_idx0 ^ k8]);
      {
        uint32_t b0, b1, b2, b3;
        nc_ldmatrix_x4(b0, b1, b2, b3, &sm_w[b_idx0_0 ^ k8]);
        nc_mma_m16n8k16_bf16(acc[0], a0, a1, a2, a3, b0, b1);
        nc_mma_m16n8k16_bf16(acc[1], a0, a1, a2, a3, b2, b3);
      }
      if constexpr (NT2 == 2u) {
        uint32_t b0, b1, b2, b3;
        nc_ldmatrix_x4(b0, b1, b2, b3, &sm_w[b_idx0_1 ^ k8]);
        nc_mma_m16n8k16_bf16(acc[2], a0, a1, a2, a3, b0, b1);
        nc_mma_m16n8k16_bf16(acc[3], a0, a1, a2, a3, b2, b3);
      }
    }
    if (k0 + 64u < a.K) __syncthreads();
  }

  __nv_bfloat16* Yo = Y + static_cast<uint64_t>(first) * a.N + n0;
  const uint32_t cols_rem = (a.N - n0 < 64u) ? (a.N - n0) : 64u;
  const uint32_t ra = wm + gq, rb = ra + 8u;
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    const uint32_t c0 = wn + nt * 8u + 2u * tl;
    if (c0 + 1u < cols_rem) {
      if (ra < rn) *reinterpret_cast<uint32_t*>(Yo + static_cast<uint64_t>(ra) * a.N + c0) = nc_pack_bf2_u32(IS_W1 ? nc_clamped_relu2(acc[nt][0], a.clamp_scale) : acc[nt][0], IS_W1 ? nc_clamped_relu2(acc[nt][1], a.clamp_scale) : acc[nt][1]);
      if (rb < rn) *reinterpret_cast<uint32_t*>(Yo + static_cast<uint64_t>(rb) * a.N + c0) = nc_pack_bf2_u32(IS_W1 ? nc_clamped_relu2(acc[nt][2], a.clamp_scale) : acc[nt][2], IS_W1 ? nc_clamped_relu2(acc[nt][3], a.clamp_scale) : acc[nt][3]);
    } else if (c0 < cols_rem) {
      if (ra < rn) Yo[static_cast<uint64_t>(ra) * a.N + c0] = __float2bfloat16(IS_W1 ? nc_clamped_relu2(acc[nt][0], a.clamp_scale) : acc[nt][0]);
      if (rb < rn) Yo[static_cast<uint64_t>(rb) * a.N + c0] = __float2bfloat16(IS_W1 ? nc_clamped_relu2(acc[nt][2], a.clamp_scale) : acc[nt][2]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_w1_mma16(const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ t, const uint4* __restrict__ tl, const uint32_t* __restrict__ ns, const uint32_t* __restrict__ p, __nv_bfloat16* __restrict__ y, XpArgs a) { nc_xp_mma_fast_impl<16u, 128u, true, 0u>(X, t, tl, ns, p, y, a); }
extern "C" __global__ void __launch_bounds__(256) nc_xp_w1_mma32(const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ t, const uint4* __restrict__ tl, const uint32_t* __restrict__ ns, const uint32_t* __restrict__ p, __nv_bfloat16* __restrict__ y, XpArgs a) { nc_xp_mma_fast_impl<32u, 256u, true, 1u>(X, t, tl, ns, p, y, a); }
extern "C" __global__ void __launch_bounds__(256) nc_xp_w1_mma64(const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ t, const uint4* __restrict__ tl, const uint32_t* __restrict__ ns, const uint32_t* __restrict__ p, __nv_bfloat16* __restrict__ y, XpArgs a) { nc_xp_mma_fast_impl<64u, 256u, true, 2u>(X, t, tl, ns, p, y, a); }
extern "C" __global__ void __launch_bounds__(128) nc_xp_w2_mma16(const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ t, const uint4* __restrict__ tl, const uint32_t* __restrict__ ns, __nv_bfloat16* __restrict__ y, XpArgs a) { nc_xp_mma_fast_impl<16u, 128u, false, 0u>(X, t, tl, ns, nullptr, y, a); }
extern "C" __global__ void __launch_bounds__(256) nc_xp_w2_mma32(const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ t, const uint4* __restrict__ tl, const uint32_t* __restrict__ ns, __nv_bfloat16* __restrict__ y, XpArgs a) { nc_xp_mma_fast_impl<32u, 256u, false, 1u>(X, t, tl, ns, nullptr, y, a); }
extern "C" __global__ void __launch_bounds__(256) nc_xp_w2_mma64(const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ t, const uint4* __restrict__ tl, const uint32_t* __restrict__ ns, __nv_bfloat16* __restrict__ y, XpArgs a) { nc_xp_mma_fast_impl<64u, 256u, false, 2u>(X, t, tl, ns, nullptr, y, a); }

extern "C" __global__ void __launch_bounds__(256) nc_xp_combine_norm(
    const __nv_bfloat16* __restrict__ xout, const uint32_t* __restrict__ where, const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ norm_w, __nv_bfloat16* __restrict__ ynorm, XpArgs a) {
  qmm_frag::grid_launch();
  __shared__ uint32_t sm_pos[16]; __shared__ float sm_w[16]; __shared__ float part[8]; __shared__ float sm_v[768];
  const uint32_t r = blockIdx.x, t = threadIdx.x, sg = t >> 5, lane = t & 31u;
  if (r >= a.rows) return;
  __nv_bfloat16* ydst = ynorm + static_cast<uint64_t>(r) * a.N;
  const bool vec768 = (a.N == 768u) &&
      (((reinterpret_cast<uintptr_t>(xout) | reinterpret_cast<uintptr_t>(norm_w) | reinterpret_cast<uintptr_t>(ydst)) & 15u) == 0u);
  uint4 nwv = make_uint4(0u, 0u, 0u, 0u);
  if (vec768 && t < 96u) nwv = __ldg(reinterpret_cast<const uint4*>(norm_w) + t);
  qmm_frag::grid_wait();
  if (t < a.topk) { sm_pos[t] = where[static_cast<uint64_t>(r) * a.topk + t]; sm_w[t] = tw[static_cast<uint64_t>(r) * a.topk + t]; }
  __syncthreads();
  if (vec768) {
    if (t < 96u) {
      float4 sa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 sb = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      for (uint32_t k = 0u; k < a.topk; ++k) {
        const uint32_t pk = sm_pos[k];
        if (pk != NOWHERE) {
          const float wk = sm_w[k];
          const uint4 xv = reinterpret_cast<const uint4*>(xout + static_cast<uint64_t>(pk) * 768u)[t];
          const float4 xa = nc_bf16x4(make_uint2(xv.x, xv.y));
          const float4 xb = nc_bf16x4(make_uint2(xv.z, xv.w));
          sa.x = fmaf(wk, xa.x, sa.x); sa.y = fmaf(wk, xa.y, sa.y);
          sa.z = fmaf(wk, xa.z, sa.z); sa.w = fmaf(wk, xa.w, sa.w);
          sb.x = fmaf(wk, xb.x, sb.x); sb.y = fmaf(wk, xb.y, sb.y);
          sb.z = fmaf(wk, xb.z, sb.z); sb.w = fmaf(wk, xb.w, sb.w);
        }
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
      const float4 nwa = nc_bf16x4(make_uint2(nwv.x, nwv.y));
      const float4 nwb = nc_bf16x4(make_uint2(nwv.z, nwv.w));
      const float4 va = *reinterpret_cast<const float4*>(sm_v + t * 8u);
      const float4 vb = *reinterpret_cast<const float4*>(sm_v + t * 8u + 4u);
      const uint2 o0 = nc_pack_bf4(make_float4(va.x * rstd * nwa.x, va.y * rstd * nwa.y, va.z * rstd * nwa.z, va.w * rstd * nwa.w));
      const uint2 o1 = nc_pack_bf4(make_float4(vb.x * rstd * nwb.x, vb.y * rstd * nwb.y, vb.z * rstd * nwb.z, vb.w * rstd * nwb.w));
      reinterpret_cast<uint4*>(ydst)[t] = make_uint4(o0.x, o0.y, o1.x, o1.y);
    }
    return;
  }
  auto combine_one = [&](uint32_t d) -> float {
    float s = 0.0f;
    for (uint32_t k = 0u; k < a.topk; ++k) {
      const uint32_t pk = sm_pos[k];
      if (pk != NOWHERE) s = fmaf(sm_w[k], __bfloat162float(xout[static_cast<uint64_t>(pk) * a.N + d]), s);
    }
    return nc_bf16_round(s);
  };
  float ss = 0.0f, v0 = 0.0f, v1 = 0.0f, v2 = 0.0f;
  if (a.N == 768u) {
    v0 = combine_one(t); v1 = combine_one(t + 256u); v2 = combine_one(t + 512u);
    ss = fmaf(v2, v2, fmaf(v1, v1, v0 * v0));
  } else {
    for (uint32_t d = t; d < a.N; d += 256u) { const float v = combine_one(d); ss = fmaf(v, v, ss); }
  }
  ss = nc_warp_sum(ss);
  if (lane == 0u) part[sg] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (uint32_t i = 0u; i < 8u; ++i) tot += part[i];
  const float rstd = rsqrtf(tot / static_cast<float>(a.N) + 1e-5f);
  if (a.N == 768u) {
    ydst[t + 0u] = __float2bfloat16(v0 * rstd * __bfloat162float(norm_w[t + 0u]));
    ydst[t + 256u] = __float2bfloat16(v1 * rstd * __bfloat162float(norm_w[t + 256u]));
    ydst[t + 512u] = __float2bfloat16(v2 * rstd * __bfloat162float(norm_w[t + 512u]));
  } else {
    for (uint32_t d = t; d < a.N; d += 256u) ydst[d] = __float2bfloat16(combine_one(d) * rstd * __bfloat162float(norm_w[d]));
  }
}

// Self-test helper: dequant all 256 bytes x 238 UE8M0 scales using nc_fp4_byte_to_bf2_hw vs reference float2->bf16.
extern "C" __global__ void __launch_bounds__(256) nc_xp_lut_selftest(uint32_t* __restrict__ mismatches) {
  const uint32_t e = blockIdx.x, b = threadIdx.x;
  if (e < 15u || e > 252u) return;
  const uint32_t eb = (e - 15u) << 7;
  const uint32_t got = nc_fp4_byte_to_bf2_hw(b, eb);
  const float sc = nc_e8m0_fp4(static_cast<uint8_t>(e));
  const float2 ref = nc_fp4_pair(b);
  const uint32_t exp_bf2 = nc_pack_bf2_u32(ref.x * sc, ref.y * sc);
  if (got != exp_bf2) atomicAdd(mismatches, 1u);
}
