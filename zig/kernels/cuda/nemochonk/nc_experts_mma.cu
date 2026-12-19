// Blackwell SM12.1 double-buffered multi-bucket (TM=16/32/64) native MXFP4 grouped MMA using integer E2M1->BF16 LUT!
#include "nc_experts_common.cuh"

// Vectorized uint4 gather (4 rows/block, 1 warp/row): X_sorted[pos, k] = X[pairs[pos]/topk, k].
extern "C" __global__ void __launch_bounds__(128) nc_xp_gather_x(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ pairs,
    __nv_bfloat16* __restrict__ X_sorted,
    XpArgs a) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t pos = blockIdx.x * 4u + sg;
  if (pos >= a.rows * a.topk) return;
  const uint32_t src_row = pairs[pos] / a.topk;
  const uint32_t K8 = a.K >> 3;
  const uint4* src = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(src_row) * a.K);
  uint4* dst = reinterpret_cast<uint4*>(X_sorted + static_cast<uint64_t>(pos) * a.K);
  for (uint32_t d8 = lane; d8 < K8; d8 += 32u) dst[d8] = __ldg(src + d8);
}

// 3-bucket GPU route planner: prefill (TM=16 / 32 / 64) OR verify (m<=4 in slots, m>=5 in bucket 0 TM=16).
extern "C" __global__ void __launch_bounds__(512) nc_route_plan_buckets(
    const uint32_t* __restrict__ ids,
    uint32_t* __restrict__ slots,
    uint32_t* __restrict__ nslots,
    uint32_t* __restrict__ pairs,
    uint32_t* __restrict__ where,
    uint4* __restrict__ tiles_b,
    PlanBucketArgs a) {
  __shared__ uint32_t count[512], cursor[512], start[512];
  __shared__ uint32_t part_n[16], part_s[16];
  __shared__ uint32_t bcnt[3];
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;

  count[t] = 0u;
  cursor[t] = 0u;
  if (t < 3u) bcnt[t] = 0u;
  __syncthreads();

  for (uint32_t p = t; p < a.pairs; p += 512u) {
    const uint32_t e = ids[p];
    if (e < a.experts) atomicAdd(&count[e], 1u);
  }
  __syncthreads();

  const uint32_t n = (t < a.experts) ? count[t] : 0u;
  const uint32_t before_n = nc_warp_excl_scan_u32(n, lane);
  const uint32_t before_s = nc_warp_excl_scan_u32(n > 0u ? 1u : 0u, lane);
  if (lane == 31u) {
    part_n[sg] = before_n + n;
    part_s[sg] = before_s + (n > 0u ? 1u : 0u);
  }
  __syncthreads();

  uint32_t base_n = 0u, base_s = 0u;
  for (uint32_t g = 0u; g < sg; ++g) { base_n += part_n[g]; base_s += part_s[g]; }
  const uint32_t s_off = base_n + before_n;
  if (t < a.experts) start[t] = s_off;

  if (t < a.experts && n > 0u) {
    const uint32_t sidx = base_s + before_s;
    slots[3u * sidx + 0u] = t;
    slots[3u * sidx + 1u] = s_off;
    slots[3u * sidx + 2u] = n;
    if (a.verify_mode != 0u) {
      if (n >= 5u) {
        const uint32_t slot = atomicAdd(&bcnt[0], 1u);
        if (slot < a.b_stride) tiles_b[slot] = make_uint4(t, s_off, n, 0u);
      }
    } else {
      for (uint32_t off = 0u; off < n; off += 64u) {
        const uint32_t rn = (n - off < 64u) ? (n - off) : 64u;
        const uint32_t b = (rn <= 16u) ? 0u : ((rn <= 32u) ? 1u : 2u);
        const uint32_t slot = atomicAdd(&bcnt[b], 1u);
        if (slot < a.b_stride) tiles_b[b * a.b_stride + slot] = make_uint4(t, s_off + off, rn, 0u);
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
    if (e < a.experts) {
      pos = start[e] + atomicAdd(&cursor[e], 1u);
      pairs[pos] = p;
    }
    where[p] = pos;
  }
}

template <uint32_t TM, uint32_t NTH, bool IS_W1, uint32_t B_IDX>
__device__ __forceinline__ void nc_xp_mma_impl(
    const __nv_bfloat16* __restrict__ X,
    const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles,
    const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, // non-null -> inline gather (verify W1); null -> contiguous X_sorted
    __nv_bfloat16* __restrict__ Y,
    XpArgs a) {
  if (blockIdx.y >= nslots[1u + B_IDX]) return;
  const uint32_t n0 = blockIdx.x * 64u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[blockIdx.y];
  const uint32_t e = tile.x, first = tile.y, rn = tile.z;
  const ExpertPtrs w = table[e];

  constexpr uint32_t LD = 72u;
  __shared__ __nv_bfloat16 sm_x[TM * LD];
  __shared__ __nv_bfloat16 sm_w[64u * LD];
  __shared__ uint32_t row_idx[TM];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const bool gather_inline = (IS_W1 && pairs != nullptr);

  if (gather_inline) {
    if (tid < TM) row_idx[tid] = (tid < rn) ? (pairs[first + tid] / a.topk) : 0u;
    __syncthreads();
  }

  constexpr uint32_t NT = (TM == 64u) ? 4u : 2u;
  float acc[NT][4];
#pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

  const uint32_t k_groups = a.K >> 5;
  const uint32_t rowb = a.K >> 1;
  const uint8_t* wp_base = IS_W1 ? w.w1p : w.w2p;
  const uint8_t* ws_base = IS_W1 ? w.w1s : w.w2s;

  // All NTH threads participate in MXFP4 dequant: 16 weights/th for 256-th, 32 weights/th for 128-th!
  const uint32_t rw = (NTH == 256u) ? (tid >> 2) : (tid >> 1);
  const uint32_t cq = (NTH == 256u) ? (tid & 3u) : (tid & 1u);
  const uint32_t cg = (NTH == 256u) ? (cq >> 1) : cq;
  const uint32_t half = (NTH == 256u) ? (cq & 1u) : 0u;
  const bool rw_live = ((n0 + rw) < a.N);
  const uint8_t* wp_row = wp_base + static_cast<uint64_t>(rw_live ? (n0 + rw) : 0u) * rowb;
  const uint8_t* ws_row = ws_base + static_cast<uint64_t>(rw_live ? (n0 + rw) : 0u) * k_groups;

  const uint32_t wm = (TM == 16u) ? 0u : ((TM == 32u) ? ((sg >> 2) * 16u) : ((sg >> 1) * 16u));
  const uint32_t wn = (TM == 16u) ? (sg * 16u) : ((TM == 32u) ? ((sg & 3u) * 16u) : ((sg & 1u) * 32u));

  for (uint32_t k0 = 0u; k0 < a.K; k0 += 64u) {
    constexpr uint32_t X_ITERS = (TM * 8u + NTH - 1u) / NTH;
#pragma unroll
    for (uint32_t it = 0u; it < X_ITERS; ++it) {
      const uint32_t idx = tid + it * NTH;
      if (idx < TM * 8u) {
        const uint32_t rx = idx >> 3;
        const uint32_t cx = (idx & 7u) << 3;
        uint4* xdst = reinterpret_cast<uint4*>(sm_x + rx * LD + cx);
        if (rx < rn) {
          const uint32_t src_r = gather_inline ? row_idx[rx] : (first + rx);
          *xdst = __ldg(reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(src_r) * a.K + k0 + cx));
        } else {
          *xdst = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    if constexpr (NTH == 256u) {
      __nv_bfloat16* wdst = sm_w + rw * LD + cq * 16u;
      if (rw_live) {
        const uint32_t g = (k0 >> 5) + cg;
        const uint2 q2 = __ldg(reinterpret_cast<const uint2*>(wp_row + g * 16u + half * 8u));
        const uint8_t e8 = __ldg(ws_row + g);
        nc_xp_fp4_dequant16_bf_fast(q2, e8, wdst);
      } else {
        uint4* d4 = reinterpret_cast<uint4*>(wdst);
        d4[0] = make_uint4(0u, 0u, 0u, 0u); d4[1] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
      __nv_bfloat16* wdst = sm_w + rw * LD + cg * 32u;
      if (rw_live) {
        const uint32_t g = (k0 >> 5) + cg;
        const uint4 q = __ldg(reinterpret_cast<const uint4*>(wp_row + g * 16u));
        const uint8_t e8 = __ldg(ws_row + g);
        nc_xp_fp4_dequant32_bf_fast(q, e8, wdst);
      } else {
        uint4* d4 = reinterpret_cast<uint4*>(wdst);
        d4[0] = make_uint4(0u, 0u, 0u, 0u); d4[1] = make_uint4(0u, 0u, 0u, 0u);
        d4[2] = make_uint4(0u, 0u, 0u, 0u); d4[3] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

#pragma unroll
    for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq) * LD + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq + 8u) * LD + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq) * LD + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq + 8u) * LD + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t nt = 0u; nt < NT; ++nt) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_w + (wn + nt * 8u + gq) * LD + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_w + (wn + nt * 8u + gq) * LD + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(acc[nt], a0, a1, a2, a3, b0, b1);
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
      if (ra < rn) {
        const float v0 = IS_W1 ? nc_clamped_relu2(acc[nt][0], a.clamp_scale) : acc[nt][0];
        const float v1 = IS_W1 ? nc_clamped_relu2(acc[nt][1], a.clamp_scale) : acc[nt][1];
        *reinterpret_cast<uint32_t*>(Yo + static_cast<uint64_t>(ra) * a.N + c0) = nc_pack_bf2_u32(v0, v1);
      }
      if (rb < rn) {
        const float v2 = IS_W1 ? nc_clamped_relu2(acc[nt][2], a.clamp_scale) : acc[nt][2];
        const float v3 = IS_W1 ? nc_clamped_relu2(acc[nt][3], a.clamp_scale) : acc[nt][3];
        *reinterpret_cast<uint32_t*>(Yo + static_cast<uint64_t>(rb) * a.N + c0) = nc_pack_bf2_u32(v2, v3);
      }
    } else if (c0 < cols_rem) {
      if (ra < rn) Yo[static_cast<uint64_t>(ra) * a.N + c0] = __float2bfloat16(IS_W1 ? nc_clamped_relu2(acc[nt][0], a.clamp_scale) : acc[nt][0]);
      if (rb < rn) Yo[static_cast<uint64_t>(rb) * a.N + c0] = __float2bfloat16(IS_W1 ? nc_clamped_relu2(acc[nt][2], a.clamp_scale) : acc[nt][2]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_w1_mma16(
    const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles, const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, __nv_bfloat16* __restrict__ act, XpArgs a) {
  nc_xp_mma_impl<16u, 128u, true, 0u>(X, table, tiles, nslots, pairs, act, a);
}

extern "C" __global__ void __launch_bounds__(256) nc_xp_w1_mma32(
    const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles, const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, __nv_bfloat16* __restrict__ act, XpArgs a) {
  nc_xp_mma_impl<32u, 256u, true, 1u>(X, table, tiles, nslots, pairs, act, a);
}

extern "C" __global__ void __launch_bounds__(256) nc_xp_w1_mma64(
    const __nv_bfloat16* __restrict__ X, const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles, const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs, __nv_bfloat16* __restrict__ act, XpArgs a) {
  nc_xp_mma_impl<64u, 256u, true, 2u>(X, table, tiles, nslots, pairs, act, a);
}

extern "C" __global__ void __launch_bounds__(128) nc_xp_w2_mma16(
    const __nv_bfloat16* __restrict__ act, const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles, const uint32_t* __restrict__ nslots,
    __nv_bfloat16* __restrict__ xout, XpArgs a) {
  nc_xp_mma_impl<16u, 128u, false, 0u>(act, table, tiles, nslots, nullptr, xout, a);
}

extern "C" __global__ void __launch_bounds__(256) nc_xp_w2_mma32(
    const __nv_bfloat16* __restrict__ act, const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles, const uint32_t* __restrict__ nslots,
    __nv_bfloat16* __restrict__ xout, XpArgs a) {
  nc_xp_mma_impl<32u, 256u, false, 1u>(act, table, tiles, nslots, nullptr, xout, a);
}

extern "C" __global__ void __launch_bounds__(256) nc_xp_w2_mma64(
    const __nv_bfloat16* __restrict__ act, const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles, const uint32_t* __restrict__ nslots,
    __nv_bfloat16* __restrict__ xout, XpArgs a) {
  nc_xp_mma_impl<64u, 256u, false, 2u>(act, table, tiles, nslots, nullptr, xout, a);
}

// Batched combine + RMSNorm 768. Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_xp_combine_norm(
    const __nv_bfloat16* __restrict__ xout,
    const uint32_t* __restrict__ where,
    const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ ynorm,
    XpArgs a) {
  __shared__ float part[8];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const uint32_t sg = t >> 5;
  const uint32_t lane = t & 31u;
  if (r >= a.rows) return;
  uint32_t pos_k[16];
  float w_k[16];
  for (uint32_t k = 0; k < a.topk; ++k) {
    pos_k[k] = where[static_cast<uint64_t>(r) * a.topk + k];
    w_k[k] = tw[static_cast<uint64_t>(r) * a.topk + k];
  }
  float vals[4];
  float ss = 0.0f;
  uint32_t n_loc = 0;
  for (uint32_t d = t; d < a.N; d += 256u) {
    float s = 0.0f;
    for (uint32_t k = 0; k < a.topk; ++k) {
      if (pos_k[k] != NOWHERE) s = fmaf(w_k[k], __bfloat162float(xout[static_cast<uint64_t>(pos_k[k]) * a.N + d]), s);
    }
    const float v = nc_bf16_round(s);
    vals[n_loc++] = v;
    ss = fmaf(v, v, ss);
  }
  ss = nc_warp_sum(ss);
  if (lane == 0u) part[sg] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) tot += part[i];
  const float rstd = rsqrtf(tot / static_cast<float>(a.N) + 1e-5f);
  n_loc = 0;
  for (uint32_t d = t; d < a.N; d += 256u) {
    ynorm[static_cast<uint64_t>(r) * a.N + d] = __float2bfloat16(vals[n_loc++] * rstd * __bfloat162float(norm_w[d]));
  }
}

// Self-test helper: dequant all 256 bytes x 238 UE8M0 scales using nc_fp4_byte_to_bf2_hw vs reference float2->bf16.
extern "C" __global__ void __launch_bounds__(256) nc_xp_lut_selftest(uint32_t* __restrict__ mismatches) {
  const uint32_t e = blockIdx.x;
  const uint32_t b = threadIdx.x;
  if (e < 15u || e > 252u) return;
  const uint32_t eb = (e - 15u) << 7;
  const uint32_t got = nc_fp4_byte_to_bf2_hw(b, eb);
  const float sc = nc_e8m0_fp4(static_cast<uint8_t>(e));
  const float2 ref = nc_fp4_pair(b);
  const uint32_t exp_bf2 = nc_pack_bf2_u32(ref.x * sc, ref.y * sc);
  if (got != exp_bf2) atomicAdd(mismatches, 1u);
}
