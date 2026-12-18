#include "nc_experts_common.cuh"

// BLACKWELL TENSOR CORE GROUPED MXFP4 EXPERT GEMM (PREFILL rows >= 16): TM=32, TN=64, TK=64! 256 threads = 8 warps
__device__ __forceinline__ void nc_fp4_dequant16_bf(const uint8_t* w_ptr, float sc, uint2* dst4) {
  const uint2 q = __ldg(reinterpret_cast<const uint2*>(w_ptr));
  const float2 p0 = nc_fp4_pair(q.x & 0xFFu);
  const float2 p1 = nc_fp4_pair((q.x >> 8) & 0xFFu);
  const float2 p2 = nc_fp4_pair((q.x >> 16) & 0xFFu);
  const float2 p3 = nc_fp4_pair(q.x >> 24);
  const float2 p4 = nc_fp4_pair(q.y & 0xFFu);
  const float2 p5 = nc_fp4_pair((q.y >> 8) & 0xFFu);
  const float2 p6 = nc_fp4_pair((q.y >> 16) & 0xFFu);
  const float2 p7 = nc_fp4_pair(q.y >> 24);
  dst4[0] = nc_pack_bf4(make_float4(p0.x * sc, p0.y * sc, p1.x * sc, p1.y * sc));
  dst4[1] = nc_pack_bf4(make_float4(p2.x * sc, p2.y * sc, p3.x * sc, p3.y * sc));
  dst4[2] = nc_pack_bf4(make_float4(p4.x * sc, p4.y * sc, p5.x * sc, p5.y * sc));
  dst4[3] = nc_pack_bf4(make_float4(p6.x * sc, p6.y * sc, p7.x * sc, p7.y * sc));
}

// Grid: ((N+63)/64, max_tiles, 1), Block: (256, 1, 1). Early-exits when blockIdx.y >= nslots[1]!
extern "C" __global__ void __launch_bounds__(256) nc_xp_w1_mma(
    const __nv_bfloat16* __restrict__ X,
    const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles,
    const uint32_t* __restrict__ nslots,
    const uint32_t* __restrict__ pairs,
    __nv_bfloat16* __restrict__ act,
    XpArgs a) {
  if (blockIdx.y >= nslots[1]) return;
  const uint32_t n0 = blockIdx.x * 64u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[blockIdx.y];
  const uint32_t e = tile.x, first = tile.y, rn = tile.z;
  const ExpertPtrs w = table[e];

  constexpr uint32_t LD = 72u;
  __shared__ __nv_bfloat16 sm_x[XP_TM * LD]; // 4608 B
  __shared__ __nv_bfloat16 sm_w[64u * LD];   // 9216 B
  __shared__ uint32_t row_idx[XP_TM];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;

  if (tid < XP_TM) row_idx[tid] = (tid < rn) ? (pairs[first + tid] / a.topk) : 0u;
  __syncthreads();

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  const uint32_t rx = tid >> 3;
  const uint32_t cx = (tid & 7u) << 3;
  const bool rx_live = rx < rn;
  const uint32_t src_row = row_idx[rx];
  uint2* xdst = reinterpret_cast<uint2*>(sm_x + rx * LD + cx);

  const uint32_t rw = tid >> 2;
  const uint32_t col16 = (tid & 3u) << 4;
  const bool rw_live = (n0 + rw) < a.N;
  const uint32_t k_groups = a.K >> 5;
  const uint32_t rowb = a.K >> 1;
  const uint8_t* wp_row = w.w1p + static_cast<uint64_t>(rw_live ? (n0 + rw) : 0u) * rowb;
  const uint8_t* ws_row = w.w1s + static_cast<uint64_t>(rw_live ? (n0 + rw) : 0u) * k_groups;
  uint2* wdst4 = reinterpret_cast<uint2*>(sm_w + rw * LD + col16);

  const uint32_t wm = (sg >> 2) * 16u;
  const uint32_t wn = (sg & 3u) * 16u;

  for (uint32_t k0 = 0u; k0 < a.K; k0 += 64u) {
    if (rx_live) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(src_row) * a.K + k0 + cx));
      xdst[0] = make_uint2(xv.x, xv.y);
      xdst[1] = make_uint2(xv.z, xv.w);
    } else {
      xdst[0] = make_uint2(0u, 0u);
      xdst[1] = make_uint2(0u, 0u);
    }
    if (rw_live) {
      const float sc = nc_e8m0_fp4(__ldg(ws_row + ((k0 + col16) >> 5)));
      nc_fp4_dequant16_bf(wp_row + ((k0 + col16) >> 1), sc, wdst4);
    } else {
      wdst4[0] = make_uint2(0u, 0u); wdst4[1] = make_uint2(0u, 0u);
      wdst4[2] = make_uint2(0u, 0u); wdst4[3] = make_uint2(0u, 0u);
    }
    __syncthreads();

#pragma unroll
    for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq) * LD + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq + 8u) * LD + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq) * LD + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq + 8u) * LD + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_w + (wn + nt * 8u + gq) * LD + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_w + (wn + nt * 8u + gq) * LD + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  __nv_bfloat16* Yo = act + static_cast<uint64_t>(first) * a.N + n0;
  const uint32_t cols_rem = (a.N - n0 < 64u) ? (a.N - n0) : 64u;
  const uint32_t ra = wm + gq, rb = ra + 8u;
#pragma unroll
  for (uint32_t nt = 0u; nt < 2u; ++nt) {
    const uint32_t c0 = wn + nt * 8u + 2u * tl;
    if (ra < rn) {
      if (c0 + 0u < cols_rem) Yo[static_cast<uint64_t>(ra) * a.N + c0 + 0u] = __float2bfloat16(nc_clamped_relu2(acc[nt][0], a.clamp_scale));
      if (c0 + 1u < cols_rem) Yo[static_cast<uint64_t>(ra) * a.N + c0 + 1u] = __float2bfloat16(nc_clamped_relu2(acc[nt][1], a.clamp_scale));
    }
    if (rb < rn) {
      if (c0 + 0u < cols_rem) Yo[static_cast<uint64_t>(rb) * a.N + c0 + 0u] = __float2bfloat16(nc_clamped_relu2(acc[nt][2], a.clamp_scale));
      if (c0 + 1u < cols_rem) Yo[static_cast<uint64_t>(rb) * a.N + c0 + 1u] = __float2bfloat16(nc_clamped_relu2(acc[nt][3], a.clamp_scale));
    }
  }
}

// Grid: ((N+63)/64, max_tiles, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) nc_xp_w2_mma(
    const __nv_bfloat16* __restrict__ act,
    const ExpertPtrs* __restrict__ table,
    const uint4* __restrict__ tiles,
    const uint32_t* __restrict__ nslots,
    __nv_bfloat16* __restrict__ xout,
    XpArgs a) {
  if (blockIdx.y >= nslots[1]) return;
  const uint32_t n0 = blockIdx.x * 64u;
  if (n0 >= a.N) return;
  const uint4 tile = tiles[blockIdx.y];
  const uint32_t e = tile.x, first = tile.y, rn = tile.z;
  const ExpertPtrs w = table[e];

  constexpr uint32_t LD = 72u;
  __shared__ __nv_bfloat16 sm_x[XP_TM * LD];
  __shared__ __nv_bfloat16 sm_w[64u * LD];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;

  float acc[2][4];
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.0f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.0f;

  const uint32_t rx = tid >> 3;
  const uint32_t cx = (tid & 7u) << 3;
  const bool rx_live = rx < rn;
  uint2* xdst = reinterpret_cast<uint2*>(sm_x + rx * LD + cx);

  const uint32_t rw = tid >> 2;
  const uint32_t col16 = (tid & 3u) << 4;
  const bool rw_live = (n0 + rw) < a.N;
  const uint32_t k_groups = a.K >> 5;
  const uint32_t rowb = a.K >> 1;
  const uint8_t* wp_row = w.w2p + static_cast<uint64_t>(rw_live ? (n0 + rw) : 0u) * rowb;
  const uint8_t* ws_row = w.w2s + static_cast<uint64_t>(rw_live ? (n0 + rw) : 0u) * k_groups;
  uint2* wdst4 = reinterpret_cast<uint2*>(sm_w + rw * LD + col16);

  const uint32_t wm = (sg >> 2) * 16u;
  const uint32_t wn = (sg & 3u) * 16u;

  for (uint32_t k0 = 0u; k0 < a.K; k0 += 64u) {
    if (rx_live) {
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(act + static_cast<uint64_t>(first + rx) * a.K + k0 + cx));
      xdst[0] = make_uint2(xv.x, xv.y);
      xdst[1] = make_uint2(xv.z, xv.w);
    } else {
      xdst[0] = make_uint2(0u, 0u);
      xdst[1] = make_uint2(0u, 0u);
    }
    if (rw_live) {
      const float sc = nc_e8m0_fp4(__ldg(ws_row + ((k0 + col16) >> 5)));
      nc_fp4_dequant16_bf(wp_row + ((k0 + col16) >> 1), sc, wdst4);
    } else {
      wdst4[0] = make_uint2(0u, 0u); wdst4[1] = make_uint2(0u, 0u);
      wdst4[2] = make_uint2(0u, 0u); wdst4[3] = make_uint2(0u, 0u);
    }
    __syncthreads();

#pragma unroll
    for (uint32_t kk = 0u; kk < 64u; kk += 16u) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq) * LD + kk + 2u * tl);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq + 8u) * LD + kk + 2u * tl);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq) * LD + kk + 8u + 2u * tl);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sm_x + (wm + gq + 8u) * LD + kk + 8u + 2u * tl);
#pragma unroll
      for (uint32_t nt = 0u; nt < 2u; ++nt) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sm_w + (wn + nt * 8u + gq) * LD + kk + 2u * tl);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sm_w + (wn + nt * 8u + gq) * LD + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  __nv_bfloat16* Yo = xout + static_cast<uint64_t>(first) * a.N + n0;
  const uint32_t cols_rem = (a.N - n0 < 64u) ? (a.N - n0) : 64u;
  const uint32_t ra = wm + gq, rb = ra + 8u;
#pragma unroll
  for (uint32_t nt = 0u; nt < 2u; ++nt) {
    const uint32_t c0 = wn + nt * 8u + 2u * tl;
    if (ra < rn) {
      if (c0 + 0u < cols_rem) Yo[static_cast<uint64_t>(ra) * a.N + c0 + 0u] = __float2bfloat16(acc[nt][0]);
      if (c0 + 1u < cols_rem) Yo[static_cast<uint64_t>(ra) * a.N + c0 + 1u] = __float2bfloat16(acc[nt][1]);
    }
    if (rb < rn) {
      if (c0 + 0u < cols_rem) Yo[static_cast<uint64_t>(rb) * a.N + c0 + 0u] = __float2bfloat16(acc[nt][2]);
      if (c0 + 1u < cols_rem) Yo[static_cast<uint64_t>(rb) * a.N + c0 + 1u] = __float2bfloat16(acc[nt][3]);
    }
  }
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
