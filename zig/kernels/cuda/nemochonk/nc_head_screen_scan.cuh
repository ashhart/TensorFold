// 4-bit shadow proxy block-scan kernels (r=1, r=2..4, r=5..8) for NemoChonk certified head screening.

namespace {

constexpr uint32_t kHsR1MaxG = 16u;

__device__ __forceinline__ uint32_t hs_ld_u32_evict(const uint32_t* p) {
  return tf_common::ld_nc_evict_first32(p);
}

__device__ __forceinline__ float hs_ld_f32_evict(const float* p) {
  return __uint_as_float(tf_common::ld_nc_evict_first32(reinterpret_cast<const uint32_t*>(p)));
}

__device__ __forceinline__ float hs_eval_ub(float p, float en, float xn, uint32_t K) {
  if (!isfinite(p) || !isfinite(en) || !isfinite(xn)) return INFINITY;
  return __fadd_ru(__fmaf_ru(en, xn, p), __fmul_ru(static_cast<float>(K), 0x1.0p-147f));
}

__device__ __forceinline__ float hs_accum_q4(float4 x0, float4 x1, float sx, uint32_t qw, uint32_t my_sb, uint32_t sub_g, float acc) {
  const uint32_t sb_u = __shfl_sync(0xFFFFFFFFu, my_sb, sub_g);
  const __half2 sbv = *reinterpret_cast<const __half2*>(&sb_u);
  return fmaf(__low2float(sbv), hs_q4_dot8_f(x0, x1, qw), fmaf(__high2float(sbv), sx, acc));
}

} // namespace

// 3a. Single-row (r=1) 4-bit proxy scan (4 rows/warp + CTA-cached X + streaming q4/sb + sm_90+ PDL).
extern "C" __global__ void __launch_bounds__(128) nc_hs_scan_r1(
    const __nv_bfloat16* X,
    const uint32_t* __restrict__ q4,
    const __half2* __restrict__ sb,
    const float* __restrict__ err_norm,
    const float* x_norm,
    uint32_t V,
    uint32_t K,
    float* __restrict__ b_proxy_max,
    uint32_t* __restrict__ b_seed_row,
    float* __restrict__ b_ub_max) {
  __shared__ uint4 s_xq[kHsR1MaxG * 32u];
  __shared__ float s_sx[kHsR1MaxG * 32u];
  __shared__ float s_bp[4];
  __shared__ uint32_t s_sn[4];
  __shared__ float s_bu[4];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t sub_g = lane >> 3;
  const uint32_t G = K >> 8;
  const uint32_t NB = (V + kHsBlk - 1u) / kHsBlk;
  const uint4* xq = reinterpret_cast<const uint4*>(X);
  const bool cached_x = (G <= kHsR1MaxG);

  qmm_frag::grid_wait();
  const float xn = x_norm[0];
  if (cached_x) {
    const uint32_t total_v = G * 32u;
    for (uint32_t idx = tid; idx < total_v; idx += 128u) {
      const uint4 xv = xq[idx];
      s_xq[idx] = xv;
      const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
      const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
      s_sx[idx] = hs_sum8_f(x0, x1);
    }
    __syncthreads();
  }

  for (uint32_t blk = blockIdx.x; blk < NB; blk += gridDim.x) {
    const uint32_t row_beg = blk * kHsBlk;
    const uint32_t row_end = (row_beg + kHsBlk < V) ? (row_beg + kHsBlk) : V;

    float bp = -INFINITY;
    uint32_t sn = row_beg;
    float bu = -INFINITY;

    for (uint32_t n0 = row_beg + sg * 4u; n0 < row_end; n0 += 16u) {
      const uint32_t n1 = n0 + 1u;
      const uint32_t n2 = n0 + 2u;
      const uint32_t n3 = n0 + 3u;
      const bool h1 = (n1 < row_end);
      const bool h2 = (n2 < row_end);
      const bool h3 = (n3 < row_end);
      const uint64_t r0 = static_cast<uint64_t>(n0) * G;
      const uint64_t r1 = static_cast<uint64_t>(h1 ? n1 : n0) * G;
      const uint64_t r2 = static_cast<uint64_t>(h2 ? n2 : n0) * G;
      const uint64_t r3 = static_cast<uint64_t>(h3 ? n3 : n0) * G;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

      for (uint32_t g = 0u; g < G; ++g) {
        const uint32_t xidx = g * 32u + lane;
        const uint4 xv = cached_x ? s_xq[xidx] : xq[xidx];
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        const float sx = cached_x ? s_sx[xidx] : hs_sum8_f(x0, x1);

        const uint32_t qw0 = hs_ld_u32_evict(q4 + (r0 + g) * 32u + lane);
        const uint32_t msb0 = (lane < 4u) ? hs_ld_u32_evict(reinterpret_cast<const uint32_t*>(sb + (r0 + g) * 4u + lane)) : 0u;
        const uint32_t qw1 = h1 ? hs_ld_u32_evict(q4 + (r1 + g) * 32u + lane) : 0u;
        const uint32_t msb1 = (h1 && lane < 4u) ? hs_ld_u32_evict(reinterpret_cast<const uint32_t*>(sb + (r1 + g) * 4u + lane)) : 0u;
        const uint32_t qw2 = h2 ? hs_ld_u32_evict(q4 + (r2 + g) * 32u + lane) : 0u;
        const uint32_t msb2 = (h2 && lane < 4u) ? hs_ld_u32_evict(reinterpret_cast<const uint32_t*>(sb + (r2 + g) * 4u + lane)) : 0u;
        const uint32_t qw3 = h3 ? hs_ld_u32_evict(q4 + (r3 + g) * 32u + lane) : 0u;
        const uint32_t msb3 = (h3 && lane < 4u) ? hs_ld_u32_evict(reinterpret_cast<const uint32_t*>(sb + (r3 + g) * 4u + lane)) : 0u;

        a0 = hs_accum_q4(x0, x1, sx, qw0, msb0, sub_g, a0);
        if (h1) a1 = hs_accum_q4(x0, x1, sx, qw1, msb1, sub_g, a1);
        if (h2) a2 = hs_accum_q4(x0, x1, sx, qw2, msb2, sub_g, a2);
        if (h3) a3 = hs_accum_q4(x0, x1, sx, qw3, msb3, sub_g, a3);
      }

      const float p0 = nc_warp_sum(a0);
      const float p1 = h1 ? nc_warp_sum(a1) : -INFINITY;
      const float p2 = h2 ? nc_warp_sum(a2) : -INFINITY;
      const float p3 = h3 ? nc_warp_sum(a3) : -INFINITY;
      if (lane == 0u) {
        const float ub0 = hs_eval_ub(p0, hs_ld_f32_evict(err_norm + n0), xn, K);
        if (hs_better(p0, n0, bp, sn)) { bp = p0; sn = n0; }
        if (isnan(ub0) || ub0 > bu) bu = isnan(ub0) ? INFINITY : ub0;
        if (h1) {
          const float ub1 = hs_eval_ub(p1, hs_ld_f32_evict(err_norm + n1), xn, K);
          if (hs_better(p1, n1, bp, sn)) { bp = p1; sn = n1; }
          if (isnan(ub1) || ub1 > bu) bu = isnan(ub1) ? INFINITY : ub1;
        }
        if (h2) {
          const float ub2 = hs_eval_ub(p2, hs_ld_f32_evict(err_norm + n2), xn, K);
          if (hs_better(p2, n2, bp, sn)) { bp = p2; sn = n2; }
          if (isnan(ub2) || ub2 > bu) bu = isnan(ub2) ? INFINITY : ub2;
        }
        if (h3) {
          const float ub3 = hs_eval_ub(p3, hs_ld_f32_evict(err_norm + n3), xn, K);
          if (hs_better(p3, n3, bp, sn)) { bp = p3; sn = n3; }
          if (isnan(ub3) || ub3 > bu) bu = isnan(ub3) ? INFINITY : ub3;
        }
      }
    }

    if (lane == 0u) { s_bp[sg] = bp; s_sn[sg] = sn; s_bu[sg] = bu; }
    __syncthreads();
    if (tid == 0u) {
      float rp = s_bp[0];
      uint32_t rn = s_sn[0];
      float ru = s_bu[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (hs_better(s_bp[w], s_sn[w], rp, rn)) { rp = s_bp[w]; rn = s_sn[w]; }
        if (isnan(s_bu[w]) || s_bu[w] > ru) ru = isnan(s_bu[w]) ? INFINITY : s_bu[w];
      }
      b_proxy_max[blk] = rp;
      b_seed_row[blk] = rn;
      b_ub_max[blk] = ru;
    }
    __syncthreads();
  }
  qmm_frag::grid_launch();
}

// 3b. Multi-row (r=2..16) 4-bit proxy scan, templated for RB=4 (2 vocab rows/warp) and RB=8 (L1-friendly streaming).
template <int RB>
__device__ __forceinline__ void nc_hs_scan_mr_impl(
    const __nv_bfloat16* X,
    const uint32_t* __restrict__ q4,
    const __half2* __restrict__ sb,
    const float* __restrict__ err_norm,
    const float* x_norm,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    float* __restrict__ b_proxy_max,
    uint32_t* __restrict__ b_seed_row,
    float* __restrict__ b_ub_max) {
  __shared__ float s_bp[4][RB];
  __shared__ uint32_t s_sn[4][RB];
  __shared__ float s_bu[4][RB];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t sub_g = lane >> 3;
  const uint32_t G = K >> 8;
  const uint32_t NB = (V + kHsBlk - 1u) / kHsBlk;

  __shared__ const uint4* s_xp[RB];
  __shared__ float s_xn[RB];
  qmm_frag::grid_wait();

  for (uint32_t r0 = 0u; r0 < rows; r0 += static_cast<uint32_t>(RB)) {
    const uint32_t rem = rows - r0;
    const uint32_t rn = (rem < static_cast<uint32_t>(RB)) ? rem : static_cast<uint32_t>(RB);
    if (tid < static_cast<uint32_t>(RB)) {
      const uint32_t rr = (tid < rn) ? (r0 + tid) : (rows - 1u);
      s_xp[tid] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * x_stride);
      s_xn[tid] = x_norm[rr];
    }
    __syncthreads();

    for (uint32_t blk = blockIdx.x; blk < NB; blk += gridDim.x) {
      const uint32_t row_beg = blk * kHsBlk;
      const uint32_t row_end = (row_beg + kHsBlk < V) ? (row_beg + kHsBlk) : V;

      float bp[RB], bu[RB];
      uint32_t sn[RB];
#pragma unroll
      for (int r = 0; r < RB; ++r) { bp[r] = -INFINITY; bu[r] = -INFINITY; sn[r] = row_beg; }

      if constexpr (RB == 4) {
        for (uint32_t n0 = row_beg + sg * 2u; n0 < row_end; n0 += 8u) {
          const uint32_t n1 = n0 + 1u;
          const bool h1 = (n1 < row_end);
          const uint64_t rb0 = static_cast<uint64_t>(n0) * G;
          const uint64_t rb1 = static_cast<uint64_t>(h1 ? n1 : n0) * G;
          float acc0[RB], acc1[RB];
#pragma unroll
          for (int r = 0; r < RB; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }

          for (uint32_t g = 0u; g < G; ++g) {
            const uint32_t qw0 = hs_ld_u32_evict(q4 + (rb0 + g) * 32u + lane);
            const uint32_t msb0 = (lane < 4u) ? hs_ld_u32_evict(reinterpret_cast<const uint32_t*>(sb + (rb0 + g) * 4u + lane)) : 0u;
            const uint32_t qw1 = h1 ? hs_ld_u32_evict(q4 + (rb1 + g) * 32u + lane) : 0u;
            const uint32_t msb1 = (h1 && lane < 4u) ? hs_ld_u32_evict(reinterpret_cast<const uint32_t*>(sb + (rb1 + g) * 4u + lane)) : 0u;
            const uint32_t sb0_u = __shfl_sync(0xFFFFFFFFu, msb0, sub_g);
            const __half2 sb0v = *reinterpret_cast<const __half2*>(&sb0_u);
            const float sc0 = __low2float(sb0v), bi0 = __high2float(sb0v);
            const uint32_t sb1_u = __shfl_sync(0xFFFFFFFFu, msb1, sub_g);
            const __half2 sb1v = *reinterpret_cast<const __half2*>(&sb1_u);
            const float sc1 = __low2float(sb1v), bi1 = __high2float(sb1v);
#pragma unroll
            for (int r = 0; r < RB; ++r) {
              const uint4 xv = s_xp[r][g * 32u + lane];
              const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
              const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
              const float sx = hs_sum8_f(x0, x1);
              acc0[r] = fmaf(sc0, hs_q4_dot8_f(x0, x1, qw0), fmaf(bi0, sx, acc0[r]));
              if (h1) acc1[r] = fmaf(sc1, hs_q4_dot8_f(x0, x1, qw1), fmaf(bi1, sx, acc1[r]));
            }
          }
          const float en0 = (lane == 0u) ? hs_ld_f32_evict(err_norm + n0) : 0.0f;
          const float en1 = (h1 && lane == 0u) ? hs_ld_f32_evict(err_norm + n1) : 0.0f;
#pragma unroll
          for (int r = 0; r < RB; ++r) {
            const float p0 = nc_warp_sum(acc0[r]);
            const float p1 = h1 ? nc_warp_sum(acc1[r]) : -INFINITY;
            if (lane == 0u) {
              const float ub0 = hs_eval_ub(p0, en0, s_xn[r], K);
              if (hs_better(p0, n0, bp[r], sn[r])) { bp[r] = p0; sn[r] = n0; }
              if (isnan(ub0) || ub0 > bu[r]) bu[r] = isnan(ub0) ? INFINITY : ub0;
              if (h1) {
                const float ub1 = hs_eval_ub(p1, en1, s_xn[r], K);
                if (hs_better(p1, n1, bp[r], sn[r])) { bp[r] = p1; sn[r] = n1; }
                if (isnan(ub1) || ub1 > bu[r]) bu[r] = isnan(ub1) ? INFINITY : ub1;
              }
            }
          }
        }
      } else {
        for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
          const uint64_t rbase = static_cast<uint64_t>(n) * G;
          float acc[RB];
#pragma unroll
          for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

          for (uint32_t g = 0u; g < G; ++g) {
            const uint32_t qw = hs_ld_u32_evict(q4 + (rbase + g) * 32u + lane);
            const uint32_t my_sb = (lane < 4u) ? hs_ld_u32_evict(reinterpret_cast<const uint32_t*>(sb + (rbase + g) * 4u + lane)) : 0u;
            const uint32_t sb_u = __shfl_sync(0xFFFFFFFFu, my_sb, sub_g);
            const __half2 sbv = *reinterpret_cast<const __half2*>(&sb_u);
            const float sc = __low2float(sbv);
            const float bi = __high2float(sbv);
#pragma unroll
            for (int r = 0; r < RB; ++r) {
              const uint4 xv = s_xp[r][g * 32u + lane];
              const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
              const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
              acc[r] = fmaf(sc, hs_q4_dot8_f(x0, x1, qw), fmaf(bi, hs_sum8_f(x0, x1), acc[r]));
            }
          }
          const float en = (lane == 0u) ? hs_ld_f32_evict(err_norm + n) : 0.0f;
#pragma unroll
          for (int r = 0; r < RB; ++r) {
            const float p = nc_warp_sum(acc[r]);
            if (lane == 0u) {
              const float ub = hs_eval_ub(p, en, s_xn[r], K);
              if (hs_better(p, n, bp[r], sn[r])) { bp[r] = p; sn[r] = n; }
              if (isnan(ub) || ub > bu[r]) bu[r] = isnan(ub) ? INFINITY : ub;
            }
          }
        }
      }

      if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < RB; ++r) { s_bp[sg][r] = bp[r]; s_sn[sg][r] = sn[r]; s_bu[sg][r] = bu[r]; }
      }
      __syncthreads();
      if (tid < rn) {
        float rp = s_bp[0][tid];
        uint32_t rsn = s_sn[0][tid];
        float ru = s_bu[0][tid];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
          if (hs_better(s_bp[w][tid], s_sn[w][tid], rp, rsn)) { rp = s_bp[w][tid]; rsn = s_sn[w][tid]; }
          if (isnan(s_bu[w][tid]) || s_bu[w][tid] > ru) ru = isnan(s_bu[w][tid]) ? INFINITY : s_bu[w][tid];
        }
        const uint64_t off = static_cast<uint64_t>(r0 + tid) * NB + blk;
        b_proxy_max[off] = rp;
        b_seed_row[off] = rsn;
        b_ub_max[off] = ru;
      }
      __syncthreads();
    }
  }
  qmm_frag::grid_launch();
}

extern "C" __global__ void __launch_bounds__(128) nc_hs_scan_mr(
    const __nv_bfloat16* X,
    const uint32_t* __restrict__ q4,
    const __half2* __restrict__ sb,
    const float* __restrict__ err_norm,
    const float* x_norm,
    uint32_t V, uint32_t K, uint32_t x_stride, uint32_t rows,
    float* __restrict__ b_proxy_max, uint32_t* __restrict__ b_seed_row, float* __restrict__ b_ub_max) {
  nc_hs_scan_mr_impl<4>(X, q4, sb, err_norm, x_norm, V, K, x_stride, rows, b_proxy_max, b_seed_row, b_ub_max);
}

extern "C" __global__ void __launch_bounds__(128) nc_hs_scan_r8(
    const __nv_bfloat16* X,
    const uint32_t* __restrict__ q4,
    const __half2* __restrict__ sb,
    const float* __restrict__ err_norm,
    const float* x_norm,
    uint32_t V, uint32_t K, uint32_t x_stride, uint32_t rows,
    float* __restrict__ b_proxy_max, uint32_t* __restrict__ b_seed_row, float* __restrict__ b_ub_max) {
  nc_hs_scan_mr_impl<8>(X, q4, sb, err_norm, x_norm, V, K, x_stride, rows, b_proxy_max, b_seed_row, b_ub_max);
}
