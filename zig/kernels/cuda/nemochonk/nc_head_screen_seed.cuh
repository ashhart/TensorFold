// Exact seed evaluation and Cauchy-Schwarz certified block filter kernels.

// 4a. Fused Seed Select + Exact LBF11 Seed Eval. Grid: (rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_hs_seed_lbf11(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo, uint32_t lo_N,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    const float* __restrict__ b_proxy_max,
    const uint32_t* __restrict__ b_seed_row,
    uint32_t NB,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    float* __restrict__ seed_val,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  __shared__ uint32_t s_pick;
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t base = static_cast<uint64_t>(r) * NB;

  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t b = tid; b < NB; b += 256u) {
    const float v = __ldg(b_proxy_max + base + b);
    const uint32_t id = __ldg(b_seed_row + base + b);
    if (hs_better(v, id, bv, bi)) { bv = v; bi = id; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (hs_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (hs_better(s_v[w], s_i[w], rv, ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    s_pick = (ri == 0xFFFFFFFFu) ? 0u : ri;
  }
  __syncthreads();

  if (sg == 0u) {
    const uint32_t pick = s_pick;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const float exact = hs_exact_lbf11_row(
        X + static_cast<uint64_t>(r) * x_stride,
        sm_lo, bp_lo, eo_lo, es_lo, eb_lo, lo_N,
        sm_hi, bp_hi, eo_hi, es_hi, eb_hi,
        pick, K >> 8, lane, lane_mask);
    if (lane == 0u) {
      if (!isfinite(exact) || row_fallback[r] != 0u) {
        seed_val[r] = -INFINITY;
        row_fallback[r] = 1u;
        atomicOr(fallback_any, 1u);
      } else {
        seed_val[r] = exact;
        best_u64[r] = hs_pack_best(exact, pick);
      }
    }
  }
}

// 4b. Fused Seed Select + Exact BF16 Seed Eval. Grid: (rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_hs_seed_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w_lo, uint32_t lo_N,
    const __nv_bfloat16* __restrict__ w_hi,
    const float* __restrict__ b_proxy_max,
    const uint32_t* __restrict__ b_seed_row,
    uint32_t NB,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    float* __restrict__ seed_val,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  __shared__ uint32_t s_pick;
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t base = static_cast<uint64_t>(r) * NB;

  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t b = tid; b < NB; b += 256u) {
    const float v = __ldg(b_proxy_max + base + b);
    const uint32_t id = __ldg(b_seed_row + base + b);
    if (hs_better(v, id, bv, bi)) { bv = v; bi = id; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (hs_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (hs_better(s_v[w], s_i[w], rv, ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    s_pick = (ri == 0xFFFFFFFFu) ? 0u : ri;
  }
  __syncthreads();

  if (sg == 0u) {
    const uint32_t pick = s_pick;
    const float exact = hs_exact_bf16_row(X + static_cast<uint64_t>(r) * x_stride, w_lo, lo_N, w_hi, pick, K, lane);
    if (lane == 0u) {
      if (!isfinite(exact) || row_fallback[r] != 0u) {
        seed_val[r] = -INFINITY;
        row_fallback[r] = 1u;
        atomicOr(fallback_any, 1u);
      } else {
        seed_val[r] = exact;
        best_u64[r] = hs_pack_best(exact, pick);
      }
    }
  }
}

// 5. Certified filter + ascending block compaction + fail-closed cap check.
extern "C" __global__ void __launch_bounds__(1024) nc_hs_filter_compact(
    const float* __restrict__ b_ub_max,
    const float* __restrict__ seed_val,
    const float* __restrict__ inv_t_arr,   // nullable, defaults to 1.0f
    const float* __restrict__ min_log_arr, // nullable, defaults to 0.0f
    uint32_t NB,
    uint32_t rows,
    uint32_t cap_blocks,
    float never_span,                      // 24.0f matching lanes.gpu_full.never
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any,
    float* __restrict__ lo_scaled_out,
    uint32_t* __restrict__ uni,
    uint32_t* __restrict__ umask,
    uint32_t* __restrict__ ucount) {
  __shared__ float s_inv_t[kHsMaxRows];
  __shared__ float s_lo[kHsMaxRows];
  __shared__ uint32_t s_fb[kHsMaxRows];
  __shared__ uint32_t s_warp_sums[32];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  if (tid < rows) {
    const uint32_t fb = row_fallback[tid];
    const float it = (inv_t_arr != nullptr) ? inv_t_arr[tid] : 1.0f;
    const float ml = (min_log_arr != nullptr) ? min_log_arr[tid] : 0.0f;
    const float sv = seed_val[tid];
    float lo = -INFINITY;
    uint32_t row_bad = fb;
    if (!row_bad) {
      if (!isfinite(it) || it <= 0.0f || !isfinite(sv)) {
        row_bad = 1u;
      } else if (ml == 0.0f && it == 1.0f) {
        lo = sv;
      } else {
        const float ms = __fmul_rn(sv, it);
        lo = fmaxf(__fadd_rn(ms, ml), __fsub_rn(ms, never_span));
        if (!isfinite(lo)) row_bad = 1u;
      }
    }
    s_inv_t[tid] = it;
    s_lo[tid] = lo;
    s_fb[tid] = row_bad;
    row_fallback[tid] = row_bad;
    lo_scaled_out[tid] = lo;
    if (row_bad) atomicOr(fallback_any, 1u);
  }
  __syncthreads();

  const uint32_t per = (NB + 1023u) / 1024u;
  const uint32_t b_beg = tid * per;
  const uint32_t b_end = (b_beg + per < NB) ? (b_beg + per) : NB;

  uint32_t count = 0u;
  for (uint32_t b = b_beg; b < b_end; ++b) {
    uint32_t m = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
      if (s_fb[r]) continue;
      const float ub = __ldg(b_ub_max + static_cast<uint64_t>(r) * NB + b);
      const float ubs = (!isfinite(ub)) ? INFINITY : ((s_inv_t[r] == 1.0f) ? ub : __fmul_ru(ub, s_inv_t[r]));
      if (!(ubs < s_lo[r])) m |= (1u << r);
    }
    if (m != 0u) count += 1u;
  }

  uint32_t inc = count;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= static_cast<uint32_t>(o)) inc += t;
  }
  if (lane == 31u) s_warp_sums[warp] = inc;
  __syncthreads();
  if (warp == 0u) {
    uint32_t s = s_warp_sums[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, s, o);
      if (lane >= static_cast<uint32_t>(o)) s += t;
    }
    s_warp_sums[lane] = s;
  }
  __syncthreads();

  const uint32_t total = s_warp_sums[31];
  if (total > cap_blocks) {
    if (tid < rows) row_fallback[tid] = 1u;
    if (tid == 0u) {
      *fallback_any = 1u;
      *ucount = 0u;
    }
    return;
  }

  uint32_t at = (inc - count) + ((warp > 0u) ? s_warp_sums[warp - 1u] : 0u);
  for (uint32_t b = b_beg; b < b_end; ++b) {
    uint32_t m = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
      if (s_fb[r]) continue;
      const float ub = __ldg(b_ub_max + static_cast<uint64_t>(r) * NB + b);
      const float ubs = (!isfinite(ub)) ? INFINITY : ((s_inv_t[r] == 1.0f) ? ub : __fmul_ru(ub, s_inv_t[r]));
      if (!(ubs < s_lo[r])) m |= (1u << r);
    }
    if (m != 0u) {
      uni[at] = b;
      umask[at] = m;
      at += 1u;
    }
  }
  if (tid == 0u) *ucount = total;
}
